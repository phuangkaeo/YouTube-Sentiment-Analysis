"""Evaluate multilingual sentiment model predictions against human-labeled validation sample.

Reads ``data/validation/sample_to_label.csv`` (filled in by a human annotator) and
``data/validation/sample_model_predictions.csv``, joins on ``comment_id``, computes
3x3 confusion matrices, Accuracy, Macro-F1, Weighted-F1, Cohen's Kappa, and per-class
Precision/Recall/F1 overall and by language (``en``, ``fr``), then exports:
  - ``data/powerbi/confusion_matrix.csv``
  - ``data/powerbi/model_metrics.csv``
  - ``data/validation/confusion_matrix.png``
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import PROJECT_ROOT, setup_logging, write_excel_safe_csv

DATA_POWERBI_DIR = PROJECT_ROOT / "data" / "powerbi"
DATA_VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"

LABELS: tuple[str, str, str] = ("Negative", "Neutral", "Positive")

CONFUSION_MATRIX_COLUMNS = [
    "slice",
    "actual_label",
    "predicted_label",
    "count",
    "row_pct",
]

MODEL_METRICS_COLUMNS = [
    "slice",
    "n_samples",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "cohen_kappa",
    "precision_negative",
    "recall_negative",
    "f1_negative",
    "precision_neutral",
    "recall_neutral",
    "f1_neutral",
    "precision_positive",
    "recall_positive",
    "f1_positive",
]

_LABEL_ALIASES: dict[str, str] = {
    "negative": "Negative",
    "neg": "Negative",
    "-1": "Negative",
    "négatif": "Negative",
    "negatif": "Negative",
    "négative": "Negative",
    "neutral": "Neutral",
    "neu": "Neutral",
    "0": "Neutral",
    "neutre": "Neutral",
    "positive": "Positive",
    "pos": "Positive",
    "1": "Positive",
    "+1": "Positive",
    "positif": "Positive",
}


def normalize_human_label(raw: Any) -> str | None:
    """Normalize a human_label cell to 'Negative', 'Neutral', or 'Positive' (or None if blank)."""
    if raw is None:
        return None
    text = str(raw).strip().lstrip("'").strip()
    if not text:
        return None
    mapped = _LABEL_ALIASES.get(text.lower())
    if mapped is None:
        raise ValueError(
            f"Unrecognized human_label={raw!r}. Expected Negative, Neutral, or Positive "
            "(also accepts Neg/Neu/Pos, -1/0/1, Négatif/Neutre/Positif)."
        )
    return mapped


def _read_csv_flexible(path: Path) -> list[dict[str, str]]:
    """Read UTF-8-SIG CSV supporting both comma and semicolon delimiters (FR Windows Excel)."""
    raw_text = path.read_text(encoding="utf-8-sig")
    if not raw_text.strip():
        return []
    first_line = raw_text.splitlines()[0]
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    reader = csv.DictReader(raw_text.splitlines(), delimiter=delimiter)
    rows: list[dict[str, str]] = []
    for row in reader:
        cleaned = {str(k).strip(): (v if v is not None else "") for k, v in row.items() if k is not None}
        rows.append(cleaned)
    return rows


# ---------------------------------------------------------------------------
# Metrics Computation (sklearn.metrics primary + exact pure-Python fallback)
# ---------------------------------------------------------------------------


def _compute_slice_metrics_pure(
    y_true: list[str],
    y_pred: list[str],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Pure-Python exact equivalent of sklearn 3x3 confusion_matrix + metrics."""
    idx_map = {lbl: i for i, lbl in enumerate(LABELS)}
    cm = [[0, 0, 0] for _ in range(3)]
    for yt, yp in zip(y_true, y_pred):
        cm[idx_map[yt]][idx_map[yp]] += 1

    n = len(y_true)
    correct = sum(cm[i][i] for i in range(3))
    accuracy = correct / n if n else 0.0

    per_class: dict[str, dict[str, float]] = {}
    supports: list[int] = []
    f1s: list[float] = []

    for i, lbl in enumerate(LABELS):
        tp = cm[i][i]
        row_sum = sum(cm[i])
        col_sum = sum(cm[r][i] for r in range(3))
        prec = tp / col_sum if col_sum > 0 else 0.0
        rec = tp / row_sum if row_sum > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {"precision": prec, "recall": rec, "f1-score": f1, "support": float(row_sum)}
        supports.append(row_sum)
        f1s.append(f1)

    # Match sklearn macro_f1 (mean over present/all fixed labels) and weighted_f1
    macro_f1 = sum(f1s) / len(LABELS)
    weighted_f1 = (
        sum(f * s for f, s in zip(f1s, supports)) / n if n > 0 else 0.0
    )

    # Cohen's Kappa: (po - pe) / (1 - pe)
    pe = sum(
        (sum(cm[i]) / n) * (sum(cm[r][i] for r in range(3)) / n)
        for i in range(3)
    ) if n > 0 else 0.0
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if accuracy == 1.0 else 0.0
    else:
        kappa = (accuracy - pe) / (1.0 - pe)

    metrics = {
        "n_samples": n,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "cohen_kappa": round(kappa, 4),
    }
    for lbl in LABELS:
        key = lbl.lower()
        metrics[f"precision_{key}"] = round(per_class[lbl]["precision"], 4)
        metrics[f"recall_{key}"] = round(per_class[lbl]["recall"], 4)
        metrics[f"f1_{key}"] = round(per_class[lbl]["f1-score"], 4)

    return cm, metrics


def compute_slice_metrics(
    y_true: list[str],
    y_pred: list[str],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Compute 3x3 confusion matrix and classification metrics via sklearn.metrics (fallback safe)."""
    try:
        from sklearn.metrics import (  # type: ignore
            accuracy_score,
            classification_report,
            cohen_kappa_score,
            confusion_matrix,
            f1_score,
        )

        label_list = list(LABELS)
        cm = confusion_matrix(y_true, y_pred, labels=label_list).tolist()
        report = classification_report(
            y_true,
            y_pred,
            labels=label_list,
            output_dict=True,
            zero_division=0,
        )
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, labels=label_list, average="macro", zero_division=0))
        weighted_f1 = float(
            f1_score(y_true, y_pred, labels=label_list, average="weighted", zero_division=0)
        )
        raw_kappa = cohen_kappa_score(y_true, y_pred, labels=label_list)
        # sklearn returns NaN when only 1 class is present and agreement is perfect
        if raw_kappa != raw_kappa:  # NaN check without importing math
            kappa = 1.0 if acc == 1.0 else 0.0
        else:
            kappa = float(raw_kappa)

        metrics: dict[str, Any] = {
            "n_samples": len(y_true),
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "cohen_kappa": round(kappa, 4),
        }
        for lbl in LABELS:
            key = lbl.lower()
            cls_stats = report.get(lbl, {})
            metrics[f"precision_{key}"] = round(float(cls_stats.get("precision", 0.0)), 4)
            metrics[f"recall_{key}"] = round(float(cls_stats.get("recall", 0.0)), 4)
            metrics[f"f1_{key}"] = round(float(cls_stats.get("f1-score", 0.0)), 4)

        return cm, metrics
    except ImportError:
        return _compute_slice_metrics_pure(y_true, y_pred)


# ---------------------------------------------------------------------------
# Heatmap Rendering
# ---------------------------------------------------------------------------


def render_confusion_matrix_png(
    cm: list[list[int]],
    overall_metrics: dict[str, Any],
    output_png: Path,
    logger: logging.Logger,
) -> bool:
    """Render a clean 3x3 matplotlib confusion matrix heatmap with counts + row percentages."""
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        logger.warning(
            "matplotlib is not installed; skipping PNG heatmap export (%s).", output_png.name
        )
        return False

    output_png.parent.mkdir(parents=True, exist_ok=True)
    row_sums = [sum(row) for row in cm]
    pct_matrix = [
        [(cell / rsum * 100.0) if rsum > 0 else 0.0 for cell in row]
        for row, rsum in zip(cm, row_sums)
    ]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(pct_matrix, cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Percentage (%)", rotation=270, labelpad=14)

    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, fontsize=10)
    ax.set_yticklabels(LABELS, fontsize=10)
    ax.set_xlabel("Predicted Label (XLM-RoBERTa)", fontsize=11, labelpad=8)
    ax.set_ylabel("Actual Label (Human)", fontsize=11, labelpad=8)
    ax.set_title(
        f"Sentiment Confusion Matrix (n={overall_metrics['n_samples']})\n"
        f"Acc={overall_metrics['accuracy']:.1%} | "
        f"Macro-F1={overall_metrics['macro_f1']:.3f} | "
        f"Kappa={overall_metrics['cohen_kappa']:.3f}",
        fontsize=11,
        pad=12,
    )

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            cnt = cm[i][j]
            pct = pct_matrix[i][j]
            text_color = "white" if pct >= 55.0 else "black"
            ax.text(
                j,
                i,
                f"{cnt}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Main Evaluation Runner
# ---------------------------------------------------------------------------


def evaluate_predictions(
    *,
    labeled_path: str | Path | None = None,
    predictions_path: str | Path | None = None,
    powerbi_dir: str | Path | None = None,
    output_png: str | Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Join human labels with model predictions, compute metrics, and export Power BI CSVs + PNG."""
    log = logger if logger is not None else logging.getLogger("evaluate_sentiment")

    lbl_path = (
        Path(labeled_path)
        if labeled_path is not None
        else (DATA_VALIDATION_DIR / "sample_to_label.csv")
    )
    pred_path = (
        Path(predictions_path)
        if predictions_path is not None
        else (DATA_VALIDATION_DIR / "sample_model_predictions.csv")
    )
    pbi_dir = Path(powerbi_dir) if powerbi_dir is not None else DATA_POWERBI_DIR
    png_path = (
        Path(output_png)
        if output_png is not None
        else (DATA_VALIDATION_DIR / "confusion_matrix.png")
    )

    labeled_rows = _read_csv_flexible(lbl_path)
    pred_rows = _read_csv_flexible(pred_path)
    pred_by_id = {r["comment_id"].strip(): r for r in pred_rows if r.get("comment_id")}

    joined: list[dict[str, str]] = []
    skipped_blank = 0
    missing_pred = 0

    for row in labeled_rows:
        cid = str(row.get("comment_id", "")).strip()
        if not cid:
            continue
        actual = normalize_human_label(row.get("human_label"))
        if actual is None:
            skipped_blank += 1
            continue
        pred_row = pred_by_id.get(cid)
        if pred_row is None:
            missing_pred += 1
            continue
        predicted = normalize_human_label(pred_row.get("sentiment_label"))
        if predicted is None:
            missing_pred += 1
            continue
        lang = str(row.get("lang_clean") or pred_row.get("lang_clean") or "other").strip().lower()
        joined.append(
            {
                "comment_id": cid,
                "lang_clean": lang,
                "actual_label": actual,
                "predicted_label": predicted,
            }
        )

    if not joined:
        raise ValueError(
            f"No labeled rows found in {lbl_path} (blank rows={skipped_blank}, "
            f"missing predictions={missing_pred}). Fill in the 'human_label' column first."
        )

    slices_to_eval: list[tuple[str, list[dict[str, str]]]] = [("overall", joined)]
    for lang in ("en", "fr"):
        subset = [r for r in joined if r["lang_clean"] == lang]
        if subset:
            slices_to_eval.append((lang, subset))

    cm_export_rows: list[dict[str, Any]] = []
    metrics_export_rows: list[dict[str, Any]] = []
    overall_cm: list[list[int]] = []
    overall_metrics: dict[str, Any] = {}

    for slice_name, rows in slices_to_eval:
        y_true = [r["actual_label"] for r in rows]
        y_pred = [r["predicted_label"] for r in rows]
        cm, m = compute_slice_metrics(y_true, y_pred)
        metrics_row = {"slice": slice_name, **m}
        metrics_export_rows.append(metrics_row)

        if slice_name == "overall":
            overall_cm = cm
            overall_metrics = metrics_row

        for i, actual_lbl in enumerate(LABELS):
            row_sum = sum(cm[i])
            for j, pred_lbl in enumerate(LABELS):
                cnt = cm[i][j]
                row_pct = round(cnt / row_sum, 4) if row_sum > 0 else 0.0
                cm_export_rows.append(
                    {
                        "slice": slice_name,
                        "actual_label": actual_lbl,
                        "predicted_label": pred_lbl,
                        "count": cnt,
                        "row_pct": row_pct,
                    }
                )

    pbi_dir.mkdir(parents=True, exist_ok=True)
    cm_csv_path = pbi_dir / "confusion_matrix.csv"
    metrics_csv_path = pbi_dir / "model_metrics.csv"

    write_excel_safe_csv(
        cm_export_rows, CONFUSION_MATRIX_COLUMNS, cm_csv_path, formula_protection=True
    )
    write_excel_safe_csv(
        metrics_export_rows, MODEL_METRICS_COLUMNS, metrics_csv_path, formula_protection=True
    )

    png_ok = render_confusion_matrix_png(overall_cm, overall_metrics, png_path, log)

    summary = {
        "n_evaluated": len(joined),
        "skipped_blank": skipped_blank,
        "missing_predictions": missing_pred,
        "metrics_by_slice": {r["slice"]: r for r in metrics_export_rows},
        "overall_confusion_matrix": overall_cm,
        "outputs": {
            "confusion_matrix_csv": str(cm_csv_path),
            "model_metrics_csv": str(metrics_csv_path),
            "confusion_matrix_png": str(png_path) if png_ok else None,
        },
    }

    _print_evaluation_report(summary)
    return summary


def _print_evaluation_report(summary: dict[str, Any]) -> None:
    print("\n=== Sentiment Model Validation Report ===")
    print(
        f"Evaluated rows: {summary['n_evaluated']} "
        f"(skipped blank={summary['skipped_blank']}, missing_pred={summary['missing_predictions']})"
    )
    for slice_name, m in summary["metrics_by_slice"].items():
        print(
            f"  [{slice_name:<7}] n={m['n_samples']:<4} | "
            f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
            f"Weighted-F1={m['weighted_f1']:.4f} | Kappa={m['cohen_kappa']:.4f}"
        )

    print("\nOverall 3x3 Confusion Matrix (rows=Actual, cols=Predicted):")
    header = "              " + " ".join(f"{lbl:>10}" for lbl in LABELS)
    print(header)
    for lbl, row in zip(LABELS, summary["overall_confusion_matrix"]):
        print(f"  {lbl:<11} " + " ".join(f"{cnt:>10d}" for cnt in row))
    print(f"\nOutputs: {summary['outputs']}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate sentiment predictions against human-labeled validation sample."
    )
    parser.add_argument(
        "--labeled",
        default=str(DATA_VALIDATION_DIR / "sample_to_label.csv"),
        help="Path to human-labeled CSV (default: data/validation/sample_to_label.csv).",
    )
    parser.add_argument(
        "--predictions",
        default=str(DATA_VALIDATION_DIR / "sample_model_predictions.csv"),
        help="Path to model predictions CSV (default: data/validation/sample_model_predictions.csv).",
    )
    parser.add_argument(
        "--powerbi-dir",
        default=str(DATA_POWERBI_DIR),
        help="Output folder for confusion_matrix.csv & model_metrics.csv (default: data/powerbi).",
    )
    parser.add_argument(
        "--output-png",
        default=str(DATA_VALIDATION_DIR / "confusion_matrix.png"),
        help="Output path for 3x3 matplotlib heatmap PNG (default: data/validation/confusion_matrix.png).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = setup_logging("evaluate_sentiment")
    evaluate_predictions(
        labeled_path=args.labeled,
        predictions_path=args.predictions,
        powerbi_dir=args.powerbi_dir,
        output_png=args.output_png,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
