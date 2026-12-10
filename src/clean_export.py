"""Phase 4: Post-scrape cleaning, deduplication, PII verification, QA summary, and export.

Reads normalized ``videos`` and ``comments`` tables from SQLite, deduplicates on
``comment_id``, normalizes ``text_clean`` (with optional ``--redact-pii``), detects
comment language via ``lingua-language-detector`` (with graceful fallback), enforces
a strict PII column gate, exports unmodified Parquet files and Windows Excel-safe
UTF-8-SIG CSV files (with formula-injection prefix neutralization in CSV only), and
provides ``--purge-raw`` for YouTube API 30-day raw cache compliance.
"""

from __future__ import annotations

import argparse
import logging
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_CONFIG_PATH,
    get_db_connection,
    init_db,
    load_config,
    setup_logging,
    write_excel_safe_csv,
)

FORBIDDEN_PII_COLUMNS = frozenset(
    {
        "author_display_name",
        "authordisplayname",
        "author_name",
        "authorname",
        "author_handle",
        "authorhandle",
        "author_channel_url",
        "authorchannelurl",
        "author_profile_image_url",
        "authorprofileimageurl",
        "author_channel_id",
        "authorchannelid",
        "username",
        "email",
    }
)

VIDEO_EXPORT_COLUMNS = [
    "video_id",
    "url",
    "title",
    "description",
    "channel_id",
    "channel_title",
    "channel_country",
    "published_at",
    "duration_sec",
    "is_short",
    "made_for_kids",
    "category_id",
    "default_language",
    "view_count",
    "like_count",
    "comment_count_reported",
    "comments_disabled",
    "matched_queries",
    "relevance_passed",
    "scrape_status",
    "next_page_token",
    "comments_collected",
    "collection_source",
    "discovered_at",
    "scraped_at",
]

COMMENT_EXPORT_COLUMNS = [
    "comment_id",
    "video_id",
    "parent_id",
    "is_reply",
    "text_raw",
    "text_clean",
    "like_count",
    "reply_count",
    "replies_fetched",
    "replies_next_page_token",
    "published_at",
    "published_at_raw",
    "timestamp_is_approximate",
    "updated_at",
    "author_hash",
    "is_author_channel_owner",
    "is_pinned",
    "detected_lang",
    "channel_country",
    "is_exact_dup",
    "collection_source",
    "scraped_at",
]

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9._-]{2,}")


# ---------------------------------------------------------------------------
# Cleaning, Language Detection & PII Hygiene
# ---------------------------------------------------------------------------


def clean_text(text: str | None, *, redact_pii: bool = False) -> str:
    """Normalize comment text while preserving emojis and punctuation."""
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", str(text))
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    if redact_pii:
        cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
        cleaned = _PHONE_RE.sub("[PHONE]", cleaned)
        cleaned = _MENTION_RE.sub("[MENTION]", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def build_language_detector() -> Any | None:
    """Build a lingua LanguageDetector if lingua-language-detector is installed."""
    try:
        from lingua import LanguageDetectorBuilder  # type: ignore

        return LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()
    except ImportError:
        return None


def detect_language(text: str | None, detector: Any | None) -> str | None:
    """Detect ISO-639-1 language code using lingua (returns None on short/unavailable)."""
    if detector is None or not text:
        return None
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    if alpha_chars < 3:
        return None
    lang = detector.detect_language_of(text)
    if lang is None:
        return None
    iso = getattr(lang, "iso_code_639_1", None)
    if iso is not None and getattr(iso, "name", None):
        return str(iso.name).lower()
    return str(lang.name).lower()


def assert_no_pii_columns(columns: Iterable[str], table_name: str = "export") -> None:
    """Fail fast if any raw author/PII column appears in an export schema."""
    found = [col for col in columns if str(col).strip().lower() in FORBIDDEN_PII_COLUMNS]
    if found:
        raise ValueError(
            f"PII hygiene gate failed for '{table_name}': forbidden column(s) present: {found}"
        )


def deduplicate_comments(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate comment dicts on comment_id, retaining the newest scraped_at."""
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        cid = row.get("comment_id")
        if not cid:
            continue
        existing = by_id.get(cid)
        if existing is None or str(row.get("scraped_at") or "") >= str(
            existing.get("scraped_at") or ""
        ):
            by_id[cid] = dict(row)
    return list(by_id.values())


def check_referential_integrity(
    videos: list[dict[str, Any]],
    comments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify comment->video foreign keys and report orphaned reply parent_ids."""
    video_ids = {v["video_id"] for v in videos}
    comment_ids = {c["comment_id"] for c in comments}

    missing_video_comments = [c["comment_id"] for c in comments if c.get("video_id") not in video_ids]
    orphan_parent_replies = [
        c["comment_id"]
        for c in comments
        if c.get("parent_id") and c["parent_id"] not in comment_ids
    ]
    return {
        "missing_video_comments_count": len(missing_video_comments),
        "orphan_parent_replies_count": len(orphan_parent_replies),
        "missing_video_comment_ids": missing_video_comments[:20],
        "orphan_parent_reply_ids": orphan_parent_replies[:20],
    }


# ---------------------------------------------------------------------------
# 30-Day Raw Cache Purge (YouTube API Developer Policy Compliance)
# ---------------------------------------------------------------------------


def purge_raw_cache(
    raw_dir: str | Path = DATA_RAW_DIR,
    *,
    older_than_days: int = 30,
    dry_run: bool = False,
    now: datetime | None = None,
) -> list[Path]:
    """Delete raw JSONL cache files older than ``older_than_days`` (0 = purge all)."""
    target_dir = Path(raw_dir)
    if not target_dir.exists():
        return []

    ref_time = now if now is not None else datetime.now(timezone.utc)
    if ref_time.tzinfo is None:
        ref_time = ref_time.replace(tzinfo=timezone.utc)
    cutoff = ref_time - timedelta(days=max(0, int(older_than_days)))

    matched: list[Path] = []
    for file_path in sorted(target_dir.glob("*.jsonl")):
        if not file_path.is_file():
            continue
        mtime = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
        if older_than_days <= 0 or mtime <= cutoff:
            matched.append(file_path)
            if not dry_run:
                file_path.unlink()
    return matched


# ---------------------------------------------------------------------------
# Parquet Export & Main Cleaning Pipeline
# ---------------------------------------------------------------------------


def _export_parquet(
    rows: list[dict[str, Any]],
    columns: list[str],
    output_path: Path,
    logger: Any,
) -> bool:
    """Write rows to Parquet without altering string cell contents (unlike CSV)."""
    try:
        import pandas as pd  # type: ignore
    except ImportError:
        logger.warning("pandas not installed; skipping Parquet export for %s", output_path.name)
        return False

    df = pd.DataFrame(rows, columns=columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(output_path, index=False, engine="pyarrow")
        return True
    except ImportError:
        logger.warning(
            "pyarrow not installed; skipping Parquet export for %s (install pyarrow to enable).",
            output_path.name,
        )
        return False


def _to_bool_or_none(val: Any) -> bool | None:
    if val is None:
        return None
    return bool(int(val))


def _normalize_video_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    d["is_short"] = _to_bool_or_none(d.get("is_short"))
    d["made_for_kids"] = _to_bool_or_none(d.get("made_for_kids"))
    d["comments_disabled"] = bool(int(d.get("comments_disabled") or 0))
    d["relevance_passed"] = bool(int(d.get("relevance_passed") or 0))
    return d


def _normalize_comment_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    d["is_reply"] = bool(int(d.get("is_reply") or 0))
    d["replies_fetched"] = bool(int(d.get("replies_fetched") or 0))
    d["timestamp_is_approximate"] = bool(int(d.get("timestamp_is_approximate") or 0))
    d["is_author_channel_owner"] = _to_bool_or_none(d.get("is_author_channel_owner"))
    d["is_pinned"] = _to_bool_or_none(d.get("is_pinned"))
    return d


def run_clean_export(
    *,
    db_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    redact_pii: bool = False,
    detect_lang: bool = True,
    formula_protection: bool | None = None,
    write_back_sqlite: bool = True,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run full cleaning, deduplication, PII audit, QA summary, and Parquet/CSV export."""
    active_logger = logger if logger is not None else logging.getLogger("clean_export")

    if formula_protection is None:
        try:
            cfg = load_config(config_path)
            formula_protection = bool(
                cfg.get("export", {}).get("excel_formula_protection", True)
            )
        except Exception:
            formula_protection = True

    out_dir = Path(output_dir) if output_dir is not None else DATA_PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = get_db_connection(db_path)
    try:
        init_db(conn)
        video_rows = [
            _normalize_video_row(r)
            for r in conn.execute("SELECT * FROM videos ORDER BY published_at DESC").fetchall()
        ]
        raw_comment_rows = [
            _normalize_comment_row(r)
            for r in conn.execute(
                "SELECT * FROM comments ORDER BY video_id, published_at, comment_id"
            ).fetchall()
        ]

        comments = deduplicate_comments(raw_comment_rows)
        dedup_removed = len(raw_comment_rows) - len(comments)

        detector = build_language_detector() if detect_lang else None
        if detect_lang and detector is None:
            active_logger.warning(
                "lingua-language-detector is not installed; detected_lang will remain unchanged/None."
            )

        # Map video_id -> channel_country so exported comments carry geography proxy without VLOOKUP
        video_country_map = {v["video_id"]: v.get("channel_country") for v in video_rows}

        # Normalize text_clean, detect language, join channel_country, and flag exact-duplicate spam texts
        seen_clean_texts: set[str] = set()
        exact_dup_count = 0
        sqlite_updates: list[tuple[str, str | None, str]] = []

        for c in comments:
            cleaned = clean_text(c.get("text_raw"), redact_pii=redact_pii)
            c["text_clean"] = cleaned
            c["channel_country"] = video_country_map.get(c.get("video_id"))

            lang = c.get("detected_lang")
            if detect_lang and detector is not None and not lang:
                lang = detect_language(cleaned, detector)
                c["detected_lang"] = lang

            norm_key = cleaned.lower()
            if len(norm_key) >= 15 and norm_key in seen_clean_texts:
                c["is_exact_dup"] = True
                exact_dup_count += 1
            else:
                c["is_exact_dup"] = False
                if len(norm_key) >= 15:
                    seen_clean_texts.add(norm_key)

            sqlite_updates.append((cleaned, c.get("detected_lang"), c["comment_id"]))

        if write_back_sqlite and sqlite_updates:
            conn.executemany(
                "UPDATE comments SET text_clean = ?, detected_lang = ? WHERE comment_id = ?",
                sqlite_updates,
            )
            conn.commit()
    finally:
        conn.close()

    # Referential integrity check
    integrity = check_referential_integrity(video_rows, comments)
    if integrity["missing_video_comments_count"] > 0:
        active_logger.warning(
            "Found %d comments referencing missing video_id(s): %s",
            integrity["missing_video_comments_count"],
            integrity["missing_video_comment_ids"],
        )
    if integrity["orphan_parent_replies_count"] > 0:
        active_logger.info(
            "Found %d reply comments whose parent_id was deleted/missing from table.",
            integrity["orphan_parent_replies_count"],
        )

    # Strict PII hygiene gate before writing any export files
    assert_no_pii_columns(VIDEO_EXPORT_COLUMNS, "videos")
    assert_no_pii_columns(COMMENT_EXPORT_COLUMNS, "comments")
    if video_rows:
        assert_no_pii_columns(video_rows[0].keys(), "videos_rows")
    if comments:
        assert_no_pii_columns(comments[0].keys(), "comments_rows")

    # Export Windows Excel-safe UTF-8-SIG CSVs (formula-neutralized)
    videos_csv = out_dir / "videos.csv"
    comments_csv = out_dir / "comments.csv"
    write_excel_safe_csv(
        video_rows,
        VIDEO_EXPORT_COLUMNS,
        videos_csv,
        formula_protection=formula_protection,
    )
    write_excel_safe_csv(
        comments,
        COMMENT_EXPORT_COLUMNS,
        comments_csv,
        formula_protection=formula_protection,
    )

    # Export unmodified Parquet files (raw strings preserved without Excel quote prefix)
    videos_parquet = out_dir / "videos.parquet"
    comments_parquet = out_dir / "comments.parquet"
    videos_parquet_ok = _export_parquet(
        video_rows, VIDEO_EXPORT_COLUMNS, videos_parquet, active_logger
    )
    comments_parquet_ok = _export_parquet(
        comments, COMMENT_EXPORT_COLUMNS, comments_parquet, active_logger
    )

    # Compute QA summary statistics
    status_counts = Counter(v.get("scrape_status") for v in video_rows)
    top_level_count = sum(1 for c in comments if not c.get("is_reply"))
    reply_count = sum(1 for c in comments if c.get("is_reply"))
    lang_counts = Counter(c.get("detected_lang") or "unknown" for c in comments)
    channel_counts = Counter(v.get("channel_title") or "unknown" for v in video_rows)
    video_country_counts = Counter(v.get("channel_country") or "unknown" for v in video_rows)
    comment_country_counts = Counter(c.get("channel_country") or "unknown" for c in comments)

    published_dates = sorted(c["published_at"] for c in comments if c.get("published_at"))
    date_min = published_dates[0] if published_dates else None
    date_max = published_dates[-1] if published_dates else None

    null_rates: dict[str, float] = {}
    if comments:
        for col in ("text_clean", "published_at", "author_hash", "detected_lang", "channel_country"):
            nulls = sum(1 for c in comments if c.get(col) in (None, ""))
            null_rates[col] = round(nulls / len(comments), 4)

    summary = {
        "videos_total": len(video_rows),
        "videos_by_status": dict(status_counts),
        "comments_total": len(comments),
        "comments_dedup_removed": dedup_removed,
        "top_level_comments": top_level_count,
        "reply_comments": reply_count,
        "exact_duplicate_texts": exact_dup_count,
        "integrity": integrity,
        "comment_date_range": {"min": date_min, "max": date_max},
        "top_languages": lang_counts.most_common(10),
        "top_channel_countries_videos": video_country_counts.most_common(10),
        "top_channel_countries_comments": comment_country_counts.most_common(10),
        "top_channels": channel_counts.most_common(10),
        "comment_null_rates": null_rates,
        "outputs": {
            "videos_csv": str(videos_csv),
            "comments_csv": str(comments_csv),
            "videos_parquet": str(videos_parquet) if videos_parquet_ok else None,
            "comments_parquet": str(comments_parquet) if comments_parquet_ok else None,
        },
    }

    _print_qa_summary(summary)
    return summary


def _print_qa_summary(summary: dict[str, Any]) -> None:
    print("\n=== YouTube Meta Glasses Dataset QA Summary ===")
    print(f"Videos total          : {summary['videos_total']}")
    print(f"Videos by status      : {summary['videos_by_status']}")
    print(
        f"Comments total        : {summary['comments_total']} "
        f"(top-level={summary['top_level_comments']}, replies={summary['reply_comments']}, "
        f"dedup_removed={summary['comments_dedup_removed']})"
    )
    print(f"Exact duplicate texts : {summary['exact_duplicate_texts']} (flagged via is_exact_dup)")
    print(
        f"Integrity             : missing_video_refs={summary['integrity']['missing_video_comments_count']}, "
        f"orphan_parent_replies={summary['integrity']['orphan_parent_replies_count']}"
    )
    print(
        f"Comment date span     : {summary['comment_date_range']['min']} -> "
        f"{summary['comment_date_range']['max']}"
    )
    print(f"Top languages         : {summary['top_languages'][:5]}")
    print(f"Top countries (videos): {summary['top_channel_countries_videos'][:5]}")
    print(f"Top countries (comms) : {summary['top_channel_countries_comments'][:5]}")
    print(f"Top channels          : {summary['top_channels'][:5]}")
    print(f"Comment null rates    : {summary['comment_null_rates']}")
    print(f"Exports written       : {summary['outputs']}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, verify PII hygiene, and export YouTube Meta Glasses datasets."
    )
    parser.add_argument(
        "--db",
        "--db-path",
        dest="db_path",
        default=None,
        help="Override active SQLite DB path.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DATA_PROCESSED_DIR),
        help="Destination directory for Parquet/CSV exports (default: data/processed).",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to queries.yaml config file.",
    )
    parser.add_argument(
        "--redact-pii",
        action="store_true",
        help="Redact emails, phone numbers, and @mentions inside text_clean.",
    )
    parser.add_argument(
        "--skip-lang",
        action="store_true",
        help="Skip lingua-language-detector pass for faster export.",
    )
    parser.add_argument(
        "--no-formula-protection",
        action="store_true",
        help="Disable Excel CSV formula-prefix neutralization.",
    )
    parser.add_argument(
        "--purge-raw",
        action="store_true",
        help="Purge raw JSONL files in data/raw/ older than --raw-retention-days (30-day API rule).",
    )
    parser.add_argument(
        "--raw-retention-days",
        type=int,
        default=30,
        help="Retention threshold in days for --purge-raw (default: 30; use 0 to purge all raw JSONL).",
    )
    parser.add_argument(
        "--purge-dry-run",
        action="store_true",
        help="Preview which raw JSONL files would be deleted by --purge-raw without deleting them.",
    )
    parser.add_argument(
        "--purge-only",
        action="store_true",
        help="Only run --purge-raw without running clean/export.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.purge_raw or args.purge_only:
        removed = purge_raw_cache(
            DATA_RAW_DIR,
            older_than_days=args.raw_retention_days,
            dry_run=args.purge_dry_run,
        )
        action = "Would purge" if args.purge_dry_run else "Purged"
        print(f"{action} {len(removed)} raw JSONL file(s) from {DATA_RAW_DIR}")
        if args.purge_only:
            return 0

    logger = setup_logging("clean_export")
    run_clean_export(
        db_path=args.db_path,
        output_dir=args.output_dir,
        config_path=args.config,
        redact_pii=args.redact_pii,
        detect_lang=not args.skip_lang,
        formula_protection=False if args.no_formula_protection else None,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
