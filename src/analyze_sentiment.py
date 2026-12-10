"""Multilingual (EN + FR) Sentiment Analysis, Theme Tagging & Power BI Star Schema Exporter.

Reads cleaned YouTube comments/videos from ``data/processed/``, refines EN/FR
language classification (``lang_clean``), scores sentiment using
``cardiffnlp/twitter-xlm-roberta-base-sentiment`` with crash-safe checkpointing
outside OneDrive, tags bilingual Meta Glasses themes, exports Power BI Star Schema
tables (Parquet + Excel-safe CSV) to ``data/powerbi/``, and generates a blind
stratified 100-comment validation sample in ``data/validation/``.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import re
import sys
import unicodedata
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.utils import (
    DATA_PROCESSED_DIR,
    PROJECT_ROOT,
    get_local_work_dir,
    setup_logging,
    write_excel_safe_csv,
)

DEFAULT_MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
DATA_POWERBI_DIR = PROJECT_ROOT / "data" / "powerbi"
DATA_VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"

SENTIMENT_LABELS = ("Negative", "Neutral", "Positive")

THEME_PRIORITY: tuple[str, ...] = (
    "Privacy & Surveillance",
    "Accessibility",
    "Workplace & Public Use",
    "AI & Translation",
    "Price & Value",
    "Design, Battery & Hardware",
    "Other / General",
)

THEME_PATTERNS: dict[str, tuple[str, ...]] = {
    "Privacy & Surveillance": (
        r"\bprivacy\b",
        r"\bsurveillance\b",
        r"\bcreepy?\b",
        r"\bspy(?:ing|ware)?\b",
        r"\bsecretly\b",
        r"\b(?:without\s+)?consent\b",
        r"\brecording\s+light\b",
        r"\bled\s+(?:light|indicator)\b",
        r"\bcover\s+(?:the\s+)?led\b",
        r"\btape\s+over\b",
        r"\bstalk(?:er|ing)\b",
        r"\bvoyeur(?:ism|isme)?\b",
        r"\bblack\s+mirror\b",
        r"\bdystopi(?:a|an|que)\b",
        r"\bbig\s+brother\b",
        r"\bdata\s+collection\b",
        r"\bvie\s+priv[ée]e\b",
        r"\bespion(?:ner|nage)?\b",
        r"\bsurveiller\b",
        r"\bflippant\b",
        r"\bmalsain\b",
        r"\bconsentement\b",
        r"\b(?:filmer\s+)?[àa]\s+l['’]insu\b",
        r"\ben\s+cachette\b",
        r"\bdiscr[èe]tement\b",
        r"\bdonn[ée]es\s+personnelles\b",
        r"\b(?:rgpd|gdpr)\b",
        r"\bdroit\s+[àa]\s+l['’]image\b",
        r"\bcacher\s+la\s+led\b",
        r"\bvoyant\s+lumineux\b",
        r"\blumi[èe]re\s+blanche\b",
    ),
    "Accessibility": (
        r"\bblind\b",
        r"\bvisually\s+impaired\b",
        r"\blow\s+vision\b",
        r"\bdeaf\b",
        r"\bhard\s+of\s+hearing\b",
        r"\bdisabilit(?:y|ies)\b",
        r"\bdisabled\b",
        r"\baccessib(?:ility|le)\b",
        r"\bbe\s+my\s+eyes\b",
        r"\bassistive\b",
        r"\b(?:live\s+)?captions?\b",
        r"\bsubtitles?\b",
        r"\baveugle\b",
        r"\bmalvoyant\w*\b",
        r"\bnon[\s-]?voyant\w*\b",
        r"\bsourd\w*\b",
        r"\bmalentendant\w*\b",
        r"\bhandicap\w*\b",
        r"\baccessibilit[ée]\b",
        r"\bsous[\s-]?titres?\b",
        r"\baide\s+visuelle\b",
    ),
    "Workplace & Public Use": (
        r"\bworkplace\b",
        r"\bat\s+work\b",
        r"\boffice\b",
        r"\bcoworker\w*\b",
        r"\b(?:job\s+)?interview\w*\b",
        r"\bmeetings?\b",
        r"\bclassroom\b",
        r"\bschool\b",
        r"\bexams?\b",
        r"\bcheat(?:ing)?\b",
        r"\bgym\b",
        r"\blocker\s+room\b",
        r"\b(?:bath|rest)room\b",
        r"\bconcert\w*\b",
        r"\bairport\b",
        r"\bdriv(?:ing|e)\b",
        r"\bcycl(?:ing|ist)\b",
        r"\bmotorcycle\b",
        r"\bin\s+public\b",
        r"\brestaurant\b",
        r"\bbanned\b",
        r"\bbanning\b",
        r"(?<!ray-)(?<!ray )\bban\b",
        r"\billegal\b",
        r"\btravail\b",
        r"\bbureau\b",
        r"\bboulot\b",
        r"\br[ée]union\w*\b",
        r"\bentretien\b",
        r"\bcoll[èe]gue\w*\b",
        r"\bpatron\b",
        r"\b[ée]cole\b",
        r"\bexamen\w*\b",
        r"\btrich(?:er|e|eur)\b",
        r"\bsalle\s+de\s+sport\b",
        r"\bvestiaire\w*\b",
        r"\btoilettes\b",
        r"\bconduire\b",
        r"\bvoiture\b",
        r"\bv[ée]lo\b",
        r"\bmoto\b",
        r"\binterdit\w*\b",
        r"\bill[ée]gal\w*\b",
        r"\ben\s+public\b",
    ),
    "AI & Translation": (
        r"\bmeta\s+ai\b",
        r"(?<!['’])\bai\b",
        r"\bia\b",
        r"\bassistant\b",
        r"\bchatgpt\b",
        r"\bllm\b",
        r"\bllama\b",
        r"\bhey\s+meta\b",
        r"\btranslat(?:e|ion|or|ing)\b",
        r"\bmultimodal\b",
        r"\bvoice\s+(?:command|control|assistant)\b",
        r"\bhud\b",
        r"\bneural\s+band\b",
        r"\bintelligence\s+artificielle\b",
        r"\btraduc(?:tion|teur)\b",
        r"\btraduire\b",
        r"\breconnaissance\b",
        r"\bcommande\s+vocale\b",
    ),
    "Price & Value": (
        r"\bprice\w*\b",
        r"\bcost\w*\b",
        r"\bexpensive\b",
        r"\bcheap(?:er)?\b",
        r"\bworth\s+(?:it|the)\b",
        r"\boverpriced\b",
        r"\bbudget\b",
        r"\bafford\w*\b",
        r"\bmoney\b",
        r"\bprescription\b",
        r"\brx\s+lens(?:es)?\b",
        r"\$\s?\d+",
        r"€\s?\d+|\d+\s?€",
        r"\b\d+\s?(?:usd|eur|euros|dollars|bucks)\b",
        r"\bprix\b",
        r"\bco[ûu]t\w*\b",
        r"\bch[èe]re?s?\b",
        r"\babordable\b",
        r"\brapport\s+qualit[ée]\b",
        r"\bvaut\s+le\s+coup\b",
        r"\bargent\b",
        r"\bverres\s+correcteurs\b",
        r"\bmutuelle\b",
        r"\bopticien\b",
        r"\brembours[ée]\w*\b",
    ),
    "Design, Battery & Hardware": (
        r"\bbatter(?:y|ies)\b",
        r"\bcharg(?:e|ing|er)\b",
        r"\bcase\b",
        r"\bdesign\b",
        r"\bstyl(?:e|ish)\b",
        r"\bheavy\b",
        r"\bweight\b",
        r"\bcomfort(?:able)?\b",
        r"\bframes?\b",
        r"\bwayfarer\b",
        r"\bskyler\b",
        r"\bheadliner\b",
        r"\boakley\b",
        r"\bcamera\b",
        r"\bvideo\s+quality\b",
        r"\b(?:1080p|3k|4k)\b",
        r"\baudio\b",
        r"\bspeakers?\b",
        r"\bsound\b",
        r"\bmic(?:rophone)?\b",
        r"\bwaterproof\b",
        r"\bipx\d\b",
        r"\btransitions?\s+lens(?:es)?\b",
        r"\blens(?:es)?\b",
        r"\bbatterie\b",
        r"\bautonomie\b",
        r"\brecharg(?:e|er)\b",
        r"\bbo[îi]tier\b",
        r"\b[ée]tui\b",
        r"\blourd\w*\b",
        r"\bpoids\b",
        r"\bconfort\w*\b",
        r"\bmonture\w*\b",
        r"\bcam[ée]ra\b",
        r"\bqualit[ée]\s+(?:vid[ée]o|photo)\b",
        r"\bhaut[\s-]?parleur\w*\b",
        r"\b[ée]tanche\b",
        r"\bverres\b",
        r"\bphotochromique\w*\b",
    ),
}

_COMPILED_THEME_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    theme: tuple(re.compile(pat, flags=re.IGNORECASE) for pat in pats)
    for theme, pats in THEME_PATTERNS.items()
}

FACT_COMMENTS_COLUMNS = [
    "comment_id",
    "video_id",
    "parent_id",
    "is_reply",
    "comment_date",
    "published_at",
    "year_month",
    "lang_clean",
    "channel_country",
    "like_count",
    "reply_count",
    "is_exact_dup",
    "sentiment_label",
    "sentiment_score",
    "sentiment_confidence",
    "prob_negative",
    "prob_neutral",
    "prob_positive",
    "primary_theme",
    "all_themes",
    "text_clean",
]

DIM_VIDEOS_COLUMNS = [
    "video_id",
    "title",
    "channel_title",
    "channel_country",
    "default_language",
    "published_at",
    "publish_date",
    "duration_sec",
    "is_short",
    "view_count",
    "like_count",
    "comment_count_reported",
    "comments_collected",
    "url",
]

DIM_DATE_COLUMNS = [
    "date",
    "year",
    "quarter",
    "month_num",
    "month_name",
    "year_month",
    "year_month_sort",
    "day_of_week",
]

BRIDGE_THEMES_COLUMNS = ["comment_id", "theme"]

SAMPLE_TO_LABEL_COLUMNS = [
    "comment_id",
    "lang_clean",
    "channel_country",
    "video_id",
    "text_clean",
    "human_label",
    "notes",
]

SAMPLE_PREDICTIONS_COLUMNS = [
    "comment_id",
    "lang_clean",
    "sentiment_label",
    "sentiment_score",
    "sentiment_confidence",
    "primary_theme",
]

CACHE_COLUMNS = [
    "comment_id",
    "prob_negative",
    "prob_neutral",
    "prob_positive",
    "sentiment_label",
    "sentiment_confidence",
    "sentiment_score",
]

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9._-]+")
_FRENCH_DIACRITICS_RE = re.compile(r"[àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ]")
_ELONGATED_CHAR_RE = re.compile(r"(.)\1{2,}", flags=re.IGNORECASE)

_FRENCH_SHORT_CUES_RE = re.compile(
    r"\b(?:"
    r"merci|bonjour|bonsoir|salut|bravo|g[ée]nial|incroyable|sympa|dommage|"
    r"magnifique|superbe|franchement|lunettes|vid[ée]o|journ[ée]e|bonne|"
    r"tr[èe]s|vraiment|beaucoup|trop\s+bien|pas\s+mal|c['’]est|j['’]adore|"
    r"j['’]aime|f[ée]licitations|oui|pour\s+la|pour\s+le|merci\s+pour"
    r")\b",
    flags=re.IGNORECASE,
)

_ENGLISH_SHORT_CUES_RE = re.compile(
    r"\b(?:"
    r"thanks|thank\s+you|awesome|amazing|love\s+(?:this|these|it|them)|"
    r"great\s+video|nice\s+video|good\s+(?:review|video)|too\s+expensive|"
    r"worth\s+it|no\s+way|definitely|so\s+cool|pretty\s+cool|need\s+these|"
    r"want\s+these|bought\s+them"
    r")\b",
    flags=re.IGNORECASE,
)

_FRENCH_STOPWORDS = frozenset(
    {
        "le", "la", "les", "un", "une", "des", "du", "de", "et", "est", "sont",
        "pour", "avec", "dans", "sur", "pas", "plus", "très", "tres", "mais",
        "que", "qui", "quoi", "je", "tu", "il", "elle", "nous", "vous", "ils",
        "elles", "mon", "ma", "mes", "ce", "cet", "cette", "ces", "c'est",
        "j'ai", "merci", "bonjour", "lunettes", "vidéo", "video", "bien",
        "trop", "aussi", "tout", "comme", "fait", "faire", "avoir", "être",
    }
)

_ENGLISH_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "this", "that", "these", "those", "are",
        "was", "were", "have", "has", "had", "not", "but", "you", "your",
        "they", "their", "from", "about", "would", "could", "should", "just",
        "like", "very", "really", "great", "good", "glasses", "review", "video",
        "love", "thanks", "what", "when", "where", "which", "how", "why",
    }
)

_EN_COUNTRIES = frozenset({"US", "GB", "CA", "AU", "NZ", "IE"})
_FR_COUNTRIES = frozenset({"FR"})


# ---------------------------------------------------------------------------
# EN/FR Language Cleaning
# ---------------------------------------------------------------------------


def build_en_fr_detector() -> Any | None:
    """Build a lingua detector restricted strictly to English and French."""
    try:
        from lingua import Language, LanguageDetectorBuilder  # type: ignore

        return LanguageDetectorBuilder.from_languages(
            Language.ENGLISH,
            Language.FRENCH,
        ).build()
    except ImportError:
        return None


def strip_urls_and_handles(text: str | None) -> str:
    """Remove URLs and @handles prior to language classification."""
    if not text:
        return ""
    cleaned = _URL_RE.sub(" ", str(text))
    cleaned = _HANDLE_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def _count_scripts(text: str) -> tuple[int, int]:
    """Return (latin_letter_count, non_latin_letter_count)."""
    latin = 0
    non_latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if "LATIN" in unicodedata.name(ch, ""):
            latin += 1
        else:
            non_latin += 1
    return latin, non_latin


def _video_language_fallback(
    video_default_language: str | None,
    channel_country: str | None,
) -> str | None:
    """Derive EN/FR fallback from video metadata (default_language -> channel_country)."""
    if video_default_language and isinstance(video_default_language, str):
        dl = video_default_language.strip().lower()
        if dl.startswith("fr"):
            return "fr"
        if dl.startswith("en"):
            return "en"
    if channel_country and isinstance(channel_country, str):
        cc = channel_country.strip().upper()
        if cc in _FR_COUNTRIES:
            return "fr"
        if cc in _EN_COUNTRIES:
            return "en"
    return None


def _lexical_en_fr_guess(text: str) -> str | None:
    """Lightweight EN/FR stopword + diacritic heuristic used when lingua is unavailable."""
    normalized = _ELONGATED_CHAR_RE.sub(r"\1", text.lower())
    tokens = re.findall(r"[a-zàâäçéèêëîïôöùûüÿœæ']+", normalized)
    fr_score = sum(1 for t in tokens if t in _FRENCH_STOPWORDS)
    en_score = sum(1 for t in tokens if t in _ENGLISH_STOPWORDS)
    if _FRENCH_DIACRITICS_RE.search(text):
        fr_score += 2
    if fr_score > en_score:
        return "fr"
    if en_score > fr_score:
        return "en"
    return None


def detect_lang_clean(
    text: str | None,
    *,
    video_default_language: str | None = None,
    channel_country: str | None = None,
    detector: Any | None = None,
) -> str:
    """Classify a comment strictly into 'en', 'fr', or 'other'.

    - Strips URLs and @handles before inspection.
    - Marks comments dominated by non-Latin scripts (Arabic/CJK/Cyrillic/Devanagari) as 'other'.
    - Recovers short French/English phrases (<20 Latin letters) via lexical/diacritic cues,
      falling back to video default_language / channel_country for emojis or ambiguous tokens.
    - Uses lingua restricted strictly to ENGLISH & FRENCH on longer Latin-script comments.
    """
    stripped = strip_urls_and_handles(text)
    latin_count, non_latin_count = _count_scripts(stripped)

    # Non-Latin script dominance -> 'other'
    if non_latin_count > 0 and (
        non_latin_count >= latin_count
        or (non_latin_count >= 3 and non_latin_count / (latin_count + non_latin_count) >= 0.4)
    ):
        return "other"

    fallback = _video_language_fallback(video_default_language, channel_country)

    # Pure emojis / digits / punctuation
    if latin_count == 0:
        return fallback or "other"

    # Short comments (< 20 Latin letters)
    if latin_count < 20:
        collapsed = _ELONGATED_CHAR_RE.sub(r"\1", stripped)
        has_fr_cue = bool(_FRENCH_SHORT_CUES_RE.search(collapsed)) or bool(
            _FRENCH_DIACRITICS_RE.search(stripped)
        )
        has_en_cue = bool(_ENGLISH_SHORT_CUES_RE.search(collapsed))

        if has_fr_cue and not has_en_cue:
            return "fr"
        if has_en_cue and not has_fr_cue:
            return "en"
        if fallback is not None:
            return fallback
        if detector is not None and latin_count >= 6:
            lang = detector.detect_language_of(collapsed)
            if lang is not None:
                iso = getattr(getattr(lang, "iso_code_639_1", None), "name", "")
                if iso and iso.lower() in ("en", "fr"):
                    return iso.lower()
        return _lexical_en_fr_guess(collapsed) or "other"

    # Longer Latin-script comments (>= 20 Latin letters)
    if detector is not None:
        lang = detector.detect_language_of(stripped)
        if lang is not None:
            iso = getattr(getattr(lang, "iso_code_639_1", None), "name", "")
            if iso and iso.lower() in ("en", "fr"):
                return iso.lower()

    return _lexical_en_fr_guess(stripped) or fallback or "en"


# ---------------------------------------------------------------------------
# Bilingual Theme Tagging
# ---------------------------------------------------------------------------


def tag_comment_themes(text: str | None) -> tuple[str, str, list[str]]:
    """Tag comment against bilingual Meta Glasses themes in priority order.

    Returns ``(primary_theme, pipe_separated_all_themes, matched_themes_list)``.
    """
    content = str(text or "")
    matched: list[str] = []
    for theme in THEME_PRIORITY[:-1]:
        patterns = _COMPILED_THEME_PATTERNS[theme]
        if any(pat.search(content) for pat in patterns):
            matched.append(theme)

    if not matched:
        matched = [THEME_PRIORITY[-1]]

    return matched[0], "|".join(matched), matched


# ---------------------------------------------------------------------------
# Sentiment Scoring (XLM-RoBERTa + Defensive id2label + Checkpointing)
# ---------------------------------------------------------------------------


def resolve_label_indices(id2label: dict[Any, str]) -> tuple[int, int, int]:
    """Defensively resolve (neg_idx, neu_idx, pos_idx) from HuggingFace id2label."""
    neg_idx: int | None = None
    neu_idx: int | None = None
    pos_idx: int | None = None

    for raw_key, raw_label in id2label.items():
        idx = int(raw_key)
        lbl = str(raw_label).strip().lower()
        if lbl in ("negative", "neg", "label_0"):
            neg_idx = idx
        elif lbl in ("neutral", "neu", "label_1"):
            neu_idx = idx
        elif lbl in ("positive", "pos", "label_2"):
            pos_idx = idx

    if neg_idx is None or neu_idx is None or pos_idx is None:
        raise ValueError(f"Could not resolve Negative/Neutral/Positive from id2label={id2label!r}")
    return neg_idx, neu_idx, pos_idx


def _finalize_score_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize probability dict into canonical sentiment columns."""
    p_neg = float(raw["prob_negative"])
    p_neu = float(raw["prob_neutral"])
    p_pos = float(raw["prob_positive"])

    probs = (p_neg, p_neu, p_pos)
    best_idx = max(range(3), key=lambda i: probs[i])
    label = raw.get("sentiment_label") or SENTIMENT_LABELS[best_idx]
    confidence = round(max(probs), 4)
    score = round(p_pos - p_neg, 4)

    return {
        "prob_negative": round(p_neg, 4),
        "prob_neutral": round(p_neu, 4),
        "prob_positive": round(p_pos, 4),
        "sentiment_label": label,
        "sentiment_confidence": confidence,
        "sentiment_score": score,
    }


def make_hf_scorer(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    max_length: int = 128,
    logger: logging.Logger | None = None,
) -> Callable[[list[str]], list[dict[str, Any]]]:
    """Create a CPU-optimized HuggingFace XLM-RoBERTa batch scorer function."""
    import torch  # type: ignore
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    log = logger or logging.getLogger("analyze_sentiment")
    num_threads = min(8, os.cpu_count() or 4)
    torch.set_num_threads(num_threads)
    log.info("Loading sentiment model %s (CPU threads=%d)...", model_name, num_threads)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    neg_idx, neu_idx, pos_idx = resolve_label_indices(model.config.id2label)

    def _score_batch(texts: list[str]) -> list[dict[str, Any]]:
        if not texts:
            return []
        # Sort by length for faster CPU padding, then restore input order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        ordered_texts = [texts[i] for i in order]
        ordered_results: list[dict[str, Any]] = []

        with torch.inference_mode():
            for start in range(0, len(ordered_texts), batch_size):
                chunk = ordered_texts[start : start + batch_size]
                encoded = tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                logits = model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                for row_probs in probs:
                    ordered_results.append(
                        _finalize_score_record(
                            {
                                "prob_negative": row_probs[neg_idx],
                                "prob_neutral": row_probs[neu_idx],
                                "prob_positive": row_probs[pos_idx],
                            }
                        )
                    )

        restored: list[dict[str, Any]] = [{}] * len(texts)
        for sorted_pos, orig_idx in enumerate(order):
            restored[orig_idx] = ordered_results[sorted_pos]
        return restored

    return _score_batch


# ---------------------------------------------------------------------------
# Table I/O & Crash-Safe Checkpointing
# ---------------------------------------------------------------------------


def _read_dataframe(path: Path) -> pd.DataFrame:
    """Read a Parquet or CSV table (falling back to sibling .csv if .parquet unavailable)."""
    if path.suffix.lower() == ".parquet":
        if path.exists():
            try:
                return pd.read_parquet(path)
            except ImportError:
                csv_alt = path.with_suffix(".csv")
                if csv_alt.exists():
                    return pd.read_csv(csv_alt, encoding="utf-8-sig")
                raise
        csv_alt = path.with_suffix(".csv")
        if csv_alt.exists():
            return pd.read_csv(csv_alt, encoding="utf-8-sig")
        raise FileNotFoundError(f"Input file not found: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def _write_parquet_safe(df: pd.DataFrame, path: Path, logger: logging.Logger) -> bool:
    """Write DataFrame to Parquet (returns False cleanly if pyarrow is missing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False, engine="pyarrow")
        return True
    except ImportError:
        logger.warning(
            "pyarrow not installed; skipping Parquet export for %s (CSV still written).",
            path.name,
        )
        return False


def _load_sentiment_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load cached comment_id -> sentiment row dict from Parquet (or CSV fallback)."""
    df: pd.DataFrame | None = None
    if cache_path.exists():
        try:
            df = pd.read_parquet(cache_path)
        except ImportError:
            pass
    csv_fallback = cache_path.with_suffix(".csv")
    if df is None and csv_fallback.exists():
        df = pd.read_csv(csv_fallback, encoding="utf-8-sig")

    if df is None or df.empty:
        return {}

    cache: dict[str, dict[str, Any]] = {}
    for rec in df.to_dict(orient="records"):
        cid = str(rec.get("comment_id", ""))
        if cid:
            cache[cid] = {col: rec.get(col) for col in CACHE_COLUMNS}
    return cache


def _save_sentiment_cache(
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    logger: logging.Logger,
) -> Path:
    """Atomically persist sentiment cache to Parquet (or CSV fallback if pyarrow missing)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(cache.values())
    df = pd.DataFrame(rows, columns=CACHE_COLUMNS)
    try:
        tmp_path = cache_path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, index=False, engine="pyarrow")
        tmp_path.replace(cache_path)
        return cache_path
    except ImportError:
        csv_fallback = cache_path.with_suffix(".csv")
        logger.warning(
            "pyarrow not installed; saving sentiment checkpoint to %s.", csv_fallback.name
        )
        tmp_csv = csv_fallback.with_suffix(".csv.tmp")
        df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
        tmp_csv.replace(csv_fallback)
        return csv_fallback


# ---------------------------------------------------------------------------
# Star Schema Builders & Blind Stratified Validation Sampler
# ---------------------------------------------------------------------------


def build_dim_date(comment_dates: list[str]) -> list[dict[str, Any]]:
    """Build contiguous daily dim_date table from min(comment_date) to max(comment_date)."""
    valid_dates: list[date] = []
    for ds in comment_dates:
        if ds and isinstance(ds, str) and len(ds) >= 10:
            try:
                valid_dates.append(date.fromisoformat(ds[:10]))
            except ValueError:
                continue

    if not valid_dates:
        return []

    start = min(valid_dates)
    end = max(valid_dates)
    rows: list[dict[str, Any]] = []
    cur = start
    while cur <= end:
        quarter = f"Q{(cur.month - 1) // 3 + 1}"
        rows.append(
            {
                "date": cur.isoformat(),
                "year": cur.year,
                "quarter": quarter,
                "month_num": cur.month,
                "month_name": cur.strftime("%B"),
                "year_month": cur.strftime("%Y-%m"),
                "year_month_sort": cur.year * 100 + cur.month,
                "day_of_week": cur.strftime("%A"),
            }
        )
        cur += timedelta(days=1)
    return rows


def build_blind_validation_sample(
    fact_rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    min_text_len: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create a blind stratified 100-comment validation sample (50 en + 50 fr).

    Target per language: 17 Negative, 17 Neutral, 16 Positive from non-duplicate comments
    with ``len(text_clean) >= min_text_len``. Backfills within language if a stratum has
    fewer rows than target. Returns ``(sample_to_label_rows, sample_prediction_rows)``.
    """
    rng = random.Random(seed)
    eligible = [
        r
        for r in fact_rows
        if not bool(r.get("is_exact_dup"))
        and len(str(r.get("text_clean") or "")) >= min_text_len
        and r.get("lang_clean") in ("en", "fr")
    ]

    quotas = {"Negative": 17, "Neutral": 17, "Positive": 16}
    selected: list[dict[str, Any]] = []

    for lang in ("en", "fr"):
        lang_pool = [r for r in eligible if r["lang_clean"] == lang]
        picked_ids: set[str] = set()
        lang_picked: list[dict[str, Any]] = []

        for label, target_n in quotas.items():
            stratum = [r for r in lang_pool if r.get("sentiment_label") == label]
            stratum.sort(key=lambda r: str(r["comment_id"]))
            rng.shuffle(stratum)
            chosen = stratum[:target_n]
            for item in chosen:
                picked_ids.add(str(item["comment_id"]))
                lang_picked.append(item)

        # Backfill within the same language if any sentiment stratum was short
        shortfall = 50 - len(lang_picked)
        if shortfall > 0:
            leftovers = [r for r in lang_pool if str(r["comment_id"]) not in picked_ids]
            leftovers.sort(key=lambda r: str(r["comment_id"]))
            rng.shuffle(leftovers)
            lang_picked.extend(leftovers[:shortfall])

        selected.extend(lang_picked)

    # Shuffle combined list so human labeler is blind to model sentiment grouping
    rng.shuffle(selected)

    to_label: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for r in selected:
        to_label.append(
            {
                "comment_id": r["comment_id"],
                "lang_clean": r["lang_clean"],
                "channel_country": r.get("channel_country"),
                "video_id": r["video_id"],
                "text_clean": r["text_clean"],
                "human_label": "",
                "notes": "",
            }
        )
        predictions.append(
            {
                "comment_id": r["comment_id"],
                "lang_clean": r["lang_clean"],
                "sentiment_label": r["sentiment_label"],
                "sentiment_score": r["sentiment_score"],
                "sentiment_confidence": r["sentiment_confidence"],
                "primary_theme": r["primary_theme"],
            }
        )

    return to_label, predictions


# ---------------------------------------------------------------------------
# Main Pipeline Orchestrator
# ---------------------------------------------------------------------------


def _export_star_table(
    rows: list[dict[str, Any]],
    columns: list[str],
    out_dir: Path,
    stem: str,
    logger: logging.Logger,
) -> dict[str, str | None]:
    csv_path = out_dir / f"{stem}.csv"
    parquet_path = out_dir / f"{stem}.parquet"
    write_excel_safe_csv(rows, columns, csv_path, formula_protection=True)
    df = pd.DataFrame(rows, columns=columns)
    parquet_ok = _write_parquet_safe(df, parquet_path, logger)
    return {
        "csv": str(csv_path),
        "parquet": str(parquet_path) if parquet_ok else None,
    }


def _clean_nullable_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s if s else None


def _clean_int(val: Any, default: int | None = 0) -> int | None:
    if val is None or (isinstance(val, float) and pd.isna(val)) or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _clean_bool(val: Any) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(int(val))
    return str(val).strip().lower() in ("1", "true", "yes")


def run_sentiment_pipeline(
    *,
    comments_path: str | Path | None = None,
    videos_path: str | Path | None = None,
    powerbi_dir: str | Path | None = None,
    validation_dir: str | Path | None = None,
    cache_path: str | Path | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    max_length: int = 128,
    checkpoint_every: int = 2000,
    include_other_langs: bool = False,
    limit: int | None = None,
    seed: int = 42,
    scorer_fn: Callable[[list[str]], list[dict[str, Any]]] | None = None,
    lang_detector: Any | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run EN/FR language cleaning, sentiment scoring, theme tagging, and Star Schema export."""
    log = logger if logger is not None else logging.getLogger("analyze_sentiment")

    c_path = Path(comments_path) if comments_path is not None else (DATA_PROCESSED_DIR / "comments.parquet")
    v_path = Path(videos_path) if videos_path is not None else (DATA_PROCESSED_DIR / "videos.parquet")
    pbi_dir = Path(powerbi_dir) if powerbi_dir is not None else DATA_POWERBI_DIR
    val_dir = Path(validation_dir) if validation_dir is not None else DATA_VALIDATION_DIR
    c_cache = (
        Path(cache_path)
        if cache_path is not None
        else (get_local_work_dir() / "sentiment_cache.parquet")
    )

    pbi_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    comments_df = _read_dataframe(c_path)
    videos_df = _read_dataframe(v_path)

    # Index video metadata for language/country fallback and dim_videos
    video_by_id: dict[str, dict[str, Any]] = {}
    for rec in videos_df.to_dict(orient="records"):
        vid = _clean_nullable_str(rec.get("video_id"))
        if vid:
            video_by_id[vid] = rec

    detector = lang_detector if lang_detector is not None else build_en_fr_detector()
    if detector is None:
        log.warning("lingua-language-detector not installed; using lexical EN/FR fallback.")

    # Step 1: Clean EN/FR language and filter rows
    prepared: list[dict[str, Any]] = []
    lang_counts_all: dict[str, int] = {"en": 0, "fr": 0, "other": 0}

    for rec in comments_df.to_dict(orient="records"):
        cid = _clean_nullable_str(rec.get("comment_id"))
        vid = _clean_nullable_str(rec.get("video_id"))
        if not cid or not vid:
            continue

        text_clean = _clean_nullable_str(rec.get("text_clean")) or _clean_nullable_str(
            rec.get("text_raw")
        ) or ""
        vmeta = video_by_id.get(vid, {})
        channel_country = _clean_nullable_str(rec.get("channel_country")) or _clean_nullable_str(
            vmeta.get("channel_country")
        )
        default_lang = _clean_nullable_str(vmeta.get("default_language"))

        lang_clean = detect_lang_clean(
            text_clean,
            video_default_language=default_lang,
            channel_country=channel_country,
            detector=detector,
        )
        lang_counts_all[lang_clean] = lang_counts_all.get(lang_clean, 0) + 1

        if not include_other_langs and lang_clean not in ("en", "fr"):
            continue

        published_at = _clean_nullable_str(rec.get("published_at")) or ""
        comment_date = published_at[:10] if len(published_at) >= 10 else ""
        year_month = published_at[:7] if len(published_at) >= 7 else ""

        prepared.append(
            {
                "comment_id": cid,
                "video_id": vid,
                "parent_id": _clean_nullable_str(rec.get("parent_id")),
                "is_reply": _clean_bool(rec.get("is_reply")),
                "comment_date": comment_date,
                "published_at": published_at,
                "year_month": year_month,
                "lang_clean": lang_clean,
                "channel_country": channel_country,
                "like_count": _clean_int(rec.get("like_count"), 0) or 0,
                "reply_count": _clean_int(rec.get("reply_count"), 0),
                "is_exact_dup": _clean_bool(rec.get("is_exact_dup")),
                "text_clean": text_clean,
            }
        )

    if limit is not None and limit > 0:
        prepared = prepared[:limit]

    log.info(
        "Prepared %d comments (all detected counts: %s; include_other_langs=%s).",
        len(prepared),
        lang_counts_all,
        include_other_langs,
    )

    # Step 2: Checkpointed sentiment scoring
    cache = _load_sentiment_cache(c_cache)
    pending = [row for row in prepared if row["comment_id"] not in cache]
    cached_hits = len(prepared) - len(pending)
    log.info(
        "Sentiment cache hits: %d | Pending to score: %d",
        cached_hits,
        len(pending),
    )

    if pending:
        active_scorer = (
            scorer_fn
            if scorer_fn is not None
            else make_hf_scorer(
                model_name=model_name,
                batch_size=batch_size,
                max_length=max_length,
                logger=log,
            )
        )

        # Sort pending by length for faster batching
        pending_sorted = sorted(pending, key=lambda r: len(r["text_clean"]))
        step = max(1, int(checkpoint_every))
        for start in range(0, len(pending_sorted), step):
            chunk = pending_sorted[start : start + step]
            texts = [r["text_clean"] for r in chunk]
            raw_scores = active_scorer(texts)
            if len(raw_scores) != len(chunk):
                raise RuntimeError(
                    f"scorer_fn returned {len(raw_scores)} items for {len(chunk)} inputs."
                )
            for row, raw_score in zip(chunk, raw_scores):
                finalized = _finalize_score_record(raw_score)
                cache[row["comment_id"]] = {"comment_id": row["comment_id"], **finalized}

            _save_sentiment_cache(cache, c_cache, log)
            log.info(
                "Scored & checkpointed %d / %d pending comments.",
                min(start + step, len(pending_sorted)),
                len(pending_sorted),
            )

    # Step 3: Merge sentiment + bilingual themes -> fact_comments & bridge_comment_themes
    fact_rows: list[dict[str, Any]] = []
    bridge_rows: list[dict[str, Any]] = []
    sentiment_counts: dict[str, int] = {"Negative": 0, "Neutral": 0, "Positive": 0}
    theme_counts: dict[str, int] = {}

    for row in prepared:
        score = cache[row["comment_id"]]
        primary_theme, all_themes, matched_list = tag_comment_themes(row["text_clean"])
        fact_row = {
            **row,
            "sentiment_label": score["sentiment_label"],
            "sentiment_score": score["sentiment_score"],
            "sentiment_confidence": score["sentiment_confidence"],
            "prob_negative": score["prob_negative"],
            "prob_neutral": score["prob_neutral"],
            "prob_positive": score["prob_positive"],
            "primary_theme": primary_theme,
            "all_themes": all_themes,
        }
        fact_rows.append(fact_row)

        lbl = str(score["sentiment_label"])
        sentiment_counts[lbl] = sentiment_counts.get(lbl, 0) + 1
        theme_counts[primary_theme] = theme_counts.get(primary_theme, 0) + 1

        for theme in matched_list:
            bridge_rows.append({"comment_id": row["comment_id"], "theme": theme})

    # Step 4: Build dim_videos (filtered strictly to video_ids in fact_comments) & dim_date
    active_video_ids = {r["video_id"] for r in fact_rows}
    dim_video_rows: list[dict[str, Any]] = []
    for vid in sorted(active_video_ids):
        v = video_by_id.get(vid, {})
        pub_at = _clean_nullable_str(v.get("published_at")) or ""
        dim_video_rows.append(
            {
                "video_id": vid,
                "title": _clean_nullable_str(v.get("title")) or "",
                "channel_title": _clean_nullable_str(v.get("channel_title")),
                "channel_country": _clean_nullable_str(v.get("channel_country")),
                "default_language": _clean_nullable_str(v.get("default_language")),
                "published_at": pub_at,
                "publish_date": pub_at[:10] if len(pub_at) >= 10 else "",
                "duration_sec": _clean_int(v.get("duration_sec"), None),
                "is_short": _clean_bool(v.get("is_short")),
                "view_count": _clean_int(v.get("view_count"), None),
                "like_count": _clean_int(v.get("like_count"), None),
                "comment_count_reported": _clean_int(v.get("comment_count_reported"), None),
                "comments_collected": _clean_int(v.get("comments_collected"), 0),
                "url": _clean_nullable_str(v.get("url"))
                or f"https://www.youtube.com/watch?v={vid}",
            }
        )

    dim_date_rows = build_dim_date([r["comment_date"] for r in fact_rows])

    # Step 5: Export Star Schema (Parquet + Excel-safe CSV)
    exports = {
        "fact_comments": _export_star_table(
            fact_rows, FACT_COMMENTS_COLUMNS, pbi_dir, "fact_comments", log
        ),
        "dim_videos": _export_star_table(
            dim_video_rows, DIM_VIDEOS_COLUMNS, pbi_dir, "dim_videos", log
        ),
        "dim_date": _export_star_table(
            dim_date_rows, DIM_DATE_COLUMNS, pbi_dir, "dim_date", log
        ),
        "bridge_comment_themes": _export_star_table(
            bridge_rows, BRIDGE_THEMES_COLUMNS, pbi_dir, "bridge_comment_themes", log
        ),
    }

    # Step 6: Export blind stratified 100-comment validation sample
    to_label_rows, pred_rows = build_blind_validation_sample(fact_rows, seed=seed)
    sample_to_label_path = val_dir / "sample_to_label.csv"
    sample_preds_path = val_dir / "sample_model_predictions.csv"
    write_excel_safe_csv(
        to_label_rows, SAMPLE_TO_LABEL_COLUMNS, sample_to_label_path, formula_protection=True
    )
    write_excel_safe_csv(
        pred_rows, SAMPLE_PREDICTIONS_COLUMNS, sample_preds_path, formula_protection=True
    )

    summary = {
        "comments_scored_total": len(fact_rows),
        "cache_hits": cached_hits,
        "newly_scored": len(pending),
        "lang_counts_all": lang_counts_all,
        "sentiment_counts": sentiment_counts,
        "primary_theme_counts": theme_counts,
        "dim_videos_count": len(dim_video_rows),
        "dim_date_count": len(dim_date_rows),
        "bridge_theme_rows": len(bridge_rows),
        "validation_sample_count": len(to_label_rows),
        "exports": exports,
        "validation_files": {
            "sample_to_label": str(sample_to_label_path),
            "sample_model_predictions": str(sample_preds_path),
        },
    }

    _print_summary(summary)
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    print("\n=== Meta Glasses Sentiment & Theme Analysis Summary ===")
    print(
        f"Comments exported    : {summary['comments_scored_total']} "
        f"(cache_hits={summary['cache_hits']}, newly_scored={summary['newly_scored']})"
    )
    print(f"Language detection   : {summary['lang_counts_all']}")
    print(f"Sentiment breakdown  : {summary['sentiment_counts']}")
    print(f"Primary themes       : {summary['primary_theme_counts']}")
    print(
        f"Star Schema tables   : dim_videos={summary['dim_videos_count']}, "
        f"dim_date={summary['dim_date_count']}, "
        f"bridge_comment_themes={summary['bridge_theme_rows']}"
    )
    print(f"Validation sample    : {summary['validation_sample_count']} rows -> {summary['validation_files']['sample_to_label']}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multilingual (EN+FR) sentiment & theme analysis and export Power BI Star Schema."
    )
    parser.add_argument(
        "--comments",
        default=str(DATA_PROCESSED_DIR / "comments.parquet"),
        help="Path to cleaned comments Parquet/CSV (default: data/processed/comments.parquet).",
    )
    parser.add_argument(
        "--videos",
        default=str(DATA_PROCESSED_DIR / "videos.parquet"),
        help="Path to cleaned videos Parquet/CSV (default: data/processed/videos.parquet).",
    )
    parser.add_argument(
        "--powerbi-dir",
        default=str(DATA_POWERBI_DIR),
        help="Output directory for Power BI Star Schema tables (default: data/powerbi).",
    )
    parser.add_argument(
        "--validation-dir",
        default=str(DATA_VALIDATION_DIR),
        help="Output directory for blind validation CSVs (default: data/validation).",
    )
    parser.add_argument(
        "--cache-path",
        default=None,
        help="Override local sentiment checkpoint cache path (default: %%LOCALAPPDATA%%\\yt_meta_glasses\\sentiment_cache.parquet).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"HuggingFace sentiment model ID (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size (default: 64).")
    parser.add_argument("--max-length", type=int, default=128, help="Tokenizer max sequence length (default: 128).")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=2000,
        help="Flush cache to disk every N newly scored comments (default: 2000).",
    )
    parser.add_argument(
        "--include-other-langs",
        action="store_true",
        help="Include comments classified as 'other' in addition to 'en' and 'fr'.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of comments to score (useful for quick smoke tests).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for validation sampling (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = setup_logging("analyze_sentiment")
    run_sentiment_pipeline(
        comments_path=args.comments,
        videos_path=args.videos,
        powerbi_dir=args.powerbi_dir,
        validation_dir=args.validation_dir,
        cache_path=args.cache_path,
        model_name=args.model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        checkpoint_every=args.checkpoint_every,
        include_other_langs=args.include_other_langs,
        limit=args.limit,
        seed=args.seed,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
