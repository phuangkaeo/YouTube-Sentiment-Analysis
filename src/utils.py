"""Shared utilities for the YouTube Meta Glasses comment collection pipeline.

Provides configuration and .env loading, OneDrive-safe SQLite initialization and
UPSERT helpers, dual-bucket YouTube Data API v3 quota tracking (America/Los_Angeles
midnight reset), HMAC-SHA256 author hashing, append-only JSONL logging, exponential
backoff, ISO-8601 duration parsing, video relevance filtering, and Excel-safe CSV
export helpers.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import logging
import os
import random
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "queries.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_STATE_DIR = PROJECT_ROOT / "data" / "state"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"

VALID_SCRAPE_STATUSES = frozenset(
    {
        "pending",
        "in_progress",
        "done",
        "disabled",
        "skipped_kids",
        "unavailable",
        "failed",
    }
)

CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Environment, Paths, Config & Logging
# ---------------------------------------------------------------------------


def load_env(env_path: str | Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load key=value pairs from .env into os.environ (stdlib fallback if python-dotenv missing)."""
    target = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    loaded: dict[str, str] = {}
    if not target.exists():
        return loaded

    try:
        from dotenv import dotenv_values, load_dotenv  # type: ignore

        load_dotenv(dotenv_path=target, override=override)
        for k, v in dotenv_values(dotenv_path=target).items():
            if k and v is not None:
                loaded[k] = v
        return loaded
    except ImportError:
        pass

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            loaded[key] = val
            if override or key not in os.environ:
                os.environ[key] = val
    return loaded


def get_local_work_dir() -> Path:
    """Return a non-OneDrive local working directory for active SQLite/venv files."""
    load_env()
    raw = os.environ.get("LOCAL_WORK_DIR", "").strip()
    if raw:
        expanded = os.path.expandvars(os.path.expanduser(raw))
        path = Path(expanded)
    else:
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            path = Path(local_appdata) / "yt_meta_glasses"
        else:
            path = Path.home() / ".local" / "share" / "yt_meta_glasses"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_sqlite_path(override: str | Path | None = None) -> Path:
    """Return active SQLite path (defaults to %LOCALAPPDATA%\\yt_meta_glasses\\pipeline.sqlite)."""
    if override is not None:
        p = Path(os.path.expandvars(os.path.expanduser(str(override))))
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    load_env()
    env_override = os.environ.get("SQLITE_PATH", "").strip()
    if env_override:
        p = Path(os.path.expandvars(os.path.expanduser(env_override)))
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return get_local_work_dir() / "pipeline.sqlite"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML pipeline configuration from config/queries.yaml."""
    import yaml  # Lazy import so stdlib-only callers/tests can import utils without PyYAML

    target = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML configuration in {target}")
    return data


def get_api_key(env_path: str | Path | None = None) -> str:
    """Retrieve YOUTUBE_API_KEY from environment/.env."""
    load_env(env_path)
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "YOUTUBE_API_KEY is not set. Copy config/.env.example to .env and add your API key."
        )
    return key


def get_author_hash_salt(env_path: str | Path | None = None) -> str:
    """Retrieve AUTHOR_HASH_SALT from environment/.env."""
    load_env(env_path)
    salt = os.environ.get("AUTHOR_HASH_SALT", "").strip()
    if not salt:
        raise ValueError(
            "AUTHOR_HASH_SALT is not set. Generate one with: "
            'python -c "import secrets; print(secrets.token_hex(32))"'
        )
    return salt


def setup_logging(
    name: str = "pipeline",
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure console + timestamped file logging under logs/."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger

    target_dir = Path(log_dir) if log_dir is not None else LOGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_file = target_dir / f"run_{name}_{stamp}.log"

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Time & Timezone Helpers (Pacific Time Midnight Reset)
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format (YYYY-MM-DDTHH:MM:SSZ)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _us_pacific_dst_bounds_utc(year: int) -> tuple[datetime, datetime]:
    """Compute US Pacific DST start/end in UTC (post-2007 rules: 2nd Sun Mar -> 1st Sun Nov)."""
    # 2nd Sunday of March at 02:00 PST (UTC-8) => 10:00 UTC
    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    days_to_sun_mar = (6 - mar1.weekday()) % 7
    second_sun_mar = mar1 + timedelta(days=days_to_sun_mar + 7)
    dst_start_utc = second_sun_mar.replace(hour=10, minute=0, second=0, microsecond=0)

    # 1st Sunday of November at 02:00 PDT (UTC-7) => 09:00 UTC
    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    days_to_sun_nov = (6 - nov1.weekday()) % 7
    first_sun_nov = nov1 + timedelta(days=days_to_sun_nov)
    dst_end_utc = first_sun_nov.replace(hour=9, minute=0, second=0, microsecond=0)

    return dst_start_utc, dst_end_utc


def pacific_date_str(now: datetime | None = None) -> str:
    """Return YYYY-MM-DD in America/Los_Angeles (handles Windows missing tzdata gracefully)."""
    dt = now if now is not None else datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    try:
        pt_tz = ZoneInfo("America/Los_Angeles")
        return dt.astimezone(pt_tz).strftime("%Y-%m-%d")
    except ZoneInfoNotFoundError:
        dst_start, dst_end = _us_pacific_dst_bounds_utc(dt.year)
        offset = timedelta(hours=-7) if (dst_start <= dt < dst_end) else timedelta(hours=-8)
        return (dt + offset).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# SQLite Schema, Connections, UPSERTs & Snapshot Backup
# ---------------------------------------------------------------------------


def get_db_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open an OneDrive-safe SQLite connection (journal_mode=DELETE, busy_timeout=10000)."""
    target = get_sqlite_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute("PRAGMA busy_timeout=10000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create normalized pipeline tables and indexes if they do not exist."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS videos (
            video_id TEXT PRIMARY KEY,
            url TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            channel_id TEXT,
            channel_title TEXT,
            channel_country TEXT,
            published_at TEXT NOT NULL,
            duration_sec INTEGER,
            is_short INTEGER,
            made_for_kids INTEGER,
            category_id TEXT,
            default_language TEXT,
            view_count INTEGER,
            like_count INTEGER,
            comment_count_reported INTEGER,
            comments_disabled INTEGER NOT NULL DEFAULT 0,
            matched_queries TEXT NOT NULL DEFAULT '[]',
            relevance_passed INTEGER NOT NULL DEFAULT 0,
            scrape_status TEXT NOT NULL DEFAULT 'pending',
            next_page_token TEXT,
            comments_collected INTEGER NOT NULL DEFAULT 0,
            collection_source TEXT NOT NULL DEFAULT 'youtube_api_v3',
            discovered_at TEXT NOT NULL,
            scraped_at TEXT
        );

        CREATE TABLE IF NOT EXISTS comments (
            comment_id TEXT PRIMARY KEY,
            video_id TEXT NOT NULL,
            parent_id TEXT,
            is_reply INTEGER NOT NULL DEFAULT 0,
            text_raw TEXT NOT NULL,
            text_clean TEXT,
            like_count INTEGER NOT NULL DEFAULT 0,
            reply_count INTEGER,
            replies_fetched INTEGER NOT NULL DEFAULT 0,
            replies_next_page_token TEXT,
            published_at TEXT,
            published_at_raw TEXT,
            timestamp_is_approximate INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT,
            author_hash TEXT,
            is_author_channel_owner INTEGER,
            is_pinned INTEGER,
            detected_lang TEXT,
            collection_source TEXT NOT NULL DEFAULT 'youtube_api_v3',
            scraped_at TEXT NOT NULL,
            FOREIGN KEY (video_id) REFERENCES videos(video_id)
        );

        CREATE TABLE IF NOT EXISTS quota_usage (
            pt_date TEXT PRIMARY KEY,
            search_calls INTEGER NOT NULL DEFAULT 0,
            general_units INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_videos_status
            ON videos(relevance_passed, scrape_status);
        CREATE INDEX IF NOT EXISTS idx_videos_channel_id
            ON videos(channel_id);
        CREATE INDEX IF NOT EXISTS idx_comments_video_id
            ON comments(video_id);
        CREATE INDEX IF NOT EXISTS idx_comments_parent_id
            ON comments(parent_id);
        CREATE INDEX IF NOT EXISTS idx_comments_pending_replies
            ON comments(is_reply, replies_fetched);
        """
    )

    # Safe live-DB migration for existing databases created before channel_country existed
    existing_video_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(videos)").fetchall()
    }
    if "channel_country" not in existing_video_cols:
        conn.execute("ALTER TABLE videos ADD COLUMN channel_country TEXT;")

    conn.commit()


def _bool_to_int(val: Any) -> int | None:
    if val is None:
        return None
    return 1 if bool(val) else 0


def merge_matched_queries(
    existing_json: str | None,
    new_entries: Iterable[dict[str, Any]] | str | None,
) -> str:
    """Merge and deduplicate matched_queries [{query, sort}] provenance entries."""
    combined: list[dict[str, Any]] = []
    for source in (existing_json, new_entries):
        if not source:
            continue
        if isinstance(source, str):
            try:
                parsed = json.loads(source)
            except json.JSONDecodeError:
                continue
        else:
            parsed = list(source)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    combined.append(item)

    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for item in combined:
        q = str(item.get("query", ""))
        s = str(item.get("sort", ""))
        key = (q, s)
        if key not in seen:
            seen.add(key)
            deduped.append({"query": q, "sort": s})
    deduped.sort(key=lambda d: (d["query"], d["sort"]))
    return json.dumps(deduped, ensure_ascii=False)


def upsert_video(
    conn: sqlite3.Connection,
    video: dict[str, Any],
    *,
    commit: bool = True,
) -> None:
    """Idempotently insert or update a video row while preserving scrape progress & merging provenance."""
    video_id = video["video_id"]
    existing = conn.execute(
        "SELECT matched_queries, scrape_status, next_page_token, comments_collected, "
        "discovered_at, scraped_at FROM videos WHERE video_id = ?",
        (video_id,),
    ).fetchone()

    merged_queries = merge_matched_queries(
        existing["matched_queries"] if existing else None,
        video.get("matched_queries", []),
    )

    incoming_status = video.get("scrape_status", "pending")
    if incoming_status not in VALID_SCRAPE_STATUSES:
        raise ValueError(f"Invalid scrape_status: {incoming_status}")

    if existing is not None:
        # Preserve active/terminal scrape progress unless still pending
        existing_status = existing["scrape_status"]
        if existing_status in ("in_progress", "done", "disabled", "unavailable"):
            final_status = existing_status
        else:
            final_status = incoming_status
        next_page_token = existing["next_page_token"]
        comments_collected = existing["comments_collected"]
        discovered_at = existing["discovered_at"]
        scraped_at = existing["scraped_at"]
    else:
        final_status = incoming_status
        next_page_token = video.get("next_page_token")
        comments_collected = int(video.get("comments_collected", 0) or 0)
        discovered_at = video.get("discovered_at") or utc_now_iso()
        scraped_at = video.get("scraped_at")

    raw_country = video.get("channel_country")
    channel_country = (
        str(raw_country).strip().upper()
        if isinstance(raw_country, str) and raw_country.strip()
        else None
    )

    conn.execute(
        """
        INSERT INTO videos (
            video_id, url, title, description, channel_id, channel_title,
            channel_country, published_at, duration_sec, is_short, made_for_kids,
            category_id, default_language, view_count, like_count,
            comment_count_reported, comments_disabled, matched_queries,
            relevance_passed, scrape_status, next_page_token,
            comments_collected, collection_source, discovered_at, scraped_at
        ) VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?
        )
        ON CONFLICT(video_id) DO UPDATE SET
            url = excluded.url,
            title = excluded.title,
            description = excluded.description,
            channel_id = excluded.channel_id,
            channel_title = excluded.channel_title,
            channel_country = COALESCE(excluded.channel_country, videos.channel_country),
            published_at = excluded.published_at,
            duration_sec = excluded.duration_sec,
            is_short = excluded.is_short,
            made_for_kids = excluded.made_for_kids,
            category_id = excluded.category_id,
            default_language = excluded.default_language,
            view_count = excluded.view_count,
            like_count = excluded.like_count,
            comment_count_reported = excluded.comment_count_reported,
            comments_disabled = MAX(videos.comments_disabled, excluded.comments_disabled),
            matched_queries = excluded.matched_queries,
            relevance_passed = excluded.relevance_passed,
            scrape_status = excluded.scrape_status,
            collection_source = excluded.collection_source
        """,
        (
            video_id,
            video.get("url") or f"https://www.youtube.com/watch?v={video_id}",
            video["title"],
            video.get("description"),
            video.get("channel_id"),
            video.get("channel_title"),
            channel_country,
            video["published_at"],
            video.get("duration_sec"),
            _bool_to_int(video.get("is_short")),
            _bool_to_int(video.get("made_for_kids")),
            video.get("category_id"),
            video.get("default_language"),
            video.get("view_count"),
            video.get("like_count"),
            video.get("comment_count_reported"),
            1 if video.get("comments_disabled") else 0,
            merged_queries,
            1 if video.get("relevance_passed") else 0,
            final_status,
            next_page_token,
            comments_collected,
            video.get("collection_source", "youtube_api_v3"),
            discovered_at,
            scraped_at,
        ),
    )
    if commit:
        conn.commit()


def upsert_comments(
    conn: sqlite3.Connection,
    comments: Iterable[dict[str, Any]],
    *,
    commit: bool = False,
) -> int:
    """Batch idempotent UPSERT of comment/reply rows on comment_id."""
    rows: list[tuple[Any, ...]] = []
    for c in comments:
        parent_id = c.get("parent_id")
        is_reply = 1 if (c.get("is_reply") or parent_id is not None) else 0
        rows.append(
            (
                c["comment_id"],
                c["video_id"],
                parent_id,
                is_reply,
                c["text_raw"],
                c.get("text_clean"),
                int(c.get("like_count", 0) or 0),
                c.get("reply_count"),
                1 if c.get("replies_fetched") else 0,
                c.get("replies_next_page_token"),
                c.get("published_at"),
                c.get("published_at_raw"),
                1 if c.get("timestamp_is_approximate") else 0,
                c.get("updated_at"),
                c.get("author_hash"),
                _bool_to_int(c.get("is_author_channel_owner")),
                _bool_to_int(c.get("is_pinned")),
                c.get("detected_lang"),
                c.get("collection_source", "youtube_api_v3"),
                c.get("scraped_at") or utc_now_iso(),
            )
        )

    if not rows:
        return 0

    conn.executemany(
        """
        INSERT INTO comments (
            comment_id, video_id, parent_id, is_reply, text_raw, text_clean,
            like_count, reply_count, replies_fetched, replies_next_page_token,
            published_at, published_at_raw, timestamp_is_approximate,
            updated_at, author_hash, is_author_channel_owner, is_pinned,
            detected_lang, collection_source, scraped_at
        ) VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?
        )
        ON CONFLICT(comment_id) DO UPDATE SET
            text_raw = excluded.text_raw,
            text_clean = COALESCE(excluded.text_clean, comments.text_clean),
            like_count = excluded.like_count,
            reply_count = COALESCE(excluded.reply_count, comments.reply_count),
            replies_fetched = CASE
                WHEN comments.replies_fetched = 1
                     AND COALESCE(excluded.reply_count, 0) <= COALESCE(comments.reply_count, 0)
                THEN 1
                ELSE excluded.replies_fetched
            END,
            replies_next_page_token = COALESCE(
                comments.replies_next_page_token, excluded.replies_next_page_token
            ),
            published_at = COALESCE(excluded.published_at, comments.published_at),
            published_at_raw = COALESCE(excluded.published_at_raw, comments.published_at_raw),
            timestamp_is_approximate = excluded.timestamp_is_approximate,
            updated_at = COALESCE(excluded.updated_at, comments.updated_at),
            author_hash = COALESCE(excluded.author_hash, comments.author_hash),
            is_author_channel_owner = COALESCE(
                excluded.is_author_channel_owner, comments.is_author_channel_owner
            ),
            is_pinned = COALESCE(excluded.is_pinned, comments.is_pinned),
            detected_lang = COALESCE(excluded.detected_lang, comments.detected_lang),
            scraped_at = excluded.scraped_at
        """,
        rows,
    )
    if commit:
        conn.commit()
    return len(rows)


def update_video_scrape_progress(
    conn: sqlite3.Connection,
    video_id: str,
    *,
    scrape_status: str,
    next_page_token: str | None = None,
    comments_collected: int | None = None,
    comments_disabled: bool | None = None,
    scraped_at: str | None = None,
    commit: bool = True,
) -> None:
    """Atomically update video pagination cursor and scrape status."""
    if scrape_status not in VALID_SCRAPE_STATUSES:
        raise ValueError(f"Invalid scrape_status: {scrape_status}")

    if comments_collected is None:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM comments WHERE video_id = ?", (video_id,)
        ).fetchone()
        comments_collected = int(row["cnt"]) if row else 0

    fields = [
        "scrape_status = ?",
        "next_page_token = ?",
        "comments_collected = ?",
    ]
    params: list[Any] = [scrape_status, next_page_token, comments_collected]

    if comments_disabled is not None:
        fields.append("comments_disabled = ?")
        params.append(1 if comments_disabled else 0)
    if scraped_at is not None:
        fields.append("scraped_at = ?")
        params.append(scraped_at)

    params.append(video_id)
    conn.execute(f"UPDATE videos SET {', '.join(fields)} WHERE video_id = ?", params)
    if commit:
        conn.commit()


def update_comment_reply_progress(
    conn: sqlite3.Connection,
    comment_id: str,
    *,
    replies_fetched: bool,
    replies_next_page_token: str | None = None,
    commit: bool = True,
) -> None:
    """Update deep-reply pagination cursor and completion flag on a top-level comment."""
    conn.execute(
        """
        UPDATE comments
        SET replies_fetched = ?, replies_next_page_token = ?
        WHERE comment_id = ?
        """,
        (1 if replies_fetched else 0, replies_next_page_token, comment_id),
    )
    if commit:
        conn.commit()


def update_channel_countries(
    conn: sqlite3.Connection,
    channel_country_map: dict[str, str | None],
    *,
    commit: bool = True,
) -> int:
    """Update videos.channel_country by channel_id for non-empty ISO country codes.

    Returns total number of video rows updated. Entries with None/blank country are
    skipped so existing non-null countries are never wiped.
    """
    updated_rows = 0
    for channel_id, country in channel_country_map.items():
        if not channel_id or not isinstance(country, str) or not country.strip():
            continue
        norm_country = country.strip().upper()
        cur = conn.execute(
            "UPDATE videos SET channel_country = ? WHERE channel_id = ?",
            (norm_country, channel_id),
        )
        if cur.rowcount and cur.rowcount > 0:
            updated_rows += cur.rowcount
    if commit:
        conn.commit()
    return updated_rows


def copy_sqlite_snapshot(
    src_path: str | Path,
    dest_path: str | Path | None = None,
) -> Path:
    """Safely copy active SQLite DB to data/state/pipeline.sqlite using SQLite online backup."""
    src = Path(src_path)
    dst = Path(dest_path) if dest_path is not None else (DATA_STATE_DIR / "pipeline.sqlite")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return dst

    with closing(sqlite3.connect(str(src), timeout=15.0)) as src_conn:
        with closing(sqlite3.connect(str(dst), timeout=15.0)) as dst_conn:
            dst_conn.execute("PRAGMA journal_mode=DELETE;")
            src_conn.backup(dst_conn)
            dst_conn.commit()
    return dst


# ---------------------------------------------------------------------------
# Dual Quota Tracker (Bucketed & Legacy Shared)
# ---------------------------------------------------------------------------


class QuotaExceededError(RuntimeError):
    """Raised when local daily quota ceiling would be exceeded."""


class QuotaTracker:
    """Track YouTube Data API v3 daily quota usage with America/Los_Angeles midnight reset.

    Supports two modes:
      - ``bucketed`` (2025-2026 default): 100 search.list calls/day (dedicated bucket)
        + 10,000 general units/day (videos.list, commentThreads.list, comments.list).
      - ``legacy_shared``: search.list costs 100 units from the shared 10,000-unit pool
        AND still respects search_daily_ceiling.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        quota_mode: str = "bucketed",
        search_daily_ceiling: int = 95,
        general_daily_ceiling: int = 9500,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if quota_mode not in ("bucketed", "legacy_shared"):
            raise ValueError(f"Unsupported quota_mode: {quota_mode}")
        self.conn = conn
        self.quota_mode = quota_mode
        self.search_daily_ceiling = int(search_daily_ceiling)
        self.general_daily_ceiling = int(general_daily_ceiling)
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    def _today_pt(self) -> str:
        return pacific_date_str(self._now_fn())

    def get_usage(self, pt_date: str | None = None) -> dict[str, Any]:
        day = pt_date or self._today_pt()
        row = self.conn.execute(
            "SELECT pt_date, search_calls, general_units, updated_at "
            "FROM quota_usage WHERE pt_date = ?",
            (day,),
        ).fetchone()
        if row is None:
            return {
                "pt_date": day,
                "search_calls": 0,
                "general_units": 0,
                "updated_at": None,
            }
        return {
            "pt_date": row["pt_date"],
            "search_calls": int(row["search_calls"]),
            "general_units": int(row["general_units"]),
            "updated_at": row["updated_at"],
        }

    def can_spend_search(self, calls: int = 1) -> bool:
        usage = self.get_usage()
        if usage["search_calls"] + calls > self.search_daily_ceiling:
            return False
        if self.quota_mode == "legacy_shared":
            if usage["general_units"] + (calls * 100) > self.general_daily_ceiling:
                return False
        return True

    def can_spend_general(self, units: int = 1) -> bool:
        usage = self.get_usage()
        return usage["general_units"] + units <= self.general_daily_ceiling

    def ensure_search_budget(self, calls: int = 1) -> None:
        if not self.can_spend_search(calls):
            usage = self.get_usage()
            raise QuotaExceededError(
                f"Local search quota ceiling reached for PT {usage['pt_date']}: "
                f"search_calls={usage['search_calls']}/{self.search_daily_ceiling}, "
                f"general_units={usage['general_units']}/{self.general_daily_ceiling} "
                f"(mode={self.quota_mode})."
            )

    def ensure_general_budget(self, units: int = 1) -> None:
        if not self.can_spend_general(units):
            usage = self.get_usage()
            raise QuotaExceededError(
                f"Local general quota ceiling reached for PT {usage['pt_date']}: "
                f"general_units={usage['general_units']}/{self.general_daily_ceiling} "
                f"(mode={self.quota_mode})."
            )

    def record_search(self, calls: int = 1) -> dict[str, Any]:
        day = self._today_pt()
        general_delta = calls * 100 if self.quota_mode == "legacy_shared" else 0
        now_iso = utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO quota_usage (pt_date, search_calls, general_units, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(pt_date) DO UPDATE SET
                search_calls = quota_usage.search_calls + excluded.search_calls,
                general_units = quota_usage.general_units + excluded.general_units,
                updated_at = excluded.updated_at
            """,
            (day, int(calls), int(general_delta), now_iso),
        )
        self.conn.commit()
        return self.get_usage(day)

    def record_general(self, units: int = 1) -> dict[str, Any]:
        day = self._today_pt()
        now_iso = utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO quota_usage (pt_date, search_calls, general_units, updated_at)
            VALUES (?, 0, ?, ?)
            ON CONFLICT(pt_date) DO UPDATE SET
                general_units = quota_usage.general_units + excluded.general_units,
                updated_at = excluded.updated_at
            """,
            (day, int(units), now_iso),
        )
        self.conn.commit()
        return self.get_usage(day)


# ---------------------------------------------------------------------------
# Privacy Hashing, JSONL Writer, Duration & Backoff
# ---------------------------------------------------------------------------


def hash_author(author_id: str | None, salt: str) -> str | None:
    """Return a 24-hex-char HMAC-SHA256 hash of author_id (or None if missing)."""
    if author_id is None:
        return None
    cleaned = str(author_id).strip()
    if not cleaned:
        return None
    if not salt:
        raise ValueError("salt must be non-empty for author hashing")
    digest = hmac.new(
        salt.encode("utf-8"),
        cleaned.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:24]


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append one JSON object as a single line and flush immediately (crash-safe)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


_ISO_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


def parse_iso8601_duration(duration: str | None) -> int | None:
    """Parse YouTube ISO-8601 duration (e.g., 'PT1H2M3S', 'PT58S') into integer seconds."""
    if not duration or not isinstance(duration, str):
        return None
    match = _ISO_DURATION_RE.match(duration.strip())
    if not match:
        return None
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    if all(match.group(k) is None for k in ("days", "hours", "minutes", "seconds")):
        return None
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def is_short_video(
    duration_sec: int | None,
    title: str = "",
    description: str = "",
    tags: list[str] | None = None,
) -> bool:
    """Heuristic Shorts detection (<=60s, or <=180s with #shorts tag)."""
    if duration_sec is None:
        return False
    if duration_sec <= 60:
        return True
    if duration_sec <= 180:
        blob = " ".join([title or "", description or "", " ".join(tags or [])]).lower()
        if re.search(r"#shorts?\b", blob):
            return True
    return False


def extract_http_error_info(exc: Exception) -> tuple[int | None, str | None]:
    """Extract (http_status, api_reason) from googleapiclient HttpError or compatible mock."""
    status: int | None = None
    reason: str | None = None

    resp = getattr(exc, "resp", None)
    if resp is not None:
        raw_status = getattr(resp, "status", None)
        if raw_status is not None:
            try:
                status = int(raw_status)
            except (TypeError, ValueError):
                status = None
    if status is None:
        raw_status = getattr(exc, "status_code", None)
        if raw_status is not None:
            try:
                status = int(raw_status)
            except (TypeError, ValueError):
                status = None

    content = getattr(exc, "content", None)
    if content:
        try:
            text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else str(content)
            payload = json.loads(text)
            errors = payload.get("error", {}).get("errors", [])
            if errors and isinstance(errors, list):
                reason = errors[0].get("reason")
        except (ValueError, AttributeError, TypeError):
            pass

    if reason is None:
        reason = getattr(exc, "reason_code", None)

    return status, reason


def call_with_backoff(
    fn: Callable[[], _T],
    *,
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    retryable_statuses: tuple[int, ...] = (429, 500, 502, 503, 504),
    sleep_fn: Callable[[float], None] = time.sleep,
) -> _T:
    """Execute fn() with exponential backoff + jitter on transient HTTP errors."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            status, _reason = extract_http_error_info(exc)
            if status in retryable_statuses and attempt < max_retries:
                delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0.0, 1.0)
                sleep_fn(delay)
                attempt += 1
                continue
            raise


# ---------------------------------------------------------------------------
# Video Relevance / Noise Filtering
# ---------------------------------------------------------------------------

DEFAULT_NOISE_FILTER_CFG: dict[str, Any] = {
    "exact_product_patterns": [
        r"\bray[\s-]?ban\s+meta\b",
        r"\bmeta\s+ray[\s-]?ban\b",
        r"\bmeta\s+(?:smart|ai)\s+glasses\b",
        r"\bmeta\s+glasses\b",
        r"\boakley\s+meta\b",
        r"\bmeta\s+orion\b",
        r"\bproject\s+orion\b.*\b(?:glasses|ar|eyewear)\b",
        r"\bmeta\s+neural\s+band\b",
        r"\blunettes\s+(?:connect[ée]es\s+)?(?:ray[\s-]?ban\s+)?meta\b",
        r"\bray[\s-]?ban\s+stories\b",
    ],
    "eyewear_anchors": [
        r"\bglasses\b",
        r"\bsmart\s+glasses\b",
        r"\bsunglasses\b",
        r"\beyewear\b",
        r"\bray[\s-]?ban\b",
        r"\bwayfarer\b",
        r"\bskyler\b",
        r"\bheadliner\b",
        r"\boakley\b",
        r"\bhstn\b",
        r"\borion\b",
        r"\blunettes\b",
        r"\bneural\s+band\b",
    ],
    "meta_anchors": [
        r"\bmeta\b",
        r"\bray[\s-]?ban\s+meta\b",
        r"\bmeta\s+ray[\s-]?ban\b",
        r"\bfacebook\b",
        r"\bzuckerberg\b",
        r"\bmeta\s+ai\b",
        r"\bproject\s+orion\b",
        r"\bmeta\s+orion\b",
    ],
    "smart_feature_anchors": [
        r"\bray[\s-]?ban\s+meta\b",
        r"\bmeta\s+ray[\s-]?ban\b",
        r"\bsmart\b",
        r"\bai\b",
        r"\bia\b",
        r"\bcam[ée]ra\b",
        r"\bspeaker\b",
        r"\bbluetooth\b",
        r"\bdisplay\b",
        r"\bstories\b",
        r"\bneural\b",
        r"\blivestream\b",
        r"\bhands[\s-]?free\b",
        r"\bconnect[ée]es\b",
    ],
    "gaming_category_ids": ["20"],
    "gaming_exclude_patterns": [
        r"\btier\s+list\b",
        r"\bloadout\b",
        r"\bpatch\s+notes\b",
        r"\bmeta\s+build\b",
        r"\bmeta\s+deck\b",
        r"\bwarzone\b",
        r"\bvalorant\b",
        r"\bfortnite\b",
        r"\belden\s+ring\b",
        r"\bleague\s+of\s+legends\b",
        r"\bcall\s+of\s+duty\b",
        r"\bapex\s+legends\b",
    ],
    "vr_exclude_patterns": [
        r"\bmeta\s+quest\b",
        r"\bquest\s+(?:2|3|3s|pro)\b",
        r"\boculus\b",
    ],
}


def _matches_any(patterns: Iterable[str], text: str) -> bool:
    for pat in patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True
    return False


def evaluate_video_relevance(
    title: str,
    description: str = "",
    tags: list[str] | None = None,
    category_id: str | None = None,
    filter_cfg: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Screen a video's metadata against Meta Glasses dual-anchor + negative exclusion rules.

    Returns ``(passed, reason)``.
    """
    cfg = {**DEFAULT_NOISE_FILTER_CFG, **(filter_cfg or {})}
    title_text = title or ""
    full_text = " ".join([title_text, description or "", " ".join(tags or [])])

    exact_in_title = _matches_any(cfg["exact_product_patterns"], title_text)
    exact_anywhere = exact_in_title or _matches_any(cfg["exact_product_patterns"], full_text)

    has_eyewear = _matches_any(cfg["eyewear_anchors"], full_text)
    has_meta = _matches_any(cfg["meta_anchors"], full_text)

    if not (has_eyewear and has_meta) and not exact_anywhere:
        return False, "missing_dual_anchor"

    gaming_cats = {str(c) for c in cfg.get("gaming_category_ids", ["20"])}
    if category_id is not None and str(category_id) in gaming_cats and not exact_in_title:
        return False, "gaming_category"

    if _matches_any(cfg["gaming_exclude_patterns"], full_text) and not exact_in_title:
        return False, "gaming_keywords"

    if _matches_any(cfg["vr_exclude_patterns"], full_text) and not exact_in_title:
        # Allow VR comparison videos only if eyewear appears in the title itself
        if not _matches_any(cfg["eyewear_anchors"], title_text):
            return False, "pure_vr_headset"

    # Drop plain non-smart Ray-Ban fashion/sunglasses reviews lacking smart/Meta-eyewear cues
    if re.search(r"\bray[\s-]?ban\b", full_text, flags=re.IGNORECASE):
        if not _matches_any(cfg["smart_feature_anchors"], full_text):
            return False, "non_smart_rayban"

    return True, "passed"


# ---------------------------------------------------------------------------
# Excel-Safe CSV Helpers (UTF-8-SIG + QUOTE_ALL + Formula Neutralization)
# ---------------------------------------------------------------------------


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize Excel CSV formula injection prefixes (=, +, -, @, \\t, \\r) on strings."""
    if isinstance(value, str) and value and value[0] in CSV_FORMULA_PREFIXES:
        return "'" + value
    return value


def write_excel_safe_csv(
    rows: Iterable[dict[str, Any]],
    fieldnames: list[str],
    output_path: str | Path,
    *,
    formula_protection: bool = True,
) -> int:
    """Write rows to a Windows Excel-safe UTF-8-SIG CSV with QUOTE_ALL."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
            quoting=csv.QUOTE_ALL,
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            if formula_protection:
                safe_row = {k: sanitize_csv_cell(row.get(k)) for k in fieldnames}
            else:
                safe_row = {k: row.get(k) for k in fieldnames}
            writer.writerow(safe_row)
            count += 1
    return count
