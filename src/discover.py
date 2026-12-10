"""Phase 1: Video discovery, metadata enrichment, and noise filtering via YouTube Data API v3.

Runs configured Meta Glasses query tiers x sort orders (relevance, viewCount, date) with
optional regionCode targeting, deduplicates video IDs with merged query provenance,
enriches video metadata in batches of 50 via videos.list, enriches channel_country in
batches of 50 via channels.list (during discovery or standalone backfill), applies
dual-anchor + negative exclusion noise filters, checkpoints raw payloads to JSONL + SQLite,
and exports an Excel-safe discovery_audit.csv.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

# Support running both as `python -m src.discover` and `python src/discover.py`
if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src import utils  # noqa: E402

AUDIT_CSV_FIELDS = [
    "video_id",
    "url",
    "title",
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
    "relevance_passed",
    "filter_reason",
    "scrape_status",
    "matched_queries",
]


def build_youtube_client(api_key: str) -> Any:
    """Create a YouTube Data API v3 client (lazy import keeps stdlib-only tests lightweight)."""
    from googleapiclient.discovery import build  # type: ignore

    return build("youtube", "v3", developerKey=api_key, cache_discovery=False)


def _safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_region_code(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip().upper()
    return cleaned if cleaned else None


def _parse_tiers_arg(
    raw_tiers: str | None,
    config: dict[str, Any],
    *,
    allow_empty: bool = False,
) -> list[int]:
    discovery_cfg = config.get("discovery", {})
    if raw_tiers is not None:
        tiers = [int(part.strip()) for part in raw_tiers.split(",") if part.strip()]
        if not tiers and not allow_empty:
            raise ValueError("--tiers must contain at least one integer tier")
        return tiers
    default_tiers = discovery_cfg.get("default_tiers", [1, 2])
    return [int(t) for t in default_tiers]


def collect_queries_for_tiers(config: dict[str, Any], tiers: Iterable[int]) -> list[str]:
    """Return deduplicated query list preserving tier order."""
    query_tiers = config.get("discovery", {}).get("query_tiers", {})
    queries: list[str] = []
    seen: set[str] = set()
    for tier in tiers:
        # YAML keys may be parsed as int or str depending on formatting
        tier_queries = query_tiers.get(tier)
        if tier_queries is None:
            tier_queries = query_tiers.get(str(tier), [])
        for q in tier_queries or []:
            q_str = str(q).strip()
            if q_str and q_str not in seen:
                seen.add(q_str)
                queries.append(q_str)
    return queries


def _chunked(items: list[str], size: int) -> Iterable[list[str]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def _search_page(
    youtube: Any,
    *,
    query: str,
    order: str,
    max_results: int,
    published_after: str | None,
    published_before: str | None,
    relevance_language: str | None,
    region_code: str | None,
    page_token: str | None,
    sleep_fn: Callable[[float], None],
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "order": order,
        "maxResults": max_results,
    }
    if published_after:
        params["publishedAfter"] = published_after
    if published_before:
        params["publishedBefore"] = published_before
    if relevance_language:
        params["relevanceLanguage"] = relevance_language
    if region_code:
        params["regionCode"] = region_code
    if page_token:
        params["pageToken"] = page_token

    return utils.call_with_backoff(
        lambda: youtube.search().list(**params).execute(),
        sleep_fn=sleep_fn,
    )


def _fetch_videos_batch(
    youtube: Any,
    video_ids: list[str],
    *,
    sleep_fn: Callable[[float], None],
) -> dict[str, Any]:
    return utils.call_with_backoff(
        lambda: youtube.videos()
        .list(
            part="snippet,statistics,contentDetails,status",
            id=",".join(video_ids),
            maxResults=len(video_ids),
        )
        .execute(),
        sleep_fn=sleep_fn,
    )


def _fetch_channels_batch(
    youtube: Any,
    channel_ids: list[str],
    *,
    sleep_fn: Callable[[float], None],
) -> dict[str, Any]:
    return utils.call_with_backoff(
        lambda: youtube.channels()
        .list(
            part="snippet",
            id=",".join(channel_ids),
            maxResults=50,
        )
        .execute(),
        sleep_fn=sleep_fn,
    )


def fetch_channel_countries(
    youtube: Any,
    channel_ids: Iterable[str],
    quota_tracker: utils.QuotaTracker,
    *,
    raw_jsonl_path: str | Path | None = None,
    logger: logging.Logger | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    stats: dict[str, Any] | None = None,
) -> dict[str, str | None]:
    """Fetch ISO 2-letter country codes for unique channel IDs via channels.list (50/batch).

    Costs 1 general quota unit per batch of up to 50 channel IDs. Maps each queried
    channel_id to its upper-case ISO 2-letter snippet.country or None if absent.
    """
    log = logger or logging.getLogger("discover")
    unique_ids = sorted(
        {str(cid).strip() for cid in channel_ids if cid is not None and str(cid).strip()}
    )
    country_map: dict[str, str | None] = {}
    if not unique_ids:
        return country_map

    for batch_ids in _chunked(unique_ids, 50):
        try:
            quota_tracker.ensure_general_budget(1)
        except utils.QuotaExceededError as exc:
            log.warning("Stopping channels.list enrichment cleanly: %s", exc)
            if stats is not None:
                stats["quota_stopped"] = True
            break

        try:
            response = _fetch_channels_batch(youtube, batch_ids, sleep_fn=sleep_fn)
        except Exception as exc:
            status, reason = utils.extract_http_error_info(exc)
            if status == 403 and reason in ("quotaExceeded", "dailyLimitExceeded"):
                log.warning(
                    "YouTube API returned 403 %s during channels.list; stopping cleanly.",
                    reason,
                )
                if stats is not None:
                    stats["quota_stopped"] = True
                break
            quota_tracker.record_general(1)
            if stats is not None:
                stats["channel_batches_made"] = stats.get("channel_batches_made", 0) + 1
            log.error(
                "channels.list batch failed for %d IDs (status=%s reason=%s): %s",
                len(batch_ids),
                status,
                reason,
                exc,
            )
            continue

        quota_tracker.record_general(1)
        if stats is not None:
            stats["channel_batches_made"] = stats.get("channel_batches_made", 0) + 1

        if raw_jsonl_path is not None:
            utils.append_jsonl(
                raw_jsonl_path,
                {
                    "record_type": "channels_list_batch",
                    "fetched_at": utils.utc_now_iso(),
                    "requested_ids": batch_ids,
                    "response": response,
                },
            )

        for item in response.get("items") or []:
            cid = str(item.get("id") or "").strip()
            if not cid:
                continue
            raw_country = (item.get("snippet") or {}).get("country")
            country_map[cid] = _normalize_region_code(raw_country)

        for cid in batch_ids:
            country_map.setdefault(cid, None)

    return country_map


def backfill_channel_countries(
    youtube: Any,
    conn: Any,
    quota_tracker: utils.QuotaTracker,
    *,
    raw_jsonl_path: str | Path | None = None,
    logger: logging.Logger | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Query SQLite for channels with NULL channel_country and backfill via channels.list."""
    log = logger or logging.getLogger("discover")
    rows = conn.execute(
        "SELECT DISTINCT channel_id FROM videos "
        "WHERE channel_id IS NOT NULL AND TRIM(channel_id) != '' "
        "AND channel_country IS NULL "
        "ORDER BY channel_id ASC"
    ).fetchall()
    missing_ids = [str(r["channel_id"]) for r in rows]

    stats: dict[str, Any] = {"channel_batches_made": 0, "quota_stopped": False}
    if not missing_ids:
        log.info("No channels missing channel_country in SQLite.")
        return {
            "channels_missing": 0,
            "channels_resolved": 0,
            "videos_updated": 0,
            "channel_batches_made": 0,
            "quota_stopped": False,
        }

    log.info(
        "Backfilling channel_country for %d distinct channel(s) (~%d channels.list calls).",
        len(missing_ids),
        math.ceil(len(missing_ids) / 50),
    )
    country_map = fetch_channel_countries(
        youtube,
        missing_ids,
        quota_tracker,
        raw_jsonl_path=raw_jsonl_path,
        logger=log,
        sleep_fn=sleep_fn,
        stats=stats,
    )
    videos_updated = utils.update_channel_countries(conn, country_map, commit=True)
    channels_resolved = sum(1 for v in country_map.values() if v)
    log.info(
        "Channel country backfill complete: missing=%d, resolved=%d, videos_updated=%d, batches=%d.",
        len(missing_ids),
        channels_resolved,
        videos_updated,
        stats["channel_batches_made"],
    )
    return {
        "channels_missing": len(missing_ids),
        "channels_resolved": channels_resolved,
        "videos_updated": videos_updated,
        "channel_batches_made": stats["channel_batches_made"],
        "quota_stopped": stats["quota_stopped"],
    }


def _load_known_channel_countries(conn: Any, channel_ids: Iterable[str]) -> dict[str, str]:
    unique_ids = sorted({str(cid).strip() for cid in channel_ids if cid and str(cid).strip()})
    known: dict[str, str] = {}
    for batch in _chunked(unique_ids, 500):
        placeholders = ",".join("?" for _ in batch)
        rows = conn.execute(
            f"SELECT DISTINCT channel_id, channel_country FROM videos "
            f"WHERE channel_id IN ({placeholders}) AND channel_country IS NOT NULL",
            batch,
        ).fetchall()
        for r in rows:
            if r["channel_id"] and r["channel_country"]:
                known[str(r["channel_id"])] = str(r["channel_country"])
    return known


def build_video_record(
    item: dict[str, Any],
    *,
    matched_queries: list[dict[str, str]],
    config: dict[str, Any],
    channel_country: str | None = None,
    discovered_at: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Normalize a videos.list API item into the videos table schema + filter_reason."""
    video_id = str(item["id"])
    snippet = item.get("snippet") or {}
    stats = item.get("statistics") or {}
    content_details = item.get("contentDetails") or {}
    status = item.get("status") or {}

    title = str(snippet.get("title") or "")
    description = str(snippet.get("description") or "")
    tags = snippet.get("tags") or []
    category_id = str(snippet["categoryId"]) if snippet.get("categoryId") is not None else None
    default_language = snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage")
    published_at = str(snippet.get("publishedAt") or utils.utc_now_iso())

    duration_sec = utils.parse_iso8601_duration(content_details.get("duration"))
    is_short = utils.is_short_video(duration_sec, title, description, tags)

    made_for_kids_raw = status.get("madeForKids")
    made_for_kids = bool(made_for_kids_raw) if made_for_kids_raw is not None else False

    view_count = _safe_int(stats.get("viewCount"))
    like_count = _safe_int(stats.get("likeCount"))
    has_comment_count = "commentCount" in stats and stats.get("commentCount") is not None
    comment_count_reported = _safe_int(stats.get("commentCount")) if has_comment_count else None
    comments_disabled = not has_comment_count

    # 1. Dual-anchor + negative exclusion noise filter
    filter_cfg = config.get("noise_filter") or {}
    passed, reason = utils.evaluate_video_relevance(
        title=title,
        description=description,
        tags=tags,
        category_id=category_id,
        filter_cfg=filter_cfg,
    )

    # 2. Configurable inclusion thresholds
    thresholds = config.get("thresholds") or {}
    min_views = _safe_int(thresholds.get("min_views"))
    min_comments = _safe_int(thresholds.get("min_comments"))
    include_shorts = bool(thresholds.get("include_shorts", True))

    if passed and not include_shorts and is_short:
        passed = False
        reason = "shorts_excluded"
    if passed and min_views is not None and view_count is not None and view_count < min_views:
        passed = False
        reason = "below_min_views"
    if (
        passed
        and min_comments is not None
        and comment_count_reported is not None
        and comment_count_reported < min_comments
    ):
        passed = False
        reason = "below_min_comments"

    # 3. Initial scrape_status assignment
    if made_for_kids:
        scrape_status = "skipped_kids"
        if passed:
            reason = "skipped_made_for_kids"
    elif comments_disabled:
        scrape_status = "disabled"
        if passed:
            reason = "comments_disabled"
    else:
        scrape_status = "pending"

    record = {
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "title": title,
        "description": description,
        "channel_id": snippet.get("channelId"),
        "channel_title": snippet.get("channelTitle"),
        "channel_country": _normalize_region_code(channel_country),
        "published_at": published_at,
        "duration_sec": duration_sec,
        "is_short": is_short,
        "made_for_kids": made_for_kids,
        "category_id": category_id,
        "default_language": default_language,
        "view_count": view_count,
        "like_count": like_count,
        "comment_count_reported": comment_count_reported,
        "comments_disabled": comments_disabled,
        "matched_queries": matched_queries,
        "relevance_passed": passed,
        "scrape_status": scrape_status,
        "collection_source": config.get("collection", {}).get("source", "youtube_api_v3"),
        "discovered_at": discovered_at or utils.utc_now_iso(),
    }
    return record, reason


def run_discovery(
    youtube: Any,
    conn: Any,
    config: dict[str, Any],
    *,
    tiers: list[int] | None = None,
    max_pages: int | None = None,
    region_code: str | None = None,
    backfill_channel_country: bool = False,
    backfill_only: bool = False,
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    dry_run: bool = False,
    logger: logging.Logger | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute Phase 1 discovery, enrichment, channel country lookup, filtering, and audit CSV."""
    log = logger or logging.getLogger("discover")
    collection_cfg = config.get("collection") or {}
    discovery_cfg = config.get("discovery") or {}
    export_cfg = config.get("export") or {}

    if backfill_only:
        selected_tiers: list[int] = []
    elif tiers is not None:
        selected_tiers = [int(t) for t in tiers]
    else:
        selected_tiers = [int(t) for t in discovery_cfg.get("default_tiers", [1, 2])]

    queries = collect_queries_for_tiers(config, selected_tiers) if selected_tiers else []
    sort_orders = [str(s) for s in discovery_cfg.get("sort_orders", ["relevance", "viewCount", "date"])]
    pages_per_combo = int(
        max_pages if max_pages is not None else discovery_cfg.get("max_search_pages_per_combo", 2)
    )
    search_max_results = min(50, max(1, int(discovery_cfg.get("search_max_results", 50))))
    published_after = discovery_cfg.get("published_after")
    published_before = discovery_cfg.get("published_before")
    relevance_language = discovery_cfg.get("relevance_language")
    effective_region_code = _normalize_region_code(
        region_code if region_code is not None else discovery_cfg.get("region_code")
    )

    quota = utils.QuotaTracker(
        conn,
        quota_mode=str(collection_cfg.get("quota_mode", "bucketed")),
        search_daily_ceiling=int(collection_cfg.get("search_daily_ceiling", 95)),
        general_daily_ceiling=int(collection_cfg.get("general_daily_ceiling", 9500)),
    )

    combos = [(q, s) for q in queries for s in sort_orders]
    planned_max_search_calls = len(combos) * pages_per_combo
    usage_before = quota.get_usage()

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "tiers": selected_tiers,
        "region_code": effective_region_code,
        "backfill_channel_country": bool(backfill_channel_country or backfill_only),
        "backfill_only": bool(backfill_only),
        "queries_count": len(queries),
        "combos_count": len(combos),
        "planned_max_search_calls": planned_max_search_calls,
        "search_calls_made": 0,
        "video_batches_made": 0,
        "channel_batches_made": 0,
        "channels_resolved": 0,
        "videos_country_updated": 0,
        "unique_candidates": 0,
        "enriched_videos": 0,
        "passed_videos": 0,
        "skipped_kids": 0,
        "disabled_videos": 0,
        "filtered_out": 0,
        "quota_stopped": False,
        "audit_csv_path": None,
        "quota_before": usage_before,
        "quota_after": usage_before,
    }

    if dry_run:
        missing_channels = 0
        if backfill_channel_country or backfill_only:
            row = conn.execute(
                "SELECT COUNT(DISTINCT channel_id) AS cnt FROM videos "
                "WHERE channel_id IS NOT NULL AND TRIM(channel_id) != '' "
                "AND channel_country IS NULL"
            ).fetchone()
            missing_channels = int(row["cnt"]) if row else 0
            summary["channels_missing_country"] = missing_channels
            summary["planned_channel_batches"] = math.ceil(missing_channels / 50)
        log.info(
            "DRY RUN: tiers=%s, region_code=%s, %d queries x %d sorts x %d max pages = up to %d "
            "search.list calls; backfill_channels=%d (~%d calls) "
            "(PT %s usage: search=%d/%d, general=%d/%d, mode=%s)",
            selected_tiers,
            effective_region_code,
            len(queries),
            len(sort_orders),
            pages_per_combo,
            planned_max_search_calls,
            missing_channels,
            math.ceil(missing_channels / 50) if missing_channels else 0,
            usage_before["pt_date"],
            usage_before["search_calls"],
            quota.search_daily_ceiling,
            usage_before["general_units"],
            quota.general_daily_ceiling,
            quota.quota_mode,
        )
        return summary

    if youtube is None:
        raise ValueError("youtube client is required when dry_run=False")

    target_raw_dir = Path(raw_dir) if raw_dir is not None else utils.DATA_RAW_DIR
    target_processed_dir = Path(processed_dir) if processed_dir is not None else utils.DATA_PROCESSED_DIR
    date_stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    raw_jsonl_path = target_raw_dir / f"discovery_{date_stamp}.jsonl"

    # Candidate map: video_id -> list of {"query": q, "sort": s}
    candidates: dict[str, list[dict[str, str]]] = {}

    # 1. Search discovery across query x sort combos (skipped if backfill_only / empty tiers)
    for query, sort_order in combos:
        page_token: str | None = None
        seen_tokens: set[str] = set()

        for page_num in range(1, pages_per_combo + 1):
            try:
                quota.ensure_search_budget(1)
            except utils.QuotaExceededError as exc:
                log.warning("Stopping search discovery cleanly: %s", exc)
                summary["quota_stopped"] = True
                break

            try:
                response = _search_page(
                    youtube,
                    query=query,
                    order=sort_order,
                    max_results=search_max_results,
                    published_after=published_after,
                    published_before=published_before,
                    relevance_language=relevance_language,
                    region_code=effective_region_code,
                    page_token=page_token,
                    sleep_fn=sleep_fn,
                )
            except Exception as exc:
                status, reason = utils.extract_http_error_info(exc)
                if status == 403 and reason in ("quotaExceeded", "dailyLimitExceeded"):
                    log.warning(
                        "YouTube API returned 403 %s during search.list; stopping search cleanly.",
                        reason,
                    )
                    summary["quota_stopped"] = True
                    break
                # Non-quota errors still consume 1 call unit on YouTube API
                quota.record_search(1)
                summary["search_calls_made"] += 1
                log.error(
                    "search.list failed for query=%r sort=%s page=%d (status=%s reason=%s): %s",
                    query,
                    sort_order,
                    page_num,
                    status,
                    reason,
                    exc,
                )
                break

            quota.record_search(1)
            summary["search_calls_made"] += 1

            utils.append_jsonl(
                raw_jsonl_path,
                {
                    "record_type": "search_list_page",
                    "fetched_at": utils.utc_now_iso(),
                    "query": query,
                    "sort": sort_order,
                    "region_code": effective_region_code,
                    "page": page_num,
                    "response": response,
                },
            )

            items = response.get("items") or []
            for item in items:
                vid = (item.get("id") or {}).get("videoId")
                if not vid:
                    continue
                vid_str = str(vid)
                entries = candidates.setdefault(vid_str, [])
                pair = {"query": query, "sort": sort_order}
                if pair not in entries:
                    entries.append(pair)

            next_token = response.get("nextPageToken")
            if not next_token:
                break
            if next_token == page_token or next_token in seen_tokens:
                log.warning(
                    "Detected repeated nextPageToken=%r for query=%r sort=%s; ending pagination.",
                    next_token,
                    query,
                    sort_order,
                )
                break
            seen_tokens.add(next_token)
            page_token = next_token

        if summary["quota_stopped"]:
            break

    candidate_ids = sorted(candidates.keys())
    summary["unique_candidates"] = len(candidate_ids)
    if combos:
        log.info(
            "Search discovery finished: %d search.list calls, %d unique candidate video IDs.",
            summary["search_calls_made"],
            len(candidate_ids),
        )

    # 2. Enrich candidate videos via videos.list in batches of 50 (1 general unit/batch)
    audit_rows: list[dict[str, Any]] = []
    discovered_at = utils.utc_now_iso()

    for batch_ids in _chunked(candidate_ids, 50):
        try:
            quota.ensure_general_budget(1)
        except utils.QuotaExceededError as exc:
            log.warning("Stopping videos.list enrichment cleanly: %s", exc)
            summary["quota_stopped"] = True
            break

        try:
            response = _fetch_videos_batch(youtube, batch_ids, sleep_fn=sleep_fn)
        except Exception as exc:
            status, reason = utils.extract_http_error_info(exc)
            if status == 403 and reason in ("quotaExceeded", "dailyLimitExceeded"):
                log.warning(
                    "YouTube API returned 403 %s during videos.list; stopping enrichment cleanly.",
                    reason,
                )
                summary["quota_stopped"] = True
                break
            quota.record_general(1)
            summary["video_batches_made"] += 1
            log.error(
                "videos.list batch failed for %d IDs (status=%s reason=%s): %s",
                len(batch_ids),
                status,
                reason,
                exc,
            )
            continue

        quota.record_general(1)
        summary["video_batches_made"] += 1

        utils.append_jsonl(
            raw_jsonl_path,
            {
                "record_type": "videos_list_batch",
                "fetched_at": utils.utc_now_iso(),
                "requested_ids": batch_ids,
                "response": response,
            },
        )

        for item in response.get("items") or []:
            vid = str(item["id"])
            record, reason = build_video_record(
                item,
                matched_queries=candidates.get(vid, []),
                config=config,
                discovered_at=discovered_at,
            )
            utils.upsert_video(conn, record, commit=False)
            summary["enriched_videos"] += 1

            if record["made_for_kids"]:
                summary["skipped_kids"] += 1
            elif record["comments_disabled"]:
                summary["disabled_videos"] += 1

            if record["relevance_passed"]:
                summary["passed_videos"] += 1
            else:
                summary["filtered_out"] += 1

            audit_rows.append(
                {
                    **record,
                    "filter_reason": reason,
                    "matched_queries": utils.merge_matched_queries(None, record["matched_queries"]),
                }
            )

        conn.commit()

    # 3. Enrich channel_country via channels.list (newly discovered videos or full SQLite backfill)
    discovered_channel_ids = [
        str(r["channel_id"]) for r in audit_rows if r.get("channel_id") and str(r["channel_id"]).strip()
    ]

    if (backfill_channel_country or backfill_only) and not summary["quota_stopped"]:
        if hasattr(youtube, "channels"):
            bf = backfill_channel_countries(
                youtube,
                conn,
                quota,
                raw_jsonl_path=raw_jsonl_path,
                logger=log,
                sleep_fn=sleep_fn,
            )
            summary["channel_batches_made"] += bf["channel_batches_made"]
            summary["channels_resolved"] += bf["channels_resolved"]
            summary["videos_country_updated"] += bf["videos_updated"]
            if bf["quota_stopped"]:
                summary["quota_stopped"] = True
        else:
            log.warning("YouTube client has no channels() resource; skipping channel_country backfill.")
        known_countries = _load_known_channel_countries(conn, discovered_channel_ids)
    else:
        known_countries = _load_known_channel_countries(conn, discovered_channel_ids)
        unknown_discovered_channels = [
            cid for cid in set(discovered_channel_ids) if cid not in known_countries
        ]
        if unknown_discovered_channels and not summary["quota_stopped"]:
            if hasattr(youtube, "channels"):
                ch_stats: dict[str, Any] = {"channel_batches_made": 0, "quota_stopped": False}
                fetched_map = fetch_channel_countries(
                    youtube,
                    unknown_discovered_channels,
                    quota,
                    raw_jsonl_path=raw_jsonl_path,
                    logger=log,
                    sleep_fn=sleep_fn,
                    stats=ch_stats,
                )
                updated_rows = utils.update_channel_countries(conn, fetched_map, commit=True)
                summary["channel_batches_made"] += ch_stats["channel_batches_made"]
                summary["channels_resolved"] += sum(1 for v in fetched_map.values() if v)
                summary["videos_country_updated"] += updated_rows
                if ch_stats["quota_stopped"]:
                    summary["quota_stopped"] = True
                for cid, country in fetched_map.items():
                    if country:
                        known_countries[cid] = country
            else:
                log.warning("YouTube client has no channels() resource; skipping channel_country lookup.")

    for row in audit_rows:
        cid = row.get("channel_id")
        if cid and str(cid) in known_countries:
            row["channel_country"] = known_countries[str(cid)]

    # 4. Export Excel-safe discovery audit CSV (skip overwriting when backfill_only ran with no search)
    if not backfill_only and (combos or audit_rows):
        audit_csv_path = target_processed_dir / "discovery_audit.csv"
        formula_protection = bool(export_cfg.get("excel_formula_protection", True))
        audit_rows.sort(
            key=lambda r: (
                0 if r["relevance_passed"] else 1,
                -(r["comment_count_reported"] or 0),
                r["video_id"],
            )
        )
        utils.write_excel_safe_csv(
            audit_rows,
            AUDIT_CSV_FIELDS,
            audit_csv_path,
            formula_protection=formula_protection,
        )
        summary["audit_csv_path"] = str(audit_csv_path)

    summary["quota_after"] = quota.get_usage()

    log.info(
        "Discovery complete: enriched=%d, passed=%d, filtered_out=%d, skipped_kids=%d, "
        "disabled=%d, channel_batches=%d, videos_country_updated=%d, audit_csv=%s",
        summary["enriched_videos"],
        summary["passed_videos"],
        summary["filtered_out"],
        summary["skipped_kids"],
        summary["disabled_videos"],
        summary["channel_batches_made"],
        summary["videos_country_updated"],
        summary["audit_csv_path"],
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover and filter YouTube videos about Meta Glasses via YouTube Data API v3."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to queries.yaml (default: config/queries.yaml).",
    )
    parser.add_argument(
        "--tiers",
        type=str,
        default=None,
        help="Comma-separated query tiers to run, e.g. '1,2' or '4' (or '' with --backfill-channel-country).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Override max_search_pages_per_combo from queries.yaml.",
    )
    parser.add_argument(
        "--region-code",
        type=str,
        default=None,
        help="Optional ISO 3166-1 alpha-2 region code for search.list, e.g. FR, US (overrides queries.yaml).",
    )
    parser.add_argument(
        "--backfill-channel-country",
        action="store_true",
        help="Backfill channel_country via channels.list for existing SQLite videos missing it.",
    )
    parser.add_argument(
        "--backfill-only",
        action="store_true",
        help="Skip search.list discovery and only backfill missing channel_country values in SQLite.",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Override SQLite DB path (defaults to %%LOCALAPPDATA%%\\yt_meta_glasses\\pipeline.sqlite).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned query/sort calls and quota budget without calling YouTube API.",
    )
    parser.add_argument(
        "--no-snapshot",
        action="store_true",
        help="Skip copying the idle SQLite snapshot into data/state/pipeline.sqlite on exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = utils.setup_logging("discover")
    config = utils.load_config(args.config)
    allow_empty_tiers = bool(args.backfill_only or args.backfill_channel_country)
    tiers = [] if args.backfill_only else _parse_tiers_arg(args.tiers, config, allow_empty=allow_empty_tiers)
    effective_backfill_only = bool(args.backfill_only or (args.backfill_channel_country and not tiers))

    db_path = utils.get_sqlite_path(args.db)
    conn = utils.get_db_connection(db_path)
    try:
        utils.init_db(conn)
        youtube = None
        if not args.dry_run:
            api_key = utils.get_api_key()
            youtube = build_youtube_client(api_key)

        summary = run_discovery(
            youtube,
            conn,
            config,
            tiers=tiers,
            max_pages=args.max_pages,
            region_code=args.region_code,
            backfill_channel_country=args.backfill_channel_country,
            backfill_only=effective_backfill_only,
            dry_run=args.dry_run,
            logger=logger,
        )
        print(
            f"[discover] dry_run={summary['dry_run']} | region={summary['region_code']} | "
            f"search_calls={summary['search_calls_made']} | candidates={summary['unique_candidates']} | "
            f"enriched={summary['enriched_videos']} | passed={summary['passed_videos']} | "
            f"channel_batches={summary['channel_batches_made']} | "
            f"videos_country_updated={summary['videos_country_updated']}"
        )
    finally:
        conn.close()

    if not args.dry_run and not args.no_snapshot and str(db_path) != ":memory:":
        snap = utils.copy_sqlite_snapshot(db_path)
        logger.info("Copied SQLite snapshot to %s", snap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
