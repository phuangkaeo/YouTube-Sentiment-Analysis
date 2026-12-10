"""Phase 2 & 3: Resumable YouTube comment and deep-reply scraper via YouTube Data API v3.

Fetches top-level comment threads (plus up to 5 inline replies) via commentThreads.list
with per-page atomic SQLite checkpointing + raw JSONL append, then backfills >5-reply
threads via comments.list(parentId=...) using resumable replies_next_page_token cursors.
Hashes authorChannelId via HMAC-SHA256 and never stores display names or avatar URLs in SQLite.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Support running both as `python -m src.scrape_comments` and `python src/scrape_comments.py`
if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src import utils  # noqa: E402


def build_youtube_client(api_key: str) -> Any:
    """Create a YouTube Data API v3 client (lazy import keeps stdlib-only tests lightweight)."""
    from googleapiclient.discovery import build  # type: ignore

    return build("youtube", "v3", developerKey=api_key, cache_discovery=False)


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_comment_snippet(
    comment_obj: dict[str, Any],
    *,
    video_id: str,
    video_channel_id: str | None,
    salt: str,
    collection_source: str,
    scraped_at: str,
    parent_id: str | None = None,
    reply_count: int | None = None,
    replies_fetched: bool = True,
) -> dict[str, Any]:
    """Extract normalized, PII-minimized comment dict from a YouTube API comment resource."""
    snippet = comment_obj.get("snippet") or {}
    author_channel_id = (snippet.get("authorChannelId") or {}).get("value")
    author_hash = utils.hash_author(author_channel_id, salt)

    is_owner: bool | None = None
    if author_channel_id is not None and video_channel_id is not None:
        is_owner = str(author_channel_id) == str(video_channel_id)

    text_raw = snippet.get("textOriginal")
    if text_raw is None:
        text_raw = snippet.get("textDisplay") or ""
    text_raw = str(text_raw)

    published_at = snippet.get("publishedAt")
    updated_at = snippet.get("updatedAt")
    effective_parent = parent_id if parent_id is not None else snippet.get("parentId")

    return {
        "comment_id": str(comment_obj["id"]),
        "video_id": str(video_id),
        "parent_id": str(effective_parent) if effective_parent else None,
        "is_reply": effective_parent is not None,
        "text_raw": text_raw,
        "text_clean": None,
        "like_count": _safe_int(snippet.get("likeCount"), default=0),
        "reply_count": reply_count,
        "replies_fetched": bool(replies_fetched),
        "replies_next_page_token": None,
        "published_at": str(published_at) if published_at else None,
        "published_at_raw": str(published_at) if published_at else None,
        "timestamp_is_approximate": False,
        "updated_at": str(updated_at) if updated_at else None,
        "author_hash": author_hash,
        "is_author_channel_owner": is_owner,
        "is_pinned": None,
        "detected_lang": None,
        "collection_source": collection_source,
        "scraped_at": scraped_at,
    }


def _extract_thread_rows(
    items: list[dict[str, Any]],
    *,
    video_id: str,
    video_channel_id: str | None,
    salt: str,
    include_replies: bool,
    collection_source: str,
    scraped_at: str,
) -> list[dict[str, Any]]:
    """Parse commentThreads.list items into top-level comment rows + inline reply rows."""
    rows: list[dict[str, Any]] = []
    for thread in items:
        thread_snippet = thread.get("snippet") or {}
        top_comment = thread_snippet.get("topLevelComment")
        if not top_comment or not top_comment.get("id"):
            continue

        top_id = str(top_comment["id"])
        total_reply_count = _safe_int(thread_snippet.get("totalReplyCount"), default=0)
        inline_replies_raw = (thread.get("replies") or {}).get("comments") or []

        if not include_replies or total_reply_count == 0 or len(inline_replies_raw) >= total_reply_count:
            replies_fetched = True
        else:
            replies_fetched = False

        rows.append(
            _parse_comment_snippet(
                top_comment,
                video_id=video_id,
                video_channel_id=video_channel_id,
                salt=salt,
                collection_source=collection_source,
                scraped_at=scraped_at,
                parent_id=None,
                reply_count=total_reply_count,
                replies_fetched=replies_fetched,
            )
        )

        if include_replies:
            for reply_obj in inline_replies_raw:
                if not reply_obj or not reply_obj.get("id"):
                    continue
                rows.append(
                    _parse_comment_snippet(
                        reply_obj,
                        video_id=video_id,
                        video_channel_id=video_channel_id,
                        salt=salt,
                        collection_source=collection_source,
                        scraped_at=scraped_at,
                        parent_id=top_id,
                        reply_count=None,
                        replies_fetched=True,
                    )
                )
    return rows


def _count_video_comments(conn: Any, video_id: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) AS cnt FROM comments WHERE video_id = ?",
        (video_id,),
    ).fetchone()
    return int(row["cnt"]) if row else 0


def _call_comment_threads_page(
    youtube: Any,
    *,
    video_id: str,
    page_token: str | None,
    order: str,
    sleep_fn: Callable[[float], None],
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "part": "snippet,replies",
        "videoId": video_id,
        "maxResults": 100,
        "textFormat": "plainText",
        "order": order,
    }
    if page_token:
        params["pageToken"] = page_token

    return utils.call_with_backoff(
        lambda: youtube.commentThreads().list(**params).execute(),
        sleep_fn=sleep_fn,
    )


def _call_comments_replies_page(
    youtube: Any,
    *,
    parent_id: str,
    page_token: str | None,
    sleep_fn: Callable[[float], None],
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "part": "snippet",
        "parentId": parent_id,
        "maxResults": 100,
        "textFormat": "plainText",
    }
    if page_token:
        params["pageToken"] = page_token

    return utils.call_with_backoff(
        lambda: youtube.comments().list(**params).execute(),
        sleep_fn=sleep_fn,
    )


def scrape_comments_for_video(
    youtube: Any,
    conn: Any,
    video_row: dict[str, Any],
    *,
    salt: str,
    quota: utils.QuotaTracker,
    config: dict[str, Any],
    raw_dir: Path,
    include_replies: bool,
    logger: logging.Logger,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Paginate commentThreads.list for a single video with per-page atomic checkpoints."""
    video_id = str(video_row["video_id"])
    video_channel_id = video_row.get("channel_id")
    thresholds = config.get("thresholds") or {}
    collection_cfg = config.get("collection") or {}
    collection_source = str(collection_cfg.get("source", "youtube_api_v3"))
    comment_order = str(thresholds.get("comment_order", "time"))

    max_comments_raw = thresholds.get("max_comments_per_video")
    max_comments = int(max_comments_raw) if max_comments_raw is not None else None
    max_pages_raw = thresholds.get("max_pages_per_video", 200)
    max_pages = int(max_pages_raw) if max_pages_raw is not None else None

    raw_jsonl_path = raw_dir / f"comments_{video_id}.jsonl"
    page_token: str | None = video_row.get("next_page_token")
    seen_tokens: set[str] = set()
    if page_token:
        seen_tokens.add(page_token)

    result: dict[str, Any] = {
        "video_id": video_id,
        "pages_fetched": 0,
        "rows_upserted": 0,
        "final_status": str(video_row.get("scrape_status") or "pending"),
        "quota_stopped": False,
        "cap_reached": False,
    }

    existing_count = _count_video_comments(conn, video_id)
    if max_comments is not None and existing_count >= max_comments:
        utils.update_video_scrape_progress(
            conn,
            video_id,
            scrape_status="done",
            next_page_token=None,
            comments_collected=existing_count,
            scraped_at=utils.utc_now_iso(),
            commit=True,
        )
        result["final_status"] = "done"
        result["cap_reached"] = True
        return result

    while True:
        if max_pages is not None and result["pages_fetched"] >= max_pages:
            logger.info("Reached max_pages_per_video=%d for video %s.", max_pages, video_id)
            utils.update_video_scrape_progress(
                conn,
                video_id,
                scrape_status="done",
                next_page_token=None,
                scraped_at=utils.utc_now_iso(),
                commit=True,
            )
            result["final_status"] = "done"
            result["cap_reached"] = True
            break

        try:
            quota.ensure_general_budget(1)
        except utils.QuotaExceededError as exc:
            logger.warning("Local quota ceiling reached on video %s: %s", video_id, exc)
            result["quota_stopped"] = True
            break

        try:
            response = _call_comment_threads_page(
                youtube,
                video_id=video_id,
                page_token=page_token,
                order=comment_order,
                sleep_fn=sleep_fn,
            )
        except Exception as exc:
            status, reason = utils.extract_http_error_info(exc)
            if status == 403 and reason in ("quotaExceeded", "dailyLimitExceeded"):
                logger.warning(
                    "YouTube API 403 %s on video %s; preserving cursor and stopping cleanly.",
                    reason,
                    video_id,
                )
                result["quota_stopped"] = True
                break

            # Non-quota errors still consume 1 general quota unit on YouTube API
            quota.record_general(1)
            now_iso = utils.utc_now_iso()
            if status == 403 and reason == "commentsDisabled":
                logger.info("Skipping video %s: 403 commentsDisabled.", video_id)
                utils.update_video_scrape_progress(
                    conn,
                    video_id,
                    scrape_status="disabled",
                    next_page_token=None,
                    comments_disabled=True,
                    scraped_at=now_iso,
                    commit=True,
                )
                result["final_status"] = "disabled"
                break
            if status == 404 or reason == "videoNotFound":
                logger.info("Skipping video %s: 404 unavailable/not found.", video_id)
                utils.update_video_scrape_progress(
                    conn,
                    video_id,
                    scrape_status="unavailable",
                    next_page_token=None,
                    scraped_at=now_iso,
                    commit=True,
                )
                result["final_status"] = "unavailable"
                break

            logger.error(
                "Unhandled error on commentThreads.list for video %s (status=%s reason=%s): %s",
                video_id,
                status,
                reason,
                exc,
            )
            utils.update_video_scrape_progress(
                conn,
                video_id,
                scrape_status="failed",
                next_page_token=page_token,
                scraped_at=now_iso,
                commit=True,
            )
            result["final_status"] = "failed"
            break

        quota.record_general(1)
        result["pages_fetched"] += 1
        now_iso = utils.utc_now_iso()

        utils.append_jsonl(
            raw_jsonl_path,
            {
                "record_type": "comment_threads_page",
                "video_id": video_id,
                "fetched_at": now_iso,
                "page_token_used": page_token,
                "response": response,
            },
        )

        items = response.get("items") or []
        page_rows = _extract_thread_rows(
            items,
            video_id=video_id,
            video_channel_id=video_channel_id,
            salt=salt,
            include_replies=include_replies,
            collection_source=collection_source,
            scraped_at=now_iso,
        )

        cap_reached = False
        if max_comments is not None:
            current_total = _count_video_comments(conn, video_id)
            remaining = max(0, max_comments - current_total)
            if len(page_rows) >= remaining:
                page_rows = page_rows[:remaining]
                cap_reached = True

        next_token = response.get("nextPageToken")
        cycle_detected = False
        if next_token and (next_token == page_token or next_token in seen_tokens):
            logger.warning(
                "Detected nextPageToken cycle (%r) on video %s; stopping video pagination.",
                next_token,
                video_id,
            )
            cycle_detected = True
            next_token = None

        if cap_reached or not next_token or cycle_detected:
            new_status = "done"
            stored_token = None
        else:
            new_status = "in_progress"
            stored_token = str(next_token)

        # Atomic per-page commit: UPSERT comments + update video cursor/status in one transaction
        upserted = utils.upsert_comments(conn, page_rows, commit=False)
        if cap_reached:
            # Avoid deep-reply backfill pushing past max_comments_per_video
            conn.execute(
                "UPDATE comments SET replies_fetched = 1, replies_next_page_token = NULL "
                "WHERE video_id = ? AND is_reply = 0 AND replies_fetched = 0",
                (video_id,),
            )
        utils.update_video_scrape_progress(
            conn,
            video_id,
            scrape_status=new_status,
            next_page_token=stored_token,
            scraped_at=now_iso,
            commit=True,
        )

        result["rows_upserted"] += upserted
        result["final_status"] = new_status
        result["cap_reached"] = cap_reached

        if new_status == "done":
            break

        seen_tokens.add(stored_token)  # type: ignore[arg-type]
        page_token = stored_token

    return result


def backfill_deep_replies(
    youtube: Any,
    conn: Any,
    *,
    salt: str,
    quota: utils.QuotaTracker,
    config: dict[str, Any],
    raw_dir: Path,
    video_ids: list[str] | None = None,
    logger: logging.Logger,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Paginate comments.list(parentId=...) for top-level threads with >5 replies."""
    thresholds = config.get("thresholds") or {}
    collection_cfg = config.get("collection") or {}
    collection_source = str(collection_cfg.get("source", "youtube_api_v3"))
    max_comments_raw = thresholds.get("max_comments_per_video")
    max_comments = int(max_comments_raw) if max_comments_raw is not None else None

    sql = (
        "SELECT c.comment_id, c.video_id, c.reply_count, c.replies_next_page_token, v.channel_id "
        "FROM comments c "
        "JOIN videos v ON v.video_id = c.video_id "
        "WHERE c.is_reply = 0 AND c.replies_fetched = 0 "
        "AND COALESCE(v.made_for_kids, 0) = 0"
    )
    params: list[Any] = []
    if video_ids:
        placeholders = ",".join("?" for _ in video_ids)
        sql += f" AND c.video_id IN ({placeholders})"
        params.extend(video_ids)
    sql += " ORDER BY c.video_id ASC, c.like_count DESC, c.comment_id ASC"

    pending_threads = conn.execute(sql, params).fetchall()

    summary: dict[str, Any] = {
        "threads_pending": len(pending_threads),
        "threads_completed": 0,
        "reply_pages_fetched": 0,
        "replies_upserted": 0,
        "quota_stopped": False,
    }

    for thread in pending_threads:
        parent_id = str(thread["comment_id"])
        video_id = str(thread["video_id"])
        video_channel_id = thread["channel_id"]
        raw_jsonl_path = raw_dir / f"comments_{video_id}.jsonl"

        if max_comments is not None and _count_video_comments(conn, video_id) >= max_comments:
            utils.update_comment_reply_progress(
                conn, parent_id, replies_fetched=True, replies_next_page_token=None, commit=True
            )
            summary["threads_completed"] += 1
            continue

        page_token: str | None = thread["replies_next_page_token"]
        seen_tokens: set[str] = set()
        if page_token:
            seen_tokens.add(page_token)

        while True:
            try:
                quota.ensure_general_budget(1)
            except utils.QuotaExceededError as exc:
                logger.warning("Local quota ceiling reached during deep-reply backfill: %s", exc)
                summary["quota_stopped"] = True
                break

            try:
                response = _call_comments_replies_page(
                    youtube,
                    parent_id=parent_id,
                    page_token=page_token,
                    sleep_fn=sleep_fn,
                )
            except Exception as exc:
                status, reason = utils.extract_http_error_info(exc)
                if status == 403 and reason in ("quotaExceeded", "dailyLimitExceeded"):
                    logger.warning(
                        "YouTube API 403 %s during comments.list for parent %s; preserving cursor.",
                        reason,
                        parent_id,
                    )
                    summary["quota_stopped"] = True
                    break

                quota.record_general(1)
                if status in (403, 404):
                    logger.info(
                        "Skipping replies for parent %s (status=%s reason=%s).",
                        parent_id,
                        status,
                        reason,
                    )
                    utils.update_comment_reply_progress(
                        conn,
                        parent_id,
                        replies_fetched=True,
                        replies_next_page_token=None,
                        commit=True,
                    )
                    summary["threads_completed"] += 1
                    break

                logger.error(
                    "comments.list failed for parent %s (status=%s reason=%s): %s",
                    parent_id,
                    status,
                    reason,
                    exc,
                )
                break

            quota.record_general(1)
            summary["reply_pages_fetched"] += 1
            now_iso = utils.utc_now_iso()

            utils.append_jsonl(
                raw_jsonl_path,
                {
                    "record_type": "comments_replies_page",
                    "video_id": video_id,
                    "parent_id": parent_id,
                    "fetched_at": now_iso,
                    "page_token_used": page_token,
                    "response": response,
                },
            )

            reply_items = response.get("items") or []
            reply_rows = [
                _parse_comment_snippet(
                    r_obj,
                    video_id=video_id,
                    video_channel_id=video_channel_id,
                    salt=salt,
                    collection_source=collection_source,
                    scraped_at=now_iso,
                    parent_id=parent_id,
                    reply_count=None,
                    replies_fetched=True,
                )
                for r_obj in reply_items
                if r_obj and r_obj.get("id")
            ]

            cap_reached = False
            if max_comments is not None:
                current_total = _count_video_comments(conn, video_id)
                remaining = max(0, max_comments - current_total)
                if len(reply_rows) >= remaining:
                    reply_rows = reply_rows[:remaining]
                    cap_reached = True

            next_token = response.get("nextPageToken")
            if next_token and (next_token == page_token or next_token in seen_tokens):
                logger.warning(
                    "Detected reply nextPageToken cycle (%r) on parent %s; finishing thread.",
                    next_token,
                    parent_id,
                )
                next_token = None

            thread_done = cap_reached or not next_token
            stored_token = None if thread_done else str(next_token)

            # Atomic per-page commit for replies + parent cursor + updated video comment count
            upserted = utils.upsert_comments(conn, reply_rows, commit=False)
            utils.update_comment_reply_progress(
                conn,
                parent_id,
                replies_fetched=thread_done,
                replies_next_page_token=stored_token,
                commit=False,
            )
            conn.execute(
                "UPDATE videos SET comments_collected = (SELECT COUNT(*) FROM comments WHERE video_id = ?) "
                "WHERE video_id = ?",
                (video_id, video_id),
            )
            conn.commit()

            summary["replies_upserted"] += upserted
            if thread_done:
                summary["threads_completed"] += 1
                break

            seen_tokens.add(stored_token)  # type: ignore[arg-type]
            page_token = stored_token

        if summary["quota_stopped"]:
            break

    return summary


def run_scrape(
    youtube: Any,
    conn: Any,
    config: dict[str, Any],
    *,
    salt: str,
    limit_videos: int | None = None,
    video_ids: list[str] | None = None,
    include_replies: bool | None = None,
    replies_only: bool = False,
    raw_dir: str | Path | None = None,
    logger: logging.Logger | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run comment thread scraping + deep-reply backfill across pending/in_progress videos."""
    log = logger or logging.getLogger("scrape_comments")
    collection_cfg = config.get("collection") or {}
    thresholds = config.get("thresholds") or {}

    effective_include_replies = (
        bool(include_replies)
        if include_replies is not None
        else bool(thresholds.get("include_replies", True))
    )
    target_raw_dir = Path(raw_dir) if raw_dir is not None else utils.DATA_RAW_DIR
    target_raw_dir.mkdir(parents=True, exist_ok=True)

    quota = utils.QuotaTracker(
        conn,
        quota_mode=str(collection_cfg.get("quota_mode", "bucketed")),
        search_daily_ceiling=int(collection_cfg.get("search_daily_ceiling", 95)),
        general_daily_ceiling=int(collection_cfg.get("general_daily_ceiling", 9500)),
    )

    summary: dict[str, Any] = {
        "videos_processed": 0,
        "videos_done": 0,
        "videos_disabled": 0,
        "videos_unavailable": 0,
        "videos_failed": 0,
        "thread_pages_fetched": 0,
        "comments_upserted": 0,
        "reply_threads_completed": 0,
        "reply_pages_fetched": 0,
        "replies_upserted": 0,
        "quota_stopped": False,
        "quota_before": quota.get_usage(),
        "quota_after": quota.get_usage(),
    }

    selected_video_ids: list[str] | None = video_ids

    if not replies_only:
        sql = (
            "SELECT video_id, channel_id, scrape_status, next_page_token, comment_count_reported "
            "FROM videos "
            "WHERE relevance_passed = 1 "
            "AND scrape_status IN ('pending', 'in_progress') "
            "AND COALESCE(made_for_kids, 0) = 0"
        )
        params: list[Any] = []
        if video_ids:
            placeholders = ",".join("?" for _ in video_ids)
            sql += f" AND video_id IN ({placeholders})"
            params.extend(video_ids)
        sql += (
            " ORDER BY CASE WHEN scrape_status = 'in_progress' THEN 0 ELSE 1 END, "
            "COALESCE(comment_count_reported, 0) DESC, video_id ASC"
        )
        if limit_videos is not None:
            sql += " LIMIT ?"
            params.append(int(limit_videos))

        video_rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        if limit_videos is not None and not video_ids:
            selected_video_ids = [str(r["video_id"]) for r in video_rows]
        log.info("Selected %d video(s) for commentThreads.list scraping.", len(video_rows))

        for vrow in video_rows:
            vres = scrape_comments_for_video(
                youtube,
                conn,
                vrow,
                salt=salt,
                quota=quota,
                config=config,
                raw_dir=target_raw_dir,
                include_replies=effective_include_replies,
                logger=log,
                sleep_fn=sleep_fn,
            )
            summary["videos_processed"] += 1
            summary["thread_pages_fetched"] += vres["pages_fetched"]
            summary["comments_upserted"] += vres["rows_upserted"]
            if vres["final_status"] == "done":
                summary["videos_done"] += 1
            elif vres["final_status"] == "disabled":
                summary["videos_disabled"] += 1
            elif vres["final_status"] == "unavailable":
                summary["videos_unavailable"] += 1
            elif vres["final_status"] == "failed":
                summary["videos_failed"] += 1

            if vres["quota_stopped"]:
                summary["quota_stopped"] = True
                break

    if effective_include_replies and not summary["quota_stopped"]:
        if selected_video_ids is None or len(selected_video_ids) > 0:
            reply_summary = backfill_deep_replies(
                youtube,
                conn,
                salt=salt,
                quota=quota,
                config=config,
                raw_dir=target_raw_dir,
                video_ids=selected_video_ids,
                logger=log,
                sleep_fn=sleep_fn,
            )
            summary["reply_threads_completed"] = reply_summary["threads_completed"]
            summary["reply_pages_fetched"] = reply_summary["reply_pages_fetched"]
            summary["replies_upserted"] = reply_summary["replies_upserted"]
            if reply_summary["quota_stopped"]:
                summary["quota_stopped"] = True

    summary["quota_after"] = quota.get_usage()
    log.info(
        "Scrape complete: videos=%d (done=%d, disabled=%d, unavailable=%d, failed=%d), "
        "thread_pages=%d, comments_upserted=%d, reply_threads_done=%d, replies_upserted=%d, "
        "quota_stopped=%s",
        summary["videos_processed"],
        summary["videos_done"],
        summary["videos_disabled"],
        summary["videos_unavailable"],
        summary["videos_failed"],
        summary["thread_pages_fetched"],
        summary["comments_upserted"],
        summary["reply_threads_completed"],
        summary["replies_upserted"],
        summary["quota_stopped"],
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape YouTube comments and deep replies via YouTube Data API v3."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to queries.yaml (default: config/queries.yaml).",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Override SQLite DB path (defaults to %%LOCALAPPDATA%%\\yt_meta_glasses\\pipeline.sqlite).",
    )
    parser.add_argument(
        "--limit-videos",
        type=int,
        default=None,
        help="Limit number of videos scraped in this run (e.g., --limit-videos 5 for dry run).",
    )
    parser.add_argument(
        "--video-ids",
        type=str,
        default=None,
        help="Comma-separated list of specific video IDs to scrape.",
    )
    parser.add_argument(
        "--skip-replies",
        action="store_true",
        help="Collect top-level comments only (override include_replies=false for this run).",
    )
    parser.add_argument(
        "--replies-only",
        action="store_true",
        help="Skip commentThreads.list and only resume pending >5-reply backfills.",
    )
    parser.add_argument(
        "--no-snapshot",
        action="store_true",
        help="Skip copying idle SQLite snapshot into data/state/pipeline.sqlite on exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = utils.setup_logging("scrape_comments")
    config = utils.load_config(args.config)
    api_key = utils.get_api_key()
    salt = utils.get_author_hash_salt()
    youtube = build_youtube_client(api_key)

    video_ids = (
        [vid.strip() for vid in args.video_ids.split(",") if vid.strip()]
        if args.video_ids
        else None
    )
    include_replies = False if args.skip_replies else None

    db_path = utils.get_sqlite_path(args.db)
    conn = utils.get_db_connection(db_path)
    try:
        utils.init_db(conn)
        summary = run_scrape(
            youtube,
            conn,
            config,
            salt=salt,
            limit_videos=args.limit_videos,
            video_ids=video_ids,
            include_replies=include_replies,
            replies_only=args.replies_only,
            logger=logger,
        )
        print(
            f"[scrape_comments] videos={summary['videos_processed']} (done={summary['videos_done']}, "
            f"disabled={summary['videos_disabled']}, unavailable={summary['videos_unavailable']}) | "
            f"comments_upserted={summary['comments_upserted']} | "
            f"replies_upserted={summary['replies_upserted']} | quota_stopped={summary['quota_stopped']}"
        )
    finally:
        conn.close()

    if not args.no_snapshot and str(db_path) != ":memory:":
        snap = utils.copy_sqlite_snapshot(db_path)
        logger.info("Copied SQLite snapshot to %s", snap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
