"""启动后预热视图派生缓存（不阻塞请求路径）。

视图切换背后最贵的几个聚合（时间线月度计数、统计、扩展名列表）都持久化在
view_cache 里；本模块在服务启动后于后台线程把它们填好，这样用户第一次点击
就已经是毫秒级。每一步都是尽力而为：失败只记 debug 日志，请求路径照样按需
计算。可用 AISMART_VIEW_WARMUP=off 关闭。
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import sqlite3
import threading
import time

logger = logging.getLogger(__name__)

_started = False
_lock = threading.Lock()

# 预热规模上限：只覆盖真正的巨无霸视图，避免启动后长时间占用机械硬盘。
BIG_FOLDER_MIN_FILES = 20000
BIG_FOLDER_LIMIT = 5
BIG_TAG_MIN_FILES = 200000
BIG_TAG_LIMIT = 3
START_DELAY_SECONDS = 3.0


def _enabled() -> bool:
    value = str(os.environ.get("AISMART_VIEW_WARMUP", "1")).strip().lower()
    return value not in {"0", "false", "no", "off"}


def _sqlite_readonly_uri(path: str | os.PathLike) -> str:
    return Path(os.path.abspath(os.fspath(path))).as_uri() + "?mode=ro"


def _read_only_connection(path: str) -> sqlite3.Connection:
    connection = sqlite3.connect(
        _sqlite_readonly_uri(path), uri=True, timeout=30
    )
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute("PRAGMA query_only=ON")
    return connection


def _big_folders(limit: int, minimum: int) -> list[str]:
    import config

    connection = _read_only_connection(config.DATABASE_PATH)
    try:
        rows = connection.execute(
            "SELECT path FROM folders WHERE file_count >= ? "
            "ORDER BY file_count DESC LIMIT ?",
            (int(minimum), int(limit)),
        ).fetchall()
    except sqlite3.Error:
        logger.debug("warmup folder scan failed", exc_info=True)
        rows = []
    finally:
        connection.close()
    return [str(row[0]) for row in rows if row and row[0]]


def _big_tags(policy, limit: int, minimum: int) -> list[str]:
    from services import tag_stats

    payload = tag_stats.read_stats(policy)
    # Counts are usable while the snapshot is still building (the builder
    # publishes per-tag rows as it goes), so do not require state == "ready".
    items = [
        item for item in (payload.get("items") or [])
        if isinstance(item, dict) and item.get("id")
    ]
    items = [item for item in items if int(item.get("file_count") or 0) >= int(minimum)]
    items.sort(key=lambda item: -int(item.get("file_count") or 0))
    return [str(item.get("id")) for item in items[: int(limit)]]


def warm_view_caches() -> dict:
    """Fill the derived view caches once; returns a summary for the log."""
    import config
    from services import view_cache
    from routes.gallery import _extensions_live, _gallery_stats_live
    from routes.timeline import _folder_timeline_live

    summary = {"stats": 0, "folders": 0, "tags": 0, "skipped": 0, "errors": 0}
    generation = view_cache.scan_generation()

    def _warm(key: str, compute) -> None:
        try:
            if view_cache.warm(key, generation, compute):
                summary["stats"] += 1
            else:
                summary["skipped"] += 1
        except Exception:
            summary["errors"] += 1
            logger.debug("warmup failed for %s", key, exc_info=True)

    _warm("gallery-stats|", lambda: _gallery_stats_live(""))
    # 全局「全部」视图的精确总数：切换排序 / 格式筛选时会用到（首次约 0.2s）
    try:
        connection = _read_only_connection(config.DATABASE_PATH)
        try:
            total = int(connection.execute(
                "SELECT COUNT(*) FROM files WHERE is_excluded=0"
            ).fetchone()[0])
        finally:
            connection.close()
        view_cache.store("gallery-count||||", generation, {"total": total})
        summary["stats"] += 1
    except Exception:
        summary["errors"] += 1
        logger.debug("warmup gallery count failed", exc_info=True)
    _warm("extensions|", lambda: _extensions_live(""))

    # 扩展名筛选：一次聚合拿到全部扩展名在 is_excluded=0 下的精确计数，并把
    # 「全局 + 该扩展名」的精确总数写进缓存 → 点击扩展名筛选即时返回，
    # 同时给"常见扩展名可以走时间索引取页"的判断提供依据。
    try:
        from routes.gallery import _extension_counts_live

        counts = _extension_counts_live()
        view_cache.store("extension-counts|", generation, counts)
        for ext, count in (counts or {}).items():
            view_cache.store(
                "gallery-count||||%s" % ext, generation, {"total": int(count)}
            )
        summary["stats"] += 1
    except Exception:
        summary["errors"] += 1
        logger.debug("warmup extension counts failed", exc_info=True)

    try:
        from routes.faces import _face_stats_live

        face_generation = view_cache.path_generation(
            config.FACES_DB_PATH, config.FACES_DB_PATH + "-wal"
        )
        if view_cache.warm("faces-stats", face_generation, _face_stats_live):
            summary["stats"] += 1
        else:
            summary["skipped"] += 1
    except Exception:
        summary["errors"] += 1
        logger.debug("warmup faces stats failed", exc_info=True)

    try:
        from services.impact import compute_impact

        compute_impact()
        summary["stats"] += 1
    except Exception:
        summary["errors"] += 1
        logger.debug("warmup impact cache failed", exc_info=True)

    policy = None
    try:
        from routes.tags import _tag_filter_policy
        from services import tag_stats
        from services.tag_aggregate import read_tag_view_revision

        policy = _tag_filter_policy("0.75", "0.75", "5")
        tag_identity = read_tag_view_revision().cache_identity
        cache_key = "tag-stats|%d|%d|%d" % (
            int(policy.wd_min_milli), int(policy.ram_min_milli), int(policy.scene_top_k),
        )
        payload = tag_stats.read_stats(policy)
        if str((payload or {}).get("state")) == "ready":
            view_cache.store(cache_key, view_cache.tag_generation(), payload)
    except Exception:
        summary["errors"] += 1
        logger.debug("warmup tag stats failed", exc_info=True)

    for folder in _big_folders(BIG_FOLDER_LIMIT, BIG_FOLDER_MIN_FILES):
        _warm("folder-months|%s" % folder, lambda f=folder: _folder_timeline_live(f))
        _warm("gallery-stats|%s" % folder, lambda f=folder: _gallery_stats_live(f))
        _warm("extensions|%s" % folder, lambda f=folder: _extensions_live(f))
        summary["folders"] += 1

    if policy is not None:
        try:
            from services.tag_aggregate import read_tag_view_revision
            from services.tag_query import (
                _timeline_store_key,
                build_tag_query_spec,
                query_tag_timeline_rows,
            )

            identity = read_tag_view_revision().cache_identity
            for tag_key in _big_tags(policy, BIG_TAG_LIMIT, BIG_TAG_MIN_FILES):
                try:
                    spec = build_tag_query_spec(tag_key, policy)
                    key = _timeline_store_key(spec)
                    if view_cache.warm(key, identity, lambda s=spec: query_tag_timeline_rows(s)):
                        summary["tags"] += 1
                    else:
                        summary["skipped"] += 1
                except Exception:
                    summary["errors"] += 1
                    logger.debug("warmup tag timeline failed", exc_info=True)
        except Exception:
            summary["errors"] += 1
            logger.debug("warmup tag timelines unavailable", exc_info=True)

    return summary


def _run_warmup(delay: float) -> None:
    if delay > 0:
        time.sleep(delay)
    started = time.time()
    try:
        summary = warm_view_caches()
        logger.info(
            "视图派生缓存预热完成: %s（%.1fs）",
            summary,
            time.time() - started,
        )
    except Exception:
        logger.warning("视图派生缓存预热失败", exc_info=True)


async def start_view_warmup(delay: float = START_DELAY_SECONDS) -> bool:
    """Schedule the warmup once; returns True when this call started it."""
    global _started
    if not _enabled():
        return False
    with _lock:
        if _started:
            return False
        _started = True
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _run_warmup, float(delay))
    return True


def reset_for_tests() -> None:
    global _started
    with _lock:
        _started = False
