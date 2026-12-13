"""Persistent cache for derived view payloads (month buckets / statistics).

Every entry is pure derived data: the source databases are only ever read and
the cache file can be deleted at any time (the next request simply recomputes).
Entries are keyed by the exact view identity and stamped with the source
generation that produced them, so a scan or a tag write makes an entry *stale*
instead of wrong.

Serving rules (stale-while-revalidate):

* fresh   (same generation, age < ttl)      -> return stored payload
* stale   (older generation or age >= ttl)  -> return stored payload now and
                                               refresh on a background thread
* missing                                    -> compute once (single flight per
                                               key), store and return

The cache is deliberately failure tolerant: any sqlite error degrades to a
plain cache miss, so a request never fails because of the cache itself.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_LIMIT = 4000
_lock = threading.Lock()
_ready_paths: set[str] = set()
_inflight: set[tuple[str, str]] = set()


def cache_path() -> Path:
    """派生缓存文件放在当前数据库旁边。

    以"正在使用的 files.db"为锚点而不是 profile 名，这样同一个 profile 的
    正式服务、临时测试库、不同 worktree 各自得到独立缓存文件——测试进程不会
    再去抢线上服务正在写的那个文件（那会造成 SQLite 锁等待）。
    """
    import config

    database = Path(config.DATABASE_PATH)
    try:
        database = database.resolve()
    except OSError:
        pass
    override = os.environ.get("AISMART_VIEW_CACHE_DIR")
    if override:
        # 测试/隔离运行：所有缓存集中到一个目录，绝不碰生产服务的缓存文件。
        return Path(override) / ("%s_view_cache.db" % database.stem)
    return database.parent / ("%s_view_cache.db" % database.stem)


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(path), timeout=30)
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    return connection


def _ensure(path: Path) -> bool:
    key = str(path)
    if key in _ready_paths:
        return True
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = _connect(path)
        try:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS view_cache ("
                "key TEXT PRIMARY KEY, generation TEXT NOT NULL, "
                "payload TEXT NOT NULL, computed_at REAL NOT NULL)"
            )
            connection.commit()
        finally:
            connection.close()
    except Exception:
        logger.debug("view cache unavailable: %s", path, exc_info=True)
        return False
    with _lock:
        _ready_paths.add(key)
    return True


def load(key: str) -> tuple[Any, float, str] | None:
    """Return (payload, age_seconds, generation) or None."""
    path = cache_path()
    if not _ensure(path):
        return None
    try:
        connection = _connect(path)
        try:
            row = connection.execute(
                "SELECT payload, generation, computed_at FROM view_cache WHERE key=?",
                (str(key),),
            ).fetchone()
        finally:
            connection.close()
    except Exception:
        logger.debug("view cache read failed: %s", key, exc_info=True)
        return None
    if not row:
        return None
    try:
        payload = json.loads(row[0])
    except Exception:
        return None
    return payload, max(0.0, time.time() - float(row[2])), str(row[1])


def store(key: str, generation: str, payload: Any) -> None:
    path = cache_path()
    if not _ensure(path):
        return
    try:
        encoded = json.dumps(payload, ensure_ascii=False)
    except Exception:
        logger.debug("view cache payload not serialisable: %s", key, exc_info=True)
        return
    try:
        connection = _connect(path)
        try:
            connection.execute(
                "INSERT INTO view_cache(key, generation, payload, computed_at) "
                "VALUES(?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                "generation=excluded.generation, payload=excluded.payload, "
                "computed_at=excluded.computed_at",
                (str(key), str(generation), encoded, time.time()),
            )
            connection.execute(
                "DELETE FROM view_cache WHERE key IN ("
                "SELECT key FROM view_cache ORDER BY computed_at DESC "
                "LIMIT -1 OFFSET %d)" % _LIMIT
            )
            connection.commit()
        finally:
            connection.close()
    except Exception:
        logger.debug("view cache write failed: %s", key, exc_info=True)


def _refresh_in_background(
    key: str,
    generation: str,
    compute: Callable[[], Any],
    schedule: Callable[[Callable[[], None]], Any] | None = None,
) -> None:
    """Refresh one entry on a background thread (deduplicated per key+generation).

    Callers that must bound disk reads can pass a scheduler (for example a
    small ThreadPoolExecutor.submit); the default spawns a daemon thread.
    """
    token = (str(key), str(generation))
    with _lock:
        if token in _inflight:
            return
        _inflight.add(token)

    def worker() -> None:
        try:
            store(key, generation, compute())
        except Exception:
            logger.debug("view cache background refresh failed: %s", key, exc_info=True)
        finally:
            with _lock:
                _inflight.discard(token)

    if schedule is None:
        threading.Thread(target=worker, name="view-cache-refresh", daemon=True).start()
        return
    try:
        schedule(worker)
    except Exception:
        with _lock:
            _inflight.discard(token)
        logger.debug("view cache scheduler rejected refresh; using a thread", exc_info=True)
        threading.Thread(target=worker, name="view-cache-refresh", daemon=True).start()


def get_or_compute(
    key: str,
    generation: str,
    compute: Callable[[], Any],
    *,
    ttl: float = 600.0,
    revalidate: bool = True,
    schedule: Callable[[Callable[[], None]], Any] | None = None,
) -> tuple[Any, str]:
    """Serve a cached payload; return (payload, state).

    state is "fresh" (cache hit), "stale" (hit, refresh scheduled) or
    "computed" (had to compute synchronously).
    """
    entry = load(key)
    if entry is not None:
        payload, age, stored_generation = entry
        if stored_generation == str(generation) and age < float(ttl):
            return payload, "fresh"
        if revalidate:
            _refresh_in_background(key, generation, compute, schedule)
        return payload, "stale"
    value = compute()
    store(key, generation, value)
    return value, "computed"


def warm(key: str, generation: str, compute: Callable[[], Any]) -> bool:
    """Refresh one entry when it is missing or stale (used by startup warmup)."""
    entry = load(key)
    if entry is not None and entry[2] == str(generation):
        return False
    try:
        store(key, generation, compute())
        return True
    except Exception:
        logger.debug("view cache warm failed: %s", key, exc_info=True)
        return False


def invalidate(prefix: str = "") -> int:
    path = cache_path()
    if not _ensure(path):
        return 0
    try:
        connection = _connect(path)
        try:
            cursor = connection.execute(
                "DELETE FROM view_cache WHERE key LIKE ?", (str(prefix) + "%",)
            )
            connection.commit()
            return int(cursor.rowcount or 0)
        finally:
            connection.close()
    except Exception:
        logger.debug("view cache invalidate failed", exc_info=True)
        return 0


def stats() -> dict:
    path = cache_path()
    if not _ensure(path):
        return {"available": False, "entries": 0, "bytes": 0, "path": str(path)}
    try:
        connection = _connect(path)
        try:
            entries = int(connection.execute("SELECT COUNT(*) FROM view_cache").fetchone()[0])
        finally:
            connection.close()
    except Exception:
        return {"available": False, "entries": 0, "bytes": 0, "path": str(path)}
    size = path.stat().st_size if path.is_file() else 0
    return {"available": True, "entries": entries, "bytes": size, "path": str(path)}


def files_generation() -> str:
    """Compact generation token for anything derived from files.db.

    The identity of the database file is part of the token, so two different
    profiles (or a test fixture) can never share an entry.
    """
    import config
    from services.tag_aggregate import read_files_revision

    identity = hashlib.sha1(
        str(Path(config.DATABASE_PATH).resolve()).encode("utf-8", "replace")
    ).hexdigest()[:12]
    try:
        revision = read_files_revision()
    except Exception:
        # 数据库还没建立时不阻塞请求，代次退化为仅含数据库身份。
        return "files:%s:unavailable" % identity
    return "files:%s:%d-%d-%d-%d-%d" % (
        identity,
        revision.data_version,
        revision.main_size,
        revision.main_mtime_ns,
        revision.wal_size,
        revision.wal_mtime_ns,
    )


def scan_generation() -> str:
    """Generation token for aggregates that depend only on the scanned file set.

    Uses the file directory ledger generation (bumped by scans, exclusions and
    renames) instead of the physical files.db revision, so unrelated writes --
    saving search history, thumbnail metadata, favourites -- no longer throw
    away pure read-side caches.  Falls back to the physical revision when the
    ledger is unavailable.
    """
    import config
    from services import file_directory_ledger

    path = str(Path(config.DATABASE_PATH).resolve())
    identity = hashlib.sha1(path.encode("utf-8", "replace")).hexdigest()[:12]
    try:
        generation = int(file_directory_ledger.read_generation(config.DATABASE_PATH))
    except Exception:
        try:
            return files_generation()
        except Exception:
            return "scan:%s:unavailable" % identity
    return "scan:%s:%d" % (identity, generation)


def path_generation(*paths: Any) -> str:
    """Generation token from file size/mtime (for non-files.db sources)."""
    parts = []
    for path in paths:
        text = str(path)
        try:
            stat = os.stat(text)
            parts.append("%s:%d:%d" % (Path(text).name, int(stat.st_size), int(stat.st_mtime_ns)))
        except OSError:
            parts.append("%s:-" % Path(text).name)
    return "|".join(parts)


def tag_generation() -> str:
    """Compact generation token for anything derived from the tag stores."""
    from services.tag_aggregate import read_tag_view_revision

    token = read_tag_view_revision()
    return "tags:%s" % (token.cache_identity,)


def reset_for_tests() -> None:
    with _lock:
        _ready_paths.clear()
        _inflight.clear()
