"""Persistent bounded JPEG cache derived from permanent AVIF thumbnails."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config import (
    JPEG_THUMBNAIL_CACHE_DIR,
    JPEG_THUMBNAIL_CACHE_LOW_BYTES,
    JPEG_THUMBNAIL_CACHE_MAX_BYTES,
    JPEG_THUMBNAIL_CACHE_MIN_FREE_BYTES,
    JPEG_THUMBNAIL_CACHE_MIN_FREE_RATIO,
    JPEG_THUMBNAIL_QUALITY,
)

CONVERTER_IMPLEMENTATION_VERSION = "jpeg-q85-v2"

logger = logging.getLogger(__name__)


class JpegCacheError(RuntimeError):
    """Base error for the derived JPEG cache."""


class JpegConversionError(JpegCacheError):
    """The source AVIF could not be converted without changing its content."""


@dataclass(frozen=True)
class JpegCacheResult:
    data: bytes
    key: str
    etag: str
    cache_hit: bool


class JpegThumbnailCache:
    def __init__(
        self,
        root: str | Path,
        *,
        quality: int = JPEG_THUMBNAIL_QUALITY,
        max_bytes: int = JPEG_THUMBNAIL_CACHE_MAX_BYTES,
        low_bytes: int = JPEG_THUMBNAIL_CACHE_LOW_BYTES,
        min_free_bytes: int = JPEG_THUMBNAIL_CACHE_MIN_FREE_BYTES,
        min_free_ratio: float = JPEG_THUMBNAIL_CACHE_MIN_FREE_RATIO,
        hot_ratio: float = 0.80,
        lease_seconds: float = 60.0,
        access_batch_size: int = 64,
        access_flush_seconds: float = 5.0,
        converter_version: str = CONVERTER_IMPLEMENTATION_VERSION,
        background_flush: bool = True,
        disk_usage: Callable[[str], object] = shutil.disk_usage,
    ) -> None:
        if not 0 < low_bytes <= max_bytes:
            raise ValueError("low_bytes must be positive and no greater than max_bytes")
        if not 0 < hot_ratio < 1:
            raise ValueError("hot_ratio must be between zero and one")

        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "index.sqlite3"
        self.quality = quality
        self.max_bytes = max_bytes
        self.low_bytes = low_bytes
        self.min_free_bytes = min_free_bytes
        self.min_free_ratio = min_free_ratio
        self.hot_ratio = hot_ratio
        self.lease_seconds = lease_seconds
        self.access_batch_size = access_batch_size
        self.access_flush_seconds = access_flush_seconds
        self.converter_version = converter_version
        self.disk_usage = disk_usage
        self._pending_access: dict[str, tuple[int, float]] = {}
        self._pending_lock = threading.Lock()
        self._last_access_flush = time.monotonic()
        self._closed = False
        self._flush_stop = threading.Event()
        self._flush_thread: threading.Thread | None = None
        self._initialize()
        if background_flush and access_flush_seconds > 0:
            self._flush_thread = threading.Thread(
                target=self._flush_loop,
                name="jpeg-cache-access-flush",
                daemon=True,
            )
            self._flush_thread.start()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    @contextlib.contextmanager
    def _connection(self):
        with contextlib.closing(self._connect()) as connection:
            with connection:
                yield connection

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS entries (
                    cache_key TEXT PRIMARY KEY,
                    relative_path TEXT NOT NULL,
                    etag TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    last_access REAL NOT NULL,
                    hit_count INTEGER NOT NULL,
                    segment TEXT NOT NULL CHECK(segment IN ('cold', 'hot'))
                );
                CREATE INDEX IF NOT EXISTS idx_entries_segment_access
                    ON entries(segment, last_access);
                CREATE TABLE IF NOT EXISTS leases (
                    cache_key TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS metrics (
                    name TEXT PRIMARY KEY,
                    value INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            try:
                connection.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower():
                    raise

    def cache_key(self, avif_data: bytes) -> str:
        digest = hashlib.sha256()
        digest.update(avif_data)
        digest.update(
            f"|jpeg|q={self.quality}|{self.converter_version}".encode("ascii")
        )
        return digest.hexdigest()

    def get_or_create(
        self,
        avif_data: bytes,
        converter: Callable[[bytes, int], bytes],
    ) -> JpegCacheResult:
        key = self.cache_key(avif_data)
        cached = self._read_entry(key)
        if cached is not None:
            self._record_access(key, cached[3])
            return JpegCacheResult(cached[0], key, cached[1], True)

        self._increment_metric("misses")
        owner = uuid.uuid4().hex
        while True:
            if self._acquire_lease(key, owner):
                heartbeat_stop: threading.Event | None = None
                heartbeat: threading.Thread | None = None
                try:
                    cached = self._read_entry(key)
                    if cached is not None:
                        self._record_access(key, cached[3])
                        return JpegCacheResult(cached[0], key, cached[1], True)

                    heartbeat_stop = threading.Event()
                    heartbeat = threading.Thread(
                        target=self._lease_heartbeat,
                        args=(key, owner, heartbeat_stop),
                        name=f"jpeg-cache-lease-{key[:8]}",
                        daemon=True,
                    )
                    heartbeat.start()
                    try:
                        jpeg_data = converter(avif_data, self.quality)
                    except JpegConversionError:
                        self._increment_metric("failures")
                        raise
                    except Exception as exc:
                        self._increment_metric("failures")
                        raise JpegConversionError(str(exc)) from exc

                    if not self._is_valid_jpeg(jpeg_data):
                        self._increment_metric("failures")
                        raise JpegConversionError("converter returned invalid JPEG data")

                    try:
                        self._enforce_limits(required_bytes=len(jpeg_data))
                        result = self._store(key, jpeg_data)
                        self._increment_metric("conversions")
                        self._enforce_limits()
                        return result
                    except JpegCacheError:
                        raise
                    except (OSError, sqlite3.Error) as exc:
                        try:
                            self._increment_metric("failures")
                        except sqlite3.Error:
                            pass
                        raise JpegCacheError(f"JPEG cache storage failed: {exc}") from exc
                finally:
                    if heartbeat_stop is not None:
                        heartbeat_stop.set()
                    if heartbeat is not None:
                        heartbeat.join(timeout=min(1.0, self.lease_seconds))
                    self._release_lease(key, owner)

            deadline = time.monotonic() + self.lease_seconds
            while time.monotonic() < deadline:
                time.sleep(0.05)
                cached = self._read_entry(key)
                if cached is not None:
                    self._record_access(key, cached[3])
                    return JpegCacheResult(cached[0], key, cached[1], True)
                if not self._lease_is_active(key):
                    break

    def flush_accesses(self) -> None:
        with self._pending_lock:
            pending = self._pending_access
            self._pending_access = {}
            self._last_access_flush = time.monotonic()
        if not pending:
            return

        try:
            with self._connection() as connection:
                total_hits = 0
                for key, (count, last_access) in pending.items():
                    connection.execute(
                        """
                        UPDATE entries
                        SET hit_count = hit_count + ?, last_access = ?
                        WHERE cache_key = ?
                        """,
                        (count, last_access, key),
                    )
                    total_hits += count
                self._increment_metric_in_connection(connection, "hits", total_hits)
        except Exception:
            with self._pending_lock:
                for key, (count, last_access) in pending.items():
                    queued_count, queued_access = self._pending_access.get(
                        key, (0, last_access)
                    )
                    self._pending_access[key] = (
                        queued_count + count,
                        max(queued_access, last_access),
                    )
            raise

    def stats(self) -> dict[str, int | float]:
        with self._connection() as connection:
            segments = connection.execute(
                """
                SELECT segment, COUNT(*) AS entry_count,
                       COALESCE(SUM(size_bytes), 0) AS size_bytes
                FROM entries GROUP BY segment
                """
            ).fetchall()
            metrics = connection.execute("SELECT name, value FROM metrics").fetchall()

        by_segment = {
            row["segment"]: (row["entry_count"], row["size_bytes"])
            for row in segments
        }
        usage = self.disk_usage(str(self.root))
        cold_count, cold_bytes = by_segment.get("cold", (0, 0))
        hot_count, hot_bytes = by_segment.get("hot", (0, 0))
        result: dict[str, int | float] = {
            "total_entries": cold_count + hot_count,
            "total_bytes": cold_bytes + hot_bytes,
            "cold_entries": cold_count,
            "cold_bytes": cold_bytes,
            "hot_entries": hot_count,
            "hot_bytes": hot_bytes,
            "max_bytes": self.max_bytes,
            "low_bytes": self.low_bytes,
            "minimum_free_bytes": max(
                self.min_free_bytes, int(usage.total * self.min_free_ratio)
            ),
            "disk_free_bytes": usage.free,
        }
        result.update({row["name"]: row["value"] for row in metrics})
        with self._pending_lock:
            pending_hits = sum(count for count, _ in self._pending_access.values())
        result["hits"] = int(result.get("hits", 0)) + pending_hits
        for name in ("hits", "misses", "conversions", "evictions", "failures"):
            result.setdefault(name, 0)
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._flush_stop.set()
        if self._flush_thread is not None:
            self._flush_thread.join(timeout=self.access_flush_seconds + 1.0)
        self.flush_accesses()

    def _flush_loop(self) -> None:
        while not self._flush_stop.wait(self.access_flush_seconds):
            try:
                self.flush_accesses()
            except Exception as exc:
                logger.warning("JPEG cache access flush failed: %s", exc)

    def _read_entry(self, key: str) -> tuple[bytes, str, int, str] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT relative_path, etag, size_bytes, segment
                FROM entries WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
        if row is None:
            return None

        try:
            path = self._safe_path(row["relative_path"])
            data = path.read_bytes()
        except (OSError, JpegCacheError):
            self._remove_entry(key, row["relative_path"], count_eviction=False)
            return None

        if len(data) != row["size_bytes"] or not self._is_valid_jpeg(data):
            self._remove_entry(key, row["relative_path"], count_eviction=False)
            return None
        return data, row["etag"], row["size_bytes"], row["segment"]

    def _record_access(self, key: str, segment: str) -> None:
        now = time.time()
        if segment == "cold":
            with self._connection() as connection:
                connection.execute(
                    """
                    UPDATE entries
                    SET hit_count = hit_count + 1, last_access = ?, segment = 'hot'
                    WHERE cache_key = ?
                    """,
                    (now, key),
                )
                self._increment_metric_in_connection(connection, "hits", 1)
            self._enforce_limits()
            return

        should_flush = False
        with self._pending_lock:
            count, _ = self._pending_access.get(key, (0, now))
            self._pending_access[key] = (count + 1, now)
            should_flush = (
                len(self._pending_access) >= self.access_batch_size
                or time.monotonic() - self._last_access_flush >= self.access_flush_seconds
            )
        if should_flush:
            self.flush_accesses()

    def _store(self, key: str, data: bytes) -> JpegCacheResult:
        relative_path = f"{key[:2]}/{key[2:4]}/{key}.jpg"
        path = self._safe_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        etag = hashlib.sha256(data).hexdigest()
        try:
            with temporary.open("xb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            if not self._is_valid_jpeg(temporary.read_bytes()):
                raise JpegConversionError("temporary JPEG validation failed")
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

        now = time.time()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO entries(
                    cache_key, relative_path, etag, size_bytes,
                    last_access, hit_count, segment
                ) VALUES (?, ?, ?, ?, ?, 1, 'cold')
                ON CONFLICT(cache_key) DO UPDATE SET
                    relative_path = excluded.relative_path,
                    etag = excluded.etag,
                    size_bytes = excluded.size_bytes,
                    last_access = excluded.last_access,
                    hit_count = 1,
                    segment = 'cold'
                """,
                (key, relative_path, etag, len(data), now),
            )
        return JpegCacheResult(data, key, etag, False)

    def _acquire_lease(self, key: str, owner: str) -> bool:
        now = time.time()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT owner, expires_at FROM leases WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is not None and row["expires_at"] > now and row["owner"] != owner:
                connection.rollback()
                return False
            connection.execute(
                """
                INSERT INTO leases(cache_key, owner, expires_at) VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    owner = excluded.owner, expires_at = excluded.expires_at
                """,
                (key, owner, now + self.lease_seconds),
            )
            connection.commit()
            return True

    def _lease_is_active(self, key: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT expires_at FROM leases WHERE cache_key = ?", (key,)
            ).fetchone()
        return row is not None and row["expires_at"] > time.time()

    def _lease_heartbeat(
        self, key: str, owner: str, stop_event: threading.Event
    ) -> None:
        interval = max(0.05, min(1.0, self.lease_seconds / 3.0))
        while not stop_event.wait(interval):
            try:
                with self._connection() as connection:
                    cursor = connection.execute(
                        """
                        UPDATE leases SET expires_at = ?
                        WHERE cache_key = ? AND owner = ?
                        """,
                        (time.time() + self.lease_seconds, key, owner),
                    )
                if cursor.rowcount == 0:
                    return
            except sqlite3.Error as exc:
                logger.warning("JPEG cache lease heartbeat failed for %s: %s", key, exc)

    def _release_lease(self, key: str, owner: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM leases WHERE cache_key = ? AND owner = ?", (key, owner)
            )

    def _enforce_limits(self, required_bytes: int = 0) -> None:
        self.flush_accesses()
        with self._connection() as connection:
            initial_total = connection.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM entries"
            ).fetchone()[0]

        hot_cap = int(self.max_bytes * self.hot_ratio)
        self._demote_hot_overflow(hot_cap)

        usage = self.disk_usage(str(self.root))
        reserve = max(self.min_free_bytes, int(usage.total * self.min_free_ratio))
        target_total = self.low_bytes if initial_total > self.max_bytes else self.max_bytes
        bytes_needed = max(0, reserve + required_bytes - usage.free)
        self._evict_for_pressure(target_total, bytes_needed)
        if required_bytes:
            remaining = self.disk_usage(str(self.root)).free
            if remaining < reserve + required_bytes:
                self._increment_metric("failures")
                raise JpegCacheError(
                    "insufficient free disk space for the JPEG cache safety reserve"
                )

    def _demote_hot_overflow(self, hot_cap: int) -> None:
        with self._connection() as connection:
            hot_bytes = connection.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM entries WHERE segment = 'hot'"
            ).fetchone()[0]
            if hot_bytes <= hot_cap:
                return
            rows = connection.execute(
                """
                SELECT cache_key, size_bytes FROM entries
                WHERE segment = 'hot' ORDER BY last_access ASC
                """
            ).fetchall()
            for row in rows:
                connection.execute(
                    "UPDATE entries SET segment = 'cold' WHERE cache_key = ?",
                    (row["cache_key"],),
                )
                hot_bytes -= row["size_bytes"]
                if hot_bytes <= hot_cap:
                    break

    def _evict_for_pressure(self, target_total: int, bytes_needed: int) -> None:
        with self._connection() as connection:
            total = connection.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM entries"
            ).fetchone()[0]
            rows = connection.execute(
                """
                SELECT cache_key, relative_path, size_bytes FROM entries
                ORDER BY CASE segment WHEN 'cold' THEN 0 ELSE 1 END,
                         last_access ASC
                """
            ).fetchall()
        removed = 0
        for row in rows:
            if total <= target_total and removed >= bytes_needed:
                break
            self._remove_entry(row["cache_key"], row["relative_path"], count_eviction=True)
            total -= row["size_bytes"]
            removed += row["size_bytes"]

    def _remove_entry(self, key: str, relative_path: str, *, count_eviction: bool) -> None:
        try:
            path = self._safe_path(relative_path)
            path.unlink(missing_ok=True)
        except (OSError, JpegCacheError):
            pass
        with self._connection() as connection:
            connection.execute("DELETE FROM entries WHERE cache_key = ?", (key,))
        if count_eviction:
            self._increment_metric("evictions")

    def _safe_path(self, relative_path: str) -> Path:
        normalized = str(relative_path).replace("\\", "/")
        path = (self.root / normalized).resolve()
        if path != self.root and self.root not in path.parents:
            raise JpegCacheError("cache entry escaped the dedicated JPEG cache directory")
        return path

    def _increment_metric(self, name: str, amount: int = 1) -> None:
        with self._connection() as connection:
            self._increment_metric_in_connection(connection, name, amount)

    @staticmethod
    def _increment_metric_in_connection(
        connection: sqlite3.Connection, name: str, amount: int
    ) -> None:
        if amount <= 0:
            return
        connection.execute(
            """
            INSERT INTO metrics(name, value) VALUES (?, ?)
            ON CONFLICT(name) DO UPDATE SET value = value + excluded.value
            """,
            (name, amount),
        )

    @staticmethod
    def _is_valid_jpeg(data: bytes) -> bool:
        return len(data) >= 4 and data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")


_cache: JpegThumbnailCache | None = None
_cache_lock = threading.Lock()


def get_jpeg_converter_version() -> str:
    try:
        import pyvips

        pyvips_version = getattr(pyvips, "__version__", "unknown")
        libvips_version = ".".join(str(pyvips.version(index)) for index in range(3))
        return (
            f"{CONVERTER_IMPLEMENTATION_VERSION}"
            f"|pyvips={pyvips_version}|libvips={libvips_version}"
        )
    except Exception:
        return f"{CONVERTER_IMPLEMENTATION_VERSION}|pyvips=unavailable"


def get_jpeg_thumbnail_cache() -> JpegThumbnailCache:
    global _cache
    if _cache is None:
        with _cache_lock:
            if _cache is None:
                _cache = JpegThumbnailCache(
                    JPEG_THUMBNAIL_CACHE_DIR,
                    converter_version=get_jpeg_converter_version(),
                )
    return _cache


def close_jpeg_thumbnail_cache() -> None:
    global _cache
    with _cache_lock:
        cache = _cache
        _cache = None
    if cache is not None:
        cache.close()
