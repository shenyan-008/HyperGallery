# PURPOSE: Unified bounded SSD media cache pool for videos (remux/transcode/HLS/sprites), 2K viewport images, and hot/prewarmed originals.
# WHEN: Used by routes/viewer.py, routes/ssd_cache.py, services/video*.py, and background folder/favorites prewarm jobs.
# MAINTAIN: Keep stdlib-only (plus config/settings_store), thread-safe, crash-safe (atomic writes), and cross-platform (Windows + Linux/Synology Docker).
# DO NOT: Mutate files under SOURCE_DIR or allow cache writes to exhaust disk free space headroom.
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sqlite3
import threading
import time
import uuid
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_GIB = 1024 ** 3
_MIB = 1024 ** 2

KIND_VIDEO_REMUX = "video_remux"
KIND_VIDEO_TRANSCODE = "video_transcode"
KIND_VIDEO_HLS = "video_hls"
KIND_VIDEO_SPRITE = "video_sprite"
KIND_VIEWPORT_IMAGE = "viewport_image"
KIND_ORIGINAL_IMAGE = "original_image"

ALL_KINDS = (
    KIND_VIDEO_REMUX,
    KIND_VIDEO_TRANSCODE,
    KIND_VIDEO_HLS,
    KIND_VIDEO_SPRITE,
    KIND_VIEWPORT_IMAGE,
    KIND_ORIGINAL_IMAGE,
)

VIDEO_KINDS = frozenset({KIND_VIDEO_REMUX, KIND_VIDEO_TRANSCODE, KIND_VIDEO_HLS, KIND_VIDEO_SPRITE})

KIND_WEIGHTS: dict[str, float] = {
    KIND_VIDEO_REMUX: 3.0,
    KIND_VIDEO_TRANSCODE: 3.0,
    KIND_VIDEO_HLS: 3.0,
    KIND_VIDEO_SPRITE: 2.0,
    KIND_VIEWPORT_IMAGE: 2.0,
    KIND_ORIGINAL_IMAGE: 1.0,
}

EVICTION_POLICIES = ("smart_decay", "lru", "lru_ttl")

_SETTING_KEY = "media_ssd_cache_config_v1"
_HIGH_WATER_RATIO = 0.90
_LOW_WATER_RATIO = 0.80
_PROBATION_MAX_RATIO = 0.20
_MAX_ACCESS_TRACKER_ROWS = 50000

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "cache_dir": "",  # Empty means <DATABASE_DIR>/cache/media_ssd
    "max_gb": 50.0,
    "min_free_gb": 10.0,
    "min_free_ratio": 0.08,
    "eviction_policy": "smart_decay",  # smart_decay | lru | lru_ttl
    "half_life_days": 14.0,
    "max_age_days": 30,
    "cache_video_enabled": True,
    "video_max_file_mb": 2048,         # 2 GiB cap per video cache item
    "cache_viewport_enabled": True,
    "viewport_max_edge": 2560,
    "viewport_trigger_mb": 12.0,       # Trigger 2K viewport layer for originals >= 12 MB or >= 20 MP
    "viewport_trigger_mp": 20.0,
    "cache_original_enabled": True,
    "original_max_file_mb": 50,        # 50 MiB cap per original image
    "original_first_visit_cache": False,  # False = promote only on revisit>=2, favorite, or explicit prewarm
}


def _default_cache_dir() -> str:
    env_dir = str(os.environ.get("AISMART_MEDIA_SSD_CACHE_DIR", "") or "").strip()
    if env_dir:
        return os.path.abspath(env_dir)
    import config

    return os.path.abspath(os.path.join(config.DATABASE_DIR, "cache", "media_ssd"))


def _clamp_float(val: Any, low: float, high: float, default: float) -> float:
    try:
        num = float(val)
        if not math.isfinite(num):
            return default
        return max(low, min(high, num))
    except (TypeError, ValueError):
        return default


def _clamp_int(val: Any, low: int, high: int, default: int) -> int:
    try:
        return max(low, min(high, int(round(float(val)))))
    except (TypeError, ValueError):
        return default


def _to_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    return default


def normalize_config(raw: Optional[dict[str, Any]]) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    policy = str(src.get("eviction_policy", DEFAULT_CONFIG["eviction_policy"]) or "").strip().lower()
    if policy not in EVICTION_POLICIES:
        policy = DEFAULT_CONFIG["eviction_policy"]
    raw_dir = str(src.get("cache_dir", "") or "").strip()
    return {
        "enabled": _to_bool(src.get("enabled"), DEFAULT_CONFIG["enabled"]),
        "cache_dir": raw_dir,
        "effective_cache_dir": os.path.abspath(raw_dir) if raw_dir else _default_cache_dir(),
        "max_gb": round(_clamp_float(src.get("max_gb"), 0.25, 10240.0, DEFAULT_CONFIG["max_gb"]), 2),
        "min_free_gb": round(_clamp_float(src.get("min_free_gb"), 0.5, 2048.0, DEFAULT_CONFIG["min_free_gb"]), 2),
        "min_free_ratio": round(_clamp_float(src.get("min_free_ratio"), 0.01, 0.50, DEFAULT_CONFIG["min_free_ratio"]), 3),
        "eviction_policy": policy,
        "half_life_days": round(_clamp_float(src.get("half_life_days"), 1.0, 365.0, DEFAULT_CONFIG["half_life_days"]), 1),
        "max_age_days": _clamp_int(src.get("max_age_days"), 1, 3650, DEFAULT_CONFIG["max_age_days"]),
        "cache_video_enabled": _to_bool(src.get("cache_video_enabled"), DEFAULT_CONFIG["cache_video_enabled"]),
        "video_max_file_mb": _clamp_int(src.get("video_max_file_mb"), 64, 16384, DEFAULT_CONFIG["video_max_file_mb"]),
        "cache_viewport_enabled": _to_bool(src.get("cache_viewport_enabled"), DEFAULT_CONFIG["cache_viewport_enabled"]),
        "viewport_max_edge": _clamp_int(src.get("viewport_max_edge"), 1280, 4096, DEFAULT_CONFIG["viewport_max_edge"]),
        "viewport_trigger_mb": round(_clamp_float(src.get("viewport_trigger_mb"), 2.0, 200.0, DEFAULT_CONFIG["viewport_trigger_mb"]), 1),
        "viewport_trigger_mp": round(_clamp_float(src.get("viewport_trigger_mp"), 6.0, 200.0, DEFAULT_CONFIG["viewport_trigger_mp"]), 1),
        "cache_original_enabled": _to_bool(src.get("cache_original_enabled"), DEFAULT_CONFIG["cache_original_enabled"]),
        "original_max_file_mb": _clamp_int(src.get("original_max_file_mb"), 2, 512, DEFAULT_CONFIG["original_max_file_mb"]),
        "original_first_visit_cache": _to_bool(
            src.get("original_first_visit_cache"),
            DEFAULT_CONFIG["original_first_visit_cache"],
        ),
    }


def make_cache_key(
    kind: str,
    source_rel: str,
    source_size: int,
    source_mtime_ns: int,
    variant: str = "",
) -> str:
    norm_rel = str(source_rel or "").replace("\\", "/").lstrip("/")
    raw = f"{kind}|{norm_rel}|{int(source_size)}|{int(source_mtime_ns)}|{variant}"
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:32]


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for root_dir, _, files in os.walk(path):
            for fname in files:
                try:
                    total += os.path.getsize(os.path.join(root_dir, fname))
                except OSError:
                    continue
    except OSError:
        return 0
    return total


def _remove_storage_path(abs_path: Path, is_dir: bool, *, allowed_root: Optional[Path] = None) -> None:
    try:
        if allowed_root is not None:
            resolved_root = allowed_root.resolve()
            resolved_target = abs_path.resolve()
            if resolved_target == resolved_root or resolved_root not in resolved_target.parents:
                logger.warning("Refusing to delete path outside SSD cache root: %s", abs_path)
                return
        if is_dir or abs_path.is_dir():
            shutil.rmtree(abs_path, ignore_errors=True)
        elif abs_path.exists():
            abs_path.unlink(missing_ok=True)
    except OSError:
        pass


def _validate_custom_cache_dir(target_dir: Path) -> None:
    """Reject unsafe cache paths (drive/FS root, SOURCE_DIR, DATABASE_DIR itself, or repo root)."""
    resolved = target_dir.resolve()
    if resolved.parent == resolved:
        raise ValueError(f"缓存目录不能是磁盘或文件系统根目录: {resolved}")

    import config as _cfg

    repo_root = Path(__file__).resolve().parent.parent
    if resolved == repo_root:
        raise ValueError(f"缓存目录不能直接指向程序根目录，请指定专用子目录: {resolved}")

    src_raw = str(getattr(_cfg, "SOURCE_DIR", "") or "").strip()
    if src_raw:
        try:
            src_root = Path(src_raw).resolve()
            if resolved == src_root or src_root in resolved.parents:
                raise ValueError(f"为保护原图安全，缓存目录禁止放在媒体源目录或其子目录内: {src_root}")
        except ValueError:
            raise
        except OSError:
            pass

    db_raw = str(getattr(_cfg, "DATABASE_DIR", "") or "").strip()
    if db_raw:
        try:
            db_root = Path(db_raw).resolve()
            if resolved == db_root:
                raise ValueError(f"缓存目录不能直接指向数据库根目录，请使用子目录（如 {db_root / 'cache' / 'media_ssd'}）")
        except ValueError:
            raise
        except OSError:
            pass


class MediaSSDCache:
    """Unified bounded SSD media cache pool with SLRU + time-decay / LRU / LRU+TTL eviction."""

    def __init__(
        self,
        *,
        disk_usage_fn: Callable[[str], Any] = shutil.disk_usage,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.RLock()
        self._disk_usage = disk_usage_fn
        self._now = now_fn
        self._config_cache: Optional[dict[str, Any]] = None
        self._config_db_path: Optional[str] = None
        self._initialized_roots: set[str] = set()
        self._metrics = {
            "hits": 0,
            "misses": 0,
            "writes": 0,
            "evictions": 0,
            "evicted_bytes": 0,
        }
        self._prewarm_lock = threading.Lock()
        self._prewarm_state: dict[str, Any] = {
            "running": False,
            "scope": "",
            "target": "",
            "total": 0,
            "done": 0,
            "cached": 0,
            "skipped": 0,
            "errors": 0,
            "bytes_written": 0,
            "started_at": 0.0,
            "finished_at": 0.0,
            "message": "",
        }
        self._prewarm_cancel = threading.Event()
        self._bg_copy_inflight: set[str] = set()

    def _current_settings_db(self) -> str:
        import config
        return os.path.abspath(config.SETTINGS_DB_PATH)

    def get_config(self, *, force_reload: bool = False) -> dict[str, Any]:
        settings_db = self._current_settings_db()
        with self._lock:
            if not force_reload and self._config_cache is not None and self._config_db_path == settings_db:
                return dict(self._config_cache)
            raw_dict: dict[str, Any] = {}
            try:
                from services.settings_store import get_setting
                raw_json = get_setting(_SETTING_KEY)
                if raw_json:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict):
                        raw_dict = parsed
            except Exception as exc:
                logger.debug("read media_ssd_cache settings failed: %s", exc)
            cfg = normalize_config(raw_dict)
            self._config_cache = cfg
            self._config_db_path = settings_db
            return dict(cfg)

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ValueError("配置必须是 JSON 对象")
        current = self.get_config(force_reload=True)
        merged = {**current, **patch}
        merged.pop("effective_cache_dir", None)
        cfg = normalize_config(merged)

        # Validate target directory is safe & writable when enabled or explicitly configured
        target_dir = Path(cfg["effective_cache_dir"])
        if cfg["cache_dir"]:
            _validate_custom_cache_dir(target_dir)
        if cfg["enabled"]:
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                probe = target_dir / f".write_probe_{os.getpid()}_{uuid.uuid4().hex[:8]}"
                probe.write_bytes(b"ok")
                probe.unlink(missing_ok=True)
            except OSError as exc:
                raise ValueError(f"缓存目录不可写 ({target_dir}): {exc}") from exc

        to_store = {k: v for k, v in cfg.items() if k != "effective_cache_dir"}
        from services.settings_store import set_setting
        set_setting(_SETTING_KEY, json.dumps(to_store, ensure_ascii=False))

        with self._lock:
            self._config_cache = cfg
            self._config_db_path = self._current_settings_db()

        if cfg["enabled"]:
            self.evict_if_needed(force=True)
        return dict(cfg)

    def _root_path(self, cfg: Optional[dict[str, Any]] = None) -> Path:
        c = cfg or self.get_config()
        return Path(c["effective_cache_dir"])

    def _connect(self, root: Path) -> sqlite3.Connection:
        root_str = str(root)
        root.mkdir(parents=True, exist_ok=True)
        db_path = root / "media_cache_index.sqlite3"
        conn = sqlite3.connect(str(db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        if root_str not in self._initialized_roots:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    source_rel TEXT NOT NULL,
                    source_size INTEGER NOT NULL,
                    source_mtime_ns INTEGER NOT NULL,
                    variant TEXT NOT NULL DEFAULT '',
                    rel_storage TEXT NOT NULL,
                    is_dir INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    zone TEXT NOT NULL DEFAULT 'protected',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS ix_cache_entries_kind_access
                    ON cache_entries(kind, last_accessed_at);
                CREATE INDEX IF NOT EXISTS ix_cache_entries_zone_access
                    ON cache_entries(zone, last_accessed_at);
                CREATE INDEX IF NOT EXISTS ix_cache_entries_source
                    ON cache_entries(source_rel);
                CREATE TABLE IF NOT EXISTS access_tracker (
                    source_key TEXT PRIMARY KEY,
                    hits INTEGER NOT NULL DEFAULT 1,
                    last_seen REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_access_tracker_seen
                    ON access_tracker(last_seen);
                """
            )
            self._initialized_roots.add(root_str)
        return conn

    def is_kind_enabled(self, kind: str, cfg: Optional[dict[str, Any]] = None) -> bool:
        c = cfg or self.get_config()
        if not c["enabled"]:
            return False
        if kind in VIDEO_KINDS:
            return bool(c["cache_video_enabled"])
        if kind == KIND_VIEWPORT_IMAGE:
            return bool(c["cache_viewport_enabled"])
        if kind == KIND_ORIGINAL_IMAGE:
            return bool(c["cache_original_enabled"])
        return False

    def max_item_bytes_for_kind(self, kind: str, cfg: Optional[dict[str, Any]] = None) -> int:
        c = cfg or self.get_config()
        if kind in VIDEO_KINDS:
            return int(c["video_max_file_mb"]) * _MIB
        if kind == KIND_VIEWPORT_IMAGE:
            return 32 * _MIB
        if kind == KIND_ORIGINAL_IMAGE:
            return int(c["original_max_file_mb"]) * _MIB
        return 64 * _MIB

    def _has_disk_headroom(self, root: Path, incoming_bytes: int, cfg: dict[str, Any]) -> bool:
        try:
            root.mkdir(parents=True, exist_ok=True)
            usage = self._disk_usage(str(root))
            free_after = int(usage.free) - max(0, int(incoming_bytes))
            total = max(1, int(usage.total))
            min_free_bytes = int(float(cfg["min_free_gb"]) * _GIB)
            min_ratio = float(cfg["min_free_ratio"])
            if free_after < min_free_bytes:
                return False
            if (free_after / float(total)) < min_ratio:
                return False
            return True
        except OSError:
            return False

    def get_entry(
        self,
        kind: str,
        source_rel: str,
        source_size: int,
        source_mtime_ns: int,
        variant: str = "",
        *,
        record_metric: bool = True,
    ) -> Optional[dict[str, Any]]:
        cfg = self.get_config()
        if not self.is_kind_enabled(kind, cfg):
            return None

        key = make_cache_key(kind, source_rel, source_size, source_mtime_ns, variant)
        root = self._root_path(cfg)
        now = self._now()

        with self._lock:
            conn = self._connect(root)
            try:
                row = conn.execute(
                    "SELECT * FROM cache_entries WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    if record_metric:
                        self._metrics["misses"] += 1
                    return None

                # TTL expiration check when lru_ttl policy is active
                if cfg["eviction_policy"] == "lru_ttl":
                    max_age_sec = int(cfg["max_age_days"]) * 86400.0
                    if (now - float(row["last_accessed_at"])) > max_age_sec:
                        storage_path = root / row["rel_storage"]
                        _remove_storage_path(storage_path, bool(row["is_dir"]), allowed_root=root)
                        conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
                        conn.commit()
                        self._metrics["evictions"] += 1
                        self._metrics["evicted_bytes"] += int(row["size_bytes"] or 0)
                        if record_metric:
                            self._metrics["misses"] += 1
                        return None

                storage_path = root / row["rel_storage"]
                is_dir = bool(row["is_dir"])
                exists = storage_path.is_dir() if is_dir else storage_path.is_file()
                if not exists:
                    conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
                    conn.commit()
                    if record_metric:
                        self._metrics["misses"] += 1
                    return None

                new_hits = int(row["hit_count"] or 0) + 1
                new_zone = "protected" if (new_hits >= 2 or row["zone"] == "protected" or row["pinned"]) else "probation"
                conn.execute(
                    "UPDATE cache_entries SET hit_count = ?, last_accessed_at = ?, zone = ? WHERE cache_key = ?",
                    (new_hits, now, new_zone, key),
                )
                conn.commit()
                if record_metric:
                    self._metrics["hits"] += 1
                try:
                    meta = json.loads(row["meta_json"] or "{}")
                except Exception:
                    meta = {}
                return {
                    "cache_key": key,
                    "kind": row["kind"],
                    "path": str(storage_path),
                    "is_dir": is_dir,
                    "size_bytes": int(row["size_bytes"] or 0),
                    "hit_count": new_hits,
                    "zone": new_zone,
                    "pinned": bool(row["pinned"]),
                    "meta": meta,
                }
            finally:
                conn.close()

    def record_original_visit(
        self,
        source_rel: str,
        source_size: int,
        source_mtime_ns: int,
    ) -> int:
        """Increment lightweight visit counter for cold original images (used for revisit>=2 promotion)."""
        cfg = self.get_config()
        if not self.is_kind_enabled(KIND_ORIGINAL_IMAGE, cfg):
            return 0
        key = make_cache_key("visit", source_rel, source_size, source_mtime_ns, "")
        root = self._root_path(cfg)
        now = self._now()
        with self._lock:
            conn = self._connect(root)
            try:
                conn.execute(
                    """
                    INSERT INTO access_tracker(source_key, hits, last_seen)
                    VALUES(?, 1, ?)
                    ON CONFLICT(source_key) DO UPDATE SET hits = hits + 1, last_seen = excluded.last_seen
                    """,
                    (key, now),
                )
                row = conn.execute(
                    "SELECT hits FROM access_tracker WHERE source_key = ?",
                    (key,),
                ).fetchone()
                hits = int(row["hits"]) if row else 1
                # Opportunistically bound tracker table size
                count_row = conn.execute("SELECT COUNT(*) AS c FROM access_tracker").fetchone()
                if count_row and int(count_row["c"]) > _MAX_ACCESS_TRACKER_ROWS:
                    excess = int(count_row["c"]) - int(_MAX_ACCESS_TRACKER_ROWS * 0.85)
                    conn.execute(
                        "DELETE FROM access_tracker WHERE source_key IN ("
                        "SELECT source_key FROM access_tracker ORDER BY last_seen ASC LIMIT ?"
                        ")",
                        (max(100, excess),),
                    )
                conn.commit()
                return hits
            finally:
                conn.close()

    def _storage_rel_for_key(self, kind: str, key: str, ext: str = "") -> str:
        clean_ext = ""
        if ext:
            clean_ext = ext if ext.startswith(".") else f".{ext}"
            clean_ext = "".join(ch for ch in clean_ext.lower() if ch.isalnum() or ch == ".")[:12]
        return f"{kind}/{key[:2]}/{key}{clean_ext}"

    def allocate_dir_for_entry(
        self,
        kind: str,
        source_rel: str,
        source_size: int,
        source_mtime_ns: int,
        variant: str = "",
    ) -> Optional[Path]:
        """Return a stable directory path inside the SSD cache for multi-file items (e.g. HLS segments)."""
        cfg = self.get_config()
        if not self.is_kind_enabled(kind, cfg):
            return None
        root = self._root_path(cfg)
        if not self._has_disk_headroom(root, 64 * _MIB, cfg):
            return None
        key = make_cache_key(kind, source_rel, source_size, source_mtime_ns, variant)
        rel_storage = self._storage_rel_for_key(kind, key, "")
        abs_dir = root / rel_storage
        abs_dir.mkdir(parents=True, exist_ok=True)
        return abs_dir

    def register_dir_entry(
        self,
        kind: str,
        source_rel: str,
        source_size: int,
        source_mtime_ns: int,
        abs_dir: str | Path,
        *,
        variant: str = "",
        pinned: bool = False,
        meta: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Register or refresh a directory-based cache entry (such as HLS segments) in the quota index."""
        cfg = self.get_config()
        if not self.is_kind_enabled(kind, cfg):
            return None
        root = self._root_path(cfg)
        target = Path(abs_dir).resolve()
        try:
            rel_storage = target.relative_to(root.resolve()).as_posix()
        except ValueError:
            return None
        size_bytes = _dir_size_bytes(target)
        key = make_cache_key(kind, source_rel, source_size, source_mtime_ns, variant)
        now = self._now()
        meta_json = json.dumps(meta or {}, ensure_ascii=False)

        with self._lock:
            conn = self._connect(root)
            try:
                existing = conn.execute(
                    "SELECT hit_count, created_at, pinned FROM cache_entries WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                hit_count = int(existing["hit_count"]) + 1 if existing else 1
                created_at = float(existing["created_at"]) if existing else now
                eff_pinned = 1 if (pinned or (existing and existing["pinned"])) else 0
                conn.execute(
                    """
                    INSERT INTO cache_entries(
                        cache_key, kind, source_rel, source_size, source_mtime_ns, variant,
                        rel_storage, is_dir, size_bytes, hit_count, zone, pinned,
                        created_at, last_accessed_at, meta_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 'protected', ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        size_bytes = excluded.size_bytes,
                        hit_count = excluded.hit_count,
                        pinned = excluded.pinned,
                        last_accessed_at = excluded.last_accessed_at,
                        meta_json = excluded.meta_json
                    """,
                    (
                        key, kind, str(source_rel), int(source_size), int(source_mtime_ns), variant,
                        rel_storage, int(size_bytes), hit_count, eff_pinned, created_at, now, meta_json,
                    ),
                )
                conn.commit()
                self._metrics["writes"] += 1
            finally:
                conn.close()
        self.evict_if_needed()
        return {
            "cache_key": key,
            "kind": kind,
            "path": str(target),
            "is_dir": True,
            "size_bytes": size_bytes,
            "meta": meta or {},
        }

    def put_file_atomic(
        self,
        kind: str,
        source_rel: str,
        source_size: int,
        source_mtime_ns: int,
        *,
        data: Optional[bytes] = None,
        src_file_path: Optional[str | Path] = None,
        move_src: bool = False,
        ext: str = "",
        variant: str = "",
        zone: str = "protected",
        pinned: bool = False,
        meta: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Atomically store a derived or hot media file in the SSD pool under strict size/disk guards."""
        cfg = self.get_config()
        if not self.is_kind_enabled(kind, cfg):
            return None

        if data is None and not src_file_path:
            return None

        if data is not None:
            incoming_size = len(data)
        else:
            try:
                incoming_size = os.path.getsize(src_file_path)  # type: ignore[arg-type]
            except OSError:
                return None

        if incoming_size <= 0:
            return None

        max_item = self.max_item_bytes_for_kind(kind, cfg)
        max_pool = int(float(cfg["max_gb"]) * _GIB)
        if incoming_size > max_item or incoming_size > max_pool:
            return None

        root = self._root_path(cfg)
        if not self._has_disk_headroom(root, incoming_size, cfg):
            logger.debug("SSD cache skipped (%s): low free disk headroom", kind)
            return None

        key = make_cache_key(kind, source_rel, source_size, source_mtime_ns, variant)
        rel_storage = self._storage_rel_for_key(kind, key, ext)
        final_path = root / rel_storage
        final_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = final_path.parent / f".{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"

        try:
            if data is not None:
                with open(tmp_path, "wb") as fh:
                    fh.write(data)
            elif move_src and src_file_path:
                try:
                    os.replace(str(src_file_path), str(tmp_path))
                except OSError:
                    shutil.copyfile(str(src_file_path), str(tmp_path))
                    try:
                        os.unlink(str(src_file_path))
                    except OSError:
                        pass
            elif src_file_path:
                shutil.copyfile(str(src_file_path), str(tmp_path))
            os.replace(str(tmp_path), str(final_path))
            actual_size = final_path.stat().st_size
        except OSError as exc:
            logger.debug("SSD cache write failed (%s): %s", kind, exc)
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

        now = self._now()
        eff_zone = "protected" if (zone == "protected" or pinned or kind != KIND_ORIGINAL_IMAGE) else "probation"
        meta_json = json.dumps(meta or {}, ensure_ascii=False)

        with self._lock:
            conn = self._connect(root)
            try:
                existing = conn.execute(
                    "SELECT hit_count, created_at, pinned, zone FROM cache_entries WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                hit_count = int(existing["hit_count"]) + 1 if existing else 1
                created_at = float(existing["created_at"]) if existing else now
                eff_pinned = 1 if (pinned or (existing and existing["pinned"])) else 0
                if existing and existing["zone"] == "protected":
                    eff_zone = "protected"
                conn.execute(
                    """
                    INSERT INTO cache_entries(
                        cache_key, kind, source_rel, source_size, source_mtime_ns, variant,
                        rel_storage, is_dir, size_bytes, hit_count, zone, pinned,
                        created_at, last_accessed_at, meta_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        rel_storage = excluded.rel_storage,
                        size_bytes = excluded.size_bytes,
                        hit_count = excluded.hit_count,
                        zone = excluded.zone,
                        pinned = excluded.pinned,
                        last_accessed_at = excluded.last_accessed_at,
                        meta_json = excluded.meta_json
                    """,
                    (
                        key, kind, str(source_rel), int(source_size), int(source_mtime_ns), variant,
                        rel_storage, int(actual_size), hit_count, eff_zone, eff_pinned,
                        created_at, now, meta_json,
                    ),
                )
                conn.commit()
                self._metrics["writes"] += 1
            finally:
                conn.close()

        self.evict_if_needed()
        return {
            "cache_key": key,
            "kind": kind,
            "path": str(final_path),
            "is_dir": False,
            "size_bytes": actual_size,
            "zone": eff_zone,
            "pinned": bool(eff_pinned),
            "meta": meta or {},
        }

    def schedule_original_copy_async(
        self,
        abs_source: str,
        source_rel: str,
        source_size: int,
        source_mtime_ns: int,
        *,
        zone: str = "protected",
        pinned: bool = False,
    ) -> bool:
        """Background copy of an already-read original image into SSD cache (deduped single-flight per key)."""
        cfg = self.get_config()
        if not self.is_kind_enabled(KIND_ORIGINAL_IMAGE, cfg):
            return False
        if source_size <= 0 or source_size > self.max_item_bytes_for_kind(KIND_ORIGINAL_IMAGE, cfg):
            return False
        key = make_cache_key(KIND_ORIGINAL_IMAGE, source_rel, source_size, source_mtime_ns, "")
        with self._lock:
            if key in self._bg_copy_inflight:
                return False
            self._bg_copy_inflight.add(key)

        ext = os.path.splitext(abs_source)[1].lower()

        def _worker() -> None:
            try:
                from services.media_io_scheduler import media_io_tracker
                if media_io_tracker.get_load_level() == "heavy":
                    return
                self.put_file_atomic(
                    KIND_ORIGINAL_IMAGE,
                    source_rel,
                    source_size,
                    source_mtime_ns,
                    src_file_path=abs_source,
                    ext=ext,
                    zone=zone,
                    pinned=pinned,
                )
            except Exception as exc:
                logger.debug("background SSD original cache copy failed (%s): %s", source_rel, exc)
            finally:
                with self._lock:
                    self._bg_copy_inflight.discard(key)

        t = threading.Thread(target=_worker, name="ssd-cache-copy", daemon=True)
        t.start()
        return True

    def _eviction_score(self, row: sqlite3.Row, now: float, half_life_days: float) -> float:
        """Lower score = evicted first. Combines category weight, pinned boost, access frequency, and recency decay."""
        kind = str(row["kind"] or KIND_ORIGINAL_IMAGE)
        weight = KIND_WEIGHTS.get(kind, 1.0)
        if row["pinned"]:
            weight *= 2.5
        hits = max(1, int(row["hit_count"] or 1))
        age_days = max(0.0, (now - float(row["last_accessed_at"] or now)) / 86400.0)
        decay = math.exp(-math.log(2.0) * (age_days / max(0.5, half_life_days)))
        return weight * (1.0 + math.log2(float(hits))) * decay

    def evict_if_needed(self, *, force: bool = False) -> dict[str, int]:
        cfg = self.get_config()
        root = self._root_path(cfg)
        if not root.exists():
            return {"removed": 0, "freed_bytes": 0}

        max_bytes = max(1, int(float(cfg["max_gb"]) * _GIB))
        high_water = int(max_bytes * _HIGH_WATER_RATIO)
        low_water = int(max_bytes * _LOW_WATER_RATIO)
        probation_cap = int(max_bytes * _PROBATION_MAX_RATIO)
        policy = str(cfg["eviction_policy"])
        half_life_days = float(cfg["half_life_days"])
        max_age_sec = int(cfg["max_age_days"]) * 86400.0
        now = self._now()

        removed = 0
        freed_bytes = 0

        with self._lock:
            conn = self._connect(root)
            try:
                rows = list(conn.execute("SELECT * FROM cache_entries").fetchall())
                if not rows:
                    return {"removed": 0, "freed_bytes": 0}

                def _delete_row(r: sqlite3.Row) -> None:
                    nonlocal removed, freed_bytes
                    storage_path = root / r["rel_storage"]
                    _remove_storage_path(storage_path, bool(r["is_dir"]), allowed_root=root)
                    conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (r["cache_key"],))
                    sz = int(r["size_bytes"] or 0)
                    removed += 1
                    freed_bytes += sz
                    self._metrics["evictions"] += 1
                    self._metrics["evicted_bytes"] += sz

                # 1. Under lru_ttl, first expire entries older than max_age_days
                remaining: list[sqlite3.Row] = []
                if policy == "lru_ttl":
                    for r in rows:
                        if (now - float(r["last_accessed_at"] or now)) > max_age_sec:
                            _delete_row(r)
                        else:
                            remaining.append(r)
                else:
                    remaining = rows

                # 2. Under smart_decay, enforce probation zone <= 20% of pool so one-off cold scans never flush hot cache
                if policy == "smart_decay":
                    probation_rows = [r for r in remaining if r["zone"] == "probation" and not r["pinned"]]
                    prob_total = sum(int(r["size_bytes"] or 0) for r in probation_rows)
                    if prob_total > probation_cap:
                        probation_rows.sort(key=lambda r: float(r["last_accessed_at"] or 0.0))
                        evicted_keys: set[str] = set()
                        for r in probation_rows:
                            if prob_total <= int(probation_cap * 0.85):
                                break
                            _delete_row(r)
                            evicted_keys.add(r["cache_key"])
                            prob_total -= int(r["size_bytes"] or 0)
                        remaining = [r for r in remaining if r["cache_key"] not in evicted_keys]

                # 3. Check total capacity & disk free space headroom
                total_bytes = sum(int(r["size_bytes"] or 0) for r in remaining)
                disk_tight = not self._has_disk_headroom(root, 0, cfg)
                trigger = total_bytes > (max_bytes if force else high_water) or disk_tight
                if trigger and remaining:
                    target = low_water if not disk_tight else min(low_water, int(total_bytes * 0.70))
                    if policy == "smart_decay":
                        # Evict probation first, then lowest weighted decay score
                        remaining.sort(
                            key=lambda r: (
                                0 if (r["zone"] == "probation" and not r["pinned"]) else 1,
                                self._eviction_score(r, now, half_life_days),
                                float(r["last_accessed_at"] or 0.0),
                            )
                        )
                    else:
                        # Pure LRU (or LRU+TTL capacity pass): oldest last_accessed_at first (unpinned before pinned)
                        remaining.sort(
                            key=lambda r: (
                                1 if r["pinned"] else 0,
                                float(r["last_accessed_at"] or 0.0),
                            )
                        )

                    for r in remaining:
                        if total_bytes <= target:
                            break
                        _delete_row(r)
                        total_bytes -= int(r["size_bytes"] or 0)

                if removed:
                    conn.commit()
            finally:
                conn.close()

        self._cleanup_stale_temp_artifacts(root, max_age_sec=3600.0)
        return {"removed": removed, "freed_bytes": freed_bytes}

    def _cleanup_stale_temp_artifacts(self, root: Path, *, max_age_sec: float = 3600.0) -> int:
        """Sweep orphaned dot-prefixed temp files/staging dirs left behind by hard crashes."""
        cleaned = 0
        cutoff = time.time() - max(60.0, float(max_age_sec))
        try:
            for item in root.iterdir():
                name = item.name
                if not name.startswith("."):
                    continue
                if not (
                    name.startswith(".remux_")
                    or name.startswith(".tee_")
                    or name.startswith(".write_probe_")
                    or name.endswith(".tmp")
                ):
                    continue
                try:
                    if item.stat().st_mtime < cutoff:
                        _remove_storage_path(item, item.is_dir(), allowed_root=root)
                        cleaned += 1
                except OSError:
                    continue
            hls_root = root / KIND_VIDEO_HLS
            if hls_root.is_dir():
                for stage_dir in hls_root.glob("*/*/.stage_*"):
                    try:
                        if stage_dir.is_dir() and stage_dir.stat().st_mtime < cutoff:
                            _remove_storage_path(stage_dir, True, allowed_root=root)
                            cleaned += 1
                    except OSError:
                        continue
        except OSError:
            pass
        return cleaned

    def clear_cache(self, kind: Optional[str] = None) -> dict[str, int]:
        cfg = self.get_config()
        root = self._root_path(cfg)
        if not root.exists():
            return {"removed": 0, "freed_bytes": 0}

        removed = 0
        freed_bytes = 0
        with self._lock:
            conn = self._connect(root)
            try:
                if kind == "video":
                    rows = conn.execute(
                        "SELECT * FROM cache_entries WHERE kind IN (?, ?, ?, ?)",
                        (KIND_VIDEO_REMUX, KIND_VIDEO_TRANSCODE, KIND_VIDEO_HLS, KIND_VIDEO_SPRITE),
                    ).fetchall()
                elif kind and kind in ALL_KINDS:
                    rows = conn.execute(
                        "SELECT * FROM cache_entries WHERE kind = ?",
                        (kind,),
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM cache_entries").fetchall()

                for r in rows:
                    _remove_storage_path(root / r["rel_storage"], bool(r["is_dir"]), allowed_root=root)
                    conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (r["cache_key"],))
                    removed += 1
                    freed_bytes += int(r["size_bytes"] or 0)

                if not kind:
                    conn.execute("DELETE FROM access_tracker")
                conn.commit()
            finally:
                conn.close()
        return {"removed": removed, "freed_bytes": freed_bytes}

    def get_stats(self) -> dict[str, Any]:
        cfg = self.get_config()
        root = self._root_path(cfg)
        max_bytes = int(float(cfg["max_gb"]) * _GIB)
        by_kind: dict[str, dict[str, int]] = {k: {"count": 0, "bytes": 0} for k in ALL_KINDS}
        total_bytes = 0
        total_entries = 0
        pinned_bytes = 0
        probation_bytes = 0

        if root.exists():
            with self._lock:
                conn = self._connect(root)
                try:
                    rows = conn.execute(
                        "SELECT kind, zone, pinned, COUNT(*) AS c, COALESCE(SUM(size_bytes), 0) AS b "
                        "FROM cache_entries GROUP BY kind, zone, pinned"
                    ).fetchall()
                    for r in rows:
                        k = str(r["kind"])
                        c_val = int(r["c"] or 0)
                        b_val = int(r["b"] or 0)
                        total_entries += c_val
                        total_bytes += b_val
                        if k in by_kind:
                            by_kind[k]["count"] += c_val
                            by_kind[k]["bytes"] += b_val
                        if r["pinned"]:
                            pinned_bytes += b_val
                        if r["zone"] == "probation":
                            probation_bytes += b_val
                finally:
                    conn.close()

        disk_free_bytes = 0
        disk_total_bytes = 0
        try:
            anchor = root if root.exists() else root.parent
            while not anchor.exists() and anchor != anchor.parent:
                anchor = anchor.parent
            du = self._disk_usage(str(anchor))
            disk_free_bytes = int(du.free)
            disk_total_bytes = int(du.total)
        except OSError:
            pass

        with self._lock:
            hits = self._metrics["hits"]
            misses = self._metrics["misses"]
            total_req = hits + misses
            hit_rate = round((hits / total_req) * 100.0, 1) if total_req > 0 else 0.0
            metrics_copy = {**self._metrics, "hit_rate_pct": hit_rate}

        video_bytes = sum(by_kind[k]["bytes"] for k in VIDEO_KINDS)
        video_count = sum(by_kind[k]["count"] for k in VIDEO_KINDS)

        return {
            "config": cfg,
            "used_bytes": total_bytes,
            "max_bytes": max_bytes,
            "usage_pct": round(min(100.0, (total_bytes / max(1, max_bytes)) * 100.0), 1),
            "total_entries": total_entries,
            "pinned_bytes": pinned_bytes,
            "probation_bytes": probation_bytes,
            "disk_free_bytes": disk_free_bytes,
            "disk_total_bytes": disk_total_bytes,
            "buckets": {
                "video": {"count": video_count, "bytes": video_bytes},
                "viewport_image": by_kind[KIND_VIEWPORT_IMAGE],
                "original_image": by_kind[KIND_ORIGINAL_IMAGE],
            },
            "by_kind": by_kind,
            "metrics": metrics_copy,
            "prewarm": self.get_prewarm_status(),
        }

    def get_prewarm_status(self) -> dict[str, Any]:
        with self._prewarm_lock:
            return dict(self._prewarm_state)

    def cancel_prewarm(self) -> dict[str, Any]:
        self._prewarm_cancel.set()
        return self.get_prewarm_status()

    def start_prewarm(
        self,
        *,
        scope: str,
        folder: str = "",
        file_records: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Start sequential HDD-friendly background prewarm of a folder or favorites into SSD protected zone."""
        cfg = self.get_config()
        if not cfg["enabled"]:
            return {"status": "error", "message": "SSD 媒体缓存当前已关闭"}

        with self._prewarm_lock:
            if self._prewarm_state["running"]:
                return {"status": "already_running", "prewarm": dict(self._prewarm_state)}
            self._prewarm_cancel.clear()
            self._prewarm_state = {
                "running": True,
                "scope": scope,
                "target": folder or ("收藏夹" if scope == "favorites" else "全部"),
                "total": 0,
                "done": 0,
                "cached": 0,
                "skipped": 0,
                "errors": 0,
                "bytes_written": 0,
                "started_at": time.time(),
                "finished_at": 0.0,
                "message": "正在准备预热文件列表...",
            }

        def _run() -> None:
            import config as _cfg
            from services.media_io_scheduler import media_io_tracker
            from services.security import safe_join

            try:
                records = file_records
                if records is None:
                    records = self._query_prewarm_records(scope=scope, folder=folder)

                with self._prewarm_lock:
                    self._prewarm_state["total"] = len(records)
                    self._prewarm_state["message"] = f"顺序预热中（共 {len(records)} 项）..."

                # Sort strictly by relative_path for sequential HDD reads
                records.sort(key=lambda r: str(r.get("relative_path") or ""))

                cur_cfg = self.get_config()
                max_orig_bytes = self.max_item_bytes_for_kind(KIND_ORIGINAL_IMAGE, cur_cfg)
                trigger_vp_bytes = int(float(cur_cfg["viewport_trigger_mb"]) * _MIB)
                trigger_vp_pixels = int(float(cur_cfg["viewport_trigger_mp"]) * 1_000_000)

                for rec in records:
                    if self._prewarm_cancel.is_set():
                        with self._prewarm_lock:
                            self._prewarm_state["message"] = "已手动停止预热"
                        break

                    # Yield gently when foreground video transcode / heavy IO is active
                    wait_rounds = 0
                    while media_io_tracker.get_load_level() == "heavy" and not self._prewarm_cancel.is_set():
                        time.sleep(0.25)
                        wait_rounds += 1
                        if wait_rounds >= 20:
                            break
                    if self._prewarm_cancel.is_set():
                        break

                    rel = str(rec.get("relative_path") or "")
                    ftype = str(rec.get("file_type") or "image")
                    width = int(rec.get("width") or 0)
                    height = int(rec.get("height") or 0)

                    try:
                        abs_path = safe_join(_cfg.SOURCE_DIR, rel, resolve_symlinks=True)
                        if not os.path.isfile(abs_path):
                            raise FileNotFoundError(abs_path)
                        st = os.stat(abs_path)
                        fsize = int(st.st_size)
                        mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))

                        wrote_any = False
                        if ftype == "image":
                            # 1. Original image into protected pinned zone if within single-file limit
                            if self.is_kind_enabled(KIND_ORIGINAL_IMAGE, cur_cfg) and fsize <= max_orig_bytes:
                                existing = self.get_entry(
                                    KIND_ORIGINAL_IMAGE, rel, fsize, mtime_ns, record_metric=False
                                )
                                if existing is None:
                                    res = self.put_file_atomic(
                                        KIND_ORIGINAL_IMAGE,
                                        rel,
                                        fsize,
                                        mtime_ns,
                                        src_file_path=abs_path,
                                        ext=os.path.splitext(abs_path)[1].lower(),
                                        zone="protected",
                                        pinned=True,
                                    )
                                    if res:
                                        wrote_any = True
                                        with self._prewarm_lock:
                                            self._prewarm_state["bytes_written"] += int(res["size_bytes"])
                            # 2. Giant images also get 2K viewport proxy pre-generated
                            if self.is_kind_enabled(KIND_VIEWPORT_IMAGE, cur_cfg) and (
                                fsize >= trigger_vp_bytes or (width * height) >= trigger_vp_pixels
                            ):
                                vp = get_or_build_viewport_image(
                                    abs_path,
                                    rel,
                                    fsize,
                                    mtime_ns,
                                    max_edge=int(cur_cfg["viewport_max_edge"]),
                                    pinned=True,
                                    cache=self,
                                )
                                if vp and not vp.get("cache_hit"):
                                    wrote_any = True
                                    with self._prewarm_lock:
                                        self._prewarm_state["bytes_written"] += int(vp.get("size_bytes") or 0)
                        elif ftype == "video" and self.is_kind_enabled(KIND_VIDEO_REMUX, cur_cfg):
                            # 视频预热：探测编码并仅对 L2 零损换壳（H.264 非 MP4 / 不兼容音轨）预封 faststart MP4，绝不惊动重转码
                            from services.video_codec_cache import (
                                classify_video_playback_mode,
                                ensure_remux_cached_mp4_sync,
                            )
                            v_ext = os.path.splitext(abs_path)[1].lower()
                            plan = classify_video_playback_mode(abs_path, v_ext)
                            v_mode = str(plan.get("mode") or "")
                            if v_mode in ("remux", "remux_audio"):
                                remux_res = ensure_remux_cached_mp4_sync(
                                    abs_path,
                                    rel,
                                    audio_transcode=(v_mode == "remux_audio"),
                                    cancel_event=self._prewarm_cancel,
                                    pinned=True,
                                    cache=self,
                                )
                                if remux_res and not remux_res.get("cache_hit"):
                                    wrote_any = True
                                    with self._prewarm_lock:
                                        self._prewarm_state["bytes_written"] += int(remux_res.get("size_bytes") or 0)

                        with self._prewarm_lock:
                            self._prewarm_state["done"] += 1
                            if wrote_any:
                                self._prewarm_state["cached"] += 1
                            else:
                                self._prewarm_state["skipped"] += 1
                    except Exception:
                        with self._prewarm_lock:
                            self._prewarm_state["done"] += 1
                            self._prewarm_state["errors"] += 1

                with self._prewarm_lock:
                    if not self._prewarm_cancel.is_set():
                        self._prewarm_state["message"] = (
                            f"预热完成：新缓存 {self._prewarm_state['cached']} 项，"
                            f"跳过 {self._prewarm_state['skipped']} 项"
                        )
            except Exception as exc:
                logger.warning("SSD 预热任务失败: %s", exc)
                with self._prewarm_lock:
                    self._prewarm_state["message"] = f"预热失败: {exc}"
            finally:
                with self._prewarm_lock:
                    self._prewarm_state["running"] = False
                    self._prewarm_state["finished_at"] = time.time()

        t = threading.Thread(target=_run, name="ssd-cache-prewarm", daemon=True)
        t.start()
        return {"status": "started", "prewarm": self.get_prewarm_status()}

    def _query_prewarm_records(self, *, scope: str, folder: str = "", limit: int = 5000) -> list[dict[str, Any]]:
        import config as _cfg
        from services.security import folder_range_pattern

        conn = sqlite3.connect(_cfg.DATABASE_PATH, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            if scope == "favorites":
                rows = conn.execute(
                    "SELECT relative_path, file_type, size, width, height FROM files "
                    "WHERE is_excluded = 0 AND is_favorite = 1 "
                    "ORDER BY relative_path ASC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            else:
                clean_folder = str(folder or "").strip().strip("/\\")
                if clean_folder:
                    lo, hi = folder_range_pattern(clean_folder)
                    rows = conn.execute(
                        "SELECT relative_path, file_type, size, width, height FROM files "
                        "WHERE is_excluded = 0 AND relative_path >= ? AND relative_path < ? "
                        "ORDER BY relative_path ASC LIMIT ?",
                        (lo, hi, int(limit)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT relative_path, file_type, size, width, height FROM files "
                        "WHERE is_excluded = 0 ORDER BY modified_time DESC LIMIT ?",
                        (min(int(limit), 1000),),
                    ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def reset_metrics_for_tests(self) -> None:
        with self._lock:
            self._config_cache = None
            self._config_db_path = None
            self._initialized_roots.clear()
            self._metrics = {
                "hits": 0,
                "misses": 0,
                "writes": 0,
                "evictions": 0,
                "evicted_bytes": 0,
            }


_VIEWPORT_SUPPORTED_EXTS = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif",
})


def get_or_build_viewport_image(
    abs_path: str,
    source_rel: str,
    source_size: int,
    source_mtime_ns: int,
    *,
    max_edge: int = 2560,
    pinned: bool = False,
    cache: Optional[MediaSSDCache] = None,
) -> Optional[dict[str, Any]]:
    """Build or retrieve a fast 2K/4K WebP/JPEG viewport proxy for giant originals (>12MB / >20MP)."""
    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in _VIEWPORT_SUPPORTED_EXTS:
        return None

    pool = cache or media_ssd_cache
    edge = max(1024, min(4096, int(max_edge or 2560)))
    variant = f"{edge}px_q86"

    hit = pool.get_entry(KIND_VIEWPORT_IMAGE, source_rel, source_size, source_mtime_ns, variant)
    if hit is not None:
        return {
            **hit,
            "cache_hit": True,
            "media_type": str((hit.get("meta") or {}).get("media_type") or "image/webp"),
        }

    # Decode & downscale safely with EXIF orientation applied
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None

    import io
    old_max_pixels = getattr(Image, "MAX_IMAGE_PIXELS", None)
    try:
        # Allow high-resolution photography up to ~600MP while respecting memory_guard
        Image.MAX_IMAGE_PIXELS = 600_000_000
        with Image.open(abs_path) as im:
            orig_w, orig_h = im.size
            try:
                from services.memory_guard import check_memory_for_image_pixels
                check_memory_for_image_pixels("image_decode", orig_w, orig_h)
            except Exception:
                return None

            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if max(w, h) > edge:
                im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            out_w, out_h = im.size

            has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
            if has_alpha:
                im = im.convert("RGBA")
            elif im.mode != "RGB":
                im = im.convert("RGB")

            buf = io.BytesIO()
            out_ext = ".webp"
            media_type = "image/webp"
            try:
                im.save(buf, format="WEBP", quality=86, method=4)
            except Exception:
                buf = io.BytesIO()
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.save(buf, format="JPEG", quality=88, optimize=True, progressive=True)
                out_ext = ".jpg"
                media_type = "image/jpeg"
            encoded = buf.getvalue()
    except Exception as exc:
        logger.debug("viewport proxy build failed (%s): %s", abs_path, exc)
        return None
    finally:
        Image.MAX_IMAGE_PIXELS = old_max_pixels

    if not encoded:
        return None

    meta = {"width": out_w, "height": out_h, "orig_width": orig_w, "orig_height": orig_h, "media_type": media_type}
    stored = pool.put_file_atomic(
        KIND_VIEWPORT_IMAGE,
        source_rel,
        source_size,
        source_mtime_ns,
        data=encoded,
        ext=out_ext,
        variant=variant,
        zone="protected",
        pinned=pinned,
        meta=meta,
    )
    if stored is not None:
        return {**stored, "cache_hit": False, "media_type": media_type}
    # Cache disabled or headroom tight -> still return bytes in memory so viewer benefits immediately
    return {
        "cache_key": "",
        "kind": KIND_VIEWPORT_IMAGE,
        "path": None,
        "data": encoded,
        "size_bytes": len(encoded),
        "cache_hit": False,
        "media_type": media_type,
        "meta": meta,
    }


media_ssd_cache = MediaSSDCache()
