# PURPOSE: Unified low-memory / OOM preflight guard across all heavy loaders (FAISS, Parquet, AI models, face clustering, giant images).
# WHEN: Before loading multi-hundred-MB or multi-GB artifacts into RAM on constrained hosts (e.g. 8GB/16GB Synology NAS or Docker containers).
# MAINTAIN: Stay zero-dependency (stdlib only), sub-millisecond, and container-cgroup-aware (Linux cgroup v2/v1 + /proc/meminfo + Windows).
# DO NOT: Swallow InsufficientMemoryError in callers or trigger heavy fallback rebuilds when memory is insufficient.
from __future__ import annotations

import ctypes
import gc
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_DEFAULT_MAX_RATIO = 0.75
_DEFAULT_MIN_HEADROOM_MB = 512
_UNLIMITED_CGROUP_THRESHOLD = 1 << 60  # >1 EiB means unlimited in cgroup v1

_FEATURE_LABELS: dict[str, str] = {
    "image_search_index": "以图搜图索引 (FAISS)",
    "image_search_model": "以图搜图本地模型 (CLIP)",
    "image_search_build": "以图搜图索引构建 (FAISS HNSW)",
    "video_search_index": "以图搜视频索引",
    "video_search_model": "以图搜视频本地模型",
    "wd_tagger_model": "WD 标签本地模型",
    "ram_tagger_model": "RAM++ 标签本地模型",
    "scene_model": "场景识别本地模型",
    "face_model": "人脸识别本地模型 (InsightFace)",
    "face_cluster": "人脸聚类特征矩阵",
    "image_decode": "超大原图解码",
}

_FEATURE_SUGGESTIONS: dict[str, str] = {
    "image_search_index": "建议增大主机/容器内存，或在远程算力节点上执行搜图任务（图库浏览/标签/人物/色调不受影响）。",
    "image_search_model": "建议在算力节点管理中配置远程 GPU Worker（remote_preferred），避免在小内存主机加载本地大模型。",
    "image_search_build": "建议在更大内存主机上构建大型 HNSW 索引，或配置远程算力节点。",
    "video_search_index": "建议增大主机/容器内存，或精简视频索引规模（其他图库功能不受影响）。",
    "video_search_model": "建议在算力节点管理中配置远程 GPU Worker，避免本地加载视频检索模型。",
    "wd_tagger_model": "建议配置远程 GPU Worker 执行 WD 打标，避免本地加载大模型。",
    "ram_tagger_model": "建议配置远程 GPU Worker 执行 RAM++ 打标，避免本地加载大模型。",
    "scene_model": "建议配置远程 GPU Worker 执行场景识别，避免本地加载模型。",
    "face_model": "建议配置远程 GPU Worker 执行人脸检测，避免本地加载 InsightFace。",
    "face_cluster": "建议配置远程算力节点（remote-compute）执行大规模人脸聚类。",
    "image_decode": "单张图片解码所需内存超过当前安全上限，已自动拦截以防止进程崩溃。",
}


def _fmt_gb(num_bytes: int) -> str:
    gb = max(0, int(num_bytes)) / (1024.0 ** 3)
    if gb >= 0.1:
        return f"{gb:.2f} GB"
    mb = max(0, int(num_bytes)) / (1024.0 ** 2)
    return f"{mb:.1f} MB"


class InsufficientMemoryError(MemoryError):
    """Raised before a heavy allocation would exceed safe available RAM."""

    def __init__(
        self,
        feature: str,
        *,
        estimated_bytes: int,
        available_bytes: int,
        safe_budget_bytes: int,
        total_bytes: int = 0,
        suggestion: str | None = None,
    ):
        self.feature = str(feature)
        self.label = _FEATURE_LABELS.get(self.feature, self.feature)
        self.estimated_bytes = max(0, int(estimated_bytes))
        self.available_bytes = max(0, int(available_bytes))
        self.safe_budget_bytes = max(0, int(safe_budget_bytes))
        self.total_bytes = max(0, int(total_bytes))
        self.suggestion = suggestion or _FEATURE_SUGGESTIONS.get(
            self.feature,
            "建议增大主机/容器内存或改用远程算力节点（其他图库功能不受影响）。",
        )
        msg = (
            f"内存不足，已拦截「{self.label}」以防止服务 OOM 崩溃："
            f"预计需要 {_fmt_gb(self.estimated_bytes)}，"
            f"当前安全可用预算 {_fmt_gb(self.safe_budget_bytes)}"
            f"（实时可用 {_fmt_gb(self.available_bytes)}"
            + (f" / 总计 {_fmt_gb(self.total_bytes)}" if self.total_bytes > 0 else "")
            + f"）。{self.suggestion}"
        )
        super().__init__(msg)

    def to_http_detail(self) -> dict[str, Any]:
        return {
            "detail": str(self),
            "error_code": "insufficient_memory",
            "feature": self.feature,
            "label": self.label,
            "estimated_mb": round(self.estimated_bytes / (1024 * 1024), 1),
            "available_mb": round(self.available_bytes / (1024 * 1024), 1),
            "safe_budget_mb": round(self.safe_budget_bytes / (1024 * 1024), 1),
            "total_mb": round(self.total_bytes / (1024 * 1024), 1),
            "suggestion": self.suggestion,
        }


def is_memory_guard_enabled() -> bool:
    raw = str(os.environ.get("AISMART_MEMORY_GUARD_ENABLED", "1")).strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _guard_max_ratio() -> float:
    try:
        val = float(os.environ.get("AISMART_MEMORY_GUARD_MAX_RATIO", str(_DEFAULT_MAX_RATIO)))
        return max(0.25, min(0.95, val))
    except ValueError:
        return _DEFAULT_MAX_RATIO


def _guard_min_headroom_bytes() -> int:
    try:
        mb = float(
            os.environ.get("AISMART_MEMORY_GUARD_MIN_HEADROOM_MB", str(_DEFAULT_MIN_HEADROOM_MB))
        )
        return max(64, int(mb)) * 1024 * 1024
    except ValueError:
        return _DEFAULT_MIN_HEADROOM_MB * 1024 * 1024


def _read_int_file(path: str) -> int | None:
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
        if not text or text == "max":
            return None
        val = int(text)
        return val if val > 0 else None
    except (OSError, ValueError):
        return None


def _read_linux_proc_meminfo() -> tuple[int, int]:
    total = 0
    avail = 0
    free = 0
    buffers = 0
    cached = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                elif line.startswith("MemFree:"):
                    free = int(line.split()[1]) * 1024
                elif line.startswith("Buffers:"):
                    buffers = int(line.split()[1]) * 1024
                elif line.startswith("Cached:"):
                    cached = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return 0, 0
    if avail <= 0 and total > 0:
        avail = free + buffers + cached
    return total, avail


def _read_linux_cgroup_memory() -> tuple[int | None, int | None, str | None]:
    # cgroup v2
    v2_max = _read_int_file("/sys/fs/cgroup/memory.max")
    if v2_max is not None and v2_max < _UNLIMITED_CGROUP_THRESHOLD:
        v2_cur = _read_int_file("/sys/fs/cgroup/memory.current") or 0
        return v2_max, v2_cur, "cgroup_v2"
    # cgroup v1
    v1_max = _read_int_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if v1_max is not None and v1_max < _UNLIMITED_CGROUP_THRESHOLD:
        v1_cur = _read_int_file("/sys/fs/cgroup/memory/memory.usage_in_bytes") or 0
        return v1_max, v1_cur, "cgroup_v1"
    return None, None, None


def _read_windows_memory() -> tuple[int, int]:
    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
    except Exception:
        pass
    return 0, 0


def get_memory_info() -> dict[str, Any]:
    """Return host + container cgroup effective total & available RAM bytes."""
    if os.name == "nt":
        total, avail = _read_windows_memory()
        return {
            "total_bytes": total,
            "available_bytes": avail,
            "host_total_bytes": total,
            "host_available_bytes": avail,
            "cgroup_limit_bytes": None,
            "cgroup_used_bytes": None,
            "source": "win32" if total > 0 else "unknown",
        }

    host_total, host_avail = _read_linux_proc_meminfo()
    cg_limit, cg_used, cg_src = _read_linux_cgroup_memory()
    eff_total = host_total
    eff_avail = host_avail
    source = "proc_meminfo" if host_total > 0 else "unknown"
    if cg_limit is not None and cg_limit > 0:
        cg_avail = max(0, cg_limit - (cg_used or 0))
        eff_total = min(host_total, cg_limit) if host_total > 0 else cg_limit
        eff_avail = min(host_avail, cg_avail) if host_avail > 0 else cg_avail
        source = cg_src or "cgroup"
    return {
        "total_bytes": eff_total,
        "available_bytes": eff_avail,
        "host_total_bytes": host_total,
        "host_available_bytes": host_avail,
        "cgroup_limit_bytes": cg_limit,
        "cgroup_used_bytes": cg_used,
        "source": source,
    }


def check_memory_for_allocation(
    feature: str,
    estimated_bytes: int,
    *,
    multiplier: float = 1.0,
    max_ratio: float | None = None,
    min_headroom_mb: int | None = None,
    suggestion: str | None = None,
) -> dict[str, Any]:
    """Verify sufficient available RAM before a heavy allocation; raise InsufficientMemoryError if unsafe."""
    required = max(0, int(round(float(estimated_bytes) * float(multiplier))))
    if not is_memory_guard_enabled() or required <= 0:
        return {"ok": True, "guarded": False, "estimated_bytes": required}

    info = get_memory_info()
    avail = int(info.get("available_bytes") or 0)
    total = int(info.get("total_bytes") or 0)
    if avail <= 0 and total <= 0:
        # Cannot determine host memory on exotic platform; fail open rather than blocking everything.
        return {"ok": True, "guarded": False, "estimated_bytes": required}

    ratio = _guard_max_ratio() if max_ratio is None else max(0.25, min(0.95, float(max_ratio)))
    headroom = (
        _guard_min_headroom_bytes()
        if min_headroom_mb is None
        else max(64, int(min_headroom_mb)) * 1024 * 1024
    )
    safe_budget = min(int(avail * ratio), max(0, avail - headroom))
    if required > safe_budget:
        reclaimed = reclaim_idle_residents(exclude=feature, force=True)
        if reclaimed:
            info = get_memory_info()
            avail = int(info.get("available_bytes") or 0)
            total = int(info.get("total_bytes") or 0)
            safe_budget = min(int(avail * ratio), max(0, avail - headroom))
    if required > safe_budget:
        err = InsufficientMemoryError(
            feature,
            estimated_bytes=required,
            available_bytes=avail,
            safe_budget_bytes=safe_budget,
            total_bytes=total,
            suggestion=suggestion,
        )
        logger.warning("[memory-guard] %s", err)
        raise err
    return {
        "ok": True,
        "guarded": True,
        "estimated_bytes": required,
        "available_bytes": avail,
        "safe_budget_bytes": safe_budget,
        "total_bytes": total,
    }


def check_memory_for_file(
    feature: str,
    path: str | os.PathLike,
    *,
    multiplier: float = 1.15,
    max_ratio: float | None = None,
    min_headroom_mb: int | None = None,
    suggestion: str | None = None,
) -> dict[str, Any]:
    """Check available RAM before loading a large file (FAISS index / Parquet) into memory."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return {"ok": True, "guarded": False, "estimated_bytes": 0}
    return check_memory_for_allocation(
        feature,
        size,
        multiplier=multiplier,
        max_ratio=max_ratio,
        min_headroom_mb=min_headroom_mb,
        suggestion=suggestion,
    )


def check_memory_for_image_pixels(
    feature: str,
    width: int,
    height: int,
    *,
    bytes_per_pixel: int = 8,
    max_ratio: float | None = None,
    min_headroom_mb: int | None = None,
) -> dict[str, Any]:
    """Check available RAM before decoding a very large raster image."""
    pixels = max(0, int(width)) * max(0, int(height))
    estimated = pixels * max(1, int(bytes_per_pixel))
    # Only enforce on meaningfully large rasters (>= 64 MiB estimated decoded footprint)
    if estimated < 64 * 1024 * 1024:
        return {"ok": True, "guarded": False, "estimated_bytes": estimated}
    return check_memory_for_allocation(
        feature,
        estimated,
        multiplier=1.0,
        max_ratio=max_ratio,
        min_headroom_mb=min_headroom_mb,
    )


def trim_process_memory() -> None:
    """Force Python GC, PyArrow pool release, and Linux glibc malloc_trim(0) to return RAM to OS."""
    gc.collect()
    pa = sys.modules.get("pyarrow")
    if pa is not None:
        try:
            pa.default_memory_pool().release_unused()
        except Exception:
            pass
    if os.name != "nt":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass


_resident_lock = threading.Lock()
_residents: dict[str, dict[str, Any]] = {}
_maintenance_hooks: dict[str, dict[str, Any]] = {}
_reaper_thread: threading.Thread | None = None
_reaper_stop = threading.Event()


def get_sqlite_memory_profile() -> dict[str, Any]:
    """Return adaptive SQLite cache_size / mmap_size / pool sizing for the host or Docker cgroup RAM."""
    info = get_memory_info()
    total = int(info.get("total_bytes") or 0)
    avail = int(info.get("available_bytes") or 0)
    # Use total_bytes (already min(host_total, cgroup_limit)); fall back to avail if total unknown.
    effective_total = total if total > 0 else avail
    cpu_count = os.cpu_count() or 4

    if effective_total > 0 and effective_total <= 8 * 1024**3:
        profile = {
            "tier": "low",
            "db_cache_kb": -16000,
            "thumb_cache_kb": -8000,
            "thumb_mmap_bytes": 268435456,       # 256 MiB
            "thumb_lru_mb": 128,
            "thumb_read_workers": min(8, max(2, cpu_count)),
            "ondemand_cache_kb": -64000,
            "ondemand_mmap_bytes": 268435456,    # 256 MiB
            "file_info_cache_kb": -32000,
        }
    elif effective_total > 0 and effective_total <= 16 * 1024**3:
        profile = {
            "tier": "medium",
            "db_cache_kb": -32000,
            "thumb_cache_kb": -12000,
            "thumb_mmap_bytes": 536870912,       # 512 MiB
            "thumb_lru_mb": 256,
            "thumb_read_workers": min(12, max(4, cpu_count)),
            "ondemand_cache_kb": -131072,
            "ondemand_mmap_bytes": 536870912,    # 512 MiB
            "file_info_cache_kb": -64000,
        }
    else:
        # >= 32 GiB host (or unknown): keep full-speed caches unchanged
        profile = {
            "tier": "high",
            "db_cache_kb": -64000,
            "thumb_cache_kb": -16000,
            "thumb_mmap_bytes": 3000000000,      # 3 GB
            "thumb_lru_mb": 512,
            "thumb_read_workers": 16,
            "ondemand_cache_kb": -524288,
            "ondemand_mmap_bytes": 2147483648,   # 2 GiB
            "file_info_cache_kb": -256000,
        }

    raw_override = str(os.environ.get("AISMART_SQLITE_CACHE_KB", "") or "").strip()
    if raw_override:
        try:
            override_kb = int(raw_override)
            if override_kb < 0:
                profile["db_cache_kb"] = override_kb
        except ValueError:
            pass
    return profile


def _resolve_idle_ttl_sec(estimated_bytes: int, override: float | None = None) -> float:
    if override is not None:
        return max(0.0, float(override))
    raw = os.environ.get("AISMART_INDEX_IDLE_UNLOAD_SEC")
    if raw is not None and raw.strip() != "":
        try:
            return max(0.0, float(raw.strip()))
        except ValueError:
            pass
    info = get_memory_info()
    avail = int(info.get("available_bytes") or 0)
    # Plentiful RAM + small index (<1 GiB): keep resident for instant millisecond searches
    if avail >= 8 * 1024**3 and estimated_bytes < 1024**3:
        return 0.0
    # Tight RAM (<4 GiB available) or large index (>35% of available): unload after 3 min idle
    if avail > 0 and (avail < 4 * 1024**3 or estimated_bytes >= int(avail * 0.35)):
        return 180.0
    # Moderate RAM / medium-large index: unload after 5 min idle
    return 300.0


def _reaper_loop() -> None:
    while not _reaper_stop.wait(timeout=30.0):
        try:
            reclaim_idle_residents(force=False)
        except Exception as exc:
            logger.debug("[memory-guard] reaper error: %s", exc)
        try:
            run_idle_maintenance(force=False)
        except Exception as exc:
            logger.debug("[memory-guard] maintenance error: %s", exc)
        with _resident_lock:
            if not _residents and not _maintenance_hooks:
                global _reaper_thread
                _reaper_thread = None
                return


def _ensure_reaper_started_locked() -> None:
    global _reaper_thread
    if _reaper_thread is not None and _reaper_thread.is_alive():
        return
    _reaper_stop.clear()
    _reaper_thread = threading.Thread(
        target=_reaper_loop, name="memory-guard-reaper", daemon=True
    )
    _reaper_thread.start()


def register_resident(
    key: str,
    release_fn: Callable[[], Any],
    *,
    estimated_bytes: int = 0,
    idle_ttl_sec: float | None = None,
) -> float:
    """Register a heavy in-memory index/model for adaptive idle eviction & cross-engine reclamation."""
    ttl = _resolve_idle_ttl_sec(max(0, int(estimated_bytes)), override=idle_ttl_sec)
    now = time.monotonic()
    with _resident_lock:
        _residents[str(key)] = {
            "release_fn": release_fn,
            "estimated_bytes": max(0, int(estimated_bytes)),
            "idle_ttl_sec": ttl,
            "last_used": now,
        }
        if ttl > 0:
            _ensure_reaper_started_locked()
    return ttl


def touch_resident(key: str) -> None:
    """Record activity on a registered resident so idle TTL resets."""
    with _resident_lock:
        entry = _residents.get(str(key))
        if entry is not None:
            entry["last_used"] = time.monotonic()


def unregister_resident(key: str) -> None:
    with _resident_lock:
        _residents.pop(str(key), None)


def reclaim_idle_residents(
    *, exclude: str | None = None, force: bool = False
) -> list[str]:
    """Release expired (or when force=True, all non-excluded) heavy residents and trim process heap."""
    now = time.monotonic()
    to_release: list[tuple[str, Callable[[], Any]]] = []
    with _resident_lock:
        for key, entry in list(_residents.items()):
            if exclude and key == str(exclude):
                continue
            ttl = float(entry.get("idle_ttl_sec") or 0.0)
            idle_for = now - float(entry.get("last_used") or now)
            if force or (ttl > 0.0 and idle_for >= ttl):
                to_release.append((key, entry["release_fn"]))
                _residents.pop(key, None)

    reclaimed: list[str] = []
    for key, release_fn in to_release:
        try:
            release_fn()
            reclaimed.append(key)
            logger.info(
                "[memory-guard] unloaded resident '%s' (%s)",
                key,
                "memory pressure" if force else "idle TTL",
            )
        except Exception as exc:
            logger.warning("[memory-guard] failed unloading resident '%s': %s", key, exc)

    if reclaimed:
        trim_process_memory()
    return reclaimed


def register_idle_maintenance(
    key: str,
    fn: Callable[[], Any],
    *,
    interval_sec: float | None = None,
) -> float:
    """Register a periodic lightweight maintenance hook (e.g., SQLite shrink_memory + WAL PASSIVE checkpoint)."""
    if interval_sec is None:
        raw = str(os.environ.get("AISMART_SQLITE_IDLE_MAINT_SEC", "300") or "300").strip()
        try:
            interval = max(30.0, float(raw))
        except ValueError:
            interval = 300.0
    else:
        interval = max(1.0, float(interval_sec))
    now = time.monotonic()
    with _resident_lock:
        _maintenance_hooks[str(key)] = {
            "fn": fn,
            "interval_sec": interval,
            "last_run": now,
        }
        _ensure_reaper_started_locked()
    return interval


def unregister_idle_maintenance(key: str) -> None:
    with _resident_lock:
        _maintenance_hooks.pop(str(key), None)


def run_idle_maintenance(*, force: bool = False) -> list[str]:
    """Execute due periodic maintenance hooks and trim process heap when any ran."""
    now = time.monotonic()
    due: list[tuple[str, Callable[[], Any]]] = []
    with _resident_lock:
        for key, entry in list(_maintenance_hooks.items()):
            interval = float(entry.get("interval_sec") or 300.0)
            elapsed = now - float(entry.get("last_run") or 0.0)
            if force or elapsed >= interval:
                entry["last_run"] = now
                due.append((key, entry["fn"]))

    ran: list[str] = []
    for key, fn in due:
        try:
            fn()
            ran.append(key)
        except Exception as exc:
            logger.debug("[memory-guard] maintenance hook '%s' failed: %s", key, exc)

    if ran:
        trim_process_memory()
    return ran


def stop_reaper() -> None:
    """Signal the background memory reaper/maintenance thread to stop cleanly."""
    global _reaper_thread
    _reaper_stop.set()
    with _resident_lock:
        _maintenance_hooks.clear()
        thread = _reaper_thread
        _reaper_thread = None
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)


def get_resident_summary() -> dict[str, dict[str, Any]]:
    now = time.monotonic()
    with _resident_lock:
        return {
            key: {
                "estimated_mb": round(entry["estimated_bytes"] / (1024 * 1024), 1),
                "idle_ttl_sec": entry["idle_ttl_sec"],
                "idle_for_sec": round(max(0.0, now - entry["last_used"]), 1),
            }
            for key, entry in _residents.items()
        }
