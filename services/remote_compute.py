# PURPOSE: Profile-scoped remote compute execution policy, LAN/TLS worker node pool, and universal offload client.
# WHEN: A weak NAS or multi-host Gallery Controller offloads light/heavy CPU or GPU work to remote Worker nodes.
# MAINTAIN: Never persist plaintext tokens in SQLite or JSON responses, enforce private-LAN HTTP bounds, and honor remote_only fail-fast.
# DO NOT: Send NAS filesystem paths, SQLite databases, or allow plain HTTP to public Internet hosts.
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import logging
import os
from pathlib import Path
import re
import ssl
import threading
import time
from typing import AsyncGenerator, Callable, Iterable, Iterator, Optional
import urllib.error
import urllib.parse
import urllib.request

from services.face_worker_client import handshake as _worker_handshake
from services.face_worker_client import tls_context as _tls_context
from services.face_worker_client import validate_endpoint as _validate_endpoint

logger = logging.getLogger(__name__)

VALID_MODES = ("local", "remote_preferred", "remote_only")
ALL_OFFLOAD_WORKLOADS = (
    "thumbnail",
    "color",
    "video_transcode",
    "search",
    "video_search",
    "wd",
    "ram",
    "scene",
    "face",
    "face_cluster",
)
_NODE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

_policy_lock = threading.RLock()
_policy_cache_path: str | None = None
_policy_cache_mtime_ns: int = -1
_policy_cache_data: dict | None = None

_probe_lock = threading.RLock()
_probe_cache: dict[str, tuple[float, dict]] = {}
_failed_probe_cache: dict[str, tuple[float, str]] = {}
_PROBE_TTL_SEC = 30.0
_FAILED_PROBE_TTL_SEC = 15.0

_http_clients_lock = threading.Lock()
_http_clients: dict[str, object] = {}

_sched_lock = threading.Lock()
_node_inflight: dict[str, int] = {}
_node_rr_cursor: int = 0
_nvenc_gpu_cursors: dict[str, int] = {}

_GPU_WORKLOADS = frozenset({"search", "video_search", "wd", "ram", "scene", "face", "face_cluster", "video_transcode"})
_DEVICE_IDS_RE = re.compile(r"^\d+(?:[-,]\d+)*$")


def parse_gpu_id_list(raw) -> list[int]:
    """Parse list[int] or string like '0,1,2' / '0-9' into sorted unique GPU IDs (0..63)."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        out: list[int] = []
        seen: set[int] = set()
        for item in raw:
            if isinstance(item, bool):
                raise ValueError("GPU ID cannot be boolean")
            idx = int(item)
            if idx < 0 or idx > 63:
                raise ValueError(f"GPU ID out of range (0..63): {idx}")
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
        return out
    text = str(raw).strip().lower()
    for prefix in ("gpu:", "cuda:"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if not text:
        return []
    out = []
    seen = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            if bounds[0].strip().isdecimal() and bounds[1].strip().isdecimal():
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
                if 0 <= lo <= hi <= 63:
                    for idx in range(lo, hi + 1):
                        if idx not in seen:
                            seen.add(idx)
                            out.append(idx)
                    continue
            raise ValueError(f"invalid GPU ID range: {tok}")
        if not tok.isdecimal():
            raise ValueError(f"invalid GPU ID: {tok}")
        idx = int(tok)
        if idx < 0 or idx > 63:
            raise ValueError(f"GPU ID out of range (0..63): {idx}")
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def normalize_device_selector(raw) -> str:
    """Normalize device selector into 'auto', 'cpu', 'gpu', or 'gpu:0,1,...'."""
    text = str(raw or "auto").strip().lower()
    if text in ("", "auto"):
        return "auto"
    if text == "cpu":
        return "cpu"
    if text in ("gpu", "cuda", "gpu:all", "cuda:all"):
        return "gpu"
    if text.startswith(("gpu:", "cuda:")) or _DEVICE_IDS_RE.match(text):
        ids = parse_gpu_id_list(text)
        if not ids:
            raise ValueError("GPU selector must include at least one GPU ID")
        return "gpu:" + ",".join(str(i) for i in ids)
    raise ValueError(f"unsupported device selector: {raw}")


class RemoteComputeUnavailable(RuntimeError):
    """Raised when a workload is configured as remote_only and no capable Worker is available."""

    def __init__(self, message: str, *, uncompleted_batches: list | None = None):
        super().__init__(message)
        self.uncompleted_batches = list(uncompleted_batches or [])


class RemotePayloadRejected(RuntimeError):
    """Raised when a healthy worker explicitly rejects an oversized/invalid payload (HTTP 413/422)."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = int(status_code)


def _registry_dir() -> Path:
    import config
    override = (os.environ.get("AISMART_WORKER_REGISTRY_DIR") or "").strip()
    if override:
        return Path(override)
    return Path(getattr(config, "DATABASE_DIR", ".") or ".")


def _tokens_dir() -> Path:
    return _registry_dir() / "compute" / "tokens"


def _policy_file_path() -> Optional[Path]:
    try:
        import config
        db_dir = (getattr(config, "DATABASE_DIR", "") or "").strip()
        if not db_dir:
            return None
        profile = (getattr(config, "DATABASE_PROFILE", "") or "").strip()
        filename = f"{profile}_compute_policy.json" if profile else "compute_policy.json"
        return Path(db_dir) / filename
    except Exception:
        return None


def _default_policy() -> dict:
    return {
        "mode": "local",
        "allow_lan_http": False,
        "prefer_nvenc": True,
        "request_timeout_sec": 120,
        "remote_concurrency": 4,
        "remote_batch_size": 24,
        "remote_video_batch_size": 2,
        "avif_speed": 8,
        "worker_cpu_threads": 0,
        "workloads": {name: "inherit" for name in ALL_OFFLOAD_WORKLOADS},
        "workload_configs": {},
        "node_configs": {},
    }


def _clamp_int(val, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _normalize_node_config(raw: dict | None) -> dict:
    cfg = raw if isinstance(raw, dict) else {}
    cpu_threads = _clamp_int(cfg.get("cpu_threads", 0), 0, 0, 128)
    max_concurrency = _clamp_int(cfg.get("max_concurrency", 0), 0, 0, 64)
    raw_gpus = cfg.get("gpu_ids", None)
    gpu_ids: list[int] | None
    if raw_gpus is None or raw_gpus == "auto":
        gpu_ids = None
    else:
        try:
            gpu_ids = parse_gpu_id_list(raw_gpus)
        except ValueError:
            gpu_ids = None
    return {
        "cpu_threads": cpu_threads,
        "gpu_ids": gpu_ids,
        "max_concurrency": max_concurrency,
    }


def _normalize_workload_config(raw: dict | None) -> dict:
    cfg = raw if isinstance(raw, dict) else {}
    try:
        device = normalize_device_selector(cfg.get("device", "auto"))
    except ValueError:
        device = "auto"
    node_id = str(cfg.get("node_id") or "").strip()
    if node_id and not _NODE_ID_RE.match(node_id):
        node_id = ""
    concurrency = _clamp_int(cfg.get("concurrency", 0), 0, 0, 64)
    batch_size = _clamp_int(cfg.get("batch_size", 0), 0, 0, 128)
    return {
        "device": device,
        "node_id": node_id,
        "concurrency": concurrency,
        "batch_size": batch_size,
    }


def _is_default_workload_config(cfg: dict) -> bool:
    return (
        cfg.get("device", "auto") == "auto"
        and not cfg.get("node_id")
        and int(cfg.get("concurrency", 0)) == 0
        and int(cfg.get("batch_size", 0)) == 0
    )


def _is_default_node_config(cfg: dict) -> bool:
    return (
        int(cfg.get("cpu_threads", 0)) == 0
        and cfg.get("gpu_ids") is None
        and int(cfg.get("max_concurrency", 0)) == 0
    )


def _normalize_policy(raw: dict | None) -> dict:
    base = _default_policy()
    if not isinstance(raw, dict):
        return base
    mode = str(raw.get("mode") or "local").strip().lower()
    if mode in VALID_MODES:
        base["mode"] = mode
    base["allow_lan_http"] = bool(raw.get("allow_lan_http", False))
    base["prefer_nvenc"] = bool(raw.get("prefer_nvenc", True))
    base["request_timeout_sec"] = _clamp_int(raw.get("request_timeout_sec", 120), 120, 10, 1800)
    base["remote_concurrency"] = _clamp_int(raw.get("remote_concurrency", 4), 4, 1, 64)
    base["remote_batch_size"] = _clamp_int(raw.get("remote_batch_size", 24), 24, 1, 128)
    base["remote_video_batch_size"] = _clamp_int(raw.get("remote_video_batch_size", 2), 2, 1, 32)
    base["avif_speed"] = _clamp_int(raw.get("avif_speed", 8), 8, 0, 10)
    base["worker_cpu_threads"] = _clamp_int(raw.get("worker_cpu_threads", 0), 0, 0, 128)
    raw_wl = raw.get("workloads")
    if isinstance(raw_wl, dict):
        for name in ALL_OFFLOAD_WORKLOADS:
            val = str(raw_wl.get(name, "inherit") or "inherit").strip().lower()
            if val in ("inherit", *VALID_MODES):
                base["workloads"][name] = val
    raw_wl_cfgs = raw.get("workload_configs")
    if isinstance(raw_wl_cfgs, dict):
        cleaned_wl: dict[str, dict] = {}
        for name in ALL_OFFLOAD_WORKLOADS:
            if name in raw_wl_cfgs and isinstance(raw_wl_cfgs[name], dict):
                norm = _normalize_workload_config(raw_wl_cfgs[name])
                if not _is_default_workload_config(norm):
                    cleaned_wl[name] = norm
        base["workload_configs"] = cleaned_wl
    raw_node_cfgs = raw.get("node_configs")
    if isinstance(raw_node_cfgs, dict):
        cleaned_nodes: dict[str, dict] = {}
        for nid, cfg in raw_node_cfgs.items():
            clean_id = str(nid or "").strip()
            if clean_id and _NODE_ID_RE.match(clean_id) and isinstance(cfg, dict):
                norm = _normalize_node_config(cfg)
                if not _is_default_node_config(norm):
                    cleaned_nodes[clean_id] = norm
        base["node_configs"] = cleaned_nodes
    return base


def _env_int_override(env_name: str, lo: int, hi: int) -> int | None:
    raw = (os.environ.get(env_name) or "").strip()
    if not raw:
        return None
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return None


def _env_mode_override() -> str | None:
    raw = (os.environ.get("AISMART_REMOTE_COMPUTE_MODE") or "").strip().lower()
    return raw if raw in VALID_MODES else None


def _env_allow_lan_http() -> bool | None:
    for env_key in ("AISMART_ALLOW_LAN_HTTP", "AISMART_ALLOW_LAN_HTTP_WORKERS"):
        raw = (os.environ.get(env_key) or "").strip().lower()
        if raw in _TRUTHY:
            return True
        if raw in _FALSY:
            return False
    return None


def get_compute_policy() -> dict:
    """Return effective profile compute policy (persisted JSON merged with optional env overrides)."""
    global _policy_cache_path, _policy_cache_mtime_ns, _policy_cache_data
    path = _policy_file_path()
    persisted = _default_policy()
    if path is not None:
        pstr = str(path)
        with _policy_lock:
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                _policy_cache_path = pstr
                _policy_cache_mtime_ns = -1
                _policy_cache_data = dict(persisted)
                mtime_ns = -1
            if mtime_ns >= 0:
                if _policy_cache_path == pstr and _policy_cache_mtime_ns == mtime_ns and _policy_cache_data is not None:
                    persisted = _normalize_policy(_policy_cache_data)
                else:
                    try:
                        loaded = json.loads(path.read_text(encoding="utf-8"))
                    except Exception:
                        loaded = {}
                    persisted = _normalize_policy(loaded)
                    _policy_cache_path = pstr
                    _policy_cache_mtime_ns = mtime_ns
                    _policy_cache_data = dict(persisted)

    env_mode = _env_mode_override()
    if env_mode is not None:
        persisted["mode"] = env_mode
        persisted["mode_env_managed"] = True
    else:
        persisted["mode_env_managed"] = False

    env_lan = _env_allow_lan_http()
    if env_lan is not None:
        persisted["allow_lan_http"] = env_lan
    env_conc = _env_int_override("AISMART_REMOTE_CONCURRENCY", 1, 64)
    if env_conc is not None:
        persisted["remote_concurrency"] = env_conc
    env_batch = _env_int_override("AISMART_REMOTE_BATCH_SIZE", 1, 128)
    if env_batch is not None:
        persisted["remote_batch_size"] = env_batch
    env_vbatch = _env_int_override("AISMART_REMOTE_VIDEO_BATCH_SIZE", 1, 32)
    if env_vbatch is not None:
        persisted["remote_video_batch_size"] = env_vbatch
    env_speed = _env_int_override("AISMART_REMOTE_AVIF_SPEED", 0, 10)
    if env_speed is not None:
        persisted["avif_speed"] = env_speed
    env_cpu = _env_int_override("AISMART_REMOTE_WORKER_CPU_THREADS", 0, 128)
    if env_cpu is not None:
        persisted["worker_cpu_threads"] = env_cpu
    return persisted


def _estimate_cluster_capacity(workload: str | None, policy: dict) -> int:
    """Compute total cluster scheduling capacity across enabled cached/configured nodes (zero network I/O)."""
    from services import worker_registry

    wl = str(workload or "").strip().lower()
    wl_key = "thumbnail" if wl == "video_thumbnail" else wl
    now_mono = time.monotonic()
    with _probe_lock:
        probe_snap = dict(_probe_cache)
        failed_snap = dict(_failed_probe_cache)

    nodes_meta: list[tuple[str, str, dict | None]] = []
    seen_eps: set[str] = set()
    reg_dir = _registry_dir()
    if (reg_dir / "worker_registry.db").is_file():
        try:
            for rec in worker_registry.list_node_records(reg_dir, enabled_only=True):
                ep = str(rec.get("endpoint") or "").rstrip("/")
                if ep and ep not in seen_eps:
                    seen_eps.add(ep)
                    nodes_meta.append((str(rec["node_id"]), ep, rec.get("capabilities")))
        except Exception:
            pass

    env_urls = (os.environ.get("AISMART_REMOTE_COMPUTE_WORKER_URLS") or "").strip()
    if env_urls:
        for idx, raw_url in enumerate(env_urls.split(",")):
            ep = raw_url.strip().rstrip("/")
            if ep and ep not in seen_eps:
                seen_eps.add(ep)
                nodes_meta.append((f"env-worker-{idx + 1}", ep, None))

    total_capacity = 0
    for nid, ep, persisted_caps in nodes_meta:
        failed_entry = failed_snap.get(ep)
        if failed_entry is not None and (now_mono - failed_entry[0]) < _FAILED_PROBE_TTL_SEC:
            continue
        probe_entry = probe_snap.get(ep)
        if probe_entry is not None and (now_mono - probe_entry[0]) < _PROBE_TTL_SEC:
            hs = probe_entry[1]
        else:
            hs = persisted_caps
        if not isinstance(hs, dict):
            continue
        summary = summarize_node_capabilities(hs)
        if not summary.get("ready", True):
            continue
        if wl:
            wcfg = (policy.get("workload_configs") or {}).get(wl_key) or {}
            pinned_node = str(wcfg.get("node_id") or "").strip()
            if pinned_node and nid != pinned_node:
                continue
            if not _node_supports_workload(summary, wl):
                continue
            plan = _resolve_target_exec_plan({"node_id": nid, "summary": summary}, wl, policy)
            if not plan["compatible"]:
                continue
            total_capacity += int(plan["capacity"])
        else:
            ncfg = (policy.get("node_configs") or {}).get(nid) or {}
            max_conc = int(ncfg.get("max_concurrency") or 0)
            if max_conc > 0:
                total_capacity += max_conc
                continue
            detected_gpus = [int(g) for g in (summary.get("gpu_ids") or [])]
            node_gpu_pool = ncfg.get("gpu_ids", None)
            if node_gpu_pool is None:
                allowed_gpus = list(detected_gpus)
            else:
                allowed_set = {int(g) for g in node_gpu_pool}
                allowed_gpus = [g for g in detected_gpus if g in allowed_set] if detected_gpus else list(node_gpu_pool)
            if allowed_gpus:
                total_capacity += len(allowed_gpus)
            else:
                node_cpu = int(ncfg.get("cpu_threads") or 0)
                global_cpu = int(policy.get("worker_cpu_threads") or 0)
                eff_cpus = (
                    node_cpu
                    or global_cpu
                    or max(int(summary.get("cpu_count") or 0), int(summary.get("media_workers") or 0))
                    or 4
                )
                total_capacity += max(1, eff_cpus // 4)
    return total_capacity


def get_remote_pipeline_settings(
    workload: str | None = None,
    *,
    max_concurrency_cap: int | None = None,
) -> dict:
    """Return hot-effective concurrency, batching, AVIF speed, and CPU threads (with auto-scaling & per-workload override)."""
    pol = get_compute_policy()
    concurrency = int(pol.get("remote_concurrency", 4))
    batch_size = int(pol.get("remote_batch_size", 24))
    video_batch_size = int(pol.get("remote_video_batch_size", 2))
    wl = str(workload or "").strip().lower()
    wl_key = "thumbnail" if wl == "video_thumbnail" else wl
    has_wl_conc_override = False
    has_wl_batch_override = False
    if wl_key:
        wcfg = (pol.get("workload_configs") or {}).get(wl_key)
        if isinstance(wcfg, dict):
            if int(wcfg.get("concurrency") or 0) > 0:
                concurrency = max(1, min(64, int(wcfg["concurrency"])))
                has_wl_conc_override = True
            if int(wcfg.get("batch_size") or 0) > 0:
                batch_size = max(1, min(128, int(wcfg["batch_size"])))
                has_wl_batch_override = True
                if wl_key == "video_search":
                    video_batch_size = max(1, min(32, int(wcfg["batch_size"])))

    env_conc_set = _env_int_override("AISMART_REMOTE_CONCURRENCY", 1, 64) is not None
    if not env_conc_set and not has_wl_conc_override and int(pol.get("remote_concurrency", 4)) <= 4:
        total_capacity = _estimate_cluster_capacity(workload, pol)
        if total_capacity > 0:
            concurrency = min(32, max(4, total_capacity * 2))

    env_batch_set = _env_int_override("AISMART_REMOTE_BATCH_SIZE", 1, 128) is not None
    if not env_batch_set and not has_wl_batch_override and int(pol.get("remote_batch_size", 24)) == 24:
        if wl_key in ("color", "wd", "ram", "scene"):
            batch_size = 64
        elif wl_key in ("search", "face", "thumbnail"):
            batch_size = 32

    env_vbatch_set = _env_int_override("AISMART_REMOTE_VIDEO_BATCH_SIZE", 1, 32) is not None
    if not env_vbatch_set and not has_wl_batch_override and int(pol.get("remote_video_batch_size", 2)) == 2:
        vid_cap = _estimate_cluster_capacity("video_search", pol)
        if vid_cap > 2:
            video_batch_size = min(16, vid_cap)

    if max_concurrency_cap is not None:
        concurrency = min(concurrency, max(1, int(max_concurrency_cap)))

    return {
        "concurrency": concurrency,
        "batch_size": batch_size,
        "video_batch_size": video_batch_size,
        "avif_speed": int(pol.get("avif_speed", 8)),
        "worker_cpu_threads": int(pol.get("worker_cpu_threads", 0)),
    }


def save_compute_policy(update: dict) -> dict:
    """Atomically persist profile compute policy and clear capability cache."""
    global _policy_cache_path, _policy_cache_mtime_ns, _policy_cache_data
    path = _policy_file_path()
    if path is None:
        raise RuntimeError("DATABASE_DIR is not configured; cannot persist compute policy")
    current = get_compute_policy()
    merged_wl_cfgs = dict(current.get("workload_configs") or {})
    if isinstance(update.get("workload_configs"), dict):
        for k, v in update["workload_configs"].items():
            if v is None:
                merged_wl_cfgs.pop(k, None)
            elif isinstance(v, dict):
                merged_wl_cfgs[k] = {**merged_wl_cfgs.get(k, {}), **v}
    merged_node_cfgs = dict(current.get("node_configs") or {})
    if isinstance(update.get("node_configs"), dict):
        for k, v in update["node_configs"].items():
            if v is None:
                merged_node_cfgs.pop(k, None)
            elif isinstance(v, dict):
                merged_node_cfgs[k] = {**merged_node_cfgs.get(k, {}), **v}
    merged = _normalize_policy({
        "mode": update.get("mode", current["mode"]),
        "allow_lan_http": update.get("allow_lan_http", current["allow_lan_http"]),
        "prefer_nvenc": update.get("prefer_nvenc", current["prefer_nvenc"]),
        "request_timeout_sec": update.get("request_timeout_sec", current["request_timeout_sec"]),
        "remote_concurrency": update.get("remote_concurrency", current.get("remote_concurrency", 4)),
        "remote_batch_size": update.get("remote_batch_size", current.get("remote_batch_size", 24)),
        "remote_video_batch_size": update.get("remote_video_batch_size", current.get("remote_video_batch_size", 2)),
        "avif_speed": update.get("avif_speed", current.get("avif_speed", 8)),
        "worker_cpu_threads": update.get("worker_cpu_threads", current.get("worker_cpu_threads", 0)),
        "workloads": {
            **current.get("workloads", {}),
            **(update.get("workloads") if isinstance(update.get("workloads"), dict) else {}),
        },
        "workload_configs": merged_wl_cfgs,
        "node_configs": merged_node_cfgs,
    })
    text = json.dumps(merged, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with _policy_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        _policy_cache_path = str(path)
        try:
            _policy_cache_mtime_ns = path.stat().st_mtime_ns
        except OSError:
            _policy_cache_mtime_ns = -1
        _policy_cache_data = dict(merged)
    clear_probe_cache()
    return get_compute_policy()


def clear_probe_cache() -> None:
    with _probe_lock:
        _probe_cache.clear()
        _failed_probe_cache.clear()


def effective_mode(workload: str) -> str:
    policy = get_compute_policy()
    wl = str(workload or "").strip().lower()
    override = (policy.get("workloads") or {}).get(wl, "inherit")
    if override in VALID_MODES:
        return override
    return policy.get("mode", "local")


def should_try_remote(workload: str) -> bool:
    return effective_mode(workload) in ("remote_preferred", "remote_only")


def is_remote_only(workload: str) -> bool:
    return effective_mode(workload) == "remote_only"


def _resolve_token_ref(token_ref: str) -> str:
    if not token_ref:
        return ""
    if str(token_ref).startswith("file:"):
        raw_p = str(token_ref)[5:]
        p = Path(raw_p).expanduser()
        if not p.is_file():
            leaf = raw_p.replace("\\", "/").rsplit("/", 1)[-1]
            if leaf:
                for sub in ("tokens", "secrets"):
                    cand = _registry_dir() / "compute" / sub / leaf
                    if cand.is_file():
                        p = cand
                        break
        if not p.is_file():
            raise RuntimeError(f"worker token file is unavailable: {p}")
        val = p.read_text(encoding="utf-8").strip()
        if not val:
            raise RuntimeError(f"worker token file is empty: {p}")
        return val
    val = os.environ.get(str(token_ref), "").strip()
    if not val:
        raise RuntimeError(f"worker token env var is unset: {token_ref}")
    return val


def _write_managed_token(node_id: str, raw_token: str) -> str:
    tdir = _tokens_dir()
    tdir.mkdir(parents=True, exist_ok=True)
    tpath = tdir / f"{node_id}.token"
    tmp = tpath.with_suffix(".token.tmp")
    tmp.write_text(raw_token.strip() + "\n", encoding="utf-8")
    try:
        if os.name != "nt":
            os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, tpath)
    try:
        if os.name != "nt":
            os.chmod(tpath, 0o600)
    except OSError:
        pass
    return f"file:{tpath}"


def _cleanup_managed_token(token_ref: str) -> None:
    if not token_ref or not str(token_ref).startswith("file:"):
        return
    try:
        p = Path(str(token_ref)[5:]).resolve()
        tdir = _tokens_dir().resolve()
        if os.path.commonpath((str(tdir), str(p))) == str(tdir) and p.is_file():
            p.unlink(missing_ok=True)
    except Exception:
        pass


def summarize_node_capabilities(handshake_payload: dict | None) -> dict:
    """Extract clean operational capability summary for UI & scheduling."""
    hs = handshake_payload if isinstance(handshake_payload, dict) else {}
    caps = hs.get("capabilities") if isinstance(hs.get("capabilities"), dict) else hs
    cpu_media = caps.get("cpu_media") if isinstance(caps.get("cpu_media"), dict) else {}
    aligned_ai = cpu_media.get("aligned_ai") if isinstance(cpu_media.get("aligned_ai"), dict) else {}
    gpus = caps.get("gpus") if isinstance(caps.get("gpus"), list) else []
    if not gpus and isinstance(aligned_ai.get("cuda_devices"), list):
        gpus = aligned_ai["cuda_devices"]

    workloads: list[str] = []
    for name in cpu_media.get("workloads") or ():
        if name not in workloads:
            workloads.append(str(name))
    for name in aligned_ai.get("workloads") or ():
        if name not in workloads:
            workloads.append(str(name))
    gpu_wl = caps.get("gpu_workloads") if isinstance(caps.get("gpu_workloads"), dict) else {}
    if gpu_wl.get("available"):
        for name in (gpu_wl.get("workloads") or {}).keys():
            if name not in workloads:
                workloads.append(str(name))
    face_inf = caps.get("face_inference") if isinstance(caps.get("face_inference"), dict) else {}
    if face_inf.get("available") and "face" not in workloads:
        workloads.append("face")
    if (caps.get("faiss_gpu_ids") or caps.get("faiss_cpu_smoke")) and "face_cluster" not in workloads:
        workloads.append("face_cluster")

    gpu_labels = []
    structured_gpus = []
    for gpu in gpus:
        if isinstance(gpu, dict):
            gid = int(gpu.get("id", len(structured_gpus)))
            name = str(gpu.get("name") or f"GPU {gid}")
            mem = gpu.get("total_memory_mb")
            if mem is None and gpu.get("total_memory"):
                try:
                    mem = int(int(gpu["total_memory"]) // (1024 * 1024))
                except (TypeError, ValueError):
                    mem = None
            structured_gpus.append({
                "id": gid,
                "name": name,
                "total_memory_mb": int(mem) if mem else 0,
            })
            gpu_labels.append(f"GPU {gid}: {name} ({mem} MB)" if mem else f"GPU {gid}: {name}")

    return {
        "worker_role": hs.get("worker_role") or ("hybrid" if cpu_media.get("available") else "gpu-only"),
        "ready": bool(hs.get("ready", True)),
        "cpu_count": int(cpu_media.get("cpu_count") or 0),
        "media_workers": int(cpu_media.get("media_workers") or 0),
        "media_workers_control": bool(cpu_media.get("media_workers_control", False)),
        "device_control": bool(cpu_media.get("device_control", False)),
        "multi_gpu_slots": bool(cpu_media.get("multi_gpu_slots", False)),
        "default_avif_speed": cpu_media.get("default_avif_speed"),
        "avif_speed_control": bool(cpu_media.get("avif_speed_control", False)),
        "video_thumbnail_stream": bool(cpu_media.get("video_thumbnail_stream", False)),
        "gpus": structured_gpus,
        "gpu_labels": gpu_labels,
        "gpu_ids": list(caps.get("usable_gpu_ids") or [g["id"] for g in structured_gpus]),
        "nvenc": bool(cpu_media.get("nvenc", False)),
        "ffmpeg": bool(cpu_media.get("ffmpeg", False)),
        "workloads": workloads,
        "aligned_ai_workloads": list(aligned_ai.get("workloads") or []),
        "cpu_media_workloads": list(cpu_media.get("workloads") or []),
        "search_models": list(aligned_ai.get("search_models") or []),
        "ai_device": aligned_ai.get("device") or ("cuda" if structured_gpus else "cpu"),
    }


def add_or_update_lan_node(
    node_id: str,
    endpoint: str,
    access_key: str,
    *,
    priority: int = 100,
    allow_lan_http: bool | None = None,
) -> dict:
    """Validate, probe, securely persist token file, and register a LAN/HTTPS compute worker."""
    from services import worker_registry

    nid = str(node_id or "").strip()
    if not _NODE_ID_RE.match(nid):
        raise ValueError("node_id must be 1-64 alphanumeric/._- characters")
    key = str(access_key or "").strip()
    if len(key) < 8:
        raise ValueError("access_key must be at least 8 characters")
    raw_endpoint = str(endpoint or "").strip()
    parsed_ep = urllib.parse.urlparse(raw_endpoint)
    ep_host = (parsed_ep.hostname or "").strip("[]").lower()
    is_non_loopback_http = (
        parsed_ep.scheme == "http"
        and bool(ep_host)
        and ep_host not in {"127.0.0.1", "localhost", "::1"}
    )
    policy = get_compute_policy()
    if allow_lan_http is False:
        lan_ok = False
    elif allow_lan_http is True or is_non_loopback_http:
        lan_ok = True
    else:
        lan_ok = bool(policy["allow_lan_http"])
    clean_endpoint = _validate_endpoint(raw_endpoint, allow_lan_http=lan_ok)

    started = time.perf_counter()
    hs = _worker_handshake(clean_endpoint, key, allow_lan_http=lan_ok, timeout=15)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
    if not isinstance(hs, dict) or str(hs.get("protocol", "")).split(".")[0] != "1":
        raise RuntimeError("remote node returned an incompatible worker handshake")

    token_ref = _write_managed_token(nid, key)
    try:
        worker_registry.upsert_lan_node(
            _registry_dir(),
            nid,
            clean_endpoint,
            token_ref,
            hs,
            priority=max(1, min(1000, int(priority))),
            enabled=True,
            allow_lan_http=lan_ok,
        )
    except Exception:
        _cleanup_managed_token(token_ref)
        raise

    if (allow_lan_http is True or is_non_loopback_http) and _policy_file_path() is not None:
        save_compute_policy({"allow_lan_http": True})
    else:
        clear_probe_cache()
    summary = summarize_node_capabilities(hs)
    return {
        "node_id": nid,
        "endpoint": clean_endpoint,
        "priority": max(1, min(1000, int(priority))),
        "enabled": True,
        "latency_ms": latency_ms,
        "summary": summary,
    }


def remove_compute_node(node_id: str) -> dict:
    from services import worker_registry

    removed = worker_registry.remove_node(_registry_dir(), str(node_id or "").strip())
    _cleanup_managed_token(removed.get("token_env") or "")
    _cleanup_managed_token(removed.get("token_ref") or "")
    clear_probe_cache()
    return {"node_id": removed["node_id"], "removed": True}


def set_compute_node_enabled(node_id: str, enabled: bool) -> dict:
    from services import worker_registry

    nid = str(node_id or "").strip()
    worker_registry.set_node_enabled(_registry_dir(), nid, bool(enabled))
    clear_probe_cache()
    return {"node_id": nid, "enabled": bool(enabled)}


def probe_compute_node(node_id: str) -> dict:
    from services import worker_registry

    with _probe_lock:
        _failed_probe_cache.clear()
    nid = str(node_id or "").strip()
    records = worker_registry.list_node_records(_registry_dir(), enabled_only=False)
    rec = next((item for item in records if item["node_id"] == nid), None)
    if rec is None:
        raise KeyError(f"compute node not found: {nid}")

    policy = get_compute_policy()
    lan_ok = bool(policy["allow_lan_http"])
    is_tls = bool(rec.get("token_ref") and rec.get("ca_ref"))
    token = _resolve_token_ref(rec["token_ref"] if is_tls else rec["token_env"])
    started = time.perf_counter()
    try:
        hs = _worker_handshake(
            rec["endpoint"],
            token,
            ca_ref=(rec["ca_ref"] if is_tls else None),
            allow_lan_http=lan_ok,
            timeout=15,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        worker_registry.update_node_probe(_registry_dir(), nid, capabilities=hs, error=None)
        with _probe_lock:
            _probe_cache[rec["endpoint"]] = (time.monotonic(), hs)
            _failed_probe_cache.pop(rec["endpoint"], None)
        return {
            "node_id": nid,
            "endpoint": rec["endpoint"],
            "online": True,
            "latency_ms": latency_ms,
            "summary": summarize_node_capabilities(hs),
        }
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        worker_registry.update_node_probe(_registry_dir(), nid, error=err_text)
        with _probe_lock:
            _probe_cache.pop(rec["endpoint"], None)
        return {
            "node_id": nid,
            "endpoint": rec["endpoint"],
            "online": False,
            "error": err_text,
        }


def get_cluster_live_telemetry() -> dict:
    """Return non-blocking live cluster snapshot (zero network I/O)."""
    from services import worker_registry

    policy = get_compute_policy()
    mode = str(policy.get("mode") or "local")
    now_mono = time.monotonic()
    with _sched_lock:
        inflight_snap = dict(_node_inflight)
    with _probe_lock:
        probe_snap = dict(_probe_cache)
        failed_snap = dict(_failed_probe_cache)

    nodes_out: list[dict] = []
    seen_eps: set[str] = set()
    reg_dir = _registry_dir()
    if (reg_dir / "worker_registry.db").is_file():
        for node in worker_registry.list_nodes(reg_dir):
            nid = str(node["node_id"])
            ep = str(node.get("endpoint") or "").rstrip("/")
            if ep:
                seen_eps.add(ep)
            enabled = bool(node.get("enabled", True))
            inflight = int(inflight_snap.get(nid, 0))
            probe_entry = probe_snap.get(ep)
            fresh_probe = probe_entry is not None and (now_mono - probe_entry[0]) < _PROBE_TTL_SEC
            hs = probe_entry[1] if fresh_probe else node.get("capabilities")
            summary = summarize_node_capabilities(hs) if isinstance(hs, dict) else {"gpus": [], "cpu_count": 0, "ready": False}
            failed_entry = failed_snap.get(ep)
            recently_failed = failed_entry is not None and (now_mono - failed_entry[0]) < _FAILED_PROBE_TTL_SEC
            if not enabled or recently_failed:
                online = False
            elif fresh_probe:
                online = bool(summary.get("ready", True))
            elif node.get("last_error"):
                online = False
            elif isinstance(hs, dict):
                online = bool(summary.get("ready", True))
            else:
                online = False
            nodes_out.append({
                "node_id": nid,
                "endpoint": ep,
                "inflight": inflight,
                "online": online,
                "gpu_count": len(summary.get("gpus") or []),
                "cpu_count": int(summary.get("cpu_count") or 0),
            })

    env_urls = (os.environ.get("AISMART_REMOTE_COMPUTE_WORKER_URLS") or "").strip()
    if env_urls:
        for idx, raw_url in enumerate(env_urls.split(",")):
            ep = raw_url.strip().rstrip("/")
            if not ep or ep in seen_eps:
                continue
            seen_eps.add(ep)
            nid = f"env-worker-{idx + 1}"
            inflight = int(inflight_snap.get(nid, 0))
            probe_entry = probe_snap.get(ep)
            fresh_probe = probe_entry is not None and (now_mono - probe_entry[0]) < _PROBE_TTL_SEC
            hs = probe_entry[1] if fresh_probe else None
            summary = summarize_node_capabilities(hs) if isinstance(hs, dict) else {"gpus": [], "cpu_count": 0, "ready": False}
            failed_entry = failed_snap.get(ep)
            recently_failed = failed_entry is not None and (now_mono - failed_entry[0]) < _FAILED_PROBE_TTL_SEC
            online = bool(fresh_probe and not recently_failed and summary.get("ready", True))
            nodes_out.append({
                "node_id": nid,
                "endpoint": ep,
                "inflight": inflight,
                "online": online,
                "gpu_count": len(summary.get("gpus") or []),
                "cpu_count": int(summary.get("cpu_count") or 0),
            })

    return {
        "mode": mode,
        "inflight_total": sum(int(v) for v in inflight_snap.values()),
        "nodes": nodes_out,
    }


def list_enriched_nodes() -> list[dict]:
    from services import worker_registry

    reg_dir = _registry_dir()
    if not (reg_dir / "worker_registry.db").is_file():
        return []
    nodes = worker_registry.list_nodes(reg_dir)
    policy = get_compute_policy()
    node_cfgs = policy.get("node_configs") or {}
    with _sched_lock:
        inflight_snap = dict(_node_inflight)
    enriched = []
    for node in nodes:
        summary = summarize_node_capabilities(node.get("capabilities"))
        nid = node["node_id"]
        live_load = int(node.get("load") or 0) + int(inflight_snap.get(nid, 0))
        enriched.append({
            **node,
            "load": live_load,
            "summary": summary,
            "worker_role": summary["worker_role"],
            "cpu_count": summary["cpu_count"],
            "gpu_labels": summary["gpu_labels"],
            "gpus": summary["gpus"],
            "workloads": summary["workloads"],
            "node_config": _normalize_node_config(node_cfgs.get(nid)),
        })
    return enriched


_endpoint_probe_locks: dict[str, threading.Lock] = {}
_bg_reprobe_endpoints: set[str] = set()


def _probe_cached(target: dict, *, timeout: float = 10.0, allow_async_reprobe: bool = False) -> dict | None:
    """Return cached handshake or probe with single-flight coalescing, fast connect timeout and 15s negative cache."""
    ep = target["endpoint"]
    now = time.monotonic()
    with _probe_lock:
        entry = _probe_cache.get(ep)
        if entry is not None and (now - entry[0]) < _PROBE_TTL_SEC:
            return entry[1]
        failed = _failed_probe_cache.get(ep)
        if failed is not None:
            if (now - failed[0]) < _FAILED_PROBE_TTL_SEC:
                return None
            if allow_async_reprobe:
                # Another healthy node is already cached: refresh dead node asynchronously with 0.0ms stall!
                _failed_probe_cache[ep] = (now, failed[1])
                if ep not in _bg_reprobe_endpoints:
                    _bg_reprobe_endpoints.add(ep)
                    target_copy = dict(target)

                    def _bg_probe() -> None:
                        try:
                            probe_timeout = min(float(timeout), 3.0)
                            hs = _worker_handshake(
                                ep,
                                target_copy["token"],
                                ca_ref=target_copy["ca_ref"],
                                allow_lan_http=target_copy["allow_lan_http"],
                                timeout=probe_timeout,
                            )
                            with _probe_lock:
                                _probe_cache[ep] = (time.monotonic(), hs)
                                _failed_probe_cache.pop(ep, None)
                        except Exception as exc:
                            err_str = f"{type(exc).__name__}: {exc}"
                            with _probe_lock:
                                _probe_cache.pop(ep, None)
                                _failed_probe_cache[ep] = (time.monotonic(), err_str)
                        finally:
                            with _probe_lock:
                                _bg_reprobe_endpoints.discard(ep)

                    threading.Thread(target=_bg_probe, name=f"reprobe-{target.get('node_id', 'worker')}", daemon=True).start()
                return None
        ep_lock = _endpoint_probe_locks.setdefault(ep, threading.Lock())

    with ep_lock:
        now = time.monotonic()
        with _probe_lock:
            entry = _probe_cache.get(ep)
            if entry is not None and (now - entry[0]) < _PROBE_TTL_SEC:
                return entry[1]
            failed = _failed_probe_cache.get(ep)
            if failed is not None and (now - failed[0]) < _FAILED_PROBE_TTL_SEC:
                return None

        probe_timeout = min(float(timeout), 8.0)
        try:
            hs = _worker_handshake(
                ep,
                target["token"],
                ca_ref=target["ca_ref"],
                allow_lan_http=target["allow_lan_http"],
                timeout=probe_timeout,
            )
            with _probe_lock:
                _probe_cache[ep] = (time.monotonic(), hs)
                _failed_probe_cache.pop(ep, None)
            return hs
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {exc}"
            with _probe_lock:
                _probe_cache.pop(ep, None)
                _failed_probe_cache[ep] = (time.monotonic(), err_str)
            logger.warning("remote compute worker unreachable %s: %s", ep, exc)
            return None


def _candidate_targets(workload: str) -> list[dict]:
    """Return enabled candidate targets capable of executing `workload`."""
    from services import worker_registry

    policy = get_compute_policy()
    lan_ok = bool(policy["allow_lan_http"])
    targets: list[dict] = []
    seen_endpoints: set[str] = set()

    # 1. Registry-managed nodes (LAN token & mTLS nodes)
    reg_dir = _registry_dir()
    if (reg_dir / "worker_registry.db").is_file():
        for rec in worker_registry.list_node_records(reg_dir, enabled_only=True):
            try:
                is_tls = bool(rec.get("token_ref") and rec.get("ca_ref"))
                token = _resolve_token_ref(rec["token_ref"] if is_tls else rec["token_env"])
                endpoint = _validate_endpoint(rec["endpoint"], allow_lan_http=lan_ok)
                if endpoint in seen_endpoints:
                    continue
                seen_endpoints.add(endpoint)
                targets.append({
                    "node_id": rec["node_id"],
                    "endpoint": endpoint,
                    "token": token,
                    "ca_ref": rec["ca_ref"] if is_tls else None,
                    "priority": int(rec["priority"]),
                    "allow_lan_http": lan_ok,
                    "cached_handshake": rec.get("capabilities"),
                })
            except Exception as exc:
                logger.debug("skip worker node %s: %s", rec.get("node_id"), exc)

    # 2. Optional env-configured workers (AISMART_REMOTE_COMPUTE_WORKER_URLS)
    env_urls = (os.environ.get("AISMART_REMOTE_COMPUTE_WORKER_URLS") or "").strip()
    env_token = (os.environ.get("AISMART_REMOTE_COMPUTE_WORKER_TOKEN") or "").strip()
    if not env_token:
        tf = (os.environ.get("AISMART_REMOTE_COMPUTE_WORKER_TOKEN_FILE") or "").strip()
        if tf and Path(tf).is_file():
            env_token = Path(tf).read_text(encoding="utf-8").strip()
    if env_urls and env_token:
        for idx, raw_url in enumerate(env_urls.split(",")):
            raw_url = raw_url.strip()
            if not raw_url:
                continue
            try:
                endpoint = _validate_endpoint(raw_url, allow_lan_http=lan_ok)
                if endpoint in seen_endpoints:
                    continue
                seen_endpoints.add(endpoint)
                targets.append({
                    "node_id": f"env-worker-{idx + 1}",
                    "endpoint": endpoint,
                    "token": env_token,
                    "ca_ref": None,
                    "priority": 200 + idx,
                    "allow_lan_http": lan_ok,
                    "cached_handshake": None,
                })
            except Exception as exc:
                logger.debug("skip env worker %s: %s", raw_url, exc)

    # Probe capability cache (with 15s negative cache) & filter by workload support
    now_mono = time.monotonic()
    with _probe_lock:
        has_cached_online = any(
            (ep_entry := _probe_cache.get(t["endpoint"])) is not None and (now_mono - ep_entry[0]) < _PROBE_TTL_SEC
            for t in targets
        )
    capable: list[dict] = []
    for target in targets:
        hs = _probe_cached(target, timeout=10.0, allow_async_reprobe=has_cached_online)
        if hs is None:
            continue
        summary = summarize_node_capabilities(hs)
        if not summary["ready"]:
            continue
        if _node_supports_workload(summary, workload):
            capable.append({**target, "handshake": hs, "summary": summary})

    capable.sort(key=lambda item: (
        int((item.get("handshake") or {}).get("running_jobs", 0)),
        int(item["priority"]),
        item["node_id"],
    ))
    return capable


def _node_supports_workload(summary: dict, workload: str) -> bool:
    wl = str(workload or "").strip().lower()
    if wl == "thumbnail":
        return "thumbnail" in summary["cpu_media_workloads"]
    if wl == "video_thumbnail":
        return "video_thumbnail" in summary["cpu_media_workloads"] or "thumbnail" in summary["cpu_media_workloads"]
    if wl == "color":
        return "color" in summary["cpu_media_workloads"]
    if wl == "video_transcode":
        return "video_transcode" in summary["cpu_media_workloads"]
    if wl in ("search", "video_search", "wd", "ram", "scene", "face"):
        return wl in summary["aligned_ai_workloads"] or wl in summary["workloads"]
    if wl == "face_cluster":
        return "face_cluster" in summary["workloads"]
    return wl in summary["workloads"]


def _get_httpx_client(ca_ref: str | None):
    """Return a thread-safe Keep-Alive httpx.Client (or None if httpx unavailable)."""
    try:
        import httpx
    except ImportError:
        return None
    key = str(ca_ref or "")
    with _http_clients_lock:
        client = _http_clients.get(key)
        if client is not None:
            return client
        verify = _tls_context(ca_ref) if ca_ref else True
        client = httpx.Client(
            verify=verify,
            trust_env=False,
            limits=httpx.Limits(
                max_connections=128,
                max_keepalive_connections=64,
                keepalive_expiry=20.0,
            ),
        )
        _http_clients[key] = client
        return client


def _post_json(target: dict, path: str, payload: dict, *, timeout: int | None = None) -> dict:
    policy = get_compute_policy()
    req_timeout = int(timeout or policy.get("request_timeout_sec", 120))
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {target['token']}",
        "Content-Type": "application/json",
    }
    url = target["endpoint"] + path
    client = _get_httpx_client(target.get("ca_ref"))
    if client is not None:
        import httpx
        try:
            resp = client.post(url, content=body, headers=headers, timeout=req_timeout)
        except httpx.TransportError:
            # Retry once in case a pooled HTTP/1.1 keep-alive socket was closed concurrently by the peer.
            resp = client.post(url, content=body, headers=headers, timeout=req_timeout)
        if resp.status_code in (413, 422):
            detail = (resp.text or "")[:300]
            raise RemotePayloadRejected(resp.status_code, f"worker {target['node_id']} rejected payload (HTTP {resp.status_code}): {detail}")
        if resp.status_code >= 400:
            detail = (resp.text or "")[:300]
            raise RuntimeError(f"worker {target['node_id']} returned HTTP {resp.status_code}: {detail}")
        return resp.json() if resp.content else {}

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=req_timeout, context=_tls_context(target.get("ca_ref"))) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        if exc.code in (413, 422):
            raise RemotePayloadRejected(exc.code, f"worker {target['node_id']} rejected payload (HTTP {exc.code}): {detail}") from exc
        raise RuntimeError(f"worker {target['node_id']} returned HTTP {exc.code}: {detail}") from exc


def pipelined_remote_batches(
    batches: Iterable,
    call_fn: Callable,
    *,
    concurrency: int | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[tuple]:
    """Overlap producer I/O with up to `concurrency` in-flight remote worker requests.

    Yields ``(batch, result)`` as soon as each remote call completes.  If a remote
    call raises ``RemoteComputeUnavailable``, cancels unstarted work and re-raises
    with ``exc.uncompleted_batches`` containing every batch that did not succeed
    (the failed batch plus any other uncompleted in-flight batches).
    """
    workers = max(1, min(64, int(concurrency if concurrency is not None else get_remote_pipeline_settings()["concurrency"])))
    if workers <= 1:
        for batch in batches:
            if should_cancel and should_cancel():
                return
            try:
                res = call_fn(batch)
            except RemoteComputeUnavailable as exc:
                raise RemoteComputeUnavailable(str(exc), uncompleted_batches=[batch]) from exc
            yield batch, res
        return

    import queue

    batch_iter = iter(batches)
    prefetch_depth = max(4, min(32, workers))
    prefetch_q: queue.Queue = queue.Queue(maxsize=prefetch_depth)
    feeder_stash: list = []
    stop_feeder = threading.Event()

    def _feeder() -> None:
        try:
            while not stop_feeder.is_set():
                if should_cancel and should_cancel():
                    break
                try:
                    nxt_item = next(batch_iter)
                except StopIteration:
                    break
                placed = False
                while not stop_feeder.is_set():
                    if should_cancel and should_cancel():
                        feeder_stash.append(nxt_item)
                        return
                    try:
                        prefetch_q.put(("item", nxt_item), timeout=0.05)
                        placed = True
                        break
                    except queue.Full:
                        continue
                if not placed:
                    feeder_stash.append(nxt_item)
                    break
        except BaseException as exc:
            while not stop_feeder.is_set():
                try:
                    prefetch_q.put(("err", exc), timeout=0.05)
                    break
                except queue.Full:
                    continue
        finally:
            while True:
                try:
                    prefetch_q.put(("eof", None), timeout=0.05)
                    break
                except queue.Full:
                    if stop_feeder.is_set():
                        break

    feeder_thread = threading.Thread(target=_feeder, name="remote-batch-prefetch", daemon=True)
    feeder_thread.start()

    in_flight: dict = {}
    exhausted = False
    feeder_exc: BaseException | None = None

    def _fill_inflight(pool_ref: ThreadPoolExecutor) -> None:
        nonlocal exhausted, feeder_exc
        while not exhausted and len(in_flight) < workers:
            if should_cancel and should_cancel():
                exhausted = True
                stop_feeder.set()
                break
            try:
                if in_flight:
                    kind, payload = prefetch_q.get_nowait()
                else:
                    kind, payload = prefetch_q.get(timeout=0.1)
            except queue.Empty:
                if not in_flight and not feeder_thread.is_alive():
                    exhausted = True
                break
            if kind == "eof":
                exhausted = True
                break
            if kind == "err":
                exhausted = True
                feeder_exc = payload
                break
            fut = pool_ref.submit(call_fn, payload)
            in_flight[fut] = payload

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="remote-compute-pipe") as pool:
        try:
            while True:
                _fill_inflight(pool)
                if feeder_exc is not None and not in_flight:
                    raise feeder_exc
                if not in_flight:
                    if exhausted:
                        break
                    continue

                done, _ = wait(tuple(in_flight.keys()), return_when=FIRST_COMPLETED)
                failed_exc: RemoteComputeUnavailable | None = None
                failed_batches: list = []
                ready_yields: list[tuple] = []
                for fut in done:
                    batch = in_flight.pop(fut)
                    try:
                        res = fut.result()
                    except RemoteComputeUnavailable as exc:
                        failed_batches.append(batch)
                        if failed_exc is None:
                            failed_exc = exc
                    except Exception:
                        stop_feeder.set()
                        for other in in_flight:
                            other.cancel()
                        raise
                    else:
                        ready_yields.append((batch, res))

                if failed_exc is not None:
                    stop_feeder.set()
                    for y_batch, y_res in ready_yields:
                        yield y_batch, y_res
                    feeder_thread.join(timeout=2.0)
                    # Cancel unstarted futures; collect already-running futures' results or mark uncompleted.
                    for other in list(in_flight.keys()):
                        if other.cancel():
                            failed_batches.append(in_flight.pop(other))
                    if in_flight:
                        done2, _ = wait(tuple(in_flight.keys()))
                        for other in done2:
                            b2 = in_flight.pop(other)
                            try:
                                res2 = other.result()
                            except Exception:
                                failed_batches.append(b2)
                            else:
                                yield b2, res2
                    # Drain any prefetched-but-unsubmitted batches so fallback never drops items from batch_iter.
                    while True:
                        try:
                            q_kind, q_payload = prefetch_q.get_nowait()
                        except queue.Empty:
                            break
                        if q_kind == "item":
                            failed_batches.append(q_payload)
                    if feeder_stash:
                        failed_batches.extend(feeder_stash)
                        feeder_stash.clear()
                    raise RemoteComputeUnavailable(
                        str(failed_exc),
                        uncompleted_batches=failed_batches,
                    ) from failed_exc

                # Refill worker slots BEFORE yielding so network/GPU stays 100% busy while caller commits to DB!
                _fill_inflight(pool)
                for y_batch, y_res in ready_yields:
                    yield y_batch, y_res
        finally:
            stop_feeder.set()
            for fut in in_flight:
                fut.cancel()


def _resolve_target_exec_plan(target: dict, workload: str, policy: dict | None = None) -> dict:
    """Resolve effective CPU threads, device selector, allowed GPU IDs, and scheduling weight for (node, workload)."""
    pol = policy if isinstance(policy, dict) else get_compute_policy()
    wl = str(workload or "").strip().lower()
    if wl == "video_thumbnail":
        wl_key = "thumbnail"
    else:
        wl_key = wl
    wcfg = (pol.get("workload_configs") or {}).get(wl_key) or {}
    ncfg = (pol.get("node_configs") or {}).get(target.get("node_id") or "") or {}
    summary = target.get("summary") or {}

    # Effective CPU threads: per-node override > global worker_cpu_threads > None (worker auto)
    node_cpu = int(ncfg.get("cpu_threads") or 0)
    global_cpu = int(pol.get("worker_cpu_threads") or 0)
    cpu_threads = node_cpu if node_cpu > 0 else (global_cpu if global_cpu > 0 else None)

    # Effective node GPU pool: None = all detected GPUs, [] = CPU-only, [0, 1, ...] = allowed subset
    detected_gpus = [int(g) for g in (summary.get("gpu_ids") or [])]
    node_gpu_pool = ncfg.get("gpu_ids", None)
    if node_gpu_pool is None:
        allowed_gpus = list(detected_gpus)
    else:
        allowed_set = set(int(g) for g in node_gpu_pool)
        allowed_gpus = [g for g in detected_gpus if g in allowed_set] if detected_gpus else list(node_gpu_pool)

    # Workload device override
    device = str(wcfg.get("device") or "auto").strip().lower() or "auto"
    compatible = True
    effective_gpus: list[int] = []
    if device == "cpu":
        effective_gpus = []
    elif device == "gpu":
        effective_gpus = list(allowed_gpus)
        compatible = bool(effective_gpus)
    elif device.startswith("gpu:"):
        try:
            req_ids = parse_gpu_id_list(device)
        except ValueError:
            req_ids = []
        allowed_set = set(allowed_gpus)
        effective_gpus = [g for g in req_ids if g in allowed_set]
        compatible = bool(effective_gpus)
    else:
        # "auto"
        effective_gpus = list(allowed_gpus)

    # Capacity weight for multi-node load balancing (10-GPU server vs 2-GPU PC scales ~10:2!)
    max_conc = int(ncfg.get("max_concurrency") or 0)
    if max_conc > 0:
        capacity = max_conc
    elif wl_key in _GPU_WORKLOADS and device != "cpu" and effective_gpus:
        capacity = max(1, len(effective_gpus))
    else:
        eff_cpus = (
            cpu_threads
            or max(int(summary.get("cpu_count") or 0), int(summary.get("media_workers") or 0))
            or 4
        )
        capacity = max(1, eff_cpus // 4)

    return {
        "device": device,
        "node_gpu_ids": node_gpu_pool,  # None | [] | [ints]
        "effective_gpu_ids": effective_gpus,
        "cpu_threads": cpu_threads,
        "capacity": capacity,
        "compatible": compatible,
    }


def _select_ordered_targets(workload: str) -> list[dict]:
    """Return capable targets filtered by node pin / GPU compatibility and ordered by weighted least load."""
    global _node_rr_cursor
    policy = get_compute_policy()
    candidates = _candidate_targets(workload)
    if not candidates:
        return []
    wl = str(workload or "").strip().lower()
    wl_key = "thumbnail" if wl == "video_thumbnail" else wl
    wcfg = (policy.get("workload_configs") or {}).get(wl_key) or {}
    pinned_node = str(wcfg.get("node_id") or "").strip()
    if pinned_node:
        candidates = [t for t in candidates if t.get("node_id") == pinned_node]
        if not candidates:
            return []

    planned: list[dict] = []
    for target in candidates:
        plan = _resolve_target_exec_plan(target, workload, policy)
        if plan["compatible"]:
            planned.append({**target, "exec_plan": plan})
    if not planned:
        return []

    with _sched_lock:
        rr = _node_rr_cursor
        _node_rr_cursor = (_node_rr_cursor + 1) % max(1, len(planned))
        inflight_snap = dict(_node_inflight)

    # Rotate equal-rank items by rr cursor for even distribution across peer nodes
    indexed = list(enumerate(planned))

    def _rank(pair):
        idx, item = pair
        nid = item["node_id"]
        inflight = int(inflight_snap.get(nid, 0))
        cap = max(1, int(item["exec_plan"]["capacity"]))
        # Nodes with spare capacity first; then lowest load ratio (inflight / cap); then priority; then RR
        over = 1 if inflight >= cap else 0
        ratio = inflight / float(cap)
        prio = int(item.get("priority", 100))
        rr_pos = (idx - rr) % len(planned)
        return (over, ratio, prio, rr_pos)

    indexed.sort(key=_rank)
    return [item for _, item in indexed]


def _call_with_failover(workload: str, fn):
    candidates = _select_ordered_targets(workload)
    if not candidates:
        raise RemoteComputeUnavailable(f"No healthy remote compute worker supports '{workload}' with current policy")
    last_error = None
    attempts = min(len(candidates), 3)
    for target in candidates[:attempts]:
        nid = target["node_id"]
        with _sched_lock:
            _node_inflight[nid] = _node_inflight.get(nid, 0) + 1
        try:
            return fn(target)
        except RemotePayloadRejected:
            raise
        except Exception as exc:
            last_error = exc
            with _probe_lock:
                _probe_cache.pop(target["endpoint"], None)
                _failed_probe_cache[target["endpoint"]] = (time.monotonic(), f"{type(exc).__name__}: {exc}")
            logger.warning("remote compute %s failed on %s: %s", workload, nid, exc)
        finally:
            with _sched_lock:
                rem = _node_inflight.get(nid, 1) - 1
                if rem <= 0:
                    _node_inflight.pop(nid, None)
                else:
                    _node_inflight[nid] = rem
    raise RemoteComputeUnavailable(
        f"Remote compute '{workload}' failed across available workers: {last_error}"
    ) from last_error


def current_search_model_spec() -> dict:
    """Return the controller's active image/video search model spec so Worker aligns dimensions."""
    import config
    return {
        "itoi_model": str(getattr(config, "ITOI_MODEL", "clip") or "clip").strip().lower(),
        "clip_model_name": str(getattr(config, "CLIP_MODEL_NAME", "ViT-H-14") or "ViT-H-14").strip(),
        "clip_pretrained": str(getattr(config, "CLIP_PRETRAINED", "laion2b_s32b_b79k") or "laion2b_s32b_b79k").strip(),
        "precision": str(getattr(config, "SEARCH_GPU_PRECISION", "fp32") or "fp32").strip().lower(),
    }


REMOTE_JSON_BATCH_MAX_BYTES = max(
    4 * 1024 * 1024,
    int(os.environ.get("AISMART_REMOTE_JSON_BATCH_BYTES", str(24 * 1024 * 1024))),
)


def remote_generate_thumbnails(
    items: list[dict],
    *,
    short_edge: int,
    quality: int,
    avif_effort: int | None = None,
    avif_speed: int | None = None,
) -> list[dict]:
    """Send raw media items to a remote Worker to generate AVIF/WebP thumbnails + orig dimensions."""
    if not items:
        return []
    workload = "video_thumbnail" if any(str(i.get("file_type", "")).lower() == "video" for i in items) else "thumbnail"
    resolved_speed = (
        max(0, min(10, int(avif_speed)))
        if avif_speed is not None
        else int(get_compute_policy().get("avif_speed", 8))
    )
    base_payload = {
        "items": [
            {
                "content_b64": base64.b64encode(item["bytes"]).decode("ascii"),
                "extension": str(item.get("extension") or ".jpg"),
                "file_type": str(item.get("file_type") or "image"),
            }
            for item in items
        ],
        "short_edge": int(short_edge),
        "quality": int(quality),
        "avif_effort": avif_effort,
    }

    def _send(target: dict) -> dict:
        body = dict(base_payload)
        summary = target.get("summary") or {}
        plan = target.get("exec_plan") or {}
        if summary.get("avif_speed_control"):
            body["avif_speed"] = resolved_speed
        if summary.get("media_workers_control") and plan.get("cpu_threads"):
            body["media_workers"] = int(plan["cpu_threads"])
        return _post_json(target, "/v2/media/thumbnail", body)

    resp = _call_with_failover(workload, _send)
    out_items = resp.get("items")
    if not isinstance(out_items, list) or len(out_items) != len(items):
        raise RemoteComputeUnavailable("remote thumbnail batch returned incomplete results")
    decoded = []
    for row in out_items:
        b64 = row.get("thumb_b64") or ""
        tbytes = base64.b64decode(b64) if b64 else b""
        decoded.append({
            "success": bool(row.get("success")) and len(tbytes) > 0,
            "thumb_bytes": tbytes,
            "mime": str(row.get("mime") or ""),
            "orig_width": int(row.get("orig_width") or 0),
            "orig_height": int(row.get("orig_height") or 0),
            "error_code": str(row.get("error_code") or ""),
        })
    return decoded


def remote_generate_video_thumbnail_file(
    video_path: str,
    *,
    extension: str,
    short_edge: int,
    quality: int,
    avif_speed: int | None = None,
) -> dict:
    """Stream a raw video file of any size to a Worker's /v2/media/video-thumbnail without RAM buffering."""
    path_obj = Path(video_path)
    if not path_obj.is_file():
        return {
            "success": False, "thumb_bytes": b"", "mime": "",
            "orig_width": 0, "orig_height": 0, "error_code": "source_file_unreadable",
        }
    file_size = path_obj.stat().st_size
    if file_size <= 0:
        return {
            "success": False, "thumb_bytes": b"", "mime": "",
            "orig_width": 0, "orig_height": 0, "error_code": "empty_video_file",
        }
    resolved_speed = (
        max(0, min(10, int(avif_speed)))
        if avif_speed is not None
        else int(get_compute_policy().get("avif_speed", 8))
    )
    ext = str(extension or path_obj.suffix or ".mp4").lower()
    policy = get_compute_policy()
    req_timeout = max(300, int(policy.get("request_timeout_sec", 120)))

    def _file_chunks():
        with open(path_obj, "rb") as fh:
            while True:
                chunk = fh.read(256 * 1024)
                if not chunk:
                    break
                yield chunk

    def _send(target: dict) -> dict:
        if not (target.get("summary") or {}).get("video_thumbnail_stream"):
            # Legacy worker fallback only for small videos that fit safely inside JSON body limit.
            if file_size > 120 * 1024 * 1024:
                raise RemotePayloadRejected(413, "video exceeds legacy JSON thumbnail limit; upgrade worker")
            raw = path_obj.read_bytes()
            items = remote_generate_thumbnails(
                [{"bytes": raw, "extension": ext, "file_type": "video"}],
                short_edge=short_edge,
                quality=quality,
                avif_speed=resolved_speed,
            )
            item = items[0]
            return {
                "success": item["success"],
                "thumb_b64": base64.b64encode(item["thumb_bytes"]).decode("ascii") if item["thumb_bytes"] else "",
                "mime": item["mime"],
                "orig_width": item["orig_width"],
                "orig_height": item["orig_height"],
                "error_code": item["error_code"],
            }
        client = _get_httpx_client(target.get("ca_ref"))
        if client is None:
            raise RuntimeError("httpx is required for streaming video thumbnail upload")
        headers = {
            "Authorization": f"Bearer {target['token']}",
            "Content-Type": "application/octet-stream",
            "Content-Length": str(file_size),
            "X-Video-Extension": ext,
            "X-Thumb-Short-Edge": str(int(short_edge)),
            "X-Thumb-Quality": str(int(quality)),
            "X-Thumb-Avif-Speed": str(resolved_speed),
        }
        resp = client.post(
            target["endpoint"] + "/v2/media/video-thumbnail",
            content=_file_chunks(),
            headers=headers,
            timeout=req_timeout,
        )
        if resp.status_code in (413, 422):
            detail = (resp.text or "")[:300]
            raise RemotePayloadRejected(resp.status_code, f"worker rejected video thumbnail (HTTP {resp.status_code}): {detail}")
        if resp.status_code >= 400:
            detail = (resp.text or "")[:300]
            raise RuntimeError(f"worker {target['node_id']} returned HTTP {resp.status_code}: {detail}")
        return resp.json() if resp.content else {}

    try:
        row = _call_with_failover("video_thumbnail", _send)
    except RemotePayloadRejected as exc:
        logger.warning("远程视频缩略图拒绝大文件 (%s): %s", path_obj.name, exc)
        return {
            "success": False, "thumb_bytes": b"", "mime": "",
            "orig_width": 0, "orig_height": 0, "error_code": "video_too_large_for_remote_worker",
        }
    b64 = row.get("thumb_b64") or ""
    tbytes = base64.b64decode(b64) if b64 else b""
    return {
        "success": bool(row.get("success")) and len(tbytes) > 0,
        "thumb_bytes": tbytes,
        "mime": str(row.get("mime") or ""),
        "orig_width": int(row.get("orig_width") or 0),
        "orig_height": int(row.get("orig_height") or 0),
        "error_code": str(row.get("error_code") or ""),
    }


def remote_extract_colors(items: list[dict], *, n_colors: int = 10) -> list[dict]:
    """Send image/thumbnail bytes to a remote Worker for dominant color extraction."""
    if not items:
        return []
    payload = {
        "items": [
            {
                "content_b64": base64.b64encode(item["bytes"]).decode("ascii"),
                "extension": str(item.get("extension") or ".jpg"),
                "file_type": "image",
                "thumbnail": bool(item.get("thumbnail", False)),
            }
            for item in items
        ],
        "n_colors": int(n_colors),
    }
    def _send_color(target: dict) -> dict:
        body = dict(payload)
        summary = target.get("summary") or {}
        plan = target.get("exec_plan") or {}
        if summary.get("media_workers_control") and plan.get("cpu_threads"):
            body["media_workers"] = int(plan["cpu_threads"])
        return _post_json(target, "/v2/media/color", body)

    try:
        resp = _call_with_failover("color", _send_color)
    except RemotePayloadRejected:
        if len(items) > 1:
            mid = len(items) // 2
            return (
                remote_extract_colors(items[:mid], n_colors=n_colors)
                + remote_extract_colors(items[mid:], n_colors=n_colors)
            )
        return [{"success": False, "colors_json": "", "error_code": "payload_too_large_for_remote_worker"}]
    out_items = resp.get("items")
    if not isinstance(out_items, list) or len(out_items) != len(items):
        raise RemoteComputeUnavailable("remote color batch returned incomplete results")
    return out_items


def remote_process_light_media(
    items: list[dict],
    workloads: list[str],
    *,
    short_edge: int,
    quality: int,
    avif_effort: int | None = None,
    avif_speed: int | None = None,
    n_colors: int = 10,
) -> list[dict]:
    """Read-once fanout: compute thumbnail and/or dominant colors in one LAN roundtrip."""
    if not items:
        return []
    primary = "thumbnail" if "thumbnail" in workloads else workloads[0]
    resolved_speed = (
        max(0, min(10, int(avif_speed)))
        if avif_speed is not None
        else int(get_compute_policy().get("avif_speed", 8))
    )
    base_payload = {
        "workloads": list(dict.fromkeys(workloads)),
        "items": [
            {
                "content_b64": base64.b64encode(item["bytes"]).decode("ascii"),
                "extension": str(item.get("extension") or ".jpg"),
                "file_type": str(item.get("file_type") or "image"),
                "thumbnail": bool(item.get("thumbnail", False)),
            }
            for item in items
        ],
        "short_edge": int(short_edge),
        "quality": int(quality),
        "avif_effort": avif_effort,
        "n_colors": int(n_colors),
    }

    def _send(target: dict) -> dict:
        body = dict(base_payload)
        summary = target.get("summary") or {}
        plan = target.get("exec_plan") or {}
        if summary.get("avif_speed_control"):
            body["avif_speed"] = resolved_speed
        if summary.get("media_workers_control") and plan.get("cpu_threads"):
            body["media_workers"] = int(plan["cpu_threads"])
        return _post_json(target, "/v2/media/process", body)

    resp = _call_with_failover(primary, _send)
    out_items = resp.get("items")
    if not isinstance(out_items, list) or len(out_items) != len(items):
        raise RemoteComputeUnavailable("remote light media batch returned incomplete results")
    return out_items


def remote_infer_ai(
    payloads: list[bytes],
    workloads: list[str],
    *,
    model_spec: dict | None = None,
    extensions: list[str] | None = None,
) -> list[dict]:
    """Run model-aligned AI workloads (search/wd/ram/scene/face) on a remote Worker (GPU or CPU)."""
    if not payloads:
        return []
    wanted = list(dict.fromkeys(workloads))
    # Pre-filter oversized single files (>256 MiB, e.g. giant layered .psd) before Base64/JSON
    # encoding so they never trigger HTTP 413 + recursive batch bisection + multi-GB RAM spikes.
    max_single_bytes = max(
        8 * 1024 * 1024,
        int(os.environ.get("AISMART_MEDIA_MAX_INPUT_BYTES", str(256 * 1024 * 1024))),
    )
    oversized = [idx for idx, raw in enumerate(payloads) if len(raw) > max_single_bytes]
    if oversized:
        oversized_set = set(oversized)
        results: list[dict] = [
            {w: {"error_code": "payload_too_large_for_remote_worker"} for w in wanted}
            if idx in oversized_set
            else {}
            for idx in range(len(payloads))
        ]
        keep_indices = [idx for idx in range(len(payloads)) if idx not in oversized_set]
        if keep_indices:
            sub_payloads = [payloads[idx] for idx in keep_indices]
            sub_exts = (
                [extensions[idx] for idx in keep_indices]
                if extensions and len(extensions) >= len(payloads)
                else None
            )
            sub_out = remote_infer_ai(sub_payloads, wanted, model_spec=model_spec, extensions=sub_exts)
            for idx, item in zip(keep_indices, sub_out):
                results[idx] = item
        return results
    spec = model_spec if model_spec is not None else (current_search_model_spec() if "search" in wanted else None)
    body = {
        "workloads": wanted,
        "items": [
            {
                "content_b64": base64.b64encode(raw).decode("ascii"),
                "extension": (extensions[idx] if extensions and idx < len(extensions) else ".jpg"),
                "file_type": "image",
            }
            for idx, raw in enumerate(payloads)
        ],
        "model_spec": spec,
    }
    primary = wanted[0]

    def _send_ai(target: dict) -> dict:
        req_body = dict(body)
        summary = target.get("summary") or {}
        plan = target.get("exec_plan") or {}
        if summary.get("device_control"):
            dev = str(plan.get("device") or "auto")
            if dev and dev != "auto":
                req_body["device"] = dev
            if plan.get("node_gpu_ids") is not None:
                req_body["gpu_ids"] = list(plan["node_gpu_ids"])
            if plan.get("cpu_threads"):
                req_body["cpu_threads"] = int(plan["cpu_threads"])
        return _post_json(target, "/v2/ai/infer", req_body, timeout=300)

    try:
        resp = _call_with_failover(primary, _send_ai)
    except RemotePayloadRejected:
        if len(payloads) > 1:
            mid = len(payloads) // 2
            ext_left = extensions[:mid] if extensions else None
            ext_right = extensions[mid:] if extensions else None
            return (
                remote_infer_ai(payloads[:mid], wanted, model_spec=spec, extensions=ext_left)
                + remote_infer_ai(payloads[mid:], wanted, model_spec=spec, extensions=ext_right)
            )
        return [{w: {"error_code": "payload_too_large_for_remote_worker"} for w in wanted}]
    out_items = resp.get("items")
    if not isinstance(out_items, list) or len(out_items) != len(payloads):
        raise RemoteComputeUnavailable("remote AI infer batch returned incomplete results")
    return out_items


def remote_index_video(video_path: str, *, model_spec: dict | None = None) -> dict:
    """Stream a video file of any size to a remote Worker for frame extraction + aligned feature encoding."""
    path_obj = Path(video_path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"video file not found: {video_path}")
    file_size = path_obj.stat().st_size
    if file_size <= 0:
        raise ValueError("视频文件为空（0 字节）")
    ext = path_obj.suffix.lower() or ".mp4"
    spec = model_spec if model_spec is not None else current_search_model_spec()
    spec_header = json.dumps(spec, separators=(",", ":"))
    policy = get_compute_policy()
    size_timeout = int(file_size // (2 * 1024 * 1024)) + 300
    req_timeout = max(600, int(policy.get("request_timeout_sec", 120)), size_timeout)

    def _file_chunks():
        with open(path_obj, "rb") as fh:
            while True:
                chunk = fh.read(256 * 1024)
                if not chunk:
                    break
                yield chunk

    def _send(target: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {target['token']}",
            "Content-Type": "application/octet-stream",
            "Content-Length": str(file_size),
            "X-Video-Extension": ext,
            "X-Model-Spec": spec_header,
        }
        plan = target.get("exec_plan") or {}
        if (target.get("summary") or {}).get("device_control"):
            dev = str(plan.get("device") or "auto")
            if dev and dev != "auto":
                headers["X-Compute-Device"] = dev
            if plan.get("node_gpu_ids") is not None:
                gids = list(plan["node_gpu_ids"])
                headers["X-Compute-Gpu-Ids"] = ",".join(str(g) for g in gids) if gids else "none"
        client = _get_httpx_client(target.get("ca_ref"))
        if client is not None:
            resp = client.post(
                target["endpoint"] + "/v2/media/video-index",
                content=_file_chunks(),
                headers=headers,
                timeout=req_timeout,
            )
            if resp.status_code in (413, 422):
                detail = (resp.text or "")[:300]
                raise RemotePayloadRejected(resp.status_code, f"worker rejected video-index (HTTP {resp.status_code}): {detail}")
            if resp.status_code >= 400:
                detail = (resp.text or "")[:300]
                raise RuntimeError(f"worker video-index HTTP {resp.status_code}: {detail}")
            return resp.json() if resp.content else {}

        data = path_obj.read_bytes()
        req = urllib.request.Request(
            target["endpoint"] + "/v2/media/video-index",
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=req_timeout, context=_tls_context(target.get("ca_ref"))) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in (413, 422):
                raise RemotePayloadRejected(exc.code, f"worker rejected video-index (HTTP {exc.code}): {detail}") from exc
            raise RuntimeError(f"worker video-index HTTP {exc.code}: {detail}") from exc

    large_pref_node = (os.environ.get("AISMART_LARGE_VIDEO_PREFERRED_NODE") or "").strip()
    large_min_bytes = max(1, int(os.environ.get("AISMART_LARGE_VIDEO_MIN_MB", "64"))) * 1024 * 1024
    if large_pref_node and file_size >= large_min_bytes:
        candidates = _select_ordered_targets("video_search")
        if candidates:
            ordered = sorted(
                candidates,
                key=lambda item: (0 if item.get("node_id") == large_pref_node else 1),
            )
            last_err = None
            for cand in ordered[:3]:
                nid = cand["node_id"]
                with _sched_lock:
                    _node_inflight[nid] = _node_inflight.get(nid, 0) + 1
                try:
                    return _send(cand)
                except RemotePayloadRejected:
                    raise
                except Exception as exc:
                    last_err = exc
                    logger.warning("remote compute video_search failed on %s: %s", nid, exc)
                finally:
                    with _sched_lock:
                        rem = _node_inflight.get(nid, 1) - 1
                        if rem <= 0:
                            _node_inflight.pop(nid, None)
                        else:
                            _node_inflight[nid] = rem
            raise RemoteComputeUnavailable(
                f"Remote compute 'video_search' failed across available workers: {last_err}"
            ) from last_err

    return _call_with_failover("video_search", _send)


REMOTE_CLUSTER_MAX_UPLOAD_BYTES = max(
    1024 * 1024,
    int(os.environ.get("AISMART_WORKER_MAX_ARTIFACT_BYTES", str(24 * 1024 * 1024 * 1024))),
)


async def remote_transcode_video_stream(
    input_path: str,
    extension: str,
    *,
    chunk_size: int = 65536,
) -> AsyncGenerator[bytes, None]:
    """Stream video file to a remote Worker for FFmpeg/NVENC transcode and yield fMP4 chunks."""
    path_obj = Path(input_path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"video file not found: {input_path}")
    policy = get_compute_policy()
    prefer_nvenc = "1" if policy.get("prefer_nvenc", True) else "0"
    candidates = await asyncio.to_thread(_select_ordered_targets, "video_transcode")
    if not candidates:
        raise RemoteComputeUnavailable("No healthy remote compute worker supports 'video_transcode'")

    import httpx

    async def _file_chunks():
        with path_obj.open("rb") as handle:
            while True:
                data = await asyncio.to_thread(handle.read, 262144)
                if not data:
                    break
                yield data

    timeout = httpx.Timeout(connect=15.0, write=300.0, read=300.0, pool=15.0)
    last_error: Exception | None = None

    for target in candidates:
        nid = str(target["node_id"])
        plan = target.get("exec_plan") or {}
        verify_opt: bool | ssl.SSLContext = True
        ca_ref = target.get("ca_ref")
        if ca_ref:
            verify_opt = _tls_context(ca_ref)

        headers = {
            "Authorization": f"Bearer {target['token']}",
            "Content-Type": "application/octet-stream",
            "X-Video-Extension": extension or path_obj.suffix.lower() or ".mkv",
            "X-Prefer-Nvenc": prefer_nvenc,
        }
        if plan.get("device") == "cpu" or (plan.get("node_gpu_ids") is not None and not plan.get("effective_gpu_ids")):
            headers["X-Force-Cpu"] = "1"
        elif plan.get("effective_gpu_ids"):
            eff_gpus = [int(g) for g in plan["effective_gpu_ids"]]
            with _sched_lock:
                cur = _nvenc_gpu_cursors.get(nid, 0)
                _nvenc_gpu_cursors[nid] = (cur + 1) % len(eff_gpus)
            headers["X-Nvenc-Gpu-Id"] = str(eff_gpus[cur % len(eff_gpus)])
        if plan.get("cpu_threads"):
            headers["X-Cpu-Threads"] = str(int(plan["cpu_threads"]))

        emitted = False
        with _sched_lock:
            _node_inflight[nid] = _node_inflight.get(nid, 0) + 1
        try:
            async with httpx.AsyncClient(verify=verify_opt, timeout=timeout, follow_redirects=False) as client:
                async with client.stream(
                    "POST",
                    target["endpoint"] + "/v2/media/video-transcode",
                    headers=headers,
                    content=_file_chunks(),
                ) as response:
                    if response.status_code != 200:
                        err_body = (await response.aread()).decode("utf-8", errors="replace")[:200]
                        raise RuntimeError(
                            f"remote video transcode failed on {nid} (HTTP {response.status_code}): {err_body}"
                        )
                    async for chunk in response.aiter_bytes(chunk_size=chunk_size):
                        if chunk:
                            emitted = True
                            yield chunk
            return
        except (GeneratorExit, asyncio.CancelledError):
            raise
        except Exception as exc:
            last_error = exc
            with _probe_lock:
                _probe_cache.pop(target["endpoint"], None)
                _failed_probe_cache[target["endpoint"]] = (time.monotonic(), f"{type(exc).__name__}: {exc}")
            if emitted:
                raise RemoteComputeUnavailable(
                    f"remote video transcode stream interrupted on {nid}: {exc}"
                ) from exc
            logger.warning("remote video transcode failed on %s, trying next candidate: %s", nid, exc)
        finally:
            with _sched_lock:
                rem = _node_inflight.get(nid, 1) - 1
                if rem <= 0:
                    _node_inflight.pop(nid, None)
                else:
                    _node_inflight[nid] = rem

    raise RemoteComputeUnavailable(
        f"remote video transcode failed across available workers: {last_error}"
    ) from last_error


def remote_cluster_embeddings(
    embeddings,
    *,
    thresh: float = 0.55,
    min_samples: int = 1,
    top_k: int = 32,
    embeddings_path: str | Path | None = None,
):
    """Run face clustering on a remote Worker via /v1/jobs and return integer labels array."""
    import hashlib
    import tempfile
    import numpy as np
    from services import face_worker_client as fwc

    reuse_path: Path | None = None
    if embeddings_path is not None:
        cand = Path(embeddings_path)
        if (
            cand.is_file()
            and getattr(embeddings, "ndim", 0) == 2
            and getattr(embeddings, "shape", (0,))[0] >= 1
            and getattr(embeddings, "dtype", None) == np.float32
            and bool(getattr(embeddings, "flags", None) and embeddings.flags["C_CONTIGUOUS"])
        ):
            if cand.stat().st_size > REMOTE_CLUSTER_MAX_UPLOAD_BYTES:
                raise RemotePayloadRejected(413, "cluster embeddings artifact exceeds maximum allowed size (24 GiB)")
            reuse_path = cand
            arr = None
            count, dim = int(embeddings.shape[0]), int(embeddings.shape[1])

    if reuse_path is None:
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValueError("embeddings must be a non-empty 2D float32 array")
        if int(arr.nbytes) > REMOTE_CLUSTER_MAX_UPLOAD_BYTES:
            raise RemotePayloadRejected(413, "cluster embeddings exceed maximum allowed size (24 GiB)")
        count, dim = int(arr.shape[0]), int(arr.shape[1])

    precomputed_hash = fwc._sha256(reuse_path) if reuse_path is not None else None

    def _cleanup_job_best_effort(ep: str, token: str, job_id: str | None, ca_ref: str | None = None) -> None:
        if not job_id:
            return
        try:
            fwc._request(f"{ep}/v1/jobs/{job_id}", token, method="DELETE", timeout=15, ca_ref=ca_ref)
        except Exception as exc:
            logger.debug("best-effort remote cluster job cleanup skipped (%s): %s", job_id, exc)

    def _run_on_target(target: dict):
        hs_caps = (target.get("handshake") or {}).get("capabilities") or {}
        plan_cfg = target.get("exec_plan") or {}
        faiss_gpus = [int(g) for g in (hs_caps.get("faiss_gpu_ids") or [])]
        if plan_cfg.get("device") == "cpu":
            gpu_ids = []
        elif plan_cfg.get("effective_gpu_ids"):
            allowed_set = set(int(g) for g in plan_cfg["effective_gpu_ids"])
            gpu_ids = [g for g in faiss_gpus if g in allowed_set]
        else:
            gpu_ids = faiss_gpus
        if len(gpu_ids) > 1 and count >= 2000:
            # Each FAISS-GPU shard holds a full FP16 IVF index (~count*dim*2 bytes + workspace/display reserve).
            # On heterogeneous nodes (e.g. 8G display GPU + 16G compute GPU), prefer GPUs with ample total VRAM.
            needed_mb = (count * dim * 2) // (1024 * 1024) + 4096
            mem_by_id: dict[int, int] = {}
            for ginfo in (hs_caps.get("gpus") or []):
                if isinstance(ginfo, dict) and "id" in ginfo:
                    mb = int(
                        ginfo.get("total_memory_mb")
                        or ginfo.get("memory_total_mb")
                        or ginfo.get("memory_mb")
                        or 0
                    )
                    if mb > 0:
                        mem_by_id[int(ginfo["id"])] = mb
            ample = [g for g in gpu_ids if mem_by_id.get(g, 0) >= needed_mb]
            if ample:
                gpu_ids = ample
        if gpu_ids and count >= 2000:
            engine = "faiss_gpu"
            backend = "faiss-gpu"
        elif hs_caps.get("faiss_cpu_smoke") and count >= 2000:
            engine = "faiss_cpu"
            backend = "faiss-cpu"
        else:
            engine = "cpu_small"
            backend = "cpu-small"

        with tempfile.TemporaryDirectory(prefix="aismart_rcluster_") as tmpdir:
            run_dir = Path(tmpdir)
            if reuse_path is not None:
                emb_path = reuse_path
                input_hash = str(precomputed_hash)
            else:
                emb_path = run_dir / "embeddings.npy"
                np.save(emb_path, arr)
                if emb_path.stat().st_size > REMOTE_CLUSTER_MAX_UPLOAD_BYTES:
                    raise RemotePayloadRejected(413, "cluster embeddings artifact exceeds maximum allowed size (24 GiB)")
                input_hash = fwc._sha256(emb_path)
            manifest = {
                "count": count,
                "dimension": dim,
                "input_hash": input_hash,
                "engine": engine,
            }
            (run_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            selected_gpus = gpu_ids if engine == "faiss_gpu" else []
            params = {
                "threshold": float(thresh),
                "min_samples": int(min_samples),
                "top_k": int(top_k),
            }
            ep = fwc.validate_endpoint(target["endpoint"], allow_lan_http=bool(target.get("allow_lan_http", False)))
            token = target["token"]
            ca_ref = target.get("ca_ref")
            idemp = hashlib.sha256(json.dumps({
                "input_hash": input_hash, "backend": backend,
                "gpu_ids": list(selected_gpus), "parameters": params,
            }, sort_keys=True).encode("utf-8")).hexdigest()
            job_id: str | None = None
            try:
                created = fwc._request(ep + "/v1/jobs", token, method="POST", payload={
                    "idempotency_key": idemp, "input_hash": input_hash,
                    "count": count, "dimension": dim, "engine": engine,
                    "gpu_ids": list(selected_gpus), "parameters": params,
                }, ca_ref=ca_ref)
                job_id = str(created["job_id"])
                lease_token = created["lease_token"]
                generation = int(created["generation"])
                if created["state"] not in {"running", "succeeded"}:
                    fwc._upload(ep, token, job_id, lease_token, generation, emb_path, "embeddings.npy", ca_ref=ca_ref)
                    fwc._upload(ep, token, job_id, lease_token, generation, run_dir / "manifest.json", "manifest.json", ca_ref=ca_ref)
                    fwc._request(f"{ep}/v1/jobs/{job_id}/start", token, method="POST", payload={
                        "lease_token": lease_token, "generation": generation,
                    }, ca_ref=ca_ref)
                timeout_sec = max(1800, int(os.environ.get("AISMART_FACE_CLUSTER_WORKER_TIMEOUT", "86400")))
                deadline = time.time() + timeout_sec
                last_renew = time.time()
                transient_poll_errors = 0
                while time.time() < deadline:
                    try:
                        st = fwc._request(f"{ep}/v1/jobs/{job_id}", token, timeout=60, ca_ref=ca_ref)
                        transient_poll_errors = 0
                    except Exception as poll_exc:
                        transient_poll_errors += 1
                        if transient_poll_errors >= 12 or time.time() >= deadline:
                            raise
                        logger.warning(
                            "transient poll error (%d/12) on cluster job %s: %s",
                            transient_poll_errors, job_id, poll_exc,
                        )
                        time.sleep(min(2.0 * transient_poll_errors, 15.0))
                        continue
                    if st["state"] == "succeeded":
                        labels_path = run_dir / "labels.npy"
                        fwc._download(ep, token, job_id, "labels.npy", labels_path, ca_ref=ca_ref)
                        return np.load(labels_path)
                    if st["state"] in {"failed", "cancelled"}:
                        raise RuntimeError(f"worker cluster job {st['state']}: {st.get('error') or st.get('exit_code')}")
                    if (time.time() - last_renew) >= 60.0:
                        try:
                            fwc._request(f"{ep}/v1/jobs/{job_id}/lease/renew", token, method="POST", payload={
                                "lease_token": lease_token, "generation": generation,
                            }, timeout=60, ca_ref=ca_ref)
                            last_renew = time.time()
                        except Exception as renew_exc:
                            logger.warning("transient lease renew error on cluster job %s: %s", job_id, renew_exc)
                    time.sleep(1.0)
                raise TimeoutError("remote cluster job timed out")
            finally:
                _cleanup_job_best_effort(ep, token, job_id, ca_ref=ca_ref)

    preferred_node = (os.environ.get("AISMART_FACE_CLUSTER_PREFERRED_NODE") or "").strip()
    if preferred_node:
        candidates = _select_ordered_targets("face_cluster")
        if candidates:
            ordered = sorted(candidates, key=lambda item: (0 if item.get("node_id") == preferred_node else 1))
            last_err = None
            for cand in ordered[:3]:
                try:
                    return _run_on_target(cand)
                except RemotePayloadRejected:
                    raise
                except Exception as exc:
                    last_err = exc
                    logger.warning("remote compute face_cluster failed on %s: %s", cand.get("node_id"), exc)
            raise RemoteComputeUnavailable(
                f"Remote compute 'face_cluster' failed across available workers: {last_err}"
            ) from last_err
    return _call_with_failover("face_cluster", _run_on_target)
