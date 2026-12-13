# PURPOSE: Authenticated universal NVIDIA face-inference and resumable clustering worker data plane.
# WHEN: Run in the gallery-worker container on a local or remote compute node.
# MAINTAIN: Keep artifacts allowlisted and the protocol backward compatible within major version 1.
# DO NOT: Accept source paths, Gallery databases, arbitrary commands, or unauthenticated jobs.
from __future__ import annotations

import asyncio
import hashlib
import hmac
import base64
import json
import logging
import math
import os
import secrets

# Align PyTorch / ONNX Runtime CUDA device IDs with nvidia-smi PCI bus order
# BEFORE any torch/onnxruntime/faiss import on multi-GPU servers.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
import signal
import subprocess
import sys
import tempfile
import threading
import time
import shutil
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool


logger = logging.getLogger(__name__)


PROTOCOL_VERSION = "1.2"
WORKER_TIMING_SCHEMA = "worker_timing.v1"
ARTIFACT_SCHEMA = 1
CAPABILITY_SCHEMA = 3
UPLOAD_ARTIFACTS = {"embeddings.npy", "manifest.json"}
RESULT_ARTIFACTS = {"labels.npy", "summary.json"}
TERMINAL_STATES = {"succeeded", "failed", "cancelled"}
DATA_ROOT = Path(os.environ.get("AISMART_WORKER_DATA_DIR", "/data/jobs")).resolve()
FACE_MODEL_ROOT = Path(os.environ.get("AISMART_FACE_MODEL_ROOT", "/data/models")).resolve()
FACE_MAX_INPUT_BYTES = max(1024 * 1024, int(os.environ.get("AISMART_FACE_MAX_INPUT_BYTES", str(256 * 1024 * 1024))))
ARTIFACT_MAX_BYTES = max(
    1024 * 1024,
    int(os.environ.get("AISMART_WORKER_MAX_ARTIFACT_BYTES", str(24 * 1024 * 1024 * 1024))),
)
JOB_RETENTION_SECONDS = max(
    60.0,
    float(os.environ.get("AISMART_WORKER_JOB_RETENTION_SECONDS", "7200")),
)
CLUSTER_CAPABILITY_TTL_SECONDS = max(
    0.0,
    float(os.environ.get("AISMART_WORKER_CLUSTER_CACHE_TTL", "300.0")),
)
READINESS_CACHE_TTL_SECONDS = max(
    0.0,
    float(os.environ.get("AISMART_WORKER_READINESS_CACHE_TTL", "5.0")),
)


def _worker_token():
    direct = os.environ.get("AISMART_WORKER_TOKEN", "")
    token_file = os.environ.get("AISMART_WORKER_TOKEN_FILE", "")
    if direct:
        return direct
    if token_file:
        return Path(token_file).read_text(encoding="utf-8").strip()
    return ""


TOKEN = _worker_token()
WORKER_RELEASE = os.environ.get("AISMART_WORKER_RELEASE", "")
WORKER_IMAGE_DIGEST = os.environ.get("AISMART_WORKER_IMAGE_DIGEST", "")
WORKER_MODEL_VERSION = os.environ.get("AISMART_WORKER_MODEL_VERSION", "unknown")
MAX_CONCURRENT = max(1, int(os.environ.get("AISMART_WORKER_MAX_CONCURRENT", "1")))
LEASE_SECONDS = max(30, int(os.environ.get("AISMART_WORKER_LEASE_SECONDS", "300")))
WORKER_SCRIPT = Path(__file__).resolve().parent / "scripts" / "face_cluster_p100_worker.py"
_lock = threading.RLock()
_processes: dict[str, subprocess.Popen] = {}
_face_models = {}
_face_model_locks = {}
_face_runtime_lock = threading.RLock()
_face_slots = None
_face_gpu_cursor = 0
_face_semantic_cache = None
_multi_runtime_instance = None
_multi_runtime_lock = threading.Lock()
_multi_capability_lock = threading.RLock()
_multi_capability_cache = None
_gpu_inventory_lock = threading.Lock()
_gpu_inventory_cache = None
_multi_slots = None
_readiness_lock = threading.RLock()
_readiness_cache = None
_cluster_capability_lock = threading.RLock()
_cluster_capability_cache = None
_upload_locks: dict[tuple[int, str], asyncio.Lock] = {}

MEDIA_WORKLOADS = {"face", "search", "video_search", "wd", "ram", "scene"}
IMAGE_MEDIA_WORKLOADS = {"face", "search", "wd", "ram", "scene"}
MODEL_MEDIA_WORKLOADS = ("search", "video_search", "wd", "ram", "scene")
MEDIA_MAX_INPUT_BYTES = max(
    1024 * 1024,
    int(os.environ.get("AISMART_MEDIA_MAX_INPUT_BYTES", str(256 * 1024 * 1024))),
)


def _bounded_media_max_concurrent(value) -> int:
    return max(1, min(3, int(value)))


MEDIA_MAX_CONCURRENT = _bounded_media_max_concurrent(
    os.environ.get("AISMART_MEDIA_MAX_CONCURRENT", "1")
)


class JobCreate(BaseModel):
    idempotency_key: str = Field(pattern=r"^[A-Za-z0-9_.-]{8,128}$")
    input_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    count: int = Field(gt=0)
    dimension: int = Field(gt=0, le=4096)
    engine: str = Field(pattern=r"^(cpu_small|faiss_cpu|faiss_gpu)$")
    gpu_ids: list[int] = Field(default_factory=list)
    parameters: dict = Field(default_factory=dict)


class LeaseRequest(BaseModel):
    lease_token: str
    generation: int = Field(gt=0)


class MediaItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content_type: str = Field(pattern=r"^image/(jpeg|png|webp)$")
    content_b64: str = Field(min_length=4)


class MediaInferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(pattern=r"^(image|video_frames)$")
    workloads: list[str] = Field(min_length=1, max_length=6)
    items: list[MediaItem] = Field(min_length=1, max_length=64)
    gpu_id: int | None = Field(default=None, ge=0)
    require_complete_timings: bool = False


class MediaReleaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workload: str = Field(pattern=r"^wd$")
    gpu_id: int = Field(ge=0)


app = FastAPI(title="Gallery Worker", version=PROTOCOL_VERSION)


@app.on_event("startup")
async def _expand_worker_threadpool() -> None:
    """Scale AnyIO's run_in_threadpool capacity for multi-GPU (e.g. 10x T10) & high-core workers."""
    try:
        import anyio
        limiter = anyio.to_thread.current_default_thread_limiter()
        cpus = int(os.cpu_count() or 8)
        raw_cap = (os.environ.get("AISMART_WORKER_THREADPOOL_TOKENS") or "").strip()
        if raw_cap.isdigit():
            desired = max(40, min(512, int(raw_cap)))
        else:
            desired = max(64, min(256, cpus * 2))
        if int(getattr(limiter, "total_tokens", 40)) < desired:
            limiter.total_tokens = desired
            logger.info("Worker threadpool capacity expanded to %d tokens", desired)
    except Exception as exc:
        logger.debug("Worker threadpool scaling skipped: %s", exc)

    # Pre-warm multi-GPU handshake capabilities in the background so first /v1/handshake responds in <5ms.
    if os.environ.get("AISMART_WORKER_PREWARM_CAPS", "1").strip().lower() not in {"0", "false", "no", "off"}:
        def _bg_prewarm() -> None:
            try:
                from services.worker_cpu_media import warm_cpu_process_pool
                warm_cpu_process_pool()
            except Exception as exc:
                logger.debug("Worker CPU process pool prewarm skipped: %s", exc)
            try:
                _capabilities()
            except Exception as exc:
                logger.debug("Worker background capability prewarm skipped: %s", exc)

        threading.Thread(target=_bg_prewarm, name="worker-cap-prewarm", daemon=True).start()


def _auth(authorization: str | None):
    if not TOKEN or not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "worker token required")
    if not hmac.compare_digest(authorization[7:], TOKEN):
        raise HTTPException(401, "invalid worker token")


def _job_dir(job_id: str) -> Path:
    if not job_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for ch in job_id):
        raise HTTPException(400, "invalid job id")
    candidate = (DATA_ROOT / job_id).resolve()
    try:
        candidate.relative_to(DATA_ROOT)
    except ValueError as exc:
        raise HTTPException(400, "invalid job path") from exc
    return candidate


def _state_path(job_id: str) -> Path:
    return _job_dir(job_id) / "job.json"


def _read_state(job_id: str) -> dict:
    path = _state_path(job_id)
    if not path.is_file():
        raise HTTPException(404, "job not found")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_state(job_id: str, state: dict):
    path = _state_path(job_id)
    state["updated_at"] = time.time()
    partial = Path(str(path) + ".partial")
    partial.write_text(json.dumps(state, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(partial, path)


def _recover_state(job_id: str, state: dict):
    """Fence an orphaned process or expired lease while preserving resumable artifacts."""
    orphaned = state.get("state") == "running" and job_id not in _processes and not _pid_alive(state.get("pid"))
    expired = (
        state.get("state") not in TERMINAL_STATES | {"running"}
        and float(state.get("lease_expires_at", 0)) < time.time()
    )
    if orphaned:
        try:
            if _publish_result(job_id, state, int(state.get("attempt", 0)), int(state.get("generation", 0))):
                return state
        except Exception as exc:
            state["publish_error"] = f"{type(exc).__name__}: {exc}"
    if orphaned or expired:
        state.update({
            "state": "ready" if (_job_dir(job_id) / "embeddings.npy").is_file() else "uploading",
            "generation": int(state.get("generation", 0)) + 1,
            "lease_token": secrets.token_urlsafe(32),
            "lease_expires_at": time.time() + LEASE_SECONDS,
            "recovered_from": "orphaned_process" if orphaned else "expired_lease",
        })
        _write_state(job_id, state)
    return state


def _pid_alive(pid):
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    for proc in _processes.values():
        if getattr(proc, "pid", None) == pid_int:
            return proc.poll() is None
    if os.name == "nt":
        # On Windows, os.kill(pid, 0) sends CTRL_C_EVENT to the console group!
        # Use OpenProcess + GetExitCodeProcess instead.
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int
            )
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if not ctypes.windll.kernel32.GetExitCodeProcess(
                    handle, ctypes.byref(exit_code)
                ):
                    return False
                return exit_code.value == STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid_int, 0)
        return True
    except OSError:
        return False


def _publish_result(job_id, state, attempt, generation):
    if state.get("attempt") != attempt or state.get("generation") != generation:
        return False
    directory = _job_dir(job_id)
    summary_path = directory / f"summary.attempt{attempt}.json"
    labels_path = directory / f"labels.attempt{attempt}.npy"
    final_summary = directory / "summary.json"
    final_labels = directory / "labels.npy"
    if not summary_path.is_file() and not final_summary.is_file():
        return False
    summary = json.loads((summary_path if summary_path.is_file() else final_summary).read_text(encoding="utf-8"))
    if not labels_path.is_file() and not final_labels.is_file():
        return False
    source_labels = labels_path if labels_path.is_file() else final_labels
    digest = hashlib.sha256(source_labels.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, summary.get("labels_hash", "")):
        raise RuntimeError("worker result labels hash mismatch")
    if source_labels != final_labels:
        os.replace(source_labels, final_labels)
    summary["labels_file"] = "labels.npy"
    summary["labels_hash"] = digest
    partial = Path(str(final_summary) + ".partial")
    partial.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(partial, final_summary)
    state.update({
        "state": "succeeded", "exit_code": 0,
        "results": {
            "summary.json": {"size": final_summary.stat().st_size, "sha256": hashlib.sha256(final_summary.read_bytes()).hexdigest()},
            "labels.npy": {"size": final_labels.stat().st_size, "sha256": digest},
        },
    })
    _write_state(job_id, state)
    return True


def _nvidia_smi_gpus() -> list[dict]:
    """Return lightweight GPU inventory without requiring the PyTorch wheel."""
    completed = subprocess.run(
        [
            "nvidia-smi", "--query-gpu=index,uuid,name,compute_cap,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True, capture_output=True, text=True, timeout=10,
    )
    gpus = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",", 4)]
        if len(fields) != 5:
            raise RuntimeError("unexpected nvidia-smi GPU inventory output")
        gpu_id, gpu_uuid, name, compute_capability, total_memory_mb = fields
        gpus.append({
            "id": int(gpu_id), "physical_id": int(gpu_id),
            "uuid": gpu_uuid, "name": name,
            "compute_capability": compute_capability,
            "total_memory": int(total_memory_mb) * 1024 * 1024,
        })
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible == "-1":
        return []
    physical_ids = [value.strip() for value in visible.split(",") if value.strip()]
    if visible and physical_ids and all(value.isdecimal() for value in physical_ids):
        inventory = {int(item["id"]): item for item in gpus}
        if len(set(physical_ids)) != len(physical_ids) or any(
            int(value) not in inventory for value in physical_ids
        ):
            raise RuntimeError("CUDA_VISIBLE_DEVICES contains an unavailable physical GPU")
        return [
            {**inventory[int(physical_id)], "id": logical_id, "physical_id": int(physical_id)}
            for logical_id, physical_id in enumerate(physical_ids)
        ]
    return gpus


def _gpu_inventory(refresh=False) -> list[dict]:
    global _gpu_inventory_cache
    with _gpu_inventory_lock:
        if _gpu_inventory_cache is None or refresh:
            _gpu_inventory_cache = tuple(
                dict(item) for item in _nvidia_smi_gpus()
            )
        return [dict(item) for item in _gpu_inventory_cache]


def _face_config() -> dict:
    raw_size = os.environ.get("AISMART_FACE_DET_SIZE", "640x640").lower().replace("x", ",")
    parts = [int(value.strip()) for value in raw_size.split(",") if value.strip()]
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2 or any(value < 64 or value > 4096 for value in parts):
        raise RuntimeError("invalid face detection size")
    payload = {
        "model_name": os.environ.get("AISMART_FACE_MODEL_NAME", "buffalo_l").strip(),
        "det_size": parts,
        "det_thresh": float(os.environ.get("AISMART_FACE_DET_THRESH", "0.5")),
        "crop_size": int(os.environ.get("AISMART_FACE_CROP_SIZE", "160")),
        "transport_codec": "jpeg-q95-bgr-v1",
        "execution_provider": "CUDAExecutionProvider",
    }
    if not payload["model_name"] or not 32 <= payload["crop_size"] <= 2048:
        raise RuntimeError("invalid face model configuration")
    return payload


def _face_config_hash() -> str:
    encoded = json.dumps(_face_config(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _face_semantic_config_hash(model_dir: Path) -> str:
    global _face_semantic_cache
    model_dir = Path(model_dir).resolve()
    files = sorted(
        (item for item in model_dir.rglob("*") if item.is_file()),
        key=lambda item: item.as_posix(),
    )
    cache_key = (
        str(model_dir),
        tuple(
            (path.relative_to(model_dir).as_posix(), path.stat().st_size, path.stat().st_mtime_ns)
            for path in files
        ),
    )
    with _face_runtime_lock:
        if _face_semantic_cache and _face_semantic_cache[0] == cache_key:
            return _face_semantic_cache[1]
    model_hashes = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(8 * 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        model_hashes[path.relative_to(model_dir).as_posix()] = digest.hexdigest()
    if not model_hashes:
        raise RuntimeError("configured face model has no files")
    payload = {
        "schema": 1,
        "config": _face_config(),
        "model_hashes": model_hashes,
        "preprocessing_protocol": "insightface-bgr-v1",
        "output_protocol": "face-detection-embedding-crop-v1",
    }
    semantic_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    with _face_runtime_lock:
        _face_semantic_cache = (cache_key, semantic_hash)
    return semantic_hash


def _configured_face_gpu_ids(inventory) -> list[int]:
    available = {int(item["id"]) for item in inventory}
    raw = os.environ.get("AISMART_WORKER_FACE_GPU_IDS", "auto").strip().lower()
    selected = sorted(available) if raw in {"", "auto"} else [
        int(value.strip()) for value in raw.split(",") if value.strip()
    ]
    if not selected or len(set(selected)) != len(selected) or any(value not in available for value in selected):
        raise RuntimeError("configured face GPU IDs are unavailable")
    return selected


def _worker_role() -> str:
    role = os.environ.get("AISMART_WORKER_ROLE", "general").strip().lower()
    if role not in {"general", "gpu-only", "hybrid", "cpu-only", "auto"}:
        raise RuntimeError("AISMART_WORKER_ROLE must be general, gpu-only, hybrid, cpu-only, or auto")
    return role


def _cpu_media_capabilities_safe() -> dict:
    try:
        from services.worker_cpu_media import cpu_media_capabilities
        return cpu_media_capabilities()
    except Exception as exc:
        logger.debug("cpu media capability probe skipped: %s", exc)
        return {"available": False, "workloads": [], "aligned_ai": {"available": False, "workloads": []}}


def _face_semaphore(inventory):
    global _face_slots
    with _face_runtime_lock:
        if _face_slots is None:
            raw = os.environ.get("AISMART_FACE_MAX_CONCURRENT", "auto").strip().lower()
            capacity = len(_configured_face_gpu_ids(inventory)) if raw in {"", "auto"} else int(raw)
            _face_slots = threading.BoundedSemaphore(max(1, capacity))
        return _face_slots


def _next_face_gpu(gpu_ids: list[int]) -> int:
    global _face_gpu_cursor
    with _face_runtime_lock:
        gpu_id = int(gpu_ids[_face_gpu_cursor % len(gpu_ids)])
        _face_gpu_cursor += 1
        return gpu_id


def _face_capabilities(inventory) -> dict:
    result = {
        "available": False, "gpu_ids": [], "config_hash": "",
        "semantic_config_hash": "",
    }
    try:
        import cv2  # noqa: F401
        import insightface  # noqa: F401
        import numpy  # noqa: F401
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDAExecutionProvider is unavailable")
        config_value = _face_config()
        model_dir = FACE_MODEL_ROOT / "models" / config_value["model_name"]
        if not model_dir.is_dir():
            raise RuntimeError("configured face model is not installed")
        gpu_ids = _configured_face_gpu_ids(inventory)
        from services.worker_pstate import worker_pstate_busy
        with worker_pstate_busy(enabled=bool(gpu_ids)):
            for gpu_id in gpu_ids:
                _face_model(gpu_id)
        result.update({
            "available": True,
            "gpu_ids": gpu_ids,
            "config_hash": _face_config_hash(),
            "semantic_config_hash": _face_semantic_config_hash(model_dir),
            "model_name": config_value["model_name"],
            "det_size": config_value["det_size"],
            "det_thresh": config_value["det_thresh"],
            "crop_size": config_value["crop_size"],
        })
    except Exception as exc:
        result["error"] = type(exc).__name__
    return result


def _face_model(gpu_id: int):
    with _face_runtime_lock:
        if gpu_id in _face_models:
            return _face_models[gpu_id], _face_model_locks[gpu_id]
        import insightface
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        config_value = _face_config()
        sess_opts = None
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.inter_op_num_threads = 1
            if hasattr(sess_opts, "add_session_config_entry"):
                sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                sess_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            sess_opts = None
        fa_kwargs = {
            "name": config_value["model_name"],
            "root": str(FACE_MODEL_ROOT),
            "providers": [
                ("CUDAExecutionProvider", {
                    "device_id": gpu_id,
                    "arena_extend_strategy": "kSameAsRequested",
                }),
                "CPUExecutionProvider",
            ],
        }
        if sess_opts is not None:
            fa_kwargs["sess_options"] = sess_opts
        try:
            app_value = insightface.app.FaceAnalysis(**fa_kwargs)
        except TypeError:
            fa_kwargs.pop("sess_options", None)
            app_value = insightface.app.FaceAnalysis(**fa_kwargs)
        app_value.prepare(
            ctx_id=gpu_id,
            det_size=tuple(config_value["det_size"]),
            det_thresh=float(config_value["det_thresh"]),
        )
        sessions = [
            getattr(model, "session", None)
            for model in getattr(app_value, "models", {}).values()
        ]
        providers = [
            session.get_providers() if session is not None else []
            for session in sessions
        ]
        if not providers or any(
            not values or values[0] != "CUDAExecutionProvider" for values in providers
        ):
            raise RuntimeError("InsightFace silently fell back from CUDA")
        _face_models[gpu_id] = app_value
        _face_model_locks[gpu_id] = threading.Lock()
        return app_value, _face_model_locks[gpu_id]


def _multi_runtime():
    global _multi_runtime_instance
    with _multi_runtime_lock:
        if _multi_runtime_instance is None:
            from gpu_worker_runtime import GpuInferenceRuntime

            _multi_runtime_instance = GpuInferenceRuntime()
        return _multi_runtime_instance


def _media_config_payload(workloads=None) -> dict:
    model_workloads = (
        tuple(name for name in workloads if name != "face")
        if workloads is not None else MODEL_MEDIA_WORKLOADS
    )
    return {
        "schema": 1,
        "face": _face_config() if workloads is None or "face" in workloads else {},
        "models": (
            _multi_runtime().semantic_config_payload(model_workloads)
            if model_workloads else {}
        ),
    }


def _media_config_hash(workloads=None) -> str:
    from services.workload_semantics import combine_workload_hashes

    requested = tuple(workloads or MEDIA_WORKLOADS)
    hashes = {}
    if "face" in requested:
        config_value = _face_config()
        model_dir = FACE_MODEL_ROOT / "models" / config_value["model_name"]
        hashes["face"] = _face_semantic_config_hash(model_dir)
    model_workloads = tuple(name for name in requested if name in MODEL_MEDIA_WORKLOADS)
    if model_workloads:
        runtime = _multi_runtime()
        hashes.update(
            (name, runtime.config_hash((name,))) for name in model_workloads
        )
    return combine_workload_hashes(hashes)


def _media_input_hash(workloads: list[str], payloads: list[bytes]) -> str:
    digest = hashlib.sha256()
    for workload in workloads:
        encoded = workload.encode("ascii")
        digest.update(len(encoded).to_bytes(2, "big"))
        digest.update(encoded)
    for payload in payloads:
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _multi_gpu_capabilities(inventory, workloads=None) -> dict:
    global _multi_capability_cache
    gpu_ids = tuple(sorted(int(item["id"]) for item in inventory))
    model_workloads = tuple(dict.fromkeys(
        name for name in (workloads or MODEL_MEDIA_WORKLOADS)
        if name != "face"
    ))
    with _multi_capability_lock:
        cached = _multi_capability_cache
        if (
            cached
            and cached.get("cache_key") == (gpu_ids, model_workloads)
            and time.monotonic() - cached.get("checked_at", 0) < 300
        ):
            return dict(cached["value"])
        result = {
            "available": False,
            "config_hash": "",
            "request_capacity": MEDIA_MAX_CONCURRENT,
            "tag_output_schema": "",
            "workloads": {},
            "gpu_ids": [],
            "smoke_by_gpu": {},
        }
        try:
            runtime = _multi_runtime()
            runtime_config = runtime.config_payload(model_workloads)
            result["config_hash"] = _media_config_hash(model_workloads)
            result["tag_output_schema"] = str(
                runtime_config.get("tag_output_schema", "")
            )
            if runtime_config.get("runtime_overrides"):
                result["runtime_overrides"] = dict(runtime_config["runtime_overrides"])
            per_gpu = {
                str(gpu_id): runtime.smoke_workloads(gpu_id, model_workloads)
                for gpu_id in gpu_ids
            }
            result["smoke_by_gpu"] = per_gpu
            for workload in model_workloads:
                healthy = [
                    gpu_id for gpu_id in gpu_ids
                    if per_gpu.get(str(gpu_id), {}).get(workload) is True
                ]
                result["workloads"][workload] = {
                    "gpu_ids": healthy,
                    "semantic_config_hash": runtime.config_hash((workload,)),
                }
            result["gpu_ids"] = [
                gpu_id for gpu_id in gpu_ids
                if all(
                    per_gpu.get(str(gpu_id), {}).get(workload) is True
                    for workload in model_workloads
                )
            ]
            result["available"] = bool(result["gpu_ids"])
        except Exception as exc:
            result["error"] = type(exc).__name__
        _multi_capability_cache = {
            "cache_key": (gpu_ids, model_workloads),
            "checked_at": time.monotonic(),
            "value": dict(result),
        }
        return result


def _multi_gpu_capability_snapshot(inventory, workloads=None) -> dict:
    gpu_ids = tuple(sorted(int(item["id"]) for item in inventory))
    model_workloads = tuple(dict.fromkeys(
        name for name in (workloads or MODEL_MEDIA_WORKLOADS)
        if name != "face"
    ))
    with _multi_capability_lock:
        cached = _multi_capability_cache
        if cached and cached.get("cache_key") == (gpu_ids, model_workloads):
            return dict(cached["value"])
    return _multi_gpu_capabilities(inventory, workloads)


def _crop_face(image, bbox, size):
    import cv2

    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(value) for value in bbox]
    pad_x = int((x2 - x1) * 0.3)
    pad_y = int((y2 - y1) * 0.3)
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return b""
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return encoded.tobytes() if ok else b""


def _infer_face_payload(payload: bytes, gpu_id: int) -> dict:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {"success": False, "error_code": "image_payload_decode_failed", "faces": []}
    app_value, model_lock = _face_model(gpu_id)
    with model_lock:
        detected = app_value.get(image) or []
    crop_size = int(_face_config()["crop_size"])
    faces = []
    for face in detected:
        bbox = [int(value) for value in face.bbox.tolist()]
        embedding = np.asarray(face.normed_embedding, dtype=np.float32)
        if embedding.ndim != 1 or not embedding.size or not np.isfinite(embedding).all():
            raise RuntimeError("face model returned an invalid embedding")
        crop = _crop_face(image, bbox, crop_size)
        faces.append({
            "bbox": bbox,
            "det_score": float(getattr(face, "det_score", 0.0) or 0.0),
            "embedding_b64": base64.b64encode(embedding.tobytes()).decode("ascii"),
            "crop_jpeg_b64": base64.b64encode(crop).decode("ascii"),
            "age": int(getattr(face, "age", 0) or 0),
            "gender_code": int(face.gender) if getattr(face, "gender", None) is not None else None,
        })
    return {
        "success": True, "face_count": len(faces), "faces": faces,
        "execution_provider": "CUDAExecutionProvider",
    }


def _cluster_capabilities() -> dict:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        disk_free = shutil.disk_usage(DATA_ROOT).free
    except OSError:
        disk_free = 0
    result = {
        "python": sys.version.split()[0], "faiss_cpu": False, "faiss_gpu": False,
        "faiss_cpu_smoke": False, "faiss_gpu_smoke": False, "gpu_count": 0,
        "faiss_gpu_smoke_by_id": {}, "gpus": [],
        "disk_free": disk_free,
    }
    try:
        import numpy as np
        import faiss
        result["faiss_version"] = getattr(faiss, "__version__", "unknown")
        result["faiss_cpu"] = hasattr(faiss, "IndexIVFFlat")
        result["faiss_gpu"] = hasattr(faiss, "StandardGpuResources") and hasattr(faiss, "GpuIndexIVFFlat")
        vectors = np.random.default_rng(7).normal(size=(256, 16)).astype("float32")
        faiss.normalize_L2(vectors)
        cpu_index = faiss.IndexIVFFlat(faiss.IndexFlatIP(16), 16, 4, faiss.METRIC_INNER_PRODUCT)
        cpu_index.train(vectors)
        cpu_index.add(vectors)
        cpu_index.search(vectors[:2], 2)
        result["faiss_cpu_smoke"] = True
        if result["faiss_gpu"]:
            gpu_count = int(getattr(faiss, "get_num_gpus", lambda: 0)())
            result["gpu_count"] = gpu_count
            for gpu_id in range(gpu_count):
                resources = None
                gpu_index = None
                try:
                    resources = faiss.StandardGpuResources()
                    if hasattr(resources, "setTempMemory"):
                        resources.setTempMemory(16 * 1024 * 1024)
                    gpu_index = faiss.index_cpu_to_gpu(resources, gpu_id, cpu_index)
                    gpu_index.search(vectors[:2], 2)
                    result["faiss_gpu_smoke_by_id"][str(gpu_id)] = True
                except Exception as exc:
                    result["faiss_gpu_smoke_by_id"][str(gpu_id)] = f"{type(exc).__name__}: {exc}"
                finally:
                    gpu_index = None
                    resources = None
            result["faiss_gpu_smoke"] = any(
                value is True for value in result["faiss_gpu_smoke_by_id"].values()
            )
        else:
            try:
                import torch
                if torch.cuda.is_available():
                    gpu_count = int(torch.cuda.device_count())
                    result["gpu_count"] = gpu_count
                    for gpu_id in range(gpu_count):
                        try:
                            dev = torch.device(f"cuda:{gpu_id}")
                            probe_t = torch.ones((16, 16), dtype=torch.float16, device=dev)
                            _ = (probe_t @ probe_t.T).sum().item()
                            del probe_t
                            result["faiss_gpu_smoke_by_id"][str(gpu_id)] = True
                        except Exception as exc:
                            result["faiss_gpu_smoke_by_id"][str(gpu_id)] = f"{type(exc).__name__}: {exc}"
                    if any(v is True for v in result["faiss_gpu_smoke_by_id"].values()):
                        result["faiss_gpu"] = True
                        result["faiss_gpu_smoke"] = True
                        result["faiss_gpu_backend"] = "torch_cuda_ivfflat"
            except Exception:
                pass
    except Exception as exc:
        result["faiss_error"] = type(exc).__name__
    try:
        result["gpus"] = _nvidia_smi_gpus()
        result["gpu_count"] = max(result["gpu_count"], len(result["gpus"]))
    except Exception as exc:
        result["cuda_error"] = type(exc).__name__
    result["faiss_gpu_ids"] = sorted(
        int(gpu_id) for gpu_id, value in result["faiss_gpu_smoke_by_id"].items()
        if value is True
    )
    engines = ["cpu_small"]
    if result["faiss_cpu_smoke"]:
        engines.append("faiss_cpu")
    if result["faiss_gpu_ids"]:
        engines.append("faiss_gpu")
    result["engines"] = engines
    cluster_payload = {
        "schema": 1,
        "faiss_version": str(result.get("faiss_version", "unknown")),
        "input_protocol": "float32-embeddings-v1",
        "output_protocol": "int64-labels-summary-v1",
        "artifact_schema": ARTIFACT_SCHEMA,
    }
    result["face_cluster"] = {
        "available": bool(result.get("faiss_cpu_smoke") or result.get("faiss_gpu_ids")),
        "semantic_config_hash": hashlib.sha256(
            json.dumps(cluster_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    return result


def _cached_cluster_capabilities(*, refresh: bool = False) -> dict:
    global _cluster_capability_cache
    cache_key = (
        id(_cluster_capabilities),
        os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )
    if not refresh and CLUSTER_CAPABILITY_TTL_SECONDS > 0:
        with _cluster_capability_lock:
            cached = _cluster_capability_cache
            if (
                cached is not None
                and cached["cache_key"] == cache_key
                and time.monotonic() - cached["checked_at"] < CLUSTER_CAPABILITY_TTL_SECONDS
            ):
                snap = dict(cached["value"])
                try:
                    DATA_ROOT.mkdir(parents=True, exist_ok=True)
                    snap["disk_free"] = shutil.disk_usage(DATA_ROOT).free
                except OSError:
                    pass
                return snap
    fresh = _cluster_capabilities()
    if CLUSTER_CAPABILITY_TTL_SECONDS > 0:
        with _cluster_capability_lock:
            _cluster_capability_cache = {
                "cache_key": cache_key,
                "checked_at": time.monotonic(),
                "value": dict(fresh),
            }
    return dict(fresh)


def _workload_config_hashes(capabilities) -> dict[str, str]:
    values = {}
    face_hash = str(
        capabilities.get("face_inference", {}).get("semantic_config_hash", "")
    )
    if len(face_hash) == 64:
        values["face"] = face_hash
    for name, item in capabilities.get("gpu_workloads", {}).get("workloads", {}).items():
        digest = str(item.get("semantic_config_hash", ""))
        if len(digest) == 64:
            values[name] = digest
    cluster_hash = str(
        capabilities.get("face_cluster", {}).get("semantic_config_hash", "")
    )
    if len(cluster_hash) == 64:
        values["face_cluster"] = cluster_hash
    return values


def _capabilities() -> dict:
    role = _worker_role()
    if role in {"auto", "hybrid", "cpu-only"}:
        cpu_media = _cpu_media_capabilities_safe()
        aligned_ai = cpu_media.get("aligned_ai") or {}
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        try:
            disk_free = shutil.disk_usage(DATA_ROOT).free
        except OSError:
            disk_free = 0
        if role == "cpu-only":
            try:
                import faiss  # noqa: F401
                has_faiss_cpu = True
            except Exception:
                has_faiss_cpu = False
            engines = ["cpu_small"]
            if has_faiss_cpu:
                engines.append("faiss_cpu")
            return {
                "python": sys.version.split()[0],
                "faiss_cpu": has_faiss_cpu,
                "faiss_gpu": False,
                "faiss_cpu_smoke": has_faiss_cpu,
                "faiss_gpu_smoke": False,
                "faiss_gpu_smoke_by_id": {},
                "faiss_gpu_ids": [],
                "engines": engines,
                "gpu_count": 0,
                "gpus": [],
                "usable_gpu_ids": [],
                "disk_free": disk_free,
                "face_inference": {
                    "available": "face" in (aligned_ai.get("workloads") or ()),
                    "gpu_ids": [],
                },
                "gpu_workloads": {"available": False, "gpu_ids": [], "workloads": {}},
                "cpu_media": cpu_media,
            }

        cluster_caps = _cached_cluster_capabilities()
        gpus = list(aligned_ai.get("cuda_devices") or cluster_caps.get("gpus") or [])
        gpu_ids = [int(g["id"]) for g in gpus if isinstance(g, dict) and "id" in g]
        faiss_cpu = bool(cluster_caps.get("faiss_cpu"))
        faiss_cpu_smoke = bool(cluster_caps.get("faiss_cpu_smoke"))
        faiss_gpu = bool(cluster_caps.get("faiss_gpu"))
        faiss_gpu_smoke_by_id = dict(cluster_caps.get("faiss_gpu_smoke_by_id") or {})
        faiss_gpu_ids = sorted(
            int(gid)
            for gid in (
                cluster_caps.get("faiss_gpu_ids")
                or [k for k, v in faiss_gpu_smoke_by_id.items() if v is True]
            )
        )
        faiss_gpu_smoke = bool(cluster_caps.get("faiss_gpu_smoke") or faiss_gpu_ids)
        engines = list(cluster_caps.get("engines") or [])
        if not engines:
            engines = ["cpu_small"]
            if faiss_cpu_smoke:
                engines.append("faiss_cpu")
            if faiss_gpu_ids:
                engines.append("faiss_gpu")
        out = {
            "python": sys.version.split()[0],
            "faiss_cpu": faiss_cpu,
            "faiss_gpu": faiss_gpu,
            "faiss_cpu_smoke": faiss_cpu_smoke,
            "faiss_gpu_smoke": faiss_gpu_smoke,
            "faiss_gpu_smoke_by_id": faiss_gpu_smoke_by_id,
            "faiss_gpu_ids": faiss_gpu_ids,
            "engines": engines,
            "gpu_count": max(len(gpus), int(cluster_caps.get("gpu_count") or 0)),
            "gpus": gpus,
            "usable_gpu_ids": gpu_ids,
            "disk_free": int(cluster_caps.get("disk_free", disk_free)),
            "face_inference": {
                "available": "face" in (aligned_ai.get("workloads") or ()),
                "gpu_ids": gpu_ids,
            },
            "gpu_workloads": {"available": False, "gpu_ids": gpu_ids, "workloads": {}},
            "cpu_media": cpu_media,
        }
        if "faiss_version" in cluster_caps:
            out["faiss_version"] = cluster_caps["faiss_version"]
        if "face_cluster" in cluster_caps:
            out["face_cluster"] = cluster_caps["face_cluster"]
        return out

    result = _cluster_capabilities()
    result["face_inference"] = _face_capabilities(result["gpus"])
    result["gpu_workloads"] = _multi_gpu_capabilities(result["gpus"])
    face_gpu_ids = set(result["face_inference"].get("gpu_ids", []))
    workload_gpu_ids = set(result["gpu_workloads"].get("gpu_ids", []))
    result["usable_gpu_ids"] = [
        gpu_id for gpu_id in result["faiss_gpu_ids"]
        if gpu_id in face_gpu_ids and gpu_id in workload_gpu_ids
    ]
    if role != "gpu-only":
        result["cpu_media"] = _cpu_media_capabilities_safe()
    return result


def _clear_readiness_cache() -> None:
    global _readiness_cache, _cluster_capability_cache
    with _readiness_lock:
        _readiness_cache = None
    with _cluster_capability_lock:
        _cluster_capability_cache = None


def _readiness_payload(capabilities=None) -> tuple[dict, int]:
    global _readiness_cache
    role = _worker_role()
    use_cache = capabilities is None and READINESS_CACHE_TTL_SECONDS > 0
    cache_key = None
    if use_cache:
        cache_key = (
            id(_capabilities),
            role,
            os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            os.environ.get("AISMART_WORKER_FACE_GPU_IDS", ""),
        )
        with _readiness_lock:
            cached = _readiness_cache
            if (
                cached is not None
                and cached["cache_key"] == cache_key
                and time.monotonic() - cached["checked_at"] < READINESS_CACHE_TTL_SECONDS
            ):
                return dict(cached["payload"]), int(cached["status_code"])
    capabilities = capabilities or _capabilities()
    if role == "gpu-only":
        usable = list(capabilities.get("usable_gpu_ids") or [])
        if not usable and "gpu_workloads" not in capabilities:
            faiss_ids = {
                int(key) for key, value in capabilities.get("faiss_gpu_smoke_by_id", {}).items()
                if value is True
            }
            face_ids = set(capabilities.get("face_inference", {}).get("gpu_ids", []))
            usable = sorted(faiss_ids & face_ids)
        ready = bool(usable)
    else:
        usable = list(capabilities.get("usable_gpu_ids") or [])
        cpu_media_ready = bool((capabilities.get("cpu_media") or {}).get("available"))
        ready = bool(capabilities.get("faiss_cpu_smoke") or usable or cpu_media_ready)
    payload = {
        "status": "ready" if ready else "not_ready",
        "worker_role": role,
        "capability_schema": CAPABILITY_SCHEMA,
        "usable_gpu_ids": usable,
    }
    status_code = 200 if ready else 503
    if use_cache:
        with _readiness_lock:
            _readiness_cache = {
                "cache_key": cache_key,
                "checked_at": time.monotonic(),
                "payload": dict(payload),
                "status_code": status_code,
            }
    return payload, status_code


def _validate_lease(state: dict, lease_token: str, generation: int):
    expected_token = str(state.get("lease_token") or "")
    if (
        not expected_token
        or not isinstance(lease_token, str)
        or not hmac.compare_digest(expected_token, lease_token)
        or state.get("generation") != generation
    ):
        raise HTTPException(409, "stale lease fencing token")
    if float(state.get("lease_expires_at", 0)) < time.time():
        raise HTTPException(409, "job lease expired")


def _watch(job_id: str, process: subprocess.Popen, attempt: int, generation: int):
    status = process.wait()
    with _lock:
        if not _state_path(job_id).is_file():
            _processes.pop(job_id, None)
            return
        state = _read_state(job_id)
        if state.get("attempt") != attempt or state.get("generation") != generation or state.get("state") == "cancelled":
            _processes.pop(job_id, None)
            return
        try:
            if status == 0 and _publish_result(job_id, state, attempt, generation):
                _processes.pop(job_id, None)
                return
        except Exception as exc:
            state["publish_error"] = f"{type(exc).__name__}: {exc}"
        if status != 0 or state.get("state") != "succeeded":
            state.update({"state": "failed", "exit_code": status})
        _write_state(job_id, state)
        _processes.pop(job_id, None)


@app.get("/health")
def health():
    return {"status": "ok", "protocol": PROTOCOL_VERSION}


@app.get("/ready")
def ready():
    payload, status_code = _readiness_payload()
    return JSONResponse(payload, status_code=status_code)


@app.get("/v1/handshake")
def handshake(workloads: str | None = None, authorization: str | None = Header(default=None)):
    _auth(authorization)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    role = _worker_role()
    running = sum(1 for process in _processes.values() if process.poll() is None)
    requested = tuple(dict.fromkeys(filter(None, (workloads or "").split(","))))
    requested = tuple("cluster" if name == "faiss" else name for name in requested)
    if "cluster" in requested and requested != ("cluster",):
        raise HTTPException(400, "cluster handshake scope cannot be combined")
    if requested and any(
        name not in MEDIA_WORKLOADS and name != "cluster" for name in requested
    ):
        raise HTTPException(400, "unsupported scoped handshake workload")
    if "face" in requested and requested != ("face",):
        raise HTTPException(400, "face handshake scope cannot be combined")
    if requested == ("cluster",):
        if role in {"auto", "hybrid"}:
            capabilities = _cached_cluster_capabilities()
            readiness = {
                "status": "ready"
                if (capabilities.get("faiss_gpu_ids") or capabilities.get("faiss_cpu_smoke"))
                else "not_ready"
            }
        else:
            capabilities = _cluster_capabilities()
            readiness = {
                "status": "ready" if capabilities.get("faiss_gpu_ids") else "not_ready"
            }
    elif requested == ("face",):
        if role in {"auto", "hybrid"}:
            cpu_media = _cpu_media_capabilities_safe()
            aligned_ai = cpu_media.get("aligned_ai") or {}
            gpus = list(aligned_ai.get("cuda_devices") or [])
            gpu_ids = [int(g["id"]) for g in gpus if isinstance(g, dict) and "id" in g]
            face_ok = "face" in (aligned_ai.get("workloads") or ())
            face = {
                "available": face_ok,
                "gpu_ids": gpu_ids if face_ok else [],
            }
            capabilities = {
                "gpus": gpus,
                "face_inference": face,
                "usable_gpu_ids": gpu_ids if face_ok else [],
                "cpu_media": cpu_media,
            }
            readiness = {"status": "ready" if face_ok else "not_ready"}
        else:
            inventory = _nvidia_smi_gpus()
            face = _face_capabilities(inventory)
            face_gpu_ids = list(face.get("gpu_ids") or []) if face.get("available") else []
            capabilities = {
                "gpus": inventory,
                "face_inference": face,
                "usable_gpu_ids": face_gpu_ids,
            }
            readiness = {"status": "ready" if face_gpu_ids else "not_ready"}
    elif requested:
        if role in {"auto", "hybrid"}:
            cpu_media = _cpu_media_capabilities_safe()
            aligned_ai = cpu_media.get("aligned_ai") or {}
            aligned_wls = set(aligned_ai.get("workloads") or ())
            gpus = list(aligned_ai.get("cuda_devices") or [])
            gpu_ids = [int(g["id"]) for g in gpus if isinstance(g, dict) and "id" in g]
            all_supported = all(name in aligned_wls for name in requested)
            workloads_map = {
                name: {
                    "available": name in aligned_wls,
                    "gpu_ids": gpu_ids if name in aligned_wls else [],
                }
                for name in requested
            }
            media = {
                "available": bool(all_supported),
                "gpu_ids": gpu_ids if all_supported else [],
                "workloads": workloads_map,
            }
            capabilities = {
                "gpus": gpus,
                "gpu_workloads": media,
                "usable_gpu_ids": gpu_ids if all_supported else [],
                "cpu_media": cpu_media,
            }
            readiness = {"status": "ready" if all_supported else "not_ready"}
        else:
            inventory = _gpu_inventory(refresh=True)
            media = _multi_gpu_capabilities(inventory, requested)
            capabilities = {"gpus": inventory, "gpu_workloads": media, "usable_gpu_ids": media["gpu_ids"]}
            readiness = {"status": "ready" if media["available"] else "not_ready"}
    else:
        capabilities = _capabilities()
        readiness, _status_code = _readiness_payload(capabilities)
    return {
        "protocol": PROTOCOL_VERSION,
        "artifact_schema": ARTIFACT_SCHEMA,
        "capability_schema": CAPABILITY_SCHEMA,
        "worker_role": role,
        "ready": readiness["status"] == "ready",
        "worker_id": os.environ.get("AISMART_WORKER_ID", "gallery-worker"),
        "release": WORKER_RELEASE,
        "image_digest": WORKER_IMAGE_DIGEST,
        "model_version": WORKER_MODEL_VERSION,
        "max_concurrent": MAX_CONCURRENT,
        "running_jobs": running,
        "capabilities": capabilities,
        "workload_config_hashes": _workload_config_hashes(capabilities),
    }


def _server_kwargs():
    cert_path = os.environ.get("AISMART_WORKER_TLS_CERT_FILE", "").strip()
    key_path = os.environ.get("AISMART_WORKER_TLS_KEY_FILE", "").strip()
    if bool(cert_path) != bool(key_path):
        raise RuntimeError("Worker TLS certificate and key must be configured together")
    base = {"timeout_keep_alive": 65}
    if not cert_path:
        return base
    if not Path(cert_path).is_file() or not Path(key_path).is_file():
        raise RuntimeError("Worker TLS credential file is unavailable")
    return {**base, "ssl_certfile": cert_path, "ssl_keyfile": key_path}


@app.post("/v2/face/infer")
async def infer_face(
    request: Request,
    authorization: str | None = Header(default=None),
    x_content_sha256: str | None = Header(default=None),
    x_face_config_sha256: str | None = Header(default=None),
    x_gpu_id: int | None = Header(default=None),
    x_idempotency_key: str | None = Header(default=None),
):
    _auth(authorization)
    if request.headers.get("content-type", "").split(";", 1)[0].strip() not in {
        "application/octet-stream", "image/jpeg", "image/png", "image/webp",
    }:
        raise HTTPException(415, "unsupported face inference content type")
    if not x_content_sha256 or len(x_content_sha256) != 64:
        raise HTTPException(400, "content sha256 is required")
    if not x_idempotency_key or len(x_idempotency_key) != 64:
        raise HTTPException(400, "idempotency key is required")
    config_value = _face_config()
    config_hash = _face_semantic_config_hash(
        FACE_MODEL_ROOT / "models" / config_value["model_name"]
    )
    if not x_face_config_sha256 or not hmac.compare_digest(x_face_config_sha256, config_hash):
        raise HTTPException(409, "face model configuration mismatch")
    inventory = _nvidia_smi_gpus()
    allowed_gpu_ids = _configured_face_gpu_ids(inventory)
    selected_gpu_id = _next_face_gpu(allowed_gpu_ids) if x_gpu_id is None else int(x_gpu_id)
    if selected_gpu_id not in allowed_gpu_ids:
        raise HTTPException(400, "requested face GPU is unavailable")
    declared_size = request.headers.get("content-length")
    if declared_size:
        try:
            declared_bytes = int(declared_size)
        except ValueError as exc:
            raise HTTPException(400, "invalid content-length header") from exc
        if declared_bytes > FACE_MAX_INPUT_BYTES:
            raise HTTPException(413, "face inference payload is too large")
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > FACE_MAX_INPUT_BYTES:
            raise HTTPException(413, "face inference payload is too large")
    if not payload:
        raise HTTPException(400, "face inference payload is empty")
    digest = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(digest, x_content_sha256):
        raise HTTPException(422, "face inference payload hash mismatch")
    expected_idempotency = hashlib.sha256((digest + config_hash).encode("ascii")).hexdigest()
    if not hmac.compare_digest(expected_idempotency, x_idempotency_key):
        raise HTTPException(422, "face inference idempotency key mismatch")

    def execute():
        slots = _face_semaphore(inventory)
        acquired = slots.acquire(timeout=180)
        if not acquired:
            raise TimeoutError("face inference capacity timeout")
        try:
            return _infer_face_payload(bytes(payload), selected_gpu_id)
        finally:
            slots.release()

    try:
        result = await run_in_threadpool(execute)
    except TimeoutError as exc:
        raise HTTPException(429, "face inference capacity timeout") from exc
    except Exception as exc:
        raise HTTPException(500, "face inference runtime failed") from exc
    result.update({
        "input_hash": digest,
        "config_hash": config_hash,
        "gpu_id": selected_gpu_id,
    })
    return result


def _multi_semaphore(inventory):
    global _multi_slots
    with _multi_runtime_lock:
        if _multi_slots is None:
            _multi_slots = threading.BoundedSemaphore(MEDIA_MAX_CONCURRENT)
        return _multi_slots


def _media_max_body_bytes() -> int:
    override = os.environ.get("AISMART_MEDIA_MAX_BODY_BYTES", "").strip()
    if override:
        return max(1024, int(override))
    return (MEDIA_MAX_INPUT_BYTES * 4 // 3) + 1024 * 1024


@app.post("/v2/media/infer")
async def infer_media(
    request: Request,
    authorization: str | None = Header(default=None),
    x_content_sha256: str | None = Header(default=None),
    x_media_config_sha256: str | None = Header(default=None),
    x_idempotency_key: str | None = Header(default=None),
):
    _auth(authorization)
    max_body_bytes = _media_max_body_bytes()
    declared_size = request.headers.get("content-length")
    if declared_size:
        try:
            declared_bytes = int(declared_size)
        except ValueError as exc:
            raise HTTPException(400, "invalid content-length header") from exc
        if declared_bytes > max_body_bytes:
            raise HTTPException(413, "media inference request body is too large")
    raw_body = bytearray()
    async for chunk in request.stream():
        raw_body.extend(chunk)
        if len(raw_body) > max_body_bytes:
            raise HTTPException(413, "media inference request body is too large")
    if not raw_body:
        raise HTTPException(422, "media inference request body is empty")
    try:
        parsed_body = json.loads(raw_body)
    except Exception as exc:
        raise HTTPException(422, "invalid media inference JSON payload") from exc
    try:
        body = MediaInferRequest.model_validate(parsed_body)
    except ValidationError as exc:
        raise HTTPException(422, detail=exc.errors()) from exc
    workloads = list(dict.fromkeys(body.workloads))
    if any(workload not in MEDIA_WORKLOADS for workload in workloads):
        raise HTTPException(400, "unsupported media workload")
    if body.kind == "image" and any(workload not in IMAGE_MEDIA_WORKLOADS for workload in workloads):
        raise HTTPException(400, "image requests contain an invalid workload")
    if body.kind == "video_frames" and workloads != ["video_search"]:
        raise HTTPException(400, "video frame requests require only video_search")
    max_encoded_bytes = (MEDIA_MAX_INPUT_BYTES * 4 // 3) + 1024
    if sum(len(item.content_b64) for item in body.items) > max_encoded_bytes:
        raise HTTPException(413, "media inference payload is empty or too large")
    try:
        payloads = [base64.b64decode(item.content_b64, validate=True) for item in body.items]
    except Exception as exc:
        raise HTTPException(422, "invalid media base64 payload") from exc
    if any(not payload for payload in payloads) or sum(map(len, payloads)) > MEDIA_MAX_INPUT_BYTES:
        raise HTTPException(413, "media inference payload is empty or too large")
    digest = _media_input_hash(workloads, payloads)
    if not x_content_sha256 or not hmac.compare_digest(digest, x_content_sha256):
        raise HTTPException(422, "media inference payload hash mismatch")
    config_hash = _media_config_hash(workloads)
    if not x_media_config_sha256 or not hmac.compare_digest(config_hash, x_media_config_sha256):
        raise HTTPException(409, "media model configuration mismatch")
    expected_idempotency = hashlib.sha256(
        (digest + config_hash).encode("ascii")
    ).hexdigest()
    if not x_idempotency_key or not hmac.compare_digest(expected_idempotency, x_idempotency_key):
        raise HTTPException(422, "media inference idempotency key mismatch")
    inventory = _gpu_inventory()
    model_workloads = [name for name in workloads if name != "face"]
    media = _multi_gpu_capability_snapshot(inventory, model_workloads)
    allowed_gpu_ids = set(int(value) for value in media.get("gpu_ids", []))
    if "face" in workloads:
        allowed_gpu_ids &= set(_face_capabilities(inventory).get("gpu_ids", []))
    allowed_gpu_ids = sorted(allowed_gpu_ids)
    if not allowed_gpu_ids:
        raise HTTPException(503, "no GPU passed every required workload smoke")
    selected_gpu_id = (
        _next_face_gpu(allowed_gpu_ids) if body.gpu_id is None else int(body.gpu_id)
    )
    if selected_gpu_id not in allowed_gpu_ids:
        raise HTTPException(400, "requested media GPU is unavailable")

    def execute():
        execute_started = time.perf_counter()
        slots = _multi_semaphore(inventory)
        wait_started = time.perf_counter()
        acquired = slots.acquire(timeout=180)
        timing_values = {
            "semaphore_wait": float(
                (time.perf_counter() - wait_started) * 1000.0
            )
        }
        if not acquired:
            raise TimeoutError("media inference capacity timeout")
        from services.worker_pstate import worker_pstate_busy
        try:
            with worker_pstate_busy(enabled=True):
                outputs = [{} for _ in payloads]
                if model_workloads:
                    runtime_timings = {}
                    values = _multi_runtime().infer_batch(
                        payloads,
                        model_workloads,
                        selected_gpu_id,
                        timings=runtime_timings,
                    )
                    timing_values.update(runtime_timings)
                    for output, value in zip(outputs, values):
                        output.update(value)
                if "face" in workloads:
                    for output, payload in zip(outputs, payloads):
                        output["face"] = _infer_face_payload(payload, selected_gpu_id)
            if not body.require_complete_timings:
                for name in (
                    "decode", "preprocess", "gpu_lock_wait", "gpu", "format"
                ):
                    timing_values.setdefault(name, 0.0)
                timing_values["total"] = float(
                    (time.perf_counter() - execute_started) * 1000.0
                )
            timings_ms = {
                str(name): float(value)
                for name, value in timing_values.items()
                if isinstance(value, (int, float))
                and math.isfinite(float(value))
                and float(value) >= 0.0
            }
            return outputs, timings_ms
        finally:
            slots.release()

    try:
        outputs, timings_ms = await run_in_threadpool(execute)
    except TimeoutError as exc:
        raise HTTPException(429, "media inference capacity timeout") from exc
    except Exception as exc:
        logger.error(
            "media inference runtime failed error_type=%s workloads=%s batch_items=%d",
            type(exc).__name__, ",".join(workloads), len(payloads),
        )
        raise HTTPException(500, "media inference runtime failed") from exc
    return {
        "success": True,
        "kind": body.kind,
        "workloads": workloads,
        "items": outputs,
        "input_hash": digest,
        "config_hash": config_hash,
        "gpu_id": selected_gpu_id,
        "execution_provider": "CUDAExecutionProvider",
        "timing_schema": WORKER_TIMING_SCHEMA,
        "timings_ms": timings_ms,
    }


@app.post("/v1/media/release")
async def release_media_model(
    body: MediaReleaseRequest,
    authorization: str | None = Header(default=None),
):
    _auth(authorization)
    inventory = _nvidia_smi_gpus()
    if body.gpu_id not in {int(item["id"]) for item in inventory}:
        raise HTTPException(400, "requested media GPU is unavailable")

    def execute():
        slots = _multi_semaphore(inventory)
        acquired = 0
        try:
            for _ in range(MEDIA_MAX_CONCURRENT):
                if not slots.acquire(timeout=180):
                    raise TimeoutError("media model release capacity timeout")
                acquired += 1
            return _multi_runtime().release_workload(body.workload, body.gpu_id)
        finally:
            for _ in range(acquired):
                slots.release()

    try:
        released = await run_in_threadpool(execute)
    except TimeoutError as exc:
        raise HTTPException(429, "media model release capacity timeout") from exc
    except Exception as exc:
        logger.error(
            "media model release failed error_type=%s workload=%s",
            type(exc).__name__, body.workload,
        )
        raise HTTPException(500, "media model release failed") from exc
    return {
        "success": True,
        "workload": body.workload,
        "gpu_id": body.gpu_id,
        "released_instances": int(released),
    }


def _terminate_job_process_locked(job_id: str) -> None:
    process = _processes.pop(job_id, None)
    if process is None:
        return
    if process.poll() is None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait(timeout=5)
            except Exception:
                pass
        except Exception:
            pass
    else:
        try:
            process.wait(timeout=1)
        except Exception:
            pass


def _prune_stale_jobs(
    max_age_seconds: float | None = None,
    *,
    exclude_job_id: str | None = None,
) -> int:
    """Remove finished/failed/cancelled job directories older than `max_age_seconds` (default 2 hours)."""
    ttl = float(JOB_RETENTION_SECONDS if max_age_seconds is None else max_age_seconds)
    if not DATA_ROOT.is_dir():
        return 0
    now = time.time()
    pruned = 0
    with _lock:
        try:
            entries = list(DATA_ROOT.iterdir())
        except OSError:
            return 0
        for entry in entries:
            try:
                if not entry.is_dir() or entry.name == exclude_job_id:
                    continue
                proc = _processes.get(entry.name)
                if proc is not None and proc.poll() is None:
                    continue
                state_file = entry / "job.json"
                if not state_file.is_file():
                    continue
                state = json.loads(state_file.read_text(encoding="utf-8"))
                if state.get("state") not in TERMINAL_STATES:
                    continue
                stamp = float(
                    state.get("updated_at")
                    or state.get("cancelled_at")
                    or state.get("created_at")
                    or 0.0
                )
                if stamp <= 0.0:
                    stamp = float(state_file.stat().st_mtime)
                if (now - stamp) < ttl:
                    continue
                _terminate_job_process_locked(entry.name)
                for k in [k for k in _upload_locks if k[1] == entry.name]:
                    _upload_locks.pop(k, None)
                shutil.rmtree(entry, ignore_errors=True)
                pruned += 1
            except Exception as exc:
                logger.debug("skip stale job prune %s: %s", entry.name, exc)
    return pruned


@app.post("/v1/jobs")
def create_job(body: JobCreate, authorization: str | None = Header(default=None)):
    _auth(authorization)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    request_payload = body.model_dump()
    if _worker_role() == "gpu-only" and body.engine != "faiss_gpu":
        raise HTTPException(400, "gpu-only workers reject CPU jobs")
    if body.engine == "faiss_gpu":
        capabilities = _capabilities()
        healthy_gpu_ids = sorted(
            int(key) for key, value in capabilities.get("faiss_gpu_smoke_by_id", {}).items()
            if value is True
        )
        selected_gpu_ids = list(body.gpu_ids) or healthy_gpu_ids
        if not selected_gpu_ids or any(gpu_id not in healthy_gpu_ids for gpu_id in selected_gpu_ids):
            raise HTTPException(400, "requested FAISS GPU is unavailable")
        request_payload["gpu_ids"] = selected_gpu_ids
    job_id = hashlib.sha256(body.idempotency_key.encode("utf-8")).hexdigest()[:32]
    _prune_stale_jobs(exclude_job_id=job_id)
    directory = _job_dir(job_id)
    with _lock:
        if directory.exists():
            state = _recover_state(job_id, _read_state(job_id))
            if state["request"] != request_payload:
                raise HTTPException(409, "idempotency key already has a different request")
            return {"job_id": job_id, **state}
        directory.mkdir(parents=False)
        state = {
            "state": "uploading", "request": request_payload, "generation": 1,
            "lease_token": secrets.token_urlsafe(32), "lease_expires_at": time.time() + LEASE_SECONDS,
            "attempt": 0, "created_at": time.time(),
        }
        _write_state(job_id, state)
    return {"job_id": job_id, **state}


def _job_upload_lock(job_id: str) -> asyncio.Lock:
    loop_key = (id(asyncio.get_running_loop()), job_id)
    with _lock:
        lock = _upload_locks.get(loop_key)
        if lock is None:
            lock = asyncio.Lock()
            _upload_locks[loop_key] = lock
        return lock


def _sha256_file_sync(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cleanup_invalid_artifacts_sync(target: Path, remove_target: bool = False) -> None:
    if remove_target:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
    for stale in target.parent.glob(f"{target.name}.invalid.*"):
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass


def _append_chunk_sync(handle, chunk: bytes) -> None:
    handle.write(chunk)


@app.put("/v1/jobs/{job_id}/artifacts/{name}")
async def upload_artifact(
    job_id: str, name: str, request: Request,
    authorization: str | None = Header(default=None),
    x_lease_token: str | None = Header(default=None),
    x_generation: int | None = Header(default=None),
    x_upload_offset: int = Header(default=0),
    x_total_size: int = Header(gt=0),
    x_sha256: str | None = Header(default=None),
):
    _auth(authorization)
    if name not in UPLOAD_ARTIFACTS:
        raise HTTPException(400, "artifact is not allowed")
    if not x_sha256 or len(x_sha256) != 64:
        raise HTTPException(400, "artifact sha256 is required")
    if x_upload_offset < 0 or x_upload_offset > x_total_size:
        raise HTTPException(400, "invalid artifact upload offset")
    if x_total_size > ARTIFACT_MAX_BYTES:
        raise HTTPException(413, "artifact exceeds maximum allowed size")
    upload_lock = _job_upload_lock(job_id)
    async with upload_lock:
        state = _read_state(job_id)
        _validate_lease(state, x_lease_token or "", int(x_generation or 0))
        target = _job_dir(job_id) / name
        current = target.stat().st_size if target.exists() else 0
        if current != x_upload_offset:
            raise HTTPException(409, detail={"expected_offset": current})
        written = current
        handle = await asyncio.to_thread(target.open, "ab")
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                written += len(chunk)
                if written > ARTIFACT_MAX_BYTES:
                    raise HTTPException(413, "artifact exceeds maximum allowed size")
                if written > x_total_size:
                    raise HTTPException(400, "artifact exceeds declared size")
                await asyncio.to_thread(_append_chunk_sync, handle, chunk)
        except HTTPException:
            await asyncio.to_thread(handle.close)
            handle = None
            await asyncio.to_thread(_cleanup_invalid_artifacts_sync, target, True)
            raise
        except Exception:
            await asyncio.to_thread(handle.close)
            handle = None
            await asyncio.to_thread(_cleanup_invalid_artifacts_sync, target, False)
            raise
        finally:
            if handle is not None:
                await asyncio.to_thread(handle.close)
        size = target.stat().st_size
        if size > ARTIFACT_MAX_BYTES:
            await asyncio.to_thread(_cleanup_invalid_artifacts_sync, target, True)
            raise HTTPException(413, "artifact exceeds maximum allowed size")
        if size > x_total_size:
            await asyncio.to_thread(_cleanup_invalid_artifacts_sync, target, True)
            raise HTTPException(400, "artifact exceeds declared size")
        if size == x_total_size and x_sha256:
            actual_digest = await asyncio.to_thread(_sha256_file_sync, target)
            if not hmac.compare_digest(actual_digest, x_sha256):
                await asyncio.to_thread(_cleanup_invalid_artifacts_sync, target, True)
                raise HTTPException(422, "artifact hash mismatch")
            with _lock:
                state = _read_state(job_id)
                _validate_lease(state, x_lease_token or "", int(x_generation or 0))
                state.setdefault("artifacts", {})[name] = {
                    "size": size, "sha256": actual_digest, "verified": True,
                }
                state["state"] = "ready" if all(
                    state["artifacts"].get(item, {}).get("verified") for item in UPLOAD_ARTIFACTS
                ) else "uploading"
                _write_state(job_id, state)
        return {"offset": size, "complete": size == x_total_size}


@app.post("/v1/jobs/{job_id}/lease/renew")
def renew_lease(job_id: str, body: LeaseRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    with _lock:
        state = _read_state(job_id)
        _validate_lease(state, body.lease_token, body.generation)
        state["lease_expires_at"] = time.time() + LEASE_SECONDS
        _write_state(job_id, state)
    return {"lease_expires_at": state["lease_expires_at"], "generation": state["generation"]}


@app.post("/v1/jobs/{job_id}/start")
def start_job(job_id: str, body: LeaseRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    with _lock:
        state = _read_state(job_id)
        _validate_lease(state, body.lease_token, body.generation)
        if state["state"] == "succeeded":
            return state
        if state["state"] == "running":
            return state
        if state["state"] == "cancelled":
            raise HTTPException(409, "cancelled jobs cannot be restarted")
        running = sum(1 for item in _processes.values() if item.poll() is None)
        if running >= MAX_CONCURRENT:
            raise HTTPException(429, "worker concurrency limit reached")
        directory = _job_dir(job_id)
        artifacts = state.get("artifacts", {})
        if not all(artifacts.get(name, {}).get("verified") for name in UPLOAD_ARTIFACTS):
            raise HTTPException(409, "job artifacts are incomplete or unverified")
        request_data = state["request"]
        attempt = int(state.get("attempt", 0)) + 1
        if attempt > 2:
            raise HTTPException(409, "two-attempt ceiling reached")
        params = request_data.get("parameters", {})
        command = [
            sys.executable, str(WORKER_SCRIPT), "--embeddings", str(directory / "embeddings.npy"),
            "--output-dir", str(directory), "--engine", request_data["engine"],
            "--gpu-ids", ",".join(map(str, request_data.get("gpu_ids", []))),
            "--top-k", str(int(params.get("top_k", 32))), "--threshold", str(float(params.get("threshold", 0.55))),
            "--min-samples", str(int(params.get("min_samples", 2))), "--nlist", str(int(params.get("nlist", 32768))),
            "--nprobe", str(int(params.get("nprobe", 16))), "--attempt", str(attempt),
            "--train-size", str(int(params.get("train_size", 262144))),
            "--add-batch", str(int(params.get("add_batch", 131072))),
            "--query-batch", str(int(params.get("query_batch", 512))),
            "--input-hash", request_data["input_hash"],
        ]
        worker_env = os.environ.copy()
        reserved_threads = str(max(1, (os.cpu_count() or 4) - 4))
        worker_env.setdefault("OMP_NUM_THREADS", reserved_threads)
        worker_env.setdefault("MKL_NUM_THREADS", reserved_threads)
        repo_root = Path(__file__).resolve().parent
        extra_paths = [str(repo_root)]
        clean_sp = repo_root / ".envs" / "gallery-all-gpu-clean" / "Lib" / "site-packages"
        if clean_sp.is_dir():
            extra_paths.append(str(clean_sp))
        existing_pp = worker_env.get("PYTHONPATH", "")
        if existing_pp:
            extra_paths.append(existing_pp)
        worker_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(extra_paths))
        is_gpu_job = request_data.get("engine") == "faiss_gpu"
        watch_ready = threading.Event()

        def _watch_with_pstate(jid: str, proc: subprocess.Popen, att: int, gen: int) -> None:
            from services.worker_pstate import worker_pstate_busy
            with worker_pstate_busy(enabled=is_gpu_job):
                watch_ready.set()
                _watch(jid, proc, att, gen)

        if is_gpu_job:
            from services.worker_pstate import _ensure_controller as _ensure_pstate_ctrl
            ctrl = _ensure_pstate_ctrl()
            if ctrl is not None:
                with ctrl.busy():
                    process = subprocess.Popen(
                        command, cwd=str(repo_root), env=worker_env, start_new_session=True,
                    )
                    _processes[job_id] = process
                    state.update({"state": "running", "attempt": attempt, "pid": process.pid})
                    _write_state(job_id, state)
                    threading.Thread(
                        target=_watch_with_pstate, args=(job_id, process, attempt, state["generation"]), daemon=True
                    ).start()
                    watch_ready.wait(timeout=1.0)
                return state

        process = subprocess.Popen(
            command, cwd=str(repo_root), env=worker_env, start_new_session=True,
        )
        _processes[job_id] = process
        state.update({"state": "running", "attempt": attempt, "pid": process.pid})
        _write_state(job_id, state)
        threading.Thread(
            target=_watch_with_pstate, args=(job_id, process, attempt, state["generation"]), daemon=True
        ).start()
    return state


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, authorization: str | None = Header(default=None)):
    _auth(authorization)
    with _lock:
        state = _recover_state(job_id, _read_state(job_id))
        if state.get("state") == "running" and not _pid_alive(state.get("pid")):
            try:
                if not _publish_result(job_id, state, state["attempt"], state["generation"]):
                    state.update({"state": "failed", "exit_code": None, "publish_error": "worker exited without result"})
                    _write_state(job_id, state)
            except Exception as exc:
                state.update({"state": "failed", "publish_error": f"{type(exc).__name__}: {exc}"})
                _write_state(job_id, state)
    return {key: value for key, value in state.items() if key != "lease_token"}


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str, body: LeaseRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    with _lock:
        state = _read_state(job_id)
        _validate_lease(state, body.lease_token, body.generation)
        process = _processes.get(job_id)
        if process is not None and process.poll() is None:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if hasattr(os, "killpg"):
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait(timeout=5)
        state.update({"state": "cancelled", "cancelled_at": time.time()})
        _write_state(job_id, state)
    return {"state": "cancelled", "generation": state["generation"]}


@app.delete("/v1/jobs/{job_id}")
def delete_job(job_id: str, authorization: str | None = Header(default=None)):
    _auth(authorization)
    directory = _job_dir(job_id)
    with _lock:
        if not directory.exists():
            raise HTTPException(404, "job not found")
        _terminate_job_process_locked(job_id)
        for k in [k for k in _upload_locks if k[1] == job_id]:
            _upload_locks.pop(k, None)
        shutil.rmtree(directory, ignore_errors=True)
    return {"deleted": True, "job_id": job_id}


@app.get("/v1/jobs/{job_id}/artifacts/{name}")
def download_result(job_id: str, name: str, authorization: str | None = Header(default=None)):
    _auth(authorization)
    if name not in RESULT_ARTIFACTS:
        raise HTTPException(400, "result artifact is not allowed")
    state = _read_state(job_id)
    if state["state"] != "succeeded":
        raise HTTPException(409, "job is not complete")
    path = _job_dir(job_id) / name
    if not path.is_file():
        raise HTTPException(404, "result artifact missing")
    metadata = state.get("results", {}).get(name, {})
    return FileResponse(path, headers={"X-Sha256": metadata.get("sha256", "")})


# ════════════════════════════════════════════════════════════════
# Universal Light-Media & Model-Aligned AI Offload Endpoints (v2)
# ════════════════════════════════════════════════════════════════

_VIDEO_UPLOAD_MAX_BYTES = max(
    1024 * 1024,
    int(os.environ.get("AISMART_WORKER_MAX_VIDEO_BYTES", str(24 * 1024 * 1024 * 1024))),
)
_ALIGNED_AI_WORKLOADS = frozenset({"search", "wd", "ram", "scene", "face"})


class LightMediaItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content_b64: str = Field(default="")
    extension: str = Field(default=".jpg", max_length=16)
    file_type: str = Field(default="image", max_length=16)
    thumbnail: bool = False


class ThumbnailBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[LightMediaItem] = Field(min_length=1, max_length=128)
    short_edge: int = Field(default=320, ge=64, le=2048)
    quality: int = Field(default=75, ge=10, le=100)
    avif_effort: int | None = Field(default=None, ge=1, le=8)
    avif_speed: int | None = Field(default=None, ge=0, le=10)
    media_workers: int | None = Field(default=None, ge=1, le=128)


class ColorBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[LightMediaItem] = Field(min_length=1, max_length=128)
    n_colors: int = Field(default=10, ge=1, le=32)
    media_workers: int | None = Field(default=None, ge=1, le=128)


class LightMediaProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workloads: list[str] = Field(min_length=1, max_length=2)
    items: list[LightMediaItem] = Field(min_length=1, max_length=128)
    short_edge: int = Field(default=320, ge=64, le=2048)
    quality: int = Field(default=75, ge=10, le=100)
    avif_effort: int | None = Field(default=None, ge=1, le=8)
    avif_speed: int | None = Field(default=None, ge=0, le=10)
    n_colors: int = Field(default=10, ge=1, le=32)
    media_workers: int | None = Field(default=None, ge=1, le=128)


class AlignedAiInferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workloads: list[str] = Field(min_length=1, max_length=5)
    items: list[LightMediaItem] = Field(min_length=1, max_length=128)
    model_spec: dict | None = None
    device: str | None = Field(default=None, max_length=64)
    gpu_ids: list[int] | None = Field(default=None, max_length=64)
    cpu_threads: int | None = Field(default=None, ge=1, le=128)


async def _read_bounded_raw_body(request: Request) -> bytes:
    max_bytes = _media_max_body_bytes()
    declared = request.headers.get("content-length")
    if declared:
        try:
            if int(declared) > max_bytes:
                raise HTTPException(413, "request body is too large")
        except ValueError as exc:
            raise HTTPException(400, "invalid content-length header") from exc
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(413, "request body is too large")
    if not buf:
        raise HTTPException(422, "request body is empty")
    return bytes(buf)


def _parse_json_bytes(raw_buf: bytes) -> dict:
    try:
        parsed = json.loads(raw_buf)
    except Exception as exc:
        raise HTTPException(422, "invalid JSON payload") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(422, "JSON payload must be an object")
    return parsed


async def _read_bounded_json_body(request: Request) -> dict:
    raw_buf = await _read_bounded_raw_body(request)
    if len(raw_buf) >= 65536:
        return await run_in_threadpool(_parse_json_bytes, raw_buf)
    return _parse_json_bytes(raw_buf)


def _decode_light_items(items: list[LightMediaItem]) -> list[dict]:
    decoded = []
    total_bytes = 0
    for item in items:
        try:
            raw = base64.b64decode(item.content_b64, validate=True)
        except Exception as exc:
            raise HTTPException(422, "invalid base64 media item") from exc
        total_bytes += len(raw)
        if total_bytes > MEDIA_MAX_INPUT_BYTES:
            raise HTTPException(413, "decoded media batch exceeds size limit")
        decoded.append({
            "bytes": raw,
            "extension": item.extension,
            "file_type": item.file_type,
            "thumbnail": bool(item.thumbnail),
        })
    return decoded


@app.post("/v2/media/thumbnail")
async def worker_media_thumbnail(
    request: Request,
    authorization: str | None = Header(default=None),
):
    _auth(authorization)
    if _worker_role() == "gpu-only":
        raise HTTPException(400, "gpu-only workers reject CPU media thumbnail jobs")
    parsed = await _read_bounded_json_body(request)
    try:
        body = ThumbnailBatchRequest.model_validate(parsed)
    except ValidationError as exc:
        raise HTTPException(422, detail=exc.errors()) from exc
    from services.worker_cpu_media import process_media_batch_stateless

    def _exec_thumb():
        decoded = _decode_light_items(body.items)
        return process_media_batch_stateless(
            decoded,
            ["thumbnail"],
            short_edge=body.short_edge,
            quality=body.quality,
            avif_effort=body.avif_effort,
            avif_speed=body.avif_speed,
            max_workers=body.media_workers,
        )

    started = time.perf_counter()
    results = await run_in_threadpool(_exec_thumb)
    return {
        "success": True,
        "items": [row["thumbnail"] for row in results],
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


@app.post("/v2/media/color")
async def worker_media_color(
    request: Request,
    authorization: str | None = Header(default=None),
):
    _auth(authorization)
    if _worker_role() == "gpu-only":
        raise HTTPException(400, "gpu-only workers reject CPU media color jobs")
    parsed = await _read_bounded_json_body(request)
    try:
        body = ColorBatchRequest.model_validate(parsed)
    except ValidationError as exc:
        raise HTTPException(422, detail=exc.errors()) from exc
    from services.worker_cpu_media import process_media_batch_stateless

    def _exec_color():
        decoded = _decode_light_items(body.items)
        return process_media_batch_stateless(
            decoded,
            ["color"],
            n_colors=body.n_colors,
            max_workers=body.media_workers,
        )

    started = time.perf_counter()
    results = await run_in_threadpool(_exec_color)
    return {
        "success": True,
        "items": [row["color"] for row in results],
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


@app.post("/v2/media/process")
async def worker_media_process(
    request: Request,
    authorization: str | None = Header(default=None),
):
    _auth(authorization)
    if _worker_role() == "gpu-only":
        raise HTTPException(400, "gpu-only workers reject CPU media jobs")
    parsed = await _read_bounded_json_body(request)
    try:
        body = LightMediaProcessRequest.model_validate(parsed)
    except ValidationError as exc:
        raise HTTPException(422, detail=exc.errors()) from exc
    workloads = list(dict.fromkeys(body.workloads))
    if any(w not in {"thumbnail", "color"} for w in workloads):
        raise HTTPException(400, "unsupported light media workload")
    from services.worker_cpu_media import process_media_batch_stateless

    def _exec_process():
        decoded = _decode_light_items(body.items)
        return process_media_batch_stateless(
            decoded,
            workloads,
            short_edge=body.short_edge,
            quality=body.quality,
            avif_effort=body.avif_effort,
            avif_speed=body.avif_speed,
            n_colors=body.n_colors,
            max_workers=body.media_workers,
        )

    started = time.perf_counter()
    results = await run_in_threadpool(_exec_process)
    return {
        "success": True,
        "workloads": workloads,
        "items": results,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


@app.post("/v2/media/video-thumbnail")
async def worker_media_video_thumbnail(
    request: Request,
    authorization: str | None = Header(default=None),
    x_video_extension: str | None = Header(default=".mp4"),
    x_thumb_short_edge: int | None = Header(default=320),
    x_thumb_quality: int | None = Header(default=75),
    x_thumb_avif_speed: int | None = Header(default=None),
):
    """Stream a raw video file of any size (up to 8 GB) to disk, extract thumbnail, and clean up."""
    _auth(authorization)
    if _worker_role() == "gpu-only":
        raise HTTPException(400, "gpu-only workers reject CPU media video-thumbnail jobs")
    from services.worker_cpu_media import (
        _generate_video_thumbnail_stateless,
        _safe_extension,
        default_avif_speed,
    )
    from services import thumbnail as thumb_mod

    ext = _safe_extension(x_video_extension or ".mp4", ".mp4")
    se = max(64, min(2048, int(x_thumb_short_edge or 320)))
    q = max(10, min(100, int(x_thumb_quality or 75)))
    spd = default_avif_speed() if x_thumb_avif_speed is None else max(0, min(10, int(x_thumb_avif_speed)))
    avif_ok = bool(getattr(thumb_mod, "PILLOW_AVIF_SUPPORT", False))

    declared = request.headers.get("content-length")
    if declared:
        try:
            if int(declared) > _VIDEO_UPLOAD_MAX_BYTES:
                raise HTTPException(413, "video payload exceeds worker upload limit")
        except ValueError as exc:
            raise HTTPException(400, "invalid content-length header") from exc

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="aismart_wvthumb_") as tmpdir:
        tmp_path = Path(tmpdir) / f"input{ext}"
        written = 0
        with open(tmp_path, "wb") as handle:
            async for chunk in request.stream():
                written += len(chunk)
                if written > _VIDEO_UPLOAD_MAX_BYTES:
                    raise HTTPException(413, "video payload exceeds worker upload limit")
                handle.write(chunk)
        if written == 0:
            raise HTTPException(400, "empty video payload")

        ok, tbytes, mime, ow, oh, err = await run_in_threadpool(
            _generate_video_thumbnail_stateless,
            str(tmp_path),
            se,
            q,
            avif_ok,
            spd,
        )
        return {
            "success": bool(ok and tbytes),
            "thumb_b64": base64.b64encode(tbytes).decode("ascii") if ok and tbytes else "",
            "mime": mime if ok and tbytes else "",
            "orig_width": int(ow),
            "orig_height": int(oh),
            "error_code": "" if (ok and tbytes) else (err or "video_decode_failed"),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }


@app.post("/v2/media/video-transcode")
async def worker_video_transcode(
    request: Request,
    authorization: str | None = Header(default=None),
    x_video_extension: str | None = Header(default=".mkv"),
    x_prefer_nvenc: str | None = Header(default="1"),
    x_nvenc_gpu_id: str | None = Header(default=None),
    x_force_cpu: str | None = Header(default=None),
    x_cpu_threads: str | None = Header(default=None),
):
    _auth(authorization)
    if _worker_role() == "gpu-only":
        raise HTTPException(400, "gpu-only workers reject CPU video transcode jobs")
    from services.worker_cpu_media import _safe_extension, transcode_video_file_stream

    ext = _safe_extension(x_video_extension if isinstance(x_video_extension, str) else ".mkv", ".mkv")
    prefer_nvenc_raw = x_prefer_nvenc if isinstance(x_prefer_nvenc, str) else "1"
    prefer_nvenc = prefer_nvenc_raw.strip().lower() not in {"0", "false", "no", "off"}
    force_cpu_raw = x_force_cpu if isinstance(x_force_cpu, str) else "0"
    force_cpu = force_cpu_raw.strip().lower() in {"1", "true", "yes", "on"}
    gpu_id = None
    if isinstance(x_nvenc_gpu_id, str) and x_nvenc_gpu_id.strip().isdigit():
        gpu_id = max(0, min(63, int(x_nvenc_gpu_id.strip())))
    cpu_threads = None
    if isinstance(x_cpu_threads, str) and x_cpu_threads.strip().isdigit():
        cpu_threads = max(1, min(128, int(x_cpu_threads.strip())))
    declared = request.headers.get("content-length")
    if declared:
        try:
            if int(declared) > _VIDEO_UPLOAD_MAX_BYTES:
                raise HTTPException(413, "video payload exceeds worker upload limit")
        except ValueError as exc:
            raise HTTPException(400, "invalid content-length header") from exc

    tmpdir = tempfile.TemporaryDirectory(prefix="aismart_wtranscode_")
    tmp_path = Path(tmpdir.name) / f"input{ext}"
    written = 0
    try:
        with tmp_path.open("wb") as handle:
            async for chunk in request.stream():
                written += len(chunk)
                if written > _VIDEO_UPLOAD_MAX_BYTES:
                    raise HTTPException(413, "video payload exceeds worker upload limit")
                handle.write(chunk)
        if written == 0:
            raise HTTPException(400, "empty video payload")
    except Exception:
        tmpdir.cleanup()
        raise

    extra_stream_kwargs: dict = {}
    if gpu_id is not None:
        extra_stream_kwargs["gpu_id"] = gpu_id
    if force_cpu:
        extra_stream_kwargs["force_cpu"] = True
    if cpu_threads is not None:
        extra_stream_kwargs["cpu_threads"] = cpu_threads
    return StreamingResponse(
        transcode_video_file_stream(
            tmp_path,
            tmpdir,
            prefer_nvenc=prefer_nvenc,
            **extra_stream_kwargs,
        ),
        media_type="video/mp4",
        headers={"Cache-Control": "no-cache", "Content-Encoding": "identity"},
    )


@app.post("/v2/media/video-index")
async def worker_video_index(
    request: Request,
    authorization: str | None = Header(default=None),
    x_video_extension: str | None = Header(default=".mp4"),
    x_model_spec: str | None = Header(default=None),
    x_compute_device: str | None = Header(default=None),
    x_compute_gpu_ids: str | None = Header(default=None),
):
    _auth(authorization)
    from services.worker_cpu_media import _safe_extension, get_aligned_ai_runtime

    ext = _safe_extension(x_video_extension if isinstance(x_video_extension, str) else ".mp4", ".mp4")
    model_spec = None
    if isinstance(x_model_spec, str) and x_model_spec:
        try:
            parsed_spec = json.loads(x_model_spec)
            if not isinstance(parsed_spec, dict):
                raise ValueError("model spec must be a JSON object")
            model_spec = parsed_spec
        except Exception as exc:
            raise HTTPException(422, "invalid X-Model-Spec header") from exc
    req_device = x_compute_device if isinstance(x_compute_device, str) and x_compute_device.strip() else None
    req_gpu_ids = None
    if isinstance(x_compute_gpu_ids, str):
        raw_g = x_compute_gpu_ids.strip()
        if raw_g == "none":
            req_gpu_ids = []
        elif raw_g:
            try:
                req_gpu_ids = [int(p.strip()) for p in raw_g.split(",") if p.strip()]
            except ValueError as exc:
                raise HTTPException(422, "invalid X-Compute-Gpu-Ids header") from exc

    declared = request.headers.get("content-length")
    if declared:
        try:
            if int(declared) > _VIDEO_UPLOAD_MAX_BYTES:
                raise HTTPException(413, "video payload exceeds worker upload limit")
        except ValueError as exc:
            raise HTTPException(400, "invalid content-length header") from exc

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="aismart_wvidx_") as tmpdir:
        tmp_path = Path(tmpdir) / f"input{ext}"
        written = 0
        with tmp_path.open("wb") as handle:
            async for chunk in request.stream():
                written += len(chunk)
                if written > _VIDEO_UPLOAD_MAX_BYTES:
                    raise HTTPException(413, "video payload exceeds worker upload limit")
                handle.write(chunk)
        if written == 0:
            raise HTTPException(400, "empty video payload")

        try:
            runtime = get_aligned_ai_runtime()
            result = await run_in_threadpool(
                runtime.index_video_file,
                str(tmp_path),
                model_spec,
                device=req_device,
                gpu_ids=req_gpu_ids,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            logger.error("worker video-index failed: %s", exc, exc_info=True)
            raise HTTPException(500, "worker video indexing runtime failed") from exc

    result["success"] = True
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    return result


@app.post("/v2/ai/infer")
async def worker_aligned_ai_infer(
    request: Request,
    authorization: str | None = Header(default=None),
):
    _auth(authorization)
    parsed = await _read_bounded_json_body(request)
    try:
        body = AlignedAiInferRequest.model_validate(parsed)
    except ValidationError as exc:
        raise HTTPException(422, detail=exc.errors()) from exc
    workloads = list(dict.fromkeys(body.workloads))
    if any(w not in _ALIGNED_AI_WORKLOADS for w in workloads):
        raise HTTPException(400, "unsupported aligned AI workload")
    from services.worker_cpu_media import get_aligned_ai_runtime

    def _exec_ai():
        decoded = _decode_light_items(body.items)
        payloads = [item["bytes"] for item in decoded]
        runtime = get_aligned_ai_runtime()
        return runtime.infer_batch_detailed(
            payloads,
            workloads,
            model_spec=body.model_spec,
            device=body.device,
            gpu_ids=body.gpu_ids,
            cpu_threads=body.cpu_threads,
        )

    started = time.perf_counter()
    try:
        outputs, used_device = await run_in_threadpool(_exec_ai)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.error("worker aligned AI infer failed: %s", exc, exc_info=True)
        raise HTTPException(500, "worker aligned AI runtime failed") from exc
    return {
        "success": True,
        "workloads": workloads,
        "device": used_device,
        "items": outputs,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("AISMART_WORKER_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = int(os.environ.get("AISMART_WORKER_PORT", "8787"))
    uvicorn.run(app, host=host, port=port, workers=1, **_server_kwargs())
