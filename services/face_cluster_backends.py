# PURPOSE: Resolve and preflight hardware-neutral face clustering backends and transports.
# WHEN: A face clustering run must prove runtime, GPU, SSH, and disk readiness before export.
# MAINTAIN: Keep backend selection deterministic and side-effect free until preflight succeeds.
# DO NOT: Read photo data, export embeddings, or silently select SSH transport.
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


CPU_SMALL_LIMIT = 5000
BACKENDS = {"auto", "cpu-small", "faiss-cpu", "faiss-gpu"}
TRANSPORTS = {"local", "ssh", "worker-api", "remote-compute"}


@dataclass(frozen=True)
class ClusterPlan:
    backend: str
    transport: str
    python: str
    gpu_ids: tuple
    host: str = ""
    remote_root: str = ""
    conda_env: str = ""
    conda_executable: str = ""
    endpoint: str = ""
    token: str = ""
    ca_ref: str = ""
    fallback_nodes: tuple = ()
    workload_hash: str = ""

    @property
    def worker_engine(self):
        return self.backend.replace("-", "_")

    def manifest_values(self):
        return {
            "backend": self.backend,
            "transport": self.transport,
            "gpu_ids": list(self.gpu_ids),
        }


def _setting(name, default=""):
    return os.environ.get(name, default).strip()


def _worker_token():
    direct = _setting("AISMART_FACE_CLUSTER_WORKER_TOKEN")
    token_file = _setting("AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE")
    if direct and token_file:
        raise RuntimeError("worker-api cannot use both direct and file tokens")
    if not token_file:
        return direct
    path = Path(token_file).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError("worker-api token file is unavailable")
    token = path.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("worker-api token file is empty")
    return token


def _worker_ca_ref():
    value = _setting("AISMART_FACE_CLUSTER_WORKER_CA_FILE")
    if not value:
        return ""
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError("worker-api CA file is unavailable")
    return str(path)


def _gpu_ids():
    raw = _setting("AISMART_FACE_CLUSTER_GPU_IDS", "auto").lower()
    if raw in {"", "auto"}:
        return ()
    try:
        values = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as exc:
        raise ValueError("AISMART_FACE_CLUSTER_GPU_IDS must contain integer ids") from exc
    if len(values) != len(set(values)) or any(value < 0 for value in values):
        raise ValueError("AISMART_FACE_CLUSTER_GPU_IDS must contain unique non-negative ids")
    return values


def _remote_values(required):
    values = {
        "host": _setting("AISMART_FACE_CLUSTER_SSH"),
        "remote_root": _setting("AISMART_FACE_CLUSTER_REMOTE_DIR"),
        "conda_env": _setting("AISMART_FACE_CLUSTER_CONDA_ENV"),
        "conda_executable": _setting("AISMART_FACE_CLUSTER_CONDA"),
    }
    if required and not all(values.values()):
        raise RuntimeError(
            "SSH transport requires AISMART_FACE_CLUSTER_SSH, _REMOTE_DIR, _CONDA, and _CONDA_ENV"
        )
    if not any(values.values()):
        return values
    if not all(values.values()):
        raise RuntimeError("partial SSH face cluster configuration is not allowed")
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+", values["host"]):
        raise ValueError("invalid AISMART_FACE_CLUSTER_SSH")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", values["remote_root"]):
        raise ValueError("invalid AISMART_FACE_CLUSTER_REMOTE_DIR")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", values["conda_env"]):
        raise ValueError("invalid AISMART_FACE_CLUSTER_CONDA_ENV")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", values["conda_executable"]):
        raise ValueError("invalid AISMART_FACE_CLUSTER_CONDA")
    values["remote_root"] = values["remote_root"].rstrip("/")
    return values


def _local_python():
    configured = _setting("AISMART_FACE_CLUSTER_LOCAL_PYTHON")
    executable = Path(configured or sys.executable).expanduser().resolve()
    if not executable.is_file():
        raise ValueError("AISMART_FACE_CLUSTER_LOCAL_PYTHON must point to a Python executable")
    return str(executable)


def _run_json(command, description):
    try:
        completed = subprocess.run(
            command, check=True, text=True, capture_output=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"face cluster preflight failed: {description}") from exc
    try:
        return json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"face cluster preflight returned invalid output: {description}") from exc


def _probe_script():
    return (
        "import json\n"
        "r={'faiss_cpu':False,'faiss_gpu':False,'gpu_count':0}\n"
        "try:\n"
        " import faiss\n"
        " r['faiss_cpu']=hasattr(faiss,'IndexIVFFlat')\n"
        " r['faiss_gpu']=hasattr(faiss,'StandardGpuResources') and hasattr(faiss,'GpuIndexIVFFlat')\n"
        "except Exception: pass\n"
        "try:\n"
        " import torch\n"
        " r['gpu_count']=torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
        "except Exception: pass\n"
        "print(json.dumps(r))"
    )


def _probe_runtime(transport, python, remote):
    if transport == "local":
        return _run_json([python, "-c", _probe_script()], "local runtime probe")
    if transport == "worker-api":
        from services.face_worker_client import handshake

        ca_ref = remote.get("ca_ref") or None
        response = (
            handshake(remote["endpoint"], remote["token"], ("cluster",), ca_ref=ca_ref)
            if ca_ref else handshake(remote["endpoint"], remote["token"], ("cluster",))
        )
        if str(response.get("protocol", "")).split(".")[0] != "1":
            raise RuntimeError("worker API protocol major version is incompatible")
        capabilities = response.get("capabilities", {})
        gpu_ids = list(capabilities.get("faiss_gpu_ids") or [
            int(key) for key, value in capabilities.get("faiss_gpu_smoke_by_id", {}).items()
            if value is True
        ])
        return {
            "faiss_cpu": bool(capabilities.get("faiss_cpu_smoke")),
            "faiss_gpu": bool(capabilities.get("faiss_gpu_smoke")) or bool(gpu_ids),
            "gpu_count": max(len(capabilities.get("gpus", [])), len(gpu_ids)),
            "gpu_ids": gpu_ids,
            "gpu_smoke_by_id": capabilities.get("faiss_gpu_smoke_by_id", {}),
            "disk_free": int(capabilities.get("disk_free", 0)),
        }
    command = " ".join((
        remote["conda_executable"], "run", "-n", remote["conda_env"],
        "python", "-c", shlex.quote(_probe_script()),
    ))
    return _run_json(["ssh", remote["host"], command], "SSH runtime probe")


def _select_backend(requested, transport, face_count, capabilities):
    if requested not in BACKENDS:
        raise ValueError(f"unsupported face cluster backend: {requested}")
    if requested == "auto":
        if transport == "ssh":
            raise RuntimeError("backend=auto is not allowed with SSH transport; choose faiss-cpu or faiss-gpu")
        if capabilities["faiss_gpu"] and capabilities["gpu_count"]:
            return "faiss-gpu"
        if transport == "worker-api":
            raise RuntimeError("remote worker exposes no healthy GPU backend")
        if face_count <= CPU_SMALL_LIMIT:
            return "cpu-small"
        if capabilities["faiss_cpu"]:
            return "faiss-cpu"
        raise RuntimeError("no scalable local face cluster backend is available; install faiss-cpu or faiss-gpu")
    return requested


def _validate_backend(backend, face_count, gpu_ids, capabilities):
    if backend == "cpu-small" and face_count > CPU_SMALL_LIMIT:
        raise RuntimeError(f"cpu-small supports at most {CPU_SMALL_LIMIT} faces")
    if backend == "faiss-cpu" and not capabilities["faiss_cpu"]:
        raise RuntimeError("faiss-cpu backend is unavailable in the selected runtime")
    if backend == "faiss-gpu":
        if not capabilities["faiss_gpu"]:
            raise RuntimeError("faiss-gpu backend is unavailable in the selected runtime")
        if not gpu_ids:
            raise RuntimeError("faiss-gpu requires at least one GPU id")
        available_gpu_ids = set(capabilities.get("gpu_ids") or range(int(capabilities["gpu_count"])))
        if any(gpu_id not in available_gpu_ids for gpu_id in gpu_ids):
            raise RuntimeError("configured GPU id is not available in the selected runtime")
        smoke_by_id = capabilities.get("gpu_smoke_by_id")
        if smoke_by_id and any(smoke_by_id.get(str(gpu_id)) is not True for gpu_id in gpu_ids):
            raise RuntimeError("one or more configured GPUs failed the real FAISS kernel smoke")


def _required_bytes(face_count, dimension):
    return int(face_count) * int(dimension) * 4 + int(face_count) * 16 + 2 * 1024**3


def _select_worker_semantic_pool(nodes):
    pools = {}
    for node in nodes:
        digest = str(
            node.get("handshake", {}).get("workload_config_hashes", {}).get(
                "face_cluster", ""
            )
        )
        if len(digest) == 64:
            pools.setdefault(digest, []).append(node)
    if not pools:
        raise RuntimeError("no worker exposes a valid face_cluster semantic hash")
    digest, selected = min(
        pools.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )
    return digest, selected


def _preflight_remote_compute(face_count: int, dimension: int, staging_root: Path, *, required: bool):
    from services import remote_compute as _rc

    targets = _rc._select_ordered_targets("face_cluster")
    if not targets:
        if required or _rc.is_remote_only("face_cluster"):
            raise _rc.RemoteComputeUnavailable("No healthy remote compute worker supports 'face_cluster'")
        return None

    target = targets[0]
    hs_caps = (target.get("handshake") or {}).get("capabilities") or {}
    plan_cfg = target.get("exec_plan") or {}
    summary = target.get("summary") or {}
    faiss_gpus = [int(g) for g in (hs_caps.get("faiss_gpu_ids") or summary.get("gpu_ids") or [])]
    if plan_cfg.get("device") == "cpu":
        gpu_ids = ()
    elif plan_cfg.get("effective_gpu_ids"):
        allowed = {int(g) for g in plan_cfg["effective_gpu_ids"]}
        gpu_ids = tuple(g for g in faiss_gpus if g in allowed)
    else:
        gpu_ids = tuple(faiss_gpus)

    requested = _setting("AISMART_FACE_CLUSTER_BACKEND", "auto")
    if requested not in BACKENDS:
        raise ValueError(f"unsupported face cluster backend: {requested}")
    if requested == "auto":
        if gpu_ids and face_count >= 2000:
            backend = "faiss-gpu"
        elif hs_caps.get("faiss_cpu_smoke") and face_count >= 2000:
            backend = "faiss-cpu"
        elif face_count <= CPU_SMALL_LIMIT:
            backend = "cpu-small"
        elif gpu_ids:
            backend = "faiss-gpu"
        else:
            backend = "faiss-cpu"
    else:
        backend = requested

    required_bytes = _required_bytes(face_count, dimension)
    staging_root = Path(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(staging_root).free < required_bytes:
        raise RuntimeError("insufficient local staging disk space for face clustering")

    return ClusterPlan(
        backend=backend,
        transport="remote-compute",
        python=_local_python(),
        gpu_ids=gpu_ids if backend == "faiss-gpu" else (),
        endpoint=str(target.get("endpoint") or ""),
    )


def preflight_local_fallback(face_count: int, dimension: int, staging_root: Path) -> ClusterPlan:
    """Resolve a strictly local execution plan when remote_preferred workers become unavailable."""
    face_count = int(face_count)
    dimension = int(dimension)
    python = _local_python()
    capabilities = _probe_runtime("local", python, {})
    requested = _setting("AISMART_FACE_CLUSTER_BACKEND", "auto")
    legacy_engine = _setting("AISMART_FACE_CLUSTER_ENGINE")
    if requested == "auto" and legacy_engine:
        requested = "faiss-gpu" if legacy_engine in {"faiss_ivfflat", "exact_topk"} else requested
    configured_gpu_ids = _gpu_ids()
    backend = _select_backend(requested, "local", face_count, capabilities)
    gpu_ids = configured_gpu_ids or tuple(int(value) for value in capabilities.get("gpu_ids", []))
    if backend == "faiss-gpu" and not gpu_ids:
        gpu_ids = tuple(range(int(capabilities.get("gpu_count", 0))))
    _validate_backend(backend, face_count, gpu_ids, capabilities)
    required_bytes = _required_bytes(face_count, dimension)
    staging_root = Path(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(staging_root).free < required_bytes:
        raise RuntimeError("insufficient local staging disk space for face clustering")
    return ClusterPlan(
        backend=backend,
        transport="local",
        python=python,
        gpu_ids=gpu_ids if backend == "faiss-gpu" else (),
    )


def preflight_cluster(face_count, dimension, staging_root):
    """Resolve a complete execution plan before any large embedding export."""
    face_count = int(face_count)
    dimension = int(dimension)
    if face_count < 1 or dimension < 1:
        raise ValueError("face_count and dimension must be positive")
    raw_transport = _setting("AISMART_FACE_CLUSTER_TRANSPORT", "")
    if not raw_transport:
        try:
            from services import remote_compute as _rc
            try_rc = _rc.should_try_remote("face_cluster")
            rc_only = _rc.is_remote_only("face_cluster")
        except Exception:
            try_rc = False
            rc_only = False
        if try_rc:
            rc_plan = _preflight_remote_compute(
                face_count, dimension, Path(staging_root), required=rc_only
            )
            if rc_plan is not None:
                return rc_plan
        transport = "local"
    else:
        transport = raw_transport

    if transport not in TRANSPORTS:
        raise ValueError(f"unsupported face cluster transport: {transport}")
    if transport == "remote-compute":
        rc_plan = _preflight_remote_compute(
            face_count, dimension, Path(staging_root), required=True
        )
        assert rc_plan is not None
        return rc_plan

    remote = _remote_values(required=False)
    if transport == "ssh":
        remote = _remote_values(required=True)
    elif transport == "worker-api":
        endpoint = _setting("AISMART_FACE_CLUSTER_WORKER_URL")
        token = _worker_token()
        if endpoint and token:
            remote = {
                "endpoint": endpoint, "token": token,
                "ca_ref": _worker_ca_ref(), "fallback_nodes": (),
            }
        elif endpoint or token:
            raise RuntimeError("partial worker-api endpoint configuration is not allowed")
        else:
            import config
            from services.worker_registry import healthy_nodes

            requested_backend = _setting("AISMART_FACE_CLUSTER_BACKEND", "auto")
            probe_backend = "faiss-cpu" if requested_backend == "faiss-cpu" else "faiss-gpu"
            nodes = healthy_nodes(
                config.DATABASE_DIR, probe_backend, workloads=("cluster",)
            )
            workload_hash, nodes = _select_worker_semantic_pool(nodes)
            remote = {
                "endpoint": nodes[0]["endpoint"], "token": nodes[0]["token"],
                "ca_ref": nodes[0].get("ca_ref") or "",
                "fallback_nodes": tuple(
                    (node["endpoint"], node["token"], node.get("ca_ref"))
                    for node in nodes[1:]
                ),
                "workload_hash": workload_hash,
            }
    python = _local_python()
    capabilities = _probe_runtime(transport, python, remote)
    requested = _setting("AISMART_FACE_CLUSTER_BACKEND", "auto")
    legacy_engine = _setting("AISMART_FACE_CLUSTER_ENGINE")
    if requested == "auto" and legacy_engine:
        requested = "faiss-gpu" if legacy_engine in {"faiss_ivfflat", "exact_topk"} else requested
    configured_gpu_ids = _gpu_ids()
    backend = _select_backend(requested, transport, face_count, capabilities)
    gpu_ids = configured_gpu_ids or tuple(int(value) for value in capabilities.get("gpu_ids", []))
    if backend == "faiss-gpu" and not gpu_ids:
        gpu_ids = tuple(range(int(capabilities.get("gpu_count", 0))))
    _validate_backend(backend, face_count, gpu_ids, capabilities)

    required = _required_bytes(face_count, dimension)
    staging_root = Path(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(staging_root).free < required:
        raise RuntimeError("insufficient local staging disk space for face clustering")
    if transport == "ssh":
        disk_script = (
            "import json,shutil; "
            f"print(json.dumps({{'free':shutil.disk_usage({remote['remote_root']!r}).free}}))"
        )
        disk_command = " ".join((
            "mkdir", "-p", shlex.quote(f"{remote['remote_root']}/runs"), "&&",
            remote["conda_executable"], "run", "-n", remote["conda_env"],
            "python", "-c", shlex.quote(disk_script),
        ))
        remote_disk = _run_json(["ssh", remote["host"], disk_command], "remote disk probe")
        if int(remote_disk.get("free", 0)) < required:
            raise RuntimeError("insufficient remote staging disk space for face clustering")
    elif transport == "worker-api" and int(capabilities.get("disk_free", 0)) < required:
        raise RuntimeError("insufficient worker staging disk space for face clustering")
    return ClusterPlan(
        backend=backend,
        transport=transport,
        python=python,
        gpu_ids=gpu_ids if backend == "faiss-gpu" else (),
        **remote,
    )
