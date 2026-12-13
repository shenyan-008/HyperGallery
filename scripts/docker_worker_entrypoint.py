# PURPOSE: Container entrypoint for the universal multi-GPU/CPU AISmart Gallery Compute Worker.
# WHEN: Invoked by docker/worker-all-gpu.Dockerfile at container startup.
# MAINTAIN: Pre-populate LD_LIBRARY_PATH before execve so ld.so loads pip/conda NVIDIA libraries,
#           support offline ram wheel fallback, enforce PCI_BUS_ID ordering, and drop root to PUID/PGID.
# DO NOT: Print plaintext access tokens to stdout/logs or run uvicorn as root when PUID > 0.
from __future__ import annotations

import glob
import importlib.util
import os
from pathlib import Path
import site
import sys


MAX_ID = 2**31 - 1


def _parse_id(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    if not raw.isascii() or not raw.isdigit():
        raise RuntimeError(f"{name} must be a non-negative integer, got {raw!r}")
    val = int(raw)
    if not 0 <= val <= MAX_ID:
        raise RuntimeError(f"{name} out of range: {val}")
    return val


def _discover_nvidia_lib_dirs() -> list[str]:
    dirs: list[str] = []
    search_roots: list[str] = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    for candidate in (
        "/opt/conda/lib",
        "/usr/local/nvidia/lib",
        "/usr/local/nvidia/lib64",
        "/usr/local/cuda/lib64",
    ):
        if os.path.isdir(candidate) and candidate not in dirs:
            dirs.append(candidate)
    for root in search_roots:
        for lib_dir in sorted(glob.glob(os.path.join(root, "nvidia", "*", "lib"))):
            if os.path.isdir(lib_dir) and lib_dir not in dirs:
                dirs.append(lib_dir)
    return dirs


def _prepare_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    # Prepend NVIDIA shared library directories BEFORE execve so ld.so resolves cuDNN/cuBLAS/cuFFT.
    nvidia_dirs = _discover_nvidia_lib_dirs()
    existing_ld = [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    merged_ld = list(dict.fromkeys([*nvidia_dirs, *existing_ld]))
    if merged_ld:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(merged_ld)

    # Pure-Python RAM++ wheel fallback when the image was built without GitHub access.
    py_entries = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if "/app" not in py_entries:
        py_entries.insert(0, "/app")
    if importlib.util.find_spec("ram") is None:
        wheel_path = Path("/app/models_cache/ram-0.0.1-py3-none-any.whl")
        if wheel_path.is_file() and str(wheel_path) not in py_entries:
            py_entries.append(str(wheel_path))
    env["PYTHONPATH"] = os.pathsep.join(py_entries)
    return env


def _ensure_writable_dirs(uid: int, gid: int) -> None:
    data_root = Path(os.environ.get("AISMART_WORKER_DATA_DIR", "/app/database/worker/jobs")).resolve()
    token_file = Path(os.environ.get("AISMART_WORKER_TOKEN_FILE", "/app/database/worker/worker_access.token")).resolve()
    targets = {data_root, data_root.parent, token_file.parent, Path("/tmp/gallery-worker")}
    for folder in targets:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if os.geteuid() == 0 and uid > 0:
                os.chown(folder, uid, gid)
        except OSError:
            pass
    if os.geteuid() == 0 and uid > 0 and token_file.is_file():
        try:
            st = token_file.stat()
            if st.st_uid != uid:
                os.chown(token_file, uid, gid)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    env = _prepare_env()

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        uid = _parse_id("PUID", 1000)
        gid = _parse_id("PGID", 1000)
        _ensure_writable_dirs(uid, gid)
        if uid > 0 and gid > 0:
            os.setgid(gid)
            os.setuid(uid)
            env["HOME"] = "/tmp"
            env.setdefault("XDG_CACHE_HOME", "/tmp/.cache")

    if not args:
        host = env.get("AISMART_WORKER_HOST", "0.0.0.0")
        port = env.get("AISMART_WORKER_PORT", "8790")
        role = env.get("AISMART_WORKER_ROLE", "auto")
        worker_id = env.get("AISMART_WORKER_ID", "docker-gpu-worker")
        cmd = [
            sys.executable,
            "/app/scripts/local_worker_launcher.py",
            "--_in-runtime",
            "--host", host,
            "--port", str(port),
            "--role", role,
            "--worker-id", worker_id,
        ]
    elif args[0].startswith("-"):
        cmd = [sys.executable, "/app/scripts/local_worker_launcher.py", "--_in-runtime", *args]
    else:
        cmd = args

    os.execvpe(cmd[0], cmd, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
