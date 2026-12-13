# PURPOSE: One-click Windows/Linux launcher for the universal AISmart Gallery Compute Worker (CPU + GPU, light + heavy).
# WHEN: Run via start_worker.bat on a PC/workstation serving a weak NAS or remote Gallery Controller.
# MAINTAIN: Reuse project Conda Python + clean site-packages, auto-manage token file, and never log plaintext secrets.
# DO NOT: Modify system PATH, touch Gallery profile databases, or print raw tokens unless explicitly requested via --print-token.
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys

from local_gallery_launcher import (
    PYTHON_FLAGS,
    ensure_temp_environment,
    interpreter_candidates,
    register_conda_dll_directories,
    repository_root,
    runtime_environment,
)

WORKER_REQUIRED_MODULES = (
    "fastapi",
    "uvicorn",
    "PIL.Image",
    "numpy",
    "sklearn",
)


def _site_packages_paths(root: Path) -> list[str]:
    entries = [str(root)]
    clean_sp = root / ".envs" / "gallery-all-gpu-clean" / "Lib" / "site-packages"
    if clean_sp.is_dir():
        entries.append(str(clean_sp))
    return entries


def _detect_lan_ipv4() -> list[str]:
    found: list[str] = []
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("192.168.0.1", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                found.append(ip)
        finally:
            sock.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in found:
                found.append(ip)
    except OSError:
        pass
    return found or ["127.0.0.1"]


def ensure_token_file(token_path: Path) -> tuple[Path, bool]:
    """Create a 32-byte URL-safe access key file if absent; never overwrite an existing key."""
    token_path = token_path.resolve()
    if token_path.is_file():
        existing = token_path.read_text(encoding="utf-8").strip()
        if len(existing) >= 8:
            return token_path, False
    token_path.parent.mkdir(parents=True, exist_ok=True)
    new_key = secrets.token_urlsafe(32)
    tmp = token_path.with_suffix(".token.tmp")
    tmp.write_text(new_key + "\n", encoding="utf-8")
    try:
        if os.name != "nt":
            os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, token_path)
    try:
        if os.name != "nt":
            os.chmod(token_path, 0o600)
    except OSError:
        pass
    return token_path, True


def _check_runtime(root: Path, role: str) -> int:
    for entry in reversed(_site_packages_paths(root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    missing = []
    for mod in WORKER_REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            missing.append(f"{mod} ({type(exc).__name__})")
    if missing:
        print(f"[worker-launcher] ERROR: missing modules: {', '.join(missing)}", flush=True)
        return 1
    os.environ["AISMART_WORKER_ROLE"] = role
    from services.worker_cpu_media import cpu_media_capabilities
    caps = cpu_media_capabilities(refresh=True)
    ai = caps.get("aligned_ai") or {}
    print(f"[worker-launcher] OK python={sys.executable}", flush=True)
    print(
        f"[worker-launcher] role={role} cpu={caps.get('cpu_count')} "
        f"media_workers={caps.get('media_workers')} avif_speed={caps.get('default_avif_speed')} "
        f"ffmpeg={caps.get('ffmpeg')} nvenc={caps.get('nvenc')} "
        f"pyvips={caps.get('pyvips')} avif={caps.get('avif')}",
        flush=True,
    )
    print(
        f"[worker-launcher] light_workloads={','.join(caps.get('workloads') or [])}",
        flush=True,
    )
    print(
        f"[worker-launcher] ai_device={ai.get('device')} "
        f"ai_workloads={','.join(ai.get('workloads') or [])} "
        f"search_models={','.join(ai.get('search_models') or [])}",
        flush=True,
    )
    return 0


def _select_python(root: Path, env: dict) -> Path | None:
    for candidate in interpreter_candidates(root, env):
        if candidate.is_file():
            return candidate
    return Path(sys.executable) if Path(sys.executable).is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AISmart Gallery Universal Compute Worker Launcher")
    parser.add_argument("--host", default=os.environ.get("AISMART_WORKER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AISMART_WORKER_PORT", "8790")))
    parser.add_argument(
        "--role",
        choices=("auto", "hybrid", "cpu-only", "gpu-only", "general"),
        default=os.environ.get("AISMART_WORKER_ROLE", "auto"),
    )
    parser.add_argument("--worker-id", default=os.environ.get("AISMART_WORKER_ID", f"{socket.gethostname().lower()}-worker"))
    parser.add_argument("--token-file", default=os.environ.get("AISMART_WORKER_TOKEN_FILE", ""))
    parser.add_argument("--data-dir", default=os.environ.get("AISMART_WORKER_DATA_DIR", ""))
    parser.add_argument(
        "--media-workers",
        type=int,
        default=int(os.environ["AISMART_WORKER_MEDIA_WORKERS"]) if os.environ.get("AISMART_WORKER_MEDIA_WORKERS", "").strip().isdigit() else 0,
        help="CPU media thread pool size (0 = auto, 1..128)",
    )
    parser.add_argument(
        "--avif-speed",
        type=int,
        default=int(os.environ["AISMART_WORKER_AVIF_SPEED"]) if os.environ.get("AISMART_WORKER_AVIF_SPEED", "").strip().isdigit() else -1,
        help="Default Pillow AVIF speed 0..10 (8 = balanced fast default, 10 = fastest)",
    )
    parser.add_argument("--check", action="store_true", help="Validate worker runtime & capabilities and exit")
    parser.add_argument("--print-token", action="store_true", help="Print the worker access key for copying into NAS Web UI")
    parser.add_argument("--_in-runtime", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    root = repository_root()
    token_path = Path(args.token_file) if args.token_file else (root / "database" / "worker" / "worker_access.token")
    data_dir = Path(args.data_dir) if args.data_dir else (root / "database" / "worker" / "jobs")

    if not args._in_runtime:
        python = _select_python(root, os.environ)
        if python is None:
            print("[worker-launcher] ERROR: No project or user Conda Python found.", flush=True)
            return 1
        env = runtime_environment(python, os.environ, root=root)
        ensure_temp_environment(env, root=root)
        env["PYTHONPATH"] = os.pathsep.join(_site_packages_paths(root))
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env["AISMART_WORKER_ROLE"] = args.role
        env["AISMART_WORKER_ID"] = args.worker_id
        env["AISMART_WORKER_HOST"] = args.host
        env["AISMART_WORKER_PORT"] = str(args.port)
        env["AISMART_WORKER_DATA_DIR"] = str(data_dir.resolve())
        env["AISMART_WORKER_TOKEN_FILE"] = str(token_path.resolve())
        if args.media_workers > 0:
            env["AISMART_WORKER_MEDIA_WORKERS"] = str(max(1, min(128, args.media_workers)))
        if args.avif_speed >= 0:
            env["AISMART_WORKER_AVIF_SPEED"] = str(max(0, min(10, args.avif_speed)))
        cmd = [
            str(python), *PYTHON_FLAGS, str(Path(__file__).resolve()),
            "--host", args.host, "--port", str(args.port), "--role", args.role,
            "--worker-id", args.worker_id, "--token-file", str(token_path.resolve()),
            "--data-dir", str(data_dir.resolve()), "--_in-runtime",
        ]
        if args.media_workers > 0:
            cmd.extend(["--media-workers", str(max(1, min(128, args.media_workers)))])
        if args.avif_speed >= 0:
            cmd.extend(["--avif-speed", str(max(0, min(10, args.avif_speed)))])
        if args.check:
            cmd.append("--check")
        if args.print_token:
            cmd.append("--print-token")
        return subprocess.call(cmd, env=env, cwd=str(root))

    # Align CUDA device order with nvidia-smi PCI bus IDs before importing torch/onnxruntime
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["AISMART_WORKER_ROLE"] = args.role
    os.environ["AISMART_WORKER_ID"] = args.worker_id
    os.environ["AISMART_WORKER_HOST"] = args.host
    os.environ["AISMART_WORKER_PORT"] = str(args.port)
    os.environ["AISMART_WORKER_DATA_DIR"] = str(data_dir.resolve())
    os.environ["AISMART_WORKER_TOKEN_FILE"] = str(token_path.resolve())
    if args.media_workers > 0:
        os.environ["AISMART_WORKER_MEDIA_WORKERS"] = str(max(1, min(128, args.media_workers)))
    if args.avif_speed >= 0:
        os.environ["AISMART_WORKER_AVIF_SPEED"] = str(max(0, min(10, args.avif_speed)))

    # Inside clean target runtime (-E ignores PYTHONPATH, so register repo + clean site-packages explicitly)
    register_conda_dll_directories()
    for entry in reversed(_site_packages_paths(root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    if args.check:
        return _check_runtime(root, args.role)

    # On Windows, importing torch before cv2/numpy avoids WinError 127 DLL load-order failures.
    if args.role != "cpu-only":
        try:
            import torch  # noqa: F401
        except Exception:
            pass

    resolved_token_path, created = ensure_token_file(token_path)
    data_dir.mkdir(parents=True, exist_ok=True)
    if args.print_token:
        print(resolved_token_path.read_text(encoding="utf-8").strip(), flush=True)
        return 0

    from services.worker_cpu_media import _detect_cuda_devices, default_avif_speed, default_media_workers

    lan_ips = _detect_lan_ipv4()
    gpus = _detect_cuda_devices() if args.role != "cpu-only" else []
    print("=" * 68, flush=True)
    print(f"  AISmart Gallery Universal Compute Worker ({args.worker_id})", flush=True)
    print("=" * 68, flush=True)
    print(f"  Role       : {args.role} (CPU light-media + multi-GPU/CPU aligned AI)", flush=True)
    print(f"  Media Pool : {default_media_workers()} threads (UI hot-tunable 1..128) | AVIF speed={default_avif_speed()}", flush=True)
    if gpus:
        print(f"  GPUs ({len(gpus):d})   : CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')}", flush=True)
        for gpu in gpus:
            print(f"               GPU {gpu['id']}: {gpu['name']} ({gpu['total_memory_mb']} MB)", flush=True)
    else:
        print("  GPUs       : none (CPU mode)", flush=True)
    print(f"  Listen     : {args.host}:{args.port}", flush=True)
    for ip in lan_ips[:3]:
        print(f"  LAN URL    : http://{ip}:{args.port}", flush=True)
    print(f"  Access Key : {resolved_token_path}" + (" (newly generated)" if created else ""), flush=True)
    print("  Tip        : Run `start_worker.bat --print-token` to copy the key into NAS Web UI.", flush=True)
    print("=" * 68, flush=True)

    import uvicorn
    import worker_app

    uvicorn.run(
        worker_app.app,
        host=args.host,
        port=args.port,
        workers=1,
        **worker_app._server_kwargs(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
