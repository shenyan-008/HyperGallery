# PURPOSE: Manage one isolated authenticated RTX Worker on Windows without Docker.
# WHEN: Validate Gallery GPU workloads on the local RTX 3050 before container acceptance.
# MAINTAIN: Verify exact process ownership, use existing models, and keep credentials out of output.
# DO NOT: Read media, touch profile databases, print tokens, download models, or manage F processes.
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.request


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8790


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_asset_root(repo: Path | None = None) -> Path:
    repo = (repo or repository_root()).resolve()
    return repo.parent.parent if repo.parent.name == ".worktrees" else repo


def runtime_root(asset_root: Path) -> Path:
    return asset_root / ".worktrees" / "rtx3050-runtime"


def _paths(asset_root: Path) -> dict[str, Path]:
    return {
        "python": asset_root / ".envs" / "gallery-all-gpu" / "Scripts" / "python.exe",
        "search": asset_root / "models" / "embedding" / "siglip2-so400m-384" / "model.safetensors",
        "wd_model": asset_root / "models_cache" / "wd_tagger" / "model.onnx",
        "wd_tags": asset_root / "models_cache" / "wd_tagger" / "selected_tags.csv",
        "ram": asset_root / "models" / "tagging" / "ram_plus" / "ram_plus_swin_large_14m.pth",
        "scene": asset_root / "models" / "rope_vit_reg4_b14_capi-places365.onnx",
        "scene_metadata": asset_root / "models" / "rope_vit_reg4_b14_capi-places365.onnx_metadata.json",
        "face_root": asset_root / "models_cache" / "insightface",
    }


def _preflight_assets(asset_root: Path) -> dict[str, Path]:
    paths = _paths(asset_root)
    missing = [name for name, path in paths.items() if not path.exists()]
    face_model = paths["face_root"] / "models" / "buffalo_l"
    if not face_model.is_dir():
        missing.append("face_model")
    if missing:
        raise RuntimeError("missing RTX runtime assets: " + ",".join(sorted(missing)))
    return paths


def _creation_flags(module=subprocess) -> int:
    required = ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP", "CREATE_BREAKAWAY_FROM_JOB")
    missing = [name for name in required if not getattr(module, name, 0)]
    if missing:
        raise RuntimeError("Windows process isolation flags are unavailable: " + ",".join(missing))
    return sum(int(getattr(module, name)) for name in required)


def _worker_environment(asset_root: Path, run_root: Path, token_file: Path,
                        execution_batches=None) -> dict[str, str]:
    paths = _preflight_assets(asset_root)
    batches = {"search": 2, "wd": 4, "ram": 1, "scene": 8}
    batches.update(execution_batches or {})
    env = dict(os.environ)
    for name in ("AISMART_WORKER_TOKEN", "AISMART_PROFILE"):
        env.pop(name, None)
    env.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "0",
        "KMP_DUPLICATE_LIB_OK": "TRUE",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "AISMART_WORKER_ROLE": "gpu-only",
        "AISMART_WORKER_TOKEN_FILE": str(token_file),
        "AISMART_WORKER_DATA_DIR": str(run_root / "jobs"),
        "AISMART_WORKER_FACE_GPU_IDS": "0",
        "AISMART_FACE_MAX_CONCURRENT": "1",
        "AISMART_MEDIA_MAX_CONCURRENT": "1",
        "AISMART_GPU_MODEL_ROOT": str(asset_root / "models"),
        "AISMART_CLIP_CHECKPOINT": str(paths["search"]),
        "AISMART_WD_MODEL_PATH": str(paths["wd_model"]),
        "AISMART_WD_TAGS_PATH": str(paths["wd_tags"]),
        "AISMART_WD_ALLOW_CPU_AUXILIARY": "1",
        "AISMART_RAM_CHECKPOINT": str(paths["ram"]),
        "AISMART_SCENE_CHECKPOINT": str(paths["scene"]),
        "AISMART_SCENE_METADATA": str(paths["scene_metadata"]),
        "AISMART_FACE_MODEL_ROOT": str(paths["face_root"]),
        "AISMART_REMOTE_SEARCH_PRECISION": "fp16",
        "AISMART_SEARCH_EXECUTION_BATCH": str(batches["search"]),
        "AISMART_WD_EXECUTION_BATCH": str(batches["wd"]),
        "AISMART_RAM_EXECUTION_BATCH": str(batches["ram"]),
        "AISMART_SCENE_EXECUTION_BATCH": str(batches["scene"]),
    })
    return env


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _restrict_token_file(path: Path) -> None:
    username = os.environ.get("USERNAME", "").strip()
    domain = os.environ.get("USERDOMAIN", "").strip()
    if not username:
        raise RuntimeError("current Windows user is unavailable for token ACL")
    principal = f"{domain}\\{username}" if domain else username
    completed = subprocess.run(
        [
            "icacls.exe", str(path), "/inheritance:r", "/grant:r",
            f"{principal}:(R,W)",
        ],
        capture_output=True, text=True, timeout=15, check=False,
    )
    if completed.returncode:
        raise RuntimeError("RTX Worker token ACL could not be restricted")


def _provision_token(path: Path) -> None:
    if path.exists():
        if not path.is_file() or len(path.read_text(encoding="utf-8").strip()) < 32:
            raise RuntimeError("existing RTX Worker token file is invalid")
        _restrict_token_file(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(secrets.token_urlsafe(48))
    os.chmod(path, 0o600)
    _restrict_token_file(path)


def _health(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=timeout) as response:
            value = json.loads(response.read())
        return response.status == 200 and value.get("status") == "ok"
    except Exception:
        return False


def _port_open(host: str, port: int) -> bool:
    with socket.socket() as handle:
        handle.settimeout(0.3)
        return handle.connect_ex((host, port)) == 0


def _process_info(pid: int) -> dict | None:
    command = (
        f"$p=Get-CimInstance Win32_Process -Filter \"ProcessId = {int(pid)}\";"
        "if($p){"
        "[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes([string]$p.ExecutablePath));"
        "[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes([string]$p.CommandLine))}"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command],
        capture_output=True, text=True, timeout=10, check=False,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if completed.returncode or len(lines) != 2:
        return None
    try:
        return {
            "ExecutablePath": base64.b64decode(lines[0]).decode("utf-8"),
            "CommandLine": base64.b64decode(lines[1]).decode("utf-8"),
        }
    except (ValueError, UnicodeDecodeError):
        return None


def _matches_process(record: dict, info: dict | None) -> bool:
    if not info:
        return False
    executable = os.path.normcase(os.path.abspath(str(info.get("ExecutablePath") or "")))
    expected = os.path.normcase(os.path.abspath(str(record.get("python") or "")))
    command = str(info.get("CommandLine") or "")
    return bool(
        executable == expected
        and "uvicorn worker_app:app" in command
        and str(record.get("repo")) in command
        and f"--port {int(record.get('port', 0))}" in command
    )


def _read_record(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def start(args) -> dict:
    repo = repository_root()
    asset_root = Path(args.asset_root).resolve()
    run_root = Path(args.runtime_root).resolve()
    token_file = Path(args.token_file).resolve()
    pid_file = run_root / "worker.pid"
    existing = _read_record(pid_file)
    if existing and _matches_process(existing, _process_info(int(existing.get("pid", 0)))):
        raise RuntimeError("verified RTX Worker is already running")
    if _port_open(args.host, args.port):
        raise RuntimeError("RTX Worker port is already in use")
    _provision_token(token_file)
    paths = _preflight_assets(asset_root)
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "jobs").mkdir(parents=True, exist_ok=True)
    command = [
        str(paths["python"]), "-m", "uvicorn", "worker_app:app",
        "--app-dir", str(repo), "--host", args.host, "--port", str(args.port),
        "--workers", "1",
    ]
    execution_batches = {
        "search": args.search_batch,
        "wd": args.wd_batch,
        "ram": args.ram_batch,
        "scene": args.scene_batch,
    }
    log_handle = (run_root / "worker.log").open("a", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command, cwd=str(repo), env=_worker_environment(
                asset_root, run_root, token_file, execution_batches
            ),
            stdin=subprocess.DEVNULL, stdout=log_handle, stderr=subprocess.STDOUT,
            creationflags=_creation_flags(), close_fds=True,
        )
    finally:
        log_handle.close()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and process.poll() is None:
        if _health(args.host, args.port):
            record = {
                "pid": process.pid, "python": str(paths["python"]), "repo": str(repo),
                "host": args.host, "port": args.port, "started_at": time.time(),
                "state": "running", "execution_batches": execution_batches,
            }
            _write_json(pid_file, record)
            return record
        time.sleep(0.25)
    if process.poll() is None:
        process.terminate()
    raise RuntimeError("RTX Worker did not pass the bounded health check")


def status(args) -> dict:
    run_root = Path(args.runtime_root).resolve()
    record = _read_record(run_root / "worker.pid")
    if not record:
        return {"state": "not_found", "running": False}
    running = _matches_process(record, _process_info(int(record.get("pid", 0))))
    healthy = running and _health(str(record["host"]), int(record["port"]))
    return {"state": "running" if healthy else "stale", "running": bool(healthy), "pid": record.get("pid")}


def _request_process_stop(pid: int) -> bool:
    try:
        os.kill(pid, signal.CTRL_BREAK_EVENT)
        return False
    except (OSError, AttributeError, SystemError):
        if _process_info(pid) is None:
            return False
        completed = subprocess.run(
            ["taskkill.exe", "/PID", str(pid), "/T", "/F"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if completed.returncode and _process_info(pid) is not None:
            raise RuntimeError("verified RTX Worker could not be stopped")
        return True


def stop(args) -> dict:
    run_root = Path(args.runtime_root).resolve()
    pid_file = run_root / "worker.pid"
    record = _read_record(pid_file)
    if not record:
        return {"state": "not_found", "stopped": False}
    pid = int(record.get("pid", 0))
    info = _process_info(pid)
    if info is None and not _port_open(str(record["host"]), int(record["port"])):
        record.update(state="stopped", stopped_at=time.time())
        _write_json(pid_file, record)
        return {
            "state": "stopped", "stopped": True, "forced": False,
            "already_stopped": True, "pid": pid,
        }
    if not _matches_process(record, info):
        raise RuntimeError("RTX Worker PID ownership could not be verified")
    forced = _request_process_stop(pid)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and _process_info(pid):
        time.sleep(0.25)
    if _process_info(pid) or _port_open(str(record["host"]), int(record["port"])):
        raise RuntimeError("RTX Worker remained alive after stop")
    record.update(state="stopped", stopped_at=time.time())
    _write_json(pid_file, record)
    return {"state": "stopped", "stopped": True, "forced": forced, "pid": pid}


def _parser() -> argparse.ArgumentParser:
    asset_root = default_asset_root()
    run_root = runtime_root(asset_root)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "status", "stop", "provision-token"))
    parser.add_argument("--asset-root", default=str(asset_root))
    parser.add_argument("--runtime-root", default=str(run_root))
    parser.add_argument("--token-file", default=str(run_root / "worker-token"))
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--search-batch", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--wd-batch", type=int, choices=(4, 8, 16, 32), default=4)
    parser.add_argument("--ram-batch", type=int, choices=(1, 2, 4, 8, 16), default=2)
    parser.add_argument("--scene-batch", type=int, choices=(8, 16, 32, 64), default=64)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.action == "provision-token":
        _provision_token(Path(args.token_file).resolve())
        result = {"state": "provisioned"}
    elif args.action == "start":
        result = start(args)
    elif args.action == "status":
        result = status(args)
    else:
        result = stop(args)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
