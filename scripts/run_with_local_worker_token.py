# PURPOSE: Run one Controller command against a local authenticated Worker token file.
# WHEN: RTX bare-metal validation must keep credentials out of arguments and environment values.
# MAINTAIN: Pass only the token file path and preserve child argument boundaries and exit status.
# DO NOT: Read, print, copy, rotate, or persist the token value; do not contact remote hosts.
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


def _environment(token_file: Path, worker_url: str, base=None) -> dict[str, str]:
    token_file = token_file.resolve()
    if not token_file.is_file():
        raise RuntimeError("local Worker token file does not exist")
    env = dict(os.environ if base is None else base)
    for name in (
        "AISMART_FACE_PROCESS_WORKER_TOKEN",
        "AISMART_FACE_CLUSTER_WORKER_TOKEN",
        "AISMART_GPU_PROCESS_WORKER_TOKEN",
        "AISMART_GPU_PROCESS_WORKER_URLS",
    ):
        env.pop(name, None)
    env.update({
        "AISMART_FACE_PROCESS_TRANSPORT": "worker-api",
        "AISMART_FACE_PROCESS_WORKER_URL": worker_url,
        "AISMART_FACE_PROCESS_WORKER_TOKEN_FILE": str(token_file),
        "AISMART_FACE_CLUSTER_TRANSPORT": "worker-api",
        "AISMART_FACE_CLUSTER_WORKER_URL": worker_url,
        "AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE": str(token_file),
        "AISMART_GPU_PROCESS_TRANSPORT": "worker-api",
        "AISMART_GPU_PROCESS_WORKER_URL": worker_url,
        "AISMART_GPU_PROCESS_WORKER_TOKEN_FILE": str(token_file),
        "AISMART_WORKER_ALLOW_INSECURE_LAN": "1",
        "AISMART_REMOTE_SEARCH_PRECISION": "fp16",
    })
    return env


def _apply_named_profile(env, profile_name, source_dir, database_dir, app_port):
    supplied = (profile_name, source_dir, database_dir)
    if not any(supplied):
        return env
    if not all(supplied):
        raise RuntimeError("profile name, source directory, and database directory are required together")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", profile_name):
        raise ValueError("profile name contains unsupported characters")
    source = Path(source_dir).resolve()
    database = Path(database_dir).resolve()
    if not source.is_dir():
        raise RuntimeError("named profile source directory does not exist")
    suffix = re.sub(r"[^A-Za-z0-9]", "_", profile_name).upper()
    env.update({
        "AISMART_LIBRARY_FORCE_NAMED_PROFILES": "1",
        "AISMART_LIBRARY_PROFILES": profile_name,
        "AISMART_DEFAULT_PROFILE": profile_name,
        f"AISMART_LIBRARY_{suffix}_SOURCE_DIR": str(source),
        f"AISMART_LIBRARY_{suffix}_DATABASE_DIR": str(database),
        f"AISMART_LIBRARY_{suffix}_DATABASE_PROFILE": profile_name,
        f"AISMART_LIBRARY_{suffix}_PORT": str(int(app_port)),
    })
    return env


def _creation_flags(module=subprocess) -> int:
    if os.name != "nt":
        return 0
    required = ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP", "CREATE_BREAKAWAY_FROM_JOB")
    missing = [name for name in required if not getattr(module, name, 0)]
    if missing:
        raise RuntimeError("Windows process isolation flags are unavailable: " + ",".join(missing))
    return sum(int(getattr(module, name)) for name in required)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--worker-url", default="http://127.0.0.1:8790")
    parser.add_argument("--profile-name")
    parser.add_argument("--source-dir")
    parser.add_argument("--database-dir")
    parser.add_argument("--app-port", type=int, default=37424)
    parser.add_argument("--interrupt-after", type=float, default=0)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a child command is required after --")
    if args.detach and args.interrupt_after > 0:
        parser.error("--detach and --interrupt-after cannot be combined")
    env = _apply_named_profile(
        _environment(Path(args.token_file), args.worker_url),
        args.profile_name, args.source_dir, args.database_dir, args.app_port,
    )
    if args.detach:
        process = subprocess.Popen(
            command, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=_creation_flags(), start_new_session=os.name != "nt",
            close_fds=True,
        )
        print(f"detached_pid={process.pid}")
        return 0
    if args.interrupt_after <= 0:
        return int(subprocess.call(command, env=env))
    process = subprocess.Popen(command, env=env)
    try:
        return int(process.wait(timeout=args.interrupt_after))
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        print("local worker-backed command intentionally interrupted for resume validation")
        return 75


if __name__ == "__main__":
    raise SystemExit(main())
