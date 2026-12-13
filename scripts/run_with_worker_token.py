# PURPOSE: Run one local Gallery command with a remote Worker token held only in memory.
# WHEN: Validate an SSH-managed Worker without copying its token into the repository.
# MAINTAIN: Pass tokens only through the child environment and preserve the child exit code.
# DO NOT: Print, persist, log, rotate, or place the token in command-line arguments.
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssh", required=True)
    parser.add_argument("--token-path", required=True)
    parser.add_argument("--worker-url", action="append", required=True)
    parser.add_argument("--cluster-worker-url", default=None)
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

    completed = subprocess.run(
        ["ssh", args.ssh, "cat", shlex.quote(args.token_path)],
        check=True, capture_output=True, text=True, timeout=30,
    )
    token = completed.stdout.strip()
    if len(token) < 32 or any(ch.isspace() for ch in token):
        raise RuntimeError("remote Worker token is invalid")

    worker_urls = list(dict.fromkeys(args.worker_url))
    if len(worker_urls) != len(args.worker_url) or len(worker_urls) > 64:
        raise RuntimeError("configure between one and 64 unique Worker URLs")
    primary_url = worker_urls[0]
    env = os.environ.copy()
    env.pop("AISMART_FACE_PROCESS_WORKER_URL", None)
    env.pop("AISMART_FACE_PROCESS_WORKER_URLS", None)
    env.pop("AISMART_GPU_PROCESS_WORKER_URL", None)
    env.pop("AISMART_GPU_PROCESS_WORKER_URLS", None)
    env.pop("AISMART_FACE_PROCESS_WORKER_TOKEN_FILE", None)
    env.pop("AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE", None)
    env.pop("AISMART_GPU_PROCESS_WORKER_TOKEN_FILE", None)
    env.update({
        "AISMART_FACE_PROCESS_TRANSPORT": "worker-api",
        "AISMART_FACE_PROCESS_WORKER_TOKEN": token,
        "AISMART_FACE_CLUSTER_TRANSPORT": "worker-api",
        "AISMART_FACE_CLUSTER_WORKER_URL": args.cluster_worker_url or primary_url,
        "AISMART_FACE_CLUSTER_WORKER_TOKEN": token,
        "AISMART_GPU_PROCESS_TRANSPORT": "worker-api",
        "AISMART_GPU_PROCESS_WORKER_TOKEN": token,
    })
    if len(worker_urls) == 1:
        env["AISMART_FACE_PROCESS_WORKER_URL"] = primary_url
        env["AISMART_GPU_PROCESS_WORKER_URL"] = primary_url
    else:
        env["AISMART_FACE_PROCESS_WORKER_URLS"] = ",".join(worker_urls)
        env["AISMART_GPU_PROCESS_WORKER_URLS"] = ",".join(worker_urls)
    if any(url.startswith("http://") for url in [
        *worker_urls, args.cluster_worker_url or primary_url,
    ]):
        env["AISMART_WORKER_ALLOW_INSECURE_LAN"] = "1"
    if args.detach:
        creationflags = 0
        start_new_session = os.name != "nt"
        if os.name == "nt":
            creationflags = (
                getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
            )
        process = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            start_new_session=start_new_session,
            close_fds=True,
        )
        print(f"detached_pid={process.pid}")
        return 0
    if args.interrupt_after <= 0:
        return subprocess.call(command, env=env)
    process = subprocess.Popen(command, env=env)
    try:
        return process.wait(timeout=args.interrupt_after)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        print("worker-backed command intentionally interrupted for resume validation")
        return 75


if __name__ == "__main__":
    sys.exit(main())
