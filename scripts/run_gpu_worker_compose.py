# PURPOSE: Start the remote GPU Worker while keeping its token out of command arguments and output.
# WHEN: Docker and the NVIDIA runtime are ready and compose.worker.yaml should be deployed.
# MAINTAIN: Pass the token only through the Compose client environment and preserve its exit code.
# DO NOT: Print, persist, rotate, or pass the token into the Worker container environment.
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time


IMAGE_ID_PATTERN = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
READY_ATTEMPTS = 45
READY_DELAY_SECONDS = 2
READY_CODE = (
    "import json,ssl,urllib.request; "
    "context=ssl.create_default_context(cafile='/run/secrets/controller_ca'); context.check_hostname=False; "
    "value=json.load(urllib.request.urlopen('https://127.0.0.1:8787/ready', context=context, timeout=3)); "
    "raise SystemExit(0 if value.get('status') == 'ready' else 1)"
)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-path", required=True)
    parser.add_argument("--certificate-path", required=True)
    parser.add_argument("--key-path", required=True)
    parser.add_argument("--ca-path", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--compose-file", required=True)
    parser.add_argument("--worker-image-id", required=True)
    parser.add_argument("--project-name", required=True)
    parser.add_argument("--gpu-id", required=True, type=int)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args(argv)

    token_path = Path(args.token_path).resolve()
    certificate_path = Path(args.certificate_path).resolve()
    key_path = Path(args.key_path).resolve()
    ca_path = Path(args.ca_path).resolve()
    model_dir = Path(args.model_dir).resolve()
    compose_file = Path(args.compose_file).resolve()
    if not (model_dir / "models" / "buffalo_l").is_dir():
        raise RuntimeError("model root must contain models/buffalo_l")
    if not compose_file.is_file():
        raise RuntimeError("Compose file does not exist")
    if any(not path.is_file() for path in (token_path, certificate_path, key_path, ca_path)):
        raise RuntimeError("Worker TLS credential file is unavailable")
    if not IMAGE_ID_PATTERN.fullmatch(args.worker_image_id):
        raise RuntimeError("Worker image must be an exact digest ID")
    if args.gpu_id < 0 or not 1 <= args.port <= 65535:
        raise RuntimeError("GPU ID or port is invalid")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,62}", args.project_name):
        raise RuntimeError("Compose project name is invalid")

    token = token_path.read_text(encoding="utf-8").strip()
    if len(token) < 32 or any(ch.isspace() for ch in token):
        raise RuntimeError("Worker token file is invalid")

    env = os.environ.copy()
    env["GALLERY_WORKER_TOKEN"] = token
    env["GALLERY_WORKER_CERT_FILE"] = str(certificate_path)
    env["GALLERY_WORKER_KEY_FILE"] = str(key_path)
    env["GALLERY_WORKER_CONTROLLER_CA_FILE"] = str(ca_path)
    env["GALLERY_WORKER_RELEASE"] = str(args.release)
    env["GALLERY_WORKER_MODEL_VERSION"] = str(args.model_version)
    env["GALLERY_GPU_WORKER_IMAGE_ID"] = args.worker_image_id
    env["GALLERY_MODEL_DIR"] = str(model_dir)
    env["GALLERY_WORKER_GPU_ID"] = str(args.gpu_id)
    env["GALLERY_WORKER_BIND"] = f"0.0.0.0:{args.port}"
    env["GALLERY_WORKER_ID"] = args.project_name
    completed = subprocess.run(
        [
            "docker", "compose", "-p", args.project_name,
            "-f", str(compose_file), "up", "-d", "worker",
        ],
        cwd=str(compose_file.parent),
        env=env,
        check=False,
    )
    if completed.returncode:
        return completed.returncode
    ready_command = [
        "docker", "compose", "-p", args.project_name,
        "-f", str(compose_file), "exec", "-T", "worker", "python", "-c", READY_CODE,
    ]
    for attempt in range(READY_ATTEMPTS):
        ready = subprocess.run(
            ready_command,
            cwd=str(compose_file.parent),
            env=env,
            check=False,
        )
        if ready.returncode == 0:
            return 0
        if attempt + 1 < READY_ATTEMPTS:
            time.sleep(READY_DELAY_SECONDS)
    return 6


if __name__ == "__main__":
    sys.exit(main())
