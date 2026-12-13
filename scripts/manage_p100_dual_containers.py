# PURPOSE: Manage mutually exclusive P100 inference and clustering container modes.
# WHEN: Start, stop, or inspect the authorized dual-P100 Docker deployment.
# MAINTAIN: Serialize transitions, retain containers, and prohibit implicit image builds.
# DO NOT: Remove containers, images, volumes, logs, models, tokens, or protected data.
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess


INFERENCE_SERVICES = ("worker-gpu0", "worker-gpu1")
CLUSTER_SERVICE = "cluster"
CONTAINER_NAMES = {
    "worker-gpu0": "gallery-p100-gpu0",
    "worker-gpu1": "gallery-p100-gpu1",
    "cluster": "gallery-p100-cluster",
}
IMAGE_ID_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


def require_immutable_image_id(value: str | None) -> str:
    image_id = str(value or "").strip().lower()
    if not IMAGE_ID_PATTERN.fullmatch(image_id):
        raise RuntimeError("P100 start requires an immutable full image ID")
    return image_id


class ComposeRunner:
    def __init__(self, repository_root: Path):
        self.repository_root = Path(repository_root).resolve()
        self.compose_path = self.repository_root / "compose.p100-dual.yaml"

    def compose(self, *arguments):
        completed = subprocess.run(
            ["docker", "compose", "-f", str(self.compose_path), *arguments],
            cwd=self.repository_root,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                f"docker compose failed with exit code {completed.returncode}"
            )

    def is_running(self, service):
        completed = subprocess.run(
            [
                "docker", "inspect", "--format", "{{.State.Running}}",
                CONTAINER_NAMES[service],
            ],
            cwd=self.repository_root,
            check=False,
            capture_output=True,
            text=True,
        )
        return completed.returncode == 0 and completed.stdout.strip().lower() == "true"

    def image_exists(self, image_id):
        completed = subprocess.run(
            [
                "docker", "image", "inspect", "--format", "{{.Id}}", image_id,
            ],
            cwd=self.repository_root,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode == 0:
            actual = completed.stdout.strip().lower()
            if actual != image_id:
                raise RuntimeError(
                    f"local image ID mismatch: expected {image_id}, found {actual}"
                )
            return True
        error = completed.stderr.strip().lower()
        if "no such image" in error or "not found" in error:
            return False
        raise RuntimeError(
            f"docker image inspection failed with exit code {completed.returncode}"
        )

    def container_image(self, service):
        completed = subprocess.run(
            [
                "docker", "inspect", "--type", "container", "--format", "{{.Image}}",
                CONTAINER_NAMES[service],
            ],
            cwd=self.repository_root,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode == 0:
            return completed.stdout.strip().lower()
        error = completed.stderr.strip().lower()
        if "no such" in error or "not found" in error:
            return None
        raise RuntimeError(
            f"docker container image inspection failed for {service}: "
            f"exit code {completed.returncode}"
        )


def require_matching_containers(services, runner, image_id):
    expected = require_immutable_image_id(image_id)
    for service in services:
        current = runner.container_image(service)
        if current is not None and current != expected:
            raise RuntimeError(
                f"container image mismatch for {service}: "
                f"expected {expected}, found {current}"
            )
    return expected


def require_local_image(runner, image_id):
    expected = require_immutable_image_id(image_id)
    if not runner.image_exists(expected):
        raise RuntimeError(f"P100 image is not available locally: {expected}")
    return expected


def require_running(services, runner):
    status = {service: runner.is_running(service) for service in services}
    missing = [service for service, running in status.items() if not running]
    if missing:
        raise RuntimeError(
            "P100 containers did not reach running state: " + ",".join(missing)
        )
    return status


def transition(action, runner, image_id=None):
    if action == "status":
        return {name: runner.is_running(name) for name in CONTAINER_NAMES}
    if action == "start-inference":
        expected = require_local_image(runner, image_id)
        require_matching_containers(INFERENCE_SERVICES, runner, expected)
        if runner.is_running(CLUSTER_SERVICE):
            raise RuntimeError("cluster container is running")
        runner.compose(
            "up", "-d", "--no-build", "--no-recreate", *INFERENCE_SERVICES,
        )
        return require_running(INFERENCE_SERVICES, runner)
    if action == "stop-inference":
        runner.compose("stop", *INFERENCE_SERVICES)
        return {name: runner.is_running(name) for name in INFERENCE_SERVICES}
    if action == "start-cluster":
        expected = require_local_image(runner, image_id)
        require_matching_containers((CLUSTER_SERVICE,), runner, expected)
        if any(runner.is_running(name) for name in INFERENCE_SERVICES):
            runner.compose("stop", *INFERENCE_SERVICES)
        if any(runner.is_running(name) for name in INFERENCE_SERVICES):
            raise RuntimeError("inference containers did not stop")
        runner.compose(
            "--profile", "cluster", "up", "-d", "--no-build", "--no-recreate",
            CLUSTER_SERVICE,
        )
        return require_running((CLUSTER_SERVICE,), runner)
    if action == "stop-cluster":
        runner.compose("--profile", "cluster", "stop", CLUSTER_SERVICE)
        return {CLUSTER_SERVICE: runner.is_running(CLUSTER_SERVICE)}
    raise ValueError(f"unsupported action: {action}")


def _parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=(
            "status", "start-inference", "stop-inference",
            "start-cluster", "stop-cluster",
        ),
    )
    parser.add_argument(
        "--repository-root", default=str(Path(__file__).resolve().parents[1]),
    )
    parser.add_argument("--lock-path", default=None)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    repository_root = Path(args.repository_root).resolve()
    lock_path = Path(
        args.lock_path or repository_root / ".runtime" / "p100-containers.lock"
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if args.action != "status":
        for name in (
            "GALLERY_GPU_WORKER_IMAGE_ID", "GALLERY_WORKER_TOKEN_FILE",
            "GALLERY_MODEL_DIR",
        ):
            if not os.environ.get(name, "").strip():
                raise RuntimeError(f"required environment variable is missing: {name}")

    import fcntl

    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        result = transition(
            args.action,
            ComposeRunner(repository_root),
            os.environ.get("GALLERY_GPU_WORKER_IMAGE_ID"),
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
