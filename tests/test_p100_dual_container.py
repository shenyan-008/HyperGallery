# PURPOSE: Lock the P100 dual-container topology and non-destructive lifecycle transitions.
# WHEN: P100 Compose services, GPU pinning, or container management changes.
# MAINTAIN: Parse structured YAML and use an in-memory command runner only.
# DO NOT: Start Docker, access credentials, models, media, or remote hosts.
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _compose():
    return yaml.safe_load((ROOT / "compose.p100-dual.yaml").read_text("utf-8"))


def _assert_no_build(value):
    if isinstance(value, dict):
        assert "build" not in value
        for child in value.values():
            _assert_no_build(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_build(child)


def test_p100_compose_pins_two_isolated_inference_workers():
    payload = _compose()
    _assert_no_build(payload)
    services = payload["services"]
    assert set(services) == {"worker-gpu0", "worker-gpu1", "cluster"}

    for index, port in ((0, "8788:8787"), (1, "8789:8787")):
        service = services[f"worker-gpu{index}"]
        devices = service["deploy"]["resources"]["reservations"]["devices"]
        assert devices == [{
            "driver": "nvidia",
            "device_ids": [str(index)],
            "capabilities": ["gpu"],
        }]
        assert service["ports"] == [port]
        assert service["environment"]["CUDA_VISIBLE_DEVICES"] == "0"
        assert service["environment"]["AISMART_WORKER_FACE_GPU_IDS"] == "0"
        assert service["environment"]["AISMART_WD_EXECUTION_BATCH"] == "32"
        assert service["environment"]["AISMART_RAM_EXECUTION_BATCH"] == "64"
        assert service["environment"]["AISMART_SEARCH_EXECUTION_BATCH"] == "8"
        assert service["environment"]["AISMART_WD_PREPROCESS_WORKERS"] == "8"
        assert service["environment"]["AISMART_MEDIA_MAX_CONCURRENT"] == "2"
        assert service["environment"]["HF_HUB_OFFLINE"] == "1"
        assert service["environment"]["TRANSFORMERS_OFFLINE"] == "1"
        assert f"worker_gpu{index}_jobs:/data/jobs" in service["volumes"]
        assert "${GALLERY_GPU_MODEL_DIR}:/data/gpu-models:ro" in service["volumes"]
        assert "${GALLERY_FACE_MODEL_DIR}:/data/face-models:ro" in service["volumes"]
        assert "/health" in " ".join(service["healthcheck"]["test"])
        assert service["secrets"] == [{
            "source": "worker_token", "target": "worker_token",
            "uid": "10001", "gid": "10001", "mode": 256,
        }]

    assert payload["secrets"]["worker_token"] == {
        "file": "${GALLERY_WORKER_TOKEN_FILE}"
    }


def test_p100_compose_cluster_profile_uses_both_gpus_and_never_restarts():
    cluster = _compose()["services"]["cluster"]
    devices = cluster["deploy"]["resources"]["reservations"]["devices"]
    assert cluster["profiles"] == ["cluster"]
    assert cluster["ports"] == ["8790:8787"]
    assert cluster["restart"] == "no"
    assert devices == [{
        "driver": "nvidia",
        "device_ids": ["0", "1"],
        "capabilities": ["gpu"],
    }]
    assert cluster["environment"]["AISMART_WORKER_FACE_GPU_IDS"] == "0,1"


class FakeRunner:
    def __init__(self, running=()):
        self.running = set(running)
        self.calls = []

    def is_running(self, name):
        return name in self.running

    def compose(self, *arguments):
        self.calls.append(arguments)
        if arguments[:2] == ("stop", "cluster"):
            self.running.discard("cluster")
        if arguments[:2] == ("stop", "worker-gpu0"):
            self.running.discard("worker-gpu0")
            self.running.discard("worker-gpu1")


def test_start_inference_refuses_while_cluster_is_running():
    from scripts import manage_p100_dual_containers as manager

    runner = FakeRunner({"cluster"})
    with pytest.raises(RuntimeError, match="cluster container is running"):
        manager.transition("start-inference", runner)
    assert runner.calls == []


def test_start_cluster_stops_both_workers_before_starting_cluster():
    from scripts import manage_p100_dual_containers as manager

    runner = FakeRunner({"worker-gpu0", "worker-gpu1"})
    manager.transition("start-cluster", runner)
    assert runner.calls == [
        ("stop", "worker-gpu0", "worker-gpu1"),
        ("--profile", "cluster", "up", "-d", "--no-build", "--no-recreate", "cluster"),
    ]


def test_manager_uses_flock_and_forbids_destructive_docker_commands():
    source = (ROOT / "scripts" / "manage_p100_dual_containers.py").read_text("utf-8")
    assert "fcntl.flock" in source
    for forbidden in ("docker compose down", "docker rm", "docker image prune", "--build"):
        assert forbidden not in source
