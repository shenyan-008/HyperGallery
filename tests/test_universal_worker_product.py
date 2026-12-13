# PURPOSE: Lock the product-wide universal Worker, wheelhouse, and dual-P100 static contracts.
# WHEN: The shared GPU runtime, universal image, or P100 container delivery contract changes.
# MAINTAIN: Keep checks offline, generated-data-only, and independent of Docker or GPU hardware.
# DO NOT: Read media, contact networks, start containers, or assert hardware validation.
import json
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_defaults_use_safe_execution_microbatches(monkeypatch, tmp_path):
    from gpu_worker_runtime import GpuInferenceRuntime

    for name in (
        "AISMART_REMOTE_SEARCH_PRECISION",
        "AISMART_SEARCH_EXECUTION_BATCH",
        "AISMART_WD_EXECUTION_BATCH",
        "AISMART_RAM_EXECUTION_BATCH",
        "AISMART_SCENE_EXECUTION_BATCH",
    ):
        monkeypatch.delenv(name, raising=False)

    runtime = GpuInferenceRuntime(model_root=tmp_path)

    assert runtime._search_precision == "fp32"
    assert runtime._search_execution_batch == 8
    assert runtime._wd_execution_batch == 32
    assert runtime._ram_execution_batch == 64
    assert runtime._scene_execution_batch == 32


def test_runtime_reports_precision_and_execution_overrides(monkeypatch, tmp_path):
    from gpu_worker_runtime import GpuInferenceRuntime

    monkeypatch.setenv("AISMART_REMOTE_SEARCH_PRECISION", "fp16")
    monkeypatch.setenv("AISMART_SEARCH_EXECUTION_BATCH", "4")
    monkeypatch.setenv("AISMART_WD_EXECUTION_BATCH", "16")
    monkeypatch.setenv("AISMART_RAM_EXECUTION_BATCH", "32")
    monkeypatch.setenv("AISMART_SCENE_EXECUTION_BATCH", "8")
    runtime = GpuInferenceRuntime(model_root=tmp_path)
    monkeypatch.setattr(runtime, "_model_hashes", lambda _workloads: {})

    assert runtime.config_payload(["search", "wd", "ram", "scene"])[
        "runtime_overrides"
    ] == {
        "search_precision": "fp16",
        "search_execution_batch": 4,
        "wd_execution_batch": 16,
        "ram_execution_batch": 32,
        "scene_execution_batch": 8,
    }


def test_remote_search_signature_binds_precision_not_execution_batch(monkeypatch):
    import config
    from services import signatures

    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "worker-api")
    monkeypatch.setattr(config, "REMOTE_SEARCH_PRECISION", "fp32", raising=False)
    monkeypatch.setenv("AISMART_SEARCH_EXECUTION_BATCH", "8")
    fp32_batch8 = signatures.search_signature()
    monkeypatch.setenv("AISMART_SEARCH_EXECUTION_BATCH", "4")
    assert signatures.search_signature() == fp32_batch8

    monkeypatch.setattr(config, "REMOTE_SEARCH_PRECISION", "fp16", raising=False)
    assert signatures.search_signature() != fp32_batch8
    assert "|fp16|" in signatures.search_signature()


def test_cluster_worker_token_supports_a_file_without_direct_secret(monkeypatch, tmp_path):
    from services import face_cluster_backends

    token_file = tmp_path / "worker.token"
    token_file.write_text("generated-secret\n", encoding="utf-8")
    monkeypatch.delenv("AISMART_FACE_CLUSTER_WORKER_TOKEN", raising=False)
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE", str(token_file))
    assert face_cluster_backends._worker_token() == "generated-secret"

    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_TOKEN", "direct-secret")
    with pytest.raises(RuntimeError, match="both direct and file tokens"):
        face_cluster_backends._worker_token()


def test_worker_client_encodes_scoped_handshake(monkeypatch):
    from services import face_worker_client

    requested = []
    monkeypatch.setattr(
        face_worker_client,
        "_request",
        lambda url, token, **_kwargs: requested.append((url, token)) or {"ready": True},
    )

    assert face_worker_client.handshake(
        "http://127.0.0.1:8787", "generated-token", ("cluster",)
    ) == {"ready": True}
    assert requested == [
        (
            "http://127.0.0.1:8787/v1/handshake?workloads=cluster",
            "generated-token",
        )
    ]


def test_remote_face_routing_accepts_full_fleet_and_rejects_duplicates(monkeypatch):
    from services import face_remote_inference

    monkeypatch.delenv("AISMART_FACE_PROCESS_WORKER_URL", raising=False)
    monkeypatch.setenv(
        "AISMART_FACE_PROCESS_WORKER_URLS",
        "http://127.0.0.1:8788,http://127.0.0.1:8789",
    )
    assert face_remote_inference._endpoints() == [
        "http://127.0.0.1:8788",
        "http://127.0.0.1:8789",
    ]

    monkeypatch.setenv(
        "AISMART_FACE_PROCESS_WORKER_URLS",
        "http://127.0.0.1:8788,http://127.0.0.1:8789,http://127.0.0.1:8790",
    )
    assert len(face_remote_inference._endpoints()) == 3

    monkeypatch.setenv(
        "AISMART_FACE_PROCESS_WORKER_URLS",
        "http://127.0.0.1:8788,http://127.0.0.1:8788",
    )
    with pytest.raises(face_remote_inference.RemoteFaceError, match="duplicate"):
        face_remote_inference._endpoints()


def test_worker_health_is_lightweight_and_readiness_is_scoped():
    source = (ROOT / "worker_app.py").read_text("utf-8")
    health_body = source.split('def health():', 1)[1].split('@app.get("/ready")', 1)[0]
    assert "_capabilities" not in health_body
    assert 'requested == ("face",)' in source
    assert 'requested == ("cluster",)' in source
    assert "runtime_overrides" in source


def test_universal_image_uses_repository_wheelhouse_and_ships_runtime_and_faiss_libs():
    dockerfile = (ROOT / "docker" / "worker-cuda12-universal.Dockerfile").read_text(
        "utf-8"
    )
    requirements = (
        ROOT / "requirements" / "worker-cuda12-universal.txt"
    ).read_text("utf-8")

    assert "FROM scratch AS universal-wheelhouse" in dockerfile
    assert "COPY wheelhouse/universal/ /wheelhouse/" in dockerfile
    assert "rtx3050-runtime" not in dockerfile
    assert "COPY gpu_worker_runtime.py /app/gpu_worker_runtime.py" in dockerfile
    assert "/runtime-libs/libfaiss.so" in dockerfile
    assert "/runtime-libs/libfaiss_python_callbacks.so" in dockerfile
    assert "COPY --from=faiss-build /runtime-libs/ /usr/local/lib/" in dockerfile
    assert "LD_LIBRARY_PATH=/usr/local/lib:" in dockerfile
    assert "127.0.0.1:8787/health" in dockerfile
    for dependency in ("transformers==", "timm==", "fairscale=="):
        assert dependency in requirements
    for model_suffix in (".onnx", ".pth", ".safetensors"):
        assert model_suffix not in requirements


def test_verified_wheelhouse_contract_is_generic_and_offline_at_install_time():
    manifest_path = ROOT / "requirements" / "universal-wheelhouse.json"
    prepare_path = ROOT / "scripts" / "prepare_universal_wheelhouse.ps1"
    verifier_path = ROOT / "scripts" / "verify_universal_wheelhouse.py"
    fetch_path = ROOT / "scripts" / "fetch_verified_with_resume.sh"

    assert manifest_path.is_file()
    assert prepare_path.is_file()
    assert verifier_path.is_file()
    assert fetch_path.is_file()
    manifest = json.loads(manifest_path.read_text("utf-8"))
    assert len(manifest["artifacts"]) == 6
    assert all(len(item["sha256"]) == 64 and item["size"] > 0 for item in manifest["artifacts"])
    prepare = prepare_path.read_text("utf-8")
    assert "wheelhouse\\universal" in prepare
    assert "rtx3050-runtime" not in prepare
    assert "--continue-at" in prepare
    dockerignore = (ROOT / ".dockerignore").read_text("utf-8")
    assert "!wheelhouse/universal/**" in dockerignore


def test_p100_compose_uses_one_read_only_model_root_and_isolated_jobs():
    compose_path = ROOT / "compose.p100-dual.yaml"
    assert compose_path.is_file()
    payload = yaml.safe_load(compose_path.read_text("utf-8"))
    services = payload["services"]
    assert set(services) == {"worker-gpu0", "worker-gpu1", "cluster"}

    for index in (0, 1):
        service = services[f"worker-gpu{index}"]
        assert service["environment"]["CUDA_VISIBLE_DEVICES"] == "0"
        assert service["environment"]["AISMART_FACE_MODEL_ROOT"] == "/data/models"
        assert service["environment"]["AISMART_GPU_MODEL_ROOT"] == "/data/models"
        assert "${GALLERY_MODEL_DIR}:/data/models:ro" in service["volumes"]
        assert f"worker_gpu{index}_jobs:/data/jobs" in service["volumes"]
        assert service["deploy"]["resources"]["reservations"]["devices"][0][
            "device_ids"
        ] == [str(index)]
        assert "/health" in " ".join(service["healthcheck"]["test"])

    serialized = compose_path.read_text("utf-8").lower()
    for forbidden in ("/data/database", "/data/search", "source_dir", "gallery_dir"):
        assert forbidden not in serialized
    assert "${GALLERY_MODEL_DIR}:/data/models:ro" in services["cluster"]["volumes"]
    assert "cluster_jobs:/data/jobs" in services["cluster"]["volumes"]
    assert services["cluster"]["environment"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert services["cluster"]["environment"]["AISMART_WORKER_FACE_GPU_IDS"] == "0,1"
    assert services["cluster"]["deploy"]["resources"]["reservations"]["devices"][0][
        "device_ids"
    ] == ["0", "1"]


def test_p100_management_and_immutable_delivery_are_non_destructive():
    manager_path = ROOT / "scripts" / "manage_p100_dual_containers.py"
    delivery_path = ROOT / "scripts" / "p100_container_delivery.py"
    assert manager_path.is_file()
    assert delivery_path.is_file()
    manager = manager_path.read_text("utf-8")
    delivery = delivery_path.read_text("utf-8")
    assert "--no-build" in manager
    assert "fcntl.flock" in manager
    for forbidden in ("docker compose down", "docker rm", "docker image prune"):
        assert forbidden not in manager
    assert "docker\", \"save" in delivery
    assert "docker\", \"load" in delivery
    assert "require_same_image_id" in delivery
    assert "IMAGE_ID_PATTERN" in delivery


class _FakeP100Runner:
    def __init__(
        self, *, images=None, running=(), image_available=True, start_success=True
    ):
        self.images = dict(images or {})
        self.running = set(running)
        self.image_available = image_available
        self.start_success = start_success
        self.calls = []

    def image_exists(self, _image_id):
        return self.image_available

    def container_image(self, service):
        return self.images.get(service)

    def is_running(self, service):
        return service in self.running

    def compose(self, *arguments):
        self.calls.append(arguments)
        if self.start_success and "up" in arguments:
            if "cluster" in arguments:
                self.running.add("cluster")
            else:
                self.running.update(("worker-gpu0", "worker-gpu1"))
        if "stop" in arguments:
            self.running.difference_update(
                name for name in ("worker-gpu0", "worker-gpu1", "cluster")
                if name in arguments
            )


def test_p100_start_rejects_mutable_or_invalid_image_references():
    from scripts import manage_p100_dual_containers as manager

    for image in (
        "gallery-worker:latest",
        "gallery-worker@sha256:" + "a" * 64,
        "sha256:short",
        "",
    ):
        runner = _FakeP100Runner()
        with pytest.raises(RuntimeError, match="immutable full image ID"):
            manager.transition("start-inference", runner, image)
        assert runner.calls == []


def test_p100_start_refuses_mismatched_existing_container_without_side_effects():
    from scripts import manage_p100_dual_containers as manager

    expected = "sha256:" + "a" * 64
    runner = _FakeP100Runner(images={
        "worker-gpu0": "sha256:" + "b" * 64,
        "worker-gpu1": expected,
    })

    with pytest.raises(RuntimeError, match="container image mismatch"):
        manager.transition("start-inference", runner, expected)
    assert runner.calls == []


@pytest.mark.parametrize(
    "images",
    (
        {},
        {
            "worker-gpu0": "sha256:" + "a" * 64,
            "worker-gpu1": "sha256:" + "a" * 64,
        },
    ),
)
def test_p100_start_allows_absent_or_exact_matching_containers(images):
    from scripts import manage_p100_dual_containers as manager

    expected = "sha256:" + "a" * 64
    runner = _FakeP100Runner(images=images)

    manager.transition("start-inference", runner, expected)

    assert runner.calls == [
        ("up", "-d", "--no-build", "--no-recreate", "worker-gpu0", "worker-gpu1")
    ]


def test_p100_cluster_mismatch_stops_before_inference_workers_are_stopped():
    from scripts import manage_p100_dual_containers as manager

    expected = "sha256:" + "a" * 64
    runner = _FakeP100Runner(
        images={"cluster": "sha256:" + "b" * 64},
        running={"worker-gpu0", "worker-gpu1"},
    )

    with pytest.raises(RuntimeError, match="container image mismatch"):
        manager.transition("start-cluster", runner, expected)
    assert runner.calls == []


def test_p100_start_refuses_missing_local_image_before_any_compose_action():
    from scripts import manage_p100_dual_containers as manager

    expected = "sha256:" + "a" * 64
    runner = _FakeP100Runner(
        image_available=False,
        running={"worker-gpu0", "worker-gpu1"},
    )

    with pytest.raises(RuntimeError, match="not available locally"):
        manager.transition("start-cluster", runner, expected)
    assert runner.calls == []
    assert runner.running == {"worker-gpu0", "worker-gpu1"}


def test_p100_start_requires_every_target_container_to_be_running_after_up():
    from scripts import manage_p100_dual_containers as manager

    expected = "sha256:" + "a" * 64
    runner = _FakeP100Runner(start_success=False)

    with pytest.raises(RuntimeError, match="did not reach running state"):
        manager.transition("start-inference", runner, expected)
    assert runner.calls == [
        ("up", "-d", "--no-build", "--no-recreate", "worker-gpu0", "worker-gpu1")
    ]


def test_p100_compose_requires_an_explicit_image_id_variable():
    source = (ROOT / "compose.p100-dual.yaml").read_text("utf-8")
    assert "GALLERY_GPU_WORKER_IMAGE_ID" in source
    assert "GALLERY_GPU_WORKER_IMAGE:?" not in source
