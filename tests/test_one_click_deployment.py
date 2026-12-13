# PURPOSE: Lock the beginner-facing local and remote Docker deployment contracts.
# WHEN: Compose or one-click deployment scripts change.
# MAINTAIN: Keep checks static and free of Docker, network, GPU, data, and credential access.
# DO NOT: Start containers, generate secrets, or inspect user data.
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _read(relative_path):
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_published_app_compose_is_immutable_cpu_only_and_has_correct_mounts():
    compose = _read("compose.yaml")
    assert "required: false" in compose
    assert "build:" not in compose
    assert "GALLERY_APP_IMAGE_ID:?" in compose
    assert "AISMART_FACE_PROCESS_TRANSPORT: ${GALLERY_FACE_PROCESS_TRANSPORT:-local}" in compose
    assert "reservations:" not in compose
    assert ":/library:ro" in compose
    assert ":/data:rw" in compose
    assert "${GALLERY_APP_PORT:-37423}:37423" in compose
    assert "GALLERY_CPU_WORKER_IMAGE" not in compose
    assert "worker_token" not in compose
    assert "GALLERY_SECRET_ENV_NAMES" not in compose


def test_published_worker_templates_use_immutable_single_gpu_images():
    local_gpu = _read("compose.local-gpu.yaml")
    remote = _read("compose.worker.yaml")
    for content in (local_gpu, remote):
        assert "build:" not in content
        assert "GALLERY_GPU_WORKER_IMAGE_ID:?" in content
        assert "count: all" not in content
        assert 'device_ids: ["${GALLERY_WORKER_GPU_ID:-0}"]' in content
        assert 'CUDA_VISIBLE_DEVICES: "0"' in content
        assert "AISMART_WORKER_ROLE: gpu-only" in content
        assert 'AISMART_WORKER_FACE_GPU_IDS: "0"' in content
        assert 'AISMART_FACE_MAX_CONCURRENT: "1"' in content
        assert ":/data/models:ro" in content
        assert ":/library" not in content
        assert ":/database" not in content
    assert "AISMART_FACE_PROCESS_WORKER_URL: http://worker:8787" in local_gpu
    assert "GALLERY_SECRET_ENV_NAMES" in local_gpu
    assert "worker_token" in local_gpu
    assert "worker_jobs:/data/jobs" in remote


def test_all_published_compose_files_forbid_build_sections():
    for path in (
        "compose.yaml", "compose.local-gpu.yaml", "compose.worker.yaml",
        "compose.p100-dual.yaml",
    ):
        assert "build:" not in _read(path)


def test_local_script_selects_cpu_or_all_docker_visible_gpus_without_user_choice():
    script = _read("scripts/deploy_local.ps1")
    assert "--query-gpu=index" in script
    assert "docker run --rm --gpus all" in script
    assert "compose.worker.yaml" in script
    assert "Docker cannot access them" in script
    assert "-ModelDir" in script or "ModelDir" in script
    assert "verify_universal_model_layout.py" in script
    assert ".insightface" not in script
    assert "worker_token.txt" in script
    assert "RandomNumberGenerator" in script
    assert "/ready" in script
    assert "AISMART_FACE_CLUSTER_APPLY" not in script


def test_remote_script_is_gpu_only_proxy_aware_and_never_prints_token():
    script = _read("scripts/deploy_gpu_worker_ubuntu.sh")
    launcher = _read("scripts/run_gpu_worker_compose.py")
    compose = _read("compose.worker.yaml")
    assert "--proxy" in script
    assert "--token-file" in script
    assert "--model-dir" in script
    assert "gallery-proxy.conf" in script
    assert "install_gpu_worker_runtime_ubuntu.sh" in script
    assert "GPU-only Worker refused" in script
    assert "--query-gpu=index" in script
    assert "GALLERY_WORKER_FACE_GPU_IDS" not in script
    assert "GALLERY_MODEL_DIR" in launcher
    assert "docker run --rm --gpus all" in script
    assert "provision_worker_token.sh" in script
    assert "run_gpu_worker_compose.py" in script
    assert "refusing to overwrite an existing empty Worker token file" in script
    assert "/ready" in launcher
    assert "/ready" not in script
    assert "cat ${token_path}" not in script
    assert "AISMART_FACE_CLUSTER_APPLY" not in script
    assert 'env["GALLERY_WORKER_TOKEN"] = token' in launcher
    assert "print(token)" not in launcher
    assert "environment: GALLERY_WORKER_TOKEN" in compose
    assert 'uid: "10001"' in compose
    assert 'gid: "10001"' in compose


def test_remote_worker_is_image_only_and_never_builds_on_p100():
    compose = _read("compose.worker.yaml")
    launcher = _read("scripts/run_gpu_worker_compose.py")
    deployer = _read("scripts/deploy_gpu_worker_ubuntu.sh")
    worker_block = compose.split("  worker:", 1)[1].split("    environment:", 1)[0]
    assert "GALLERY_GPU_WORKER_IMAGE:?" in worker_block
    assert "build:" not in worker_block
    assert "host_wheelhouse" not in compose
    assert "--build" not in launcher
    assert 'env["GALLERY_GPU_WORKER_IMAGE"]' in launcher
    assert "--image" in launcher
    assert "GALLERY_GPU_WORKER_IMAGE" in deployer


def test_remote_launcher_accepts_only_a_complete_lowercase_sha256_digest(monkeypatch, tmp_path):
    launcher = _launcher_module()
    token_path, model_dir, compose_file = _launcher_inputs(tmp_path)
    image = "registry.example/gallery-worker@sha256:" + "a" * 64
    captured = {}

    def fake_run(arguments, **kwargs):
        captured["arguments"] = arguments
        captured["environment"] = kwargs["env"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    assert launcher.main([
        "--token-path", str(token_path), "--model-dir", str(model_dir),
        "--compose-file", str(compose_file), "--image", image,
    ]) == 0
    assert captured["environment"]["GALLERY_GPU_WORKER_IMAGE"] == image
    assert "--build" not in captured["arguments"]


@pytest.mark.parametrize("image", [
    "",
    " ",
    "foo@sha256:",
    "foo@sha256:" + "a" * 63,
    "foo@sha256:" + "A" * 64,
    "foo@sha256:" + "a" * 64 + "tail",
    " foo@sha256:" + "a" * 64,
    "foo@sha256:" + "a" * 64 + " ",
])
def test_remote_launcher_rejects_nonexact_digest_before_docker(monkeypatch, tmp_path, image):
    launcher = _launcher_module()
    token_path, model_dir, compose_file = _launcher_inputs(tmp_path)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("Docker ran"))

    with pytest.raises(RuntimeError, match="pinned digest"):
        launcher.main([
            "--token-path", str(token_path), "--model-dir", str(model_dir),
            "--compose-file", str(compose_file), "--image", image,
        ])


def test_p100_bare_metal_launcher_hard_isolates_one_process_per_gpu():
    script = _read("scripts/run_p100_dual_workers.sh")
    assert "physical_gpus=(0 1)" in script
    assert "ports=(8788 8789)" in script
    assert 'CUDA_VISIBLE_DEVICES="${physical_gpu}"' in script
    assert "sysconfig.get_paths()" in script
    assert 'LD_LIBRARY_PATH="${nvidia_library_path}' in script
    assert "AISMART_WORKER_FACE_GPU_IDS=0" in script
    assert 'gpu${physical_gpu}/jobs' in script
    assert "uvicorn worker_app:app" in script
    assert "scene/rope_vit_reg4_b14_capi-places365.onnx" in script
    assert "scene/rope_vit_reg4_b14_capi-places365.onnx_metadata.json" in script
    assert "docker run" not in script.lower()
    assert "docker compose" not in script.lower()
    assert "kill -9" not in script


def test_p100_bare_metal_launcher_allows_only_bounded_media_capacity():
    script = _read("scripts/run_p100_dual_workers.sh")
    assert 'media_max_concurrent="${AISMART_MEDIA_MAX_CONCURRENT:-1}"' in script
    assert '[[ ! "${media_max_concurrent}" =~ ^[123]$ ]]' in script
    assert 'AISMART_MEDIA_MAX_CONCURRENT="${media_max_concurrent}"' in script
    assert 'ram_execution_batch="${AISMART_RAM_EXECUTION_BATCH:-1}"' in script
    assert '[[ ! "${ram_execution_batch}" =~ ^(1|16|32)$ ]]' in script
    assert 'AISMART_RAM_EXECUTION_BATCH="${ram_execution_batch}"' in script
    assert 'scene_preprocess_workers="${AISMART_SCENE_PREPROCESS_WORKERS:-8}"' in script
    assert '[[ ! "${scene_preprocess_workers}" =~ ^([1-9]|1[0-6])$ ]]' in script
    assert 'AISMART_SCENE_PREPROCESS_WORKERS="${scene_preprocess_workers}"' in script
