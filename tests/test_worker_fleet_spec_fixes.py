# PURPOSE: Lock deployment, direct-fleet, registry concurrency, and cluster-pool review fixes.
# WHEN: Address worker-fleet specification review findings.
# MAINTAIN: Use static scripts, temporary databases, and mocked network only.
# DO NOT: Run Docker, contact Workers, inspect media, or write production data.
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def test_deployment_scripts_require_digest_images_and_never_build():
    local = _read("scripts/deploy_local.ps1")
    ubuntu = _read("scripts/deploy_gpu_worker_ubuntu.sh")
    launcher = _read("scripts/run_gpu_worker_compose.py")
    assert "AppImageId" in local and "WorkerImageId" in local
    assert "@sha256:" in local and "GALLERY_APP_IMAGE_ID" in local
    assert "GALLERY_GPU_WORKER_IMAGE_ID" in local
    assert "--worker-image-id" in ubuntu and "@sha256:" in ubuntu
    assert "--worker-image-id" in launcher and "IMAGE_ID_PATTERN" in launcher
    assert "GALLERY_GPU_WORKER_IMAGE_ID" in launcher
    assert "GALLERY_MODEL_DIR" in local and "GALLERY_MODEL_DIR" in launcher
    for source in (local, ubuntu, launcher):
        assert "--build" not in source


def test_deployment_scripts_start_one_project_per_physical_gpu_and_cpu_waits_only_app():
    local = _read("scripts/deploy_local.ps1")
    ubuntu = _read("scripts/deploy_gpu_worker_ubuntu.sh")
    launcher = _read("scripts/run_gpu_worker_compose.py")
    assert "gallery-worker-$gpuId" in local
    assert "GALLERY_WORKER_GPU_ID" in local
    assert "GALLERY_WORKER_BIND" in local
    assert "gallery-worker-${gpu_id}" in ubuntu
    assert "--project-name" in ubuntu and "--gpu-id" in ubuntu and "--port" in ubuntu
    assert '"-p", args.project_name' in launcher
    assert 'env["GALLERY_WORKER_GPU_ID"]' in launcher
    assert 'env["GALLERY_WORKER_BIND"]' in launcher
    assert "CPU mode waits only for the App" in local


def _launcher_args(tmp_path):
    token = tmp_path / "token.txt"
    token.write_text("t" * 64, encoding="utf-8")
    certificate = tmp_path / "worker.crt"
    key = tmp_path / "worker.key"
    ca = tmp_path / "controller-ca.crt"
    for path in (certificate, key, ca):
        path.write_text("test", encoding="utf-8")
    model = tmp_path / "models-root"
    (model / "models" / "buffalo_l").mkdir(parents=True)
    compose = tmp_path / "compose.worker.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")
    return [
        "--token-path", str(token),
        "--certificate-path", str(certificate),
        "--key-path", str(key), "--ca-path", str(ca),
        "--release", "gallery@sha256:" + "b" * 64,
        "--model-version", "test-model-pack",
        "--model-dir", str(model),
        "--compose-file", str(compose),
        "--worker-image-id", "registry/gallery@sha256:" + "a" * 64,
        "--project-name", "gallery-worker-0", "--gpu-id", "0", "--port", "8787",
    ]


def test_worker_launcher_waits_for_ready_with_same_compose_environment(tmp_path, monkeypatch):
    from scripts import run_gpu_worker_compose as launcher

    calls = []
    return_codes = iter((0, 1, 0))
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=next(return_codes))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher, "READY_ATTEMPTS", 2)
    monkeypatch.setattr(launcher.time, "sleep", lambda _seconds: None)

    assert launcher.main(_launcher_args(tmp_path)) == 0
    assert len(calls) == 3
    assert "up" in calls[0][0]
    assert all("exec" in command for command, _kwargs in calls[1:])
    assert all(kwargs["env"] is calls[0][1]["env"] for _command, kwargs in calls[1:])
    assert all(kwargs["env"]["GALLERY_GPU_WORKER_IMAGE_ID"].endswith("a" * 64)
               for _command, kwargs in calls)
    assert all(kwargs["env"]["GALLERY_WORKER_TOKEN"] == "t" * 64
               for _command, kwargs in calls)


def test_worker_launcher_returns_nonzero_when_ready_never_passes(tmp_path, monkeypatch):
    from scripts import run_gpu_worker_compose as launcher

    calls = []
    monkeypatch.setattr(
        launcher.subprocess, "run",
        lambda command, **kwargs: calls.append((command, kwargs)) or SimpleNamespace(returncode=0 if "up" in command else 1),
    )
    monkeypatch.setattr(launcher, "READY_ATTEMPTS", 2)
    monkeypatch.setattr(launcher.time, "sleep", lambda _seconds: None)
    assert launcher.main(_launcher_args(tmp_path)) != 0
    assert len([command for command, _kwargs in calls if "exec" in command]) == 2


def test_parent_ubuntu_script_delegates_ready_wait_without_reparsing_compose():
    ubuntu = _read("scripts/deploy_gpu_worker_ubuntu.sh")
    deployment = ubuntu.split("for gpu_id in", 1)[1]
    assert "run_gpu_worker_compose.py" in deployment
    assert "docker compose" not in deployment
    assert "urllib.request" not in deployment


def test_readme_uses_current_digest_only_deployment_parameters():
    readme = _read("README.md")
    assert "-AppImageId" in readme
    assert "-WorkerImageId" in readme
    assert "-ModelDir" in readme
    assert "--worker-image-id" in readme
    assert "--model-dir" in readme
    assert "-FaceModelDir" not in readme
    assert "--build" not in readme


def _media_handshake(digest="a" * 64):
    return {
        "protocol": "1.2",
        "capabilities": {"gpu_workloads": {
            "available": True, "gpu_ids": [0], "config_hash": digest,
            "workloads": {"search": {"gpu_ids": [0], "semantic_config_hash": digest}},
        }},
        "workload_config_hashes": {"search": digest},
    }


def test_direct_gpu_fleet_keeps_healthy_nodes_when_one_handshake_is_lost(monkeypatch):
    from services import gpu_remote_inference as remote

    monkeypatch.setattr(remote, "_preflight_cache", None)
    monkeypatch.setattr(remote, "_endpoints", lambda: ["https://one", "https://lost", "https://two"])
    monkeypatch.setattr(remote, "_token", lambda: "token")
    monkeypatch.setattr(
        remote, "_json_get",
        lambda url, *_args: (_ for _ in ()).throw(TimeoutError("lost"))
        if "lost" in url else _media_handshake(),
    )
    runtime = remote.preflight(["search"])
    assert [item["endpoint"] for item in runtime["targets"]] == ["https://one", "https://two"]


def test_direct_face_fleet_keeps_healthy_nodes_when_one_handshake_is_lost(monkeypatch):
    from services import face_remote_inference as remote

    expected = remote._config_hash()
    response = {"protocol": "1.2", "capabilities": {"face_inference": {
        "available": True, "gpu_ids": [0], "config_hash": expected,
        "semantic_config_hash": "f" * 64,
    }}}
    monkeypatch.setattr(remote, "_preflight_cache", None)
    monkeypatch.setattr(remote, "_direct_endpoints", lambda: ["https://one", "https://lost", "https://two"])
    monkeypatch.setattr(remote, "_token", lambda: "token")
    monkeypatch.setattr(
        remote, "_json_request",
        lambda url, *_args: (_ for _ in ()).throw(TimeoutError("lost"))
        if "lost" in url else response,
    )
    assert len(remote.preflight()["targets"]) == 2


def test_face_preflight_cold_cache_is_single_flight(monkeypatch):
    from services import face_remote_inference as remote

    expected = remote._config_hash()
    response = {"protocol": "1.2", "capabilities": {"face_inference": {
        "available": True, "gpu_ids": [0], "config_hash": expected,
        "semantic_config_hash": "f" * 64,
    }}}
    monkeypatch.setattr(remote, "_preflight_cache", None)
    monkeypatch.setattr(remote, "_direct_endpoints", lambda: ["https://one", "https://two"])
    monkeypatch.setattr(remote, "_token", lambda: "token")
    calls = []

    def handshake(*_args):
        calls.append(1)
        time.sleep(0.03)
        return response

    monkeypatch.setattr(remote, "_json_request", handshake)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _value: remote.preflight(), range(4)))

    assert len(calls) == 2
    assert all(len(result["targets"]) == 2 for result in results)


def test_universal_model_layout_lists_all_face_and_worker_files(tmp_path):
    from scripts import verify_universal_model_layout as layout

    expected = {
        "models/buffalo_l/1k3d68.onnx",
        "models/buffalo_l/2d106det.onnx",
        "models/buffalo_l/det_10g.onnx",
        "models/buffalo_l/genderage.onnx",
        "models/buffalo_l/w600k_r50.onnx",
        "embedding/siglip2-so400m-384/model.safetensors",
        "embedding/siglip2-so400m-384/config.json",
        "embedding/siglip2-so400m-384/preprocessor_config.json",
        "wd_tagger/model.onnx",
        "wd_tagger/selected_tags.csv",
        "ram_plus/ram_plus_swin_large_14m.pth",
        "scene/rope_vit_reg4_b14_capi-places365.onnx",
        "scene/rope_vit_reg4_b14_capi-places365.onnx_metadata.json",
    }
    assert set(layout.REQUIRED_FILES) == expected
    assert layout.missing_files(tmp_path) == list(layout.REQUIRED_FILES)


def test_deployment_scripts_validate_universal_model_root_before_any_container():
    local = _read("scripts/deploy_local.ps1")
    ubuntu = _read("scripts/deploy_gpu_worker_ubuntu.sh")
    for source in (local, ubuntu):
        assert "verify_universal_model_layout.py" in source
        assert source.index("verify_universal_model_layout.py") < source.index("docker run")
        assert ".insightface" not in source
        assert "models/insightface" not in source


def test_registry_concurrent_new_nodes_never_exceed_64(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    monkeypatch.setenv("TOKEN_REF", "generated-test-token")
    monkeypatch.setattr(face_worker_client, "validate_endpoint", lambda value: value)
    monkeypatch.setattr(face_worker_client, "handshake", lambda *_args: {"protocol": "1.2"})
    for index in range(63):
        worker_registry.register_node(tmp_path, f"node-{index}", f"https://worker-{index}", "TOKEN_REF")

    def register(index):
        try:
            worker_registry.register_node(
                tmp_path, f"new-{index}", f"https://new-{index}", "TOKEN_REF"
            )
            return "ok"
        except RuntimeError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(register, (1, 2)))
    assert sorted(results) == ["ok", "rejected"]
    assert len(worker_registry.list_nodes(tmp_path)) == 64
    assert 'connection.execute("BEGIN IMMEDIATE")' in _read("services/worker_registry.py")


def test_face_request_hash_uses_worker_semantic_digest(tmp_path, monkeypatch):
    import worker_app
    from services import face_remote_inference as remote

    model_dir = tmp_path / "models" / "buffalo_l"
    model_dir.mkdir(parents=True)
    (model_dir / "detector.onnx").write_bytes(b"face-model")
    semantic = worker_app._face_semantic_config_hash(model_dir)
    expected_config = remote._config_hash()
    monkeypatch.setattr(remote, "_preflight_cache", None)
    monkeypatch.setattr(remote, "_direct_endpoints", lambda: ["https://one"])
    monkeypatch.setattr(remote, "_token", lambda: "token")
    calls = []
    def handshake(*_args):
        calls.append(1)
        return {"protocol": "1.2", "capabilities": {"face_inference": {
            "available": True, "gpu_ids": [0], "config_hash": expected_config,
            "semantic_config_hash": semantic,
        }}}
    monkeypatch.setattr(remote, "_json_request", handshake)
    assert remote.preflight()["config_hash"] == semantic
    assert remote.preflight()["config_hash"] == semantic
    assert len(calls) == 1


def test_mixed_request_hash_matches_worker_shared_algorithm(tmp_path, monkeypatch):
    import worker_app
    from services import gpu_remote_inference as remote

    model_root = tmp_path / "model-root"
    face_dir = model_root / "models" / "buffalo_l"
    face_dir.mkdir(parents=True)
    (face_dir / "detector.onnx").write_bytes(b"face-model")
    monkeypatch.setattr(worker_app, "FACE_MODEL_ROOT", model_root)
    monkeypatch.setattr(worker_app, "_multi_runtime", lambda: SimpleNamespace(
        config_hash=lambda workloads: "s" * 64
    ))
    face_hash = worker_app._face_semantic_config_hash(face_dir)
    response = _media_handshake("legacy".ljust(64, "0"))
    response["workload_config_hashes"].update(face=face_hash, search="s" * 64)
    response["capabilities"]["face_inference"] = {
        "config_hash": "c" * 64, "semantic_config_hash": face_hash,
    }
    hashes = remote._workload_hashes(response, ("face", "search"))
    assert remote._pool_config_hash(response, hashes, "x" * 64) == worker_app._media_config_hash(
        ("face", "search")
    )


def test_cluster_semantic_pool_is_fixed_and_client_rejects_wrong_pool(monkeypatch, tmp_path):
    from services import face_cluster_backends, face_worker_client

    nodes = [
        {"endpoint": "https://one", "token": "one", "handshake": {
            "workload_config_hashes": {"face_cluster": "a" * 64}}},
        {"endpoint": "https://two", "token": "two", "handshake": {
            "workload_config_hashes": {"face_cluster": "a" * 64}}},
        {"endpoint": "https://wrong", "token": "wrong", "handshake": {
            "workload_config_hashes": {"face_cluster": "b" * 64}}},
    ]
    digest, selected = face_cluster_backends._select_worker_semantic_pool(nodes)
    assert digest == "a" * 64
    assert [node["endpoint"] for node in selected] == ["https://one", "https://two"]

    plan = SimpleNamespace(gpu_ids=(0,), workload_hash=digest, backend="faiss-gpu")
    monkeypatch.setattr(face_worker_client, "handshake", lambda *_args: {
        "protocol": "1.2", "artifact_schema": 1, "running_jobs": 0, "max_concurrent": 1,
        "workload_config_hashes": {"face_cluster": "b" * 64},
        "capabilities": {"faiss_gpu_smoke_by_id": {"0": True}, "disk_free": 10**12},
    })
    with pytest.raises(RuntimeError, match="semantic"):
        face_worker_client.run_cluster(
            [("https://wrong", "wrong")], tmp_path, {"count": 1, "dimension": 1},
            plan, "faiss_gpu", {},
        )
