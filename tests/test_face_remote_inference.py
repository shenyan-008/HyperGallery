# PURPOSE: Verify remote face routing, integrity, GPU scheduling, and bounded retry behavior.
# WHEN: Remote face client, signatures, or convergence routing changes.
# MAINTAIN: Use synthetic numeric payloads only; never open real media or databases.
# DO NOT: Contact external workers, load GPU models, or write profile data.
import base64
import urllib.error

import numpy as np
import pytest


def _configure(monkeypatch):
    monkeypatch.setenv("AISMART_FACE_PROCESS_TRANSPORT", "worker-api")
    monkeypatch.setenv("AISMART_FACE_PROCESS_WORKER_URL", "https://10.20.0.10:8787")
    monkeypatch.setenv("AISMART_FACE_PROCESS_WORKER_TOKEN", "test-token")


def test_remote_face_preflight_requires_exact_config_and_cuda(monkeypatch):
    from services import face_remote_inference as remote

    _configure(monkeypatch)
    monkeypatch.setattr(remote, "_preflight_cache", None)
    expected = remote._config_hash()
    requested = []

    def fake_request(url, *_args):
        requested.append(url)
        return {
            "protocol": "1.1",
            "capabilities": {"face_inference": {
                "available": True, "gpu_ids": [0, 1], "config_hash": expected,
            }},
        }

    monkeypatch.setattr(remote, "_json_request", fake_request)
    result = remote.preflight()
    assert result["gpu_ids"] == [0, 1]
    assert result["config_hash"] == expected
    assert requested == ["http://10.20.0.10:8787/v1/handshake?workloads=face"]


def test_remote_face_preflight_registers_two_direct_workers(monkeypatch):
    from services import face_remote_inference as remote

    _configure(monkeypatch)
    monkeypatch.delenv("AISMART_FACE_PROCESS_WORKER_URL", raising=False)
    monkeypatch.setenv(
        "AISMART_FACE_PROCESS_WORKER_URLS",
        "http://10.20.0.10:8788,http://10.20.0.10:8789",
    )
    monkeypatch.setattr(remote, "_preflight_cache", None)
    expected = remote._config_hash()
    requested = []

    def fake_request(url, *_args):
        requested.append(url)
        return {
            "protocol": "1.2",
            "capabilities": {"face_inference": {
                "available": True, "gpu_ids": [0], "config_hash": expected,
            }},
        }

    monkeypatch.setattr(remote, "_json_request", fake_request)

    result = remote.preflight()

    assert [target["endpoint"] for target in result["targets"]] == [
        "http://10.20.0.10:8788", "http://10.20.0.10:8789",
    ]
    assert requested == [
        "http://10.20.0.10:8788/v1/handshake?workloads=face",
        "http://10.20.0.10:8789/v1/handshake?workloads=face",
    ]


def test_remote_face_preflight_selects_largest_semantic_pool(monkeypatch):
    import config
    from services import face_remote_inference as remote, worker_registry

    _configure(monkeypatch)
    monkeypatch.delenv("AISMART_FACE_PROCESS_WORKER_URL", raising=False)
    monkeypatch.setattr(remote, "_preflight_cache", None)
    expected = remote._config_hash()
    candidates = []
    for endpoint, semantic_hash in (
        ("https://one", "a" * 64),
        ("https://two", "a" * 64),
        ("https://three", "b" * 64),
    ):
        candidates.append({
            "endpoint": endpoint,
            "token": endpoint,
            "handshake": {
                "protocol": "1.2",
                "capabilities": {"face_inference": {
                    "available": True,
                    "gpu_ids": [0],
                    "config_hash": expected,
                    "semantic_config_hash": semantic_hash,
                }},
            },
        })
    monkeypatch.setattr(worker_registry, "healthy_nodes", lambda *_args, **_kwargs: candidates)
    runtime = remote.preflight()
    assert [target["endpoint"] for target in runtime["targets"]] == [
        "https://one", "https://two"
    ]
    assert runtime["workload_hashes"] == {"face": "a" * 64}


def test_remote_face_inference_uses_logical_gpu_zero_and_preserves_crop(monkeypatch):
    from services import face_remote_inference as remote

    _configure(monkeypatch)
    monkeypatch.setattr(remote, "_preflight_cache", None)
    monkeypatch.setattr(remote, "_gpu_cursor", 0)
    config_hash = remote._config_hash()
    monkeypatch.setattr(remote, "preflight", lambda: {
        "endpoint": "http://10.20.0.10:8787", "gpu_ids": [0, 1],
        "config_hash": config_hash,
    })
    gpu_calls = []
    embedding = np.asarray([0.25, 0.75], dtype=np.float32).tobytes()

    def fake_post(_endpoint, _token, payload, gpu_id, sent_config_hash):
        import hashlib
        gpu_calls.append(gpu_id)
        return {
            "success": True, "input_hash": hashlib.sha256(payload).hexdigest(),
            "config_hash": sent_config_hash, "face_count": 1,
            "execution_provider": "CUDAExecutionProvider",
            "faces": [{
                "bbox": [1, 2, 5, 8], "det_score": 0.9,
                "embedding_b64": base64.b64encode(embedding).decode("ascii"),
                "crop_jpeg_b64": base64.b64encode(b"crop").decode("ascii"),
                "age": 20, "gender_code": 1,
            }],
        }

    monkeypatch.setattr(remote, "_post_image", fake_post)
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    first = remote.infer_source_bytes(b"synthetic-one", image)
    assert first[0].bbox.tolist() == [1, 2, 5, 8]
    assert remote.consume_crop(image, first[0].bbox) == b"crop"
    remote.infer_source_bytes(b"synthetic-two", image)
    assert gpu_calls == [0, 0]


def test_remote_face_single_endpoint_failure_is_not_retried(monkeypatch):
    from services import face_remote_inference as remote

    _configure(monkeypatch)
    monkeypatch.setattr(remote, "preflight", lambda: {
        "endpoint": "http://10.20.0.10:8787", "gpu_ids": [0],
        "config_hash": remote._config_hash(),
    })
    calls = []

    def fail(*_args):
        calls.append(1)
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(remote, "_post_image", fail)
    with pytest.raises(remote.RemoteFaceError, match="after 1 bounded attempt"):
        remote.infer_source_bytes(b"synthetic", np.zeros((1, 1, 3), dtype=np.uint8))
    assert len(calls) == 1


def test_remote_face_second_attempt_fails_over_to_next_node(monkeypatch):
    from services import face_remote_inference as remote

    _configure(monkeypatch)
    monkeypatch.setattr(remote, "_gpu_cursor", 0)
    config_hash = remote._config_hash()
    monkeypatch.setattr(remote, "preflight", lambda: {
        "targets": [
            {"endpoint": "http://10.20.0.10:8787", "token": "one", "gpu_ids": [0]},
            {"endpoint": "http://10.20.0.11:8787", "token": "two", "gpu_ids": [0, 1]},
        ],
        "config_hash": config_hash,
    })
    calls = []

    def fake_post(endpoint, token, payload, gpu_id, sent_hash):
        import hashlib
        calls.append((endpoint, token, gpu_id))
        if len(calls) == 1:
            raise urllib.error.URLError("first node offline")
        return {
            "success": True, "input_hash": hashlib.sha256(payload).hexdigest(),
            "config_hash": sent_hash, "face_count": 0, "faces": [],
            "execution_provider": "CUDAExecutionProvider",
        }

    monkeypatch.setattr(remote, "_post_image", fake_post)
    remote.infer_source_bytes(b"synthetic", np.zeros((1, 1, 3), dtype=np.uint8))
    assert calls == [
        ("http://10.20.0.10:8787", "one", 0),
        ("http://10.20.0.11:8787", "two", 0),
    ]


def test_face_signature_changes_with_remote_transport(monkeypatch):
    from services import signatures

    monkeypatch.setenv("AISMART_FACE_PROCESS_TRANSPORT", "local")
    local = signatures.face_signature()
    monkeypatch.setenv("AISMART_FACE_PROCESS_TRANSPORT", "worker-api")
    remote = signatures.face_signature()
    assert local != remote
    assert "transport=worker-api-gpu-required-v2" in remote


def test_remote_face_route_never_loads_local_face_service(monkeypatch):
    from services import converge_run, face_remote_inference

    monkeypatch.setattr(face_remote_inference, "enabled", lambda: True)
    monkeypatch.setattr(face_remote_inference, "preflight", lambda: {"gpu_ids": [0, 1]})
    assert converge_run._face_service_available() is True


def test_remote_face_rejects_non_read_once_dimension_path(monkeypatch):
    from services import converge_run, face_remote_inference

    monkeypatch.setattr(face_remote_inference, "enabled", lambda: True)
    state = {
        "running": True, "done": 0, "success": 0, "errors": 0,
        "current_dimension": "", "status_text": "",
    }
    converge_run._run_face_dimension([1, 2], {}, state)
    assert state["done"] == state["errors"] == 2
    assert state["fatal_error"]["error_code"] == "remote_face_requires_read_once_fanout"
