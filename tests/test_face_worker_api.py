# PURPOSE: Verify worker authentication, artifact isolation, idempotency, and API transport preflight.
# WHEN: Worker protocol, client, scheduler, or Docker entrypoint changes.
# MAINTAIN: Use tiny numeric payloads and no media or production databases.
# DO NOT: Start GPU libraries, external servers, or production jobs.
import hashlib
from types import SimpleNamespace

import pytest


def _client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import worker_app

    monkeypatch.setattr(worker_app, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(worker_app, "TOKEN", "test-token")
    monkeypatch.setattr(worker_app, "_face_semantic_config_hash", lambda *_args: "c" * 64)
    monkeypatch.setattr(worker_app, "_capabilities", lambda: {
        "faiss_cpu": True, "faiss_cpu_smoke": True, "faiss_gpu": False,
        "faiss_gpu_smoke": False, "gpus": [], "disk_free": 10**9,
    })
    return TestClient(worker_app.app), worker_app


def _job_payload(key="job-key-0001"):
    return {
        "idempotency_key": key, "input_hash": "a" * 64, "count": 2,
        "dimension": 2, "engine": "faiss_cpu", "gpu_ids": [], "parameters": {},
    }


def test_worker_requires_token_and_reports_protocol(tmp_path, monkeypatch):
    client, _worker = _client(tmp_path, monkeypatch)
    assert client.get("/v1/handshake").status_code == 401
    response = client.get("/v1/handshake", headers={"Authorization": "Bearer test-token"})
    assert response.status_code == 200
    assert response.json()["protocol"].split(".")[0] == "1"


def test_scoped_face_handshake_does_not_load_other_models(tmp_path, monkeypatch):
    client, worker = _client(tmp_path, monkeypatch)
    inventory = [{"id": 0, "name": "RTX 3050"}]
    face = {"available": True, "gpu_ids": [0], "config_hash": "face-hash"}
    monkeypatch.setattr(worker, "_nvidia_smi_gpus", lambda: inventory)
    monkeypatch.setattr(worker, "_face_capabilities", lambda value: face)
    monkeypatch.setattr(
        worker,
        "_multi_gpu_capabilities",
        lambda *_args: pytest.fail("face scope must not load media models"),
    )

    response = client.get(
        "/v1/handshake?workloads=face",
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ready"] is True
    assert payload["capabilities"] == {
        "gpus": inventory,
        "face_inference": face,
        "usable_gpu_ids": [0],
    }
    assert client.get(
        "/v1/handshake?workloads=face,wd",
        headers={"Authorization": "Bearer test-token"},
    ).status_code == 400


def test_scoped_cluster_handshake_does_not_load_inference_models(tmp_path, monkeypatch):
    client, worker = _client(tmp_path, monkeypatch)
    inventory = [
        {"id": 0, "physical_id": 0, "uuid": "GPU-A", "name": "P100 A"},
        {"id": 1, "physical_id": 1, "uuid": "GPU-B", "name": "P100 B"},
    ]
    cluster = {
        "faiss_cpu": True,
        "faiss_cpu_smoke": True,
        "faiss_gpu": True,
        "faiss_gpu_smoke": True,
        "faiss_gpu_smoke_by_id": {"0": True, "1": True},
        "faiss_gpu_ids": [0, 1],
        "gpu_count": 2,
        "gpus": inventory,
        "disk_free": 10**9,
    }
    monkeypatch.setattr(worker, "_cluster_capabilities", lambda: cluster)
    monkeypatch.setattr(
        worker,
        "_face_capabilities",
        lambda *_args: pytest.fail("cluster scope must not load face models"),
    )
    monkeypatch.setattr(
        worker,
        "_multi_gpu_capabilities",
        lambda *_args: pytest.fail("cluster scope must not load media models"),
    )

    response = client.get(
        "/v1/handshake?workloads=cluster",
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ready"] is True
    assert payload["capabilities"] == cluster


def test_worker_job_is_idempotent_and_upload_is_resumable(tmp_path, monkeypatch):
    client, _worker = _client(tmp_path, monkeypatch)
    auth = {"Authorization": "Bearer test-token"}
    first = client.post("/v1/jobs", headers=auth, json=_job_payload()).json()
    second = client.post("/v1/jobs", headers=auth, json=_job_payload()).json()
    assert first["job_id"] == second["job_id"]
    content = b"numeric-embeddings-only"
    headers = {
        **auth, "X-Lease-Token": first["lease_token"], "X-Generation": str(first["generation"]),
        "X-Upload-Offset": "0", "X-Total-Size": str(len(content)),
        "X-Sha256": hashlib.sha256(content).hexdigest(),
    }
    response = client.put(
        f"/v1/jobs/{first['job_id']}/artifacts/embeddings.npy", headers=headers, content=content,
    )
    assert response.status_code == 200
    assert response.json() == {"offset": len(content), "complete": True}
    headers["X-Upload-Offset"] = "0"
    conflict = client.put(
        f"/v1/jobs/{first['job_id']}/artifacts/embeddings.npy", headers=headers, content=b"x",
    )
    assert conflict.status_code == 409


def test_worker_rejects_unlisted_artifacts(tmp_path, monkeypatch):
    client, _worker = _client(tmp_path, monkeypatch)
    auth = {"Authorization": "Bearer test-token"}
    job = client.post("/v1/jobs", headers=auth, json=_job_payload()).json()
    response = client.put(
        f"/v1/jobs/{job['job_id']}/artifacts/photo.jpg",
        headers={
            **auth, "X-Lease-Token": job["lease_token"], "X-Generation": "1",
            "X-Upload-Offset": "0", "X-Total-Size": "1",
        }, content=b"x",
    )
    assert response.status_code == 400


def test_worker_refuses_start_until_all_artifacts_are_verified(tmp_path, monkeypatch):
    client, _worker = _client(tmp_path, monkeypatch)
    auth = {"Authorization": "Bearer test-token"}
    job = client.post("/v1/jobs", headers=auth, json=_job_payload()).json()
    response = client.post(
        f"/v1/jobs/{job['job_id']}/start", headers=auth,
        json={"lease_token": job["lease_token"], "generation": job["generation"]},
    )
    assert response.status_code == 409
    assert "unverified" in response.text


def test_stale_generation_cannot_publish_result(tmp_path, monkeypatch):
    import worker_app

    monkeypatch.setattr(worker_app, "DATA_ROOT", tmp_path)
    job_id = "job-12345678"
    directory = tmp_path / job_id
    directory.mkdir()
    state = {"attempt": 1, "generation": 2, "state": "running"}
    assert worker_app._publish_result(job_id, state, 1, 1) is False


def test_registry_persists_secret_reference_not_token(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    monkeypatch.setenv("WORKER_ONE_TOKEN", "top-secret-value")
    monkeypatch.setattr(face_worker_client, "validate_endpoint", lambda value: value)
    monkeypatch.setattr(face_worker_client, "handshake", lambda *_args: {
        "protocol": "1.0", "capabilities": {"faiss_cpu_smoke": True},
    })
    worker_registry.register_node(
        tmp_path, "node-1", "https://worker.example", "WORKER_ONE_TOKEN", 10
    )
    nodes = worker_registry.list_nodes(tmp_path)
    assert nodes[0]["token_env"] == "WORKER_ONE_TOKEN"
    assert b"top-secret-value" not in (tmp_path / "worker_registry.db").read_bytes()


def test_remote_plain_http_worker_is_blocked_by_default(monkeypatch):
    from services.face_worker_client import validate_endpoint

    monkeypatch.delenv("AISMART_WORKER_ALLOW_INSECURE_LAN", raising=False)
    with pytest.raises(ValueError, match="HTTPS"):
        validate_endpoint("http://10.20.0.10:8787")
    assert validate_endpoint("http://127.0.0.1:8787") == "http://127.0.0.1:8787"


def test_worker_api_preflight_requires_real_gpu_smoke(tmp_path, monkeypatch):
    from services import face_cluster_backends as backends

    monkeypatch.setenv("AISMART_FACE_CLUSTER_TRANSPORT", "worker-api")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_BACKEND", "faiss-gpu")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_URL", "https://worker.example")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_TOKEN", "secret")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_GPU_IDS", "0")
    monkeypatch.setattr(backends, "_probe_runtime", lambda *_args: {
        "faiss_cpu": True, "faiss_gpu": False, "gpu_count": 1, "disk_free": 10**12,
    })
    with pytest.raises(RuntimeError, match="faiss-gpu backend is unavailable"):
        backends.preflight_cluster(10000, 512, tmp_path)


def test_worker_gpu_inventory_does_not_require_torch(monkeypatch):
    import worker_app

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(worker_app.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(
        stdout=(
            "0, GPU-A, Tesla P100-PCIE-16GB, 6.0, 16384\n"
            "1, GPU-B, RTX 3050, 8.6, 8192\n"
        )
    ))
    assert worker_app._nvidia_smi_gpus() == [
        {
            "id": 0, "physical_id": 0, "uuid": "GPU-A",
            "name": "Tesla P100-PCIE-16GB", "compute_capability": "6.0",
            "total_memory": 16384 * 1024 * 1024,
        },
        {
            "id": 1, "physical_id": 1, "uuid": "GPU-B",
            "name": "RTX 3050", "compute_capability": "8.6",
            "total_memory": 8192 * 1024 * 1024,
        },
    ]


def test_worker_gpu_inventory_maps_visible_physical_gpu_to_logical_zero(monkeypatch):
    import worker_app

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(worker_app.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(
        stdout=(
            "0, GPU-A, Tesla P100 A, 6.0, 16384\n"
            "1, GPU-B, Tesla P100 B, 6.0, 16384\n"
        )
    ))
    assert worker_app._nvidia_smi_gpus() == [{
        "id": 0,
        "physical_id": 1,
        "uuid": "GPU-B",
        "name": "Tesla P100 B",
        "compute_capability": "6.0",
        "total_memory": 16384 * 1024 * 1024,
    }]


def test_worker_face_endpoint_authenticates_hashes_and_gpu(tmp_path, monkeypatch):
    client, worker = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(worker, "_nvidia_smi_gpus", lambda: [
        {"id": 0, "name": "Tesla P100", "compute_capability": "6.0", "total_memory": 1},
        {"id": 1, "name": "Tesla P100", "compute_capability": "6.0", "total_memory": 1},
    ])
    monkeypatch.setenv("AISMART_WORKER_FACE_GPU_IDS", "0,1")
    monkeypatch.setattr(worker, "_infer_face_payload", lambda payload, gpu_id: {
        "success": True, "face_count": 0, "faces": [], "payload_size": len(payload),
    })
    payload = b"synthetic-image-payload"
    digest = hashlib.sha256(payload).hexdigest()
    config_hash = worker._face_semantic_config_hash(None)
    idempotency = hashlib.sha256((digest + config_hash).encode("ascii")).hexdigest()
    response = client.post("/v2/face/infer", headers={
        "Authorization": "Bearer test-token",
        "Content-Type": "image/jpeg",
        "X-Content-Sha256": digest,
        "X-Face-Config-Sha256": config_hash,
        "X-Gpu-Id": "1",
        "X-Idempotency-Key": idempotency,
    }, content=payload)
    assert response.status_code == 200
    assert response.json()["gpu_id"] == 1
    assert response.json()["input_hash"] == digest


def test_worker_face_endpoint_rejects_bad_hash_before_inference(tmp_path, monkeypatch):
    client, worker = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(worker, "_nvidia_smi_gpus", lambda: [
        {"id": 0, "name": "Tesla P100", "compute_capability": "6.0", "total_memory": 1},
    ])
    monkeypatch.setenv("AISMART_WORKER_FACE_GPU_IDS", "0")
    called = []
    monkeypatch.setattr(worker, "_infer_face_payload", lambda *_args: called.append(True))
    response = client.post("/v2/face/infer", headers={
        "Authorization": "Bearer test-token",
        "Content-Type": "image/jpeg",
        "X-Content-Sha256": "0" * 64,
        "X-Face-Config-Sha256": worker._face_semantic_config_hash(None),
        "X-Gpu-Id": "0",
        "X-Idempotency-Key": "0" * 64,
    }, content=b"synthetic")
    assert response.status_code == 422
    assert called == []


def test_worker_auto_selects_every_visible_face_gpu(monkeypatch):
    import worker_app

    monkeypatch.setenv("AISMART_WORKER_FACE_GPU_IDS", "auto")
    inventory = [
        {"id": 0},
        {"id": 2},
        {"id": 5},
    ]
    assert worker_app._configured_face_gpu_ids(inventory) == [0, 2, 5]


def test_gpu_only_readiness_requires_real_gpu_workloads(tmp_path, monkeypatch):
    client, worker = _client(tmp_path, monkeypatch)
    monkeypatch.setenv("AISMART_WORKER_ROLE", "gpu-only")
    monkeypatch.setattr(worker, "_capabilities", lambda: {
        "faiss_gpu_smoke": False,
        "faiss_gpu_smoke_by_id": {},
        "face_inference": {"available": False, "gpu_ids": []},
    })
    assert client.get("/ready").status_code == 503

    monkeypatch.setattr(worker, "_capabilities", lambda: {
        "faiss_gpu_smoke": True,
        "faiss_gpu_smoke_by_id": {"0": True, "2": True},
        "face_inference": {"available": True, "gpu_ids": [0, 2]},
    })
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["usable_gpu_ids"] == [0, 2]


def test_gpu_only_worker_rejects_cpu_jobs_and_resolves_auto_gpus(tmp_path, monkeypatch):
    client, worker = _client(tmp_path, monkeypatch)
    monkeypatch.setenv("AISMART_WORKER_ROLE", "gpu-only")
    monkeypatch.setattr(worker, "_capabilities", lambda: {
        "faiss_gpu_smoke": True,
        "faiss_gpu_smoke_by_id": {"0": True, "2": True},
        "face_inference": {"available": True, "gpu_ids": [0, 2]},
        "gpus": [{"id": 0}, {"id": 2}],
        "disk_free": 10**9,
    })
    auth = {"Authorization": "Bearer test-token"}
    rejected = client.post("/v1/jobs", headers=auth, json=_job_payload())
    assert rejected.status_code == 400
    payload = _job_payload("gpu-job-0001")
    payload.update({"engine": "faiss_gpu", "gpu_ids": []})
    accepted = client.post("/v1/jobs", headers=auth, json=payload)
    assert accepted.status_code == 200
    assert accepted.json()["request"]["gpu_ids"] == [0, 2]
