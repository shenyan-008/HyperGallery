# PURPOSE: Exercise Controller-side TLS enrollment and registry boundaries without contacting Workers.
# WHEN: Changing compute pairing, scoped handshakes, or TLS worker scheduling.
# MAINTAIN: Use generated CSRs and temporary credential files only.
# DO NOT: Start Docker, contact a network endpoint, or inspect media.
from __future__ import annotations

import ipaddress

import pytest


def _csr(node_id: str, host: str) -> str:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    try:
        san = x509.IPAddress(ipaddress.ip_address(host))
    except ValueError:
        san = x509.DNSName(host)
    request = x509.CertificateSigningRequestBuilder().subject_name(
        x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, node_id)])
    ).add_extension(x509.SubjectAlternativeName([san]), critical=False).sign(key, hashes.SHA256())
    return request.public_bytes(serialization.Encoding.PEM).decode("ascii")


def _authority(tmp_path, monkeypatch):
    from services.compute_pairing import ComputeAuthority

    image = "gallery-worker@sha256:" + "1" * 64
    monkeypatch.setenv("AISMART_GALLERY_WORKER_IMAGE_ID", image)
    return ComputeAuthority(tmp_path, release="gallery-app@sha256:" + "2" * 64), image


def _scope_payload(node_id, release, image, *, ready=True):
    return {
        "protocol": "1.2", "worker_id": node_id, "worker_role": "gpu-only",
        "ready": ready, "release": release, "image_digest": image,
        "model_version": "models-2026.07", "running_jobs": 0,
        "capabilities": {
            "face_inference": {"available": True, "gpu_ids": [0]},
            "gpu_workloads": {"available": True, "workloads": {
                name: {"gpu_ids": [0]} for name in ("wd", "ram", "search", "scene")
            }},
            "faiss_gpu_ids": [0], "faiss_gpu_smoke": True,
        },
    }


def test_enroll_many_is_atomic_and_single_use(tmp_path, monkeypatch):
    authority, _image = _authority(tmp_path, monkeypatch)
    package = authority.create_pairing("https://controller.example", now=100)
    workers = [
        {"node_id": "node-gpu0", "endpoint": "https://worker0.example", "csr_pem": _csr("node-gpu0", "worker0.example")},
        {"node_id": "node-gpu1", "endpoint": "https://worker1.example", "csr_pem": _csr("node-gpu1", "worker1.example")},
    ]
    enrolled = authority.enroll_many(package, workers, now=101)
    assert [item["node_id"] for item in enrolled] == ["node-gpu0", "node-gpu1"]
    assert [item["node_id"] for item in authority.list_nodes()] == ["node-gpu0", "node-gpu1"]
    with pytest.raises(Exception, match="used"):
        authority.enroll_many(package, workers, now=102)

    retriable = authority.create_pairing("https://controller.example", now=200)
    failed = [workers[0], {"node_id": "broken", "endpoint": "https://bad.example", "csr_pem": _csr("other", "bad.example")}]
    with pytest.raises(Exception):
        authority.enroll_many(retriable, failed, now=201)
    assert authority.enroll_many(retriable, [
        {"node_id": "node-gpu2", "endpoint": "https://worker2.example", "csr_pem": _csr("node-gpu2", "worker2.example")}
    ], now=202)[0]["node_id"] == "node-gpu2"


def test_enroll_many_removes_credentials_after_mid_write_failure(tmp_path, monkeypatch):
    authority, _image = _authority(tmp_path, monkeypatch)
    package = authority.create_pairing("https://controller.example", now=100)
    original = authority._write_credential
    calls = []

    def fail_second(*args):
        calls.append(args[0])
        if len(calls) == 2:
            raise OSError("simulated credential failure")
        return original(*args)

    monkeypatch.setattr(authority, "_write_credential", fail_second)
    workers = [{"node_id": "node-fail", "endpoint": "https://fail.example", "csr_pem": _csr("node-fail", "fail.example")}]
    with pytest.raises(OSError):
        authority.enroll_many(package, workers, now=101)
    assert authority.list_nodes() == []
    assert not (tmp_path / "secrets" / "node-fail.crt").exists()
    assert not (tmp_path / "secrets" / "node-fail.token").exists()
    monkeypatch.setattr(authority, "_write_credential", original)
    assert authority.enroll_many(package, workers, now=102)[0]["node_id"] == "node-fail"


def test_duplicate_enrollment_never_removes_existing_credential_bytes(tmp_path, monkeypatch):
    authority, _image = _authority(tmp_path, monkeypatch)
    first = authority.create_pairing("https://controller.example", now=100)
    worker = {"node_id": "node-keep", "endpoint": "https://keep.example", "csr_pem": _csr("node-keep", "keep.example")}
    authority.enroll_many(first, [worker], now=101)
    cert_path = tmp_path / "secrets" / "node-keep.crt"
    token_path = tmp_path / "secrets" / "node-keep.token"
    original = (cert_path.read_bytes(), token_path.read_bytes())
    second = authority.create_pairing("https://controller.example", now=102)
    with pytest.raises(Exception, match="already exist"):
        authority.enroll_many(second, [worker], now=103)
    assert (cert_path.read_bytes(), token_path.read_bytes()) == original


def test_enrollment_total_limit_is_64_and_does_not_consume_rejected_code(tmp_path, monkeypatch):
    authority, _image = _authority(tmp_path, monkeypatch)
    package = authority.create_pairing("https://controller.example", now=100)
    workers = [
        {"node_id": f"node-{index}", "endpoint": f"https://worker{index}.example", "csr_pem": _csr(f"node-{index}", f"worker{index}.example")}
        for index in range(64)
    ]
    authority.enroll_many(package, workers, now=101)
    overflow = authority.create_pairing("https://controller.example", now=102)
    extra = {"node_id": "node-overflow", "endpoint": "https://overflow.example", "csr_pem": _csr("node-overflow", "overflow.example")}
    with pytest.raises(Exception, match="64"):
        authority.enroll_many(overflow, [extra], now=103)
    assert authority._connect().execute("SELECT used FROM compute_pairings ORDER BY created_at DESC LIMIT 1").fetchone()[0] == 0


def test_scoped_handshake_rejects_one_unready_scope_and_bad_metadata(tmp_path, monkeypatch):
    authority, image = _authority(tmp_path, monkeypatch)
    package = authority.create_pairing("https://controller.example", now=100)
    authority.enroll(package, "node-one", _csr("node-one", "worker.example"), "https://worker.example", now=101)
    good = {scope: _scope_payload("node-one", authority.release, image) for scope in authority.SCOPES}
    authority.enable_node("node-one", handshake=lambda _node: {"scopes": good})
    authority.disable_node("node-one")
    bad = {scope: dict(value) for scope, value in good.items()}
    bad["ram"]["ready"] = False
    with pytest.raises(Exception, match="ready"):
        authority.enable_node("node-one", handshake=lambda _node: {"scopes": bad})
    for field, value in (("worker_id", "other-node"), ("release", "other-release"), ("image_digest", "gallery-worker@sha256:" + "0" * 64)):
        bad = {scope: dict(item) for scope, item in good.items()}
        bad["wd"][field] = value
        with pytest.raises(Exception):
            authority.enable_node("node-one", handshake=lambda _node, values=bad: {"scopes": values})


def test_tls_registry_threads_ca_and_disabled_nodes_are_not_scheduled(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    token = tmp_path / "worker.token"
    ca = tmp_path / "controller-ca.crt"
    token.write_text("secret-token\n", encoding="utf-8")
    ca.write_text("certificate", encoding="utf-8")
    image = "gallery-worker@sha256:" + "1" * 64
    release = "gallery-app@sha256:" + "2" * 64
    expected = {"release": release, "image_digest": image, "model_version": "models-2026.07", "scopes": ["faiss"]}
    worker_registry.upsert_tls_node(tmp_path, "node-one", "https://worker.example", f"file:{token}", str(ca), expected, 0)
    seen = {}
    monkeypatch.setattr(face_worker_client, "handshake", lambda endpoint, token, workloads=None, ca_ref=None: seen.update(ca_ref=ca_ref) or {
        "protocol": "1.2", "worker_id": "node-one", "worker_role": "gpu-only", "ready": True,
        "release": release, "image_digest": image, "model_version": "models-2026.07", "running_jobs": 0,
        "capabilities": {"faiss_gpu_ids": [0], "faiss_gpu_smoke": True},
    })
    assert worker_registry.healthy_nodes(tmp_path, "faiss-gpu")[0]["ca_ref"] == str(ca)
    assert seen["ca_ref"] == str(ca)
    worker_registry.disable_tls_node(tmp_path, "node-one")
    with pytest.raises(RuntimeError, match="no healthy"):
        worker_registry.healthy_nodes(tmp_path, "faiss-gpu")


def test_remote_http_is_rejected_even_when_legacy_override_is_set(monkeypatch):
    from services.face_worker_client import validate_endpoint

    monkeypatch.setenv("AISMART_WORKER_ALLOW_INSECURE_LAN", "1")
    with pytest.raises(ValueError, match="HTTPS"):
        validate_endpoint("http://10.20.0.9:8787")


def test_enroll_api_accepts_a_worker_list(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes import compute

    authority, _image = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(compute, "_authority", lambda: authority)
    pair = authority.create_pairing("https://controller.example")
    app = FastAPI()
    app.include_router(compute.compute_router)
    result = TestClient(app).post("/api/compute/enroll", json={"pairing": pair, "workers": [{
        "node_id": "node-api", "endpoint": "https://api-worker.example", "csr_pem": _csr("node-api", "api-worker.example"),
    }]}).json()
    assert [item["node_id"] for item in result["workers"]] == ["node-api"]
