# PURPOSE: Verify TLS registry recovery fails closed without inspecting Workers or media.
# WHEN: Changing credential journals, TLS identity contracts, or registry synchronization.
# MAINTAIN: Exercise temporary state only and keep all Worker requests mocked.
# DO NOT: Contact a network endpoint, start Docker, or persist real credentials.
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


def _scope_payload(node_id, release, image):
    return {
        "protocol": "1.2", "worker_id": node_id, "worker_role": "gpu-only",
        "ready": True, "release": release, "image_digest": image,
        "model_version": "models-2026.07", "running_jobs": 0,
        "capabilities": {
            "face_inference": {"available": True, "gpu_ids": [0]},
            "gpu_workloads": {"available": True, "workloads": {
                name: {"gpu_ids": [0]} for name in ("wd", "ram", "search", "scene")
            }},
            "faiss_gpu_ids": [0], "faiss_gpu_smoke": True,
        },
    }


def test_recovery_removes_orphan_pending_credentials(tmp_path, monkeypatch):
    authority, _image = _authority(tmp_path, monkeypatch)
    orphan = tmp_path / "secrets" / ".node.crt.transaction.pending"
    orphan.write_bytes(b"temporary-secret")
    package = authority.create_pairing("https://controller.example", now=100)
    worker = {"node_id": "node-clean", "endpoint": "https://clean.example", "csr_pem": _csr("node-clean", "clean.example")}
    authority.enroll_many(package, [worker], now=101)
    assert not orphan.exists()


def test_registry_excludes_identity_or_image_drift_and_uses_safe_error(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    authority, image = _authority(tmp_path, monkeypatch)
    package = authority.create_pairing("https://controller.example", now=100)
    authority.enroll(package, "node-drift", _csr("node-drift", "drift.example"), "https://drift.example", now=101)
    good = {scope: _scope_payload("node-drift", authority.release, image) for scope in authority.SCOPES}
    authority.enable_node("node-drift", handshake=lambda _node: {"scopes": good})
    bad = _scope_payload("node-drift", authority.release, "gallery-worker@sha256:" + "3" * 64)
    monkeypatch.setattr(face_worker_client, "handshake", lambda *args, **kwargs: bad)
    with pytest.raises(RuntimeError, match="no healthy"):
        worker_registry.healthy_nodes(authority.registry_dir, "faiss-gpu", workloads=("faiss",))
    assert worker_registry.list_nodes(authority.registry_dir)[0]["last_error"] == "worker_contract_mismatch"


def test_authority_startup_reconciles_an_enabled_node_back_to_registry(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry
    from services.compute_pairing import ComputeAuthority

    authority, image = _authority(tmp_path, monkeypatch)
    package = authority.create_pairing("https://controller.example", now=100)
    authority.enroll(package, "node-reconcile", _csr("node-reconcile", "reconcile.example"), "https://reconcile.example", now=101)
    good = {scope: _scope_payload("node-reconcile", authority.release, image) for scope in authority.SCOPES}
    authority.enable_node("node-reconcile", handshake=lambda _node: {"scopes": good})
    worker_registry.disable_tls_node(authority.registry_dir, "node-reconcile")
    recovered = ComputeAuthority(tmp_path, release=authority.release)
    monkeypatch.setattr(face_worker_client, "handshake", lambda *args, **kwargs: _scope_payload("node-reconcile", recovered.release, image))
    assert worker_registry.healthy_nodes(recovered.registry_dir, "faiss-gpu", workloads=("faiss",))[0]["node_id"] == "node-reconcile"


def test_cluster_handshake_maps_to_faiss_and_rejects_generic_gpu_ids(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    token, ca = tmp_path / "worker.token", tmp_path / "controller-ca.crt"
    token.write_text("token\n", encoding="utf-8")
    ca.write_text("certificate", encoding="utf-8")
    image, release = "gallery-worker@sha256:" + "1" * 64, "gallery-app@sha256:" + "2" * 64
    expected = {"release": release, "image_digest": image, "model_version": "models-2026.07", "scopes": ["faiss"]}
    worker_registry.upsert_tls_node(tmp_path, "node-cluster", "https://cluster.example", f"file:{token}", str(ca), expected)
    seen = {}
    faiss_response = _scope_payload("node-cluster", release, image)
    faiss_response["capabilities"] = {"faiss_gpu_ids": [0], "faiss_gpu_smoke": True}
    monkeypatch.setattr(face_worker_client, "handshake", lambda _endpoint, _token, workloads=None, ca_ref=None: seen.update(workloads=workloads) or faiss_response)
    assert worker_registry.healthy_nodes(tmp_path, "faiss-gpu", workloads=("cluster",))[0]["node_id"] == "node-cluster"
    assert seen["workloads"] == ("cluster",)
    generic = _scope_payload("node-cluster", release, image)
    generic["capabilities"] = {"usable_gpu_ids": [0], "faiss_gpu_smoke": True}
    monkeypatch.setattr(face_worker_client, "handshake", lambda *args, **kwargs: generic)
    with pytest.raises(RuntimeError, match="no healthy"):
        worker_registry.healthy_nodes(tmp_path, "faiss-gpu", workloads=("cluster",))
    assert worker_registry.list_nodes(tmp_path)[0]["last_error"] == "worker_contract_mismatch"


def test_disable_failure_persists_fail_closed_intent_for_startup_recovery(tmp_path, monkeypatch):
    from services import worker_registry
    from services.compute_pairing import ComputeAuthority, PairingError

    authority, image = _authority(tmp_path, monkeypatch)
    package = authority.create_pairing("https://controller.example", now=100)
    authority.enroll(package, "node-disable", _csr("node-disable", "disable.example"), "https://disable.example", now=101)
    good = {scope: _scope_payload("node-disable", authority.release, image) for scope in authority.SCOPES}
    authority.enable_node("node-disable", handshake=lambda _node: {"scopes": good})
    original = worker_registry.disable_tls_node
    monkeypatch.setattr(worker_registry, "disable_tls_node", lambda *_args: (_ for _ in ()).throw(RuntimeError("db failure")))
    with pytest.raises(PairingError, match="disable"):
        authority.disable_node("node-disable")
    assert authority._node("node-disable")["enabled"] is False
    monkeypatch.setattr(worker_registry, "disable_tls_node", original)
    ComputeAuthority(tmp_path, release=authority.release)
    assert worker_registry.list_nodes(authority.registry_dir)[0]["enabled"] is False


def test_registry_activation_failure_disables_controller_and_scheduler(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry
    from services.compute_pairing import PairingError

    authority, image = _authority(tmp_path, monkeypatch)
    package = authority.create_pairing("https://controller.example", now=100)
    authority.enroll(package, "node-activate", _csr("node-activate", "activate.example"), "https://activate.example", now=101)
    good = {scope: _scope_payload("node-activate", authority.release, image) for scope in authority.SCOPES}
    monkeypatch.setattr(worker_registry, "enable_tls_node", lambda *_args: (_ for _ in ()).throw(RuntimeError("registry failure")))
    with pytest.raises(PairingError, match="activation"):
        authority.enable_node("node-activate", handshake=lambda _node: {"scopes": good})
    assert authority._node("node-activate")["enabled"] is False
    monkeypatch.setattr(face_worker_client, "handshake", lambda *args, **kwargs: _scope_payload("node-activate", authority.release, image))
    with pytest.raises(RuntimeError, match="no healthy"):
        worker_registry.healthy_nodes(authority.registry_dir, "faiss-gpu", workloads=("cluster",))


def test_windows_acl_failure_rejects_new_ca_without_leaving_a_private_key(tmp_path, monkeypatch):
    from services import compute_pairing

    monkeypatch.setenv("USERNAME", "GalleryTest")
    monkeypatch.setattr(compute_pairing.subprocess, "run", lambda *args, **kwargs: type("Result", (), {"returncode": 1})())
    with pytest.raises(compute_pairing.PairingError, match="ACL"):
        compute_pairing.ComputeAuthority(tmp_path, release="gallery-app@sha256:" + "2" * 64)
    assert not (tmp_path / "secrets" / "controller-ca.key").exists()
    assert not list((tmp_path / "secrets").glob("*.pending"))
