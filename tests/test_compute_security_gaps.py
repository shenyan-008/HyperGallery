# PURPOSE: Reproduce CSR enrollment and model-import security gaps before fixing them.
# WHEN: Tightening Gallery compute pairing and offline model package handling.
# MAINTAIN: Use generated keys and tiny temporary files only.
# DO NOT: Contact Workers, inspect media, or install software.
import hashlib

import pytest


def _csr(node_id, san=None):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    builder = x509.CertificateSigningRequestBuilder().subject_name(
        x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, node_id)])
    )
    if san:
        builder = builder.add_extension(x509.SubjectAlternativeName([x509.DNSName(san)]), critical=False)
    return builder.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM).decode("ascii")


def test_enrollment_rejects_missing_san_before_consuming_pair_code(tmp_path):
    from services.compute_pairing import ComputeAuthority, PairingError

    authority = ComputeAuthority(tmp_path, "gallery@sha256:" + "a" * 64)
    pairing = authority.create_pairing("https://controller.example", now=100)
    with pytest.raises(PairingError, match="SAN"):
        authority.enroll(pairing, "node-one", _csr("node-one"), endpoint="https://worker.example", now=101)

    enrolled = authority.enroll(pairing, "node-one", _csr("node-one", "worker.example"), endpoint="https://worker.example", now=101)
    assert enrolled["node_id"] == "node-one"


def test_model_import_rejects_path_escape_and_never_uses_read_bytes(tmp_path, monkeypatch):
    from services.model_manifest import ModelImportError, import_model

    source = tmp_path / "model.bin"
    source.write_bytes(b"verified")
    entry = {
        "path": "../escape.bin", "sha256": hashlib.sha256(b"verified").hexdigest(),
        "model": "wd-eva02-large-tagger-v3", "version": "v3", "license": "Apache-2.0",
        "source": "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3",
        "allowed_use": "commercial", "redistributable": True, "config_hashes": {"runtime": "a" * 64},
        "source_verified_at": "2026-07-18", "status": "verified",
    }
    monkeypatch.setattr(type(source), "read_bytes", lambda *_args: (_ for _ in ()).throw(AssertionError("must stream")))
    with pytest.raises(ModelImportError, match="path"):
        import_model(source, tmp_path / "models", entry)
    assert not (tmp_path / "escape.bin").exists()
