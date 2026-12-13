# PURPOSE: Prove signed Gallery model packs fail closed before any local import.
# WHEN: Model pack creation, verification, or offline import behavior changes.
# MAINTAIN: Use synthetic local bytes and generated Ed25519 keys only.
# DO NOT: Download weights, contact networks, or inspect media.
import hashlib
from pathlib import Path

import pytest


def _entry(model, source, payload=b"model", **overrides):
    value = {
        "path": f"{model}/model.bin",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "model": model,
        "version": "test-version",
        "license": "Apache-2.0",
        "source": source,
        "allowed_use": "commercial",
        "redistributable": True,
        "config_hashes": {"runtime": "a" * 64},
        "source_verified_at": "2026-07-18",
        "status": "verified",
    }
    value.update(overrides)
    return value


def _key_pair():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return private, public


def _create_pack(tmp_path, entries):
    from services.model_pack import build_model_pack

    models = tmp_path / "models"
    models.mkdir()
    for entry in entries:
        target = models / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"model")
    private, public = _key_pair()
    pack = tmp_path / "pack"
    build_model_pack(models, entries, pack, "b" * 64, private)
    return pack, public


def test_signed_model_pack_rejects_tampered_manifest(tmp_path):
    from services.model_pack import ModelPackError, verify_model_pack

    entry = _entry("wd-eva02-large-tagger-v3", "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3")
    pack, public = _create_pack(tmp_path, [entry])
    (pack / "manifest.json").write_bytes(b"{}")
    with pytest.raises(ModelPackError, match="signature"):
        verify_model_pack(pack, public)


def test_model_pack_blocks_unknown_and_buffalo_artifacts(tmp_path):
    from services.model_pack import ModelPackError, build_model_pack

    private, _ = _key_pair()
    models = tmp_path / "models"
    models.mkdir()
    with pytest.raises(ModelPackError, match="audited"):
        build_model_pack(models, [_entry("unknown", "https://example.invalid")], tmp_path / "unknown", "b" * 64, private)
    buffalo = _entry(
        "buffalo_l", "https://github.com/deepinsight/insightface", payload=b"model",
        license="LicenseRef-InsightFace-Research-Only", allowed_use="research-only",
        redistributable=False, status="restricted",
    )
    with pytest.raises(ModelPackError, match="redistributable"):
        build_model_pack(models, [buffalo], tmp_path / "buffalo", "b" * 64, private)


def test_ram_notice_and_places_provenance_must_be_packaged(tmp_path):
    from services.model_pack import ModelPackError, build_model_pack

    private, _ = _key_pair()
    models = tmp_path / "models"
    models.mkdir()
    ram = _entry("ram-plus", "https://huggingface.co/xinyu1205/recognize-anything-plus-model", notice_path="LICENSES/RAM-NOTICE")
    with pytest.raises(ModelPackError, match="NOTICE"):
        build_model_pack(models, [ram], tmp_path / "ram", "b" * 64, private)

    places = _entry(
        "rope-vit-places365",
        "https://huggingface.co/birder-project/rope_vit_reg4_b14_capi-places365/tree/a2a400a2c583f108a5fa266db3e15e28bfc5b980",
    )
    with pytest.raises(ModelPackError, match="source PT"):
        build_model_pack(models, [places], tmp_path / "places", "b" * 64, private)


def test_model_pack_rejects_escape_and_symlink_artifacts(tmp_path, monkeypatch):
    import services.model_manifest as model_manifest
    from services.model_pack import ModelPackError, build_model_pack

    private, _ = _key_pair()
    models = tmp_path / "models"
    models.mkdir()
    escape = _entry("wd-eva02-large-tagger-v3", "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3", path="../escape.bin")
    with pytest.raises(ModelPackError, match="contained"):
        build_model_pack(models, [escape], tmp_path / "escape", "b" * 64, private)

    target = models / "wd-eva02-large-tagger-v3" / "model.bin"
    target.parent.mkdir()
    target.write_bytes(b"model")
    entry = _entry("wd-eva02-large-tagger-v3", "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3")
    original_path_is_link = model_manifest._path_is_link

    def report_model_symlink(path):
        return path == target or original_path_is_link(path)

    monkeypatch.setattr(model_manifest, "_path_is_link", report_model_symlink)
    with pytest.raises(ModelPackError, match="symlink"):
        build_model_pack(models, [entry], tmp_path / "symlink", "b" * 64, private)


def test_verified_model_pack_installs_once_and_refuses_mismatch(tmp_path):
    from services.model_pack import ModelPackError, install_model_pack

    entry = _entry("wd-eva02-large-tagger-v3", "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3")
    pack, public = _create_pack(tmp_path, [entry])
    destination = tmp_path / "installed"
    assert install_model_pack(pack, destination, public)[0]["reused"] is False
    assert install_model_pack(pack, destination, public)[0]["reused"] is True
    (destination / entry["path"]).write_bytes(b"different")
    with pytest.raises(ModelPackError, match="mismatch"):
        install_model_pack(pack, destination, public)


def test_model_pack_install_checks_the_raw_root_before_resolve(tmp_path, monkeypatch):
    import services.model_pack as model_pack

    entry = _entry("wd-eva02-large-tagger-v3", "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3")
    pack, public = _create_pack(tmp_path, [entry])
    observed = []

    def reject_raw_root(path):
        observed.append(path)
        raise model_pack.ModelPackError("symlink root")

    monkeypatch.setattr(model_pack, "_reject_path_links", reject_raw_root, raising=False)
    with pytest.raises(model_pack.ModelPackError, match="symlink root"):
        model_pack.install_model_pack(pack, tmp_path / "installed", public)
    assert observed == [pack]


def test_model_pack_rejects_a_linked_artifacts_root_before_resolve(tmp_path, monkeypatch):
    import services.model_pack as model_pack
    from services.model_manifest import ModelImportError

    entry = _entry("wd-eva02-large-tagger-v3", "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3")
    source_root = tmp_path / "models"
    target = source_root / entry["path"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"model")
    private, _ = _key_pair()
    original_reject = model_pack._reject_path_links

    def reject_artifacts_root(path):
        if Path(path).name == "artifacts":
            raise ModelImportError("model path contains a symlink")
        return original_reject(path)

    monkeypatch.setattr(model_pack, "_reject_path_links", reject_artifacts_root, raising=False)
    with pytest.raises(model_pack.ModelPackError, match="symlink"):
        model_pack.build_model_pack(source_root, [entry], tmp_path / "pack", "b" * 64, private)
