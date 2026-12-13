# PURPOSE: Verify Gallery model manifests fail closed against the audited redistribution policy.
# WHEN: Model package metadata or offline import behavior changes.
# MAINTAIN: Use synthetic bytes and official-source metadata only.
# DO NOT: Download weights or inspect user media.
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


def test_unknown_and_self_declared_license_entries_fail_closed():
    from services.model_manifest import ModelImportError, validate_manifest_entry

    with pytest.raises(ModelImportError, match="not audited"):
        validate_manifest_entry(_entry("unknown-model", "https://example.invalid/model"))
    with pytest.raises(ModelImportError, match="policy"):
        validate_manifest_entry(_entry(
            "wd-eva02-large-tagger-v3",
            "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3",
            license="MIT",
        ))


def test_ram_notice_and_places_export_provenance_are_required():
    from services.model_manifest import ModelImportError, validate_manifest_entry

    ram = _entry(
        "ram-plus",
        "https://huggingface.co/xinyu1205/recognize-anything-plus-model",
    )
    with pytest.raises(ModelImportError, match="NOTICE"):
        validate_manifest_entry(ram)
    validate_manifest_entry(dict(ram, notice_path="licenses/RAM-NOTICE"))

    places = _entry(
        "rope-vit-places365",
        "https://huggingface.co/birder-project/rope_vit_reg4_b14_capi-places365/tree/a2a400a2c583f108a5fa266db3e15e28bfc5b980",
    )
    with pytest.raises(ModelImportError, match="source PT"):
        validate_manifest_entry(places)
    validate_manifest_entry(dict(
        places,
        source_pt_sha256="b" * 64,
        export_tool="gallery-places365-onnx-export",
        export_tool_version="1.0.0",
    ))


def test_buffalo_is_user_import_only_and_public_package_is_blocked(tmp_path):
    from services.model_manifest import ModelImportError, import_model, import_user_model

    source = tmp_path / "buffalo.bin"
    source.write_bytes(b"buffalo")
    entry = _entry(
        "buffalo_l",
        "https://github.com/deepinsight/insightface",
        payload=b"buffalo",
        license="LicenseRef-InsightFace-Research-Only",
        allowed_use="research-only",
        redistributable=False,
        status="restricted",
    )
    with pytest.raises(ModelImportError, match="user-import-only"):
        import_model(source, tmp_path / "public-pack", entry)
    result = import_user_model(source, tmp_path / "user-models", entry)
    assert result["reused"] is False
    assert import_user_model(source, tmp_path / "user-models", entry)["reused"] is True


def test_config_hashes_and_verified_source_are_bound_to_policy():
    from services.model_manifest import ModelImportError, validate_manifest_entry

    entry = _entry(
        "siglip2-so400m-patch16-384",
        "https://huggingface.co/google/siglip2-so400m-patch16-384",
    )
    with pytest.raises(ModelImportError, match="config hash"):
        validate_manifest_entry(dict(entry, config_hashes={"runtime": "short"}))
    with pytest.raises(ModelImportError, match="source"):
        validate_manifest_entry(dict(entry, source="https://example.invalid/siglip"))


def test_user_import_rejects_symlink_sources_and_destination_roots(tmp_path, monkeypatch):
    import services.model_manifest as model_manifest
    from services.model_manifest import ModelImportError, import_user_model

    source = tmp_path / "buffalo.bin"
    source.write_bytes(b"buffalo")
    entry = _entry(
        "buffalo_l",
        "https://github.com/deepinsight/insightface",
        payload=b"buffalo",
        license="LicenseRef-InsightFace-Research-Only",
        allowed_use="research-only",
        redistributable=False,
        status="restricted",
    )
    def report_link(path):
        return Path(path) in {source, tmp_path / "linked-root"}

    monkeypatch.setattr(model_manifest, "_path_is_link", report_link, raising=False)
    with pytest.raises(ModelImportError, match="symlink"):
        import_user_model(source, tmp_path / "models", entry)

    with pytest.raises(ModelImportError, match="symlink"):
        import_user_model(source, tmp_path / "linked-root", entry)


def test_user_import_rejects_a_source_changed_while_copying(tmp_path, monkeypatch):
    import services.model_manifest as model_manifest
    from services.model_manifest import ModelImportError, import_user_model

    source = tmp_path / "buffalo.bin"
    source.write_bytes(b"buffalo")
    entry = _entry(
        "buffalo_l",
        "https://github.com/deepinsight/insightface",
        payload=b"buffalo",
        license="LicenseRef-InsightFace-Research-Only",
        allowed_use="research-only",
        redistributable=False,
        status="restricted",
    )
    original_fstat = model_manifest.os.fstat
    source_inode = source.stat().st_ino
    source_checks = 0

    def mutate_before_final_source_check(descriptor):
        nonlocal source_checks
        information = original_fstat(descriptor)
        if information.st_ino == source_inode:
            source_checks += 1
            if source_checks == 2:
                source.write_bytes(b"changed")
                return original_fstat(descriptor)
        return information

    monkeypatch.setattr(model_manifest.os, "fstat", mutate_before_final_source_check)
    with pytest.raises(ModelImportError, match="changed"):
        import_user_model(source, tmp_path / "models", entry)


def test_user_import_never_deletes_another_process_pending_file(tmp_path):
    from services.model_manifest import import_user_model

    source = tmp_path / "buffalo.bin"
    source.write_bytes(b"buffalo")
    entry = _entry(
        "buffalo_l",
        "https://github.com/deepinsight/insightface",
        payload=b"buffalo",
        license="LicenseRef-InsightFace-Research-Only",
        allowed_use="research-only",
        redistributable=False,
        status="restricted",
    )
    pending = tmp_path / "models" / entry["path"]
    pending.parent.mkdir(parents=True)
    other_process_pending = pending.with_name(pending.name + ".pending")
    other_process_pending.write_bytes(b"other process")

    result = import_user_model(source, tmp_path / "models", entry)
    assert result["reused"] is False
    assert other_process_pending.read_bytes() == b"other process"
