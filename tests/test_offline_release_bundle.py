# PURPOSE: Prove the Gallery offline release binds exact images, installers, models, and signed evidence.
# WHEN: Offline release assembly, manifest signing, or artifact policy changes.
# MAINTAIN: Use synthetic local bytes and generated Ed25519 keys only.
# DO NOT: Build images, contact networks, package restricted models, or inspect media.
import hashlib
import json
import os
import stat

import pytest


APP_REF = "registry.example/gallery/app@sha256:" + "a" * 64
WORKER_REF = "registry.example/gallery/worker@sha256:" + "b" * 64
CONFIG_HASH = "c" * 64


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _key_pair():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return private, public


def _release_inputs(tmp_path):
    build = tmp_path / "build"
    installers = tmp_path / "installers"
    templates = tmp_path / "templates"
    build.mkdir()
    installers.mkdir()
    templates.mkdir()
    artifacts = {
        build / "app.oci.tar": b"app image",
        build / "worker.oci.tar": b"worker image",
        build / "gallery-app.sbom.spdx.json": b'{"name":"app"}',
        build / "gallery-worker.sbom.spdx.json": b'{"name":"worker"}',
        installers / "galleryctl.exe": b"windows cli",
        installers / "galleryctl-gui.exe": b"windows gui",
        installers / "galleryctl": b"ubuntu cli",
        templates / "compose.yaml": b"services: {}\n",
        templates / "compose.worker.yaml": b"services: {}\n",
        templates / "compose.local-gpu.yaml": b"services: {}\n",
    }
    for path, payload in artifacts.items():
        path.write_bytes(payload)
    p100 = {
        "schema_version": 1,
        "version": "4.0.0",
        "revision": "d" * 40,
        "images": {
            "app": {
                "archive": "app.oci.tar",
                "archive_sha256": _sha(b"app image"),
                "image_id": "sha256:" + "1" * 64,
            },
            "worker": {
                "archive": "worker.oci.tar",
                "archive_sha256": _sha(b"worker image"),
                "image_id": "sha256:" + "2" * 64,
            },
        },
    }
    (build / "release-manifest.json").write_text(json.dumps(p100), encoding="utf-8")
    release_config = {
        "version": "4.0.0",
        "controller_image_id": APP_REF,
        "worker_image_id": WORKER_REF,
        "model_version": "models-4.0.0",
    }
    config_path = tmp_path / "release-config.json"
    config_path.write_text(json.dumps(release_config), encoding="utf-8")
    return build, installers, templates, config_path


def _model_pack(tmp_path):
    from services.model_pack import build_model_pack

    payload = b"licensed model"
    source = tmp_path / "model-source"
    target = source / "wd-eva02-large-tagger-v3" / "model.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(payload)
    entry = {
        "path": "wd-eva02-large-tagger-v3/model.bin",
        "sha256": _sha(payload),
        "model": "wd-eva02-large-tagger-v3",
        "version": "test-version",
        "license": "Apache-2.0",
        "source": "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3",
        "allowed_use": "commercial",
        "redistributable": True,
        "config_hashes": {"runtime": CONFIG_HASH},
        "source_verified_at": "2026-07-18",
        "status": "verified",
    }
    private, public = _key_pair()
    pack = tmp_path / "model-pack"
    build_model_pack(source, [entry], pack, CONFIG_HASH, private)
    return pack, public


def _assemble(tmp_path, *, worker_config_hash=CONFIG_HASH, destination=None):
    from services.offline_release import assemble_offline_release

    build, installers, templates, release_config = _release_inputs(tmp_path)
    model_pack, model_public_key = _model_pack(tmp_path)
    signing_key, signing_public_key = _key_pair()
    destination = destination or tmp_path / "offline-release"
    manifest = assemble_offline_release(
        build_root=build,
        installers_root=installers,
        templates_root=templates,
        release_config=release_config,
        destination=destination,
        worker_config_hash=worker_config_hash,
        signing_key=signing_key,
        model_pack=model_pack,
        model_public_key=model_public_key,
    )
    return destination, manifest, signing_public_key


def test_offline_release_contains_exact_signed_delivery_contract(tmp_path):
    from services.offline_release import verify_offline_release

    destination, manifest, public_key = _assemble(tmp_path)
    verified = verify_offline_release(destination, public_key)
    assert verified == manifest
    assert manifest["images"] == {"app": APP_REF, "worker": WORKER_REF}
    assert manifest["model_version"] == "models-4.0.0"
    assert manifest["worker_config_hash"] == CONFIG_HASH
    assert manifest["model_pack"]["included"] is True
    required = {
        "images/app.oci.tar", "images/worker.oci.tar",
        "installers/galleryctl.exe", "installers/galleryctl-gui.exe",
        "installers/galleryctl", "compose/compose.yaml",
        "compose/compose.worker.yaml", "compose/compose.local-gpu.yaml",
        "evidence/gallery-app.sbom.spdx.json",
        "evidence/gallery-worker.sbom.spdx.json",
        "evidence/p100-release-manifest.json", "release-config.json",
        "tools/verify_model_pack.py", "keys/release-public-key.bin",
        "keys/model-public-key.bin",
    }
    assert required <= set(manifest["artifacts"])
    assert manifest["artifacts"]["installers/galleryctl"]["executable"] is True
    if os.name != "nt":
        assert stat.S_IMODE((destination / "installers" / "galleryctl").stat().st_mode) == 0o755
    assert (destination / "bundle-manifest.json").is_file()
    assert (destination / "bundle-manifest.sig").is_file()


def test_offline_release_verifier_rejects_an_injected_symlink(tmp_path):
    from services.offline_release import OfflineReleaseError, verify_offline_release

    destination, _manifest, public_key = _assemble(tmp_path)
    link = destination / "unlisted-link"
    try:
        link.symlink_to(destination / "release-config.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    with pytest.raises(OfflineReleaseError, match="symlink"):
        verify_offline_release(destination, public_key)


def test_offline_release_rejects_image_hash_mismatch_before_destination(tmp_path):
    from services.offline_release import OfflineReleaseError, assemble_offline_release

    build, installers, templates, release_config = _release_inputs(tmp_path)
    (build / "app.oci.tar").write_bytes(b"tampered")
    signing_key, _public = _key_pair()
    destination = tmp_path / "offline-release"
    with pytest.raises(OfflineReleaseError, match="archive hash"):
        assemble_offline_release(
            build_root=build, installers_root=installers, templates_root=templates,
            release_config=release_config, destination=destination,
            worker_config_hash=CONFIG_HASH, signing_key=signing_key,
        )
    assert not destination.exists()


def test_offline_release_rejects_model_configuration_mismatch(tmp_path):
    from services.offline_release import OfflineReleaseError

    with pytest.raises(OfflineReleaseError, match="configuration hash"):
        _assemble(tmp_path, worker_config_hash="e" * 64)


def test_offline_release_never_overwrites_existing_destination(tmp_path):
    from services.offline_release import OfflineReleaseError

    destination = tmp_path / "offline-release"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(OfflineReleaseError, match="already exists"):
        _assemble(tmp_path, destination=destination)
    assert sentinel.read_text(encoding="utf-8") == "keep"
