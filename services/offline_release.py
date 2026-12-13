# PURPOSE: Assemble and verify an immutable Gallery offline release from already-built artifacts.
# WHEN: Exact OCI images, installers, Compose templates, SBOMs, and licensed models are packaged.
# MAINTAIN: Validate every input before writing and bind every copied byte into one signed manifest.
# DO NOT: Build, download, overwrite destinations, follow symlinks, or package unaudited models.
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Iterable
import uuid

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from services.model_manifest import _is_sha256
from services.model_pack import (
    ModelPackError,
    sign_manifest,
    verify_manifest_signature,
    verify_model_pack,
)


SCHEMA = "gallery-offline-release"
SCHEMA_VERSION = 1
IMAGE_PATTERN = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
REQUIRED_INSTALLERS = ("galleryctl.exe", "galleryctl-gui.exe", "galleryctl")
REQUIRED_TEMPLATES = ("compose.yaml", "compose.worker.yaml", "compose.local-gpu.yaml")
REQUIRED_SBOMS = ("gallery-app.sbom.spdx.json", "gallery-worker.sbom.spdx.json")


class OfflineReleaseError(RuntimeError):
    pass


def _canonical_bytes(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _regular_file(path: Path, label: str) -> Path:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise OfflineReleaseError(f"{label} must be a regular non-symlink file")
    return path


def _root(path, label: str) -> Path:
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise OfflineReleaseError(f"{label} must be a non-symlink directory")
    return path.resolve()


def _json_file(path: Path, label: str) -> dict:
    path = _regular_file(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OfflineReleaseError(f"{label} is invalid JSON") from error
    if not isinstance(value, dict):
        raise OfflineReleaseError(f"{label} must be a JSON object")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_streamed(source: Path, destination: Path, expected_hash: str | None = None) -> dict:
    source = _regular_file(source, "release artifact")
    destination.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    source_descriptor = os.open(source, flags)
    target_descriptor = None
    try:
        before = os.fstat(source_descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise OfflineReleaseError("release artifact source is not a regular file")
        target_descriptor = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
            0o600,
        )
        digest = hashlib.sha256()
        size = 0
        while True:
            chunk = os.read(source_descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            view = memoryview(chunk)
            while view:
                written = os.write(target_descriptor, view)
                view = view[written:]
        after = os.fstat(source_descriptor)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
        ):
            raise OfflineReleaseError("release artifact changed while copying")
        actual_hash = digest.hexdigest()
        if expected_hash is not None and actual_hash != expected_hash:
            raise OfflineReleaseError("release artifact hash changed while copying")
        return {"sha256": actual_hash, "size": size}
    finally:
        os.close(source_descriptor)
        if target_descriptor is not None:
            os.close(target_descriptor)


def _write_bytes(destination: Path, payload: bytes) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        destination,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
        0o600,
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
    finally:
        os.close(descriptor)
    return {"sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}


def _release_public_key(signing_key) -> bytes:
    if isinstance(signing_key, bytes):
        signing_key = serialization.load_pem_private_key(signing_key, password=None)
    if not isinstance(signing_key, Ed25519PrivateKey):
        raise OfflineReleaseError("an Ed25519 release signing key is required")
    return signing_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def _model_public_key_bytes(public_key) -> bytes:
    if isinstance(public_key, bytes):
        try:
            public_key = Ed25519PublicKey.from_public_bytes(public_key)
        except ValueError:
            public_key = serialization.load_pem_public_key(public_key)
    if not isinstance(public_key, Ed25519PublicKey):
        raise OfflineReleaseError("an Ed25519 model public key is required")
    return public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _validate_release_inputs(build_root: Path, release_config: Path) -> tuple[dict, dict]:
    config = _json_file(release_config, "release configuration")
    for field in ("version", "controller_image_id", "worker_image_id", "model_version"):
        if not str(config.get(field, "")).strip():
            raise OfflineReleaseError(f"release configuration requires {field}")
    for field in ("controller_image_id", "worker_image_id"):
        if not IMAGE_PATTERN.fullmatch(str(config[field])):
            raise OfflineReleaseError(f"{field} must be an immutable OCI reference")

    p100 = _json_file(build_root / "release-manifest.json", "P100 release manifest")
    if p100.get("schema_version") != 1 or p100.get("version") != config["version"]:
        raise OfflineReleaseError("P100 release manifest version does not match release configuration")
    images = p100.get("images")
    if not isinstance(images, dict):
        raise OfflineReleaseError("P100 release manifest images are invalid")
    for role, archive in (("app", "app.oci.tar"), ("worker", "worker.oci.tar")):
        image = images.get(role)
        if not isinstance(image, dict) or image.get("archive") != archive:
            raise OfflineReleaseError(f"P100 {role} archive contract is invalid")
        expected = str(image.get("archive_sha256", ""))
        if not _is_sha256(expected) or _sha256_file(_regular_file(build_root / archive, role)) != expected:
            raise OfflineReleaseError(f"P100 {role} archive hash does not match")
    return config, p100


def _model_sources(model_pack: Path, manifest: dict) -> Iterable[tuple[Path, str]]:
    yield model_pack / "manifest.json", "models/manifest.json"
    yield model_pack / "manifest.sig", "models/manifest.sig"
    seen = {"models/manifest.json", "models/manifest.sig"}
    for entry in manifest["entries"]:
        relative = Path(str(entry["path"])).as_posix()
        target = f"models/artifacts/{relative}"
        if target not in seen:
            seen.add(target)
            yield model_pack / "artifacts" / relative, target
        notice = entry.get("notice_path")
        if notice:
            notice_relative = Path(str(notice)).as_posix()
            target = f"models/{notice_relative}"
            if target not in seen:
                seen.add(target)
                yield model_pack / notice_relative, target


def _artifact_sources(build_root: Path, installers_root: Path, templates_root: Path,
                      release_config: Path, model_pack: Path | None,
                      model_manifest: dict | None) -> Iterable[tuple[Path, str, str | None]]:
    p100 = _json_file(build_root / "release-manifest.json", "P100 release manifest")
    for role, archive in (("app", "app.oci.tar"), ("worker", "worker.oci.tar")):
        yield build_root / archive, f"images/{archive}", p100["images"][role]["archive_sha256"]
    for name in REQUIRED_INSTALLERS:
        yield installers_root / name, f"installers/{name}", None
    for name in REQUIRED_TEMPLATES:
        yield templates_root / name, f"compose/{name}", None
    for name in REQUIRED_SBOMS:
        yield build_root / name, f"evidence/{name}", None
    yield build_root / "release-manifest.json", "evidence/p100-release-manifest.json", None
    yield release_config, "release-config.json", None
    verifier = Path(__file__).resolve().parents[1] / "scripts" / "verify_model_pack.py"
    yield verifier, "tools/verify_model_pack.py", None
    if model_pack is not None and model_manifest is not None:
        for source, relative in _model_sources(model_pack, model_manifest):
            yield source, relative, None


def assemble_offline_release(*, build_root, installers_root, templates_root, release_config,
                             destination, worker_config_hash: str, signing_key,
                             model_pack=None, model_public_key=None) -> dict:
    """Build one signed offline directory without rebuilding or downloading any artifact."""
    build_root = _root(build_root, "build root")
    installers_root = _root(installers_root, "installers root")
    templates_root = _root(templates_root, "templates root")
    release_config = _regular_file(Path(release_config), "release configuration").resolve()
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise OfflineReleaseError("offline release destination already exists")
    if not _is_sha256(worker_config_hash):
        raise OfflineReleaseError("worker configuration hash is invalid")
    config, _p100 = _validate_release_inputs(build_root, release_config)

    model_manifest = None
    if model_pack is not None:
        if model_public_key is None:
            raise OfflineReleaseError("model public key is required")
        model_pack = _root(model_pack, "model pack")
        try:
            model_manifest = verify_model_pack(model_pack, model_public_key)
        except ModelPackError as error:
            raise OfflineReleaseError(str(error)) from error
        if model_manifest["worker_config_hash"] != worker_config_hash:
            raise OfflineReleaseError("model pack configuration hash does not match worker configuration")

    sources = list(_artifact_sources(
        build_root, installers_root, templates_root, release_config, model_pack, model_manifest
    ))
    for source, _relative, expected_hash in sources:
        source = _regular_file(source, "release artifact")
        if expected_hash is not None and _sha256_file(source) != expected_hash:
            raise OfflineReleaseError("release artifact archive hash does not match")

    pending = destination.with_name(f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.pending")
    if pending.exists() or pending.is_symlink():
        raise OfflineReleaseError("offline release pending destination already exists")
    pending.mkdir(parents=True, mode=0o700)
    artifacts = {}
    for source, relative, expected_hash in sources:
        artifacts[relative] = _copy_streamed(source, pending / relative, expected_hash)
        if relative in {"installers/galleryctl", "tools/verify_model_pack.py"}:
            os.chmod(pending / relative, 0o755)
            artifacts[relative]["executable"] = True
    artifacts["keys/release-public-key.bin"] = _write_bytes(
        pending / "keys" / "release-public-key.bin", _release_public_key(signing_key)
    )
    if model_manifest is not None:
        artifacts["keys/model-public-key.bin"] = _write_bytes(
            pending / "keys" / "model-public-key.bin",
            _model_public_key_bytes(model_public_key),
        )
    manifest = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "version": config["version"],
        "images": {
            "app": config["controller_image_id"],
            "worker": config["worker_image_id"],
        },
        "model_version": config["model_version"],
        "worker_config_hash": worker_config_hash,
        "model_pack": {
            "included": model_manifest is not None,
            "manifest_sha256": (
                artifacts["models/manifest.json"]["sha256"] if model_manifest is not None else None
            ),
        },
        "artifacts": dict(sorted(artifacts.items())),
    }
    manifest_bytes = _canonical_bytes(manifest)
    signature = sign_manifest(manifest_bytes, signing_key)
    (pending / "bundle-manifest.json").write_bytes(manifest_bytes)
    (pending / "bundle-manifest.sig").write_bytes(signature)
    os.replace(pending, destination)
    return manifest


def verify_offline_release(root, public_key) -> dict:
    root = _root(root, "offline release")
    if any(path.is_symlink() for path in root.rglob("*")):
        raise OfflineReleaseError("offline release must not contain symlinks")
    manifest_path = _regular_file(root / "bundle-manifest.json", "bundle manifest")
    signature_path = _regular_file(root / "bundle-manifest.sig", "bundle signature")
    manifest_bytes = manifest_path.read_bytes()
    try:
        verify_manifest_signature(manifest_bytes, signature_path.read_bytes(), public_key)
    except ModelPackError as error:
        raise OfflineReleaseError(str(error)) from error
    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as error:
        raise OfflineReleaseError("bundle manifest is invalid JSON") from error
    if _canonical_bytes(manifest) != manifest_bytes:
        raise OfflineReleaseError("bundle manifest is not canonical")
    if manifest.get("schema") != SCHEMA or manifest.get("schema_version") != SCHEMA_VERSION:
        raise OfflineReleaseError("bundle manifest schema is unsupported")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise OfflineReleaseError("bundle manifest artifacts are invalid")
    expected_files = {"bundle-manifest.json", "bundle-manifest.sig", *artifacts}
    actual_files = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    if actual_files != expected_files:
        raise OfflineReleaseError("offline release contains unlisted or missing files")
    for relative, evidence in artifacts.items():
        path = _regular_file(root / relative, "bundle artifact")
        if (
            not isinstance(evidence, dict)
            or not _is_sha256(str(evidence.get("sha256", "")))
            or evidence.get("size") != path.stat().st_size
            or _sha256_file(path) != evidence["sha256"]
        ):
            raise OfflineReleaseError("bundle artifact evidence does not match")
    return manifest
