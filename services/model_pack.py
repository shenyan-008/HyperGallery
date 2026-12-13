# PURPOSE: Build, sign, verify, and import offline Gallery model packs without network access.
# WHEN: Operators prepare or consume a licensed local model pack.
# MAINTAIN: Fail closed on policy, path, hash, and Ed25519 signature validation.
# DO NOT: Download weights, overwrite mismatches, follow symlinks, or package restricted models.
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import uuid

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from services.model_manifest import (
    ModelImportError,
    _is_sha256,
    _reject_path_links,
    _sha256_file,
    copy_verified_file,
    import_model,
    validate_manifest_entry,
)


PACK_SCHEMA = "gallery-model-pack"
PACK_VERSION = 1


class ModelPackError(RuntimeError):
    pass


def _contained(root: Path, relative_path: str) -> Path:
    relative = Path(str(relative_path))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ModelPackError("model pack path must be contained")
    try:
        raw_root = _reject_path_links(root)
        candidate = _reject_path_links(raw_root / relative)
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error
    resolved_root = raw_root.resolve()
    resolved = candidate.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ModelPackError("model pack path must be contained")
    return candidate


def _copy_verified(source: Path, destination: Path, expected_hash: str) -> None:
    try:
        copy_verified_file(source, destination, expected_hash)
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error


def _public_entry(entry: dict) -> dict:
    try:
        validate_manifest_entry(entry)
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error
    if entry.get("redistributable") is not True or entry.get("status") != "verified":
        raise ModelPackError("only redistributable verified models may enter a model pack")
    return dict(entry)


def _ram_notice(source_root: Path, pack_root: Path, entry: dict) -> None:
    if entry["model"] != "ram-plus":
        return
    notice_path = str(entry.get("notice_path", ""))
    notice_hash = str(entry.get("notice_sha256", ""))
    if not notice_path or not _is_sha256(notice_hash):
        raise ModelPackError("RAM NOTICE path and SHA256 are required")
    source = _contained(source_root, notice_path)
    destination = _contained(pack_root, notice_path)
    _copy_verified(source, destination, notice_hash)


def _verify_ram_notice(pack_root: Path, entry: dict) -> None:
    if entry["model"] != "ram-plus":
        return
    notice_path = str(entry.get("notice_path", ""))
    notice_hash = str(entry.get("notice_sha256", ""))
    if not notice_path or not _is_sha256(notice_hash):
        raise ModelPackError("RAM NOTICE path and SHA256 are required")
    notice = _contained(pack_root, notice_path)
    try:
        if not notice.is_file() or notice.is_symlink() or _sha256_file(notice) != notice_hash:
            raise ModelPackError("model pack RAM NOTICE hash does not match manifest")
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error


def _canonical_bytes(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_immutable(path: Path, value: bytes) -> None:
    try:
        _reject_path_links(path)
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error
    if path.exists():
        if path.is_symlink():
            raise ModelPackError("model pack metadata must not be a symlink")
        if path.read_bytes() != value:
            raise ModelPackError("existing model pack metadata mismatch")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.pending")
    temporary_identity = None
    descriptor = None
    try:
        descriptor = os.open(
            temporary,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
            0o600,
        )
        os.chmod(temporary, 0o600)
        temporary_identity = os.fstat(descriptor)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(value)
        os.replace(temporary, path)
        temporary_identity = None
    except Exception:
        if descriptor is not None:
            os.close(descriptor)
        if temporary_identity is not None:
            try:
                current = os.lstat(temporary)
                if current.st_dev == temporary_identity.st_dev and current.st_ino == temporary_identity.st_ino:
                    temporary.unlink()
            except FileNotFoundError:
                pass
        raise


def sign_manifest(manifest_bytes: bytes, private_key: Ed25519PrivateKey | bytes) -> bytes:
    if isinstance(private_key, bytes):
        private_key = serialization.load_pem_private_key(private_key, password=None)
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ModelPackError("an Ed25519 private key is required")
    return private_key.sign(manifest_bytes)


def verify_manifest_signature(manifest_bytes: bytes, signature: bytes, public_key: Ed25519PublicKey | bytes) -> None:
    if isinstance(public_key, bytes):
        try:
            public_key = Ed25519PublicKey.from_public_bytes(public_key)
        except ValueError:
            public_key = serialization.load_pem_public_key(public_key)
    if not isinstance(public_key, Ed25519PublicKey):
        raise ModelPackError("an Ed25519 public key is required")
    try:
        public_key.verify(signature, manifest_bytes)
    except InvalidSignature as error:
        raise ModelPackError("model pack signature is invalid") from error


def build_model_pack(source_root, entries, pack_root, worker_config_hash: str, private_key) -> dict:
    """Create a local signed pack from explicitly supplied, already-audited artifacts."""
    if not _is_sha256(worker_config_hash):
        raise ModelPackError("worker configuration hash is invalid")
    try:
        source_root = _reject_path_links(source_root)
        pack_root = _reject_path_links(pack_root)
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error
    source_root = source_root.resolve()
    pack_root = pack_root.resolve()
    if not source_root.is_dir():
        raise ModelPackError("model source root is unavailable")
    public_entries = [_public_entry(entry) for entry in entries]
    if not public_entries:
        raise ModelPackError("model pack requires at least one entry")
    manifest = {
        "schema": PACK_SCHEMA,
        "version": PACK_VERSION,
        "worker_config_hash": worker_config_hash,
        "entries": public_entries,
    }
    manifest_bytes = _canonical_bytes(manifest)
    signature = sign_manifest(manifest_bytes, private_key)
    pack_root.mkdir(parents=True, exist_ok=True)
    _write_immutable(pack_root / "manifest.json", manifest_bytes)
    _write_immutable(pack_root / "manifest.sig", signature)
    for entry in public_entries:
        _ram_notice(source_root, pack_root, entry)
        source = _contained(source_root, entry["path"])
        destination = _contained(pack_root / "artifacts", entry["path"])
        _copy_verified(source, destination, entry["sha256"])
    return manifest


def _load_manifest(pack_root: Path, public_key) -> tuple[dict, bytes]:
    manifest_path = pack_root / "manifest.json"
    signature_path = pack_root / "manifest.sig"
    try:
        _reject_path_links(manifest_path)
        _reject_path_links(signature_path)
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error
    if not manifest_path.is_file() or manifest_path.is_symlink() or not signature_path.is_file() or signature_path.is_symlink():
        raise ModelPackError("model pack manifest or signature is unavailable")
    manifest_bytes = manifest_path.read_bytes()
    verify_manifest_signature(manifest_bytes, signature_path.read_bytes(), public_key)
    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as error:
        raise ModelPackError("model pack manifest is invalid JSON") from error
    if _canonical_bytes(manifest) != manifest_bytes:
        raise ModelPackError("model pack manifest is not canonical")
    if manifest.get("schema") != PACK_SCHEMA or manifest.get("version") != PACK_VERSION:
        raise ModelPackError("model pack schema or version is unsupported")
    if not _is_sha256(manifest.get("worker_config_hash", "")):
        raise ModelPackError("worker configuration hash is invalid")
    if not isinstance(manifest.get("entries"), list) or not manifest["entries"]:
        raise ModelPackError("model pack entries are invalid")
    return manifest, manifest_bytes


def verify_model_pack(pack_root, public_key) -> dict:
    try:
        pack_root = _reject_path_links(pack_root)
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error
    pack_root = pack_root.resolve()
    manifest, _ = _load_manifest(pack_root, public_key)
    for entry in manifest["entries"]:
        entry = _public_entry(entry)
        artifact = _contained(pack_root / "artifacts", entry["path"])
        if not artifact.is_file() or artifact.is_symlink() or _sha256_file(artifact) != entry["sha256"]:
            raise ModelPackError("model pack artifact hash does not match manifest")
        _verify_ram_notice(pack_root, entry)
    return manifest


def install_model_pack(pack_root, destination_root, public_key) -> list[dict]:
    """Verify a local signed public pack and import its artifact bytes without overwrites."""
    try:
        pack_root = _reject_path_links(pack_root)
    except ModelImportError as error:
        raise ModelPackError(str(error)) from error
    manifest = verify_model_pack(pack_root, public_key)
    installed = []
    for entry in manifest["entries"]:
        artifact = _contained(pack_root / "artifacts", entry["path"])
        try:
            installed.append(import_model(artifact, destination_root, entry))
        except ModelImportError as error:
            raise ModelPackError(str(error)) from error
    return installed


def encode_public_key(public_key: Ed25519PublicKey) -> str:
    return base64.b64encode(public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode("ascii")
