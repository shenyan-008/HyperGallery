# PURPOSE: Validate fail-closed model manifests and import only authorized verified artifacts.
# WHEN: An operator supplies model files for isolated Gallery Workers.
# MAINTAIN: Require hashes, SPDX licenses, source terms, and explicit redistribution status.
# DO NOT: Download weights, overwrite mismatches, assume licenses, or redistribute blocked artifacts.
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import uuid


class ModelImportError(RuntimeError):
    pass


REQUIRED_FIELDS = {"path", "sha256", "model", "version", "license", "source", "allowed_use", "redistributable", "config_hashes", "source_verified_at", "status"}
AUDITED_MODEL_POLICY = {
    "buffalo_l": {
        "license": "LicenseRef-InsightFace-Research-Only",
        "allowed_use": "research-only", "redistributable": False,
        "status": "restricted", "source_verified_at": "2026-07-18",
        "source": "https://github.com/deepinsight/insightface",
    },
    "wd-eva02-large-tagger-v3": {
        "license": "Apache-2.0", "allowed_use": "commercial",
        "redistributable": True, "status": "verified",
        "source_verified_at": "2026-07-18",
        "source": "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3",
    },
    "ram-plus": {
        "license": "Apache-2.0", "allowed_use": "commercial",
        "redistributable": True, "status": "verified",
        "source_verified_at": "2026-07-18",
        "source": "https://huggingface.co/xinyu1205/recognize-anything-plus-model",
        "notice_required": True,
    },
    "siglip2-so400m-patch16-384": {
        "license": "Apache-2.0", "allowed_use": "commercial",
        "redistributable": True, "status": "verified",
        "source_verified_at": "2026-07-18",
        "source": "https://huggingface.co/google/siglip2-so400m-patch16-384",
    },
    "rope-vit-places365": {
        "license": "Apache-2.0", "allowed_use": "commercial",
        "redistributable": True, "status": "verified",
        "source_verified_at": "2026-07-18",
        "source": "https://huggingface.co/birder-project/rope_vit_reg4_b14_capi-places365/tree/a2a400a2c583f108a5fa266db3e15e28bfc5b980",
        "source_pt_sha256_required": True, "export_tool_version_required": True,
    },
}


def _is_sha256(value) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text.lower())


def validate_manifest_entry(entry):
    missing = REQUIRED_FIELDS - set(entry)
    if missing:
        raise ModelImportError("manifest fields are missing: " + ",".join(sorted(missing)))
    if not _is_sha256(entry["sha256"]):
        raise ModelImportError("manifest SHA256 is invalid")
    if not str(entry["license"]).strip() or not str(entry["source"]).strip() or not entry["config_hashes"]:
        raise ModelImportError("manifest license, source, and config hashes are required")
    if not isinstance(entry["config_hashes"], dict) or any(
        not str(name).strip() or not _is_sha256(digest)
        for name, digest in entry["config_hashes"].items()
    ):
        raise ModelImportError("manifest config hash is invalid")
    model = str(entry["model"]).strip().lower()
    policy = AUDITED_MODEL_POLICY.get(model)
    if policy is None:
        raise ModelImportError("model is not audited and is blocked")
    for field in (
        "license", "source", "allowed_use", "redistributable",
        "source_verified_at", "status",
    ):
        if entry.get(field) != policy[field]:
            raise ModelImportError(f"model manifest does not match audited policy: {field}")
    if policy.get("notice_required"):
        notice = Path(str(entry.get("notice_path", "")))
        if not str(entry.get("notice_path", "")).strip() or notice.is_absolute() or ".." in notice.parts:
            raise ModelImportError("model package must include a contained NOTICE path")
    if policy.get("source_pt_sha256_required") and not _is_sha256(entry.get("source_pt_sha256", "")):
        raise ModelImportError("derived model source PT SHA256 is required")
    if policy.get("export_tool_version_required") and (
        not str(entry.get("export_tool", "")).strip()
        or not str(entry.get("export_tool_version", "")).strip()
    ):
        raise ModelImportError("derived model export tool and version are required")
    return True


def _path_is_link(path: Path) -> bool:
    information = os.lstat(path)
    if stat.S_ISLNK(information.st_mode):
        return True
    if os.name == "nt":
        attributes = getattr(information, "st_file_attributes", None)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", None)
        if attributes is None or reparse_flag is None:
            raise ModelImportError("cannot verify Windows reparse point")
        return bool(attributes & reparse_flag)
    return False


def _reject_path_links(path) -> Path:
    raw_path = Path(os.path.abspath(os.fspath(path)))
    current = Path(raw_path.anchor)
    for part in raw_path.parts[1:]:
        current = current / part
        if os.path.lexists(current) and _path_is_link(current):
            raise ModelImportError("model path contains a symlink")
    return raw_path


def _same_file(before, after) -> bool:
    return (
        before.st_dev == after.st_dev
        and before.st_ino == after.st_ino
        and before.st_size == after.st_size
        and before.st_mtime_ns == after.st_mtime_ns
    )


def _open_verified_source(path: Path):
    source = _reject_path_links(path)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is not None:
        flags |= nofollow
    elif os.name != "nt":
        raise ModelImportError("platform cannot open model files without following links")
    try:
        descriptor = os.open(source, flags)
    except OSError as error:
        raise ModelImportError("model source is unavailable") from error
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise ModelImportError("model source is unavailable")
        if _path_is_link(source) or not _same_file(opened, os.lstat(source)):
            raise ModelImportError("model source changed or is a symlink")
        return descriptor, opened
    except Exception:
        os.close(descriptor)
        raise


def _sha256_file(path: Path) -> str:
    descriptor, before = _open_verified_source(path)
    try:
        with os.fdopen(descriptor, "rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
            if not _same_file(before, os.fstat(handle.fileno())):
                raise ModelImportError("model source changed while hashing")
            return digest.hexdigest()
    except Exception:
        raise


def _cleanup_own_temp(path: Path, identity) -> None:
    try:
        current = os.lstat(path)
        if current.st_dev == identity.st_dev and current.st_ino == identity.st_ino:
            path.unlink()
    except FileNotFoundError:
        pass


def copy_verified_file(source, destination, expected_hash: str) -> bool:
    """Copy from one no-follow descriptor and publish only verified temporary bytes."""
    destination = _reject_path_links(destination)
    if os.path.lexists(destination):
        if _sha256_file(destination) != expected_hash:
            raise ModelImportError("existing model mismatch; refusing to overwrite")
        return True
    source_path = _reject_path_links(source)
    if not source_path.is_file():
        raise ModelImportError("model source is unavailable")
    descriptor, source_before = _open_verified_source(source_path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        _reject_path_links(destination.parent)
    except Exception:
        os.close(descriptor)
        raise
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.pending"
    )
    temporary_identity = None
    temporary_descriptor = None
    try:
        temporary_descriptor = os.open(
            temporary,
            os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0),
            0o600,
        )
        os.chmod(temporary, 0o600)
        temporary_identity = os.fstat(temporary_descriptor)
        with os.fdopen(descriptor, "rb") as reader, os.fdopen(temporary_descriptor, "w+b") as writer:
            descriptor = None
            temporary_descriptor = None
            digest = hashlib.sha256()
            for chunk in iter(lambda: reader.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                writer.write(chunk)
            if not _same_file(source_before, os.fstat(reader.fileno())):
                raise ModelImportError("model source changed while copying")
            writer.flush()
            writer.seek(0)
            temporary_digest = hashlib.sha256()
            for chunk in iter(lambda: writer.read(8 * 1024 * 1024), b""):
                temporary_digest.update(chunk)
        if digest.hexdigest() != expected_hash or temporary_digest.hexdigest() != expected_hash:
            raise ModelImportError("model source hash does not match manifest")
        if os.path.lexists(destination):
            if _sha256_file(destination) != expected_hash:
                raise ModelImportError("existing model mismatch; refusing to overwrite")
            _cleanup_own_temp(temporary, temporary_identity)
            return True
        os.replace(temporary, destination)
        temporary_identity = None
        return False
    except Exception:
        if descriptor is not None:
            os.close(descriptor)
        if temporary_descriptor is not None:
            os.close(temporary_descriptor)
        if temporary_identity is not None:
            _cleanup_own_temp(temporary, temporary_identity)
        raise


def _target_path(destination_root, relative_path) -> Path:
    root = _reject_path_links(destination_root)
    relative = Path(str(relative_path))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ModelImportError("model path must be a contained relative path")
    raw_target = _reject_path_links(root / relative)
    resolved_root = root.resolve()
    target = raw_target.resolve()
    if target != resolved_root and resolved_root not in target.parents:
        raise ModelImportError("model path escapes destination root")
    return target


def _import_verified_bytes(source, destination_root, entry):
    validate_manifest_entry(entry)
    target = _target_path(destination_root, entry["path"])
    reused = copy_verified_file(source, target, entry["sha256"])
    return {"path": str(target), "reused": reused}


def import_model(source, destination_root, entry):
    """Import an artifact that is eligible for a public or offline model pack."""
    validate_manifest_entry(entry)
    if not entry.get("redistributable"):
        raise ModelImportError("model is user-import-only and blocked from redistribution")
    if entry.get("status") != "verified":
        raise ModelImportError("model manifest is unverified and blocked")
    return _import_verified_bytes(source, destination_root, entry)


def import_user_model(source, destination_root, entry):
    """Validate and import operator-supplied weights without granting redistribution rights."""
    validate_manifest_entry(entry)
    return _import_verified_bytes(source, destination_root, entry)
