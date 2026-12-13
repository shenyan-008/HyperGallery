# PURPOSE: Create and verify complete, read-only source snapshots of Gallery profile state.
# WHEN: Existing profile data must move between hosts or become deployment acceptance input.
# MAINTAIN: Preserve every regular file byte, validate SQLite read-only, and resolve media by relative path.
# DO NOT: Modify source profiles, follow symlinks, repair databases, inspect media contents, or delete evidence.
from __future__ import annotations

from datetime import datetime, timezone
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import uuid


SCHEMA = "gallery-profile-snapshot"
SCHEMA_VERSION = 1
PROFILE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ProfileSnapshotError(RuntimeError):
    pass


def _directory(value, label: str, *, must_exist: bool = True) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ProfileSnapshotError(f"{label} must be an absolute path")
    if must_exist and (path.is_symlink() or not path.is_dir()):
        raise ProfileSnapshotError(f"{label} is unavailable")
    return path.resolve()


def _profile(value) -> str:
    text = str(value or "").strip()
    if not PROFILE_PATTERN.fullmatch(text):
        raise ProfileSnapshotError("database profile is invalid")
    return text


def _relative_path(value: object) -> str:
    raw = str(value or "").replace("\\", "/")
    if not raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ProfileSnapshotError("database contains an absolute or empty relative path")
    parts = raw.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ProfileSnapshotError("database contains an unsafe relative path")
    return PurePosixPath(*parts).as_posix()


def _regular_files(root: Path) -> list[tuple[str, Path]]:
    files = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] == ".gallery-recycle":
            continue
        if path.is_symlink():
            raise ProfileSnapshotError("profile snapshot inputs must not contain symlinks")
        if path.is_file():
            files.append((relative.as_posix(), path))
        elif not path.is_dir():
            raise ProfileSnapshotError("profile snapshot inputs must be regular files or directories")
    return sorted(files)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_and_hash(source: Path, destination: Path) -> dict:
    before = source.stat()
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        for chunk in iter(lambda: input_handle.read(1024 * 1024), b""):
            digest.update(chunk)
            output_handle.write(chunk)
            size += len(chunk)
        output_handle.flush()
        os.fsync(output_handle.fileno())
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ProfileSnapshotError(f"profile source changed while copying: {source.name}")
    os.utime(destination, ns=(after.st_atime_ns, after.st_mtime_ns))
    return {"size": size, "sha256": digest.hexdigest()}


def _readonly(database: Path, *, immutable: bool = True) -> sqlite3.Connection:
    suffix = "?mode=ro&immutable=1" if immutable else "?mode=ro"
    return sqlite3.connect(database.resolve().as_uri() + suffix, uri=True)


def _reject_nonzero_wal(profile_root: Path) -> None:
    nonzero = [
        path.relative_to(profile_root).as_posix()
        for path in profile_root.rglob("*.db-wal")
        if path.is_file() and path.stat().st_size
    ]
    if nonzero:
        raise ProfileSnapshotError(
            "profile contains nonzero WAL files and is not safe to snapshot: "
            + ", ".join(sorted(nonzero))
        )


def _reject_unsealed_search_stage(profile_root: Path) -> None:
    stages = sorted(
        path.name
        for path in profile_root.glob("*_features.staging.sqlite")
        if path.is_file() or path.is_symlink()
    )
    if stages:
        raise ProfileSnapshotError(
            "profile contains unsealed search staging state: " + ", ".join(stages)
        )


def _sqlite_status(database: Path, relative: str, *, immutable: bool = True) -> dict:
    try:
        with closing(_readonly(database, immutable=immutable)) as connection:
            quick = connection.execute("PRAGMA quick_check").fetchone()
            foreign_keys = len(connection.execute("PRAGMA foreign_key_check").fetchall())
    except sqlite3.Error as error:
        raise ProfileSnapshotError(f"SQLite validation failed: {relative}") from error
    if not quick or quick[0] != "ok":
        raise ProfileSnapshotError(f"SQLite quick_check failed: {relative}")
    return {
        "path": relative,
        "quick_check": "ok",
        "foreign_key_violations": foreign_keys,
    }


def _database_summary(profile_root: Path, library_root: Path | None, profile: str,
                      *, immutable: bool = True) -> dict:
    database = profile_root / f"{profile}_files.db"
    if database.is_symlink() or not database.is_file():
        raise ProfileSnapshotError(f"existing Gallery database profile not found: {profile}")
    try:
        with closing(_readonly(database, immutable=immutable)) as connection:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(files)")}
            if not {"relative_path", "file_type"} <= columns:
                raise ProfileSnapshotError("files database schema is incompatible")
            rows = connection.execute(
                "SELECT relative_path, file_type FROM files ORDER BY id"
            ).fetchall()
    except sqlite3.Error as error:
        raise ProfileSnapshotError("files database could not be read") from error
    seen = set()
    missing = 0
    images = 0
    for relative_path, file_type in rows:
        relative = _relative_path(relative_path)
        if relative in seen:
            raise ProfileSnapshotError("database contains duplicate relative paths")
        seen.add(relative)
        if str(file_type) == "image":
            images += 1
        if library_root is not None and not library_root.joinpath(*relative.split("/")).is_file():
            missing += 1
    return {
        "file_count": len(rows),
        "image_count": images,
        "missing_source_count": missing,
    }


def validate_profile_directory(profile_dir, library_dir, profile, *, expected_files=None,
                               expected_images=None, expected_databases=None,
                               allow_live_wal: bool = False) -> dict:
    profile_root = _directory(profile_dir, "profile directory")
    library_root = _directory(library_dir, "library directory")
    profile = _profile(profile)
    nonzero_wal = any(
        path.is_file() and path.stat().st_size > 0
        for path in profile_root.rglob("*.db-wal")
    )
    _reject_unsealed_search_stage(profile_root)
    if not allow_live_wal:
        _reject_nonzero_wal(profile_root)
    sqlite_files = [
        (relative, path) for relative, path in _regular_files(profile_root)
        if path.suffix.lower() == ".db"
    ]
    sqlite_status = [
        _sqlite_status(path, relative, immutable=not allow_live_wal)
        for relative, path in sqlite_files
    ]
    summary = _database_summary(
        profile_root, library_root, profile, immutable=not allow_live_wal
    )
    if summary["missing_source_count"]:
        raise ProfileSnapshotError(
            f"source mount is missing {summary['missing_source_count']} database files"
        )
    if expected_files is not None and summary["file_count"] != int(expected_files):
        raise ProfileSnapshotError("registered file count does not match the required profile")
    if expected_images is not None and summary["image_count"] != int(expected_images):
        raise ProfileSnapshotError("image count does not match the required profile")
    root_databases = list(profile_root.glob(f"{profile}_*.db"))
    if expected_databases is not None and len(root_databases) != int(expected_databases):
        raise ProfileSnapshotError("database count does not match the required profile")
    result = {
        "validated": True,
        "database_count": len(root_databases),
        "file_count": summary["file_count"],
        "image_count": summary["image_count"],
        "missing_source_count": 0,
        "sqlite": sqlite_status,
    }
    if allow_live_wal:
        result["live_wal"] = nonzero_wal
    return result


def create_profile_snapshot(profile_dir, library_dir, destination, profile, *,
                            expected_files=None, expected_images=None) -> dict:
    source = _directory(profile_dir, "profile directory")
    library = _directory(library_dir, "library directory")
    destination = _directory(destination, "snapshot destination", must_exist=False)
    profile = _profile(profile)
    if destination.exists() or destination.is_symlink():
        raise ProfileSnapshotError("snapshot destination already exists")
    _reject_unsealed_search_stage(source)
    _reject_nonzero_wal(source)
    source_files = _regular_files(source)
    pending = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.pending"
    )
    pending.mkdir(parents=True, mode=0o700)
    payload = pending / "payload"
    payload.mkdir()
    file_manifest = []
    for relative, path in source_files:
        evidence = _copy_and_hash(path, payload / Path(*relative.split("/")))
        file_manifest.append({"path": relative, **evidence})
    if [relative for relative, _path in _regular_files(source)] != [
        relative for relative, _path in source_files
    ]:
        raise ProfileSnapshotError("profile source file set changed while copying")
    _reject_nonzero_wal(source)
    validation = validate_profile_directory(
        payload, library, profile,
        expected_files=expected_files,
        expected_images=expected_images,
    )
    manifest = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": file_manifest,
        "sqlite": validation["sqlite"],
        "database_summary": {
            key: validation[key]
            for key in ("file_count", "image_count", "missing_source_count")
        },
    }
    manifest_path = pending / "profile-manifest.json"
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(destination)
    return manifest


def verify_profile_snapshot(bundle_dir, library_dir=None) -> dict:
    bundle = _directory(bundle_dir, "profile snapshot")
    library = _directory(library_dir, "library directory") if library_dir is not None else None
    manifest_path = bundle / "profile-manifest.json"
    payload = bundle / "payload"
    if manifest_path.is_symlink() or not manifest_path.is_file() or payload.is_symlink() or not payload.is_dir():
        raise ProfileSnapshotError("profile snapshot layout is invalid")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProfileSnapshotError("profile snapshot manifest is invalid") from error
    if manifest.get("schema") != SCHEMA or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ProfileSnapshotError("profile snapshot schema is unsupported")
    expected = {item["path"]: item for item in manifest.get("files", [])}
    actual = dict(_regular_files(payload))
    unexpected = sorted(set(actual) - set(expected))
    missing = sorted(set(expected) - set(actual))
    if unexpected:
        raise ProfileSnapshotError("profile snapshot contains unexpected payload files")
    if missing:
        raise ProfileSnapshotError("profile snapshot is missing payload files")
    for relative, evidence in expected.items():
        path = actual[relative]
        if path.stat().st_size != int(evidence["size"]) or _hash(path) != evidence["sha256"]:
            raise ProfileSnapshotError(f"profile snapshot hash mismatch: {relative}")
    if library is not None:
        validation = validate_profile_directory(
            payload,
            library,
            manifest.get("profile"),
            expected_files=manifest["database_summary"]["file_count"],
            expected_images=manifest["database_summary"]["image_count"],
        )
        sqlite_evidence = validation["sqlite"]
    else:
        profile = _profile(manifest.get("profile"))
        sqlite_evidence = [
            _sqlite_status(path, relative)
            for relative, path in _regular_files(payload)
            if path.suffix.lower() == ".db"
        ]
        summary = _database_summary(payload, None, profile)
        if any(
            summary[key] != manifest["database_summary"][key]
            for key in ("file_count", "image_count")
        ):
            raise ProfileSnapshotError("profile snapshot database summary does not match")
    if sqlite_evidence != manifest.get("sqlite"):
        raise ProfileSnapshotError("profile snapshot SQLite evidence does not match")
    return manifest
