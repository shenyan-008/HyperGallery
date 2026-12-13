# PURPOSE: Create one rollback-safe Gallery profile copy for destructive acceptance testing.
# WHEN: The canonical profile may have live or residual SQLite WAL files and must remain untouched.
# MAINTAIN: Back up every SQLite database read-only, copy stable artifacts, and validate before publish.
# DO NOT: Checkpoint, overwrite, delete, restore, or mutate the source profile or source media.
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import uuid

from scripts.sqlite_online_backup import backup_database
from services.profile_snapshot import validate_profile_directory


TRANSIENT_NAMES = {".face_pipeline.lock", ".search_pipeline.lock"}
TRANSIENT_SUFFIXES = (".db-wal", ".db-shm", ".db-journal", ".staging.sqlite")


class AcceptanceProfileError(RuntimeError):
    pass


def _excluded(relative: Path) -> bool:
    return (
        (relative.parts and relative.parts[0] == ".gallery-recycle")
        or relative.name in TRANSIENT_NAMES
        or relative.name.endswith(TRANSIENT_SUFFIXES)
    )


def _copy_regular(source: Path, destination: Path) -> int:
    before = source.stat()
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        for chunk in iter(lambda: input_handle.read(8 * 1024 * 1024), b""):
            output_handle.write(chunk)
            size += len(chunk)
        output_handle.flush()
        os.fsync(output_handle.fileno())
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise AcceptanceProfileError(f"source artifact changed while copying: {source.name}")
    return size


def create_acceptance_profile(
    source_dir,
    library_dir,
    destination,
    profile="test",
    *,
    expected_files=3977,
    expected_images=3967,
    expected_databases=8,
) -> dict:
    source = Path(source_dir).resolve()
    library = Path(library_dir).resolve()
    destination = Path(destination).resolve()
    if not source.is_dir() or source.is_symlink():
        raise AcceptanceProfileError("source profile must be an existing regular directory")
    if not library.is_dir() or library.is_symlink():
        raise AcceptanceProfileError("library must be an existing regular directory")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite acceptance profile: {destination}")
    if source == destination or source in destination.parents:
        raise AcceptanceProfileError("acceptance destination must be outside the source profile")

    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.pending"
    )
    pending.mkdir(mode=0o700)
    copied_files = 0
    copied_bytes = 0
    database_backups = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if _excluded(relative):
            continue
        if path.is_symlink():
            raise AcceptanceProfileError("source profile contains a non-excluded symlink")
        if path.is_dir():
            continue
        if not path.is_file():
            raise AcceptanceProfileError("source profile contains a non-regular artifact")
        target = pending / relative
        if path.suffix.lower() == ".db":
            evidence = backup_database(path, target)
            database_backups.append({
                "path": relative.as_posix(),
                "quick_check": evidence["quick_check"],
                "size_bytes": evidence["size_bytes"],
            })
            copied_bytes += int(evidence["size_bytes"])
        else:
            copied_bytes += _copy_regular(path, target)
        copied_files += 1

    validation = validate_profile_directory(
        pending,
        library,
        profile,
        expected_files=expected_files,
        expected_images=expected_images,
        expected_databases=expected_databases,
    )
    os.replace(pending, destination)
    return {
        "status": "ready",
        "destination": str(destination),
        "copied_files": copied_files,
        "copied_bytes": copied_bytes,
        "database_backups": database_backups,
        "validation": validation,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--library-dir", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--profile", default="test")
    parser.add_argument("--expected-files", type=int, default=3977)
    parser.add_argument("--expected-images", type=int, default=3967)
    parser.add_argument("--expected-databases", type=int, default=8)
    args = parser.parse_args(argv)
    result = create_acceptance_profile(
        args.source_dir,
        args.library_dir,
        args.destination,
        args.profile,
        expected_files=args.expected_files,
        expected_images=args.expected_images,
        expected_databases=args.expected_databases,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
