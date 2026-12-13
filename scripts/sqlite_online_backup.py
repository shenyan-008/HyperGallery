# PURPOSE: Create a consistent, non-overwriting SQLite backup of one protected generated database.
# WHEN: Preserve test-profile state before an authorized full-library validation.
# MAINTAIN: Open the source read-only, use SQLite backup(), and verify the destination quick_check.
# DO NOT: Overwrite, restore, delete, checkpoint, vacuum, or modify the source database.
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path


def _verify_exclusive_destination(connection, destination, descriptor):
    row = connection.execute("PRAGMA database_list").fetchone()
    if row is None or not row[2]:
        raise RuntimeError("SQLite backup destination identity is unavailable")
    actual_path = Path(os.path.realpath(os.path.abspath(row[2])))
    if actual_path != destination:
        raise RuntimeError("SQLite backup destination identity path changed")
    opened = os.fstat(descriptor)
    current = destination.stat()
    if (int(opened.st_dev), int(opened.st_ino)) != (
        int(current.st_dev),
        int(current.st_ino),
    ):
        raise RuntimeError("SQLite backup destination identity changed")


def backup_database(
    source,
    destination,
    *,
    immutable_source=False,
    exclusive_destination=False,
    destination_guard=None,
) -> dict:
    if type(immutable_source) is not bool:
        raise TypeError("immutable_source must be bool")
    if type(exclusive_destination) is not bool:
        raise TypeError("exclusive_destination must be bool")
    if destination_guard is not None and not callable(destination_guard):
        raise TypeError("destination_guard must be callable")
    if destination_guard is not None and not exclusive_destination:
        raise ValueError(
            "destination_guard requires exclusive_destination"
        )
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"SQLite backup source does not exist: {source}")
    if destination.exists():
        raise FileExistsError(f"SQLite backup destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination_descriptor = None
    if exclusive_destination:
        destination_descriptor = os.open(
            destination,
            os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0),
            0o600,
        )
    source_uri = source.as_uri() + "?mode=ro"
    if immutable_source:
        source_uri += "&immutable=1"
    source_connection = None
    destination_connection = None
    try:
        source_connection = sqlite3.connect(source_uri, uri=True, timeout=30)
        destination_connection = sqlite3.connect(destination, timeout=30)
        if destination_descriptor is not None:
            _verify_exclusive_destination(
                destination_connection,
                destination,
                destination_descriptor,
            )
        if destination_guard is not None:
            destination_guard(destination_connection, str(destination))
        source_connection.backup(destination_connection)
        result = destination_connection.execute("PRAGMA quick_check").fetchone()[0]
        if result != "ok":
            raise RuntimeError(f"SQLite backup quick_check failed: {result}")
        page_count = int(destination_connection.execute("PRAGMA page_count").fetchone()[0])
    finally:
        if destination_connection is not None:
            destination_connection.close()
        if source_connection is not None:
            source_connection.close()
        if destination_descriptor is not None:
            os.close(destination_descriptor)
    return {
        "source": str(source),
        "destination": str(destination),
        "quick_check": "ok",
        "page_count": page_count,
        "size_bytes": destination.stat().st_size,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(backup_database(args.source, args.destination), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
