# PURPOSE: Prove SQLite audits query held bytes and retain primary plus cleanup failures.
# WHEN: Change stable audit descriptor locking, deserialization, sidecar checks, or cleanup.
# MAINTAIN: Use only tiny temporary SQLite files and platform-specific lock expectations.
# DO NOT: Open repository databases, network, media, Workers, P100, or governance files.
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sqlite3

import pytest


def _database(path):
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TABLE values_table(value INTEGER)")
        connection.execute("INSERT INTO values_table VALUES(7)")
        connection.commit()
    finally:
        connection.close()


def test_audit_set_queries_wal_mode_header_without_mutating_source(tmp_path):
    from scripts.sqlite_audit_image import acquire_sqlite_audit_set

    database = tmp_path / "wal-header.db"
    connection = sqlite3.connect(database)
    try:
        assert connection.execute(
            "PRAGMA journal_mode=WAL"
        ).fetchone() == ("wal",)
        connection.execute("CREATE TABLE values_table(value INTEGER)")
        connection.execute("INSERT INTO values_table VALUES(7)")
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        connection.close()
    assert not Path(str(database) + "-wal").exists()
    assert not Path(str(database) + "-shm").exists()
    before = hashlib.sha256(database.read_bytes()).hexdigest()

    with acquire_sqlite_audit_set({"source": database}) as audit_set:
        connection = audit_set.connect("source")
        try:
            assert connection.execute(
                "SELECT value FROM values_table"
            ).fetchone() == (7,)
        finally:
            connection.close()

    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


def test_audit_set_queries_deserialized_held_image_and_blocks_path_swap(
    tmp_path,
):
    from scripts.sqlite_audit_image import acquire_sqlite_audit_set

    database = tmp_path / "source.db"
    replacement = tmp_path / "replacement.db"
    _database(database)
    _database(replacement)

    if os.name == "nt":
        with acquire_sqlite_audit_set({"source": database}) as audit_set:
            connection = audit_set.connect("source")
            try:
                assert connection.execute(
                    "SELECT value FROM values_table"
                ).fetchone() == (7,)
                assert connection.execute(
                    "PRAGMA database_list"
                ).fetchone()[2] == ""
            finally:
                connection.close()
            with pytest.raises(OSError):
                os.replace(replacement, database)
        return

    with pytest.raises(RuntimeError, match="path (?:identity|stat)"):
        with acquire_sqlite_audit_set({"source": database}) as audit_set:
            connection = audit_set.connect("source")
            try:
                assert connection.execute(
                    "SELECT value FROM values_table"
                ).fetchone() == (7,)
            finally:
                connection.close()
            os.replace(replacement, database)


@pytest.mark.parametrize("suffix", ("-wal", "-shm"))
def test_audit_set_rejects_every_preexisting_sidecar(tmp_path, suffix):
    from scripts.sqlite_audit_image import acquire_sqlite_audit_set

    database = tmp_path / "source.db"
    _database(database)
    Path(str(database) + suffix).write_bytes(b"sidecar")
    with pytest.raises(RuntimeError, match="sidecar"):
        with acquire_sqlite_audit_set({"source": database}):
            pass


def test_audit_set_preserves_primary_and_attaches_cleanup_failure(
    tmp_path,
    monkeypatch,
):
    from scripts import sqlite_audit_image

    database = tmp_path / "source.db"
    _database(database)
    monkeypatch.setattr(
        sqlite_audit_image,
        "_verify_held_path",
        lambda _image: (_ for _ in ()).throw(
            RuntimeError("cleanup identity failure")
        ),
    )
    with pytest.raises(ValueError, match="primary body failure") as captured:
        with sqlite_audit_image.acquire_sqlite_audit_set(
            {"source": database}
        ):
            raise ValueError("primary body failure")
    assert any(
        "cleanup identity failure" in note
        for note in getattr(captured.value, "__notes__", ())
    )


def test_audit_set_rejects_final_link_count_drift(tmp_path, monkeypatch):
    from scripts import sqlite_audit_image

    database = tmp_path / "source.db"
    _database(database)
    resolved = database.resolve()
    original_lstat = os.lstat
    drift = False

    def drifting_lstat(path, *args, **kwargs):
        details = original_lstat(path, *args, **kwargs)
        if drift and Path(path) == resolved:
            class Drifted:
                def __getattr__(self, name):
                    if name == "st_nlink":
                        return details.st_nlink + 1
                    return getattr(details, name)

            return Drifted()
        return details

    monkeypatch.setattr(os, "lstat", drifting_lstat)
    with pytest.raises(RuntimeError, match="path stat"):
        with sqlite_audit_image.acquire_sqlite_audit_set(
            {"source": database}
        ):
            drift = True


def test_audit_set_rechecks_full_held_descriptor_stat(
    tmp_path,
    monkeypatch,
):
    from scripts import sqlite_audit_image

    database = tmp_path / "source.db"
    _database(database)
    original_read = sqlite_audit_image._read_stable
    calls = 0

    def drifting_held_stat(descriptor):
        nonlocal calls
        details, payload = original_read(descriptor)
        calls += 1
        if calls == 1:
            return details, payload

        class Drifted:
            st_dev = details.st_dev
            st_ino = details.st_ino
            st_size = details.st_size
            st_mtime_ns = details.st_mtime_ns
            st_nlink = details.st_nlink + 1

        return Drifted(), payload

    monkeypatch.setattr(
        sqlite_audit_image,
        "_read_stable",
        drifting_held_stat,
    )
    with pytest.raises(RuntimeError, match="held image"):
        with sqlite_audit_image.acquire_sqlite_audit_set(
            {"source": database}
        ):
            pass


@pytest.mark.skipif(os.name == "nt", reason="POSIX hard-link semantics")
def test_audit_set_rejects_hard_link_count_change(tmp_path):
    from scripts.sqlite_audit_image import acquire_sqlite_audit_set

    database = tmp_path / "source.db"
    alias = tmp_path / "alias.db"
    _database(database)
    with pytest.raises(RuntimeError, match="path stat|held image"):
        with acquire_sqlite_audit_set({"source": database}):
            os.link(database, alias)


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")
def test_audit_set_rejects_final_symlink_to_same_inode(tmp_path):
    from scripts.sqlite_audit_image import acquire_sqlite_audit_set

    database = tmp_path / "source.db"
    parked = tmp_path / "parked.db"
    _database(database)
    with pytest.raises(RuntimeError, match="regular file|reparse|path"):
        with acquire_sqlite_audit_set({"source": database}):
            database.rename(parked)
            database.symlink_to(parked)


def test_audit_set_fails_closed_on_final_lstat_error(
    tmp_path,
    monkeypatch,
):
    from scripts import sqlite_audit_image

    database = tmp_path / "source.db"
    _database(database)
    resolved = database.resolve()
    original_lstat = os.lstat
    armed = False

    def guarded_lstat(path, *args, **kwargs):
        if armed and Path(path) == resolved:
            raise PermissionError("synthetic lstat denial")
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", guarded_lstat)
    with pytest.raises(
        (PermissionError, RuntimeError),
        match="lstat|denial|regular file|reparse",
    ):
        with sqlite_audit_image.acquire_sqlite_audit_set(
            {"source": database}
        ):
            armed = True
