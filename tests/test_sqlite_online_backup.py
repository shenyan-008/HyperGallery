# PURPOSE: Verify protected SQLite backups are consistent and never overwritten.
# WHEN: Change the test-profile backup helper or full-library acceptance workflow.
# MAINTAIN: Use temporary numeric rows only and verify source immutability.
# DO NOT: Open profile databases, restore snapshots, or delete repository data.
import sqlite3
import os
from pathlib import Path

import pytest


def test_sqlite_online_backup_is_consistent_and_refuses_overwrite(tmp_path):
    from scripts.sqlite_online_backup import backup_database

    source = tmp_path / "source.db"
    destination = tmp_path / "backups" / "snapshot.db"
    connection = sqlite3.connect(source)
    connection.execute("CREATE TABLE values_table (value INTEGER NOT NULL)")
    connection.executemany("INSERT INTO values_table VALUES (?)", [(1,), (2,), (3,)])
    connection.commit()
    connection.close()

    result = backup_database(source, destination)

    copied = sqlite3.connect(f"file:{destination.as_posix()}?mode=ro", uri=True)
    try:
        assert copied.execute("SELECT SUM(value) FROM values_table").fetchone()[0] == 6
        assert copied.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        copied.close()
    assert result["quick_check"] == "ok"
    assert result["size_bytes"] > 0
    with pytest.raises(FileExistsError):
        backup_database(source, destination)


def test_sqlite_online_backup_immutable_source_creates_no_source_sidecars(
    tmp_path,
):
    from scripts.sqlite_online_backup import backup_database

    source = tmp_path / "frozen-source.db"
    destination = tmp_path / "backups" / "immutable-snapshot.db"
    connection = sqlite3.connect(source)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            "CREATE TABLE values_table (value INTEGER NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO values_table VALUES (?)",
            [(10,), (20,), (30,)],
        )
        connection.commit()
    finally:
        connection.close()
    assert not Path(str(source) + "-wal").exists()
    assert not Path(str(source) + "-shm").exists()
    before = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in tmp_path.iterdir()
    }

    result = backup_database(
        source,
        destination,
        immutable_source=True,
    )

    after = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in tmp_path.iterdir()
        if path.is_file()
    }
    assert after == before
    assert not Path(str(source) + "-wal").exists()
    assert not Path(str(source) + "-shm").exists()
    with sqlite3.connect(destination) as copied:
        assert copied.execute(
            "SELECT SUM(value) FROM values_table"
        ).fetchone() == (60,)
    assert result["quick_check"] == "ok"


def test_sqlite_online_backup_safe_destination_rejects_preconnect_replacement(
    tmp_path,
    monkeypatch,
):
    from scripts.sqlite_online_backup import backup_database

    source = tmp_path / "source.db"
    protected = tmp_path / "protected.db"
    destination = tmp_path / "scratch" / "scene.db"
    for database, value in ((source, 10), (protected, 99)):
        connection = sqlite3.connect(database)
        try:
            connection.execute(
                "CREATE TABLE values_table (value INTEGER NOT NULL)"
            )
            connection.execute("INSERT INTO values_table VALUES (?)", (value,))
            connection.commit()
        finally:
            connection.close()
    protected_hash = protected.read_bytes()
    replacement = tmp_path / "protected-hardlink.db"
    try:
        os.link(protected, replacement)
    except OSError as exc:
        pytest.skip(f"hard links unavailable: {exc}")

    real_connect = sqlite3.connect

    def replacing_connect(database, *args, **kwargs):
        if Path(database) == destination:
            try:
                os.replace(replacement, destination)
            except OSError as exc:
                raise RuntimeError(
                    "open destination identity blocked replacement"
                ) from exc
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", replacing_connect)
    guard_calls = []
    with pytest.raises((RuntimeError, OSError), match="identity|replacement"):
        backup_database(
            source,
            destination,
            immutable_source=True,
            exclusive_destination=True,
            destination_guard=lambda *_args: guard_calls.append(True),
        )

    assert guard_calls == []
    assert protected.read_bytes() == protected_hash
    with real_connect(protected) as connection:
        assert connection.execute(
            "SELECT value FROM values_table"
        ).fetchone() == (99,)
