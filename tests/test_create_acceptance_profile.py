# PURPOSE: Verify read-only cloning of a WAL-bearing Gallery profile for isolated acceptance.
# WHEN: Acceptance-copy logic or protected profile handling changes.
# MAINTAIN: Use synthetic SQLite and artifact files only; prove the source remains unchanged.
# DO NOT: Touch real Gallery profiles, inspect media, or permit destination overwrite.
import sqlite3

import pytest


def _database(path, *, files=False):
    with sqlite3.connect(path) as connection:
        if files:
            connection.execute(
                "CREATE TABLE files (id INTEGER PRIMARY KEY, relative_path TEXT, file_type TEXT)"
            )
            connection.executemany(
                "INSERT INTO files VALUES (?,?,?)",
                [(1, "one.jpg", "image"), (2, "two.jpg", "image")],
            )
        else:
            connection.execute("CREATE TABLE state (id INTEGER PRIMARY KEY)")


def test_create_acceptance_profile_backs_up_wal_and_excludes_transient_files(tmp_path):
    from scripts.create_acceptance_profile import create_acceptance_profile

    source = tmp_path / "source"
    library = tmp_path / "library"
    destination = tmp_path / "acceptance"
    source.mkdir()
    library.mkdir()
    (library / "one.jpg").write_bytes(b"")
    (library / "two.jpg").write_bytes(b"")
    for name in (
        "artifact_sig", "colors", "descriptions", "faces",
        "files", "settings", "tags", "thumbnails",
    ):
        _database(source / f"test_{name}.db", files=name == "files")
    (source / "test_features.parquet").write_bytes(b"vector-store")
    (source / "test_features.parquet.index").mkdir()
    (source / "test_features.parquet.index" / "current.json").write_bytes(b"{}")
    (source / ".search_pipeline.lock").write_text("stale", encoding="ascii")
    recycle = source / ".gallery-recycle" / "search" / "old"
    recycle.mkdir(parents=True)
    (recycle / "old.parquet").write_bytes(b"old")

    live = sqlite3.connect(source / "test_files.db")
    try:
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("UPDATE files SET relative_path='one.jpg' WHERE id=1")
        live.commit()
        result = create_acceptance_profile(
            source,
            library,
            destination,
            expected_files=2,
            expected_images=2,
            expected_databases=8,
        )
    finally:
        live.close()

    assert result["status"] == "ready"
    assert result["validation"]["database_count"] == 8
    assert len(result["database_backups"]) == 8
    assert not list(destination.glob("*.db-wal"))
    assert not (destination / ".search_pipeline.lock").exists()
    assert not (destination / ".gallery-recycle").exists()
    assert (destination / "test_features.parquet").read_bytes() == b"vector-store"
    with sqlite3.connect(destination / "test_files.db") as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert connection.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 2
    with pytest.raises(FileExistsError):
        create_acceptance_profile(
            source,
            library,
            destination,
            expected_files=2,
            expected_images=2,
            expected_databases=8,
        )
