# PURPOSE: Prove NAS bootstrap validates an existing complete profile without rewriting it.
# WHEN: Existing Gallery profile state is mounted into the NAS App container.
# MAINTAIN: Use synthetic SQLite databases and filenames only; assert zero database writes.
# DO NOT: Contact a NAS, start Docker, inspect media contents, or create fallback databases.
import sqlite3

import pytest


def _files_database(path, rows):
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE files (id INTEGER PRIMARY KEY, absolute_path TEXT UNIQUE NOT NULL, "
            "relative_path TEXT UNIQUE NOT NULL, file_type TEXT NOT NULL)"
        )
        connection.executemany("INSERT INTO files VALUES (?, ?, ?, ?)", rows)


def test_prepare_existing_data_validates_without_changing_paths_or_bytes(tmp_path):
    from deploy.nas.nas_existing_data_bootstrap import prepare_existing_data

    source = tmp_path / "library"
    data = tmp_path / "data"
    source.mkdir()
    data.mkdir()
    (source / "folder").mkdir()
    (source / "one.jpg").touch()
    (source / "folder" / "two.jpg").touch()
    database = data / "test_files.db"
    _files_database(database, [
        (7, r"E:\old\one.jpg", "one.jpg", "image"),
        (11, r"E:\old\folder\two.jpg", r"folder\two.jpg", "image"),
    ])

    original = database.read_bytes()
    result = prepare_existing_data(
        source, data, "test", expected_files=2, expected_images=2
    )

    assert result["database_count"] == 1
    assert result["file_count"] == 2
    assert result["validated"] is True
    assert database.read_bytes() == original
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT id, absolute_path, relative_path FROM files ORDER BY id"
        ).fetchall() == [
            (7, r"E:\old\one.jpg", "one.jpg"),
            (11, r"E:\old\folder\two.jpg", r"folder\two.jpg"),
        ]
    assert not (data / "backups").exists()
    assert not (data / ".gallery-nas-bootstrap-v1.json").exists()


def test_prepare_existing_data_stops_before_writes_when_source_is_incomplete(tmp_path):
    from deploy.nas.nas_existing_data_bootstrap import NasBootstrapError, prepare_existing_data

    source = tmp_path / "library"
    data = tmp_path / "data"
    source.mkdir()
    data.mkdir()
    database = data / "test_files.db"
    _files_database(database, [(1, "/old/missing.jpg", "missing.jpg", "image")])
    original = database.read_bytes()

    try:
        prepare_existing_data(source, data, "test")
    except NasBootstrapError as error:
        assert "missing" in str(error).lower()
    else:
        raise AssertionError("incomplete source must be rejected")

    assert database.read_bytes() == original
    assert not (data / "backups").exists()


def test_prepare_existing_data_rejects_empty_profile_even_when_requested(tmp_path):
    from deploy.nas.nas_existing_data_bootstrap import NasBootstrapError, prepare_existing_data

    source = tmp_path / "library"
    data = tmp_path / "data"
    source.mkdir()
    data.mkdir()

    with pytest.raises(NasBootstrapError, match="not found"):
        prepare_existing_data(source, data, "test", require_existing=False)


def test_prepare_existing_data_rejects_unwritable_data_directory(tmp_path, monkeypatch):
    from deploy.nas import nas_existing_data_bootstrap as bootstrap

    source = tmp_path / "library"
    data = tmp_path / "data"
    source.mkdir()
    data.mkdir()
    (source / "one.jpg").touch()
    _files_database(
        data / "test_files.db",
        [(1, "/old/one.jpg", "one.jpg", "image")],
    )
    monkeypatch.setattr(bootstrap.os, "access", lambda _path, _mode: False)

    with pytest.raises(bootstrap.NasBootstrapError, match="not writable"):
        bootstrap.prepare_existing_data(source, data, "test")


def test_prepare_existing_data_reads_valid_live_wal_without_rewriting_it(tmp_path):
    from deploy.nas.nas_existing_data_bootstrap import prepare_existing_data

    source = tmp_path / "library"
    data = tmp_path / "data"
    source.mkdir()
    data.mkdir()
    (source / "one.jpg").touch()
    database = data / "test_files.db"
    _files_database(database, [(7, "/old/one.jpg", "one.jpg", "image")])

    connection = sqlite3.connect(database)
    assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    connection.execute("CREATE TABLE runtime_marker (value TEXT NOT NULL)")
    connection.execute("INSERT INTO runtime_marker VALUES ('persisted')")
    connection.commit()
    wal = data / "test_files.db-wal"
    assert wal.stat().st_size > 0
    before = {path.name: path.read_bytes() for path in (database, wal)}

    result = prepare_existing_data(
        source, data, "test", expected_files=1, expected_images=1
    )

    assert result["validated"] is True
    assert result["live_wal"] is True
    assert {path.name: path.read_bytes() for path in (database, wal)} == before
    connection.close()
