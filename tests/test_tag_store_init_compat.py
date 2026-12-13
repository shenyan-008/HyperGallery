# PURPOSE: Lock idempotent additive upgrade of existing tag stores to the final schema.
# WHEN: Change initialize_tag_store or the compatibility DDL path.
# MAINTAIN: Use only tmp_path SQLite fixtures; never touch protected profiles.
# DO NOT: Open real profile databases or weaken the data-preservation assertions.

"""Existing tag store compatibility upgrade contract tests."""

import sqlite3
import sys
from pathlib import Path
import hashlib

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _create_legacy_store(path, source="wd", rows=3):
    """Build the F-library shape: source-checked file_tags, no rank column,
    no tag_store_changes table, no indexes (matches the real F stores)."""
    check = (
        f"source = '{source}'"
        if source != "user"
        else "source NOT IN ('wd','ram','scene')"
    )
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            "CREATE TABLE tags("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, "
            "created_time DATETIME DEFAULT CURRENT_TIMESTAMP);"
            "CREATE TABLE file_tags("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, file_id INTEGER NOT NULL, "
            "tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE, "
            "confidence INTEGER DEFAULT 0, source TEXT NOT NULL, "
            f"CONSTRAINT ck_file_tags_source CHECK ({check}), "
            "CONSTRAINT uq_file_tag_source UNIQUE(file_id, tag_id, source));"
            "CREATE TABLE tag_store_meta("
            "id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL);"
        )
        connection.execute("INSERT INTO tag_store_meta(id, generation) VALUES (1, 1)")
        for file_id in range(1, rows + 1):
            connection.execute(
                "INSERT INTO tags(name) VALUES (?)", (f"tag_{file_id}",)
            )
            connection.execute(
                "INSERT INTO file_tags(file_id, tag_id, confidence, source) "
                "VALUES (?,?,?,?)",
                (file_id, file_id, 500, source),
            )
        connection.commit()
    finally:
        connection.close()


def _store_state(path):
    connection = sqlite3.connect(path)
    try:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        columns = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info('file_tags')")
        }
        indexes = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='file_tags'"
            )
        }
        row_count = connection.execute("SELECT count(*) FROM file_tags").fetchone()[0]
        sample = connection.execute(
            "SELECT file_id, tag_id, confidence, source FROM file_tags ORDER BY id"
        ).fetchall()
        return tables, columns, indexes, row_count, sample
    finally:
        connection.close()


def test_legacy_store_is_upgraded_idempotently_without_data_loss(tmp_path):
    from models.database import initialize_tag_store

    store = tmp_path / "f_tags_wd.db"
    _create_legacy_store(store, source="wd", rows=3)
    before = _store_state(store)

    initialize_tag_store("wd", str(store))
    tables, columns, indexes, row_count, sample = _store_state(store)

    assert "tag_store_changes" in tables
    assert "rank" in columns
    for name in (
        "ix_file_tags_file_id",
        "ix_file_tags_tag_id",
        "ix_file_tags_source",
        "ix_file_tags_tag_id_file_id",
    ):
        assert name in indexes
    assert row_count == before[3]
    assert sample == before[4]

    # Second run must be a no-op and still pass.
    initialize_tag_store("wd", str(store))
    tables2, columns2, indexes2, row_count2, sample2 = _store_state(store)
    assert tables2 == tables
    assert columns2 == columns
    assert indexes2 == indexes
    assert row_count2 == row_count
    assert sample2 == sample

    # The final-schema validator must now accept the store.
    from models.database import _validate_final_tag_store_schema

    assert _validate_final_tag_store_schema("wd", str(store)) is None


def test_current_store_startup_is_read_only_and_preserves_nonempty_wal(tmp_path):
    """A valid store must not checkpoint its WAL merely because Gallery starts."""
    from models.database import initialize_tag_store

    store = tmp_path / "tags_wd.db"
    initialize_tag_store("wd", str(store))
    writer = sqlite3.connect(store)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("INSERT INTO tags(name) VALUES('wal-row')")
        writer.commit()
        wal = Path(str(store) + "-wal")
        assert wal.stat().st_size > 0
        before = (
            store.stat().st_size,
            store.stat().st_mtime_ns,
            wal.stat().st_size,
            hashlib.sha256(wal.read_bytes()).hexdigest(),
        )

        initialize_tag_store("wd", str(store))

        after = (
            store.stat().st_size,
            store.stat().st_mtime_ns,
            wal.stat().st_size,
            hashlib.sha256(wal.read_bytes()).hexdigest(),
        )
        assert after == before
    finally:
        writer.close()


def test_scene_store_gets_rank_and_scene_indexes(tmp_path):
    from models.database import initialize_tag_store

    store = tmp_path / "f_tags_scene.db"
    _create_legacy_store(store, source="scene", rows=2)

    initialize_tag_store("scene", str(store))
    tables, columns, indexes, row_count, sample = _store_state(store)

    assert "tag_store_changes" in tables
    assert "rank" in columns
    assert "ix_file_tags_scene_rank" in indexes
    assert "uq_file_tags_scene_file_rank" in indexes
    assert row_count == 2
    assert sample == _store_state(store)[4]

    from models.database import _validate_final_tag_store_schema

    assert _validate_final_tag_store_schema("scene", str(store)) is None


def test_fresh_store_creation_still_works(tmp_path):
    from models.database import initialize_tag_store

    store = tmp_path / "demo_tags_wd.db"
    initialize_tag_store("wd", str(store))
    tables, columns, indexes, _row_count, _sample = _store_state(store)

    assert {"tags", "file_tags", "tag_store_meta", "tag_store_changes"} <= tables
    assert "rank" in columns
    for name in (
        "ix_file_tags_file_id",
        "ix_file_tags_tag_id",
        "ix_file_tags_source",
        "ix_file_tags_tag_id_file_id",
    ):
        assert name in indexes


def test_quick_check_failure_aborts_without_partial_apply(tmp_path):
    from models.database import initialize_tag_store

    store = tmp_path / "f_tags_wd.db"
    _create_legacy_store(store, source="wd", rows=1)
    connection = sqlite3.connect(store)
    try:
        # Corrupt the schema so any quick_check must fail; nothing may be committed.
        connection.execute("PRAGMA writable_schema=ON")
        connection.execute("UPDATE sqlite_master SET sql='x' WHERE name='tags'")
        connection.commit()
    finally:
        connection.close()
    corrupted_bytes = store.read_bytes()

    with pytest.raises(Exception):
        initialize_tag_store("wd", str(store))

    # No partial apply: the store file must be byte-identical to the
    # pre-call (corrupted) state -- the rollback discarded all DDL.
    assert store.read_bytes() == corrupted_bytes
