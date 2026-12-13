# PURPOSE: Lock legacy tag migration and final source-store schema contracts. WHEN: Change tag persistence schemas or initialization. MAINTAIN: Use only temporary SQLite databases. DO NOT: Open protected profiles or perform real migrations.
"""Tag persistence schema contracts."""
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text, inspect
import sqlalchemy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _old_schema_engine(tmp_path):
    """A tags.db with the OLD file_tags schema: no confidence/source, unique (file_id, tag_id)."""
    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE tags(id INTEGER PRIMARY KEY, name TEXT)"))
        c.execute(text(
            "CREATE TABLE file_tags("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, file_id INTEGER NOT NULL, "
            "tag_id INTEGER NOT NULL, CONSTRAINT uq_file_tag UNIQUE(file_id, tag_id))"))
        c.execute(text("INSERT INTO file_tags(file_id, tag_id) VALUES (1, 10)"))
        c.execute(text("INSERT INTO file_tags(file_id, tag_id) VALUES (1, 11)"))
    return eng


def test_migration_adds_columns_and_rebuilds_constraint(tmp_path):
    from models.database import _migrate_file_tags_schema
    eng = _old_schema_engine(tmp_path)
    cols = [c['name'] for c in inspect(eng).get_columns('file_tags')]
    assert 'confidence' not in cols and 'source' not in cols

    _migrate_file_tags_schema(eng)

    cols = [c['name'] for c in inspect(eng).get_columns('file_tags')]
    assert 'confidence' in cols and 'source' in cols
    uqs = [set(u['column_names']) for u in inspect(eng).get_unique_constraints('file_tags')]
    assert {'file_id', 'tag_id', 'source'} in uqs
    assert {'file_id', 'tag_id'} not in uqs
    # existing rows preserved with defaults
    rows = list(eng.connect().execute(
        text("SELECT file_id, tag_id, confidence, source FROM file_tags ORDER BY tag_id")))
    assert rows == [(1, 10, 0, ''), (1, 11, 0, '')]
    eng.dispose()


def test_migration_is_idempotent(tmp_path):
    from models.database import _migrate_file_tags_schema
    eng = _old_schema_engine(tmp_path)
    _migrate_file_tags_schema(eng)
    _migrate_file_tags_schema(eng)  # must not error or alter data
    _migrate_file_tags_schema(eng)
    rows = list(eng.connect().execute(text("SELECT file_id, tag_id FROM file_tags ORDER BY tag_id")))
    assert rows == [(1, 10), (1, 11)]
    eng.dispose()


def test_same_tag_from_multiple_sources_allowed_exact_dup_rejected(tmp_path):
    from models.database import _migrate_file_tags_schema
    eng = _old_schema_engine(tmp_path)
    _migrate_file_tags_schema(eng)
    # old (1,10) is now source='' ; adding (1,10,'wd') must be allowed (different source)
    with eng.begin() as c:
        c.execute(text("INSERT INTO file_tags(file_id, tag_id, confidence, source) VALUES (1, 10, 800, 'wd')"))
    n = eng.connect().execute(
        text("SELECT COUNT(*) FROM file_tags WHERE file_id=1 AND tag_id=10")).scalar()
    assert n == 2
    # exact duplicate (same source) must be rejected
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with eng.begin() as c:
            c.execute(text("INSERT INTO file_tags(file_id, tag_id, confidence, source) VALUES (1, 10, 1, 'wd')"))
    eng.dispose()


def test_fresh_db_from_model_has_source_in_unique_key(tmp_path):
    from models.database import TagsBase
    eng = create_engine(f"sqlite:///{tmp_path / 'fresh.db'}")
    TagsBase.metadata.create_all(eng)
    uqs = [set(u['column_names']) for u in inspect(eng).get_unique_constraints('file_tags')]
    assert {'file_id', 'tag_id', 'source'} in uqs  # create_all bakes the new constraint
    rank = next(
        column for column in inspect(eng).get_columns('file_tags')
        if column['name'] == 'rank'
    )
    assert rank['nullable'] is True
    eng.dispose()


def test_explicit_source_schema_upgrade_preserves_existing_associations(tmp_path):
    import sqlite3

    from models.database import _validate_final_tag_store_schema
    from scripts.migrate_tag_aggregate import _apply_source_schema

    database = tmp_path / "wd.db"
    connection = sqlite3.connect(database)
    try:
        connection.executescript(
            "CREATE TABLE tags(id INTEGER PRIMARY KEY,name TEXT NOT NULL UNIQUE);"
            "CREATE TABLE file_tags("
            "id INTEGER PRIMARY KEY,file_id INTEGER NOT NULL,tag_id INTEGER NOT NULL,"
            "confidence INTEGER DEFAULT 0,source TEXT NOT NULL,"
            "CHECK(source = 'wd'),UNIQUE(file_id,tag_id,source));"
            "CREATE TABLE tag_store_meta("
            "id INTEGER PRIMARY KEY CHECK(id=1),generation INTEGER NOT NULL);"
            "INSERT INTO tag_store_meta VALUES(1,7);"
            "INSERT INTO tags VALUES(1,'tag');"
            "INSERT INTO file_tags VALUES(9,10,1,875,'wd');"
        )
        connection.commit()
    finally:
        connection.close()

    _apply_source_schema(database, "wd")

    connection = sqlite3.connect(database)
    try:
        assert connection.execute(
            "SELECT id,file_id,tag_id,confidence,source,rank FROM file_tags"
        ).fetchall() == [(9, 10, 1, 875, "wd", None)]
        assert connection.execute(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        ).fetchone() == (7,)
        assert connection.execute(
            "SELECT COUNT(*) FROM tag_store_changes"
        ).fetchone() == (0,)
    finally:
        connection.close()
    assert _validate_final_tag_store_schema("wd", str(database)) is None
