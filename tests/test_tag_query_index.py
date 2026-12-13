# PURPOSE: Lock the exact-count tag query and explicit covering-index migration contract.
# WHEN: Run after changing the tag list query, file_tags indexes, or the index migration tool.
# MAINTAIN: Use temporary SQLite databases only and assert both data preservation and query plan.
# DO NOT: Open media, profile databases, or any protected original data.
import json
import sqlite3
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


INDEX_NAME = "ix_file_tags_tag_id_file_id"


def _create_existing_schema(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE tags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            created_time DATETIME
        );
        CREATE TABLE file_tags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id INTEGER NOT NULL,
            tag_id INTEGER NOT NULL,
            confidence INTEGER DEFAULT 0,
            source TEXT DEFAULT '',
            CONSTRAINT uq_file_tag_source UNIQUE (file_id, tag_id, source)
        );
        CREATE INDEX ix_file_tags_file_id ON file_tags(file_id);
        CREATE INDEX ix_file_tags_tag_id ON file_tags(tag_id);
        CREATE INDEX ix_file_tags_source ON file_tags(source);
        INSERT INTO tags(id, name) VALUES (1, 'feet'), (2, 'blue_hair'), (3, 'general');
        INSERT INTO file_tags(id, file_id, tag_id, confidence, source) VALUES
            (1, 10, 1, 900, 'wd'),
            (2, 10, 1, 800, 'ram'),
            (3, 11, 1, 700, 'wd'),
            (4, 12, 2, 600, 'scene');
        """
    )
    connection.commit()
    connection.close()


def _index_columns(path, name=INDEX_NAME):
    connection = sqlite3.connect(path)
    try:
        return [row[2] for row in connection.execute(f"PRAGMA index_info('{name}')")]
    finally:
        connection.close()


def _association_rows(path):
    connection = sqlite3.connect(path)
    try:
        return list(connection.execute(
            "SELECT id, file_id, tag_id, confidence, source FROM file_tags ORDER BY id"
        ))
    finally:
        connection.close()


def test_fresh_database_contains_tag_file_covering_index(tmp_path):
    from models.database import TagsBase

    engine = create_engine(f"sqlite:///{tmp_path / 'fresh.db'}")
    TagsBase.metadata.create_all(engine)

    indexes = {item["name"]: item["column_names"] for item in inspect(engine).get_indexes("file_tags")}
    assert indexes[INDEX_NAME] == ["tag_id", "file_id"]
    engine.dispose()


def test_tag_list_query_keeps_exact_distinct_file_semantics(tmp_path):
    from models.database import TagsBase
    from routes.tags import TAG_LIST_SQL

    database = tmp_path / "query.db"
    engine = create_engine(f"sqlite:///{database}")
    TagsBase.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO tags(id, name) VALUES (1, 'alpha'), (2, 'beta'), (3, 'zero')"
        ))
        connection.execute(text(
            "INSERT INTO file_tags(file_id, tag_id, confidence, source) VALUES "
            "(10, 1, 900, 'wd'), (10, 1, 800, 'ram'), "
            "(11, 1, 700, 'wd'), (12, 2, 600, 'scene')"
        ))
        rows = connection.execute(text(TAG_LIST_SQL)).all()

    assert [(row.id, row.name, row.file_count) for row in rows] == [
        (1, "alpha", 2),
        (2, "beta", 1),
        (3, "zero", 0),
    ]
    engine.dispose()


def test_tag_list_query_plan_uses_covering_index_without_distinct_temp_tree(tmp_path):
    from models.database import TagsBase
    from routes.tags import TAG_LIST_SQL

    database = tmp_path / "plan.db"
    engine = create_engine(f"sqlite:///{database}")
    TagsBase.metadata.create_all(engine)
    with engine.connect() as connection:
        details = [row[3] for row in connection.execute(text(f"EXPLAIN QUERY PLAN {TAG_LIST_SQL}"))]

    joined = "\n".join(details)
    assert f"USING COVERING INDEX {INDEX_NAME}" in joined
    assert "USE TEMP B-TREE FOR count(DISTINCT)" not in joined
    engine.dispose()


def test_model_store_query_counts_unique_covering_index_rows_directly(tmp_path):
    from models.database import TagsBase
    from routes.tags import MODEL_TAG_LIST_SQL, TAG_LIST_SQL

    database = tmp_path / "model-query.db"
    engine = create_engine(f"sqlite:///{database}")
    TagsBase.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO tags(id, name) VALUES (1, 'alpha'), (2, 'beta'), (3, 'zero')"
        ))
        connection.execute(text(
            "INSERT INTO file_tags(file_id, tag_id, confidence, source) VALUES "
            "(10, 1, 900, 'wd'), (11, 1, 800, 'wd'), (12, 2, 700, 'wd')"
        ))
        expected = connection.execute(text(TAG_LIST_SQL)).all()
        actual = connection.execute(text(MODEL_TAG_LIST_SQL)).all()
        details = [
            row[3]
            for row in connection.execute(
                text(f"EXPLAIN QUERY PLAN {MODEL_TAG_LIST_SQL}")
            )
        ]

    assert actual == expected
    assert "GROUP BY tag_id, file_id" not in MODEL_TAG_LIST_SQL
    assert f"USING COVERING INDEX {INDEX_NAME}" in "\n".join(details)
    engine.dispose()


def test_tag_endpoint_falls_back_to_exact_legacy_query_without_covering_index(
    monkeypatch, tmp_path,
):
    import routes.tags as tag_routes

    database = tmp_path / "legacy.db"
    _create_existing_schema(database)
    async_engine = create_async_engine(f"sqlite+aiosqlite:///{database}")
    factory = async_sessionmaker(async_engine, expire_on_commit=False)

    @asynccontextmanager
    async def fake_tags_db():
        async with factory() as session:
            yield session

    async def run():
        try:
            async with fake_tags_db() as session:
                return await tag_routes._query_tag_store(session, "wd")
        finally:
            await async_engine.dispose()

    result = asyncio.run(run())
    assert [(item["id"], item["source"], item["name"], item["file_count"]) for item in result] == [
        ("wd:2", "wd", "blue_hair", 1),
        ("wd:1", "wd", "feet", 2),
        ("wd:3", "wd", "general", 0),
    ]


def test_tag_file_query_orders_globally_before_frontend_pagination(tmp_path):
    from models.database import File, FilesBase
    from routes.tags import _tag_files_query

    engine = create_engine(f"sqlite:///{tmp_path / 'files.db'}")
    FilesBase.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(File.__table__.insert(), [
            {
                "id": 1, "absolute_path": "a", "relative_path": "a",
                "filename": "a", "extension": ".jpg", "size": 1,
                "file_type": "image", "modified_time": datetime(2024, 1, 1),
            },
            {
                "id": 2, "absolute_path": "b", "relative_path": "b",
                "filename": "b", "extension": ".jpg", "size": 1,
                "file_type": "image", "modified_time": datetime(2025, 1, 1),
            },
            {
                "id": 3, "absolute_path": "c", "relative_path": "c",
                "filename": "c", "extension": ".jpg", "size": 1,
                "file_type": "image", "modified_time": datetime(2025, 1, 1),
            },
        ])
        result = connection.execute(_tag_files_query([1, 2, 3])).scalars().all()

    assert result == [3, 2, 1]
    engine.dispose()


def test_explicit_index_tool_dry_run_apply_and_idempotency_preserve_rows(tmp_path):
    from scripts.create_tag_query_index import ensure_tag_query_index

    database = tmp_path / "existing.db"
    _create_existing_schema(database)
    original_rows = _association_rows(database)

    dry_evidence = tmp_path / "dry.json"
    dry_result = ensure_tag_query_index(database, dry_evidence, apply=False)
    assert dry_result["status"] == "planned"
    assert _index_columns(database) == []

    apply_evidence = tmp_path / "apply.json"
    apply_result = ensure_tag_query_index(database, apply_evidence, apply=True)
    assert apply_result["status"] == "created"
    assert _index_columns(database) == ["tag_id", "file_id"]
    assert _association_rows(database) == original_rows

    repeat_evidence = tmp_path / "repeat.json"
    repeat_result = ensure_tag_query_index(database, repeat_evidence, apply=True)
    assert repeat_result["status"] == "already_present"
    assert _association_rows(database) == original_rows

    for evidence in (dry_evidence, apply_evidence, repeat_evidence):
        saved = json.loads(evidence.read_text(encoding="utf-8"))
        assert saved["database"] == str(database.resolve())
        assert saved["index_name"] == INDEX_NAME


def test_explicit_index_tool_rejects_conflicting_index_definition(tmp_path):
    from scripts.create_tag_query_index import ensure_tag_query_index

    database = tmp_path / "conflict.db"
    _create_existing_schema(database)
    connection = sqlite3.connect(database)
    connection.execute(f"CREATE INDEX {INDEX_NAME} ON file_tags(file_id, tag_id)")
    connection.commit()
    connection.close()

    evidence = tmp_path / "conflict.json"
    with pytest.raises(RuntimeError, match="unexpected columns"):
        ensure_tag_query_index(database, evidence, apply=True)

    saved = json.loads(evidence.read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert _index_columns(database) == ["file_id", "tag_id"]
