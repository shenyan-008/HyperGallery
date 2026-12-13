# PURPOSE: Lock physical tag-store isolation contracts. WHEN: Change tag database paths, schemas, routing, or cache generations. MAINTAIN: Use temporary numeric-only SQLite stores. DO NOT: Open protected profile databases.
"""Contracts for physically isolated WD, RAM, Scene, and user tag stores."""

import os
import sqlite3
import sys
import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi import Response
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _configure_paths(monkeypatch, tmp_path):
    import config

    stores_dir = tmp_path / "profile_tag_stores"
    paths = {
        "wd": stores_dir / "profile_tags_wd.db",
        "ram": stores_dir / "profile_tags_ram.db",
        "scene": stores_dir / "profile_tags_scene.db",
        "user": stores_dir / "profile_tags_user.db",
    }
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores_dir), raising=False)
    monkeypatch.setattr(config, "TAGS_WD_DB_PATH", str(paths["wd"]), raising=False)
    monkeypatch.setattr(config, "TAGS_RAM_DB_PATH", str(paths["ram"]), raising=False)
    monkeypatch.setattr(config, "TAGS_SCENE_DB_PATH", str(paths["scene"]), raising=False)
    monkeypatch.setattr(config, "TAGS_USER_DB_PATH", str(paths["user"]), raising=False)
    monkeypatch.setattr(
        config,
        "TAGS_AGGREGATE_DB_PATH",
        str(stores_dir / "profile_tags_all.db"),
        raising=False,
    )
    return paths


def test_source_paths_and_qualified_keys_fail_closed(tmp_path, monkeypatch):
    from services.tag_store import (
        TAG_STORE_SOURCES,
        format_tag_key,
        parse_tag_key,
        tag_store_path,
    )

    expected = _configure_paths(monkeypatch, tmp_path)
    assert TAG_STORE_SOURCES == ("wd", "ram", "scene", "user")
    resolved = {source: tag_store_path(source) for source in TAG_STORE_SOURCES}
    assert resolved == {source: os.path.abspath(path) for source, path in expected.items()}
    assert len(set(resolved.values())) == 4

    import config

    assert config.TAGS_AGGREGATE_DB_PATH == os.path.abspath(
        tmp_path / "profile_tag_stores" / "profile_tags_all.db"
    )
    for invalid in ("", "WD", "unknown", None):
        with pytest.raises(ValueError):
            tag_store_path(invalid)
    assert format_tag_key("scene", 42) == "scene:42"
    assert parse_tag_key("scene:42") == ("scene", 42)
    for invalid in ("42", "scene:", "scene:0", "unknown:1", "wd:not-a-number"):
        with pytest.raises(ValueError):
            parse_tag_key(invalid)


@pytest.mark.parametrize(
    ("store_source", "accepted_source", "rejected_source"),
    [
        ("wd", "wd", "ram"),
        ("ram", "ram", "scene"),
        ("scene", "scene", "wd"),
        ("user", "user", "wd"),
    ],
)
def test_source_store_schema_rejects_cross_source_sql(
    tmp_path, store_source, accepted_source, rejected_source
):
    from models.database import initialize_tag_store

    database = tmp_path / f"{store_source}.db"
    initialize_tag_store(store_source, str(database))
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("INSERT INTO tags(id, name) VALUES (1, 'tag')")
        connection.execute(
            "INSERT INTO file_tags(file_id, tag_id, confidence, source) VALUES (1, 1, 900, ?)",
            (accepted_source,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO file_tags(file_id, tag_id, confidence, source) VALUES (2, 1, 800, ?)",
                (rejected_source,),
            )
        connection.rollback()
    finally:
        connection.close()


def test_user_store_accepts_non_model_sources_and_change_record_is_transactional(tmp_path):
    from models.database import initialize_tag_store
    import services.tag_store as tag_store
    from services.tag_store import record_tag_store_change
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    database = tmp_path / "user.db"
    initialize_tag_store("user", str(database))
    engine = create_engine(f"sqlite:///{database}")
    session = sessionmaker(bind=engine)()
    try:
        session.execute(text("INSERT INTO tags(id, name) VALUES (1, 'manual')"))
        session.execute(text(
            "INSERT INTO file_tags(file_id, tag_id, confidence, source) "
            "VALUES (1, 1, 1000, 'llm')"
        ))
        assert session.execute(text(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        )).one() == (0,)
        record_tag_store_change(
            session,
            source="user",
            kind="replace_files",
            file_ids=(1,),
            tag_ids=(1,),
        )
        session.rollback()
        assert session.execute(text(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        )).one() == (0,)
        record_tag_store_change(
            session,
            source="user",
            kind="replace_files",
            file_ids=(1,),
            tag_ids=(1,),
        )
        session.commit()
        assert session.execute(text(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        )).one() == (1,)
        assert session.execute(text(
            "SELECT COUNT(*) FROM tag_store_changes"
        )).scalar_one() == 1
        assert not hasattr(tag_store, "bump_tag_store_generation")
        assert not hasattr(tag_store, "bump_tag_store_generation_async")
    finally:
        session.close()
        engine.dispose()


def test_user_route_writers_commit_complete_change_records(tmp_path, monkeypatch):
    import routes.tags as tag_routes
    import models.database as database_models
    from models.database import (
        DescBase,
        File,
        FileDescription,
        FilesBase,
        initialize_tag_store,
    )
    from sqlalchemy import create_engine
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.orm import sessionmaker

    user_database = tmp_path / "user.db"
    files_database = tmp_path / "files.db"
    descriptions_database = tmp_path / "descriptions.db"
    initialize_tag_store("user", str(user_database))

    files_engine = create_engine(f"sqlite:///{files_database}")
    FilesBase.metadata.create_all(files_engine)
    files_session = sessionmaker(bind=files_engine)()
    try:
        files_session.add(File(
            id=1,
            absolute_path="X:/numeric/1.jpg",
            relative_path="1.jpg",
            filename="1.jpg",
            extension=".jpg",
            size=1,
            file_type="image",
        ))
        files_session.commit()
    finally:
        files_session.close()
        files_engine.dispose()

    desc_engine = create_engine(f"sqlite:///{descriptions_database}")
    DescBase.metadata.create_all(desc_engine)
    desc_session = sessionmaker(bind=desc_engine)()
    try:
        desc_session.add(FileDescription(file_id=1, content="numeric fixture"))
        desc_session.commit()
    finally:
        desc_session.close()
        desc_engine.dispose()

    user_async_engine = create_async_engine(f"sqlite+aiosqlite:///{user_database}")
    files_async_engine = create_async_engine(f"sqlite+aiosqlite:///{files_database}")
    desc_async_engine = create_async_engine(
        f"sqlite+aiosqlite:///{descriptions_database}"
    )
    user_factory = async_sessionmaker(user_async_engine, expire_on_commit=False)
    files_factory = async_sessionmaker(files_async_engine, expire_on_commit=False)
    desc_factory = async_sessionmaker(desc_async_engine, expire_on_commit=False)

    @asynccontextmanager
    async def user_db(source):
        assert source == "user"
        async with user_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    @asynccontextmanager
    async def files_db():
        async with files_factory() as session:
            yield session

    @asynccontextmanager
    async def descriptions_db():
        async with desc_factory() as session:
            yield session

    monkeypatch.setattr(tag_routes, "get_tag_db", user_db)
    monkeypatch.setattr(tag_routes, "get_db", files_db)
    monkeypatch.setattr(database_models, "get_desc_db", descriptions_db)
    from services import llm_description
    monkeypatch.setattr(llm_description, "_call_llm_text", lambda _prompt: '["auto"]')
    scheduled_sources = []
    monkeypatch.setattr(
        tag_routes,
        "_schedule_tag_stats_after_commit",
        lambda source: scheduled_sources.append(source),
    )
    tag_routes.invalidate_tags_cache()

    async def run():
        created = await tag_routes.create_tag(tag_routes.TagCreate(name="manual"))
        key = created["id"]
        await tag_routes.rename_tag(key, tag_routes.TagRename(name="renamed"))
        request = tag_routes.FileTagRequest(file_id=1, tag_name="renamed")
        await tag_routes.add_file_tag(request)
        assert (await tag_routes.add_file_tag(request))["status"] == "already_exists"
        await tag_routes.remove_file_tag(request)
        await tag_routes.delete_tag(key)
        await tag_routes.auto_tag_file(1)
        await user_async_engine.dispose()
        await files_async_engine.dispose()
        await desc_async_engine.dispose()

    asyncio.run(run())

    assert scheduled_sources == ["user", "user", "user", "user", "user", "user"]

    connection = sqlite3.connect(user_database)
    try:
        rows = connection.execute(
            "SELECT generation,kind,payload_json FROM tag_store_changes "
            "ORDER BY generation,part_index"
        ).fetchall()
        assert [row[:2] for row in rows] == [
            (1, "sync_tags"),
            (2, "sync_tags"),
            (3, "replace_files"),
            (4, "replace_files"),
            (5, "sync_tags"),
            (6, "replace_files"),
        ]
        payloads = [json.loads(row[2]) for row in rows]
        assert payloads[0]["tag_ids"] == [1]
        assert payloads[1]["tag_ids"] == [1]
        assert payloads[2]["file_ids"] == [1]
        assert payloads[3]["file_ids"] == [1]
        assert payloads[4]["tag_ids"] == [1]
        assert payloads[5]["file_ids"] == [1]
        assert payloads[5]["tag_ids"] == [2]
        assert connection.execute(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        ).fetchone() == (6,)
    finally:
        connection.close()


def test_deleted_file_cleanup_records_delete_event_per_changed_store(
    tmp_path, monkeypatch
):
    import models.database as database_models
    from models.database import initialize_tag_store
    from services.initializer import _delete_file_tags_from_source_stores

    paths = _configure_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(database_models, "_tag_engines", {})
    monkeypatch.setattr(database_models, "_tag_session_factories", {})
    for source, path in paths.items():
        initialize_tag_store(source, str(path))
        connection = sqlite3.connect(path)
        try:
            connection.execute("INSERT INTO tags(id,name) VALUES (1,?)", (source,))
            row_source = source if source != "user" else "llm"
            connection.execute(
                "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) "
                "VALUES (9,1,800,?,NULL)",
                (row_source,),
            )
            connection.commit()
        finally:
            connection.close()

    assert _delete_file_tags_from_source_stores((9,)) == {
        "wd": 1, "ram": 1, "scene": 1, "user": 1,
    }
    for source, path in paths.items():
        connection = sqlite3.connect(path)
        try:
            assert connection.execute("SELECT COUNT(*) FROM file_tags").fetchone() == (0,)
            assert connection.execute(
                "SELECT generation,kind,payload_json FROM tag_store_changes"
            ).fetchone()[:2] == (1, "delete_files")
            payload = json.loads(connection.execute(
                "SELECT payload_json FROM tag_store_changes"
            ).fetchone()[0])
            assert payload == {"source": source, "file_ids": [9], "tag_ids": []}
        finally:
            connection.close()


def test_new_source_stores_have_final_schema_and_scene_only_rank_indexes(tmp_path):
    from models.database import initialize_tag_store

    scene_indexes = {
        "ix_file_tags_scene_rank",
        "uq_file_tags_scene_file_rank",
    }
    for source in ("wd", "ram", "scene", "user"):
        database = tmp_path / f"{source}.db"
        initialize_tag_store(source, str(database))
        connection = sqlite3.connect(database)
        try:
            columns = {
                row[1]: row for row in connection.execute("PRAGMA table_info('file_tags')")
            }
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            indexes = {
                row[0]: row[1] for row in connection.execute(
                    "SELECT name, sql FROM sqlite_master "
                    "WHERE type='index' AND tbl_name='file_tags'"
                )
            }
            assert columns["rank"][3] == 0
            assert {"tag_store_meta", "tag_store_changes"} <= tables
            if source == "scene":
                assert scene_indexes <= set(indexes)
                assert all(" WHERE source = 'scene' AND rank IS NOT NULL" in indexes[name]
                           for name in scene_indexes)
            else:
                assert scene_indexes.isdisjoint(indexes)
        finally:
            connection.close()


def test_existing_nonempty_store_missing_final_schema_fails_without_ddl(tmp_path):
    from models.database import initialize_tag_store

    database = tmp_path / "wd.db"
    connection = sqlite3.connect(database)
    try:
        connection.executescript(
            """
            CREATE TABLE tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_time DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE file_tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
                confidence INTEGER DEFAULT 0,
                source TEXT NOT NULL,
                CONSTRAINT ck_file_tags_source CHECK (source = 'wd'),
                CONSTRAINT uq_file_tag_source UNIQUE(file_id, tag_id, source)
            );
            CREATE TABLE tag_store_meta (
                id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL
            );
            INSERT INTO tag_store_meta(id, generation) VALUES (1, 7);
            CREATE INDEX ix_file_tags_file_id ON file_tags(file_id);
            CREATE INDEX ix_file_tags_tag_id ON file_tags(tag_id);
            CREATE INDEX ix_file_tags_source ON file_tags(source);
            CREATE INDEX ix_file_tags_tag_id_file_id ON file_tags(tag_id, file_id);
            INSERT INTO tags(id, name) VALUES (1, 'existing');
            INSERT INTO file_tags(file_id, tag_id, confidence, source)
            VALUES (10, 1, 900, 'wd');
            """
        )
        connection.commit()
    finally:
        connection.close()

    before = database.read_bytes()
    with pytest.raises(RuntimeError, match="tag_aggregate_migration_required"):
        initialize_tag_store("wd", str(database))
    assert database.read_bytes() == before

    connection = sqlite3.connect(database)
    try:
        columns = {row[1] for row in connection.execute("PRAGMA table_info('file_tags')")}
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "rank" not in columns
        assert "tag_store_changes" not in tables
        assert connection.execute(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        ).fetchone() == (7,)
    finally:
        connection.close()


def test_record_tag_store_change_is_atomic_complete_and_source_bound(tmp_path):
    from models.database import initialize_tag_store
    from services.tag_store import record_tag_store_change
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    database = tmp_path / "wd.db"
    initialize_tag_store("wd", str(database))
    engine = create_engine(f"sqlite:///{database}")
    session = sessionmaker(bind=engine)()
    try:
        file_ids = tuple(range(5000, 0, -1))
        generation = record_tag_store_change(
            session,
            source="wd",
            kind="replace_files",
            file_ids=file_ids,
        )
        assert generation == 1
        rows = session.execute(text(
            "SELECT generation,part_index,part_count,kind,payload_json "
            "FROM tag_store_changes ORDER BY part_index"
        )).all()
        assert [(row[0], row[1], row[2], row[3]) for row in rows] == [
            (1, 0, 2, "replace_files"),
            (1, 1, 2, "replace_files"),
        ]
        payloads = [json.loads(row[4]) for row in rows]
        assert all(payload["source"] == "wd" for payload in payloads)
        assert all(len(payload["file_ids"]) + len(payload["tag_ids"]) <= 4096
                   for payload in payloads)
        assert payloads[0]["file_ids"] + payloads[1]["file_ids"] == list(range(1, 5001))
        session.rollback()
        assert session.execute(text(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        )).one() == (0,)
        assert session.execute(text("SELECT COUNT(*) FROM tag_store_changes")).scalar_one() == 0

        assert record_tag_store_change(
            session,
            source="wd",
            kind="replace_files",
            file_ids=(3, 1, 2),
        ) == 1
        session.commit()
        assert session.execute(text(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        )).one() == (1,)

        for kwargs in (
            {"source": "wd", "kind": "replace_files", "file_ids": ()},
            {"source": "wd", "kind": "replace_files", "file_ids": (1, 1)},
            {"source": "wd", "kind": "sync_tags", "file_ids": (1,)},
            {"source": "wd", "kind": "unknown", "file_ids": (1,)},
            {"source": "ram", "kind": "replace_files", "file_ids": (1,)},
        ):
            with pytest.raises((ValueError, RuntimeError)):
                record_tag_store_change(session, **kwargs)
        session.rollback()
        assert session.execute(text(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        )).one() == (1,)
        assert session.execute(text("SELECT COUNT(*) FROM tag_store_changes")).scalar_one() == 1
    finally:
        session.close()
        engine.dispose()


def test_record_tag_store_change_async_commits_with_generation(tmp_path):
    from models.database import initialize_tag_store
    from services.tag_store import record_tag_store_change_async
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    database = tmp_path / "scene.db"
    initialize_tag_store("scene", str(database))

    async def run():
        engine = create_async_engine(f"sqlite+aiosqlite:///{database}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with factory() as session:
                assert await record_tag_store_change_async(
                    session,
                    source="scene",
                    kind="replace_files",
                    file_ids=(9, 4),
                ) == 1
                await session.commit()
            async with factory() as session:
                assert (await session.execute(text(
                    "SELECT generation FROM tag_store_meta WHERE id=1"
                ))).one() == (1,)
                assert (await session.execute(text(
                    "SELECT COUNT(*) FROM tag_store_changes"
                ))).scalar_one() == 1
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_tag_policy_audit_distinguishes_user_row_sources(tmp_path):
    from models.database import initialize_tag_store
    from scripts.audit_tag_policy import source_store_summary

    database = tmp_path / "user.db"
    initialize_tag_store("user", str(database))
    connection = sqlite3.connect(database)
    try:
        connection.execute("INSERT INTO tags(id,name) VALUES(1,'manual')")
        connection.executemany(
            "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) "
            "VALUES (1,1,900,?,NULL)",
            [("user",), ("llm",)],
        )
        connection.commit()
    finally:
        connection.close()

    two_sources = source_store_summary(database, "user")
    connection = sqlite3.connect(database)
    try:
        connection.execute("DELETE FROM file_tags WHERE source='llm'")
        connection.commit()
    finally:
        connection.close()
    one_source = source_store_summary(database, "user")

    assert two_sources["association_count"] == 2
    assert one_source["association_count"] == 1
    assert two_sources["association_sha256"] != one_source["association_sha256"]


def test_tag_policy_immutable_summary_matches_default_without_source_sidecars(
    tmp_path,
):
    from models.database import initialize_tag_store
    from scripts.audit_tag_policy import source_store_summary

    databases = [
        tmp_path / "normal-wd.db",
        tmp_path / "immutable-wd.db",
    ]
    for database in databases:
        initialize_tag_store("wd", str(database))
        connection = sqlite3.connect(database)
        try:
            connection.execute(
                "INSERT INTO tags(id,name,created_time) "
                "VALUES(1,'tag','2026-01-01 00:00:00')"
            )
            connection.execute(
                "INSERT INTO file_tags"
                "(file_id,tag_id,confidence,source,rank) "
                "VALUES(1,1,900,'wd',NULL)"
            )
            connection.commit()
        finally:
            connection.close()

    expected = source_store_summary(databases[0], "wd")
    immutable = databases[1]
    assert not Path(str(immutable) + "-wal").exists()
    assert not Path(str(immutable) + "-shm").exists()
    actual = source_store_summary(immutable, "wd", immutable=True)

    assert actual == expected
    assert not Path(str(immutable) + "-wal").exists()
    assert not Path(str(immutable) + "-shm").exists()


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("null_confidence", "NULL confidence"),
        ("non_scene_rank", "non-scene source contains ranked rows"),
        ("incomplete_change", "change generation is incomplete"),
    ],
)
def test_tag_policy_audit_rejects_noncanonical_source_state(tmp_path, case, message):
    from models.database import initialize_tag_store
    from scripts.audit_tag_policy import source_store_summary

    database = tmp_path / f"{case}.db"
    initialize_tag_store("wd", str(database))
    connection = sqlite3.connect(database)
    try:
        connection.execute("INSERT INTO tags(id,name) VALUES(1,'tag')")
        if case == "null_confidence":
            connection.execute(
                "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) "
                "VALUES(1,1,NULL,'wd',NULL)"
            )
        elif case == "non_scene_rank":
            connection.execute(
                "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) "
                "VALUES(1,1,900,'wd',1)"
            )
        else:
            connection.execute("UPDATE tag_store_meta SET generation=1 WHERE id=1")
            connection.execute(
                "INSERT INTO tag_store_changes"
                "(generation,part_index,part_count,kind,payload_json) "
                "VALUES(1,0,2,'replace_files','{}')"
            )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(RuntimeError, match=message):
        source_store_summary(database, "wd")


def test_tag_api_merges_fenced_snapshot_with_source_qualified_ids(monkeypatch):
    import routes.tags as tag_routes
    class Token:
        cache_identity = ("stable",)

    rows = [
        {"store_source": "wd", "source_tag_id": 1, "name": "feet",
         "created_time": None, "file_count": 2},
        {"store_source": "ram", "source_tag_id": 1, "name": "accessory",
         "created_time": None, "file_count": 1},
        {"store_source": "scene", "source_tag_id": 1, "name": "airfield",
         "created_time": None, "file_count": 1},
        {"store_source": "user", "source_tag_id": 1, "name": "manual",
         "created_time": None, "file_count": 1},
    ]
    monkeypatch.setattr(
        tag_routes, "read_tag_list_snapshot", lambda _policy: (rows, Token())
    )
    tag_routes.invalidate_tags_cache()
    response = asyncio.run(tag_routes.get_all_tags())
    assert isinstance(response, Response)
    result = json.loads(response.body)
    assert [(item["id"], item["source"], item["file_count"]) for item in result] == [
        ("wd:1", "wd", 2),
        ("ram:1", "ram", 1),
        ("scene:1", "scene", 1),
        ("user:1", "user", 1),
    ]


def test_tag_api_caches_complete_serialized_response_by_view_revision(monkeypatch):
    import routes.tags as tag_routes

    identities = [("revision-1",)]
    query_calls = []
    render_calls = []

    class Token:
        def __init__(self, identity):
            self.cache_identity = identity

    rows = [
        {"store_source": source, "source_tag_id": 1,
         "name": f"{source}-tag", "created_time": None, "file_count": 1}
        for source in ("wd", "ram", "scene", "user")
    ]

    def query_snapshot(_policy):
        query_calls.append(identities[0])
        return rows, Token(identities[0])

    def current_revision():
        return Token(identities[0])

    def localized(source, name, lang):
        return {
            "display_name": f"{lang}-{source}",
            "display_name_en": name,
            "display_name_zh": f"中文-{source}",
            "category_key": "general" if source != "user" else "user",
            "category_en": "General" if source != "user" else "User / LLM",
            "category_zh": "通用" if source != "user" else "用户 / LLM",
        }

    original_render = JSONResponse.render

    def counted_render(self, content):
        render_calls.append(content)
        return original_render(self, content)

    monkeypatch.setattr(tag_routes, "read_tag_list_snapshot", query_snapshot)
    monkeypatch.setattr(tag_routes, "read_tag_view_revision", current_revision)
    monkeypatch.setattr(tag_routes, "localized_tag_fields", localized)
    monkeypatch.setattr(JSONResponse, "render", counted_render)
    tag_routes.invalidate_tags_cache()

    first = asyncio.run(tag_routes.get_all_tags())
    second = asyncio.run(tag_routes.get_all_tags())

    assert isinstance(first, Response)
    assert isinstance(second, Response)
    assert first.media_type == "application/json"
    assert second.media_type == "application/json"
    assert first.body == second.body
    assert len(json.loads(first.body)) == 4
    assert query_calls == [("revision-1",)]
    assert len(render_calls) == 1

    identities[0] = ("revision-2",)
    third = asyncio.run(tag_routes.get_all_tags())
    assert isinstance(third, Response)
    assert third.body == first.body
    assert query_calls == [("revision-1",), ("revision-2",)]
    assert len(render_calls) == 2

    tag_routes._tags_cache["_all_:zh:750:750:5"] = (
        "not-bytes",
        tag_routes._time.time(),
        identities[0],
    )
    recovered = asyncio.run(tag_routes.get_all_tags())
    assert isinstance(recovered, Response)
    assert json.loads(recovered.body)
    assert query_calls == [
        ("revision-1",), ("revision-2",), ("revision-2",),
    ]
    assert len(render_calls) == 3


def _create_legacy_tag_database(path):
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            """
            CREATE TABLE tags (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, created_time DATETIME
            );
            CREATE TABLE file_tags (
                id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, tag_id INTEGER NOT NULL,
                confidence INTEGER, source TEXT
            );
            INSERT INTO tags VALUES
                (1, 'wd-tag', '2026-01-01'),
                (2, 'ram-tag', '2026-01-02'),
                (3, 'scene-tag', '2026-01-03'),
                (4, 'manual-tag', '2026-01-04'),
                (5, 'zero-tag', '2026-01-05');
            INSERT INTO file_tags VALUES
                (1, 10, 1, 900, 'wd'),
                (2, 11, 2, 800, 'ram'),
                (3, 12, 3, 700, 'scene'),
                (4, 13, 4, 1000, 'user'),
                (5, 14, 4, 950, 'llm');
            """
        )
        connection.commit()
    finally:
        connection.close()


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_migration_dry_run_then_apply_splits_without_overwriting_legacy(tmp_path):
    from scripts.migrate_tag_source_databases import migrate_tag_source_databases

    legacy = tmp_path / "profile_tags.db"
    _create_legacy_tag_database(legacy)
    legacy_sha = _sha256(legacy)
    dry_evidence = tmp_path / "dry.json"
    dry = migrate_tag_source_databases(
        legacy, tmp_path, "profile", dry_evidence, apply=False
    )
    final_dir = tmp_path / "profile_tag_stores"
    assert dry["status"] == "planned"
    assert not final_dir.exists()
    assert _sha256(legacy) == legacy_sha

    apply_evidence = tmp_path / "apply.json"
    applied = migrate_tag_source_databases(
        legacy, tmp_path, "profile", apply_evidence, apply=True
    )
    assert applied["status"] == "published"
    assert set(applied["stores"]) == {"wd", "ram", "scene", "user"}
    assert all(
        len(applied["stores"][source]["association_sha256"]) == 64
        and applied["stores"][source]["orphan_count"] == 0
        for source in applied["stores"]
    )
    expected = {
        "wd": [(10, "wd-tag", "wd")],
        "ram": [(11, "ram-tag", "ram")],
        "scene": [(12, "scene-tag", "scene")],
        "user": [(13, "manual-tag", "user"), (14, "manual-tag", "llm")],
    }
    for source, expected_rows in expected.items():
        database = final_dir / f"profile_tags_{source}.db"
        connection = sqlite3.connect(database)
        try:
            rows = connection.execute(
                "SELECT f.file_id, t.name, f.source FROM file_tags f "
                "JOIN tags t ON t.id=f.tag_id ORDER BY f.id"
            ).fetchall()
            assert rows == expected_rows
            assert connection.execute("PRAGMA quick_check").fetchone() == ("ok",)
            wrong = connection.execute(
                "SELECT COUNT(*) FROM file_tags WHERE source IN ('wd','ram','scene') "
                "AND source <> ?",
                (source,),
            ).fetchone()[0]
            assert wrong == 0
        finally:
            connection.close()
    user = sqlite3.connect(final_dir / "profile_tags_user.db")
    try:
        assert user.execute(
            "SELECT name FROM tags WHERE id=5"
        ).fetchone() == ("zero-tag",)
    finally:
        user.close()
    assert _sha256(legacy) == legacy_sha

    from scripts.audit_tag_source_split import audit_tag_source_split

    audit = audit_tag_source_split(final_dir, "profile", legacy_database=legacy)
    assert audit["status"] == "ok"
    assert audit["legacy_equivalence"] == "ok"

    with pytest.raises(FileExistsError):
        migrate_tag_source_databases(
            legacy, tmp_path, "profile", tmp_path / "repeat.json", apply=True
        )


def test_audit_rejects_every_cross_store_source():
    from scripts.audit_tag_source_split import _wrong_source_count

    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE file_tags (source TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO file_tags(source) VALUES (?)",
            [("wd",), ("ram",), ("scene",), ("user",)],
        )
        assert _wrong_source_count(connection, "wd") == 3
        assert _wrong_source_count(connection, "user") == 3
    finally:
        connection.close()


def test_audit_cli_uses_approved_database_directory_interface(tmp_path):
    from scripts.audit_tag_source_split import _parse_args

    args = _parse_args([
        "--database-dir", str(tmp_path),
        "--profile", "profile",
        "--legacy-database", str(tmp_path / "profile_tags.db"),
        "--artifact-signatures", str(tmp_path / "profile_artifact_sig.db"),
        "--evidence-json", str(tmp_path / "audit.json"),
    ])
    assert args.database_dir == tmp_path
