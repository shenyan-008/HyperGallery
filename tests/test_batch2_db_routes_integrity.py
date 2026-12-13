# PURPOSE: Pure-sync integrity tests for Batch 2 (Core DB, FTS5, Browse/Search/Timeline/Favorites/Tags & Services).
# WHEN: Run after changing any Batch 2 models, services, or routes.
# MAINTAIN: Pure-sync tests only (no asyncio.run socketpair hang in Windows sandbox); isolated tmp_path DBs only.
# DO NOT: Touch production databases (database/f, database/photos) or real user photos.
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import types

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_coro(coro):
    """Drive an async coroutine synchronously without spawning an asyncio event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class _SyncAsAsyncConnection:
    def __init__(self, conn):
        self._conn = conn

    async def exec_driver_sql(self, statement, parameters=None):
        if parameters is None:
            return self._conn.exec_driver_sql(statement)
        return self._conn.exec_driver_sql(statement, parameters)


class _SyncAsAsyncSession:
    """Wrap a real sync SQLAlchemy Session so async routes execute real SQLite SQL synchronously."""

    def __init__(self, session):
        self._session = session

    async def execute(self, statement, params=None):
        if params is None:
            return self._session.execute(statement)
        return self._session.execute(statement, params)

    async def flush(self):
        self._session.flush()

    async def commit(self):
        self._session.commit()

    async def rollback(self):
        self._session.rollback()

    async def delete(self, instance):
        self._session.delete(instance)

    def add(self, instance):
        self._session.add(instance)

    def begin_nested(self):
        nested = self._session.begin_nested()

        class _AsyncNested:
            async def __aenter__(self):
                nested.__enter__()
                return nested

            async def __aexit__(self, exc_type, exc, tb):
                return nested.__exit__(exc_type, exc, tb)

        return _AsyncNested()

    async def connection(self):
        return _SyncAsAsyncConnection(self._session.connection())


def _async_session_cm(sync_engine):
    factory = sessionmaker(bind=sync_engine, expire_on_commit=False)

    @asynccontextmanager
    async def _cm():
        session = factory()
        try:
            yield _SyncAsAsyncSession(session)
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    return _cm


def _reset_database_globals(monkeypatch):
    import models.database as mdb

    for name in (
        "_files_engine", "_files_session_factory", "_files_async_engine", "_files_async_factory",
        "_faces_engine", "_faces_session_factory", "_faces_async_engine", "_faces_async_factory",
        "_desc_engine", "_desc_session_factory", "_desc_async_engine", "_desc_async_factory",
        "_colors_engine", "_colors_session_factory", "_colors_async_engine", "_colors_async_factory",
    ):
        monkeypatch.setattr(mdb, name, None)
    monkeypatch.setattr(mdb, "_tag_engines", {})
    monkeypatch.setattr(mdb, "_tag_session_factories", {})
    monkeypatch.setattr(mdb, "_tag_async_engines", {})
    monkeypatch.setattr(mdb, "_tag_async_factories", {})


def _configure_temp_profile(tmp_path, monkeypatch, *, profile="batch2"):
    import config
    from services import view_cache
    from services.tag_aggregate import close_tag_aggregate_resources

    db_dir = tmp_path / "db"
    src_dir = tmp_path / "src"
    stores_dir = db_dir / f"{profile}_tag_stores"
    db_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "CURRENT_PROFILE", profile, raising=False)
    monkeypatch.setattr(config, "DATABASE_PROFILE", profile, raising=False)
    monkeypatch.setattr(config, "SOURCE_DIR", str(src_dir), raising=False)
    monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir), raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(db_dir / f"{profile}_files.db"), raising=False)
    monkeypatch.setattr(config, "FACES_DB_PATH", str(db_dir / f"{profile}_faces.db"), raising=False)
    monkeypatch.setattr(config, "DESCRIPTIONS_DB_PATH", str(db_dir / f"{profile}_descriptions.db"), raising=False)
    monkeypatch.setattr(config, "COLORS_DB_PATH", str(db_dir / f"{profile}_colors.db"), raising=False)
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", str(db_dir / f"{profile}_thumbnails.db"), raising=False)
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(db_dir / f"{profile}_settings.db"), raising=False)
    monkeypatch.setattr(config, "LEGACY_TAGS_DB_PATH", str(db_dir / f"{profile}_tags.db"), raising=False)
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores_dir), raising=False)
    monkeypatch.setattr(config, "TAGS_AGGREGATE_DB_PATH", str(stores_dir / f"{profile}_tags_all.db"), raising=False)
    for src in ("wd", "ram", "scene", "user"):
        monkeypatch.setattr(
            config, f"TAGS_{src.upper()}_DB_PATH", str(stores_dir / f"{profile}_tags_{src}.db"), raising=False
        )
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(db_dir / f"{profile}_artifact_sig.db"), raising=False)
    monkeypatch.setattr(
        config,
        "SIG_DB_PATHS",
        {
            "thumbnail": str(db_dir / f"{profile}_thumb_sig.db"),
            "tags_wd": str(db_dir / f"{profile}_tag_sig.db"),
            "tags_ram": str(db_dir / f"{profile}_tag_sig.db"),
            "scene": str(db_dir / f"{profile}_tag_sig.db"),
            "face": str(db_dir / f"{profile}_face_sig.db"),
            "search": str(db_dir / f"{profile}_search_sig.db"),
            "color": str(db_dir / f"{profile}_color_sig.db"),
        },
        raising=False,
    )
    monkeypatch.setenv("AISMART_VIEW_CACHE_DIR", str(db_dir / "view_cache"))
    view_cache.reset_for_tests()
    close_tag_aggregate_resources()
    _reset_database_globals(monkeypatch)
    return db_dir, src_dir, stores_dir


# ════════════════════════════════════════════════════
# 1. SQLite reliability, PRAGMAs, URI escaping & DB maintenance
# ════════════════════════════════════════════════════

def test_sqlite_busy_timeout_and_synchronous_normal(tmp_path, monkeypatch):
    import models.database as mdb
    from models.file_info import sync_metadata_to_db

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        with eng.connect() as conn:
            assert int(conn.execute(text("PRAGMA busy_timeout")).scalar()) == 30000
            assert str(conn.execute(text("PRAGMA journal_mode")).scalar()).lower() == "wal"
            assert int(conn.execute(text("PRAGMA synchronous")).scalar()) == 1

        executed_sql = []

        def _trace(_conn, _cursor, statement, *_args):
            executed_sql.append(statement)

        event.listen(eng, "before_cursor_execute", _trace)
        try:
            sync_metadata_to_db([
                {
                    "absolute_path": str(tmp_path / "src" / "a.jpg"),
                    "relative_path": "a.jpg",
                    "filename": "a.jpg",
                    "extension": ".jpg",
                    "size": 100,
                    "file_sha512": "abc",
                    "width": 100,
                    "height": 100,
                    "resolution": 10000,
                    "created_time": datetime(2025, 1, 1),
                    "modified_time": datetime(2025, 1, 2),
                    "file_type": "image",
                }
            ])
        finally:
            event.remove(eng, "before_cursor_execute", _trace)

        assert not any("SYNCHRONOUS = OFF" in sql.upper() for sql in executed_sql)
        assert not any("SYNCHRONOUS=OFF" in sql.upper() for sql in executed_sql)
        with eng.connect() as conn:
            assert int(conn.execute(text("PRAGMA synchronous")).scalar()) == 1
    finally:
        eng.dispose()


def test_sqlite_readonly_uri_escapes_special_chars_and_opens_real_db(tmp_path):
    from models.database import sqlite_readonly_uri
    from services.tag_store import sqlite_readonly_uri as ts_uri
    from services.tag_aggregate import _sqlite_readonly_uri as ta_uri
    from services.tag_stats_inplace import _sqlite_readonly_uri as tsi_uri
    from services.job_monitor import _sqlite_readonly_uri as jm_uri
    from services.view_warmup import _sqlite_readonly_uri as vw_uri

    synthetic = str(tmp_path / "dir#1" / "q?mark" / "pct%20name" / "db.sqlite")
    for fn in (sqlite_readonly_uri, ts_uri, ta_uri, tsi_uri, jm_uri, vw_uri):
        uri = fn(synthetic)
        assert uri.startswith("file:")
        assert uri.endswith("?mode=ro")
        body = uri[:-len("?mode=ro")]
        assert "%23" in body and "#" not in body
        assert "%3F" in body and "?" not in body
        assert "%2520" in body

    # Real SQLite open + ATTACH in a directory containing '#' and '%20'
    special_dir = tmp_path / "dir#1" / "sub%20name"
    special_dir.mkdir(parents=True)
    db_file = special_dir / "test#db%1.db"
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE items(val INTEGER)")
        conn.execute("INSERT INTO items VALUES (77)")
        conn.commit()

    ro_uri = sqlite_readonly_uri(db_file)
    ro_conn = sqlite3.connect(ro_uri, uri=True, timeout=5)
    try:
        assert ro_conn.execute("SELECT val FROM items").fetchone() == (77,)
    finally:
        ro_conn.close()

    mem = sqlite3.connect(":memory:", uri=True)
    try:
        mem.execute("ATTACH DATABASE ? AS ext", (ro_uri,))
        assert mem.execute("SELECT val FROM ext.items").fetchone() == (77,)
    finally:
        mem.close()


def test_initialize_tag_stores_empty_dir_and_partial_set(tmp_path, monkeypatch):
    import models.database as mdb

    _db_dir, _src_dir, stores_dir = _configure_temp_profile(tmp_path, monkeypatch)
    # Pre-existing EMPTY TAG_STORES_DIR must initialize cleanly instead of failing
    stores_dir.mkdir(parents=True, exist_ok=True)
    mdb.initialize_tag_stores()
    for src in ("wd", "ram", "scene", "user"):
        assert (stores_dir / f"batch2_tags_{src}.db").is_file()

    # Removing one of four stores must still fail closed
    (stores_dir / "batch2_tags_ram.db").unlink()
    with pytest.raises(RuntimeError, match="tag_source_store_set_incomplete: ram"):
        mdb.initialize_tag_stores()


def test_rebuild_folder_table_clears_when_zero_active_files_and_timeline_excludes(tmp_path, monkeypatch):
    import models.database as mdb
    from models.database import File, Folder, TimelineStat

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        session = mdb.get_session()
        try:
            session.add_all([
                File(
                    absolute_path=str(tmp_path / "src" / "a" / "1.jpg"),
                    relative_path=os.path.join("a", "1.jpg"),
                    filename="1.jpg", extension=".jpg", size=10, file_type="image",
                    modified_time=datetime(2024, 5, 10), is_excluded=0,
                ),
                File(
                    absolute_path=str(tmp_path / "src" / "a" / "2.jpg"),
                    relative_path=os.path.join("a", "2.jpg"),
                    filename="2.jpg", extension=".jpg", size=10, file_type="image",
                    modified_time=datetime(2023, 3, 10), is_excluded=1,
                ),
                File(
                    absolute_path=str(tmp_path / "src" / "a" / "3.jpg"),
                    relative_path=os.path.join("a", "3.jpg"),
                    filename="3.jpg", extension=".jpg", size=10, file_type="image",
                    modified_time=None, is_excluded=1,
                ),
            ])
            session.commit()
        finally:
            session.close()

        mdb.rebuild_folder_table()
        mdb.rebuild_timeline_stats()
        session = mdb.get_session()
        try:
            folders = session.query(Folder).all()
            assert [(f.path, f.file_count) for f in folders] == [("a", 1)]
            stats = session.query(TimelineStat).all()
            assert [(s.year, s.month, s.file_count) for s in stats] == [(2024, 5, 1)]
            # Now exclude the last remaining active file
            session.query(File).update({File.is_excluded: 1})
            session.commit()
        finally:
            session.close()

        mdb.rebuild_folder_table()
        session = mdb.get_session()
        try:
            assert session.query(Folder).count() == 0
        finally:
            session.close()
    finally:
        eng.dispose()


# ════════════════════════════════════════════════════
# 2. FTS5 External-Content Integrity & Initializer Cleanup
# ════════════════════════════════════════════════════

def test_init_db_populates_fts5_via_docsize_and_detects_same_length_rename(tmp_path, monkeypatch):
    import models.database as mdb
    from models.database import File

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        # Insert rows directly without populating FTS5 -> docsize is 0 while SELECT FROM files_fts is >0
        session = mdb.get_session()
        try:
            session.add(File(
                id=1,
                absolute_path=str(tmp_path / "src" / "alpha_001.jpg"),
                relative_path="alpha_001.jpg",
                filename="alpha_001.jpg",
                extension=".jpg",
                size=10,
                file_type="image",
            ))
            session.commit()
        finally:
            session.close()

        with eng.connect() as conn:
            assert conn.execute(text("SELECT COUNT(*) FROM files_fts_docsize")).scalar() == 0

        # Running init_db() must detect docsize == 0 and populate FTS5
        mdb.init_db()
        with eng.connect() as conn:
            assert conn.execute(text("SELECT COUNT(*) FROM files_fts_docsize")).scalar() == 1
            hits = conn.execute(
                text("SELECT rowid FROM files_fts WHERE filename MATCH '\"alpha_001\"'")
            ).fetchall()
            assert [r[0] for r in hits] == [1]

        # Same-length rename must be detected and rebuilt cleanly
        with eng.begin() as conn:
            conn.execute(text("UPDATE files SET filename = 'bravo_002.jpg' WHERE id = 1"))
        mdb.update_fts_for_files([1])
        with eng.connect() as conn:
            old_hits = conn.execute(
                text("SELECT rowid FROM files_fts WHERE filename MATCH '\"alpha_001\"'")
            ).fetchall()
            new_hits = conn.execute(
                text("SELECT rowid FROM files_fts WHERE filename MATCH '\"bravo_002\"'")
            ).fetchall()
            assert old_hits == []
            assert [r[0] for r in new_hits] == [1]
            conn.execute(text("INSERT INTO files_fts(files_fts) VALUES ('integrity-check')"))
    finally:
        eng.dispose()


def test_initializer_cleanup_fts_before_delete_person_resync_and_warning_resilience(
    tmp_path, monkeypatch, caplog
):
    import models.database as mdb
    from models.database import File, Face, Person, FileDescription, FileColor
    from services import initializer

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        session = mdb.get_session()
        try:
            session.add_all([
                File(id=1, absolute_path=str(tmp_path / "src" / "del_one.jpg"),
                     relative_path="del_one.jpg", filename="del_one.jpg",
                     extension=".jpg", size=10, file_type="image"),
                File(id=2, absolute_path=str(tmp_path / "src" / "keep_two.jpg"),
                     relative_path="keep_two.jpg", filename="keep_two.jpg",
                     extension=".jpg", size=10, file_type="image"),
                File(id=3, absolute_path=str(tmp_path / "src" / "del_unindexed.jpg"),
                     relative_path="del_unindexed.jpg", filename="del_unindexed.jpg",
                     extension=".jpg", size=10, file_type="image"),
            ])
            session.commit()
            # Index ONLY files 1 and 2 (leave file 3 unindexed to verify mixed delete safety!)
            session.execute(text(
                "INSERT INTO files_fts(rowid, filename) VALUES (1, 'del_one.jpg'), (2, 'keep_two.jpg')"
            ))
            session.commit()
        finally:
            session.close()

        # Seed faces.db with two persons:
        # Person 1 has face 10 (file 1, cover, det=0.99) and face 11 (file 2, det=0.80)
        # Person 2 has only face 12 (file 1, cover)
        face_session = mdb.get_faces_session()
        try:
            p1 = Person(id=1, name="Alice", cover_face_id=10, face_count=2)
            p2 = Person(id=2, name="Bob", cover_face_id=12, face_count=1)
            face_session.add_all([p1, p2])
            face_session.flush()
            face_session.add_all([
                Face(id=10, file_id=1, person_id=1, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10,
                     det_score=0.99, embedding=b"\x00" * 16),
                Face(id=11, file_id=2, person_id=1, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10,
                     det_score=0.80, embedding=b"\x00" * 16),
                Face(id=12, file_id=1, person_id=2, bbox_x1=20, bbox_y1=20, bbox_x2=30, bbox_y2=30,
                     det_score=0.95, embedding=b"\x00" * 16),
            ])
            face_session.commit()
        finally:
            face_session.close()

        colors_session = mdb.get_colors_session()
        try:
            colors_session.add(FileColor(file_id=1, dominant_colors='[{"hex":"#FF0000","h":0,"s":100,"l":50,"pct":100}]'))
            colors_session.commit()
        finally:
            colors_session.close()

        # Simulate descriptions.db failure -> must log WARNING and STILL clean colors, faces, FTS, files
        monkeypatch.setattr(mdb, "get_desc_session", lambda: (_ for _ in ()).throw(RuntimeError("desc boom")))
        monkeypatch.setattr(initializer, "_cleanup_thumbnails", lambda _paths: None)

        session = mdb.get_session()
        try:
            with caplog.at_level(logging.WARNING, logger="services.initializer"):
                deleted = initializer._cleanup_deleted_files(session, ["del_one.jpg", "del_unindexed.jpg"])
            assert sorted(deleted) == [1, 3]
        finally:
            session.close()

        assert any("descriptions.db" in rec.message for rec in caplog.records)

        # Verify FTS5 has NO ghost rowids and passes integrity-check
        with eng.connect() as conn:
            docsize_ids = [r[0] for r in conn.execute(text("SELECT id FROM files_fts_docsize")).fetchall()]
            assert docsize_ids == [2]
            assert conn.execute(
                text("SELECT rowid FROM files_fts WHERE filename MATCH '\"del_one\"'")
            ).fetchall() == []
            assert conn.execute(
                text("SELECT rowid FROM files_fts WHERE filename MATCH '\"keep_two\"'")
            ).fetchall() == [(2,)]
            conn.execute(text("INSERT INTO files_fts(files_fts) VALUES ('integrity-check')"))

        # Verify Person counts & cover_face_id resynced
        face_session = mdb.get_faces_session()
        try:
            p1 = face_session.query(Person).filter_by(id=1).one()
            p2 = face_session.query(Person).filter_by(id=2).one()
            assert p1.face_count == 1
            assert p1.cover_face_id == 11
            assert p2.face_count == 0
            assert p2.cover_face_id is None
        finally:
            face_session.close()

        # Verify colors.db was still cleaned despite descriptions.db error
        colors_session = mdb.get_colors_session()
        try:
            assert colors_session.query(FileColor).count() == 0
        finally:
            colors_session.close()
    finally:
        eng.dispose()


# ════════════════════════════════════════════════════
# 3. Chunked IN (...) > 1000 IDs across initializer & routes
# ════════════════════════════════════════════════════

def test_chunked_in_over_1100_ids_initializer_and_routes(tmp_path, monkeypatch):
    import asyncio
    import models.database as mdb
    from models.database import File, FileDescription, FileColor
    import routes.favorites as fav_routes
    import routes.gallery as gallery_routes
    import routes.search as search_routes
    import routes.tags as tag_routes
    from services import initializer

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    desc_eng = mdb.get_desc_engine()
    try:
        n_active = 1105
        n_excluded = 5
        total_rows = n_active + n_excluded
        rows = [
            {
                "id": i,
                "absolute_path": str(tmp_path / "src" / f"photo_{i:04d}.jpg"),
                "relative_path": f"photo_{i:04d}.jpg",
                "filename": f"photo_{i:04d}.jpg",
                "extension": ".jpg",
                "size": 100 + i,
                "file_type": "image",
                "modified_time": datetime(2025, 1, 1, 0, i % 60),
                "is_excluded": 1 if i > n_active else 0,
                "is_favorite": 0,
            }
            for i in range(1, total_rows + 1)
        ]
        with eng.begin() as conn:
            conn.execute(File.__table__.insert(), rows)
            conn.execute(text(
                "INSERT INTO files_fts(rowid, filename) SELECT id, filename FROM files"
            ))
        with desc_eng.begin() as conn:
            conn.execute(
                FileDescription.__table__.insert(),
                [{"file_id": i, "content": f"needle description {i}"} for i in range(1, total_rows + 1)],
            )

        fake_files_db = _async_session_cm(eng)
        fake_desc_db = _async_session_cm(desc_eng)

        async def _no_enrich(files):
            return files

        async def _sync_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        monkeypatch.setattr(fav_routes, "get_db", fake_files_db)
        monkeypatch.setattr(fav_routes, "enrich_gallery_files_with_colors", _no_enrich)
        monkeypatch.setattr(fav_routes, "_schedule_tag_directory_file_change", lambda _ids: None)
        monkeypatch.setattr(gallery_routes, "get_db", fake_files_db)
        monkeypatch.setattr(gallery_routes, "enrich_gallery_files_with_colors", _no_enrich)
        monkeypatch.setattr(search_routes, "get_db", fake_files_db)
        monkeypatch.setattr(search_routes, "enrich_gallery_files_with_colors", _no_enrich)
        monkeypatch.setattr(mdb, "get_desc_db", fake_desc_db)
        monkeypatch.setattr(tag_routes, "get_db", fake_files_db)
        monkeypatch.setattr(tag_routes, "enrich_gallery_files_with_colors", _no_enrich)
        monkeypatch.setattr(asyncio, "to_thread", _sync_to_thread)

        all_ids = list(range(1, total_rows + 1))

        # 1) Favorites batch operations with > 1100 IDs
        res_fav = _run_coro(fav_routes.batch_favorite(fav_routes.BatchIdsRequest(file_ids=all_ids)))
        assert res_fav["updated"] == total_rows
        fav_list = _run_coro(fav_routes.get_favorites(page=1, per_page=200, sort_by="filename", sort_order="asc"))
        assert fav_list["total"] == n_active  # excluded rows filtered out!
        res_unfav = _run_coro(fav_routes.batch_unfavorite(fav_routes.BatchIdsRequest(file_ids=all_ids)))
        assert res_unfav["updated"] == total_rows

        # 2) Gallery with > 1100 person_file_ids
        async def _fake_person_ids(_pid):
            return all_ids

        monkeypatch.setattr(gallery_routes, "_person_file_ids", _fake_person_ids)
        gallery_routes.invalidate_gallery_cache()
        g_res = _run_coro(gallery_routes.get_gallery(
            folder="", tag="", person_id=1, favorite=0, page=1, per_page=200,
            sort_by="filename", sort_order="asc", timeline="", cursor=None,
            defer_total=False, file_type="", extensions="",
            wd_min="0.75", ram_min="0.75", scene_top_k="5",
        ))
        assert g_res["total"] == n_active
        assert len(g_res["files"]) == 200

        # 3) Search description with > 1100 matching IDs
        s_desc = _run_coro(search_routes.search_files(
            q="needle", type="description", page=1, per_page=200, sort_by="filename", sort_order="asc"
        ))
        assert s_desc["total"] == n_active
        assert len(s_desc["files"]) == 200

        # 4) Search filename via FTS5 subquery with > 1100 matches (no huge IN list!)
        s_fts = _run_coro(search_routes._build_async_search(
            _SyncAsAsyncSession(mdb.get_session()), "photo_", "filename"
        ))
        with eng.connect() as conn:
            fts_rows = conn.execute(s_fts).scalars().all()
        assert len(fts_rows) == n_active

        # 5) Tags /tags/{key}/files with > 1100 IDs
        monkeypatch.setattr(
            tag_routes,
            "read_tag_files_snapshot",
            lambda source, tid, **_kw: (
                ({"store_source": source, "source_tag_id": tid, "name": "test_tag", "created_time": None}, all_ids),
                object(),
            ),
        )
        monkeypatch.setattr(tag_routes, "tag_view_token_is_current", lambda _tok: True)
        monkeypatch.setattr(
            tag_routes,
            "localized_tag_fields",
            lambda _s, n, _l: {"display_name": n, "display_name_en": n, "display_name_zh": n,
                               "category_key": "general", "category_en": "General", "category_zh": "通用"},
        )
        t_res = _run_coro(tag_routes.get_tag_files("wd:1"))
        assert t_res["total"] == n_active
        assert len(t_res["files"]) == n_active

        # 6) Initializer cleanup with > 1100 deleted paths
        monkeypatch.setattr(initializer, "_cleanup_thumbnails", lambda _paths: None)
        session = mdb.get_session()
        try:
            deleted = initializer._cleanup_deleted_files(session, [f"photo_{i:04d}.jpg" for i in all_ids])
            assert len(deleted) == total_rows
        finally:
            session.close()
        with eng.connect() as conn:
            assert conn.execute(text("SELECT COUNT(*) FROM files")).scalar() == 0
            assert conn.execute(text("SELECT COUNT(*) FROM files_fts_docsize")).scalar() == 0
    finally:
        eng.dispose()
        desc_eng.dispose()


# ════════════════════════════════════════════════════
# 4. is_excluded filtering & tag schema-without-column contract
# ════════════════════════════════════════════════════

def test_tag_aggregate_and_stats_inplace_is_excluded_and_legacy_schema_compat(tmp_path, monkeypatch):
    import config
    from models.database import initialize_tag_store
    from services import tag_aggregate as ta
    from services import tag_stats_inplace as tsi

    def _setup_case(case_dir: Path, *, with_is_excluded: bool):
        db_dir = case_dir / "db"
        stores = db_dir / "tag_stores"
        stores.mkdir(parents=True)
        files_db = db_dir / "files.db"
        with sqlite3.connect(files_db) as con:
            if with_is_excluded:
                con.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, file_type TEXT NOT NULL, is_excluded INTEGER NOT NULL DEFAULT 0)")
                con.executemany("INSERT INTO files VALUES (?,?,?)", [(1, "image", 0), (2, "image", 1)])
            else:
                con.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, file_type TEXT NOT NULL)")
                con.executemany("INSERT INTO files VALUES (?,?)", [(1, "image"), (2, "image")])
        paths = {}
        for src in ("wd", "ram", "scene", "user"):
            p = stores / f"tags_{src}.db"
            initialize_tag_store(src, str(p))
            paths[src] = p
        with sqlite3.connect(paths["wd"]) as con:
            con.execute("INSERT INTO tags(id, name) VALUES (1, 'sky')")
            con.executemany(
                "INSERT INTO file_tags(file_id, tag_id, confidence, source, rank) VALUES (?,?,?,?,?)",
                [(1, 1, 900, "wd", None), (2, 1, 900, "wd", None)],
            )
            con.commit()
        monkeypatch.setattr(config, "DATABASE_PROFILE", "photos", raising=False)
        monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir), raising=False)
        monkeypatch.setattr(config, "DATABASE_PATH", str(files_db), raising=False)
        monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores), raising=False)
        monkeypatch.setattr(config, "TAGS_AGGREGATE_DB_PATH", str(stores / "tags_all.db"), raising=False)
        for src, p in paths.items():
            monkeypatch.setattr(config, f"TAGS_{src.upper()}_DB_PATH", str(p), raising=False)
        ta.close_tag_aggregate_resources()
        tsi.invalidate()

    # Case A: files table HAS is_excluded -> file 2 must be filtered out
    _setup_case(tmp_path / "with_col", with_is_excluded=True)
    rows, _tok = ta.read_tag_list_snapshot()
    wd_row = next(r for r in rows if r["store_source"] == "wd" and r["source_tag_id"] == 1)
    assert wd_row["file_count"] == 1
    assert ta.read_tag_file_ids_snapshot("wd", 1)[0] == [1]

    assert tsi.build_tag_stats()["published"] is True
    stats = {item["id"]: item for item in tsi.read_stats(ta.DEFAULT_TAG_FILTER_POLICY)["items"]}
    assert stats["wd:1"]["file_count"] == 1

    # Case B: synthetic files table WITHOUT is_excluded -> must still succeed with both files counted
    _setup_case(tmp_path / "no_col", with_is_excluded=False)
    rows_no_col, _tok2 = ta.read_tag_list_snapshot()
    wd_row2 = next(r for r in rows_no_col if r["store_source"] == "wd" and r["source_tag_id"] == 1)
    assert wd_row2["file_count"] == 2
    assert ta.read_tag_file_ids_snapshot("wd", 1)[0] == [1, 2]

    assert tsi.build_tag_stats()["published"] is True
    stats2 = {item["id"]: item for item in tsi.read_stats(ta.DEFAULT_TAG_FILTER_POLICY)["items"]}
    assert stats2["wd:1"]["file_count"] == 2
    ta.close_tag_aggregate_resources()
    tsi.invalidate()


def test_tag_stats_inplace_enabled_for_non_f_profiles_and_respects_off(monkeypatch):
    from services import tag_stats_inplace as tsi

    monkeypatch.delenv("AISMART_TAG_STATS_PROFILES", raising=False)
    for profile in ("f", "photos", "sy", "local", "test"):
        assert tsi.is_enabled(profile) is True

    monkeypatch.setenv("AISMART_TAG_STATS_PROFILES", "off")
    for profile in ("f", "photos", "sy"):
        assert tsi.is_enabled(profile) is False

    monkeypatch.setenv("AISMART_TAG_STATS_PROFILES", "photos,sy")
    assert tsi.is_enabled("photos") is True
    assert tsi.is_enabled("sy") is True
    assert tsi.is_enabled("f") is False


def test_impact_image_ids_filters_is_excluded(tmp_path, monkeypatch):
    import models.database as mdb
    from models.database import File
    from services import impact

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        session = mdb.get_session()
        try:
            session.add_all([
                File(id=1, absolute_path=str(tmp_path / "src" / "1.jpg"), relative_path="1.jpg",
                     filename="1.jpg", extension=".jpg", size=10, file_type="image", is_excluded=0),
                File(id=2, absolute_path=str(tmp_path / "src" / "2.jpg"), relative_path="2.jpg",
                     filename="2.jpg", extension=".jpg", size=10, file_type="image", is_excluded=1),
                File(id=3, absolute_path=str(tmp_path / "src" / "3.mp4"), relative_path="3.mp4",
                     filename="3.mp4", extension=".mp4", size=10, file_type="video", is_excluded=0),
            ])
            session.commit()
        finally:
            session.close()
        assert impact._image_ids() == {1}
    finally:
        eng.dispose()


def test_image_and_video_search_filter_is_excluded(tmp_path, monkeypatch):
    import asyncio
    import models.database as mdb
    from models.database import File
    import routes.image_search as img_route
    import routes.video_search as vid_route

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        p1 = str(tmp_path / "src" / "keep.jpg")
        p2 = str(tmp_path / "src" / "hidden.jpg")
        v1 = str(tmp_path / "src" / "keep.mp4")
        v2 = str(tmp_path / "src" / "hidden.mp4")
        session = mdb.get_session()
        try:
            session.add_all([
                File(id=1, absolute_path=p1, relative_path="keep.jpg", filename="keep.jpg",
                     extension=".jpg", size=5, file_type="image", is_excluded=0),
                File(id=2, absolute_path=p2, relative_path="hidden.jpg", filename="hidden.jpg",
                     extension=".jpg", size=5, file_type="image", is_excluded=1),
                File(id=3, absolute_path=v1, relative_path="keep.mp4", filename="keep.mp4",
                     extension=".mp4", size=5, file_type="video", is_excluded=0),
                File(id=4, absolute_path=v2, relative_path="hidden.mp4", filename="hidden.mp4",
                     extension=".mp4", size=5, file_type="video", is_excluded=1),
            ])
            session.commit()
        finally:
            session.close()

        fake_db = _async_session_cm(eng)

        async def _no_enrich(files):
            return files

        async def _sync_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _sync_to_thread)
        monkeypatch.setattr(img_route, "get_db", fake_db)
        monkeypatch.setattr(img_route, "enrich_gallery_files_with_colors", _no_enrich)
        monkeypatch.setattr(vid_route, "get_db", fake_db)
        monkeypatch.setattr(vid_route, "enrich_gallery_files_with_colors", _no_enrich)

        class _FakeUpload:
            filename = "query.jpg"

            def __init__(self, payload: bytes):
                self._payload = payload
                self._sent = False

            async def read(self, _n=-1):
                if self._sent:
                    return b""
                self._sent = True
                return self._payload

        class _FakeImageEngine:
            _initialized = True
            index = types.SimpleNamespace(ntotal=2)

            def initialize_for_encoding(self):
                pass

            def search(self, *_a, **_k):
                return [
                    {"file_path": p1, "similarity": 0.99},
                    {"file_path": p2, "similarity": 0.98},
                ]

        class _FakeVideoEngine:
            _initialized = True
            index = types.SimpleNamespace(ntotal=2)

            def search_videos(self, _content):
                return [
                    {"video_path": v1, "best_similarity": 0.95, "best_match_time_sec": 1.0, "match_segments": []},
                    {"video_path": v2, "best_similarity": 0.90, "best_match_time_sec": 2.0, "match_segments": []},
                ]

        import services.image_search as img_svc
        import services.video_search as vid_svc
        import services.gpu_remote_inference as gpu_rem

        monkeypatch.setattr(img_svc, "get_search_engine", lambda: _FakeImageEngine())
        monkeypatch.setattr(gpu_rem, "enabled", lambda: False)
        monkeypatch.setattr(img_route, "_existing_gallery_embedding", _async_none)
        monkeypatch.setattr(vid_svc, "get_video_search_engine", lambda: _FakeVideoEngine())

        res_img = _run_coro(img_route.search_by_image(_FakeUpload(b"imgbytes")))
        assert [f["id"] for f in res_img["files"]] == [1]

        res_vid = _run_coro(vid_route.search_video_by_image(_FakeUpload(b"imgbytes")))
        assert [f["id"] for f in res_vid["files"]] == [3]
    finally:
        eng.dispose()


async def _async_none(*_args, **_kwargs):
    return None


# ════════════════════════════════════════════════════
# 5. Route Logic, Caches & Validation
# ════════════════════════════════════════════════════

def test_gallery_use_precomputed_cursor_locate_nulls_and_lru_bound(tmp_path, monkeypatch):
    import models.database as mdb
    from models.database import File, Folder
    import routes.gallery as gallery_routes

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        session = mdb.get_session()
        try:
            session.add_all([
                File(id=1, absolute_path=str(tmp_path / "src" / "sub" / "a.jpg"),
                     relative_path=os.path.join("sub", "a.jpg"), filename="a.jpg",
                     extension=".jpg", size=10, file_type="image",
                     modified_time=None, is_favorite=1, is_excluded=0),
                File(id=2, absolute_path=str(tmp_path / "src" / "sub" / "b.jpg"),
                     relative_path=os.path.join("sub", "b.jpg"), filename="b.jpg",
                     extension=".jpg", size=20, file_type="image",
                     modified_time=None, is_favorite=0, is_excluded=0),
                File(id=3, absolute_path=str(tmp_path / "src" / "sub" / "c.jpg"),
                     relative_path=os.path.join("sub", "c.jpg"), filename="c.jpg",
                     extension=".jpg", size=30, file_type="image",
                     modified_time=datetime(2024, 1, 1), is_favorite=0, is_excluded=0),
                File(id=4, absolute_path=str(tmp_path / "src" / "sub" / "d.jpg"),
                     relative_path=os.path.join("sub", "d.jpg"), filename="d.jpg",
                     extension=".jpg", size=40, file_type="image",
                     modified_time=datetime(2025, 1, 1), is_favorite=0, is_excluded=0),
                File(id=5, absolute_path=str(tmp_path / "src" / "sub" / "excl.jpg"),
                     relative_path=os.path.join("sub", "excl.jpg"), filename="excl.jpg",
                     extension=".jpg", size=50, file_type="image",
                     modified_time=datetime(2023, 1, 1), is_favorite=1, is_excluded=1),
            ])
            session.add(Folder(path="sub", parent_path="", name="sub", file_count=4, has_children=0))
            session.commit()
        finally:
            session.close()

        async def _no_enrich(files):
            return files

        async def _fake_person_ids(_pid):
            return [3]

        monkeypatch.setattr(gallery_routes, "get_db", _async_session_cm(eng))
        monkeypatch.setattr(gallery_routes, "enrich_gallery_files_with_colors", _no_enrich)
        monkeypatch.setattr(gallery_routes, "_person_file_ids", _fake_person_ids)

        # 1) Trailing slash works with use_precomputed
        gallery_routes.invalidate_gallery_cache()
        r_slash = _run_coro(gallery_routes.get_gallery(
            folder="sub/", tag="", person_id=None, favorite=0, page=1, per_page=200,
            sort_by="filename", sort_order="asc", timeline="", cursor=None,
            defer_total=False, file_type="", extensions="",
            wd_min="0.75", ram_min="0.75", scene_top_k="5",
        ))
        assert r_slash["total"] == 4

        # 2) favorite=1 and person_id=1 must disable use_precomputed
        gallery_routes.invalidate_gallery_cache()
        r_fav = _run_coro(gallery_routes.get_gallery(
            folder="sub", tag="", person_id=None, favorite=1, page=1, per_page=200,
            sort_by="filename", sort_order="asc", timeline="", cursor=None,
            defer_total=False, file_type="", extensions="",
            wd_min="0.75", ram_min="0.75", scene_top_k="5",
        ))
        assert r_fav["total"] == 1
        assert [f["id"] for f in r_fav["files"]] == [1]

        gallery_routes.invalidate_gallery_cache()
        r_person = _run_coro(gallery_routes.get_gallery(
            folder="sub", tag="", person_id=1, favorite=0, page=1, per_page=200,
            sort_by="filename", sort_order="asc", timeline="", cursor=None,
            defer_total=False, file_type="", extensions="",
            wd_min="0.75", ram_min="0.75", scene_top_k="5",
        ))
        assert r_person["total"] == 1
        assert [f["id"] for f in r_person["files"]] == [3]

        # 3) Cursor pagination with sort_by='id' is reachable (no longer dead code)
        gallery_routes.invalidate_gallery_cache()
        r_cur = _run_coro(gallery_routes.get_gallery(
            folder="", tag="", person_id=None, favorite=0, page=1, per_page=200,
            sort_by="id", sort_order="asc", timeline="", cursor=1,
            defer_total=False, file_type="", extensions="",
            wd_min="0.75", ram_min="0.75", scene_top_k="5",
        ))
        assert [f["id"] for f in r_cur["files"]] == [2, 3, 4]
        assert r_cur["has_more"] is False
        assert r_cur["next_cursor"] is None

        # 4) locate_file with NULL modified_time matches exact gallery order in BOTH asc and desc
        for order, expected_order in (("asc", [1, 2, 3, 4]), ("desc", [4, 3, 2, 1])):
            for expected_idx, fid in enumerate(expected_order):
                loc = _run_coro(gallery_routes.locate_file(
                    file_id=fid, folder="sub", sort_by="modified_time",
                    sort_order=order, per_page=200, timeline="", file_type="", extensions="",
                ))
                assert (loc["page"], loc["index_in_page"]) == (1, expected_idx), (order, fid, loc)

        # Excluded file must return 404 from locate_file
        with pytest.raises(HTTPException) as exc_info:
            _run_coro(gallery_routes.locate_file(
                file_id=5, folder="sub", sort_by="modified_time",
                sort_order="asc", per_page=200, timeline="", file_type="", extensions="",
            ))
        assert exc_info.value.status_code == 404

        # 5) _gallery_stats_live and _extensions_live exclude is_excluded=1
        stats = gallery_routes._gallery_stats_live("")
        assert stats["total"] == 4
        exts = gallery_routes._extensions_live("")
        assert exts["image"][".jpg"] == 4

        # 6) LRU cache bounds enforced
        gallery_routes.invalidate_gallery_cache()
        gallery_routes.invalidate_stats_cache()
        for idx in range(gallery_routes._GALLERY_CACHE_LIMIT + 50):
            gallery_routes._lru_cache_put(
                gallery_routes._gallery_cache, f"k{idx}", {"i": idx}, gallery_routes._GALLERY_CACHE_LIMIT
            )
        assert len(gallery_routes._gallery_cache) == gallery_routes._GALLERY_CACHE_LIMIT
        for idx in range(gallery_routes._STATS_CACHE_LIMIT + 50):
            gallery_routes._lru_cache_put(
                gallery_routes._stats_cache, f"s{idx}", {"i": idx}, gallery_routes._STATS_CACHE_LIMIT
            )
        assert len(gallery_routes._stats_cache) == gallery_routes._STATS_CACHE_LIMIT
    finally:
        eng.dispose()


def test_favorites_invalidate_all_caches(tmp_path, monkeypatch):
    import models.database as mdb
    from models.database import File
    import routes.favorites as fav_routes
    import routes.gallery as gallery_routes
    import routes.timeline as timeline_routes
    import routes.file_tree as tree_routes

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        session = mdb.get_session()
        try:
            session.add(File(
                id=1, absolute_path=str(tmp_path / "src" / "a.jpg"),
                relative_path="a.jpg", filename="a.jpg", extension=".jpg",
                size=10, file_type="image", is_favorite=0, is_excluded=0,
            ))
            session.commit()
        finally:
            session.close()

        monkeypatch.setattr(fav_routes, "get_db", _async_session_cm(eng))

        gallery_routes._gallery_cache["k"] = ({"files": []}, 9999999999.0)
        gallery_routes._stats_cache["s"] = ({"total": 1}, 9999999999.0)
        timeline_routes._timeline_cache["t"] = ({"timeline": []}, 9999999999.0)
        tree_routes._tree_cache["p"] = ([{"id": "x"}], 9999999999.0)

        out = _run_coro(fav_routes.toggle_favorite(1))
        assert out["is_favorite"] == 1
        assert len(gallery_routes._gallery_cache) == 0
        assert len(gallery_routes._stats_cache) == 0
        assert len(timeline_routes._timeline_cache) == 0
        assert len(tree_routes._tree_cache) == 0
    finally:
        eng.dispose()


def test_file_tree_empty_not_cached_and_like_wildcards_escaped_cross_os(tmp_path, monkeypatch):
    import asyncio
    import models.database as mdb
    from models.database import File
    import routes.file_tree as tree_routes

    _db_dir, src_dir, _stores = _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        async def _sync_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _sync_to_thread)
        monkeypatch.setattr(tree_routes, "SOURCE_DIR", str(src_dir))
        monkeypatch.setattr(tree_routes, "get_db", _async_session_cm(eng))
        tree_routes.invalidate_tree_cache()
        tree_routes.set_folders_ready(False)

        # Empty source dir must NOT stick in _tree_cache
        assert _run_coro(tree_routes.get_file_tree(path="")) == []
        assert len(tree_routes._tree_cache) == 0

        # Create directories with SQL LIKE wildcard characters '%' and '_'
        (src_dir / "100%_test" / "child").mkdir(parents=True)
        (src_dir / "1000Xtest" / "child").mkdir(parents=True)

        # Immediately visible without needing manual cache invalidation!
        root_nodes = _run_coro(tree_routes.get_file_tree(path=""))
        assert {n["data"]["name"] for n in root_nodes} == {"100%_test", "1000Xtest"}

        # Insert files using POSIX '/' AND native separators, plus an excluded row
        session = mdb.get_session()
        try:
            session.add_all([
                File(id=1, absolute_path=str(src_dir / "100%_test" / "child" / "a.jpg"),
                     relative_path="100%_test/child/a.jpg", filename="a.jpg",
                     extension=".jpg", size=10, file_type="image", is_excluded=0),
                File(id=2, absolute_path=str(src_dir / "100%_test" / "child" / "b.jpg"),
                     relative_path=os.path.join("100%_test", "child", "b.jpg"), filename="b.jpg",
                     extension=".jpg", size=10, file_type="image", is_excluded=1),
                File(id=3, absolute_path=str(src_dir / "1000Xtest" / "child" / "c.jpg"),
                     relative_path="1000Xtest/child/c.jpg", filename="c.jpg",
                     extension=".jpg", size=10, file_type="image", is_excluded=0),
            ])
            session.commit()
        finally:
            session.close()

        tree_routes.invalidate_tree_cache()
        sub_nodes = _run_coro(tree_routes.get_file_tree(path="100%_test"))
        assert len(sub_nodes) == 1
        assert sub_nodes[0]["data"]["name"] == "child"
        assert sub_nodes[0]["data"]["file_count"] == 1  # excludes file 2 (excluded) and file 3 (1000Xtest)
    finally:
        eng.dispose()


def test_timeline_bad_params_400_and_media_filters_non_tag(tmp_path, monkeypatch):
    import models.database as mdb
    from models.database import File
    import routes.timeline as tl

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    eng = mdb.get_engine()
    try:
        session = mdb.get_session()
        try:
            session.add_all([
                File(id=1, absolute_path=str(tmp_path / "src" / "a" / "1.jpg"),
                     relative_path=os.path.join("a", "1.jpg"), filename="1.jpg",
                     extension=".jpg", size=10, file_type="image",
                     modified_time=datetime(2024, 6, 1), is_favorite=1, is_excluded=0),
                File(id=2, absolute_path=str(tmp_path / "src" / "a" / "2.png"),
                     relative_path=os.path.join("a", "2.png"), filename="2.png",
                     extension=".png", size=10, file_type="image",
                     modified_time=datetime(2024, 7, 1), is_favorite=1, is_excluded=0),
                File(id=3, absolute_path=str(tmp_path / "src" / "a" / "3.mp4"),
                     relative_path=os.path.join("a", "3.mp4"), filename="3.mp4",
                     extension=".mp4", size=10, file_type="video",
                     modified_time=datetime(2025, 1, 1), is_favorite=1, is_excluded=0),
                File(id=4, absolute_path=str(tmp_path / "src" / "a" / "4.mp4"),
                     relative_path=os.path.join("a", "4.mp4"), filename="4.mp4",
                     extension=".mp4", size=10, file_type="video",
                     modified_time=datetime(2022, 2, 1), is_favorite=1, is_excluded=1),
            ])
            session.commit()
        finally:
            session.close()

        # Bad query params raise HTTP 400 (never 500)
        with pytest.raises(HTTPException) as exc1:
            _run_coro(tl.get_timeline(
                folder="", tag="bad_tag_key", person_id=None, favorite=0,
                file_type="", extensions="", wd_min="0.75", ram_min="0.75", scene_top_k="5",
            ))
        assert exc1.value.status_code == 400

        with pytest.raises(HTTPException) as exc2:
            _run_coro(tl.get_timeline(
                folder="", tag="", person_id=-5, favorite=0,
                file_type="", extensions="", wd_min="0.75", ram_min="0.75", scene_top_k="5",
            ))
        assert exc2.value.status_code == 400

        with pytest.raises(HTTPException) as exc3:
            _run_coro(tl.get_timeline(
                folder="", tag="", person_id=None, favorite=0,
                file_type="bogus", extensions="", wd_min="0.75", ram_min="0.75", scene_top_k="5",
            ))
        assert exc3.value.status_code == 400

        # Non-tag views apply file_type, extensions, AND is_excluded=0
        vid_folder = tl._folder_timeline_live("a", file_type="video")
        assert vid_folder == {"timeline": [{"year": 2025, "months": [{"month": 1, "count": 1}]}]}

        png_fav = tl._favorite_timeline_live(extensions=".png")
        assert png_fav == {"timeline": [{"year": 2024, "months": [{"month": 7, "count": 1}]}]}

        all_fav = tl._favorite_timeline_live()
        years = {entry["year"] for entry in all_fav["timeline"]}
        assert 2022 not in years  # excluded favorite filtered out!

        person_png = tl._timeline_for_person_ids([1, 2, 3, 4], extensions=".png")
        assert person_png == {"timeline": [{"year": 2024, "months": [{"month": 7, "count": 1}]}]}
    finally:
        eng.dispose()


def test_color_extract_threadsafe_lock_and_bad_hex(tmp_path, monkeypatch):
    import numpy as np
    import routes.search as search_routes
    from services import color_extract as ce

    # Hex validation
    assert ce.hex_to_hsl("#FF0000") == (0, 100, 50)
    assert ce.hex_to_hsl("#f00") == (0, 100, 50)
    for bad in ("", "#", "#12345", "#1234567", "#GGGGGG", "##FF0000", "nothex", None):
        with pytest.raises(ValueError):
            ce.hex_to_hsl(bad)

    with pytest.raises(HTTPException) as exc_info:
        _run_coro(search_routes.search_by_color(hex="not-a-color", tolerance=30, page=1, per_page=200))
    assert exc_info.value.status_code == 400

    # Concurrency test: repeated clear + rebuild + search must never raise KeyError
    def _fake_build():
        snap = {
            "file_ids": [1, 2],
            "h": np.array([0.0, 120.0], dtype=np.float32),
            "s": np.array([100.0, 100.0], dtype=np.float32),
            "l": np.array([50.0, 50.0], dtype=np.float32),
            "pct": np.array([100.0, 100.0], dtype=np.float32),
            "ranges": [(0, 1), (1, 2)],
            "ready": True,
        }
        with ce._color_cache_lock:
            ce._color_cache.clear()
            ce._color_cache.update(snap)
        return snap

    monkeypatch.setattr(ce, "_build_color_cache", _fake_build)
    ce.invalidate_color_cache()

    errors = []
    stop = threading.Event()

    def _searcher():
        try:
            for _ in range(150):
                res = ce.search_colors_fast(0, 100, 50, threshold=3.0)
                assert res and res[0][0] == 1
        except BaseException as exc:
            errors.append(exc)

    def _clearer():
        while not stop.is_set():
            ce.invalidate_color_cache()

    clearer_thread = threading.Thread(target=_clearer)
    search_threads = [threading.Thread(target=_searcher) for _ in range(6)]
    clearer_thread.start()
    for t in search_threads:
        t.start()
    for t in search_threads:
        t.join(timeout=15)
    stop.set()
    clearer_thread.join(timeout=5)
    assert errors == []


def test_tag_query_ttl_cross_os_and_threadsafe_total_store(tmp_path, monkeypatch):
    import config
    from models.database import initialize_tag_store
    from services import tag_query as tq
    from services.tag_aggregate import TagFilterPolicy, close_tag_aggregate_resources

    assert tq._CACHE_TTL == 600

    db_dir, _src_dir, stores_dir = _configure_temp_profile(tmp_path, monkeypatch)
    stores_dir.mkdir(parents=True, exist_ok=True)
    for src in ("wd", "ram", "scene", "user"):
        initialize_tag_store(src, str(stores_dir / f"batch2_tags_{src}.db"))
    with sqlite3.connect(config.DATABASE_PATH) as con:
        con.execute(
            "CREATE TABLE files (id INTEGER PRIMARY KEY, relative_path TEXT NOT NULL, "
            "file_type TEXT NOT NULL, extension TEXT NOT NULL, modified_time TEXT, "
            "is_excluded INTEGER NOT NULL DEFAULT 0)"
        )
        # Mix POSIX '/' and Windows '\\' separators plus '%' and '_' characters
        con.executemany(
            "INSERT INTO files VALUES (?,?,?,?,?,?)",
            [
                (1, "100%_dir/sub/a.jpg", "image", ".jpg", "2025-01-01 00:00:00", 0),
                (2, "100%_dir\\sub\\b.jpg", "image", ".jpg", "2025-01-02 00:00:00", 0),
                (3, "1000Xdir/sub/c.jpg", "image", ".jpg", "2025-01-03 00:00:00", 0),
            ],
        )
    with sqlite3.connect(stores_dir / "batch2_tags_wd.db") as con:
        con.execute("INSERT INTO tags(id, name) VALUES (1, 'sky')")
        con.executemany(
            "INSERT INTO file_tags(file_id, tag_id, confidence, source, rank) VALUES (?,?,?,?,?)",
            [(1, 1, 900, "wd", None), (2, 1, 900, "wd", None), (3, 1, 900, "wd", None)],
        )

    spec = tq.build_tag_query_spec("wd:1", TagFilterPolicy(), folder="100%_dir/sub")
    page, _tok = tq.query_tag_page(spec, page=1, per_page=20, cursor=None)
    assert page["ids"] == [1, 2]

    root_spec = tq.build_tag_query_spec("wd:1", TagFilterPolicy())
    children, _tok2 = tq.query_tag_directory_children(root_spec, parent_path="100%_dir")
    assert children == [("sub", 2, False)]

    # Thread-safe disk-backed total store writes
    errors = []

    def _writer(tid: int):
        try:
            for i in range(25):
                tq._total_store_put(("wd", tid, i), i * 10)
                val = tq._total_store_get(("wd", tid, i))
                assert val == i * 10
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(idx,)) for idx in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert errors == []
    assert json.loads(tq._total_store_path().read_text(encoding="utf-8"))
    close_tag_aggregate_resources()


def test_remove_file_tag_deletes_llm_source_and_delete_description_clears_sig(tmp_path, monkeypatch):
    import asyncio
    import models.database as mdb
    from models.database import FileDescription, FileTag, Tag
    import routes.description as desc_routes
    import routes.tags as tag_routes
    from services import signature_store

    _configure_temp_profile(tmp_path, monkeypatch)
    mdb.init_db()
    user_eng = mdb.get_tag_engine("user")
    desc_eng = mdb.get_desc_engine()
    try:
        async def _sync_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _sync_to_thread)

        # 1) Deleting source='llm' tag via DELETE /api/file_tags
        user_session = mdb.get_tag_session("user")
        try:
            tag = Tag(name="llm_auto")
            user_session.add(tag)
            user_session.flush()
            user_session.add(FileTag(file_id=7, tag_id=tag.id, source="llm", confidence=1000))
            user_session.commit()
        finally:
            user_session.close()

        user_cm = _async_session_cm(user_eng)

        @asynccontextmanager
        async def _fake_get_tag_db(source: str):
            assert source == "user"
            async with user_cm() as sess:
                yield sess

        monkeypatch.setattr(tag_routes, "get_tag_db", _fake_get_tag_db)
        scheduled = []
        monkeypatch.setattr(tag_routes, "_schedule_tag_stats_after_commit", scheduled.append)

        out = _run_coro(tag_routes.remove_file_tag(tag_routes.FileTagRequest(file_id=7, tag_name="llm_auto")))
        assert out == {"status": "ok"}
        assert scheduled == ["user"]
        with user_eng.connect() as conn:
            assert conn.execute(text("SELECT COUNT(*) FROM file_tags")).scalar() == 0

        # 2) Deleting description clears its 'llm' signature in signature_store
        desc_session = mdb.get_desc_session()
        try:
            desc_session.add(FileDescription(file_id=42, content="hello world"))
            desc_session.commit()
        finally:
            desc_session.close()
        signature_store.record_signature(42, "llm", "v3|llm|test")
        assert signature_store.get_signature(42, "llm") == "v3|llm|test"

        monkeypatch.setattr(desc_routes, "get_desc_db", _async_session_cm(desc_eng))
        del_res = _run_coro(desc_routes.delete_description(42))
        assert del_res == {"status": "ok", "file_id": 42}
        assert signature_store.get_signature(42, "llm") is None
        with desc_eng.connect() as conn:
            assert conn.execute(text("SELECT COUNT(*) FROM file_descriptions WHERE file_id=42")).scalar() == 0
    finally:
        user_eng.dispose()
        desc_eng.dispose()


def test_bom_absent_and_settings_route_preserves_error_contract(tmp_path, monkeypatch):
    import config
    import routes.settings as settings_route

    for rel in ("routes/settings.py", "services/impact.py", "services/processing_settings.py"):
        raw = (ROOT / rel).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {rel}"

    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "settings.db"))
    bad_thumb = _run_coro(
        settings_route.set_thumbnail_settings(settings_route.ThumbnailSettings(short_edge=10, quality=85))
    )
    assert bad_thumb["status"] == "error"
    bad_dim = _run_coro(
        settings_route.set_dimension_input(settings_route.DimensionInputSettings(dimension="bogus", source="original"))
    )
    assert bad_dim["status"] == "error"
    bad_src = _run_coro(
        settings_route.set_dimension_input(settings_route.DimensionInputSettings(dimension="search", source="tiny"))
    )
    assert bad_src["status"] == "error"


# ════════════════════════════════════════════════════
# 6. Core Service Hardening
# ════════════════════════════════════════════════════

def test_signature_store_reinitializes_schema_after_file_deleted(tmp_path, monkeypatch):
    from services import signature_store as st

    _configure_temp_profile(tmp_path, monkeypatch)
    sig_path = tmp_path / "db" / "batch2_thumb_sig.db"

    st.record_signature(1, "thumbnail", "sig-1")
    assert st.get_signature(1, "thumbnail") == "sig-1"
    assert sig_path.is_file()

    # Delete the SQLite file (plus WAL/SHM sidecars) while _schema_ready_paths still caches the path
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(sig_path) + suffix)
        if p.exists():
            p.unlink()

    # Next write to the same path must cleanly recreate schema (no 'no such table' crash!)
    st.record_signature(2, "thumbnail", "sig-2")
    assert st.get_signature(2, "thumbnail") == "sig-2"


def test_signatures_qwen_thinking_budget_dynamic_config_and_import_safety(tmp_path, monkeypatch):
    import config
    from services import signatures as sig
    from services.llm_provider_registry import (
        LLMRuntimeConfig,
        THINKING_ADAPTER_QWEN,
    )

    # 1) Qwen thinking_budget participates when thinking is enabled, ignored when off
    base_kwargs = dict(
        provider_id="ms",
        provider_name="ModelScope",
        api_type="openai_compatible",
        base_url="https://api.example/v1",
        api_key="secret",
        model="Qwen/Qwen3-VL",
        thinking_adapter=THINKING_ADAPTER_QWEN,
    )
    rt_on_4k = LLMRuntimeConfig(**base_kwargs, reasoning_effort="on", thinking_budget=4096)
    rt_on_8k = LLMRuntimeConfig(**base_kwargs, reasoning_effort="on", thinking_budget=8192)
    rt_off_4k = LLMRuntimeConfig(**base_kwargs, reasoning_effort="off", thinking_budget=4096)
    rt_off_8k = LLMRuntimeConfig(**base_kwargs, reasoning_effort="off", thinking_budget=8192)

    assert sig.llm_signature(rt_on_4k) != sig.llm_signature(rt_on_8k)
    assert "budget=4096" in sig.llm_signature(rt_on_4k)
    assert "budget=8192" in sig.llm_signature(rt_on_8k)
    assert sig.llm_signature(rt_off_4k) == sig.llm_signature(rt_off_8k)

    # 2) Dynamic config changes immediately reflect in search_signature and scene_signature
    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "local")
    monkeypatch.setattr(config, "CLIP_MODEL_NAME", "ViT-B-32-custom")
    assert "ViT-B-32-custom" in sig.search_signature()
    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "worker-api")
    monkeypatch.setattr(config, "REMOTE_SCENE_MODEL_NAME", "custom-scene-model")
    assert "custom-scene-model" in sig.scene_signature()

    # 3) Importing services.signatures in a fresh process must NOT create DB dir or settings DB
    nonexistent_db = tmp_path / "never_created_dir" / "db"
    env = os.environ.copy()
    env.update({
        "AISMART_DEFAULT_PROFILE": "imp",
        "AISMART_PROFILE": "imp",
        "AISMART_LIBRARY_1_PROFILE": "imp",
        "AISMART_LIBRARY_1_NAME": "Imp",
        "AISMART_LIBRARY_1_SOURCE_DIR": str(tmp_path / "never_created_src"),
        "AISMART_LIBRARY_1_DATABASE_DIR": str(nonexistent_db),
        "AISMART_LIBRARY_1_PORT": "39498",
        "AISMART_APP_CPU_ONLY": "1",
    })
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", "import services.signatures"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert not nonexistent_db.exists()


def test_profile_lease_rejects_traversal_and_closes_fd_on_non_ascii_error(tmp_path):
    from services.profile_lease import ProfileLease

    for bad_op in ("../escape", "a/b", "a\\b", "..", ".", "", "line1\nline2"):
        with pytest.raises(ValueError):
            ProfileLease(tmp_path, bad_op)

    for bad_lock in ("..", ".", "../evil.lock", "sub/evil.lock", "sub\\evil.lock", ""):
        with pytest.raises(ValueError):
            ProfileLease(tmp_path, "scan", lock_name=bad_lock)

    # Non-ASCII operation fails inside acquire() -> MUST unlock and close FD (no leak / deadlock!)
    bad_lease = ProfileLease(tmp_path, "扫描任务")
    with pytest.raises(UnicodeEncodeError):
        bad_lease.acquire()
    assert bad_lease._handle is None

    # Subsequent acquire on the same lock file MUST succeed immediately
    good_lease = ProfileLease(tmp_path, "scan").acquire()
    try:
        assert good_lease._handle is not None
    finally:
        good_lease.release()


def test_tag_aggregate_published_aggregate_respects_is_excluded_and_binding_unchanged(tmp_path, monkeypatch):
    import config
    from models.database import initialize_tag_store
    from services import tag_aggregate as ta

    for label, with_excl in (("with_excl", True), ("without_excl", False)):
        case_dir = tmp_path / label
        db_dir = case_dir / "db"
        stores = db_dir / "tag_stores"
        stores.mkdir(parents=True)
        files_db = db_dir / "files.db"
        agg_db = stores / "tags_all.db"
        with sqlite3.connect(files_db) as con:
            if with_excl:
                con.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, file_type TEXT NOT NULL, is_excluded INTEGER DEFAULT 0)")
                con.executemany("INSERT INTO files VALUES (?,?,?)", [(1, "image", 0), (2, "image", 1)])
            else:
                con.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, file_type TEXT NOT NULL)")
                con.executemany("INSERT INTO files VALUES (?,?)", [(1, "image"), (2, "image")])
        paths = {}
        for src in ("wd", "ram", "scene", "user"):
            p = stores / f"tags_{src}.db"
            initialize_tag_store(src, str(p))
            paths[src] = p
        with sqlite3.connect(paths["wd"]) as con:
            con.execute("INSERT INTO tags(id, name) VALUES (1, 'beach')")
            con.executemany(
                "INSERT INTO file_tags(file_id, tag_id, confidence, source, rank) VALUES (?,?,?,?,?)",
                [(1, 1, 900, "wd", None), (2, 1, 900, "wd", None)],
            )
            con.commit()
        monkeypatch.setattr(config, "DATABASE_PROFILE", "aggtest", raising=False)
        monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir), raising=False)
        monkeypatch.setattr(config, "DATABASE_PATH", str(files_db), raising=False)
        monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores), raising=False)
        monkeypatch.setattr(config, "TAGS_AGGREGATE_DB_PATH", str(agg_db), raising=False)
        for src, p in paths.items():
            monkeypatch.setattr(config, f"TAGS_{src.upper()}_DB_PATH", str(p), raising=False)
        ta.close_tag_aggregate_resources()

        with sqlite3.connect(agg_db) as con:
            ta.create_aggregate_schema(con, source_states={src: (0, 0) for src in paths})
            con.execute("INSERT INTO aggregate_tags(store_source, source_tag_id, name) VALUES ('wd', 1, 'beach')")
            con.executemany(
                "INSERT INTO aggregate_file_tags(store_source, file_id, source_tag_id, row_source, confidence, rank) "
                "VALUES ('wd', ?, 1, 'wd', 900, NULL)",
                [(1,), (2,)],
            )
            con.commit()
        Path(ta.tag_aggregate_receipt_path()).write_text(
            json.dumps(ta.build_aggregate_receipt_payload(), sort_keys=True),
            encoding="utf-8",
        )

        rows, tok = ta.read_tag_list_snapshot()
        assert tok.used_aggregate is True
        wd_row = next(r for r in rows if r["store_source"] == "wd" and r["source_tag_id"] == 1)
        expected_ids = [1] if with_excl else [1, 2]
        assert wd_row["file_count"] == len(expected_ids)
        ids, tok2 = ta.read_tag_file_ids_snapshot("wd", 1)
        assert tok2.used_aggregate is True
        assert ids == expected_ids
        ta.close_tag_aggregate_resources()

