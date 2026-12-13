# PURPOSE: Lock the logical files revision and automatic index lifecycle.
# WHEN: Change files.db directory-version recording or tag-directory startup.
# MAINTAIN: Use temporary SQLite profiles only; never open database/f, photos, or test.
# DO NOT: Start a real service or write production data.

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

try:
    from tests.test_tag_directory_index import index_env  # type: ignore
except ModuleNotFoundError:
    from test_tag_directory_index import index_env  # noqa: F401


def _files_db(path):
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE files(id INTEGER PRIMARY KEY, relative_path TEXT NOT NULL, "
            "file_type TEXT NOT NULL, extension TEXT NOT NULL, modified_time TEXT, "
            "is_excluded INTEGER NOT NULL DEFAULT 0)"
        )
        connection.execute(
            "INSERT INTO files VALUES(1,'A\\one.jpg','image','.jpg','2026-01-01',0)"
        )


def test_file_directory_ledger_is_atomic_and_resumes_parts(tmp_path):
    from services.file_directory_ledger import (
        ensure_schema_path,
        read_changes,
        read_generation,
        record_file_directory_change,
    )

    path = tmp_path / "files.db"
    _files_db(path)
    ensure_schema_path(path)
    engine = create_engine("sqlite:///" + path.as_posix())
    try:
        with engine.begin() as connection:
            generation = record_file_directory_change(
                connection,
                kind="upsert_files",
                file_ids=range(1, 9005),
            )
        assert generation == 1
        assert read_generation(path) == 1
        ids, current, _change_id, cursors = read_changes(path, 0)
        assert current == 1
        assert ids == set(range(1, 9005))
        assert list(cursors) == [1]

        with pytest.raises(RuntimeError, match="rollback"):
            with engine.begin() as connection:
                record_file_directory_change(
                    connection, kind="delete_files", file_ids=(1, 2)
                )
                raise RuntimeError("rollback")
        assert read_generation(path) == 1
        ids, current, _change_id, cursors = read_changes(path, 0)
        assert current == 1
        assert ids == set(range(1, 9005))
        assert list(cursors) == [1]
    finally:
        engine.dispose()


def test_additive_schema_preserves_files_and_is_idempotent(tmp_path):
    from services.file_directory_ledger import ensure_schema_path, read_generation

    path = tmp_path / "legacy-files.db"
    _files_db(path)
    with sqlite3.connect(path) as connection:
        before_columns = connection.execute("PRAGMA table_info('files')").fetchall()
        before_rows = connection.execute("SELECT * FROM files ORDER BY id").fetchall()
        before_tables = {
            str(row[0]) for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
        }

    ensure_schema_path(path)
    ensure_schema_path(path)

    with sqlite3.connect(path) as connection:
        after_columns = connection.execute("PRAGMA table_info('files')").fetchall()
        after_rows = connection.execute("SELECT * FROM files ORDER BY id").fetchall()
        after_tables = {
            str(row[0]) for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
        }
    assert after_columns == before_columns
    assert after_rows == before_rows
    assert after_tables - before_tables == {
        "file_directory_meta", "file_directory_changes",
    }
    assert read_generation(path) == 0


def test_incompatible_file_ledger_schema_fails_closed_without_repair(tmp_path):
    from services.file_directory_ledger import (
        FileDirectoryLedgerError,
        ensure_schema_path,
    )

    path = tmp_path / "incompatible.db"
    _files_db(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE file_directory_meta(id INTEGER PRIMARY KEY, broken TEXT)"
        )
    with pytest.raises(FileDirectoryLedgerError, match="schema_incompatible"):
        ensure_schema_path(path)
    with sqlite3.connect(path) as connection:
        tables = {
            str(row[0]) for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert "file_directory_changes" not in tables


def test_missing_file_ledger_part_fails_closed(tmp_path):
    from services.file_directory_ledger import (
        FileDirectoryLedgerGap,
        ensure_schema_path,
        read_changes,
    )

    path = tmp_path / "gap.db"
    _files_db(path)
    ensure_schema_path(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE file_directory_meta SET generation=1 WHERE id=1"
        )
        connection.execute(
            "INSERT INTO file_directory_changes"
            "(generation,part_index,part_count,kind,payload_json) "
            "VALUES(1,0,2,'upsert_files','{\"file_ids\":[1]}')"
        )
    with pytest.raises(FileDirectoryLedgerGap, match="incomplete"):
        read_changes(path, 0)


def _metadata(relative_path: str = "A\\one.jpg"):
    return {
        "absolute_path": "E:\\source\\" + relative_path,
        "relative_path": relative_path,
        "filename": Path(relative_path).name,
        "extension": ".jpg",
        "size": 10,
        "file_sha512": "",
        "width": 100,
        "height": 80,
        "resolution": 8000,
        "created_time": datetime(2026, 1, 1),
        "modified_time": datetime(2026, 1, 2),
        "file_type": "image",
    }


def test_metadata_sync_records_only_real_directory_fields(tmp_path, monkeypatch):
    import models.database as database
    from models.file_info import sync_metadata_to_db
    from services.file_directory_ledger import read_generation

    path = tmp_path / "sync.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE files("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,absolute_path TEXT NOT NULL,"
            "relative_path TEXT NOT NULL UNIQUE,filename TEXT NOT NULL,"
            "extension TEXT NOT NULL,size INTEGER,file_sha512 TEXT,width INTEGER,"
            "height INTEGER,resolution INTEGER,created_time DATETIME,"
            "modified_time DATETIME,file_type TEXT NOT NULL)"
        )
    engine = create_engine("sqlite:///" + path.as_posix())
    monkeypatch.setattr(database, "get_engine", lambda: engine)
    try:
        first = _metadata()
        sync_metadata_to_db([first])
        assert read_generation(path) == 1

        sync_metadata_to_db([dict(first)])
        width_only = dict(first, width=999, resolution=79_920)
        sync_metadata_to_db([width_only])
        absolute_only = dict(width_only, absolute_path="F:\\moved-drive\\A\\one.jpg")
        sync_metadata_to_db([absolute_only])
        assert read_generation(path) == 1

        changed_time = dict(absolute_only, modified_time=datetime(2026, 1, 3))
        sync_metadata_to_db([changed_time])
        assert read_generation(path) == 2

        sync_metadata_to_db([_metadata("B\\new.jpg")])
        assert read_generation(path) == 3
    finally:
        engine.dispose()


def test_favorite_skips_ledger_but_exclude_records_before_commit(monkeypatch):
    import routes.favorites as favorites
    import services.file_directory_ledger as ledger

    events = []

    class ScalarResult:
        def __init__(self, values):
            self._values = values

        def scalar_one_or_none(self):
            return self._values[0] if self._values else None

        def scalars(self):
            return self

        def all(self):
            return self._values

    class Session:
        def __init__(self, values):
            self.values = values

        async def execute(self, _statement):
            return ScalarResult(self.values)

    def database(values):
        @asynccontextmanager
        async def context():
            yield Session(values)
            events.append("commit")
        return context

    async def record(_session, *, kind, file_ids):
        events.append(("ledger", kind, tuple(file_ids)))

    monkeypatch.setattr(ledger, "record_file_directory_change_async", record)
    monkeypatch.setattr(
        favorites,
        "_schedule_tag_directory_file_change",
        lambda file_ids: events.append(("schedule", tuple(file_ids))),
    )

    favorite_file = SimpleNamespace(id=1, is_favorite=0)
    monkeypatch.setattr(favorites, "get_db", database([favorite_file]))
    asyncio.run(favorites.toggle_favorite(1))
    assert favorite_file.is_favorite == 1
    assert events == ["commit"]

    events.clear()
    files = [
        SimpleNamespace(id=1, is_excluded=0),
        SimpleNamespace(id=2, is_excluded=1),
    ]
    monkeypatch.setattr(favorites, "get_db", database(files))
    result = asyncio.run(
        favorites.batch_exclude(favorites.BatchIdsRequest(file_ids=[1, 2]))
    )
    assert result["excluded"] == 1
    assert events == [
        ("ledger", "exclude_files", (1,)),
        "commit",
        ("schedule", (1,)),
    ]


def test_ondemand_tag_batch_schedules_one_end_of_batch_update(monkeypatch):
    from services import ondemand_pipeline as pipeline
    from services import tag_directory_index

    calls = []
    pipeline._gpu_queue.clear()
    pipeline._gpu_queue.append((1, "one.jpg", "image", b"image"))
    monkeypatch.setattr(
        pipeline, "_check_model_available", lambda name: name == "wd_tagger"
    )
    monkeypatch.setattr(pipeline, "_run_wd_tagger", lambda *_args: None)
    monkeypatch.setattr(
        tag_directory_index,
        "schedule_after_tag_task",
        lambda sources, **kwargs: calls.append((set(sources), kwargs))
        or {"status": "queued"},
    )
    pipeline._gpu_worker_running = True
    pipeline._gpu_worker()
    assert calls == [({"wd"}, {"wait": False})]
    assert pipeline._gpu_worker_running is False


def test_physical_mtime_change_does_not_invalidate_logical_index(index_env, monkeypatch):
    index = index_env["index"]
    result = index.build_full_index(run_id="logical-mtime-001", chunk_size=3)
    assert result["status"] == "ready"
    files = index_env["files"]
    stores = index_env["stores"]
    stat = os.stat(files)
    os.utime(files, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    for path in stores.values():
        value = os.stat(path)
        os.utime(path, ns=(value.st_atime_ns, value.st_mtime_ns + 5_000_000_000))
    assert index.current_revision()

    writer = sqlite3.connect(stores["wd"])
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE physical_only_probe(value INTEGER)")
        writer.execute("DROP TABLE physical_only_probe")
        writer.commit()
        assert Path(str(stores["wd"]) + "-wal").stat().st_size > 0
        assert index.current_revision()
    finally:
        writer.close()
    assert index.current_revision()


def test_logical_file_change_invalidates_and_incrementally_updates(index_env):
    index = index_env["index"]
    result = index.build_full_index(run_id="logical-change-001", chunk_size=3)
    assert result["status"] == "ready"
    engine = create_engine("sqlite:///" + index_env["files"].as_posix())
    try:
        with engine.begin() as connection:
            connection.execute(
                text("UPDATE files SET relative_path='B\\moved.jpg' WHERE id=1")
            )
            from services.file_directory_ledger import record_file_directory_change
            record_file_directory_change(
                connection, kind="upsert_files", file_ids=(1,)
            )
        assert index.current_revision() is None
        assert index.update_index(sources="wd")["status"] == "updated"
        assert index.current_revision()
        moved = index.read_children(_spec_for_index())
        assert moved is not None
        assert moved[0] == [("A", 2, True), ("AB", 1, True), ("B", 1, False), ("M", 1, True)]
    finally:
        engine.dispose()


def test_file_ledger_generation_gap_requires_full_rebuild(index_env):
    index = index_env["index"]
    assert index.build_full_index(run_id="file-gap", chunk_size=3)["status"] == "ready"
    with sqlite3.connect(index_env["files"]) as connection:
        connection.execute(
            "UPDATE file_directory_meta SET generation=2 WHERE id=1"
        )
        connection.execute(
            "INSERT INTO file_directory_changes"
            "(generation,part_index,part_count,kind,payload_json) "
            "VALUES(2,0,1,'upsert_files','{\"file_ids\":[1]}')"
        )
    assert index.current_revision() is None
    result = index.update_index(sources=("wd",))
    assert result["status"] == "needs_backfill"
    assert "ledger gap" in result["reason"]


def _spec_for_index():
    from services.tag_aggregate import TagFilterPolicy
    from services.tag_query import build_tag_query_spec

    return build_tag_query_spec("wd:1", TagFilterPolicy())


def test_missing_index_starts_background_build_for_any_profile(index_env, monkeypatch):
    import services.tag_directory_index as index

    monkeypatch.delenv("AISMART_TAG_DIRECTORY_INDEX_PROFILES", raising=False)
    monkeypatch.setattr(index, "_files_row_count", lambda: 10)
    monkeypatch.setattr(index, "status", lambda: {"state": "missing", "available": False})
    calls = []
    monkeypatch.setattr(
        index, "_spawn_worker",
        lambda *, run_id, resume: calls.append((run_id, resume))
        or {"status": "started", "pid": 123, "run_id": run_id},
    )
    result = index.ensure_index_background(reason="test")
    assert result["status"] == "started"
    assert calls and calls[0][1] is False
    assert index.is_enabled("photos")


def test_empty_library_waits_for_scan_then_starts_once(index_env, monkeypatch):
    index = index_env["index"]
    monkeypatch.setattr(index, "_files_row_count", lambda: 0)
    monkeypatch.setattr(index, "status", lambda: {"state": "missing", "available": False})
    calls = []
    monkeypatch.setattr(
        index, "_spawn_worker",
        lambda *, run_id, resume: calls.append((run_id, resume))
        or {"status": "started", "pid": 12, "run_id": run_id},
    )
    assert index.ensure_index_background(reason="startup")["status"] == "waiting_for_scan"
    assert calls == []
    assert index.ensure_index_background(
        reason="scan-complete", scan_complete=True
    )["status"] == "started"
    assert len(calls) == 1 and calls[0][1] is False


def test_cancelled_pending_is_selected_and_auto_resumed(index_env, monkeypatch):
    index = index_env["index"]

    class CancelImmediately:
        def is_set(self):
            return True

    cancelled = index.build_full_index(
        run_id="auto-resume-001", cancel_event=CancelImmediately()
    )
    assert cancelled["status"] == "cancelled"
    calls = []
    monkeypatch.setattr(
        index, "_spawn_worker",
        lambda *, run_id, resume: calls.append((run_id, resume))
        or {"status": "started", "pid": 34, "run_id": run_id},
    )
    result = index.ensure_index_background(reason="restart")
    assert result["status"] == "started"
    assert calls == [("auto-resume-001", True)]


def test_cancelled_rebuild_never_replaces_last_known_good(index_env):
    index = index_env["index"]
    ready = index.build_full_index(run_id="last-known-good", chunk_size=3)

    class CancelImmediately:
        def is_set(self):
            return True

    cancelled = index.build_full_index(
        run_id="cancelled-replacement", cancel_event=CancelImmediately()
    )
    assert cancelled["status"] == "cancelled"
    assert index.current_revision() == ready["revision"]
    assert index.status()["database"] == ready["database"]


def test_orphan_ready_snapshot_recovers_pointer_without_rebuild(index_env, monkeypatch):
    index = index_env["index"]
    from services.file_directory_ledger import ensure_schema_path

    ensure_schema_path(index_env["files"])
    identity = index._input_identity()
    run_id = index._automatic_run_id(identity)
    ready = index.build_full_index(run_id=run_id, chunk_size=3)
    index.pointer_path().unlink()
    monkeypatch.setattr(
        index, "_spawn_worker",
        lambda **_kwargs: pytest.fail("matching orphan must not rebuild"),
    )
    recovered = index.ensure_index_background(reason="orphan-recovery")
    assert recovered["status"] == "recovered"
    assert recovered["database"] == ready["database"]
    assert index.current_revision() == ready["revision"]


def test_corrupt_current_uses_live_fallback_and_queues_bypass(index_env, monkeypatch):
    index = index_env["index"]
    ready = index.build_full_index(run_id="corrupt-current", chunk_size=3)
    Path(ready["database"]).write_bytes(b"not-a-sqlite-database")
    calls = []
    monkeypatch.setattr(
        index, "_spawn_worker",
        lambda *, run_id, resume: calls.append((run_id, resume))
        or {"status": "started", "pid": 56, "run_id": run_id},
    )
    assert index.current_revision() is None
    result = index.ensure_index_background(reason="corrupt-current")
    assert result["status"] == "started"
    assert calls and calls[0][1] is False


def test_incompatible_current_schema_queues_v2_bypass(index_env, monkeypatch):
    index = index_env["index"]
    ready = index.build_full_index(run_id="old-schema", chunk_size=3)
    with sqlite3.connect(ready["database"]) as connection:
        connection.execute("UPDATE index_meta SET schema_version=1 WHERE id=1")
    calls = []
    monkeypatch.setattr(
        index, "_spawn_worker",
        lambda *, run_id, resume: calls.append((run_id, resume))
        or {"status": "started", "pid": 57, "run_id": run_id},
    )
    assert index.current_revision() is None
    result = index.ensure_index_background(reason="schema-upgrade")
    assert result["status"] == "started"
    assert calls and calls[0][1] is False


def test_failed_same_identity_pending_is_reported_without_retry(index_env, monkeypatch):
    index = index_env["index"]

    class CancelImmediately:
        def is_set(self):
            return True

    pending = index.build_full_index(
        run_id="failed-same-input", cancel_event=CancelImmediately()
    )
    with sqlite3.connect(pending["pending"]) as connection:
        connection.execute(
            "UPDATE index_meta SET state='stale',error='synthetic failure' WHERE id=1"
        )
    monkeypatch.setattr(
        index, "_spawn_worker",
        lambda **_kwargs: pytest.fail("same failed identity must not retry"),
    )
    result = index.ensure_index_background(reason="same-input-failure")
    assert result["status"] == "blocked_pending"
    assert result["error"] == "synthetic failure"


def test_worker_already_running_exit_does_not_create_retry_loop(index_env, monkeypatch):
    index = index_env["index"]
    identity = {
        "profile": "f",
        "schema_version": index.SCHEMA_VERSION,
        "source_revisions": {},
        "files_revision": {"generation": 0, "path_rule_version": 1},
        "source_generations": {},
    }
    monkeypatch.setattr(index, "status", lambda: {"state": "missing", "available": False})
    monkeypatch.setattr(index, "_input_identity", lambda: identity)
    monkeypatch.setattr(index, "_snapshot", lambda **_kwargs: None)
    monkeypatch.setattr(
        index, "ensure_index_background",
        lambda **_kwargs: pytest.fail("already-running exit must not auto-retry"),
    )
    index._watch_worker(SimpleNamespace(wait=lambda: 0))


def test_all_profiles_default_on_and_explicit_opt_out(index_env, monkeypatch):
    index = index_env["index"]
    monkeypatch.delenv("AISMART_TAG_DIRECTORY_INDEX_PROFILES", raising=False)
    assert all(index.is_enabled(profile) for profile in ("f", "photos", "test", "local"))
    monkeypatch.setenv("AISMART_TAG_DIRECTORY_INDEX_PROFILES", "f,photos")
    assert index.is_enabled("f") and index.is_enabled("photos")
    assert not index.is_enabled("test")
    monkeypatch.setenv("AISMART_TAG_DIRECTORY_INDEX_PROFILES", "off")
    assert not index.is_enabled("f")


def test_cross_process_writer_lease_allows_only_one_index_writer(index_env, tmp_path):
    index = index_env["index"]
    project_root = Path(__file__).resolve().parents[1]
    ready_file = tmp_path / "lease-ready"
    release_file = tmp_path / "lease-release"
    script = (
        "import sys,time\n"
        "from pathlib import Path\n"
        "from services.profile_lease import ProfileLease\n"
        "lease=ProfileLease(sys.argv[1],'test',lock_name='.tag_directory_index.lock')\n"
        "lease.acquire()\n"
        "Path(sys.argv[2]).write_text('ready',encoding='ascii')\n"
        "release=Path(sys.argv[3])\n"
        "while not release.exists(): time.sleep(0.01)\n"
        "lease.release()\n"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = ""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(index_env["root"]),
         str(ready_file), str(release_file)],
        cwd=str(project_root), env=environment,
    )
    try:
        deadline = time.monotonic() + 5
        while not ready_file.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready_file.is_file() and process.poll() is None
        assert index.build_full_index(run_id="lease-blocked")["status"] == "already_running"
    finally:
        release_file.write_text("release", encoding="ascii")
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
    assert process.returncode == 0
    assert index.build_full_index(run_id="lease-released", chunk_size=3)["status"] == "ready"
