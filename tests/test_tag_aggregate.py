# PURPOSE: Lock derived aggregate publication, synchronization, and read-fence contracts. WHEN: Change tag-store writes, aggregate lifecycle, or tag reads. MAINTAIN: Use only temporary numeric SQLite profiles. DO NOT: Create or query protected databases.
"""Aggregate tag-ledger contracts."""

import json
import sqlite3
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _configure_profile(monkeypatch, tmp_path):
    import config
    from models.database import initialize_tag_store

    database_dir = tmp_path / "database" / "demo"
    stores = database_dir / "demo_tag_stores"
    stores.mkdir(parents=True)
    paths = {
        source: stores / f"demo_tags_{source}.db"
        for source in ("wd", "ram", "scene", "user")
    }
    aggregate = stores / "demo_tags_all.db"
    files = database_dir / "demo_files.db"
    monkeypatch.setattr(config, "DATABASE_PROFILE", "demo", raising=False)
    monkeypatch.setattr(config, "DATABASE_DIR", str(database_dir), raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(files), raising=False)
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores), raising=False)
    for source, path in paths.items():
        monkeypatch.setattr(
            config, f"TAGS_{source.upper()}_DB_PATH", str(path), raising=False
        )
        initialize_tag_store(source, str(path))
    monkeypatch.setattr(
        config, "TAGS_AGGREGATE_DB_PATH", str(aggregate), raising=False
    )
    connection = sqlite3.connect(files)
    try:
        connection.execute(
            "CREATE TABLE files ("
            "id INTEGER PRIMARY KEY, file_type TEXT NOT NULL, modified_time TEXT)"
        )
        connection.executemany(
            "INSERT INTO files(id,file_type) VALUES (?,?)",
            [(1, "image"), (2, "video")],
        )
        connection.commit()
    finally:
        connection.close()
    return paths, aggregate, files


def _publish_aggregate(monkeypatch, tmp_path, generations=None):
    from services.tag_aggregate import (
        build_aggregate_receipt_payload,
        create_aggregate_schema,
        tag_aggregate_receipt_path,
    )

    paths, aggregate, files = _configure_profile(monkeypatch, tmp_path)
    states = generations or {source: (0, 0) for source in paths}
    connection = sqlite3.connect(aggregate)
    try:
        create_aggregate_schema(connection, source_states=states)
        connection.commit()
    finally:
        connection.close()
    receipt = build_aggregate_receipt_payload()
    Path(tag_aggregate_receipt_path()).write_text(
        json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8"
    )
    return paths, aggregate, files


def test_aggregate_path_is_profile_local_and_source_init_does_not_create_it(
    tmp_path, monkeypatch
):
    import config
    from models.database import initialize_tag_store
    from services.tag_store import tag_aggregate_path

    stores = tmp_path / "demo_tag_stores"
    aggregate = stores / "demo_tags_all.db"
    monkeypatch.setattr(config, "TAGS_AGGREGATE_DB_PATH", str(aggregate))

    assert tag_aggregate_path() == str(aggregate.resolve())
    initialize_tag_store("wd", str(stores / "demo_tags_wd.db"))
    assert not aggregate.exists()


def test_runtime_is_disabled_only_when_aggregate_and_receipt_are_both_absent(
    tmp_path, monkeypatch
):
    from services.tag_aggregate import (
        TagAggregateConfigurationError,
        inspect_tag_aggregate_runtime,
    )

    _paths, aggregate, _files = _configure_profile(monkeypatch, tmp_path)
    state = inspect_tag_aggregate_runtime()
    assert state.enabled is False
    assert state.reason == "not_migrated"
    assert not aggregate.exists()

    aggregate.touch()
    with pytest.raises(TagAggregateConfigurationError, match="receipt_missing"):
        inspect_tag_aggregate_runtime()


def test_runtime_requires_exact_published_receipt_and_four_initialized_states(
    tmp_path, monkeypatch
):
    from services.tag_aggregate import (
        TagAggregateConfigurationError,
        inspect_tag_aggregate_runtime,
        tag_aggregate_receipt_path,
    )

    _paths, aggregate, _files = _publish_aggregate(monkeypatch, tmp_path)
    state = inspect_tag_aggregate_runtime()
    assert state.enabled is True
    assert state.applied_generations == (0, 0, 0, 0)

    receipt_path = Path(tag_aggregate_receipt_path())
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["source_schema_sha256"]["wd"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(TagAggregateConfigurationError, match="source_schema_mismatch: wd"):
        inspect_tag_aggregate_runtime()

    receipt["source_schema_sha256"]["wd"] = state.source_schema_sha256["wd"]
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    connection = sqlite3.connect(aggregate)
    try:
        connection.execute(
            "DELETE FROM aggregate_source_state WHERE store_source='scene'"
        )
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(TagAggregateConfigurationError, match="source_state_incomplete"):
        inspect_tag_aggregate_runtime()


def test_explicit_migration_receipt_is_accepted_by_runtime(tmp_path, monkeypatch):
    import scripts.migrate_tag_aggregate as migration
    from services.tag_aggregate import inspect_tag_aggregate_runtime

    repository = tmp_path / "repo"
    run_root = repository / ".codex-runtime" / "aggregate-runtime"
    paths, aggregate, _files = _configure_profile(monkeypatch, run_root)
    database = aggregate.parents[1]
    signature = database / "demo_artifact_sig.db"
    connection = sqlite3.connect(signature)
    try:
        connection.execute(
            "CREATE TABLE artifact_signatures("
            "file_id INTEGER NOT NULL, dimension TEXT NOT NULL, signature TEXT NOT NULL)"
        )
        connection.commit()
    finally:
        connection.close()
    for source, path in paths.items():
        connection = sqlite3.connect(path)
        try:
            connection.execute("INSERT INTO tags(id,name) VALUES (1,?)", (source,))
            connection.execute(
                "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) "
                "VALUES (1,1,900,?,?)",
                (source if source != "user" else "user", 1 if source == "scene" else None),
            )
            connection.commit()
        finally:
            connection.close()
    monkeypatch.setattr(
        migration,
        "_writer_state",
        lambda *_args, **_kwargs: {"count": 0, "error": None, "processes": []},
    )

    result = migration.preflight_tag_aggregate(
        database,
        run_root / "backup",
        run_root / "migration.json",
        apply=True,
        run_id="runtime-receipt-001",
        repository_root=repository,
    )

    assert result["status"] == "published"
    state = inspect_tag_aggregate_runtime()
    assert state.enabled is True
    assert state.reason == "published"
    assert state.applied_generations == (0, 0, 0, 0)


def test_sync_applies_only_complete_next_generation_and_replay_is_idempotent(
    tmp_path, monkeypatch
):
    from services.tag_aggregate_sync import (
        IncompleteTagStoreChange,
        sync_pending_tag_changes,
    )
    from services.tag_store import record_tag_store_change
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    paths, aggregate, _files = _publish_aggregate(monkeypatch, tmp_path)
    engine = create_engine(f"sqlite:///{paths['wd']}")
    session = sessionmaker(bind=engine)()
    try:
        session.execute(text("INSERT INTO tags(id,name) VALUES (1,'alpha')"))
        session.execute(text(
            "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) "
            "VALUES (1,1,800,'wd',NULL)"
        ))
        assert record_tag_store_change(
            session, source="wd", kind="replace_files", file_ids=(1,)
        ) == 1
        session.commit()
    finally:
        session.close()
        engine.dispose()

    assert sync_pending_tag_changes(operation="test") == 1
    assert sync_pending_tag_changes(operation="test-replay") == 0
    connection = sqlite3.connect(aggregate)
    try:
        assert connection.execute(
            "SELECT store_source,source_tag_id,name FROM aggregate_tags"
        ).fetchall() == [("wd", 1, "alpha")]
        assert connection.execute(
            "SELECT store_source,file_id,source_tag_id,row_source,confidence,rank "
            "FROM aggregate_file_tags"
        ).fetchall() == [("wd", 1, 1, "wd", 800, None)]
        assert connection.execute(
            "SELECT applied_generation,applied_change_id "
            "FROM aggregate_source_state WHERE store_source='wd'"
        ).fetchone() == (1, 1)
    finally:
        connection.close()

    source = sqlite3.connect(paths["wd"])
    try:
        source.execute("UPDATE tag_store_meta SET generation=2 WHERE id=1")
        source.execute(
            "INSERT INTO tag_store_changes"
            "(generation,part_index,part_count,kind,payload_json) VALUES (2,0,2,?,?)",
            ("replace_files", json.dumps({
                "source": "wd", "file_ids": [1], "tag_ids": []
            }, sort_keys=True, separators=(",", ":"))),
        )
        source.commit()
    finally:
        source.close()

    with pytest.raises(IncompleteTagStoreChange, match="generation 2"):
        sync_pending_tag_changes(operation="test-incomplete")
    connection = sqlite3.connect(aggregate)
    try:
        assert connection.execute(
            "SELECT applied_generation FROM aggregate_source_state "
            "WHERE store_source='wd'"
        ).fetchone() == (1,)
    finally:
        connection.close()


def test_sync_crash_boundaries_leave_pending_or_advance_exactly_once(
    tmp_path, monkeypatch
):
    from services.tag_aggregate_sync import sync_pending_tag_changes
    from services.tag_store import record_tag_store_change
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    paths, aggregate, _files = _publish_aggregate(monkeypatch, tmp_path)
    engine = create_engine(f"sqlite:///{paths['ram']}")
    factory = sessionmaker(bind=engine)

    def write_generation(name, score):
        session = factory()
        try:
            session.execute(text(
                "INSERT INTO tags(id,name) VALUES (1,:name) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name"
            ), {"name": name})
            session.execute(text("DELETE FROM file_tags WHERE file_id=1"))
            session.execute(text(
                "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) "
                "VALUES (1,1,:score,'ram',NULL)"
            ), {"score": score})
            record_tag_store_change(
                session, source="ram", kind="replace_files", file_ids=(1,)
            )
            session.commit()
        finally:
            session.close()

    write_generation("first", 700)

    def crash_before(stage, **_details):
        if stage == "before_commit":
            raise RuntimeError("crash-before-commit")

    with pytest.raises(RuntimeError, match="crash-before-commit"):
        sync_pending_tag_changes(operation="crash-before", fault_hook=crash_before)
    connection = sqlite3.connect(aggregate)
    try:
        assert connection.execute(
            "SELECT applied_generation FROM aggregate_source_state "
            "WHERE store_source='ram'"
        ).fetchone() == (0,)
        assert connection.execute(
            "SELECT COUNT(*) FROM aggregate_file_tags WHERE store_source='ram'"
        ).fetchone() == (0,)
    finally:
        connection.close()

    assert sync_pending_tag_changes(operation="after-before-crash") == 1
    write_generation("second", 900)

    def crash_after(stage, **_details):
        if stage == "after_commit":
            raise RuntimeError("crash-after-commit")

    with pytest.raises(RuntimeError, match="crash-after-commit"):
        sync_pending_tag_changes(operation="crash-after", fault_hook=crash_after)
    assert sync_pending_tag_changes(operation="after-after-crash") == 0
    connection = sqlite3.connect(aggregate)
    try:
        assert connection.execute(
            "SELECT applied_generation FROM aggregate_source_state "
            "WHERE store_source='ram'"
        ).fetchone() == (2,)
        assert connection.execute(
            "SELECT name FROM aggregate_tags WHERE store_source='ram'"
        ).fetchone() == ("second",)
    finally:
        connection.close()
        engine.dispose()


def test_fresh_read_uses_aggregate_only_when_current_and_filters_non_images(
    tmp_path, monkeypatch
):
    import services.tag_aggregate as aggregate_service
    from services.tag_aggregate_sync import sync_pending_tag_changes
    from services.tag_store import record_tag_store_change
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    paths, _aggregate, _files = _publish_aggregate(monkeypatch, tmp_path)
    engine = create_engine(f"sqlite:///{paths['scene']}")
    session = sessionmaker(bind=engine)()
    try:
        session.execute(text("INSERT INTO tags(id,name) VALUES (1,'room')"))
        session.execute(text(
            "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) VALUES "
            "(1,1,900,'scene',1),(2,1,800,'scene',2),(3,1,700,'scene',3)"
        ))
        record_tag_store_change(
            session, source="scene", kind="replace_files", file_ids=(1, 2, 3)
        )
        session.commit()
    finally:
        session.close()
        engine.dispose()

    direct_rows, direct_token = aggregate_service.read_tag_list_snapshot()
    assert [row for row in direct_rows if row["store_source"] == "scene"] == [{
        "store_source": "scene", "source_tag_id": 1, "name": "room",
        "created_time": direct_rows[0]["created_time"], "file_count": 1,
    }]
    assert direct_token.used_aggregate is False

    assert sync_pending_tag_changes(operation="read-test") == 1
    aggregate_rows, aggregate_token = aggregate_service.read_tag_list_snapshot()
    scene_rows = [row for row in aggregate_rows if row["store_source"] == "scene"]
    assert scene_rows[0]["file_count"] == 1
    assert aggregate_token.used_aggregate is True
    file_ids, file_token = aggregate_service.read_tag_file_ids_snapshot("scene", 1)
    assert file_ids == [1]
    assert file_token.used_aggregate is True


def test_long_lived_files_revision_detects_external_commit_and_retries_once(
    tmp_path, monkeypatch
):
    import services.tag_aggregate as aggregate_service

    _paths, _aggregate, files = _publish_aggregate(monkeypatch, tmp_path)
    before = aggregate_service.read_files_revision()
    writer = sqlite3.connect(files)
    try:
        writer.execute("INSERT INTO files(id,file_type) VALUES (3,'image')")
        writer.commit()
    finally:
        writer.close()
    after = aggregate_service.read_files_revision()
    assert after.data_version != before.data_version

    original = aggregate_service._query_tag_rows
    changed = {"done": False}

    def query_then_change(use_aggregate):
        rows = original(use_aggregate)
        if not changed["done"]:
            changed["done"] = True
            connection = sqlite3.connect(files)
            try:
                connection.execute("INSERT INTO files(id,file_type) VALUES (4,'image')")
                connection.commit()
            finally:
                connection.close()
        return rows

    monkeypatch.setattr(aggregate_service, "_query_tag_rows", query_then_change)
    _rows, token = aggregate_service.read_tag_list_snapshot()
    assert changed["done"] is True
    assert token.attempt == 2
    aggregate_service.close_tag_aggregate_resources()


def test_tag_api_fails_closed_with_stable_503_when_snapshot_keeps_changing(
    monkeypatch,
):
    import asyncio
    from fastapi import HTTPException
    import routes.tags as tag_routes
    from services.tag_aggregate import TagViewChanging

    def changing(_policy):
        raise TagViewChanging("tag_view_changing")

    monkeypatch.setattr(tag_routes, "read_tag_list_snapshot", changing)
    tag_routes.invalidate_tags_cache()
    with pytest.raises(HTTPException) as caught:
        asyncio.run(tag_routes.get_all_tags())
    assert caught.value.status_code == 503
    assert caught.value.detail == "tag_view_changing"


def test_tag_files_api_allows_only_one_snapshot_retry(monkeypatch):
    import asyncio
    from fastapi import HTTPException
    import routes.tags as tag_routes
    from services.tag_aggregate import TagViewChanging

    calls = []

    def changing(_source, _tag_id, *, policy, max_attempts):
        assert policy.wd_min_milli == 750
        calls.append(max_attempts)
        raise TagViewChanging("tag_view_changing")

    monkeypatch.setattr(tag_routes, "read_tag_files_snapshot", changing)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(tag_routes.get_tag_files("wd:1"))
    assert caught.value.status_code == 503
    assert caught.value.detail == "tag_view_changing"
    assert calls == [1, 1]


def test_background_sync_emits_needs_judgment_once_and_preserves_change(
    tmp_path, monkeypatch
):
    from services.tag_aggregate_sync import TagAggregateSyncService

    paths, aggregate, _files = _publish_aggregate(monkeypatch, tmp_path)
    source = sqlite3.connect(paths["wd"])
    try:
        source.execute("UPDATE tag_store_meta SET generation=1 WHERE id=1")
        source.execute(
            "INSERT INTO tag_store_changes"
            "(generation,part_index,part_count,kind,payload_json) VALUES (1,0,2,?,?)",
            ("replace_files", json.dumps({
                "source": "wd", "file_ids": [1], "tag_ids": []
            }, sort_keys=True, separators=(",", ":"))),
        )
        source.commit()
    finally:
        source.close()

    service = TagAggregateSyncService("fatal-test", poll_seconds=0.01).start()
    assert service._thread is not None
    service._thread.join(timeout=2)
    assert service._thread.is_alive() is False
    assert service.fatal_error == {
        "event": "needs_judgment",
        "reason": "tag_aggregate_sync_failed",
        "error_type": "IncompleteTagStoreChange",
        "error": "generation 1 is incomplete",
    }
    service.stop()
    source = sqlite3.connect(paths["wd"])
    aggregate_connection = sqlite3.connect(aggregate)
    try:
        assert source.execute(
            "SELECT COUNT(*) FROM tag_store_changes WHERE generation=1"
        ).fetchone() == (1,)
        assert aggregate_connection.execute(
            "SELECT applied_generation FROM aggregate_source_state "
            "WHERE store_source='wd'"
        ).fetchone() == (0,)
    finally:
        source.close()
        aggregate_connection.close()


def test_aggregate_sync_snapshot_reports_applied_pending_and_oldest_age(
    tmp_path, monkeypatch
):
    from services.tag_aggregate_sync import TagAggregateSyncService

    paths, _aggregate, _files = _publish_aggregate(monkeypatch, tmp_path)
    source = sqlite3.connect(paths["scene"])
    try:
        source.execute("UPDATE tag_store_meta SET generation=1 WHERE id=1")
        source.execute(
            "INSERT INTO tag_store_changes"
            "(generation,part_index,part_count,kind,payload_json,created_time) "
            "VALUES (1,0,1,'replace_files',?,datetime('now','-5 seconds'))",
            (json.dumps({
                "source": "scene", "file_ids": [1], "tag_ids": [],
            }, sort_keys=True, separators=(",", ":")),),
        )
        source.commit()
    finally:
        source.close()

    snapshot = TagAggregateSyncService("snapshot-test").snapshot(fresh=True)

    assert snapshot["enabled"] is True
    assert snapshot["sources"]["scene"]["source_generation"] == 1
    assert snapshot["sources"]["scene"]["applied_generation"] == 0
    assert snapshot["sources"]["scene"]["pending_generations"] == 1
    assert snapshot["sources"]["scene"]["oldest_pending_age_seconds"] >= 4.0
    assert snapshot["pending_generations"] == 1
    assert snapshot["oldest_pending_age_seconds"] >= 4.0


def test_source_snapshot_reads_only_scene_without_replacing_full_cache(
    tmp_path, monkeypatch
):
    from services import tag_aggregate_sync
    from services.tag_aggregate_sync import TagAggregateSyncService

    paths, aggregate, _files = _publish_aggregate(monkeypatch, tmp_path)
    source = sqlite3.connect(paths["scene"])
    try:
        source.execute("UPDATE tag_store_meta SET generation=1 WHERE id=1")
        source.execute(
            "INSERT INTO tag_store_changes"
            "(generation,part_index,part_count,kind,payload_json,created_time) "
            "VALUES (1,0,1,'replace_files',?,datetime('now','-5 seconds'))",
            (json.dumps({
                "source": "scene", "file_ids": [1], "tag_ids": [],
            }, sort_keys=True, separators=(",", ":")),),
        )
        source.commit()
    finally:
        source.close()

    opened = []
    original_open = tag_aggregate_sync._read_only_connection

    def observe_open(path, **kwargs):
        opened.append(Path(path).resolve())
        return original_open(path, **kwargs)

    monkeypatch.setattr(tag_aggregate_sync, "_read_only_connection", observe_open)
    service = TagAggregateSyncService("source-snapshot")
    cached = {
        "enabled": True,
        "observed_monotonic_seconds": 1.0,
        "sources": {"wd": {"applied_generation": 9}},
    }
    service._last_snapshot = cached

    before = time.monotonic()
    scene = service.source_snapshot("scene")
    after = time.monotonic()

    assert opened == [aggregate.resolve(), paths["scene"].resolve()]
    assert scene["enabled"] is True
    assert scene["sources"] == {
        "scene": {
            "source_generation": 1,
            "applied_generation": 0,
            "pending_generations": 1,
            "oldest_pending_age_seconds": pytest.approx(
                scene["oldest_pending_age_seconds"]
            ),
        },
    }
    assert scene["oldest_pending_age_seconds"] >= 4.0
    assert before <= scene["observed_monotonic_seconds"] <= after
    assert service.snapshot() == cached

    opened.clear()
    full = service.snapshot(fresh=True)

    assert opened == [
        aggregate.resolve(),
        *(paths[source].resolve() for source in ("wd", "ram", "scene", "user")),
    ]
    assert set(full["sources"]) == {"wd", "ram", "scene", "user"}


def test_source_snapshot_rejects_unknown_source_without_opening_sqlite(
    monkeypatch,
):
    from services import tag_aggregate_sync
    from services.tag_aggregate_sync import TagAggregateSyncService

    monkeypatch.setattr(
        tag_aggregate_sync,
        "_read_only_connection",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("invalid source must not query SQLite")
        ),
    )

    with pytest.raises(ValueError, match="unknown aggregate source"):
        TagAggregateSyncService("invalid-source").source_snapshot("unknown")


def test_source_snapshot_timestamp_precedes_source_generation_read(
    tmp_path, monkeypatch,
):
    from services import tag_aggregate_sync
    from services.tag_aggregate_sync import TagAggregateSyncService

    paths, _aggregate, _files = _publish_aggregate(monkeypatch, tmp_path)
    events = []
    original_open = tag_aggregate_sync._read_only_connection

    class ObservedConnection:
        def __init__(self, connection, source_path):
            self.connection = connection
            self.source_path = Path(source_path).resolve()

        def execute(self, sql, *args):
            if (
                self.source_path == paths["scene"].resolve()
                and "SELECT generation FROM tag_store_meta" in sql
            ):
                events.append("source_generation")
            return self.connection.execute(sql, *args)

        def close(self):
            self.connection.close()

    def observed_open(path, **kwargs):
        return ObservedConnection(original_open(path, **kwargs), path)

    monkeypatch.setattr(
        tag_aggregate_sync, "_read_only_connection", observed_open,
    )
    monkeypatch.setattr(
        tag_aggregate_sync.time,
        "monotonic",
        lambda: events.append("observed") or 42.0,
    )

    snapshot = TagAggregateSyncService("timestamp-order").source_snapshot(
        "scene"
    )

    assert events.index("observed") < events.index("source_generation")
    assert snapshot["observed_monotonic_seconds"] == 42.0


def test_aggregate_sync_service_returns_an_isolated_cached_snapshot(monkeypatch):
    from services import tag_aggregate_sync

    service = tag_aggregate_sync.TagAggregateSyncService("cached-snapshot")
    service._last_snapshot = {
        "enabled": True,
        "observed_monotonic_seconds": 10.0,
        "pending_generations": 0,
        "oldest_pending_age_seconds": 0.0,
        "sources": {"scene": {"applied_generation": 3}},
    }
    monkeypatch.setattr(
        tag_aggregate_sync,
        "read_tag_aggregate_sync_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cached snapshot must not query SQLite")
        ),
    )

    first = service.snapshot()
    first["sources"]["scene"]["applied_generation"] = 99

    assert service.snapshot()["sources"]["scene"]["applied_generation"] == 3


def test_aggregate_sync_service_cache_miss_never_queries_sqlite(monkeypatch):
    from services import tag_aggregate_sync

    service = tag_aggregate_sync.TagAggregateSyncService("missing-cache")
    reads = []
    monkeypatch.setattr(
        tag_aggregate_sync,
        "read_tag_aggregate_sync_snapshot",
        lambda *_args, **_kwargs: reads.append("unexpected"),
    )

    with pytest.raises(RuntimeError, match="snapshot cache is unavailable"):
        service.snapshot()

    assert reads == []


def test_aggregate_sync_service_can_refresh_an_event_time_snapshot(monkeypatch):
    from services import tag_aggregate_sync

    service = tag_aggregate_sync.TagAggregateSyncService("fresh-snapshot")
    service._last_snapshot = {"enabled": True, "generation": 1}
    fresh = {
        "enabled": True,
        "observed_monotonic_seconds": 12.5,
        "generation": 2,
    }
    calls = []

    def read(runtime):
        calls.append(runtime)
        return fresh

    monkeypatch.setattr(
        tag_aggregate_sync, "read_tag_aggregate_sync_snapshot", read,
    )

    assert service.snapshot(fresh=True) == fresh
    assert calls == [None]
    assert service.snapshot() == fresh


def test_aggregate_sync_polling_does_not_open_telemetry_snapshots(monkeypatch):
    from services import tag_aggregate_sync

    completed = threading.Event()
    runtime = SimpleNamespace(enabled=True)
    reads = []
    syncs = []

    class Lease:
        @staticmethod
        def release():
            return None

    def sync(active_runtime):
        assert active_runtime is runtime
        syncs.append(len(syncs) + 1)
        if len(syncs) == 3:
            completed.set()

    def read(active_runtime):
        assert active_runtime is runtime
        reads.append(len(reads) + 1)
        return {
            "enabled": True,
            "observed_monotonic_seconds": float(len(reads)),
            "applied_generations": {"scene": 0},
            "pending_generations": 0,
            "oldest_pending_age_seconds": 0.0,
            "sources": {"scene": {"applied_generation": 0}},
        }

    monkeypatch.setattr(
        tag_aggregate_sync, "inspect_tag_aggregate_runtime", lambda: runtime
    )
    monkeypatch.setattr(
        tag_aggregate_sync, "_acquire_aggregate_lease", lambda _operation: Lease()
    )
    monkeypatch.setattr(tag_aggregate_sync, "_sync_with_runtime", sync)
    monkeypatch.setattr(
        tag_aggregate_sync, "read_tag_aggregate_sync_snapshot", read
    )
    service = tag_aggregate_sync.TagAggregateSyncService(
        "bounded-snapshots", poll_seconds=0.001
    ).start()

    assert completed.wait(timeout=2)
    service.stop(drain=False)

    assert len(syncs) >= 3
    assert len(reads) == 1
    assert service.snapshot()["applied_generations"] == {"scene": 0}
    assert len(reads) == 1
    assert service.snapshot(fresh=True)["applied_generations"] == {"scene": 0}
    assert len(reads) == 2


def test_local_runner_turns_sync_fatal_into_needs_judgment_exit(tmp_path):
    from services import local_runner

    fatal = {
        "event": "needs_judgment",
        "reason": "tag_aggregate_sync_failed",
        "error_type": "RuntimeError",
        "error": "fixture",
    }

    class Service:
        def stop(self):
            return fatal

    evidence = tmp_path / "runner.jsonl"
    assert local_runner._finish_with_tag_aggregate(
        0, Service(), evidence_path=str(evidence)
    ) == local_runner.NEEDS_JUDGMENT_EXIT
    assert json.loads(evidence.read_text(encoding="utf-8")) == fatal


def test_local_runner_preserves_sync_fatal_after_existing_gate_failure(tmp_path):
    from services import local_runner

    original = {
        "event": "needs_judgment",
        "reason": "gpu_monitor_exited",
    }
    fatal = {
        "event": "needs_judgment",
        "reason": "tag_aggregate_sync_stop_failed",
        "error_type": "RuntimeError",
        "error": "drain failed",
    }

    class Service:
        @staticmethod
        def stop():
            return fatal

    evidence = tmp_path / "runner.jsonl"
    local_runner._write_evidence(evidence, original)

    assert local_runner._finish_with_tag_aggregate(
        local_runner.NEEDS_JUDGMENT_EXIT,
        Service(),
        evidence_path=evidence,
    ) == local_runner.NEEDS_JUDGMENT_EXIT
    assert [json.loads(line) for line in evidence.read_text(
        encoding="utf-8"
    ).splitlines()] == [original, fatal]


def test_files_revision_reader_is_safe_across_threads(tmp_path):
    """The revision reader is a process singleton used from the asyncio
    thread pool; every thread must get its own SQLite connection."""
    import services.tag_aggregate as aggregate_service

    store = tmp_path / "files_rev.db"
    connection = sqlite3.connect(store)
    try:
        connection.execute(
            "CREATE TABLE files(id INTEGER PRIMARY KEY, file_type TEXT)"
        )
        connection.commit()
    finally:
        connection.close()

    reader = aggregate_service._FilesRevisionReader(str(store))
    # First use happens on the constructing (main) thread.
    main_result = reader.read()
    assert isinstance(main_result.data_version, int)
    assert isinstance(main_result.main_size, int)

    errors = []

    def worker(tag):
        try:
            for _ in range(10):
                result = reader.read()
                assert isinstance(result.data_version, int)
                assert isinstance(result.main_mtime_ns, int)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append((tag, repr(exc)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []

    # close() only drops the current thread's connection; later reads rebuild.
    reader.close()
    after_close = reader.read()
    assert isinstance(after_close.data_version, int)
    reader.close()


def test_tag_view_token_is_current_accepts_forward_source_generation():
    """打标进程正常写入（source generation 单调递增）时，旧快照仍视为有效。

    网页在打标期间读标签：token 快照之后 generation 前进（写入新增），
    files 库未变 → is_current 应为 True，避免点标签永远 503。
    """
    import services.tag_aggregate as aggregate_service

    files = aggregate_service.FilesRevision(
        data_version=2, main_size=100, main_mtime_ns=1, wal_size=0, wal_mtime_ns=0
    )
    old_token = aggregate_service.TagViewToken(
        source_generations_before=(100, 0, 0, 0),
        source_generations_after=(105, 0, 0, 0),
        files_before=files,
        files_after=files,
        aggregate_generations_before=None,
        aggregate_generations_after=None,
        used_aggregate=False,
        attempt=1,
    )
    current_token = aggregate_service.TagViewToken(
        source_generations_before=(110, 0, 0, 0),
        source_generations_after=(110, 0, 0, 0),
        files_before=files,
        files_after=files,
        aggregate_generations_before=None,
        aggregate_generations_after=None,
        used_aggregate=False,
        attempt=1,
    )
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            aggregate_service, "read_tag_view_revision", lambda: current_token
        )
        # 前进（105 -> 110）：有效
        assert aggregate_service.tag_view_token_is_current(old_token) is True
        # 回退（token 快照 105 之后数据回退到 90）：失效
        regressed = aggregate_service.TagViewToken(
            source_generations_before=(105, 0, 0, 0),
            source_generations_after=(105, 0, 0, 0),
            files_before=files,
            files_after=files,
            aggregate_generations_before=None,
            aggregate_generations_after=None,
            used_aggregate=False,
            attempt=1,
        )
        regressed_current = aggregate_service.TagViewToken(
            source_generations_before=(90, 0, 0, 0),
            source_generations_after=(90, 0, 0, 0),
            files_before=files,
            files_after=files,
            aggregate_generations_before=None,
            aggregate_generations_after=None,
            used_aggregate=False,
            attempt=1,
        )
        monkeypatch.setattr(
            aggregate_service, "read_tag_view_revision", lambda: regressed_current
        )
        assert aggregate_service.tag_view_token_is_current(regressed) is False
        # files 库变化：失效
        changed_files = aggregate_service.FilesRevision(
            data_version=3, main_size=200, main_mtime_ns=2, wal_size=0, wal_mtime_ns=0
        )
        changed = aggregate_service.TagViewToken(
            source_generations_before=(110, 0, 0, 0),
            source_generations_after=(110, 0, 0, 0),
            files_before=changed_files,
            files_after=changed_files,
            aggregate_generations_before=None,
            aggregate_generations_after=None,
            used_aggregate=False,
            attempt=1,
        )
        assert aggregate_service.tag_view_token_is_current(changed) is False
    finally:
        monkeypatch.undo()
