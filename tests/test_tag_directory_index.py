# PURPOSE: Lock the persistent tag-directory index, end-of-task update, cache,
#          backfill, and resume contracts.
# WHEN: Change the derived tag-directory read model or its task hooks.
# MAINTAIN: All databases are synthetic temporary stores; production F data is
#           never opened by this suite.
# DO NOT: Start a service or modify database/f.

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest


SOURCES = ("wd", "ram", "scene", "user")


def _make_store(path: Path, source: str) -> None:
    check = (
        "source = 'wd'" if source == "wd" else
        "source = 'ram'" if source == "ram" else
        "source = 'scene'" if source == "scene" else
        "source NOT IN ('wd','ram','scene')"
    )
    with sqlite3.connect(path) as connection:
        connection.executescript(
            "CREATE TABLE tags(id INTEGER PRIMARY KEY,name TEXT NOT NULL,created_time TEXT);"
            "CREATE TABLE file_tags("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,file_id INTEGER NOT NULL,"
            "tag_id INTEGER NOT NULL,confidence INTEGER,source TEXT NOT NULL,rank INTEGER,"
            f"CHECK({check}),UNIQUE(file_id,tag_id,source));"
            "CREATE TABLE tag_store_meta(id INTEGER PRIMARY KEY CHECK(id=1),generation INTEGER NOT NULL);"
            "INSERT INTO tag_store_meta VALUES(1,0);"
            "CREATE TABLE tag_store_changes("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,generation INTEGER NOT NULL,"
            "part_index INTEGER NOT NULL,part_count INTEGER NOT NULL,kind TEXT NOT NULL,"
            "payload_json TEXT NOT NULL,created_time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,"
            "UNIQUE(generation,part_index));"
            "CREATE INDEX ix_file_tags_file_id ON file_tags(file_id);"
            "CREATE INDEX ix_file_tags_tag_conf ON file_tags(tag_id,file_id,confidence,rank);"
        )


@pytest.fixture()
def index_env(tmp_path, monkeypatch):
    import config
    from services import tag_directory_index
    from services.tag_aggregate import close_tag_aggregate_resources

    database_dir = tmp_path / "database"
    database_dir.mkdir()
    files_path = database_dir / "files.db"
    with sqlite3.connect(files_path) as connection:
        connection.execute(
            "CREATE TABLE files("
            "id INTEGER PRIMARY KEY,relative_path TEXT NOT NULL,file_type TEXT NOT NULL,"
            "extension TEXT NOT NULL,modified_time TEXT,is_excluded INTEGER NOT NULL DEFAULT 0)"
        )
        rows = [
            (1, "A\\one\\a.jpg", "image", ".jpg", "2024-01-10 00:00:00", 0),
            (2, "A\\one\\b.png", "image", ".png", "2024-02-10 00:00:00", 0),
            (3, "A\\two\\c.mp4", "video", ".mp4", "2024-01-10 00:00:00", 0),
            (4, "AB\\wrong\\d.jpg", "image", ".jpg", "2024-01-10 00:00:00", 0),
                (5, "M\\deep\\leaf\\e.jpg", "image", ".jpg", "2024-01-10 00:00:00", 0),
            (6, "A\\one\\excluded.jpg", "image", ".jpg", "2024-01-10 00:00:00", 1),
        ]
        connection.executemany("INSERT INTO files VALUES(?,?,?,?,?,?)", rows)

    stores = database_dir / "tag_stores"
    stores.mkdir()
    paths = {}
    for source in SOURCES:
        path = stores / f"tags_{source}.db"
        _make_store(path, source)
        paths[source] = path
    with sqlite3.connect(paths["wd"]) as connection:
        connection.executemany(
            "INSERT INTO tags(id,name) VALUES(?,?)",
            [(1, "outdoors"), (2, "small")],
        )
        connection.executemany(
            "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) VALUES(?,?,?,?,?)",
            [
                (1, 1, 900, "wd", None), (2, 1, 900, "wd", None),
                (3, 1, 900, "wd", None), (4, 1, 900, "wd", None),
                (5, 1, 800, "wd", None), (6, 1, 900, "wd", None),
                (1, 2, 600, "wd", None),
            ],
        )
        connection.execute("UPDATE tag_store_meta SET generation=1 WHERE id=1")
        connection.execute(
            "INSERT INTO tag_store_changes(generation,part_index,part_count,kind,payload_json) "
            "VALUES(1,0,1,'replace_files',?)",
            (json.dumps({"source": "wd", "file_ids": [1, 2, 3, 4, 5, 6], "tag_ids": []}),),
        )
    with sqlite3.connect(paths["user"]) as connection:
        connection.executemany(
            "INSERT INTO tags(id,name) VALUES(?,?)",
            [(1, "manual")],
        )
        connection.executemany(
            "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) VALUES(?,?,?,?,?)",
            [(1, 1, 1000, "user", None), (1, 1, 1000, "llm", None),
             (2, 1, 1000, "user", None)],
        )
        connection.execute("UPDATE tag_store_meta SET generation=1 WHERE id=1")
        connection.execute(
            "INSERT INTO tag_store_changes(generation,part_index,part_count,kind,payload_json) "
            "VALUES(1,0,1,'replace_files',?)",
            (json.dumps({"source": "user", "file_ids": [1, 2], "tag_ids": [1]}),),
        )

    monkeypatch.setattr(config, "DATABASE_PROFILE", "f", raising=False)
    monkeypatch.setattr(config, "DATABASE_DIR", str(database_dir), raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(files_path), raising=False)
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores), raising=False)
    monkeypatch.setattr(config, "TAGS_AGGREGATE_DB_PATH", str(stores / "tags_all.db"), raising=False)
    for source, path in paths.items():
        monkeypatch.setattr(config, f"TAGS_{source.upper()}_DB_PATH", str(path), raising=False)
    monkeypatch.setenv("AISMART_TAG_DIRECTORY_INDEX_DIR", str(database_dir / "directory-index"))
    monkeypatch.setenv("AISMART_TAG_DIRECTORY_INDEX_PROFILES", "f")
    tag_directory_index.reset_scheduler_for_tests()
    close_tag_aggregate_resources()
    yield {
        "index": tag_directory_index,
        "config": config,
        "files": files_path,
        "stores": paths,
        "root": database_dir,
    }
    tag_directory_index.reset_scheduler_for_tests()
    close_tag_aggregate_resources()


def _spec(key="wd:1", **kwargs):
    from services.tag_aggregate import TagFilterPolicy
    from services.tag_query import build_tag_query_spec

    return build_tag_query_spec(key, TagFilterPolicy(), **kwargs)


def _append_change(path: Path, generation: int, file_ids: list[int], tag_ids: list[int] | None = None):
    payload = json.dumps({"source": "wd", "file_ids": file_ids, "tag_ids": tag_ids or []})
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE tag_store_meta SET generation=? WHERE id=1", (generation,))
        connection.execute(
            "INSERT INTO tag_store_changes(generation,part_index,part_count,kind,payload_json) "
            "VALUES(?,0,1,'replace_files',?)", (generation, payload)
        )


def test_incremental_source_join_keeps_temp_sort_in_memory_and_stores_readonly(index_env):
    from contextlib import closing

    index = index_env["index"]
    file_ids = range(1, 7)
    with closing(index._open_incremental_source("wd")) as reader:
        assert reader.execute("PRAGMA temp_store").fetchone() == (2,)
        assert reader.execute("PRAGMA query_only").fetchone() == (1,)
        assert len(index._fetch_current_rows("wd", file_ids, connection=reader)) == 7
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            reader.execute("DELETE FROM file_tags")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            reader.execute("DELETE FROM live_files.files")
    assert len(index._fetch_current_rows("wd", file_ids)) == 7


def test_full_build_publishes_relative_tree_and_fast_lookup(index_env):
    index = index_env["index"]
    result = index.build_full_index(run_id="full-001", chunk_size=2)
    assert result["status"] == "ready"
    assert Path(result["database"]).is_file()
    assert index.current_revision()

    rows = index.read_children(_spec())
    assert rows is not None
    children, token = rows
    assert children == [("A", 3, True), ("AB", 1, True), ("M", 1, True)]
    assert token.cache_identity[0] == "tag-directory-index"
    assert index.update_index(sources="wd")["status"] == "unchanged"

    with sqlite3.connect(result["database"]) as connection:
        paths = [row[0] for row in connection.execute("SELECT canonical_path FROM paths")]
        applied = {
            (row[0], row[1]): row[2]
            for row in connection.execute(
                "SELECT source,generation,change_id FROM applied_changes"
            )
        }
    assert all(not path.startswith(("C:", "E:", "/")) for path in paths if path)
    assert applied[('wd', 1)] > 0
    assert applied[('user', 1)] > 0


def test_nondefault_filter_uses_member_snapshot_and_user_is_distinct(index_env):
    index = index_env["index"]
    index.build_full_index(run_id="full-002", chunk_size=3)
    filtered = index.read_children(
        _spec(file_type="image", extensions=".jpg", timeline="2024-01")
    )
    assert filtered is not None
    assert filtered[0] == [("A", 1, True), ("AB", 1, True), ("M", 1, True)]
    user = index.read_children(_spec("user:1"))
    assert user is not None
    assert user[0] == [("A", 2, True)]


def test_incremental_replace_delete_and_path_change_update_nodes(index_env):
    index = index_env["index"]
    stores = index_env["stores"]
    index.build_full_index(run_id="full-003", chunk_size=4)

    with sqlite3.connect(index_env["files"]) as connection:
        connection.execute("UPDATE files SET relative_path='B\\moved\\a.jpg' WHERE id=1")
    with sqlite3.connect(stores["wd"]) as connection:
        connection.execute("DELETE FROM file_tags WHERE file_id=1")
        connection.execute(
            "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) VALUES(1,1,900,'wd',NULL)"
        )
    _append_change(stores["wd"], 2, [1])
    updated = index.update_index(sources=("wd",), file_ids=(1,))
    assert updated["status"] == "updated"
    rows = index.read_children(_spec())
    assert rows is not None
    assert rows[0] == [("A", 2, True), ("AB", 1, True), ("B", 1, True), ("M", 1, True)]

    with sqlite3.connect(stores["wd"]) as connection:
        connection.execute("DELETE FROM file_tags WHERE file_id=2")
    _append_change(stores["wd"], 3, [2])
    updated = index.update_index(sources=("wd",))
    assert updated["status"] == "updated"
    rows = index.read_children(_spec())
    assert rows is not None
    assert rows[0] == [("A", 1, True), ("AB", 1, True), ("B", 1, True), ("M", 1, True)]


def test_incremental_update_and_startup_repair_keep_pointer_revision_current(
    index_env, monkeypatch,
):
    index = index_env["index"]
    ready = index.build_full_index(run_id="pointer-revision", chunk_size=4)

    with sqlite3.connect(index_env["stores"]["wd"]) as connection:
        connection.execute("DELETE FROM file_tags WHERE file_id=2")
    _append_change(index_env["stores"]["wd"], 2, [2])
    updated = index.update_index(sources=("wd",))
    assert updated["status"] == "updated"

    pointer_path = index.pointer_path()
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert pointer["revision"] == updated["revision"]
    assert pointer["source_generations"]["wd"] == 2

    pointer["revision"] = ready["revision"]
    pointer["source_generations"]["wd"] = 1
    pointer_path.write_text(
        json.dumps(pointer, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        index, "_spawn_worker",
        lambda **_kwargs: pytest.fail("valid snapshot pointer repair must not rebuild"),
    )
    ensured = index.ensure_index_background(reason="pointer-repair")
    assert ensured == {
        "status": "ready",
        "available": True,
        "pointer_refreshed": True,
    }
    repaired = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert repaired["revision"] == updated["revision"]
    assert repaired["source_generations"]["wd"] == 2
    assert index.current_revision() == updated["revision"]


def test_resume_from_cancelled_pending_and_missing_index_is_safe(index_env, monkeypatch):
    index = index_env["index"]

    class CancelAfterFirstCheck:
        def __init__(self):
            self.calls = 0

        def is_set(self):
            self.calls += 1
            return self.calls > 1

    cancelled = index.build_full_index(
        run_id="resume-001", chunk_size=1, cancel_event=CancelAfterFirstCheck()
    )
    assert cancelled["status"] == "cancelled"
    pending_status = index.status()
    assert pending_status["state"] == "cancelled"
    assert pending_status["pending"]["run_id"] == "resume-001"
    resumed = index.build_full_index(run_id="resume-001", resume=True, chunk_size=3)
    assert resumed["status"] == "ready"
    assert index.read_children(_spec()) is not None

    # An explicit opt-out prevents the automatic missing-index worker.
    missing_dir = index_env["root"] / "missing-index"
    monkeypatch.setenv("AISMART_TAG_DIRECTORY_INDEX_DIR", str(missing_dir))
    monkeypatch.setenv("AISMART_DISABLE_TAG_DIRECTORY_AUTOBUILD", "1")
    index.reset_scheduler_for_tests()
    queued = index.schedule_after_tag_task(("wd",), wait=True)
    assert queued["status"] == "backfill_queued"


def test_tag_query_keeps_ten_minute_cache_over_index(index_env, monkeypatch):
    index = index_env["index"]
    index.build_full_index(run_id="full-004", chunk_size=5)
    import services.tag_query as tag_query

    assert tag_query._CACHE_TTL == 600
    tag_query.invalidate_tag_query_cache()
    calls = []
    original = index.read_children_async

    async def counted(*args, **kwargs):
        calls.append(1)
        return await original(*args, **kwargs)

    monkeypatch.setattr(index, "read_children_async", counted)
    spec = _spec()
    first = asyncio.run(tag_query.get_tag_directory_children(spec))
    second = asyncio.run(tag_query.get_tag_directory_children(spec))
    assert first[0] == second[0]
    assert first[2] is False
    assert second[2] is True
    assert len(calls) == 1


def test_index_publication_evicts_directory_cache(index_env):
    index = index_env["index"]
    index.build_full_index(run_id="full-005", chunk_size=5)
    import services.tag_query as tag_query

    spec = _spec()
    first = asyncio.run(tag_query.get_tag_directory_children(spec))
    assert first[2] is False
    with sqlite3.connect(index_env["stores"]["wd"]) as connection:
        connection.execute("DELETE FROM file_tags WHERE file_id=2")
    _append_change(index_env["stores"]["wd"], 2, [2])
    assert index.update_index(sources=("wd",))["status"] == "updated"
    second = asyncio.run(tag_query.get_tag_directory_children(spec))
    assert second[2] is False
    assert second[0] != first[0]


def test_change_ledger_gap_fails_closed(index_env):
    index = index_env["index"]
    index.build_full_index(run_id="full-005-gap", chunk_size=5)
    with sqlite3.connect(index_env["stores"]["wd"]) as connection:
        connection.execute("UPDATE tag_store_meta SET generation=3 WHERE id=1")
        connection.execute(
            "INSERT INTO tag_store_changes(generation,part_index,part_count,kind,payload_json) "
            "VALUES(3,0,1,'replace_files',?)",
            (json.dumps({"source": "wd", "file_ids": [1], "tag_ids": []}),),
        )
    result = index.update_index(sources=("wd",))
    assert result["status"] == "needs_backfill"
    assert "ledger gap" in result["reason"]
    assert index.current_revision() is None


def test_route_marks_persistent_index_source(index_env, monkeypatch):
    index = index_env["index"]
    index.build_full_index(run_id="full-006", chunk_size=5)
    import routes.file_tree as file_tree
    from fastapi import Response

    monkeypatch.setattr(file_tree, "SOURCE_DIR", str(index_env["root"] / "source"))
    response = Response()
    nodes = asyncio.run(file_tree.get_tag_file_tree(
        tag="wd:1", path="", timeline="", file_type="", extensions="",
        wd_min="0.75", ram_min="0.75", scene_top_k="5", response=response,
    ))
    assert nodes and response.headers["X-Tag-Directory-Source"] == "index"
    assert response.headers["X-Tag-Directory-Cache"] == "miss"


def test_cli_exposes_direct_backfill_and_post_task_hook(index_env, monkeypatch):
    import cli

    parsed = cli.build_parser().parse_args([
        "--profile", "f", "task", "tag-directory-index",
        "--backfill", "--resume", "--run-id", "run-7",
    ])
    assert parsed.task_name == "tag-directory-index"
    assert parsed.backfill is True
    assert parsed.resume is True
    assert parsed.run_id == "run-7"

    calls = []

    def fake_schedule(sources, **kwargs):
        calls.append((tuple(sources), kwargs))
        return {"status": "queued"}

    monkeypatch.setattr(index_env["index"], "schedule_after_tag_task", fake_schedule)
    result = cli._schedule_tag_directory_index_for_dimensions(
        ("tags_wd", "tags_ram", "face"), wait=False
    )
    assert result == {"status": "queued"}
    assert calls == [(('wd', 'ram'), {"wait": False})]

    monkeypatch.setattr(
        index_env["index"], "build_full_index",
        lambda **_kwargs: {"status": "already_running", "available": False},
    )
    assert cli.cmd_task(parsed) == 0


def test_successful_tag_task_waits_for_index_when_cli_is_standalone(
    index_env, monkeypatch
):
    import argparse
    import cli
    from services import converge_run

    index_calls = []
    monkeypatch.setattr(cli, "_apply_profile", lambda _profile: None)
    monkeypatch.setattr(converge_run, "start", lambda scopes, **kwargs: True)
    monkeypatch.setattr(cli, "_wait_convergence", lambda _task_id=None: 0)
    monkeypatch.setattr(
        cli,
        "_schedule_tag_stats_for_dimensions",
        lambda _dimensions, **_kwargs: None,
    )
    monkeypatch.setattr(
        cli,
        "_schedule_tag_directory_index_for_dimensions",
        lambda dimensions, **kwargs: index_calls.append((tuple(dimensions), kwargs)),
    )
    result = cli.cmd_task(argparse.Namespace(
        profile="f", task_name="tags", source="all", force=False,
        overwrite=False, scope_dim=[], task_id=None, cancel_event=None,
        max_attempts=1, cooldown=0,
    ))
    assert result == 0
    assert index_calls == [(('tags_wd', 'tags_ram'), {"wait": True})]


def test_index_status_route_is_read_only(index_env):
    import routes.file_tree as file_tree

    status = asyncio.run(file_tree.get_tag_directory_index_status())
    assert status["state"] == "missing"
    assert status["available"] is False


def _snapshot_counts(database: Path) -> tuple[int, int, int]:
    with sqlite3.connect(database) as connection:
        return tuple(
            int(connection.execute("SELECT COUNT(*) FROM " + table).fetchone()[0])
            for table in ("members", "paths", "nodes")
        )


def _snapshot_index_names(database: Path) -> set[str]:
    with sqlite3.connect(database) as connection:
        return {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }


def test_existing_snapshot_gains_covering_filter_index_in_place(index_env):
    index = index_env["index"]
    built = index.build_full_index(run_id="upgrade-001", chunk_size=3)
    database = Path(built["database"])
    assert "idx_tag_dir_members_filters_covering" in _snapshot_index_names(database)

    revision = index.current_revision()
    pointer_path = index.pointer_path()
    pointer_before = pointer_path.read_bytes()
    counts_before = _snapshot_counts(database)
    filtered_before = index.read_children(_spec(file_type="image", extensions=".jpg"))
    user_before = index.read_children(_spec("user:1"))

    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX IF EXISTS idx_tag_dir_members_filters_covering")
    assert "idx_tag_dir_members_filters_covering" not in _snapshot_index_names(database)

    result = index.upgrade_index_storage()
    assert result["status"] == "ready"
    assert result["upgraded"] is True
    assert result["database"] == database.name

    assert "idx_tag_dir_members_filters_covering" in _snapshot_index_names(database)
    assert _snapshot_counts(database) == counts_before
    assert index.current_revision() == revision
    assert pointer_path.read_bytes() == pointer_before
    assert index.read_children(_spec(file_type="image", extensions=".jpg")) == filtered_before
    assert index.read_children(_spec("user:1")) == user_before

    again = index.upgrade_index_storage()
    assert again["status"] == "ready"
    assert again["upgraded"] is False


def test_ensure_index_background_starts_index_upgrade_once(index_env, monkeypatch):
    index = index_env["index"]
    built = index.build_full_index(run_id="upgrade-002", chunk_size=3)
    database = Path(built["database"])
    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX IF EXISTS idx_tag_dir_members_filters_covering")

    calls = []

    def fake_spawn(**kwargs):
        calls.append(kwargs)
        return {"status": "started", "pid": 4242, "run_id": kwargs.get("run_id")}

    monkeypatch.setattr(index, "_spawn_worker", fake_spawn)
    started = index.ensure_index_background(reason="test-upgrade")
    assert started["status"] == "started"
    assert calls and calls[0]["ensure_indexes"] is True

    assert index.upgrade_index_storage()["upgraded"] is True
    ready = index.ensure_index_background(reason="test-upgrade")
    assert ready["status"] == "ready"
    assert len(calls) == 1


def test_ensure_index_background_skips_upgrade_while_pending(index_env, monkeypatch):
    index = index_env["index"]
    built = index.build_full_index(run_id="upgrade-003", chunk_size=3)
    database = Path(built["database"])
    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX IF EXISTS idx_tag_dir_members_filters_covering")

    monkeypatch.setattr(index, "status", lambda: {
        "state": "ready",
        "available": True,
        "database": str(database),
        "revision": "pending-guard",
        "pending": {"run_id": "auto-pending", "state": "building"},
    })
    calls = []
    monkeypatch.setattr(
        index, "_spawn_worker", lambda **kwargs: calls.append(kwargs) or {"status": "started"}
    )
    result = index.ensure_index_background(reason="test-pending")
    assert result["status"] == "ready"
    assert calls == []


def test_cli_ensure_indexes_dispatches_to_upgrade(index_env, monkeypatch):
    import cli

    parsed = cli.build_parser().parse_args([
        "--profile", "f", "task", "tag-directory-index", "--ensure-indexes",
    ])
    assert parsed.ensure_indexes is True

    calls = []
    monkeypatch.setattr(
        index_env["index"],
        "upgrade_index_storage",
        lambda: calls.append(True) or {"status": "ready", "upgraded": True},
    )
    assert cli.cmd_task(parsed) == 0
    assert calls == [True]


def test_index_tag_total_matches_tag_store_total(index_env, monkeypatch):
    from services import tag_query

    index = index_env["index"]
    index.build_full_index(run_id="total-eq-001", chunk_size=2)
    cases = [
        ("default", _spec()),
        ("folder", _spec(folder="A")),
        ("type+ext", _spec(file_type="image", extensions=".jpg")),
        ("timeline", _spec(timeline="2024-01")),
        ("user source", _spec("user:1")),
    ]
    original = tag_query._index_tag_total
    for label, spec in cases:
        indexed = index.read_tag_total(spec)
        assert indexed is not None, label
        monkeypatch.setattr(tag_query, "_index_tag_total", lambda *a, **k: None)
        live, _token, _cached = asyncio.run(tag_query.get_tag_total(spec))
        monkeypatch.setattr(tag_query, "_index_tag_total", original)
        assert indexed == live, label


def test_query_tag_total_prefers_the_derived_index(index_env, monkeypatch):
    from services import tag_query

    index = index_env["index"]
    index.build_full_index(run_id="total-eq-002", chunk_size=2)
    spec = _spec()
    expected = index.read_tag_total(spec)
    assert expected is not None and expected > 0

    calls = []
    original = tag_query._with_fenced_connection
    monkeypatch.setattr(
        tag_query, "_with_fenced_connection",
        lambda *a, **k: calls.append(1) or original(*a, **k),
    )
    total, _token = tag_query.query_tag_total(spec)
    assert total == expected
    assert calls == [], "live tag-store scan must not run when the index can answer"


def test_index_tag_page_matches_tag_store_page(index_env, monkeypatch):
    from services import tag_query

    index = index_env["index"]
    index.build_full_index(run_id="page-eq-001", chunk_size=2)
    cases = [
        ("default", _spec(), 1, 2, None),
        ("folder", _spec(folder="A"), 1, 2, None),
        ("file_type+ext", _spec(file_type="image", extensions=".jpg"), 1, 3, None),
        ("timeline", _spec(timeline="2024-01"), 1, 2, None),
        ("user source", _spec("user:1"), 1, 2, None),
    ]
    original = tag_query._index_tag_page
    for label, spec, page, per_page, cursor in cases:
        indexed = index.read_tag_page(spec, page=page, per_page=per_page, cursor=cursor)
        assert indexed is not None, label
        # Force the live tag-store path without undoing the fixture patches.
        monkeypatch.setattr(tag_query, "_index_tag_page", lambda *a, **k: None)
        live, _token = tag_query.query_tag_page(spec, page=page, per_page=per_page, cursor=cursor)
        monkeypatch.setattr(tag_query, "_index_tag_page", original)
        assert indexed[0]["ids"] == live["ids"], label
        assert indexed[0]["has_more"] == live["has_more"], label
        assert indexed[0]["next_cursor"] == live["next_cursor"], label


def test_index_tag_page_cursor_matches_tag_store_page(index_env, monkeypatch):
    from services import tag_query

    index = index_env["index"]
    index.build_full_index(run_id="page-eq-002", chunk_size=2)
    spec = _spec()
    first = index.read_tag_page(spec, page=1, per_page=2)
    assert first is not None and first[0]["next_cursor"]
    cursor = first[0]["next_cursor"]
    indexed = index.read_tag_page(spec, page=2, per_page=2, cursor=cursor)
    assert indexed is not None
    original = tag_query._index_tag_page
    monkeypatch.setattr(tag_query, "_index_tag_page", lambda *a, **k: None)
    live, _token = tag_query.query_tag_page(spec, page=2, per_page=2, cursor=cursor)
    monkeypatch.setattr(tag_query, "_index_tag_page", original)
    assert indexed[0]["ids"] == live["ids"]


def test_tag_page_falls_back_without_file_order_index(index_env):
    from services import tag_query

    index = index_env["index"]
    built = index.build_full_index(run_id="page-eq-003", chunk_size=2)
    database = Path(built["database"])
    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX IF EXISTS idx_tag_dir_members_file_cover")
    assert index.read_tag_page(_spec(), page=1, per_page=2) is None
    payload, _token = tag_query.query_tag_page(_spec(), page=1, per_page=2, cursor=None)
    assert payload["ids"]


def test_exact_total_survives_restart_without_recompute(index_env, monkeypatch):
    from services import tag_query

    index = index_env["index"]
    index.build_full_index(run_id="page-eq-004", chunk_size=2)
    spec = _spec()
    monkeypatch.setattr(tag_query, "_index_tag_page", lambda *a, **k: None)
    total, _token, cached = asyncio.run(tag_query.get_tag_total(spec))
    assert cached is False
    assert tag_query._total_store_path().is_file()

    tag_query._total_cache.clear()
    tag_query._total_store_state["data"] = None
    monkeypatch.setattr(
        tag_query, "query_tag_total",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("total was recomputed")),
    )
    again, _token2, cached2 = asyncio.run(tag_query.get_tag_total(spec))
    assert again == total
    assert cached2 is True


def test_timeline_is_not_chained_to_the_exact_total():
    text = Path("static/js/sidebar.js").read_text(encoding="utf-8")
    assert "totalPromise.finally" not in text
    assert "void Timeline.load(Object.fromEntries(timelineParams));" in text
