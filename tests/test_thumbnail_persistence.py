"""Focused regression tests for the unified thumbnail persistence contract."""

from __future__ import annotations

import json
import os

import pytest
from sqlalchemy import create_engine, text


def _files_schema(connection):
    connection.execute(text("""
        CREATE TABLE files (
            id INTEGER PRIMARY KEY,
            absolute_path TEXT NOT NULL,
            relative_path TEXT NOT NULL UNIQUE,
            filename TEXT NOT NULL,
            extension TEXT NOT NULL,
            size INTEGER NOT NULL DEFAULT 0,
            file_sha512 TEXT,
            width INTEGER DEFAULT 0,
            height INTEGER DEFAULT 0,
            resolution INTEGER DEFAULT 0,
            created_time TEXT,
            modified_time TEXT,
            file_type TEXT NOT NULL,
            thumbnail_path TEXT DEFAULT '',
            has_thumbnail INTEGER DEFAULT 0
        )
    """))


def _row(file_id, *, marked=0, relative=None):
    relative = relative or f"folder/{file_id}.jpg"
    return {
        "id": file_id,
        "file_id": file_id,
        "absolute_path": f"X:/{relative}",
        "relative_path": relative,
        "extension": ".jpg",
        "file_type": "image",
        "size": 10,
        "modified_time": None,
        "has_thumbnail": marked,
        "thumbnail_path": "folder/%s" % file_id if marked else "",
    }


def _success(row, width=100, height=50):
    return {
        "file_id": row["id"],
        "relative_path": row["relative_path"],
        "success": True,
        "orig_width": width,
        "orig_height": height,
    }


def test_batch_size_has_one_default_and_one_env_source(monkeypatch):
    from services import thumbnail_persistence as persistence

    monkeypatch.delenv("AISMART_THUMB_SIG_CHUNK", raising=False)
    assert persistence.thumbnail_batch_size() == 100
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "2")
    assert persistence.thumbnail_batch_size() == 2
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "0")
    assert persistence.thumbnail_batch_size() == 1
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "99999")
    assert persistence.thumbnail_batch_size() == 10000
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "bad")
    assert persistence.thumbnail_batch_size() == 100


def test_persistence_order_is_metadata_failure_signature(monkeypatch):
    from services import thumbnail_persistence as persistence

    row_ok = _row(1)
    row_bad = _row(2)
    bad = {
        "file_id": 2,
        "relative_path": row_bad["relative_path"],
        "success": False,
        "orig_width": 0,
        "orig_height": 0,
        "error_code": "image_header_unrecognized",
    }
    calls = []
    stats = persistence.persist_thumbnail_batch(
        [row_ok, row_bad], [_success(row_ok), bad], "sig",
        metadata_writer=lambda rows: calls.append(("metadata", list(rows))) or {"updated_rows": 2},
        failure_writer=lambda rows: calls.append(("failure", list(rows))),
        signature_writer=lambda rows: calls.append(("signature", list(rows))),
    )

    assert [name for name, _value in calls] == ["metadata", "failure", "signature"]
    assert stats["success_count"] == 1
    assert stats["failed_count"] == 1
    assert stats["failure_records"] == 1
    assert stats["signature_records"] == 1


def test_thumbnail_signature_covers_video_results_too():
    from services import thumbnail_persistence as persistence

    row = _row(7)
    row.update({"relative_path": "video/7.mp4", "extension": ".mp4", "file_type": "video"})
    captured = []
    persistence.persist_thumbnail_batch(
        [row], [_success(row, width=1920, height=1080)], "sig",
        metadata_writer=lambda _rows: None,
        signature_writer=lambda rows: captured.extend(rows),
    )
    assert captured == [(7, "thumbnail", "sig")]


def test_thumbnail_universe_includes_gif_when_video_scope_is_enabled(monkeypatch):
    """Thumbnail convergence must cover image, video, and GIF rows."""
    import models.database as database
    from services import converge_run

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _files_schema(connection)
        for file_id, file_type, extension in (
            (1, "image", ".jpg"),
            (2, "video", ".mp4"),
            (3, "gif", ".gif"),
        ):
            connection.execute(text("""
                INSERT INTO files (
                    id, absolute_path, relative_path, filename, extension,
                    size, file_type
                ) VALUES (:id, :absolute_path, :relative_path, :filename,
                          :extension, 10, :file_type)
            """), {
                "id": file_id,
                "absolute_path": f"X:/{file_id}{extension}",
                "relative_path": f"{file_id}{extension}",
                "filename": f"{file_id}{extension}",
                "extension": extension,
                "file_type": file_type,
            })
    monkeypatch.setattr(database, "get_engine", lambda: engine)
    monkeypatch.setattr(
        "services.security.source_relative_path", lambda relative: relative
    )

    assert set(converge_run._image_universe(include_video=True)) == {1, 2, 3}
    assert set(converge_run._image_universe(include_video=False)) == {1}


def test_id_cursor_batches_are_bounded_and_progress_follows_persistence(monkeypatch):
    from services import thumbnail_persistence as persistence

    rows = [_row(index) for index in range(1, 6)]
    monkeypatch.setattr(persistence.os.path, "isfile", lambda _path: True)
    fetch_calls = []
    generated_sizes = []
    persisted = []
    signatures = []
    progress = []

    def fetch(after_id, limit):
        fetch_calls.append((after_id, limit))
        return [row for row in rows if row["id"] > after_id][:limit]

    def generate(tasks, **_kwargs):
        generated_sizes.append(len(tasks))
        return [_success(next(row for row in rows if row["id"] == task["file_id"])) for task in tasks]

    result = persistence.run_thumbnail_batches(
        fetch,
        signature="sig",
        total=len(rows),
        batch_size=2,
        generate_batch=generate,
        metadata_writer=lambda batch: persisted.append([item["file_id"] for item in batch]),
        signature_writer=lambda batch: signatures.extend(batch),
        progress_callback=lambda done, _total, _success: progress.append(done),
    )

    assert fetch_calls == [(0, 2), (2, 2), (4, 2), (5, 2)]
    assert generated_sizes == [2, 2, 1]
    assert persisted == [[1, 2], [3, 4], [5]]
    assert [item[0] for item in signatures] == [1, 2, 3, 4, 5]
    assert progress == [2, 4, 5]
    assert result["status"] == "ok"
    assert result["last_committed_id"] == 5
    assert result["batch_size"] == 2


def test_cancelled_partial_generator_persists_returned_results_without_advancing_cursor(monkeypatch):
    from services import thumbnail_persistence as persistence

    rows = [_row(index) for index in range(1, 4)]
    monkeypatch.setattr(persistence.os.path, "isfile", lambda _path: True)
    cancelled = {"value": False}
    persisted = []

    def generate(tasks, **_kwargs):
        cancelled["value"] = True
        return [_success(rows[0])]

    result = persistence.run_thumbnail_records(
        rows,
        signature="sig",
        batch_size=3,
        generate_batch=generate,
        should_cancel=lambda: cancelled["value"],
        metadata_writer=lambda batch: persisted.extend(batch),
        signature_writer=lambda _batch: None,
    )

    assert result["status"] == "interrupted"
    assert result["cancelled"] is True
    assert result["last_committed_id"] == 0
    assert [item["file_id"] for item in persisted] == [1]


def test_uncommitted_batch_replays_exact_ids_after_signature_failure(monkeypatch):
    """A signature failure must leave a bounded batch replayable on the next run."""
    from services import thumbnail_persistence as persistence

    rows = [_row(1), _row(2)]
    monkeypatch.setattr(persistence.os.path, "isfile", lambda _path: True)
    started = []
    generated = []
    order = []

    def generate(tasks, **_kwargs):
        order.append("generate")
        generated.append([task["file_id"] for task in tasks])
        return [_success(next(row for row in rows if row["id"] == task["file_id"]))
                for task in tasks]

    def fail_signature(_rows):
        raise OSError("signature store unavailable")

    first = persistence.run_thumbnail_records(
        rows,
        signature="sig",
        batch_size=2,
        generate_batch=generate,
        batch_started_callback=lambda event: (order.append("started"), started.append(event)),
        metadata_writer=lambda _rows: None,
        signature_writer=fail_signature,
    )

    assert first["status"] == "failed"
    assert first["last_committed_id"] == 0
    assert started[0]["batch_ids"] == [1, 2]
    assert order[:2] == ["started", "generate"]

    # The ordinary candidate query is now empty (files metadata could already
    # look complete), but the recorded IDs must still be replayed.
    second = persistence.run_thumbnail_batches(
        lambda _after_id, _limit: [],
        total=2,
        batch_size=2,
        replay_rows=rows,
        replay_last_id=0,
        generate_batch=generate,
        metadata_writer=lambda _rows: None,
        signature_writer=lambda _rows: None,
    )

    assert second["status"] == "ok"
    assert second["last_committed_id"] == 2
    assert generated == [[1, 2], [1, 2]]


def test_db_replay_reads_recorded_ids_even_when_candidate_filter_excludes_them(monkeypatch):
    """Replay lookup must bypass the normal files-only candidate predicate."""
    from services import thumbnail_persistence as persistence

    monkeypatch.setattr(persistence.os.path, "isfile", lambda _path: True)
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _files_schema(connection)
        for file_id in (1, 2, 3):
            connection.execute(text("""
                INSERT INTO files (
                    id, absolute_path, relative_path, filename, extension,
                    size, file_type, width, height, resolution,
                    thumbnail_path, has_thumbnail
                ) VALUES (:id, :absolute_path, :relative_path, :filename,
                          '.jpg', 10, 'image', 100, 50, 5000,
                          :thumbnail_path, 1)
            """), {
                "id": file_id,
                "absolute_path": f"X:/{file_id}.jpg",
                "relative_path": f"{file_id}.jpg",
                "filename": f"{file_id}.jpg",
                "thumbnail_path": f"thumb/{file_id}",
            })

    generated = []

    def generate(tasks, **_kwargs):
        generated.extend(task["file_id"] for task in tasks)
        return [_success({"id": task["file_id"], "relative_path": task["relative_path"]})
                for task in tasks]

    result = persistence.run_thumbnail_db_batches(
        engine=engine,
        where_sql="0",  # no ordinary candidates; only the replay receipt is eligible
        total=2,
        replay_ids=[1, 2],
        replay_last_id=0,
        generate_batch=generate,
        metadata_writer=lambda _rows: None,
        signature_writer=lambda _rows: None,
    )

    assert result["status"] == "ok"
    assert generated == [1, 2]
    assert result["last_committed_id"] == 2


def test_runner_persists_and_consumes_replay_receipt(monkeypatch, tmp_path):
    from services import thumbnail_reconcile_runner as runner
    import config
    import services.thumbnail as thumbnail

    class Lease:
        def acquire(self):
            return self

        def release(self):
            return None

    monkeypatch.setattr(runner, "_thumbnail_lease", lambda *_args: Lease())
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "database"))
    calls = []
    first_run = {"value": True}

    def fake_reconcile(*, batch_callback, batch_started_callback, should_cancel,
                       start_id, replay_ids=None, replay_last_id=None):
        calls.append({
            "start_id": start_id,
            "replay_ids": replay_ids,
            "replay_last_id": replay_last_id,
        })
        event = {
            "batch_index": 1, "batch_first_id": 1, "batch_last_id": 2,
            "batch_ids": [1, 2], "batch_total": 2,
            "batch_processed": 2, "batch_success": 2, "batch_dimensions": 2,
            "batch_failed": 0, "batch_unresolved": 0, "total": 2,
            "processed_total": 2, "success_total": 2, "dimensions_total": 2,
            "failed_total": 0, "unresolved_total": 0, "last_committed_id": 0,
            "elapsed_seconds": 0.01, "committed": False,
        }
        batch_started_callback(event)
        if first_run["value"]:
            first_run["value"] = False
            return {
                "status": "failed", "total": 2, "processed": 0,
                "success": 0, "dimensions": 0, "unresolved": 0, "failed": 0,
                "cancelled": False, "last_committed_id": 0, "batches": 1,
                "error_summary": [{"stage": "signature", "error": "down"}],
            }
        event["committed"] = True
        event["last_committed_id"] = 2
        event["processed_total"] = 2
        event["success_total"] = 2
        event["dimensions_total"] = 2
        batch_callback(event)
        return {
            "status": "ok", "total": 2, "processed": 2,
            "success": 2, "dimensions": 2, "unresolved": 0, "failed": 0,
            "cancelled": False, "last_committed_id": 2, "batches": 1,
            "error_summary": [],
        }

    monkeypatch.setattr(thumbnail, "reconcile_thumbnail_metadata", fake_reconcile)
    previous_profile = os.environ.get("AISMART_PROFILE")
    try:
        first = runner.run_thumbnail_reconcile(repo_dir=str(tmp_path), profile="f", run_id="r1")
        paths = runner.status_paths(str(tmp_path), "f", "r1")
        pending = json.loads(open(paths["replay"], encoding="utf-8").read())
        assert first["exit_code"] == runner.EXIT_FAILED
        assert pending["batch_committed"] is False
        assert pending["batch_ids"] == [1, 2]

        second = runner.run_thumbnail_reconcile(repo_dir=str(tmp_path), profile="f", run_id="r2")
        cleared = json.loads(open(paths["replay"], encoding="utf-8").read())
        assert second["exit_code"] == runner.EXIT_OK
        assert calls[1]["replay_ids"] == [1, 2]
        assert calls[1]["replay_last_id"] == 0
        assert cleared["batch_committed"] is True
        assert cleared["batch_ids"] == []
    finally:
        if previous_profile is None:
            os.environ.pop("AISMART_PROFILE", None)
        else:
            os.environ["AISMART_PROFILE"] = previous_profile


def test_conservative_task_policy_regenerates_unmarked_and_adopts_marked_dimensions():
    from services.thumbnail_persistence import default_thumbnail_task

    assert default_thumbnail_task(_row(1, marked=0))["overwrite"] is True
    assert default_thumbnail_task(_row(2, marked=1))["overwrite"] is False
    incomplete = _row(3, marked=1)
    incomplete["thumbnail_path"] = ""
    assert default_thumbnail_task(incomplete)["overwrite"] is True


def test_metadata_writer_uses_file_id_and_checks_target_rows(monkeypatch):
    import models.database as database
    from services.thumbnail_persistence import update_thumbnail_metadata

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _files_schema(connection)
        connection.execute(text("""
            INSERT INTO files (id, absolute_path, relative_path, filename, extension, size, file_type)
            VALUES (1, 'X:/folder/1.jpg', 'folder/1.jpg', '1.jpg', '.jpg', 10, 'image')
        """))
    monkeypatch.setattr(database, "get_engine", lambda: engine)

    stats = update_thumbnail_metadata([_success(_row(1))])
    with engine.connect() as connection:
        value = connection.execute(text(
            "SELECT width, height, resolution, thumbnail_path, has_thumbnail FROM files WHERE id=1"
        )).one()
    assert value == (100, 50, 5000, "folder/1", 1)
    assert stats["updated_rows"] == 1

    with pytest.raises(Exception) as exc_info:
        update_thumbnail_metadata([_success(_row(99))])
    assert "metadata" in str(exc_info.value)


def test_keyset_sql_fetch_has_no_offset_and_preserves_id_order():
    from services.thumbnail_persistence import fetch_thumbnail_rows_after_id

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _files_schema(connection)
        for index in range(1, 5):
            connection.execute(text("""
                INSERT INTO files (id, absolute_path, relative_path, filename, extension, size, file_type)
                VALUES (:id, :absolute_path, :relative_path, :filename, '.jpg', 10, 'image')
            """), {
                "id": index, "absolute_path": f"X:/{index}.jpg",
                "relative_path": f"{index}.jpg", "filename": f"{index}.jpg",
            })
    first = fetch_thumbnail_rows_after_id(0, 2, engine=engine)
    second = fetch_thumbnail_rows_after_id(first[-1]["id"], 2, engine=engine)
    assert [row["id"] for row in first + second] == [1, 2, 3, 4]


def test_failure_writer_error_is_not_swallowed():
    from services.thumbnail_persistence import ThumbnailPersistenceError, persist_thumbnail_batch

    row = _row(1)
    failure = {
        "file_id": 1, "relative_path": row["relative_path"], "success": False,
        "error_code": "thumbnail_encode_failed", "orig_width": 1, "orig_height": 1,
    }
    with pytest.raises(ThumbnailPersistenceError, match="failure"):
        persist_thumbnail_batch(
            [row], [failure], "sig",
            metadata_writer=lambda _rows: None,
            failure_writer=lambda _rows: (_ for _ in ()).throw(OSError("sig store down")),
        )


def test_detached_launcher_uses_breakaway_flags_and_writes_pid_receipt(monkeypatch, tmp_path):
    from services import thumbnail_reconcile_runner as runner
    import config

    class Lease:
        def acquire(self):
            return self

        def release(self):
            return None

    captured = {}

    class Process:
        pid = 4321

    monkeypatch.setattr(runner, "_thumbnail_lease", lambda *_args: Lease())
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "database"))
    monkeypatch.setattr(runner.os, "name", "nt")

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return Process()

    monkeypatch.setattr(runner.subprocess, "Popen", fake_popen)
    result = runner.launch_detached_thumbnail_reconcile(
        repo_dir=str(tmp_path), python_executable="python", profile="f", run_id="run-1"
    )

    assert result["return_value"] == 0
    assert result["pid"] == 4321
    assert " /d /c start \"\" /b " in captured["command"]
    assert " /d /c \"python -m services.thumbnail_reconcile_runner" in captured["command"]
    flags = captured["kwargs"]["creationflags"]
    assert flags & runner.DETACHED_PROCESS
    assert flags & runner.CREATE_NEW_PROCESS_GROUP
    assert flags & runner.CREATE_BREAKAWAY_FROM_JOB
    assert captured["kwargs"]["stdin"] is runner.subprocess.DEVNULL
    assert captured["kwargs"]["stdout"] is runner.subprocess.DEVNULL
    assert captured["kwargs"]["stderr"] is runner.subprocess.STDOUT
    assert captured["kwargs"]["close_fds"] is True
    assert '>> "' in captured["command"]
    assert "run-1.thumbnail-reconcile.log" in captured["command"]
    pid_payload = json.loads((tmp_path / "logs" / "f_local" / "run-1.thumbnail-reconcile.pid.json").read_text())
    assert pid_payload["pid"] == 4321


def test_windows_detached_command_uses_cmd_start_wrapper(monkeypatch):
    from services import thumbnail_reconcile_runner as runner

    monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
    command = runner._build_windows_start_command([
        r"C:\Program Files\Python\python.exe", "-m", "services.thumbnail_reconcile_runner",
        "--profile", "f", "--run-id", "run-1",
    ], log_path=r"C:\tmp\thumbnail-reconcile.log")

    assert command.startswith(
        r'C:\Windows\System32\cmd.exe /d /c start "" /b '
    )
    assert (
        r'C:\Windows\System32\cmd.exe /d /c ""C:\Program Files\Python\python.exe" '
        '-m services.thumbnail_reconcile_runner'
    ) in command
    assert '>> "C:\\tmp\\thumbnail-reconcile.log" 2>&1' in command


def test_pyvips_generation_scales_concurrently(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    from services import thumbnail

    active = 0
    maximum = 0
    guard = threading.Lock()
    ready = threading.Barrier(4)

    def fake_unlocked(_path):
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        try:
            try:
                ready.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass
            time.sleep(0.01)
            return False, b"", "", 0, 0
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(thumbnail, "_generate_image_bytes_pyvips_unlocked", fake_unlocked)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(thumbnail._generate_image_bytes_pyvips, range(8)))

    assert len(results) == 8
    assert maximum >= 2


def test_duplicate_detached_launch_returns_stable_nonzero_code(monkeypatch, tmp_path):
    from services import thumbnail_reconcile_runner as runner
    import config

    class BusyLease:
        def acquire(self):
            raise runner.ProfileLeaseBusy("busy")

    monkeypatch.setattr(runner, "_thumbnail_lease", lambda *_args: BusyLease())
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "database"))
    result = runner.launch_detached_thumbnail_reconcile(
        repo_dir=str(tmp_path), profile="f", run_id="busy"
    )
    assert result["status"] == "already_running"
    assert result["return_value"] == runner.EXIT_ALREADY_RUNNING


def test_runner_writes_heartbeat_and_final_status(monkeypatch, tmp_path):
    from services import thumbnail_reconcile_runner as runner
    import config
    import services.thumbnail as thumbnail

    class Lease:
        def acquire(self):
            return self

        def release(self):
            return None

    monkeypatch.setattr(runner, "_thumbnail_lease", lambda *_args: Lease())
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "database"))

    def fake_reconcile(*, batch_callback, should_cancel, start_id, **_kwargs):
        assert start_id == 0
        assert should_cancel() is False
        batch_callback({
            "batch_index": 1, "batch_first_id": 1, "batch_last_id": 2,
            "batch_total": 2, "batch_processed": 2, "batch_success": 2,
            "batch_dimensions": 2, "batch_failed": 0, "batch_unresolved": 0,
            "total": 2, "processed_total": 2, "success_total": 2,
            "dimensions_total": 2, "failed_total": 0, "unresolved_total": 0,
            "last_committed_id": 2, "elapsed_seconds": 0.01, "committed": True,
        })
        return {
            "status": "ok", "total": 2, "processed": 2, "success": 2,
            "dimensions": 2, "unresolved": 0, "failed": 0,
            "cancelled": False, "last_committed_id": 2, "batches": 1,
            "error_summary": [],
        }

    monkeypatch.setattr(thumbnail, "reconcile_thumbnail_metadata", fake_reconcile)
    previous_profile = os.environ.get("AISMART_PROFILE")
    try:
        result = runner.run_thumbnail_reconcile(repo_dir=str(tmp_path), profile="f", run_id="final-1")
    finally:
        if previous_profile is None:
            os.environ.pop("AISMART_PROFILE", None)
        else:
            os.environ["AISMART_PROFILE"] = previous_profile
    assert result["exit_code"] == runner.EXIT_OK
    paths = runner.status_paths(str(tmp_path), "f", "final-1")
    status = json.loads(open(paths["status"], encoding="utf-8").read())
    heartbeat = [json.loads(line) for line in open(paths["heartbeat"], encoding="utf-8") if line.strip()]
    assert status["status"] == "ok"
    assert status["exit_code"] == 0
    assert status["last_committed_id"] == 2
    assert status["finished_at"] is not None
    assert len(heartbeat) == 1
    assert heartbeat[0]["committed"] is True
    replay = json.loads(open(paths["replay"], encoding="utf-8").read())
    assert replay["batch_committed"] is True
    assert replay["batch_ids"] == []


def test_cli_parser_exposes_thumbnail_reconcile_detached_controls():
    import cli

    args = cli.build_parser().parse_args([
        "--profile", "f", "task", "thumbnail-reconcile", "--detached",
        "--run-id", "r1", "--start-id", "42",
    ])
    assert args.detached is True
    assert args.run_id == "r1"
    assert args.start_id == 42


def test_batch_entries_no_longer_call_legacy_whole_list_persistence():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for relative in ("services/initializer.py", "routes/update.py"):
        source = (root / relative).read_text(encoding="utf-8")
        assert "generate_thumbnails_batch" not in source
    source = (root / "services/converge_run.py").read_text(encoding="utf-8")
    regen = source.split("def _regen_thumbnails", 1)[1].split("def _run_tag_dimension", 1)[0]
    assert "generate_thumbnails_batch" not in regen
    assert "run_thumbnail_records" in regen
