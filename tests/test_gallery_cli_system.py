# PURPOSE: Tests for the gallery unified CLI integration boundary.
# WHEN: Run before/after changing cli.py or CLI-facing services.
# MAINTAIN: Keep tests free of real long-running jobs and production library scans.
# DO NOT: Touch source libraries, VR files, database files, or launch real supervisors.
import argparse
import asyncio
import inspect
import os
from pathlib import Path
import pytest
import re
import sys
import types


def test_web_search_task_uses_read_once_fanout(monkeypatch):
    import cli
    from services import converge_run

    captured = {}

    def fake_start(scopes, read_order="path", source_read_mode=None, pipeline_overrides=None):
        captured.update(
            scopes=dict(scopes),
            read_order=read_order,
            source_read_mode=source_read_mode,
        )
        return True

    monkeypatch.setattr(converge_run, "start", fake_start)
    monkeypatch.setattr(cli, "_wait_convergence", lambda _task_id=None: 0)

    assert cli.main(["task", "itoi"]) == 0
    assert captured == {
        "scopes": {"search": "stale_missing"},
        "read_order": "path",
        "source_read_mode": "read-once-fanout",
    }


def test_cli_waits_for_executors_and_does_not_report_fatal_as_success(monkeypatch):
    import cli
    from services import converge_run

    calls = []
    monkeypatch.setattr(converge_run, 'wait_for_stop', lambda: calls.append('global') or True)
    monkeypatch.setattr(converge_run, 'wait_for_owner_stop', lambda owner: calls.append(owner) or True)
    monkeypatch.setattr(converge_run, 'get_state', lambda: {'errors': 0, 'fatal_error': {'error_code': 'native'}})
    monkeypatch.setattr(converge_run, 'get_owner_state', lambda _owner: {'errors': 0, 'fatal_error': {'error_code': 'native'}})
    assert cli._wait_convergence() == 1
    assert cli._wait_convergence('owner') == 1
    assert calls == ['global', 'owner']


def test_cli_parser_exposes_gallery_control_commands():
    import cli

    args = cli.build_parser().parse_args([
        "--profile", "local",
        "supervise",
        "--detached",
        "--scope", "all",
        "--workers", "16",
        "--avif-effort", "2",
        "--dim", "search:where=local,batch=64",
        "--resume-key", "sha",
        "--change-key", "size+mtime",
        "--read-order", "leaf-folder",
        "--source-read-mode", "read-once-fanout",
        "--source-read-workers", "1",
        "--no-face-subprocess",
    ])

    assert args.profile == "local"
    assert args.command == "supervise"
    assert args.detached is True
    assert args.scope == "all"
    assert args.workers == 16
    assert args.avif_effort == 2
    assert args.dim == ["search:where=local,batch=64"]
    assert args.resume_key == "sha"
    assert args.change_key == "size+mtime"
    assert args.read_order == "leaf-folder"
    assert args.source_read_mode == "read-once-fanout"
    assert args.source_read_workers == 1
    assert args.face_subprocess is False


def test_cli_parser_exposes_generation_tuning_flags():
    import cli

    args = cli.build_parser().parse_args([
        "--profile", "local",
        "process",
        "--scope", "all",
        "--thumb-short-edge", "768",
        "--thumb-quality", "90",
        "--face-model", "buffalo_l",
        "--face-det-size", "768x768",
        "--face-det-thresh", "0.35",
        "--face-crop-size", "192",
        "--face-cluster-thresh", "0.6",
        "--face-match-thresh", "0.52",
        "--search-model", "clip",
        "--clip-model", "ViT-H-14",
        "--clip-pretrained", "laion2b_s32b_b79k",
        "--search-batch", "32",
    ])

    assert args.command == "process"
    assert args.thumb_short_edge == 768
    assert args.thumb_quality == 90
    assert args.face_model == "buffalo_l"
    assert args.face_det_size == "768x768"
    assert args.face_det_thresh == 0.35
    assert args.face_crop_size == 192
    assert args.face_cluster_thresh == 0.6
    assert args.face_match_thresh == 0.52
    assert args.search_model == "clip"
    assert args.clip_model == "ViT-H-14"
    assert args.clip_pretrained == "laion2b_s32b_b79k"
    assert args.search_batch == 32


def test_cli_parser_exposes_build_rebuild_and_stage_controls():
    import cli

    build_args = cli.build_parser().parse_args([
        "--profile", "photos_test",
        "build",
        "--plan",
        "--scan",
        "--process",
        "--monitor",
        "--scope", "stale_missing",
        "--stage", "original-fanout",
        "--only", "thumbnail,face,search",
        "--schedule", "hdd-readonce",
    ])
    rebuild_args = cli.build_parser().parse_args([
        "--profile", "photos_test",
        "rebuild",
        "--plan",
        "--reset-db",
        "--backup-db",
    ])

    assert build_args.command == "build"
    assert build_args.plan is True
    assert build_args.scan is True
    assert build_args.process is True
    assert build_args.monitor is True
    assert build_args.stage == "original-fanout"
    assert build_args.only == "thumbnail,face,search"
    assert build_args.schedule == "hdd-readonce"
    assert rebuild_args.command == "rebuild"
    assert rebuild_args.reset_db is True
    assert rebuild_args.backup_db is True


def test_help_hides_rejected_concurrent_flags():
    import argparse
    import cli

    parser = cli.build_parser()
    subparsers = next(action for action in parser._actions
                      if isinstance(action, argparse._SubParsersAction))

    assert "--concurrent" not in subparsers.choices["process"].format_help()
    assert "--no-concurrent" not in subparsers.choices["build"].format_help()
    assert "--concurrent" not in subparsers.choices["rebuild"].format_help()


def test_web_update_panel_exposes_build_rebuild_controls():
    html = Path("templates/index.html").read_text(encoding="utf-8")

    for expected in [
        'data-action="build"',
        'data-action="rebuild"',
        'id="build-stage"',
        'id="build-schedule"',
        'id="build-scan"',
        'id="build-process"',
        'id="build-monitor"',
        'id="build-plan-preview-btn"',
        'id="build-plan-output"',
        'id="rebuild-reset-db"',
        'id="rebuild-backup-db"',
        'id="rebuild-confirm-1"',
        'id="rebuild-confirm-2"',
        'id="rebuild-confirm-3"',
    ]:
        assert expected in html


def test_web_update_panel_wires_build_rebuild_routes():
    app_js = Path("static/js/app.js").read_text(encoding="utf-8")

    for expected in [
        "build: {",
        "rebuild: {",
        "/api/build/plan",
        "/api/build/start",
        "/api/rebuild/plan",
        "/api/rebuild/start",
        "_buildPayload",
        "_previewBuildPlan",
        "_runBuildTask",
        "confirmations",
        "build-stage",
        "build-schedule",
        "rebuild-confirm-1",
    ]:
        assert expected in app_js


def test_cli_parser_exposes_web_panel_task_commands():
    import cli

    args = cli.build_parser().parse_args([
        "--profile", "photos",
        "task",
        "face",
    ])

    assert args.profile == "photos"
    assert args.command == "task"
    assert args.task_name == "face"

    recluster_args = cli.build_parser().parse_args(["task", "recluster"])
    assert recluster_args.task_name == "recluster"


def test_cli_task_route_submits_background_cli_argv(monkeypatch):
    import services
    import routes.cli_tasks as cli_tasks

    called = {}

    class FakeCommandCenter:
        @staticmethod
        def start_task(key, argv):
            called["key"] = key
            called["argv"] = argv
            return {"status": "started", "task_id": "cli-1", "running": True}

    monkeypatch.setitem(sys.modules, "services.cli_command_center", FakeCommandCenter)
    monkeypatch.setattr(services, "cli_command_center", FakeCommandCenter, raising=False)

    result = asyncio.run(cli_tasks.start_cli_task("face", {}))

    assert result["status"] == "started"
    assert called == {"key": "face", "argv": ["task", "face"]}


def test_cli_command_center_reports_started_for_new_task(monkeypatch):
    from services import cli_command_center

    class DeferredThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(cli_command_center, "_tasks", {})
    monkeypatch.setattr(cli_command_center, "_latest_by_key", {})
    monkeypatch.setattr(cli_command_center, "_seq", 0)
    monkeypatch.setattr(cli_command_center.threading, "Thread", DeferredThread)

    result = cli_command_center.start_task("impact", ["impact"])

    assert result["status"] == "started"
    assert result["running"] is True


def test_cli_tag_resume_uses_task_bound_wd_ram_convergence(monkeypatch):
    import cli
    import routes.tags as tags
    from services import converge_run

    captured = {}
    legacy_calls = []

    async def fail_legacy_start(*args, **kwargs):
        legacy_calls.append(("start", args, kwargs))
        raise AssertionError("task tags must not call the legacy WD executor")

    async def fail_legacy_status(*args, **kwargs):
        legacy_calls.append(("status", args, kwargs))
        raise AssertionError("task tags must not poll the legacy WD executor")

    def fake_start(scopes, read_order="path", source_read_mode=None,
                   pipeline_overrides=None, owner_task_id=None):
        captured.update(
            scopes=dict(scopes),
            read_order=read_order,
            source_read_mode=source_read_mode,
            owner_task_id=owner_task_id,
        )
        return True

    monkeypatch.setattr(tags, "wd_batch_tag_start", fail_legacy_start, raising=False)
    monkeypatch.setattr(tags, "wd_batch_tag_status", fail_legacy_status, raising=False)
    monkeypatch.setattr(converge_run, "start", fake_start)
    monkeypatch.setattr(cli, "_wait_convergence", lambda task_id=None: 0)

    assert cli.main(["task", "tags"], task_id="cli-41") == 0
    assert captured == {
        "scopes": {"tags_wd": "stale_missing", "tags_ram": "stale_missing"},
        "read_order": "path",
        "source_read_mode": None,
        "owner_task_id": "cli-41",
    }
    assert legacy_calls == []


def test_cli_tag_resume_passes_cancel_event_to_convergence(monkeypatch):
    import threading
    import cli
    from services import converge_run

    cancel_event = threading.Event()
    captured = {}

    def fake_start(scopes, read_order="path", source_read_mode=None,
                   pipeline_overrides=None, owner_task_id=None, cancel_event=None):
        captured.update(
            scopes=dict(scopes),
            owner_task_id=owner_task_id,
            cancel_event=cancel_event,
        )
        return True

    monkeypatch.setattr(converge_run, "start", fake_start)
    monkeypatch.setattr(cli, "_wait_convergence", lambda task_id=None: 0)

    assert cli.main(
        ["task", "tags"], task_id="cli-testepoch-1", cancel_event=cancel_event
    ) == 0
    assert captured == {
        "scopes": {"tags_wd": "stale_missing", "tags_ram": "stale_missing"},
        "owner_task_id": "cli-testepoch-1",
        "cancel_event": cancel_event,
    }


@pytest.mark.parametrize(
    "body",
    [
        {"force": True},
        {"overwrite": True},
        {"scopes": {"tags_wd": "stale_missing"}},
        {"scopes": {"tags_wd": "all"}},
        {"scopes": {"tags_wd": "all", "tags_ram": "all"}},
    ],
    ids=["force", "overwrite", "dimension-override", "unanchored-all", "dual-all"],
)
def test_tag_http_start_rejects_unsafe_controls_before_executor(monkeypatch, body):
    import services
    import routes.cli_tasks as cli_tasks

    calls = []

    class FakeCommandCenter:
        @staticmethod
        def start_task(key, argv):
            calls.append((key, list(argv)))
            return {"status": "started"}

    monkeypatch.setitem(sys.modules, "services.cli_command_center", FakeCommandCenter)
    monkeypatch.setattr(services, "cli_command_center", FakeCommandCenter, raising=False)

    try:
        result = asyncio.run(cli_tasks.start_cli_task("tags", body))
    except (ValueError, RuntimeError):
        result = {"status": "error"}

    assert calls == []
    assert result["status"] == "error"


@pytest.mark.parametrize(
    "extra_argv",
    [
        ["--force"],
        ["--overwrite"],
        ["--scope-dim", "tags_wd:stale_missing"],
        ["--scope-dim", "tags_wd:all"],
        ["--scope-dim", "tags_wd:all", "--scope-dim", "tags_ram:all"],
    ],
    ids=["force", "overwrite", "dimension-override", "unanchored-all", "dual-all"],
)
def test_cli_tag_resume_rejects_unsafe_controls_before_executor(monkeypatch, extra_argv):
    import cli
    import routes.tags as tags
    from services import converge_run

    calls = []

    async def legacy_start(force=0):
        calls.append(("legacy", force))
        return {"status": "started"}

    async def legacy_status():
        return {"running": False}

    def convergence_start(*args, **kwargs):
        calls.append(("convergence", args, kwargs))
        return True

    monkeypatch.setattr(tags, "wd_batch_tag_start", legacy_start, raising=False)
    monkeypatch.setattr(tags, "wd_batch_tag_status", legacy_status, raising=False)
    monkeypatch.setattr(converge_run, "start", convergence_start)

    try:
        return_code = cli.main(["task", "tags", *extra_argv])
    except (ValueError, SystemExit):
        return_code = 2

    assert return_code != 0
    assert calls == []


def test_cli_command_center_uses_task_bound_monotonic_generations(monkeypatch):
    from services import cli_command_center, converge_run

    class DeferredThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(cli_command_center, "_tasks", {})
    monkeypatch.setattr(cli_command_center, "_latest_by_key", {})
    monkeypatch.setattr(cli_command_center, "_seq", 0)
    monkeypatch.setattr(cli_command_center, "_process_epoch", "testepoch", raising=False)
    monkeypatch.setattr(cli_command_center, "_generation_by_key", {}, raising=False)
    monkeypatch.setattr(cli_command_center, "_execution_generation_by_key", {}, raising=False)
    monkeypatch.setattr(cli_command_center.threading, "Thread", DeferredThread)
    cancel_calls = []
    monkeypatch.setattr(
        converge_run,
        "cancel_and_wait",
        lambda timeout=None: cancel_calls.append(timeout) or True,
    )

    first = cli_command_center.start_task("tags", ["task", "tags"])
    assert first["task_id"] == "cli-testepoch-1"
    assert first["execution_generation"] == 1
    assert isinstance(first["execution_generation"], int)

    first_progress = {
        "done": 7,
        "total": 20,
        "per_dimension": {
            "tags_wd": {"done": 4, "total": 10},
            "tags_ram": {"done": 3, "total": 10},
        },
    }
    cli_command_center._tasks[first["task_id"]].update(
        running=False,
        done=True,
        return_code=0,
        progress=first_progress,
    )
    second = cli_command_center.start_task("tags", ["task", "tags"])
    impact = cli_command_center.start_task("impact", ["task", "impact"])
    monkeypatch.setitem(converge_run._state, "owner_task_id", second["task_id"])
    monkeypatch.setitem(converge_run._state, "done", 99)
    monkeypatch.setitem(converge_run._state, "total", 100)
    monkeypatch.setitem(
        converge_run._state,
        "per_dimension",
        {"tags_wd": {"done": 99, "total": 100}},
    )

    assert second["execution_generation"] == 2
    assert impact["execution_generation"] == 1
    first_snapshot = cli_command_center.get_task("tags", first["task_id"])
    assert first_snapshot["task_id"] == first["task_id"]
    assert first_snapshot["execution_generation"] == first["execution_generation"]
    assert first_snapshot["status"] == "done"
    assert first_snapshot["progress"] == first_progress
    assert first_snapshot["task_id"] != second["task_id"]
    assert first_snapshot["execution_generation"] != second["execution_generation"]
    with pytest.raises(ValueError):
        cli_command_center.get_task("tags", "")
    with pytest.raises(ValueError):
        cli_command_center.cancel_task("tags", "", second["execution_generation"])
    with pytest.raises(ValueError):
        cli_command_center.cancel_task("tags", second["task_id"], None)

    stale = cli_command_center.cancel_task(
        "tags", second["task_id"], first["execution_generation"]
    )
    assert stale["status"] == "stale_generation"
    assert cli_command_center.get_task("tags", second["task_id"])["cancel_requested"] is False
    assert cancel_calls == []


def test_cli_task_progress_is_owner_only_and_frozen(monkeypatch):
    import cli
    from services import cli_command_center, converge_run

    jobs = []

    class DeferredThread:
        def __init__(self, target=None, args=(), kwargs=None, **_thread_kwargs):
            jobs.append((target, args, kwargs or {}))

        def start(self):
            pass

    monkeypatch.setattr(cli_command_center, "_tasks", {})
    monkeypatch.setattr(cli_command_center, "_latest_by_key", {})
    monkeypatch.setattr(cli_command_center, "_seq", 0)
    monkeypatch.setattr(cli_command_center, "_generation_by_key", {}, raising=False)
    monkeypatch.setattr(cli_command_center, "_execution_generation_by_key", {}, raising=False)
    monkeypatch.setattr(cli_command_center.threading, "Thread", DeferredThread)
    monkeypatch.setattr(cli, "main", lambda argv, task_id=None, cancel_event=None: 0)

    tags = cli_command_center.start_task("tags", ["task", "tags"])
    impact = cli_command_center.start_task("impact", ["task", "impact"])
    monkeypatch.setitem(converge_run._state, "owner_task_id", tags["task_id"])
    monkeypatch.setitem(converge_run._state, "done", 7)
    monkeypatch.setitem(converge_run._state, "total", 20)
    monkeypatch.setitem(
        converge_run._state,
        "per_dimension",
        {
            "tags_wd": {"done": 4, "total": 10},
            "tags_ram": {"done": 3, "total": 10},
        },
    )

    live = cli_command_center.get_task("tags", tags["task_id"])
    unrelated = cli_command_center.get_task("impact", impact["task_id"])
    assert live["progress"]["done"] == 7
    assert live["progress"]["per_dimension"]["tags_wd"]["done"] == 4
    assert "progress" not in unrelated

    target, args, kwargs = jobs[0]
    target(*args, **kwargs)
    frozen = cli_command_center.get_task("tags", tags["task_id"])["progress"]

    converge_run._state.update(
        owner_task_id=impact["task_id"],
        done=99,
        total=100,
        per_dimension={"face": {"done": 99, "total": 100}},
    )
    assert cli_command_center.get_task("tags", tags["task_id"])["progress"] == frozen


def test_command_completion_freezes_progress_before_owner_release(monkeypatch):
    import copy
    import threading
    import cli
    from services import cli_command_center, converge_run

    task_id = "cli-testepoch-1"
    owner_state = {
        "owner_task_id": task_id,
        "done": 7,
        "total": 10,
        "per_dimension": {"tags_wd": {"done": 7, "total": 10}},
    }
    task = {
        "task_id": task_id,
        "key": "tags",
        "execution_generation": 1,
        "argv": ["task", "tags"],
        "running": True,
        "done": False,
        "cancel_requested": False,
        "return_code": None,
        "error": "",
        "started_at": 1.0,
        "finished_at": None,
        "_cancel_event": threading.Event(),
    }
    monkeypatch.setattr(cli_command_center, "_tasks", {task_id: task})
    monkeypatch.setattr(cli, "main", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(
        converge_run, "get_owner_state", lambda owner: copy.deepcopy(owner_state)
    )
    released = []

    def fake_release(owner):
        assert not cli_command_center._lock._is_owned()
        assert cli_command_center._tasks[owner]["done"] is False
        owner_state["done"] = 99  # terminal receipt must use the frozen pre-release snapshot
        released.append(owner)

    monkeypatch.setattr(
        converge_run, "release_owner_state", fake_release, raising=False
    )

    cli_command_center._run_task(task_id)
    owner_state["done"] = 99

    assert released == [task_id]
    assert cli_command_center.get_task("tags", task_id)["progress"]["done"] == 7


def test_immediate_task_cancel_before_launch_skips_executor(monkeypatch):
    import cli
    from services import cli_command_center, converge_run

    class ControlledThread:
        def __init__(self, target=None, args=(), kwargs=None, **_thread_kwargs):
            self.target = target
            self.args = args
            self.kwargs = kwargs or {}
            self.alive = False

        def start(self):
            self.alive = True

        def join(self, timeout=None):
            if self.alive:
                self.target(*self.args, **self.kwargs)
                self.alive = False

        def is_alive(self):
            return self.alive

    monkeypatch.setattr(cli_command_center, "_tasks", {})
    monkeypatch.setattr(cli_command_center, "_latest_by_key", {})
    monkeypatch.setattr(cli_command_center, "_seq", 0)
    monkeypatch.setattr(cli_command_center, "_execution_generation_by_key", {})
    monkeypatch.setattr(cli_command_center, "_process_epoch", "testepoch", raising=False)
    monkeypatch.setattr(cli_command_center.threading, "Thread", ControlledThread)
    monkeypatch.setattr(cli, "main", lambda *_args, **_kwargs: pytest.fail("executor launched"))
    started = cli_command_center.start_task("tags", ["task", "tags"])
    result = cli_command_center.cancel_task(
        "tags", started["task_id"], started["execution_generation"]
    )
    assert started["task_id"] == "cli-testepoch-1"
    assert result["cancel_receipt"]["stopped"] is False
    assert result["cancel_confirmed"] is False
    cli_command_center._tasks[started["task_id"]]["_thread"].join()
    stopped = cli_command_center.get_task("tags", started["task_id"])
    assert stopped["cancel_receipt"] == {"stopped": True, "timed_out": False}
    assert stopped["cancel_confirmed"] is True
    assert stopped["status"] == "cancelled"



def test_process_epoch_prevents_task_id_reuse(monkeypatch):
    from services import cli_command_center

    class DeferredThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(cli_command_center.threading, "Thread", DeferredThread)
    monkeypatch.setattr(cli_command_center, "_tasks", {})
    monkeypatch.setattr(cli_command_center, "_latest_by_key", {})
    monkeypatch.setattr(cli_command_center, "_execution_generation_by_key", {})
    monkeypatch.setattr(cli_command_center, "_seq", 0)
    monkeypatch.setattr(cli_command_center, "_process_epoch", "epoch-a", raising=False)
    first = cli_command_center.start_task("tags", ["task", "tags"])

    monkeypatch.setattr(cli_command_center, "_tasks", {})
    monkeypatch.setattr(cli_command_center, "_latest_by_key", {})
    monkeypatch.setattr(cli_command_center, "_execution_generation_by_key", {})
    monkeypatch.setattr(cli_command_center, "_seq", 0)
    monkeypatch.setattr(cli_command_center, "_process_epoch", "epoch-b", raising=False)
    second = cli_command_center.start_task("tags", ["task", "tags"])

    assert first["task_id"] == "cli-epoch-a-1"
    assert second["task_id"] == "cli-epoch-b-1"
    assert first["task_id"] != second["task_id"]
    assert first["execution_generation"] == second["execution_generation"] == 1


def test_cli_task_routes_forward_exact_task_identity(monkeypatch):
    import services
    import routes.cli_tasks as cli_tasks
    from fastapi import HTTPException

    calls = []

    class FakeCommandCenter:
        @staticmethod
        def start_task(key, argv):
            calls.append(("start", key, list(argv)))
            return {
                "status": "started",
                "task_id": "cli-7",
                "execution_generation": 3,
            }

        @staticmethod
        def get_task(key, task_id):
            calls.append(("status", key, task_id))
            return {
                "status": "running",
                "task_id": task_id,
                "execution_generation": 3,
            }

        @staticmethod
        def snapshot(key=None, task_id=None):
            calls.append(("status", key, task_id))
            return {
                "status": "running",
                "task_id": "cli-7",
                "execution_generation": 3,
            }

        @staticmethod
        def cancel_task(key, task_id, execution_generation):
            calls.append(("cancel", key, task_id, execution_generation))
            return {
                "status": "running",
                "task_id": task_id,
                "execution_generation": execution_generation,
                "cancel_receipt": {"stopped": True},
            }

    monkeypatch.setitem(sys.modules, "services.cli_command_center", FakeCommandCenter)
    monkeypatch.setattr(services, "cli_command_center", FakeCommandCenter, raising=False)

    started = asyncio.run(cli_tasks.start_cli_task("tags", {}))
    assert started["task_id"] == "cli-7"
    assert started["execution_generation"] == 3
    assert calls == [("start", "tags", ["task", "tags"])]

    status = asyncio.run(cli_tasks.cli_task_status("tags", task_id="cli-7"))
    assert status["task_id"] == "cli-7"
    assert status["execution_generation"] == 3
    assert calls[-1] == ("status", "tags", "cli-7")

    latest_status = asyncio.run(cli_tasks.cli_task_status("tags"))
    assert latest_status["task_id"] == "cli-7"
    assert calls[-1] == ("status", "tags", None)

    cancelled = asyncio.run(cli_tasks.cancel_cli_task(
        "tags", task_id="cli-7", execution_generation=3
    ))
    assert cancelled["cancel_receipt"]["stopped"] is True
    assert calls[-1] == ("cancel", "tags", "cli-7", 3)

    before_missing_generation = list(calls)
    try:
        rejected_cancel = asyncio.run(cli_tasks.cancel_cli_task(
            "tags", task_id="cli-7", execution_generation=None
        ))
    except (TypeError, ValueError, HTTPException):
        rejected_cancel = {"status": "error"}
    assert rejected_cancel["status"] == "error"
    assert calls == before_missing_generation


def test_face_panel_buttons_use_cli_task_routes():
    faces_js = Path("static/js/faces.js").read_text(encoding="utf-8")

    assert "/api/cli/tasks/face/start" in faces_js
    assert "/api/cli/tasks/face/cancel" in faces_js
    assert "/api/cli/tasks/face/status" in faces_js
    assert "/api/converge/status" not in faces_js
    assert "/api/cli/tasks/recluster/start" in faces_js
    assert "/api/faces/scan-batch" not in faces_js
    assert "/api/faces/recluster" not in faces_js


def test_web_task_buttons_use_cli_task_routes():
    app_js = Path("static/js/app.js").read_text(encoding="utf-8")
    batch_tag_js = Path("static/js/batch_tag.js").read_text(encoding="utf-8")
    batch_desc_js = Path("static/js/batch_desc.js").read_text(encoding="utf-8")

    for expected in [
        "/api/cli/tasks/scan/start",
        "/api/cli/tasks/thumbnail/start",
        "/api/cli/tasks/description/start",
        "/api/cli/tasks/colors/start",
        "/api/cli/tasks/itoi/start",
        "/api/cli/tasks/video_itoi/start",
        "/api/cli/tasks/video_itoi/cancel",
        "/api/cli/tasks/integrity/start",
        "/api/cli/tasks/impact/start",
        "/api/cli/tasks/converge/start",
        "/api/cli/tasks/converge/cancel",
    ]:
        assert expected in app_js

    for forbidden in [
        "/api/update/scan",
        "/api/update/thumbnail",
        "/api/update/description",
        "/api/update/colors",
        "/api/update/itoi",
        "/api/update/video_itoi'",
        "/api/update/integrity",
        "/api/converge/start",
        "/api/converge/cancel",
    ]:
        assert forbidden not in app_js

    assert "/api/cli/tasks/tags/start" in batch_tag_js
    assert "/api/cli/tasks/tags/cancel" in batch_tag_js
    assert "/api/tags/wd/batch'" not in batch_tag_js
    assert "/api/tags/wd/batch?force=1" not in batch_tag_js

    assert "/api/cli/tasks/caption/start" in batch_desc_js
    assert "/api/cli/tasks/caption/cancel" in batch_desc_js
    assert "/api/description/batch-generate'" not in batch_desc_js


def test_tag_page_exposes_only_task_bound_resume_controls():
    html = Path("templates/index.html").read_text(encoding="utf-8")
    batch_tag_js = Path("static/js/batch_tag.js").read_text(encoding="utf-8")

    assert 'id="bt-btn-full-rebuild"' not in html
    for forbidden in [
        "_confirmFullTagRebuild",
        "startFullRebuild",
        "force: true",
        "force: !!options.force",
        "/api/tags/wd/batch",
    ]:
        assert forbidden not in batch_tag_js

    assert "/api/cli/tasks/tags/start" in batch_tag_js
    assert "/api/cli/tasks/tags/status" in batch_tag_js
    assert "/api/cli/tasks/tags/cancel" in batch_tag_js

    task_assignment = re.search(
        r"this\.(?P<name>[A-Za-z_$][\w$]*)\s*=\s*data\.task_id",
        batch_tag_js,
    )
    generation_assignment = re.search(
        r"this\.(?P<name>[A-Za-z_$][\w$]*)\s*=\s*data\.execution_generation",
        batch_tag_js,
    )
    assert task_assignment is not None
    assert generation_assignment is not None

    status_block = re.search(
        r"async\s+pollStatus\s*\(\)\s*\{(?P<body>.*?)\n\s*\},",
        batch_tag_js,
        re.DOTALL,
    )
    cancel_block = re.search(
        r"async\s+cancel\s*\(\)\s*\{(?P<body>.*?)\n\s*\},",
        batch_tag_js,
        re.DOTALL,
    )
    assert status_block is not None
    assert cancel_block is not None

    task_reference = "this.%s" % task_assignment.group("name")
    generation_reference = "this.%s" % generation_assignment.group("name")
    status_source = status_block.group("body")
    cancel_source = cancel_block.group("body")
    assert "/api/cli/tasks/tags/status" in status_source
    assert "task_id" in status_source
    assert task_reference in status_source
    assert "/api/cli/tasks/tags/cancel" in cancel_source
    assert "task_id" in cancel_source
    assert task_reference in cancel_source
    assert "execution_generation" in cancel_source
    assert generation_reference in cancel_source


def test_legacy_tag_writers_are_unreachable_and_one_file_uses_canonical_path():
    from routes import tags

    route_paths = {route.path for route in tags.tags_router.routes}
    assert "/tags/wd/batch" not in route_paths
    assert "/tags/wd/batch/status" not in route_paths
    assert "/tags/wd/batch/cancel" not in route_paths
    assert not hasattr(tags, "_run_batch_tag")
    assert not hasattr(tags, "_batch_tag_state")

    assert list(inspect.signature(tags.wd_tag_file).parameters) == ["file_id"]
    source = inspect.getsource(tags.wd_tag_file)
    assert "_run_wd_tagger" in source
    assert "get_tagger" not in source
    assert "confidence=0" not in source


def test_web_panels_expose_explicit_resume_controls():
    html = Path("templates/index.html").read_text(encoding="utf-8")
    css = Path("static/css/main.css").read_text(encoding="utf-8")
    app_js = Path("static/js/app.js").read_text(encoding="utf-8")
    batch_tag_js = Path("static/js/batch_tag.js").read_text(encoding="utf-8")
    batch_desc_js = Path("static/js/batch_desc.js").read_text(encoding="utf-8")
    faces_js = Path("static/js/faces.js").read_text(encoding="utf-8")

    for expected in [
        'id="bd-resume-mode"',
        'id="bd-btn-full-rebuild"',
        'id="bt-resume-mode"',
        'id="fs-resume-mode"',
        'id="fs-btn-full-rebuild"',
        'id="update-resume-mode"',
        'id="update-btn-full-rebuild"',
        "断点续传",
        "只处理未完成/过期",
        "完全重建描述",
        "完全重建人脸",
        "完全重建当前任务",
    ]:
        assert expected in html

    assert "btnStart.textContent = GalleryI18n.t('common.resume')" in batch_desc_js
    assert "btnStart.textContent = GalleryI18n.t('common.resume')" in batch_tag_js
    assert "_confirmFullDescRebuild" in batch_desc_js
    assert "overwrite: true" in batch_desc_js
    assert "provider_id: this._activeProviderId," in batch_desc_js
    assert "file_ids: fileIds," in batch_desc_js
    assert 'id="bt-btn-full-rebuild"' not in html
    assert "_confirmFullTagRebuild" not in batch_tag_js
    assert "force: true" not in batch_tag_js
    assert "btnStart.textContent = GalleryI18n.t('common.resume')" in faces_js
    assert "options.payload || { scopes: { face: 'stale_missing' } }" in faces_js
    assert "_confirmFullFaceRebuild" in faces_js
    assert "payload: { force: true, scopes: { face: 'all' } }" in faces_js
    assert "const payload = this._taskPayload(action, options);" in app_js
    assert "scopeDimension: 'color'" in app_js
    assert "scopeDimension: 'search'" in app_js
    assert "_confirmFullTaskRebuild" in app_js
    assert "this.runSingle(action, { forceFull: true })" in app_js
    assert "this._runAll({ forceFull: true })" in app_js
    assert "all: 'update.force.all'" in app_js
    assert "const FloatingPanelStack" in app_js
    assert "FloatingPanelStack.show(this._panel)" in app_js
    assert "FloatingPanelStack.hide(this._panel)" in app_js
    assert "FloatingPanelStack.schedule()" in app_js
    assert "FloatingPanelStack.show(panel)" in batch_desc_js
    assert "FloatingPanelStack.hide(panel)" in batch_desc_js
    assert "FloatingPanelStack.show(panel)" in batch_tag_js
    assert "FloatingPanelStack.hide(panel)" in batch_tag_js
    assert "FloatingPanelStack.show(panel)" in faces_js
    assert "FloatingPanelStack.hide(panel)" in faces_js
    assert "this._btnStart.textContent = GalleryI18n.t('common.resume')" in app_js
    assert "#face-scan-panel" in css
    assert "top: 60px;" in css
    assert "bottom: auto;" in css
    assert "width: var(--panel-width, 720px);" in css
    assert "overflow-x: auto;" in css
    assert "min-width: max-content;" in css
    assert "white-space: nowrap;" in css


def test_scan_census_delegates_to_service_without_db_writes(monkeypatch, capsys):
    import cli

    called = {}

    def fake_census(source_dir=None, follow_links=False):
        called["source_dir"] = source_dir
        called["follow_links"] = follow_links
        return {
            "source_dir": source_dir,
            "follow_links": follow_links,
            "total_files": 2,
            "supported_files": 1,
            "unsupported_files": 1,
            "extensions": {
                ".jpg": {"count": 1, "supported": True},
                ".heif": {"count": 1, "supported": False},
            },
            "link_dirs_count": 0,
            "link_dirs": [],
            "error_dirs_count": 0,
            "error_dirs": [],
        }

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: called.setdefault("profile", profile))
    monkeypatch.setitem(sys.modules, "services.scan_census", type("ScanCensus", (), {
        "census_source_directory": staticmethod(fake_census),
    }))

    rc = cli.cmd_scan(argparse.Namespace(
        profile="local",
        dry_run=False,
        census=True,
        source="C:/library",
        include_unsupported=True,
        follow_links=True,
        register_only=False,
        allow_existing=False,
        compute_sha=False,
        sha_workers=16,
    ))

    out = capsys.readouterr().out
    assert rc == 0
    assert called == {"profile": "local", "source_dir": "C:/library", "follow_links": True}
    assert "census only" in out
    assert ".heif" in out


def test_scan_default_delegates_to_lightweight_incremental_update(monkeypatch, capsys):
    import cli

    called = {}

    def fake_run_incremental_update(generate_artifacts=True):
        called["generate_artifacts"] = generate_artifacts
        return {"new_count": 1, "deleted_count": 0, "changed_count": 0}

    initializer = types.ModuleType("services.initializer")
    initializer.run_incremental_update = fake_run_incremental_update
    monkeypatch.setitem(sys.modules, "services.initializer", initializer)
    monkeypatch.setattr(cli, "_apply_profile", lambda profile: called.setdefault("profile", profile))

    rc = cli.cmd_scan(argparse.Namespace(
        profile="photos",
        dry_run=False,
        census=False,
        source=None,
        include_unsupported=False,
        follow_links=False,
        register_only=False,
        allow_existing=False,
        compute_sha=False,
        sha_workers=16,
    ))

    out = capsys.readouterr().out
    assert rc == 0
    assert called == {"profile": "photos", "generate_artifacts": False}
    assert "[scan] new=1 replaced=0 deleted=0" in out


def test_supervise_detached_builds_service_launch(monkeypatch):
    import cli

    captured = {}

    def fake_launch(**kwargs):
        captured.update(kwargs)
        return {"return_value": 0, "pid": 1234, "log": "logs/local_local/supervisor_test.log"}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: captured.setdefault("profile", profile))
    monkeypatch.setattr(cli, "_launch_supervisor_detached", fake_launch)

    rc = cli.cmd_supervise(argparse.Namespace(
        profile="local",
        scope="all",
        limit=0,
        disable=[],
        dim=["search:where=local,batch=64,source=thumbnail"],
        include_llm=False,
        workers=16,
        avif_effort=2,
        concurrent=None,
        face_subprocess=True,
        detached=True,
        log=None,
        max_attempts=5,
        cooldown=9,
        resume_key="sha",
        change_key="size+mtime",
        read_order="leaf-folder",
        source_read_mode="read-once-fanout",
        source_read_workers=1,
    ))

    assert rc == 0
    assert captured["profile"] == "local"
    assert captured["scope"] == "all"
    assert captured["workers"] == 16
    assert captured["avif_effort"] == 2
    assert captured["dim_specs"] == ["search:where=local,batch=64,source=thumbnail", "llm:enabled=false"]
    assert captured["resume_key"] == "sha"
    assert captured["change_key"] == "size+mtime"
    assert captured["read_order"] == "leaf-folder"
    assert captured["source_read_mode"] == "read-once-fanout"
    assert captured["source_read_workers"] == 1
    assert captured["face_subprocess"] is False


def test_supervise_schedule_hdd_readonce_expands_detached_launch(monkeypatch):
    import cli

    captured = {}

    def fake_launch(**kwargs):
        captured.update(kwargs)
        return {"return_value": 0, "pid": 1234, "log": "logs/photos_local/supervisor_test.log"}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: captured.setdefault("profile", profile))
    monkeypatch.setattr(cli, "_launch_supervisor_detached", fake_launch)

    rc = cli.cmd_supervise(argparse.Namespace(
        profile="photos",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        workers=16,
        avif_effort=2,
        concurrent=None,
        face_subprocess=True,
        detached=True,
        log=None,
        max_attempts=5,
        cooldown=9,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        schedule="hdd-readonce",
    ))

    assert rc == 0
    assert captured["read_order"] == "leaf-folder"
    assert captured["source_read_mode"] == "read-once-fanout"
    assert captured["source_read_workers"] == 1
    assert captured["face_subprocess"] is False


def test_supervise_only_is_encoded_for_detached_child(monkeypatch):
    import cli

    captured = {}
    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(
        cli, "_launch_supervisor_detached", lambda **kwargs: captured.update(kwargs) or {
            "return_value": 0, "pid": 1234, "log": "supervisor.log"
        },
    )
    args = cli.build_parser().parse_args([
        "--profile", "f", "supervise", "--scope", "stale_missing",
        "--only", "thumbnail", "--schedule", "hdd-readonce", "--detached",
        "--no-face-subprocess",
    ])

    assert args.func(args) == 0
    specs = captured["dim_specs"]
    assert "thumbnail:enabled=false" not in specs
    for dimension in ("tags_wd", "tags_ram", "color", "scene", "search", "face"):
        assert "%s:enabled=false" % dimension in specs


def test_stop_requires_explicit_yes(capsys):
    import cli

    rc = cli.cmd_stop(argparse.Namespace(profile="local", pid=1234, supervisor=False, yes=False))

    out = capsys.readouterr().out
    assert rc == 2
    assert "--yes" in out


def test_status_delegates_to_process_control(monkeypatch, capsys):
    import cli
    import services.local_process_control as local_process_control

    called = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: called.setdefault("profile", profile))
    monkeypatch.setattr(local_process_control, "find_local_processes", lambda profile=None: called.update(
        process_profile=profile) or {
        "error": None,
        "processes": [{"pid": 1, "ppid": 0, "role": "supervisor", "name": "python"}],
    })

    rc = cli.cmd_status(argparse.Namespace(profile="photos_test"))

    out = capsys.readouterr().out
    assert rc == 0
    assert called["profile"] == "photos_test"
    assert called["process_profile"] == "photos_test"
    assert "role=supervisor" in out


def test_task_caption_prints_progress_until_completion(monkeypatch, capsys):
    import cli

    states = iter([
        {
            "running": True,
            "already_done": 7,
            "total_files": 17,
            "done": 0,
            "total": 10,
            "success": 0,
            "failed": 0,
            "skipped": 0,
        },
        {
            "running": False,
            "already_done": 10,
            "total_files": 17,
            "done": 3,
            "total": 10,
            "success": 3,
            "failed": 0,
            "skipped": 1,
        },
    ])
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    rc = cli._wait_caption_task(lambda: next(states), poll_interval=0)
    assert rc == 0
    out = capsys.readouterr().out
    assert "caption already_done=7 total_files=17 pending_done=0/10 success=0 failed=0 skipped=0" in out
    assert "caption already_done=10 total_files=17 pending_done=3/10 success=3 failed=0 skipped=1" in out


def test_stop_supervisor_delegates_profile_to_process_control(monkeypatch):
    import cli
    import services.local_process_control as local_process_control

    called = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: called.setdefault("profile", profile))
    monkeypatch.setattr(local_process_control, "stop_processes", lambda **kwargs: called.update(kwargs) or {
        "stopped": [1234],
        "errors": [],
        "results": [],
    })

    rc = cli.cmd_stop(argparse.Namespace(profile="photos_test", pid=None, supervisor=True, yes=True))

    assert rc == 0
    assert called["profile"] == "photos_test"
    assert called["supervisor"] is True
    assert called["pid"] is None


def test_monitor_delegates_to_job_monitor(monkeypatch):
    import cli

    called = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: called.setdefault("profile", profile))
    monkeypatch.setitem(sys.modules, "services.job_monitor", type("JobMonitor", (), {
        "run": staticmethod(lambda interval, once, no_db, profile=None: called.update(
            interval=interval, once=once, no_db=no_db, monitor_profile=profile) or 7),
    }))

    rc = cli.cmd_monitor(argparse.Namespace(profile="photos_test", interval=3.5, once=True, no_db=True))

    assert rc == 7
    assert called == {
        "profile": "photos_test",
        "interval": 3.5,
        "once": True,
        "no_db": True,
        "monitor_profile": "photos_test",
    }


def test_build_monitor_phase_runs_single_monitor_sample(monkeypatch):
    import cli

    called = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: called.setdefault("profile", profile))
    monkeypatch.setitem(sys.modules, "services.job_monitor", type("JobMonitor", (), {
        "run": staticmethod(lambda interval, once, no_db, profile=None: called.update(
            interval=interval, once=once, no_db=no_db, monitor_profile=profile) or 0),
    }))

    rc = cli.cmd_build(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        workers=0,
        avif_effort=None,
        concurrent=None,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        only=None,
        stage="all",
        schedule=None,
        plan=False,
        scan=False,
        process=False,
        monitor=True,
        poll_interval=7,
    ))

    assert rc == 0
    assert called["profile"] == "photos_test"
    assert called["monitor_profile"] == "photos_test"
    assert called["interval"] == 7
    assert called["once"] is True


def test_serve_delegates_to_uvicorn_without_starting_real_server(monkeypatch, capsys):
    import cli

    called = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: called.setdefault("profile", profile))
    monkeypatch.setattr(
        cli,
        "_open_browser_when_ready",
        lambda url, _webbrowser: called.setdefault("browser_url", url),
    )
    monkeypatch.setitem(sys.modules, "webbrowser", type("WebBrowser", (), {
        "open": staticmethod(lambda url: called.setdefault("browser_url", url)),
    }))
    monkeypatch.setitem(sys.modules, "threading", type("Threading", (), {
        "Thread": staticmethod(lambda target, name, daemon: type("Thread", (), {
            "start": staticmethod(target),
        })()),
    }))
    monkeypatch.setitem(sys.modules, "uvicorn", type("Uvicorn", (), {
        "run": staticmethod(lambda app, host, port, reload, log_level, access_log,
                            ssl_certfile, ssl_keyfile: called.update(
            app=app, host=host, port=port, reload=reload, log_level=log_level,
            access_log=access_log, ssl_certfile=ssl_certfile, ssl_keyfile=ssl_keyfile)),
    }))

    rc = cli.cmd_serve(argparse.Namespace(
        profile="photos_test", host="127.0.0.1", port=39999, open_browser=True,
    ))

    out = capsys.readouterr().out
    assert rc == 0
    assert called["profile"] == "photos_test"
    assert called["app"] == "app:app"
    assert called["host"] == "127.0.0.1"
    assert called["port"] == 39999
    assert called["browser_url"] == "http://127.0.0.1:39999"
    assert called["reload"] is False
    assert "[serve]" in out
    assert called["access_log"] is False
    assert called["ssl_certfile"] is None and called["ssl_keyfile"] is None


def test_browser_open_waits_for_health(monkeypatch):
    import urllib.request
    import cli

    attempts = []
    opened = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def getcode(self):
            return self.status

    def fake_urlopen(url, **_kwargs):
        attempts.append(url)
        if len(attempts) < 3:
            raise OSError("not ready")
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    browser = type("Browser", (), {
        "open": staticmethod(lambda url: opened.append(url) or True),
    })

    assert cli._open_browser_when_ready("http://127.0.0.1:39999", browser)
    assert attempts == [
        "http://127.0.0.1:39999/health",
        "http://127.0.0.1:39999/health",
        "http://127.0.0.1:39999/health",
    ]
    assert opened == ["http://127.0.0.1:39999"]


def test_browser_open_timeout_does_not_open(monkeypatch):
    import cli

    opened = []
    browser = type("Browser", (), {
        "open": staticmethod(lambda url: opened.append(url) or True),
    })
    assert not cli._open_browser_when_ready(
        "http://127.0.0.1:39999", browser, timeout=0,
    )
    assert opened == []


def test_app_logging_writes_details_to_profile_log_and_keeps_console_quiet(tmp_path, monkeypatch):
    import logging
    import os
    from services.runtime_logging import configure_runtime_logging

    log_path = configure_runtime_logging(base_dir=str(tmp_path), profile="photos_test")
    root = logging.getLogger()

    assert os.path.normpath(str(log_path)).endswith(os.path.normpath("logs/photos_test_local/web.log"))
    assert any(isinstance(h, logging.FileHandler) for h in root.handlers)
    console_handlers = [h for h in root.handlers if not isinstance(h, logging.FileHandler)]
    assert console_handlers
    assert all(h.level >= logging.WARNING for h in console_handlers)


def test_process_accepts_dim_knobs_and_starts_convergence(monkeypatch, capsys):
    import cli
    import services.converge_run as converge_run

    captured = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: captured.setdefault("profile", profile))
    monkeypatch.setattr(cli, "_search_runtime_is_safe", lambda _dimensions: True)
    monkeypatch.setattr(converge_run, "start", lambda scopes, read_order, source_read_mode, pipeline_overrides=None:
                        captured.update(scopes=scopes, read_order=read_order,
                                        source_read_mode=source_read_mode,
                                        pipeline_overrides=pipeline_overrides) or True)

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=["search:where=local,batch=64,source=thumbnail"],
        include_llm=False,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        no_wait=True,
        poll_interval=0.01,
    ))

    out = capsys.readouterr().out
    assert rc == 0
    assert captured["profile"] == "photos_test"
    assert captured["scopes"] == {
        "thumbnail": "stale_missing",
        "tags_wd": "stale_missing",
        "tags_ram": "stale_missing",
        "color": "stale_missing",
        "scene": "stale_missing",
        "search": "stale_missing",
        "face": "stale_missing",
    }
    assert captured["read_order"] == "path"
    assert captured["source_read_mode"] == "parallel"
    assert captured["pipeline_overrides"]["search"] == {
        "where": "local", "batch": 64, "source": "thumbnail"
    }
    assert "only supports enabled=true/false" not in out
    assert "[process] launched in background." in out


def test_process_monitor_prints_database_completed_progress(monkeypatch, capsys):
    import cli
    import services.converge_run as converge_run

    captured = {}
    state = {
        "running": False,
        "current_dimension": "read-once-fanout",
        "done": 0,
        "total": 1880,
        "success": 0,
        "errors": 0,
        "already_done": 120,
        "total_work": 2000,
        "total_files": 1000,
    }

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: captured.setdefault("profile", profile))
    monkeypatch.setattr(converge_run, "start", lambda scopes, read_order, source_read_mode, pipeline_overrides=None:
                        captured.update(scopes=scopes, read_order=read_order,
                                        source_read_mode=source_read_mode,
                                        pipeline_overrides=pipeline_overrides) or True)
    monkeypatch.setattr(converge_run, "get_state", lambda: dict(state))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        only="thumbnail,face",
        stage="all",
        schedule="hdd-readonce",
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        thumb_short_edge=None,
        thumb_quality=None,
        face_model=None,
        face_det_size=None,
        face_det_thresh=None,
        face_crop_size=None,
        face_cluster_thresh=None,
        face_match_thresh=None,
        search_model=None,
        clip_model=None,
        clip_pretrained=None,
        search_batch=None,
        no_wait=False,
        poll_interval=0,
    ))

    out = capsys.readouterr().out
    assert rc == 0
    assert "already_done=120 total_work=2000 total_files=1000 pending_done=0/1880 success=0 errors=0" in out


def test_process_monitor_suppresses_startup_zero_total_line(monkeypatch, capsys):
    import cli
    import services.converge_run as converge_run

    states = iter([
        {
            "running": True,
            "current_dimension": "",
            "done": 0,
            "total": 0,
            "success": 0,
            "errors": 0,
            "already_done": 0,
            "total_work": 0,
            "total_files": 0,
        },
        {
            "running": False,
            "current_dimension": "read-once-fanout",
            "done": 0,
            "total": 1880,
            "success": 0,
            "errors": 0,
            "already_done": 120,
            "total_work": 2000,
            "total_files": 1000,
        },
    ])

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(converge_run, "start", lambda *args, **kwargs: True)
    monkeypatch.setattr(converge_run, "get_state", lambda: dict(next(states)))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        only="thumbnail,face",
        stage="all",
        schedule="hdd-readonce",
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        thumb_short_edge=None,
        thumb_quality=None,
        face_model=None,
        face_det_size=None,
        face_det_thresh=None,
        face_crop_size=None,
        face_cluster_thresh=None,
        face_match_thresh=None,
        search_model=None,
        clip_model=None,
        clip_pretrained=None,
        search_batch=None,
        no_wait=False,
        poll_interval=0,
    ))

    out = capsys.readouterr().out
    assert rc == 0
    assert "done=0/0" not in out
    assert "already_done=120 total_work=2000 total_files=1000 pending_done=0/1880" in out


def test_process_stage_original_fanout_selects_only_read_once_dimensions(monkeypatch):
    import cli
    import services.converge_run as converge_run

    captured = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: captured.setdefault("profile", profile))
    monkeypatch.setattr(cli, "_search_runtime_is_safe", lambda _dimensions: True)
    monkeypatch.setattr(converge_run, "start", lambda scopes, read_order, source_read_mode, pipeline_overrides=None:
                        captured.update(scopes=scopes, read_order=read_order,
                                        source_read_mode=source_read_mode,
                                        pipeline_overrides=pipeline_overrides) or True)

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        only=None,
        stage="original-fanout",
        schedule="hdd-readonce",
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        no_wait=True,
        poll_interval=0.01,
    ))

    assert rc == 0
    assert captured["scopes"] == {
        "thumbnail": "stale_missing",
        "face": "stale_missing",
        "search": "stale_missing",
    }
    assert captured["read_order"] == "leaf-folder"
    assert captured["source_read_mode"] == "read-once-fanout"


def test_process_only_selects_requested_dimensions(monkeypatch):
    import cli
    import services.converge_run as converge_run

    captured = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: captured.setdefault("profile", profile))
    monkeypatch.setattr(converge_run, "start", lambda scopes, read_order, source_read_mode, pipeline_overrides=None:
                        captured.update(scopes=scopes, read_order=read_order,
                                        source_read_mode=source_read_mode,
                                        pipeline_overrides=pipeline_overrides) or True)

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="all",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        only="tags_wd,tags_ram,color",
        stage="all",
        schedule=None,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        no_wait=True,
        poll_interval=0.01,
    ))

    assert rc == 0
    assert captured["scopes"] == {
        "tags_wd": "all",
        "tags_ram": "all",
        "color": "all",
    }


def test_process_rejects_unsupported_remote_where_before_start(monkeypatch, capsys):
    import cli
    import services.converge_run as converge_run

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(converge_run, "start", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("process must reject unsupported remote where before starting")))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=["search:where=remote"],
        include_llm=False,
        only=None,
        stage="all",
        schedule=None,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        no_wait=True,
        poll_interval=0.01,
    ))

    out = capsys.readouterr().out
    assert rc == 2
    assert "not executor-bound" in out


def test_process_rejects_unsupported_device_before_start(monkeypatch, capsys):
    import cli
    import services.converge_run as converge_run

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(converge_run, "start", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("process must reject unsupported device before starting")))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=["search:device=cuda"],
        include_llm=False,
        only=None,
        stage="all",
        schedule=None,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        no_wait=True,
        poll_interval=0.01,
    ))

    out = capsys.readouterr().out
    assert rc == 2
    assert "not executor-bound" in out


def test_process_rejects_cpu_device_before_start(monkeypatch, capsys):
    import cli
    import services.converge_run as converge_run

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(converge_run, "start", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("process must reject device before starting")))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=["color:device=cpu"],
        include_llm=False,
        only=None,
        stage="all",
        schedule=None,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        no_wait=True,
        poll_interval=0.01,
    ))

    out = capsys.readouterr().out
    assert rc == 2
    assert "not executor-bound" in out


def test_process_rejects_unsupported_batch_before_start(monkeypatch, capsys):
    import cli
    import services.converge_run as converge_run

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(converge_run, "start", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("process must reject unsupported batch before starting")))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=["face:batch=8"],
        include_llm=False,
        only=None,
        stage="all",
        schedule=None,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        no_wait=True,
        poll_interval=0.01,
    ))

    out = capsys.readouterr().out
    assert rc == 2
    assert "not executor-bound" in out


def test_process_rejects_explicit_concurrent_flag_before_start(monkeypatch, capsys):
    import cli
    import services.converge_run as converge_run

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(converge_run, "start", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("process must reject unsupported concurrent flag before starting")))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        only=None,
        stage="all",
        schedule=None,
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=False,
        no_wait=True,
        poll_interval=0.01,
    ))

    out = capsys.readouterr().out
    assert rc == 2
    assert "not executor-bound" in out
    assert "--schedule" in out


def test_process_passes_source_read_mode_to_convergence(monkeypatch):
    import cli
    import services.converge_run as converge_run
    import services.pipeline_config as pipeline_config

    captured = {}

    class Dim:
        def __init__(self, enabled):
            self.enabled = enabled

    class FakePipeline:
        read_order = "leaf-folder"
        source_read_mode = "read-once-fanout"
        dims = {dim: Dim(dim == "thumbnail") for dim in cli._DIMENSIONS}

    def fake_resolve(profile, dim_specs=None, resume_key=None, change_key=None,
                     read_order="path", source_read_mode="parallel", compute_sha=None):
        captured["resolve_source_read_mode"] = source_read_mode
        captured["resolve_read_order"] = read_order
        return FakePipeline()

    def fake_start(scopes, read_order="path", source_read_mode=None, pipeline_overrides=None):
        captured["scopes"] = scopes
        captured["start_read_order"] = read_order
        captured["start_source_read_mode"] = source_read_mode
        captured["pipeline_overrides"] = pipeline_overrides
        return True

    monkeypatch.setenv("AISMART_SOURCE_READ_MODE", "parallel")
    monkeypatch.setattr(cli, "_apply_profile", lambda profile: captured.setdefault("profile", profile))
    monkeypatch.setattr(pipeline_config, "resolve_pipeline", fake_resolve)
    monkeypatch.setattr(converge_run, "start", fake_start)

    rc = cli.cmd_process(argparse.Namespace(
        profile="local",
        scope="stale_missing",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        resume_key=None,
        change_key=None,
        read_order="leaf-folder",
        source_read_mode="read-once-fanout",
        source_read_workers=1,
        workers=0,
        avif_effort=None,
        concurrent=None,
        no_wait=True,
        poll_interval=0.01,
    ))

    assert rc == 0
    assert captured["resolve_source_read_mode"] == "read-once-fanout"
    assert captured["resolve_read_order"] == "leaf-folder"
    assert captured["start_source_read_mode"] == "read-once-fanout"
    assert captured["start_read_order"] == "leaf-folder"
    assert captured["scopes"] == {"thumbnail": "stale_missing"}


def test_process_applies_runtime_generation_env_and_search_batch(monkeypatch):
    import cli
    import services.converge_run as converge_run

    captured = {}

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: captured.setdefault("profile", profile))
    monkeypatch.setattr(cli, "_search_runtime_is_safe", lambda _dimensions: True)
    monkeypatch.setattr(converge_run, "start", lambda scopes, read_order, source_read_mode, pipeline_overrides=None:
                        captured.update(scopes=scopes, read_order=read_order,
                                        source_read_mode=source_read_mode,
                                        pipeline_overrides=pipeline_overrides) or True)

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test",
        scope="all",
        limit=0,
        disable=[],
        dim=[],
        include_llm=False,
        only="thumbnail,face,search",
        stage="all",
        schedule="hdd-readonce",
        resume_key=None,
        change_key=None,
        read_order="path",
        source_read_mode="parallel",
        source_read_workers=0,
        workers=0,
        avif_effort=None,
        concurrent=None,
        thumb_short_edge=768,
        thumb_quality=90,
        face_model="buffalo_l",
        face_det_size="768x768",
        face_det_thresh=0.35,
        face_crop_size=192,
        face_cluster_thresh=0.6,
        face_match_thresh=0.52,
        search_model="clip",
        clip_model="ViT-H-14",
        clip_pretrained="laion2b_s32b_b79k",
        search_batch=32,
        no_wait=True,
        poll_interval=0.01,
    ))

    assert rc == 0
    assert captured["scopes"] == {"thumbnail": "all", "face": "all", "search": "all"}
    assert captured["source_read_mode"] == "read-once-fanout"
    assert captured["read_order"] == "leaf-folder"
    assert captured["pipeline_overrides"]["search"]["batch"] == 32
    assert os.environ["AISMART_THUMB_SHORT_EDGE"] == "768"
    assert os.environ["AISMART_THUMB_QUALITY"] == "90"
    assert os.environ["AISMART_FACE_MODEL_NAME"] == "buffalo_l"
    assert os.environ["AISMART_FACE_DET_SIZE"] == "768x768"
    assert os.environ["AISMART_FACE_DET_THRESH"] == "0.35"
    assert os.environ["AISMART_FACE_CROP_SIZE"] == "192"
    assert os.environ["AISMART_FACE_CLUSTER_THRESH"] == "0.6"
    assert os.environ["AISMART_FACE_MATCH_THRESH"] == "0.52"
    assert os.environ["AISMART_ITOI_MODEL"] == "clip"
    assert os.environ["AISMART_CLIP_MODEL_NAME"] == "ViT-H-14"
    assert os.environ["AISMART_CLIP_PRETRAINED"] == "laion2b_s32b_b79k"


def test_update_scan_census_route_delegates_to_service(monkeypatch):
    import routes.update as update

    called = {}

    def fake_census(source_dir=None, follow_links=False):
        called["source_dir"] = source_dir
        called["follow_links"] = follow_links
        return {
            "source_dir": source_dir,
            "follow_links": follow_links,
            "total_files": 3,
            "supported_files": 2,
            "unsupported_files": 1,
            "extensions": {
                ".jpg": {"count": 2, "supported": True},
                ".heif": {"count": 1, "supported": False},
            },
            "link_dirs_count": 0,
            "link_dirs": [],
            "error_dirs_count": 0,
            "error_dirs": [],
        }

    monkeypatch.setitem(sys.modules, "services.scan_census", type("ScanCensus", (), {
        "census_source_directory": staticmethod(fake_census),
    }))

    result = asyncio.run(update.trigger_scan_census(
        source="C:/library",
        follow_links=1,
        include_unsupported=0,
    ))

    assert result["status"] == "ok"
    assert called == {"source_dir": "C:/library", "follow_links": True}
    assert result["extensions"] == {".jpg": {"count": 2, "supported": True}}


def test_update_scan_route_delegates_to_incremental_service(monkeypatch):
    import routes.update as update

    called = {}

    initializer = types.ModuleType("services.initializer")

    def fake_run_incremental_update(generate_artifacts=True):
        called["scan_generate_artifacts"] = generate_artifacts
        return {"new_count": 1, "deleted_count": 0, "changed_count": 2}

    initializer.run_incremental_update = fake_run_incremental_update
    monkeypatch.setitem(sys.modules, "services.initializer", initializer)

    database = types.ModuleType("models.database")
    database.rebuild_folder_table = lambda: called.setdefault("folders", True)
    database.rebuild_timeline_stats = lambda: called.setdefault("timeline", True)
    monkeypatch.setitem(sys.modules, "models.database", database)

    file_tree = types.ModuleType("routes.file_tree")
    file_tree.invalidate_tree_cache = lambda: called.setdefault("tree_cache", True)
    file_tree.set_folders_ready = lambda ready: called.setdefault("folders_ready", ready)
    monkeypatch.setitem(sys.modules, "routes.file_tree", file_tree)

    for module_name in ("routes.gallery", "routes.timeline"):
        module = types.ModuleType(module_name)
        module.invalidate_gallery_cache = lambda: called.setdefault("gallery_cache", True)
        module.invalidate_stats_cache = lambda: called.setdefault("stats_cache", True)
        module.invalidate_timeline_cache = lambda: called.setdefault("timeline_cache", True)
        monkeypatch.setitem(sys.modules, module_name, module)

    result = asyncio.run(update.trigger_scan())

    assert result == {"status": "ok", "new": 1, "deleted": 0, "changed": 2}
    assert called["scan_generate_artifacts"] is False
    assert called["folders"] is True
    assert called["timeline"] is True
    assert called["folders_ready"] is True


def test_update_route_launches_convergence_dimensions(monkeypatch):
    import routes.update as update

    async def fake_scan():
        return {"status": "ok", "new": 1, "deleted": 0, "changed": 0}

    async def fake_step():
        return {"status": "ok"}

    launched = {}

    import services.converge_run as converge_run

    def fake_start(scopes, read_order="path", source_read_mode=None):
        launched["scopes"] = scopes
        launched["read_order"] = read_order
        launched["source_read_mode"] = source_read_mode
        return True

    monkeypatch.setattr(update, "trigger_scan", fake_scan)
    monkeypatch.setattr(update, "trigger_thumbnail", fake_step)
    monkeypatch.setattr(update, "trigger_description", fake_step)
    monkeypatch.setattr(update, "trigger_color_extraction", fake_step)
    monkeypatch.setattr(update, "trigger_itoi", fake_step)
    monkeypatch.setattr(update, "trigger_integrity_check", fake_step)
    monkeypatch.setattr(converge_run, "start", fake_start)

    for module_name in ("routes.gallery", "routes.timeline", "routes.tags"):
        monkeypatch.setitem(sys.modules, module_name, type("CacheModule", (), {
            "invalidate_gallery_cache": staticmethod(lambda: None),
            "invalidate_stats_cache": staticmethod(lambda: None),
            "invalidate_timeline_cache": staticmethod(lambda: None),
            "invalidate_tags_cache": staticmethod(lambda: None),
        }))

    result = asyncio.run(update.trigger_update())

    assert result["status"] == "ok"
    assert launched["scopes"] == {
        "face": "stale_missing",
        "tags_wd": "stale_missing",
        "tags_ram": "stale_missing",
        "scene": "stale_missing",
    }
    assert launched["read_order"] == "path"
    assert launched["source_read_mode"] == "read-once-fanout"
    assert result["results"]["converge"]["launched"] is True


def test_update_route_passes_source_read_controls_to_convergence(monkeypatch):
    import routes.update as update

    async def fake_scan():
        return {"status": "ok", "new": 0, "deleted": 0, "changed": 0}

    async def fake_step():
        return {"status": "ok"}

    launched = {}

    import services.converge_run as converge_run

    def fake_start(scopes, read_order="path", source_read_mode=None):
        launched["scopes"] = scopes
        launched["read_order"] = read_order
        launched["source_read_mode"] = source_read_mode
        return True

    monkeypatch.setattr(update, "trigger_scan", fake_scan)
    monkeypatch.setattr(update, "trigger_thumbnail", fake_step)
    monkeypatch.setattr(update, "trigger_description", fake_step)
    monkeypatch.setattr(update, "trigger_color_extraction", fake_step)
    monkeypatch.setattr(update, "trigger_itoi", fake_step)
    monkeypatch.setattr(update, "trigger_integrity_check", fake_step)
    monkeypatch.setattr(converge_run, "start", fake_start)

    for module_name in ("routes.gallery", "routes.timeline", "routes.tags"):
        monkeypatch.setitem(sys.modules, module_name, type("CacheModule", (), {
            "invalidate_gallery_cache": staticmethod(lambda: None),
            "invalidate_stats_cache": staticmethod(lambda: None),
            "invalidate_timeline_cache": staticmethod(lambda: None),
            "invalidate_tags_cache": staticmethod(lambda: None),
        }))

    result = asyncio.run(update.trigger_update(
        read_order="leaf-folder",
        source_read_mode="read-once-fanout",
    ))

    assert result["status"] == "ok"
    assert launched["read_order"] == "leaf-folder"
    assert launched["source_read_mode"] == "read-once-fanout"
    assert result["results"]["converge"]["read_order"] == "leaf-folder"
    assert result["results"]["converge"]["source_read_mode"] == "read-once-fanout"


def test_update_route_rejects_bad_source_read_controls_before_side_effects(monkeypatch):
    import routes.update as update

    called = {}

    async def fake_scan():
        called["scan"] = True
        return {"status": "ok"}

    monkeypatch.setattr(update, "trigger_scan", fake_scan)

    result = asyncio.run(update.trigger_update(
        read_order="mtime",
        source_read_mode="read-once-fanout",
    ))

    assert result["status"] == "error"
    assert "source-read-mode" in result["message"]
    assert called == {}


def test_update_route_rejects_unknown_read_order_before_side_effects(monkeypatch):
    import routes.update as update

    called = {}

    async def fake_scan():
        called["scan"] = True
        return {"status": "ok"}

    monkeypatch.setattr(update, "trigger_scan", fake_scan)

    result = asyncio.run(update.trigger_update(
        read_order="unknown",
        source_read_mode="parallel",
    ))

    assert result["status"] == "error"
    assert "read_order" in result["message"]
    assert called == {}


def test_build_plan_route_returns_safe_plan(monkeypatch):
    import routes.build as build

    monkeypatch.setattr(build, "_profile_paths", lambda: {
        "profile": "photos_test",
        "source_dir": "C:/gallery/sample_photos_test",
        "database_dir": "E:/Gallery/database/photos_test",
    })

    result = asyncio.run(build.build_plan({
        "scan": True,
        "process": True,
        "monitor": True,
        "scope": "stale_missing",
        "dimensions": ["thumbnail", "face", "search"],
        "read_order": "leaf-folder",
        "source_read_mode": "read-once-fanout",
    }))

    assert result["status"] == "ok"
    assert result["plan"]["command"] == "build"
    assert result["plan"]["destructive"] is False
    assert result["plan"]["writes_source_dir"] is False
    assert result["plan"]["dimensions"] == ["thumbnail", "face", "search"]


def test_build_plan_route_honors_stage_and_schedule(monkeypatch):
    import routes.build as build

    monkeypatch.setattr(build, "_profile_paths", lambda: {
        "profile": "photos_test",
        "source_dir": "C:/gallery/sample_photos_test",
        "database_dir": "E:/Gallery/database/photos_test",
    })

    result = asyncio.run(build.build_plan({
        "scan": True,
        "process": True,
        "stage": "original-fanout",
        "schedule": "hdd-readonce",
    }))

    assert result["status"] == "ok"
    assert result["plan"]["dimensions"] == ["thumbnail", "face", "search"]
    assert result["plan"]["read_order"] == "leaf-folder"
    assert result["plan"]["source_read_mode"] == "read-once-fanout"


def test_build_plan_route_honors_only_over_stage(monkeypatch):
    import routes.build as build

    monkeypatch.setattr(build, "_profile_paths", lambda: {
        "profile": "photos_test",
        "source_dir": "C:/gallery/sample_photos_test",
        "database_dir": "E:/Gallery/database/photos_test",
    })

    result = asyncio.run(build.build_plan({
        "process": True,
        "stage": "original-fanout",
        "only": "tags_wd,tags_ram",
        "schedule": "serial",
    }))

    assert result["status"] == "ok"
    assert result["plan"]["dimensions"] == ["tags_wd", "tags_ram"]
    assert result["plan"]["source_read_mode"] == "leaf-serial"


def test_build_start_route_runs_scan_and_launches_process(monkeypatch):
    import routes.build as build

    called = {}

    monkeypatch.setattr(build, "_profile_paths", lambda: {
        "profile": "photos_test",
        "source_dir": "C:/gallery/sample_photos_test",
        "database_dir": "E:/Gallery/database/photos_test",
    })

    async def fake_scan():
        called["scan"] = True
        return {"status": "ok", "new": 1}

    def fake_process(plan):
        called["process"] = {
            "dimensions": plan["dimensions"],
            "scope": plan["scope"],
            "read_order": plan["read_order"],
            "source_read_mode": plan["source_read_mode"],
        }
        return True

    monkeypatch.setattr(build, "_run_scan_phase", fake_scan)
    monkeypatch.setattr(build, "_launch_process_phase", fake_process)

    result = asyncio.run(build.build_start({
        "scan": True,
        "process": True,
        "dimensions": ["thumbnail", "face", "search"],
        "scope": "stale_missing",
        "read_order": "leaf-folder",
        "source_read_mode": "read-once-fanout",
    }))

    assert result["status"] == "ok"
    assert called["scan"] is True
    assert called["process"] == {
        "dimensions": ["thumbnail", "face", "search"],
        "scope": "stale_missing",
        "read_order": "leaf-folder",
        "source_read_mode": "read-once-fanout",
    }
    assert result["results"]["process"]["launched"] is True


def test_build_start_route_runs_monitor_sample(monkeypatch):
    import routes.build as build

    called = {}

    monkeypatch.setattr(build, "_profile_paths", lambda: {
        "profile": "photos_test",
        "source_dir": "C:/gallery/sample_photos_test",
        "database_dir": "E:/Gallery/database/photos_test",
    })
    monkeypatch.setitem(sys.modules, "services.job_monitor", type("JobMonitor", (), {
        "sample": staticmethod(lambda no_db=False, profile=None: called.update(
            no_db=no_db, monitor_profile=profile) or {"gpu_util": 0, "gpu_mem_mb": 0}),
    }))

    result = asyncio.run(build.build_start({
        "monitor": True,
        "stage": "original-fanout",
        "schedule": "hdd-readonce",
    }))

    assert result["status"] == "ok"
    assert called == {"no_db": False, "monitor_profile": "photos_test"}
    assert result["results"]["monitor"]["gpu_util"] == 0


def test_rebuild_plan_route_reports_three_yes_requirement(monkeypatch):
    import routes.build as build

    monkeypatch.setattr(build, "_profile_paths", lambda: {
        "profile": "photos_test",
        "source_dir": "C:/gallery/sample_photos_test",
        "database_dir": "E:/Gallery/database/photos_test",
    })

    result = asyncio.run(build.rebuild_plan({
        "reset_db": True,
        "backup_db": True,
        "scan": True,
        "process": True,
        "dimensions": ["thumbnail"],
    }))

    assert result["status"] == "ok"
    assert result["plan"]["command"] == "rebuild"
    assert result["plan"]["destructive"] is True
    assert result["plan"]["required_yes_count"] == 3


def test_rebuild_start_route_rejects_without_three_yes(monkeypatch):
    import routes.build as build
    from services import rebuild_safety

    monkeypatch.setattr(build, "_profile_paths", lambda: {
        "profile": "photos_test",
        "source_dir": "C:/gallery/sample_photos_test",
        "database_dir": "E:/Gallery/database/photos_test",
    })
    monkeypatch.setattr(rebuild_safety, "archive_database_for_rebuild",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("must not archive without three yes")))

    result = asyncio.run(build.rebuild_start({
        "reset_db": True,
        "backup_db": True,
        "confirmations": ["yes", "no", "yes"],
    }))

    assert result["status"] == "error"
    assert "three" in result["message"].lower()


def test_rebuild_start_route_archives_then_runs_requested_phases(monkeypatch):
    import routes.build as build
    from services import rebuild_safety

    called = {}

    monkeypatch.setattr(build, "_profile_paths", lambda: {
        "profile": "photos_test",
        "source_dir": "C:/gallery/sample_photos_test",
        "database_dir": "E:/Gallery/database/photos_test",
    })
    monkeypatch.setattr(rebuild_safety, "archive_database_for_rebuild",
                        lambda database_dir, run_id: called.setdefault(
                            "archive", {"database_dir": database_dir, "run_id": run_id}) or {
                            "backup_dir": "backup", "manifest_path": "manifest"})

    async def fake_scan():
        called["scan"] = True
        return {"status": "ok"}

    def fake_process(plan):
        called["process"] = plan["dimensions"]
        return True

    monkeypatch.setattr(build, "_run_scan_phase", fake_scan)
    monkeypatch.setattr(build, "_launch_process_phase", fake_process)

    result = asyncio.run(build.rebuild_start({
        "reset_db": True,
        "backup_db": True,
        "confirmations": ["yes", "yes", "yes"],
        "scan": True,
        "process": True,
        "dimensions": ["thumbnail", "face"],
    }))

    assert result["status"] == "ok"
    assert called["archive"]["database_dir"].replace("\\", "/").endswith("database/photos_test")
    assert called["scan"] is True
    assert called["process"] == ["thumbnail", "face"]


def test_process_resumes_after_recoverable_stop(monkeypatch):
    import argparse
    import cli
    import services.converge_run as converge_run

    starts = []
    states = iter([
        {  # 第一次：remote batch failed（recoverable）→ 停止
            "running": False, "current_dimension": "tags_wd",
            "done": 50, "total": 100, "success": 40, "errors": 10,
            "total_work": 100, "total_files": 100, "already_done": 0,
            "status_text": "stopped: tags_wd remote batch failed after bounded retries",
            "fatal_error": {"dimension": "tags_wd",
                            "error_code": "remote_tag_batch_failed",
                            "threshold": 2, "recoverable": True},
        },
        {  # 第二次：续传完成，无错误
            "running": False, "current_dimension": "tags_wd",
            "done": 100, "total": 100, "success": 100, "errors": 0,
            "total_work": 100, "total_files": 100, "already_done": 50,
            "status_text": "finished: success 100, errors 0",
        },
    ])

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(cli, "_search_runtime_is_safe", lambda _dimensions: True)
    monkeypatch.setattr(converge_run, "start", lambda scopes, read_order, source_read_mode, pipeline_overrides=None:
                        starts.append(dict(scopes)) or True)
    monkeypatch.setattr(converge_run, "get_state", lambda: next(states))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test", scope="stale_missing", limit=0,
        disable=[], dim=[], include_llm=False,
        resume_key=None, change_key=None, read_order="path",
        source_read_mode="parallel", source_read_workers=0,
        workers=0, avif_effort=None, concurrent=None,
        no_wait=False, poll_interval=0.01,
        max_attempts=3, cooldown=0,
    ))

    assert rc == 0
    assert len(starts) == 2  # 可恢复停止后自动续传一次并完成


def test_process_keeps_resuming_even_on_non_recoverable_fatal(monkeypatch):
    import argparse
    import cli
    import services.converge_run as converge_run

    starts = []
    states = iter([
        {  # 第一次：配置/系统性类 fatal（无 recoverable 标记）——依然自动续传，不停
            "running": False, "current_dimension": "thumbnail",
            "done": 10, "total": 100, "success": 0, "errors": 90,
            "total_work": 100, "total_files": 100, "already_done": 0,
            "status_text": "stopped after 25 thumbnail failures without a successful result",
            "fatal_error": {"dimension": "thumbnail",
                            "error_code": "thumbnail_source_missing",
                            "threshold": 25},
        },
        {  # 第二次：续传完成
            "running": False, "current_dimension": "thumbnail",
            "done": 100, "total": 100, "success": 100, "errors": 0,
            "total_work": 100, "total_files": 100, "already_done": 10,
            "status_text": "finished: success 100, errors 0",
        },
    ])

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(cli, "_search_runtime_is_safe", lambda _dimensions: True)
    monkeypatch.setattr(converge_run, "start", lambda scopes, read_order, source_read_mode, pipeline_overrides=None:
                        starts.append(dict(scopes)) or True)
    monkeypatch.setattr(converge_run, "get_state", lambda: next(states))

    rc = cli.cmd_process(argparse.Namespace(
        profile="photos_test", scope="stale_missing", limit=0,
        disable=[], dim=[], include_llm=False,
        resume_key=None, change_key=None, read_order="path",
        source_read_mode="parallel", source_read_workers=0,
        workers=0, avif_effort=None, concurrent=None,
        no_wait=False, poll_interval=0.01,
        max_attempts=0, cooldown=0,  # 0 = 无限续传
    ))

    assert rc == 0
    assert len(starts) == 2  # 无任何"自动停止"：fatal 也继续续传直到完成


def test_task_resumes_after_recoverable_stop(monkeypatch):
    import argparse
    import cli
    import services.converge_run as converge_run

    starts = []
    waits = iter([1, 0])  # 第一次有错误，续传后完成
    states = iter([
        {"running": False, "errors": 5,
         "status_text": "stopped: tags_wd remote batch failed after bounded retries",
         "fatal_error": {"error_code": "remote_tag_batch_failed", "recoverable": True}},
        {"running": False, "errors": 0,
         "status_text": "finished: success 100, errors 0"},
    ])

    monkeypatch.setattr(cli, "_apply_profile", lambda profile: None)
    monkeypatch.setattr(converge_run, "start", lambda scopes, **kwargs:
                        starts.append(dict(scopes)) or True)
    monkeypatch.setattr(cli, "_wait_convergence", lambda task_id: next(waits))
    monkeypatch.setattr(converge_run, "get_state", lambda: next(states))

    rc = cli.cmd_task(argparse.Namespace(
        profile="photos_test", task_name="tags",
        force=False, overwrite=False, scope_dim=[],
        task_id=None, cancel_event=None,
        max_attempts=3, cooldown=0,
    ))

    assert rc == 0
    assert len(starts) == 2  # web 任务可恢复停止后自动续传
