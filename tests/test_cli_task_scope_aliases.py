# PURPOSE: Keep old task-panel scope payloads compatible with canonical CLI dimensions.
# WHEN: Changing task-to-CLI scope forwarding in routes/cli_tasks.py.
# MAINTAIN: Exercise only argument parsing and a mocked command center.
# DO NOT: Execute real processors, open gallery databases, or import the web application.
import asyncio
import copy
import sys
import types

import pytest

from routes import cli_tasks


_TASK_DIMENSIONS = [("colors", "color"), ("itoi", "search")]


def _parse_task(argv):
    import cli

    return cli.build_parser().parse_args(argv)


def _scope_map(args, dimension):
    import cli

    return cli._task_scope_map(
        args, [dimension], "all" if args.force else "stale_missing"
    )


@pytest.fixture
def command_center(monkeypatch):
    """Stub the lazy route import without importing any processing services."""
    import services

    calls = []
    result = {"status": "started", "task_id": "mock-task"}
    fake = types.ModuleType("services.cli_command_center")

    def start_task(key, argv):
        calls.append((key, list(argv)))
        return result

    fake.start_task = start_task
    monkeypatch.setitem(sys.modules, "services.cli_command_center", fake)
    monkeypatch.setattr(services, "cli_command_center", fake, raising=False)
    return calls, result


@pytest.mark.parametrize("name,dimension", _TASK_DIMENSIONS)
@pytest.mark.parametrize("scope", ["stale_missing", "stale", "all", "skip"])
@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "canonical"])
def test_task_scope_keys_use_canonical_dimensions(name, dimension, scope, legacy):
    key = name if legacy else dimension
    body = {"scopes": {key: scope}}
    original = copy.deepcopy(body)

    argv = cli_tasks._task_argv(name, body)

    assert argv == ["task", name, "--scope-dim", f"{dimension}:{scope}"]
    assert _scope_map(_parse_task(argv), dimension) == (
        {} if scope == "skip" else {dimension: scope}
    )
    assert body == original


@pytest.mark.parametrize("name,dimension", _TASK_DIMENSIONS)
@pytest.mark.parametrize("force", [False, True])
def test_default_scope_and_force_semantics_are_unchanged(name, dimension, force):
    argv = cli_tasks._task_argv(name, {"force": force})

    assert argv == ["task", name] + (["--force"] if force else [])
    assert _scope_map(_parse_task(argv), dimension) == {
        dimension: "all" if force else "stale_missing"
    }


@pytest.mark.parametrize("name,dimension", _TASK_DIMENSIONS)
def test_explicit_legacy_scope_still_overrides_force_default(name, dimension):
    argv = cli_tasks._task_argv(
        name, {"force": True, "scopes": {name: "stale_missing"}}
    )

    assert argv == [
        "task", name, "--force", "--scope-dim", f"{dimension}:stale_missing"
    ]
    assert _scope_map(_parse_task(argv), dimension) == {dimension: "stale_missing"}


@pytest.mark.parametrize(
    "name,dimension,other_dimension",
    [("colors", "color", "search"), ("itoi", "search", "color")],
)
def test_other_canonical_dimensions_are_preserved(name, dimension, other_dimension):
    argv = cli_tasks._task_argv(
        name, {"scopes": {name: "all", other_dimension: "stale"}}
    )

    assert argv == [
        "task", name, "--scope-dim", f"{dimension}:all",
        "--scope-dim", f"{other_dimension}:stale",
    ]
    assert _scope_map(_parse_task(argv), dimension) == {
        dimension: "all", other_dimension: "stale"
    }


@pytest.mark.parametrize(
    "name,key",
    [
        ("colors", "itoi"),
        ("itoi", "colors"),
        ("thumbnail", "colors"),
        ("thumbnail", "itoi"),
        ("converge", "colors"),
        ("converge", "itoi"),
        ("update_all", "colors"),
        ("update_all", "itoi"),
    ],
)
def test_legacy_aliases_are_not_accepted_for_other_tasks(name, key):
    import cli

    argv = cli_tasks._task_argv(name, {"scopes": {key: "all"}})

    assert argv == ["task", name, "--scope-dim", f"{key}:all"]
    with pytest.raises(ValueError, match="unknown dimension"):
        cli._task_scope_map(_parse_task(argv))


@pytest.mark.parametrize("name,dimension", _TASK_DIMENSIONS)
def test_unknown_keys_are_not_dropped_alongside_legacy_aliases(name, dimension):
    argv = cli_tasks._task_argv(
        name, {"scopes": {name: "all", "not_a_dimension": "all"}}
    )

    assert argv == [
        "task", name, "--scope-dim", f"{dimension}:all",
        "--scope-dim", "not_a_dimension:all",
    ]
    with pytest.raises(ValueError, match="unknown dimension"):
        _scope_map(_parse_task(argv), dimension)


@pytest.mark.parametrize("name,dimension", _TASK_DIMENSIONS)
def test_legacy_aliases_do_not_bypass_scope_validation(name, dimension):
    argv = cli_tasks._task_argv(name, {"scopes": {name: "invalid_scope"}})

    assert argv == ["task", name, "--scope-dim", f"{dimension}:invalid_scope"]
    with pytest.raises(ValueError, match="bad scope"):
        _scope_map(_parse_task(argv), dimension)


@pytest.mark.parametrize("name,dimension", _TASK_DIMENSIONS)
@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "canonical"])
def test_route_submits_canonical_scopes_to_mock_command_center(
    command_center, name, dimension, legacy
):
    calls, expected = command_center
    key = name if legacy else dimension

    result = asyncio.run(cli_tasks.start_cli_task(
        name, {"force": True, "overwrite": True, "scopes": {key: "all"}}
    ))

    assert result == expected
    assert calls == [(name, [
        "task", name, "--force", "--overwrite",
        "--scope-dim", f"{dimension}:all",
    ])]


@pytest.mark.parametrize(
    "body",
    [
        {"force": True},
        {"force": False},
        {"overwrite": True},
        {"overwrite": False},
        {"scopes": {}},
        {"scopes": {"colors": "all"}},
        {"scopes": {"itoi": "stale_missing"}},
        {"scopes": {"tags_wd": "all"}},
    ],
)
def test_tag_resume_guards_remain_before_submission(command_center, body):
    calls, _ = command_center

    with pytest.raises(ValueError, match="ordinary tag resume"):
        cli_tasks._task_argv("tags", body)
    result = asyncio.run(cli_tasks.start_cli_task("tags", body))

    assert result["status"] == "error"
    assert "ordinary tag resume" in result["message"]
    assert calls == []


def test_plain_tag_resume_still_submits_without_controls(command_center):
    calls, expected = command_center

    assert asyncio.run(cli_tasks.start_cli_task("tags", {})) == expected
    assert calls == [("tags", ["task", "tags"])]


@pytest.mark.parametrize("name,dimension", _TASK_DIMENSIONS)
@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "canonical"])
def test_http_task_runs_real_cli_bridge_with_only_a_fake_processor(monkeypatch, name, dimension, legacy):
    """HTTP -> real command thread -> CLI -> fake processor, with no application/DB import."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from services import cli_command_center
    import services

    states = {}
    captured = []
    processor = types.ModuleType("services.converge_run")

    def start(scopes, *, source_read_mode=None, owner_task_id=None, cancel_event=None):
        captured.append((dict(scopes), source_read_mode, owner_task_id))
        states[owner_task_id] = {"owner_task_id": owner_task_id, "done": 1, "total": 1,
                                 "success": 1, "errors": 0}
        return True

    processor.start = start
    processor.wait_for_owner_stop = lambda task_id: None
    processor.get_owner_state = lambda task_id: states.get(task_id)
    processor.release_owner_state = lambda task_id: states.pop(task_id, None)
    monkeypatch.setitem(sys.modules, "services.converge_run", processor)
    monkeypatch.setattr(services, "converge_run", processor, raising=False)
    for attr in ("_tasks", "_latest_by_key", "_execution_generation_by_key", "_queues"):
        monkeypatch.setattr(cli_command_center, attr, {})
    monkeypatch.setattr(cli_command_center, "_seq", 0)

    app = FastAPI()
    app.include_router(cli_tasks.cli_tasks_router)
    with TestClient(app) as client:
        response = client.post(f"/api/cli/tasks/{name}/start",
                               json={"scopes": {name if legacy else dimension: "stale_missing"}})
        assert response.status_code == 200
        task_id = response.json()["task_id"]
        thread = cli_command_center._tasks[task_id]["_thread"]
        thread.join(timeout=2)
        assert not thread.is_alive()
        status_response = client.get(f"/api/cli/tasks/{name}/status", params={"task_id": task_id})
        result = status_response.json()
    assert result["task_id"] == task_id
    assert result["status"] == "done"
    assert result["return_code"] == 0
    assert result["progress"]["done"] == 1
    assert captured == [({dimension: "stale_missing"},
                         "read-once-fanout" if name == "itoi" else None, task_id)]
