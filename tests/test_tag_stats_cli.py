# PURPOSE: Lock the explicit tag-stats CLI and post-tag scheduling contract.
# WHEN: CLI task mapping, command-center scheduling, or tag completion hooks change.
# MAINTAIN: All tests use monkeypatches; no real task or database is started.

from __future__ import annotations

import argparse


def test_parser_exposes_explicit_tag_stats_task():
    import cli

    args = cli.build_parser().parse_args([
        "--profile", "f", "task", "tag-stats", "--source", "wd,ram", "--force",
    ])
    assert args.task_name == "tag-stats"
    assert args.source == "wd,ram"
    assert args.force is True


def test_tag_stats_task_calls_in_place_builder(monkeypatch):
    import cli
    from services import tag_stats

    captured = {}
    monkeypatch.setattr(cli, "_apply_profile", lambda _profile: None)
    monkeypatch.setattr(
        tag_stats, "build_tag_stats",
        lambda **kwargs: captured.update(kwargs) or {
            "state": "ready", "published": True,
            "sources": {"wd": {"state": "ready", "row_count": 2, "skipped": False}},
        },
    )
    result = cli.cmd_task(argparse.Namespace(
        profile="f", task_name="tag-stats", source="wd", force=True,
        overwrite=False, scope_dim=[], cancel_event=None,
    ))
    assert result == 0
    assert captured == {"source": "wd", "force": True, "cancel_event": None}


def test_successful_tag_task_schedules_only_changed_sources(monkeypatch):
    import cli
    from services import converge_run

    scheduled = []
    monkeypatch.setattr(cli, "_apply_profile", lambda _profile: None)
    monkeypatch.setattr(converge_run, "start", lambda scopes, **kwargs: True)
    monkeypatch.setattr(cli, "_wait_convergence", lambda _task_id=None: 0)
    monkeypatch.setattr(
        cli, "_schedule_tag_stats_for_dimensions",
        lambda dimensions, **kwargs: scheduled.append((tuple(dimensions), kwargs)),
    )
    result = cli.cmd_task(argparse.Namespace(
        profile="photos_test", task_name="tags", source="all", force=False,
        overwrite=False, scope_dim=[], task_id=None, cancel_event=None,
        max_attempts=1, cooldown=0,
    ))
    assert result == 0
    assert scheduled == [( ("tags_wd", "tags_ram"), {"wait": True})]


def test_dimension_mapping_deduplicates_sources():
    import cli

    assert cli._tag_stats_sources_for_dimensions(
        ["tags_wd", "scene", "tags_ram", "scene", "thumbnail"]
    ) == ("wd", "scene", "ram")


def test_http_task_builder_forwards_tag_stats_source():
    from routes.cli_tasks import _task_argv

    assert _task_argv("tag-stats", {"source": "wd,ram"}) == [
        "task", "tag-stats", "--source", "wd,ram"
    ]


def test_user_tag_create_and_rename_schedule_after_commit():
    import inspect
    import routes.tags as tag_routes

    assert "_schedule_tag_stats_after_commit('user')" in inspect.getsource(
        tag_routes.create_tag
    )
    assert "_schedule_tag_stats_after_commit(source)" in inspect.getsource(
        tag_routes.rename_tag
    )


def test_standalone_post_tag_schedule_builds_before_return(monkeypatch):
    from services import tag_stats_inplace

    calls = []
    monkeypatch.setattr(
        tag_stats_inplace, "build_tag_stats",
        lambda **kwargs: calls.append(kwargs) or {
            "state": "ready", "published": True, "sources": {},
        },
    )
    monkeypatch.setattr(
        tag_stats_inplace, "_normalize_sources", lambda value: tuple(value),
    )
    result = tag_stats_inplace.schedule_after_tag_change(["wd"], wait=True)
    assert result["published"] is True
    assert calls == [{"source": ("wd",)}]
