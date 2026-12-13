# PURPOSE: Unit & API tests for services/auto_update.py customizable scheduled auto-update runner.
# WHEN: Run whenever modifying services/auto_update.py or /api/update/auto-* routes.
# MAINTAIN: Use tmp_path isolated config files and mocked cli_command_center; never touch production DBs.
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest


def test_auto_update_config_defaults_validation_and_persistence(tmp_path, monkeypatch):
    import config
    from services import auto_update as au

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "testprof")

    cfg = au.load_config()
    assert cfg["enabled"] is False
    assert cfg["steps"] == ["scan", "integrity", "thumbnail"]
    assert cfg["mode"] == "interval"
    assert cfg["interval_minutes"] == 60
    assert cfg["skip_if_no_changes"] is True

    # Out-of-order steps get normalized into canonical dependency order
    saved = au.save_config({
        "enabled": True,
        "mode": "daily",
        "daily_time": "3:05",
        "steps": ["thumbnail", "scan", "integrity"],
        "skip_if_no_changes": True,
    })
    assert saved["steps"] == ["scan", "integrity", "thumbnail"]
    assert saved["daily_time"] == "03:05"
    assert au.load_config() == saved

    # Invalid inputs rejected
    with pytest.raises(ValueError):
        au.normalize_config({"mode": "weekly"})
    with pytest.raises(ValueError):
        au.normalize_config({"interval_minutes": 1})
    with pytest.raises(ValueError):
        au.normalize_config({"daily_time": "25:99"})
    with pytest.raises(ValueError):
        au.normalize_config({"steps": ["scan", "bogus_step"]})


def test_compute_next_run_timestamp_interval_and_daily():
    from services import auto_update as au

    base = datetime(2026, 12, 11, 10, 0, 0).timestamp()
    assert au.compute_next_run_timestamp({"enabled": False, "steps": ["scan"]}, now_ts=base) is None
    assert au.compute_next_run_timestamp({"enabled": True, "steps": []}, now_ts=base) is None

    next_int = au.compute_next_run_timestamp(
        {"enabled": True, "mode": "interval", "interval_minutes": 30, "steps": ["scan"]},
        now_ts=base,
    )
    assert next_int == base + 1800

    next_today = au.compute_next_run_timestamp(
        {"enabled": True, "mode": "daily", "daily_time": "14:30", "steps": ["scan"]},
        now_ts=base,
    )
    assert datetime.fromtimestamp(next_today) == datetime(2026, 12, 11, 14, 30, 0)

    next_tomorrow = au.compute_next_run_timestamp(
        {"enabled": True, "mode": "daily", "daily_time": "03:00", "steps": ["scan"]},
        now_ts=base,
    )
    assert datetime.fromtimestamp(next_tomorrow) == datetime(2026, 12, 12, 3, 0, 0)


def test_scheduler_runs_only_selected_steps_and_respects_skip_no_changes_and_busy(tmp_path, monkeypatch):
    import config
    from services import auto_update as au
    from services import cli_command_center as ccc

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "testprof")

    started = []
    scan_added = {"n": 2}
    busy_state = {"busy": False}

    monkeypatch.setattr(ccc, "has_running_tasks", lambda: busy_state["busy"])

    def fake_start(key, argv):
        started.append((key, list(argv)))
        return {"status": "started", "task_id": f"tid-{key}"}

    def fake_get(key, task_id):
        if key == "scan":
            # Exact shape emitted by cli.py cmd_scan -> report_progress()
            return {"running": False, "status": "done", "progress": {"new": scan_added["n"], "changed": 0, "deleted": 0}}
        return {"running": False, "status": "done", "progress": {"done": 2}}

    monkeypatch.setattr(ccc, "start_task", fake_start)
    monkeypatch.setattr(ccc, "get_task", fake_get)

    sched = au.AutoUpdateScheduler()

    # 1. With added=2 -> runs ONLY scan -> integrity -> thumbnail (never tags/itoi/face!)
    sched._run_once(
        {"steps": ["scan", "integrity", "thumbnail"], "skip_if_no_changes": True},
        False,
    )
    assert [k for k, _argv in started] == ["scan", "integrity", "thumbnail"]
    st = sched.get_state()["status"]
    assert st["last_status"] == "ok"
    assert st["completed_steps"] == ["scan", "integrity", "thumbnail"]

    # 2. With added=0 and skip_if_no_changes=True -> stops immediately after scan
    started.clear()
    scan_added["n"] = 0
    sched._run_once(
        {"steps": ["scan", "integrity", "thumbnail"], "skip_if_no_changes": True},
        False,
    )
    assert [k for k, _argv in started] == ["scan"]
    assert sched.get_state()["status"]["last_status"] == "skipped_no_changes"

    # 3. When manual task is running -> skips entire tick cleanly
    started.clear()
    busy_state["busy"] = True
    sched._run_once(
        {"steps": ["scan", "integrity", "thumbnail"], "skip_if_no_changes": True},
        False,
    )
    assert started == []
    assert sched.get_state()["status"]["last_status"] == "skipped_busy"


def test_auto_update_rest_api_roundtrip(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import config
    from services import auto_update as au
    from routes.update import update_router

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "apiprof")
    monkeypatch.setattr(au, "_scheduler_instance", au.AutoUpdateScheduler())

    app = FastAPI()
    app.include_router(update_router)
    client = TestClient(app)

    r1 = client.get("/api/update/auto-config")
    assert r1.status_code == 200
    assert r1.json()["config"]["steps"] == ["scan", "integrity", "thumbnail"]

    r2 = client.put(
        "/api/update/auto-config",
        json={
            "enabled": True,
            "mode": "interval",
            "interval_minutes": 15,
            "steps": ["scan", "integrity", "thumbnail"],
            "skip_if_no_changes": True,
        },
    )
    assert r2.status_code == 200
    body = r2.json()
    assert body["config"]["enabled"] is True
    assert body["config"]["interval_minutes"] == 15
    assert body["status"]["next_run_at"] is not None

    r3 = client.put("/api/update/auto-config", json={"steps": ["invalid_step"]})
    assert r3.status_code == 400
