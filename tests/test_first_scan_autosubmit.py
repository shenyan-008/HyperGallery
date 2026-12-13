# PURPOSE: Lock the empty-library auto-scan submission at serve startup.
# WHEN: services/initializer.submit_first_scan_if_empty or app.py lifespan wiring changes.
# MAINTAIN: Pure wiring tests via monkeypatch; no real profile data, no subprocess, no server.
# DO NOT: Let these tests submit real CLI tasks or touch real profile databases.

import services.initializer as initializer


def test_submit_first_scan_skipped_when_library_populated(monkeypatch):
    """非空库绝不自动扫描。"""
    monkeypatch.setattr(initializer, "needs_initial_scan", lambda: False)
    submitted = []

    import services.cli_command_center as ccc

    def _fake_start(key, argv):
        submitted.append((key, argv))
        return {"status": "started"}

    monkeypatch.setattr(ccc, "start_task", _fake_start)

    assert initializer.submit_first_scan_if_empty() == "skipped"
    assert submitted == []


def test_submit_first_scan_uses_cli_task_pipeline_when_empty(monkeypatch):
    """空库 → 经 command center 提交与网页扫描按钮完全相同的 scan 任务。"""
    monkeypatch.setattr(initializer, "needs_initial_scan", lambda: True)
    submitted = []

    import services.cli_command_center as ccc

    def _fake_start(key, argv):
        submitted.append((key, argv))
        return {"status": "started"}

    monkeypatch.setattr(ccc, "start_task", _fake_start)

    assert initializer.submit_first_scan_if_empty() == "started"
    assert submitted == [("scan", ["task", "scan"])]


def test_submit_first_scan_tolerates_already_running(monkeypatch):
    """扫描任务已在跑时（如用户手点过）不重复提交、不报错。"""
    monkeypatch.setattr(initializer, "needs_initial_scan", lambda: True)

    import services.cli_command_center as ccc

    monkeypatch.setattr(ccc, "start_task", lambda key, argv: {"status": "already_running"})

    assert initializer.submit_first_scan_if_empty() == "already_running"
