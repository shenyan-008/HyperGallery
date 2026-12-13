"""Behavior coverage for the caption FIFO queue in the CLI command center.

批量描述任务运行中再次提交 → 入队（queued）；当前批结束自动接续；
取消最新任务连带清空队列；单个排队项可独立取消；其他 key 维持 already_running。
"""
import threading
import time

import pytest


def _reset_center():
    from services import cli_command_center as cc

    with cc._lock:
        cc._tasks.clear()
        cc._latest_by_key.clear()
        cc._execution_generation_by_key.clear()
        cc._queues.clear()
        cc._seq = 0
    return cc


class _FakeGenerator:
    def __init__(self):
        self.running = False
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


@pytest.fixture
def center(monkeypatch):
    cc = _reset_center()
    import cli
    import services.llm_description as ld

    generator = _FakeGenerator()
    monkeypatch.setattr(ld, "get_batch_generator", lambda: generator)

    from collections import defaultdict
    gates = defaultdict(threading.Event)
    calls = []
    calls_lock = threading.Lock()

    def fake_main(argv, task_id=None, cancel_event=None):
        parts = [str(part) for part in argv]
        with calls_lock:
            calls.append(parts)
        marker = "default"
        if "--file-ids" in parts:
            marker = parts[parts.index("--file-ids") + 1]
        elif "--source" in parts:
            marker = "source=" + parts[parts.index("--source") + 1]
        gate = gates[marker]
        gate.wait(timeout=5.0)
        return 0

    monkeypatch.setattr(cli, "main", fake_main)
    try:
        yield cc, gates, calls, generator
    finally:
        for gate in list(gates.values()):
            gate.set()
        with cc._lock:
            queued = [t for t in cc._tasks.values() if t.get("queued")]
        for item in queued:
            cc.cancel_task(item['key'], item['task_id'], item['execution_generation'])
        for item in list(cc._tasks.values()):
            if item.get('_thread'):
                item['_thread'].join(6)
        _reset_center()


def _wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _submitted(calls, marker):
    return any(
        "--file-ids" in call and call[call.index("--file-ids") + 1] == marker
        for call in calls
    )


def _submitted_source(calls, marker):
    return any(
        "--source" in call and call[call.index("--source") + 1] == marker
        for call in calls
    )


def test_second_caption_queues_and_autostarts(center):
    cc, gates, calls, _ = center
    first = cc.start_task("caption", ["task", "caption", "--file-ids", "1,2"])
    assert first["status"] == "started"

    second = cc.start_task("caption", ["task", "caption", "--file-ids", "3,4"])
    assert second["status"] == "queued"
    assert second["position"] == 1

    snap = cc.snapshot(key="caption")
    assert snap["running"] is True
    assert snap["queue_length"] == 1
    assert snap["queued_tasks"][0]["task_id"] == second["task_id"]

    gates["1,2"].set()
    assert _wait_until(lambda: cc.get_task("caption", second["task_id"])["status"] == "running")
    gates["3,4"].set()
    assert _wait_until(lambda: cc.get_task("caption", second["task_id"])["status"] == "done")
    assert _submitted(calls, "1,2")
    assert _submitted(calls, "3,4")


def test_cancel_observed_batch_ids_preserves_queue_stop_without_global_cancel(center):
    cc, gates, calls, generator = center
    first = cc.start_task("caption", ["task", "caption", "--file-ids", "1,2"])
    second = cc.start_task("caption", ["task", "caption", "--file-ids", "3,4"])
    third = cc.start_task("caption", ["task", "caption", "--file-ids", "5,6"])
    assert third["position"] == 2

    assert _wait_until(lambda: _submitted(calls, "1,2"))
    observed = cc.snapshot(key="caption")
    for item in observed["queued_tasks"]:
        assert cc.cancel_task(item["key"], item["task_id"], item["execution_generation"])["cancel_confirmed"]
    ack = cc.cancel_task("caption", first["task_id"], first["execution_generation"])
    assert ack["status"] == "cancelling" and not ack["cancel_confirmed"]
    assert cc.snapshot(key="caption")["queue_length"] == 0
    assert cc.get_task("caption", second["task_id"])["status"] == "cancelled"
    assert cc.get_task("caption", third["task_id"])["status"] == "cancelled"
    assert generator.cancelled is False

    gates["1,2"].set()
    assert _wait_until(lambda: cc.get_task("caption", first["task_id"])["status"] == "done")
    assert not _submitted(calls, "3,4")
    assert not _submitted(calls, "5,6")


def test_cancel_single_queued_entry_keeps_rest(center):
    cc, gates, calls, _ = center
    first = cc.start_task("caption", ["task", "caption", "--file-ids", "1,2"])
    second = cc.start_task("caption", ["task", "caption", "--file-ids", "3,4"])
    third = cc.start_task("caption", ["task", "caption", "--file-ids", "5,6"])

    cancelled = cc.cancel_task("caption", second["task_id"], second["execution_generation"])
    assert cancelled["status"] == "cancelled"
    assert cc.snapshot(key="caption")["queue_length"] == 1

    gates["1,2"].set()
    assert _wait_until(lambda: cc.get_task("caption", third["task_id"])["status"] == "running")
    gates["5,6"].set()
    assert _wait_until(lambda: cc.get_task("caption", third["task_id"])["status"] == "done")
    assert not _submitted(calls, "3,4")


def test_queued_cancel_with_wrong_generation_is_stale(center):
    cc, gates, _, _ = center
    cc.start_task("caption", ["task", "caption", "--file-ids", "1,2"])
    second = cc.start_task("caption", ["task", "caption", "--file-ids", "3,4"])

    result = cc.cancel_task("caption", second["task_id"], second["execution_generation"] + 7)
    assert result["status"] == "stale_generation"
    assert cc.get_task("caption", second["task_id"])["status"] == "queued"
    gates["1,2"].set()
    assert _wait_until(lambda: cc.get_task("caption", second["task_id"])["status"] == "running")
    gates["3,4"].set()


def test_non_queue_key_still_reports_already_running(center):
    cc, gates, _, _ = center
    first = cc.start_task("thumbnail", ["task", "thumbnail"])
    assert first["status"] == "started"

    second = cc.start_task("thumbnail", ["task", "thumbnail"])
    assert second["status"] == "already_running"
    assert second["task_id"] == first["task_id"]

    gates["default"].set()
    assert _wait_until(lambda: cc.get_task("thumbnail", first["task_id"])["status"] == "done")


def test_tag_stats_sources_coalesce_into_one_follow_up(center):
    cc, gates, calls, _ = center
    first = cc.start_task("tag-stats", ["task", "tag-stats", "--source", "wd"])
    assert first["status"] == "started"
    assert _wait_until(lambda: _submitted_source(calls, "wd"))

    second = cc.start_task("tag-stats", ["task", "tag-stats", "--source", "ram"])
    assert second["status"] == "queued"
    third = cc.start_task("tag-stats", ["task", "tag-stats", "--source", "scene"])
    assert third["status"] == "queued"
    assert third["coalesced"] is True
    assert third["task_id"] == second["task_id"]
    queued = cc.get_task("tag-stats", second["task_id"])
    assert queued["argv"] == [
        "task", "tag-stats", "--source", "ram,scene",
    ]

    gates["source=wd"].set()
    assert _wait_until(lambda: _submitted_source(calls, "ram,scene"))
    gates["source=ram,scene"].set()
    assert _wait_until(lambda: cc.get_task("tag-stats", second["task_id"])["status"] == "done")
