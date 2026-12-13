# PURPOSE: Tests for local gallery process control used by the unified CLI.
# WHEN: Run before/after changing services.local_process_control.
# MAINTAIN: Mock process discovery and taskkill; never stop real processes.
# DO NOT: Call real taskkill or manage non-repository processes.

import pytest


@pytest.fixture
def local_profile_env():
    os = __import__("os")
    previous = os.environ.get("AISMART_PROFILE")
    os.environ["AISMART_PROFILE"] = "local"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("AISMART_PROFILE", None)
        else:
            os.environ["AISMART_PROFILE"] = previous


def test_build_supervisor_env_for_read_once_fanout_disables_extra_source_parallelism():
    from services import local_process_control

    env = local_process_control.build_supervisor_env(
        base_env={"KMP_DUPLICATE_LIB_OK": "TRUE"},
        workers=16,
        avif_effort=2,
        concurrent=True,
        face_subprocess=True,
        source_read_mode="read-once-fanout",
        source_read_workers=1,
    )

    assert env["AISMART_MAX_WORKERS"] == "16"
    assert env["AISMART_THUMB_AVIF_EFFORT"] == "2"
    assert env["AISMART_SOURCE_READ_MODE"] == "read-once-fanout"
    assert env["AISMART_SOURCE_READ_WORKERS"] == "1"
    assert env["AISMART_CONVERGE_CONCURRENT"] == "0"
    assert env["AISMART_FACE_SUBPROCESS"] == "0"
    assert "KMP_DUPLICATE_LIB_OK" not in env


def test_stop_processes_stops_only_selected_pid(monkeypatch):
    from services import local_process_control

    killed = []

    def fake_taskkill(pid):
        killed.append(pid)
        return {"pid": pid, "returncode": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(local_process_control, "_taskkill", fake_taskkill)

    result = local_process_control.stop_processes(pid=1234, supervisor=False)

    assert killed == [1234]
    assert result["stopped"] == [1234]
    assert result["errors"] == []


def test_supervisor_command_uses_services_module_not_legacy_script():
    from services import local_process_control

    cmd = local_process_control.build_supervisor_command(
        repo_dir="E:/小工具/Gallery",
        python_executable="python",
        scope="all",
        dim_specs=["llm:enabled=false"],
        read_order="leaf-folder",
        source_read_mode="read-once-fanout",
        source_read_workers=1,
    )

    assert cmd[:3] == ["python", "-m", "services.local_supervisor"]
    assert "scripts/run_legacy_local_loop.py" not in " ".join(cmd)
    assert "--source-read-mode" in cmd
    assert "read-once-fanout" in cmd


def test_stop_supervisor_filters_requested_profile(monkeypatch):
    from services import local_process_control

    killed = []

    monkeypatch.setattr(local_process_control, "find_local_processes", lambda repo_dir=None, profile=None: {
        "error": None,
        "processes": [
            {"pid": 111, "role": "supervisor", "command_line": "--profile photos_test"},
        ] if profile == "photos_test" else [
            {"pid": 222, "role": "supervisor", "command_line": "--profile local"},
        ],
    })
    monkeypatch.setattr(local_process_control, "_taskkill", lambda pid: killed.append(pid) or {
        "pid": pid,
        "returncode": 0,
        "stdout": "",
        "stderr": "",
    })

    result = local_process_control.stop_processes(supervisor=True, profile="photos_test")

    assert killed == [111]
    assert result["stopped"] == [111]


def test_find_local_processes_filters_requested_profile(monkeypatch):
    from services import local_process_control

    monkeypatch.setattr(local_process_control, "read_supervisor_pid", lambda repo_dir=None, profile=None: {
        "pid": 111,
    } if profile == "photos_test" else None)
    monkeypatch.setattr(local_process_control, "_powershell_processes", lambda: ([
        {
            "ProcessId": 111,
            "ParentProcessId": 0,
            "Name": "python.exe",
            "CommandLine": "python -m services.local_supervisor --profile photos_test",
        },
        {
            "ProcessId": 222,
            "ParentProcessId": 0,
            "Name": "python.exe",
            "CommandLine": "python -m services.local_supervisor --profile local",
        },
    ], None))

    result = local_process_control.find_local_processes(
        repo_dir="E:/Gallery",
        profile="photos_test",
    )

    assert [p["pid"] for p in result["processes"]] == [111]


def test_supervisor_command_forwards_profile():
    from services import local_process_control

    cmd = local_process_control.build_supervisor_command(
        repo_dir="E:/Gallery",
        python_executable="python",
        profile="photos_test",
        scope="all",
        dim_specs=["llm:enabled=false"],
        read_order="leaf-folder",
        source_read_mode="read-once-fanout",
        source_read_workers=1,
    )

    assert cmd[:5] == ["python", "-m", "services.local_supervisor", "--profile", "photos_test"]


def test_local_runner_configures_requested_profile(local_profile_env):
    from services import local_runner

    args = local_runner._parse_args(["--profile", "photos_test", "--dry-run"])
    local_runner._configure(args)

    assert args.profile == "photos_test"
    assert __import__("os").environ["AISMART_PROFILE"] == "photos_test"


def test_local_supervisor_child_args_forward_profile():
    from services import local_supervisor

    args = local_supervisor._parse_args(["--profile", "photos_test", "--scope", "all"])
    child = local_supervisor._child_args(args)

    assert child[:5] == [
        __import__("sys").executable,
        "-m",
        "services.local_runner",
        "--profile",
        "photos_test",
    ]


def test_local_supervisor_forwards_gpu_monitoring_options_without_throughput_stop():
    from services import local_supervisor

    args = local_supervisor._parse_args([
        '--profile', 'f',
        '--target-limit', '8192',
        '--gpu-monitor-ssh', 'user@10.20.0.10',
        '--gpu-window-seconds', '15',
        '--gpu-warmup-items', '64',
        '--measurement-seconds', '300',
        '--max-both-idle-samples', '0',
        '--evidence-jsonl', 'evidence.jsonl',
    ])

    child = local_supervisor._child_args(args)

    assert child[-14:] == [
        '--target-limit', '8192',
        '--gpu-monitor-ssh', 'user@10.20.0.10',
        '--gpu-window-seconds', '15',
        '--gpu-warmup-items', '64',
        '--measurement-seconds', '300',
        '--max-both-idle-samples', '0',
        '--evidence-jsonl', 'evidence.jsonl',
    ]


def test_local_tag_process_cli_rejects_removed_throughput_stop_option():
    import pytest

    from services import local_runner, local_supervisor

    option = ['--minimum-items-per-second', 'tags_wd=13.463741']
    with pytest.raises(SystemExit):
        local_runner._parse_args(option)
    with pytest.raises(SystemExit):
        local_supervisor._parse_args(option)


def test_local_supervisor_retries_recoverable_exits_for_long_runs():
    from services import local_supervisor

    # 正式长跑：needs_judgment(30) 与聚合启动失败(20) 视为可恢复，自动续传重试
    assert local_supervisor._is_terminal_exit_code(30) is False
    assert local_supervisor._is_terminal_exit_code(20) is False
    assert local_supervisor._is_terminal_exit_code(75) is False
    # 仅完成(0)与已有实例在跑(1)为终态
    assert local_supervisor._is_terminal_exit_code(0) is True
    assert local_supervisor._is_terminal_exit_code(1) is True


def test_local_supervisor_auto_retries_needs_judgment_then_completes(monkeypatch, tmp_path):
    from services import local_supervisor

    codes = iter([30, 30, 0])  # 两次 needs_judgment 后第三次完成

    class FakeProc:
        def wait(self):
            return next(codes)

    calls = []

    def fake_popen(cmd, **kwargs):
        calls.append(list(cmd))
        return FakeProc()

    monkeypatch.setattr(local_supervisor.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local_supervisor, "REPO", str(tmp_path))
    rc = local_supervisor.main([
        "--profile", "photos_test", "--max-attempts", "5", "--cooldown", "0",
    ])

    assert rc == 0  # 30 失败自动重试两次后第三次完成，最终 rc=0
    assert len(calls) == 3
    attempt_logs = list(
        (tmp_path / "logs" / "photos_test_local").glob("attempt_*.log")
    )
    assert len(attempt_logs) == 3  # 每个 attempt 独立日志，可查证续传过程


def test_local_supervisor_stops_after_attempt_budget_exhausted(monkeypatch, tmp_path):
    from services import local_supervisor

    class FakeProc:
        def wait(self):
            return 30  # 持续 needs_judgment（真故障场景）

    calls = []

    def fake_popen(cmd, **kwargs):
        calls.append(list(cmd))
        return FakeProc()

    monkeypatch.setattr(local_supervisor.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local_supervisor, "REPO", str(tmp_path))
    rc = local_supervisor.main([
        "--profile", "photos_test", "--max-attempts", "3", "--cooldown", "0",
    ])

    assert rc == 5  # attempts 耗尽返回 5（非终态码，调用方可见"多次尝试后失败"）
    assert len(calls) == 3


def test_local_runner_configures_post_selection_target_limit(
    monkeypatch, local_profile_env,
):
    from services import local_runner

    monkeypatch.delenv('AISMART_TAG_TARGET_LIMIT', raising=False)
    args = local_runner._parse_args([
        '--profile', 'f', '--target-limit', '1280', '--dry-run',
    ])

    local_runner._configure(args)

    assert __import__('os').environ['AISMART_TAG_TARGET_LIMIT'] == '1280'


def test_local_runner_measures_scene_without_changing_tag_target_limit_scope():
    from services import local_runner

    assert local_runner.TAG_DIMENSIONS == {"tags_wd", "tags_ram"}
    assert local_runner.GPU_MEASURED_DIMENSIONS == {
        "tags_wd", "tags_ram", "scene",
    }


def test_local_runner_selects_scene_pipeline_timings_for_scene_progress():
    from services import local_runner

    state = {
        "current_dimension": "scene",
        "tag_pipeline_timings": {"wrong": 1},
        "scene_pipeline_timings": {
            "worker_gpu_ms": 12.5,
            "transport_attempts": 2,
        },
    }

    assert local_runner._numeric_timings(state) == {
        "worker_gpu_ms": 12.5,
        "transport_attempts": 2,
    }


def test_local_runner_builds_physically_separated_scene_snapshot():
    from scripts import scene_pipeline_performance as performance
    from services import local_runner

    snapshot = local_runner._scene_pipeline_snapshot({
        "scene_pipeline_timings": {
            "source_read_ms": 1.0,
            "worker_route_wait_ms": 2.0,
            "worker_http_ms": 3.0,
            "worker_gpu_ms": 4.0,
            "transport_attempts": 2,
            "transport_retries": 1,
            "completed_items": 8,
            "prepare_queue_occupancy": 1,
            "prepare_queue_peak": 3,
        },
    }, observed_monotonic=123.5)

    assert set(snapshot) == {
        "observed_monotonic", "durations_ms", "counts", "queues",
    }
    assert snapshot["observed_monotonic"] == 123.5
    assert set(snapshot["durations_ms"]) == set(performance.DURATION_KEYS)
    assert set(snapshot["counts"]) == set(performance.COUNT_KEYS)
    assert set(snapshot["queues"]) == set(performance.QUEUE_KEYS)
    assert snapshot["durations_ms"]["source_read_ms"] == 1.0
    assert snapshot["durations_ms"]["route_wait_ms"] == 2.0
    assert snapshot["durations_ms"]["http_ms"] == 3.0
    assert snapshot["durations_ms"]["worker_gpu_ms"] == 4.0
    assert snapshot["counts"]["transport_attempts"] == 2
    assert snapshot["counts"]["transport_retries"] == 1
    assert snapshot["queues"]["source_read_occupancy"] == 0
    assert snapshot["queues"]["prepare_occupancy"] == 1
    assert "transport_attempts" not in snapshot["durations_ms"]


def test_local_runner_normalizes_scene_aggregate_snapshot_to_window_units():
    from services import local_runner

    class AggregateService:
        def snapshot(self, *, fresh=False):
            assert fresh is False
            return {
                "enabled": True,
                "pending_generations": 3,
                "oldest_pending_age_seconds": 1.25,
                "sources": {
                    "scene": {
                        "source_generation": 9,
                        "applied_generation": 6,
                        "pending_generations": 3,
                        "oldest_pending_age_seconds": 1.25,
                    },
                },
            }

    assert local_runner._scene_aggregate_snapshot(AggregateService()) == {
        "applied_generation": 6,
        "pending_generations": 3,
        "oldest_pending_age_ms": 1250.0,
        "observed_monotonic": 0.0,
    }


def test_local_runner_fresh_scene_snapshot_uses_scene_source_only():
    from services import local_runner

    class AggregateService:
        def snapshot(self, *, fresh=False):
            assert fresh is False, "fresh Scene window must not read all sources"
            return {
                "enabled": True,
                "sources": {"scene": {"applied_generation": 1}},
            }

        @staticmethod
        def source_snapshot(source):
            assert source == "scene"
            return {
                "enabled": True,
                "observed_monotonic_seconds": 41.9,
                "sources": {
                    "scene": {
                        "applied_generation": 7,
                        "pending_generations": 0,
                        "oldest_pending_age_seconds": 0.0,
                    },
                },
            }

    assert local_runner._scene_aggregate_snapshot(
        AggregateService(), fresh=True,
    ) == {
        "applied_generation": 7,
        "pending_generations": 0,
        "oldest_pending_age_ms": 0.0,
        "observed_monotonic": 41.9,
    }


def test_local_runner_runs_canonical_scene_aggregate_audit_once(
    monkeypatch, tmp_path,
):
    import json
    from types import SimpleNamespace
    from scripts import audit_tag_policy as audit_module
    from services import local_runner

    calls = []
    result = {
        "status": "equivalent",
        "sources": {
            source: {"equivalent": True}
            for source in ("wd", "ram", "scene", "user")
        },
    }

    def fake_audit(database_dir, *, profile, aggregate_database):
        calls.append((database_dir, profile, aggregate_database))
        return result

    class AggregateService:
        def __init__(self):
            self.calls = 0

        def snapshot(self, *, fresh=False):
            assert fresh is True
            self.calls += 1
            return {
                "enabled": True,
                "sources": {
                    source: {
                        "source_generation": 7,
                        "applied_generation": 7,
                        "pending_generations": 0,
                    }
                    for source in ("wd", "ram", "scene", "user")
                },
            }

    monkeypatch.setattr(audit_module, "audit_tag_policy", fake_audit)
    config = SimpleNamespace(
        DATABASE_DIR="X:/database",
        DATABASE_PROFILE="f-ledger",
        TAGS_AGGREGATE_DB_PATH="X:/database/f-tags-all.db",
    )
    evidence = tmp_path / "scene.jsonl"
    aggregate_service = AggregateService()

    assert local_runner._run_scene_aggregate_audit(
        config, aggregate_service, evidence_path=evidence,
    ) is result
    assert aggregate_service.calls == 2
    assert calls == [(
        "X:/database", "f-ledger", "X:/database/f-tags-all.db",
    )]
    event = json.loads(evidence.read_text(encoding="utf-8"))
    assert event == {
        "event": "scene_aggregate_equivalence_audit",
        "dimension": "scene",
        "generation_fence": {
            boundary: {
                source: {
                    "source_generation": 7,
                    "applied_generation": 7,
                    "pending_generations": 0,
                }
                for source in ("wd", "ram", "scene", "user")
            }
            for boundary in ("before", "after")
        },
        "audit": result,
    }


def test_local_runner_stops_scene_gate_when_canonical_audit_fails(monkeypatch):
    from services import local_runner

    calls = []

    def fail_audit(_config, _aggregate_service, *, evidence_path):
        calls.append(evidence_path)
        raise RuntimeError("aggregate mismatch")

    monkeypatch.setattr(local_runner, "_run_scene_aggregate_audit", fail_audit)
    result = local_runner._finalize_scene_gate(
        config=object(),
        aggregate_service=object(),
        windows=[],
        measurement_start_monotonic=0.0,
        measurement_end_monotonic=300.0,
        monitor_snapshot={},
        evidence_path="evidence.jsonl",
    )

    assert calls == ["evidence.jsonl"]
    assert result == {
        "status": "needs_judgment",
        "reason": "scene_aggregate_audit_failed",
        "error_type": "RuntimeError",
        "error": "aggregate mismatch",
    }


def test_local_runner_rejects_generation_drift_during_aggregate_audit(
    monkeypatch,
):
    from types import SimpleNamespace
    from scripts import audit_tag_policy as audit_module
    from services import local_runner

    class AggregateService:
        def __init__(self):
            self.generation = 1

        def snapshot(self, *, fresh=False):
            assert fresh is True
            generation = self.generation
            self.generation += 1
            return {
                "enabled": True,
                "sources": {
                    source: {
                        "source_generation": generation,
                        "applied_generation": generation,
                        "pending_generations": 0,
                    }
                    for source in ("wd", "ram", "scene", "user")
                },
            }

    monkeypatch.setattr(
        audit_module,
        "audit_tag_policy",
        lambda *_args, **_kwargs: {
            "status": "equivalent",
            "sources": {
                source: {"equivalent": True}
                for source in ("wd", "ram", "scene", "user")
            },
        },
    )
    config = SimpleNamespace(
        DATABASE_DIR="X:/database",
        DATABASE_PROFILE="f-ledger",
        TAGS_AGGREGATE_DB_PATH="X:/database/f-tags-all.db",
    )

    with pytest.raises(RuntimeError, match="changed during audit"):
        local_runner._run_scene_aggregate_audit(
            config, AggregateService(), evidence_path=None,
        )


def test_scene_measurement_is_finalized_only_once_after_gate_passes():
    from services import local_runner

    assert local_runner._measurement_ready(
        dimension="scene", gate_passed=set(), measured_samples=300,
        required_samples=300,
    ) is True
    assert local_runner._measurement_ready(
        dimension="scene", gate_passed={"scene"}, measured_samples=600,
        required_samples=300,
    ) is False
    assert local_runner._measurement_ready(
        dimension="tags_wd", gate_passed={"tags_wd"}, measured_samples=300,
        required_samples=300,
    ) is True


def test_scene_gpu_event_enricher_captures_controller_state_at_event_time(
    monkeypatch,
):
    from services import local_runner

    class ConvergeRun:
        @staticmethod
        def get_state():
            return {
                "scene_pipeline_timings": {
                    "completed_items": 8,
                    "source_read_queue_occupancy": 1,
                },
            }

    class AggregateService:
        @staticmethod
        def source_snapshot(source):
            assert source == "scene"
            return {
                "enabled": True,
                "observed_monotonic_seconds": 41.9,
                "sources": {
                    "scene": {
                        "applied_generation": 7,
                        "pending_generations": 0,
                        "oldest_pending_age_seconds": 0.0,
                    },
                },
            }

    monkeypatch.setattr(local_runner.time, "monotonic", lambda: 42.0)
    enrich = local_runner._scene_gpu_event_enricher(
        ConvergeRun, AggregateService(),
    )

    captured = enrich({"event": "gpu_window", "window_index": 1})

    assert captured["scene_pipeline_snapshot"]["observed_monotonic"] == 42.0
    assert captured["scene_pipeline_snapshot"]["counts"]["completed_items"] == 8
    assert captured["scene_aggregate_snapshot"] == {
        "applied_generation": 7,
        "pending_generations": 0,
        "oldest_pending_age_ms": 0.0,
        "observed_monotonic": 41.9,
    }


def test_local_runner_gate_rejects_any_aligned_both_idle_sample():
    from services import local_runner

    result = local_runner._evaluate_tag_gate(
        success=4200,
        start_success=0,
        elapsed_seconds=300.0,
        activity={'aligned_samples': 300, 'both_idle_samples': 1},
        measurement_seconds=300,
        max_both_idle_samples=0,
    )

    assert result['status'] == 'needs_judgment'
    assert result['reason'] == 'gpu_both_idle'


def test_local_runner_gate_records_low_throughput_without_stopping():
    from services import local_runner

    result = local_runner._evaluate_tag_gate(
        success=300,
        start_success=0,
        elapsed_seconds=300.0,
        activity={'aligned_samples': 300, 'both_idle_samples': 0},
        measurement_seconds=300,
        max_both_idle_samples=0,
    )

    assert result['status'] == 'passed'
    assert result['items_per_second'] == 1.0


def test_local_runner_gate_failure_cooperatively_cancels_before_exit():
    from services import local_runner

    calls = []

    class FakeConvergeRun:
        @staticmethod
        def cancel_and_wait(timeout=None):
            calls.append(('cancel_and_wait', timeout))
            return True

    class FakeMonitor:
        def stop(self):
            calls.append(('monitor_stop', None))
            return {'aligned_samples': 15, 'both_idle_samples': 1}

    return_code = local_runner._stop_for_gate_failure(
        FakeConvergeRun,
        FakeMonitor(),
        {'status': 'needs_judgment', 'reason': 'gpu_both_idle'},
        evidence_path=None,
    )

    assert return_code == 30
    assert calls == [('cancel_and_wait', 120), ('monitor_stop', None)]


def test_local_runner_gate_failure_preserves_monitor_stop_error(tmp_path):
    import json
    from services import local_runner

    class FakeConvergeRun:
        @staticmethod
        def cancel_and_wait(timeout=None):
            return True

    class FakeMonitor:
        @staticmethod
        def stop():
            raise RuntimeError("reader thread did not stop")

    evidence = tmp_path / "scene.jsonl"
    return_code = local_runner._stop_for_gate_failure(
        FakeConvergeRun,
        FakeMonitor(),
        {"status": "needs_judgment", "reason": "gpu_both_idle"},
        evidence_path=evidence,
    )

    event = json.loads(evidence.read_text(encoding="utf-8"))
    assert return_code == 30
    assert event["monitor_stop_completed"] is False
    assert event["monitor_stop_error"] == {
        "error_type": "RuntimeError",
        "error": "reader thread did not stop",
    }


def test_local_runner_gate_failure_still_stops_monitor_when_cancel_raises(
    tmp_path,
):
    import json
    from services import local_runner

    calls = []

    class FakeConvergeRun:
        @staticmethod
        def cancel_and_wait(timeout=None):
            calls.append(("cancel", timeout))
            raise RuntimeError("cancel failed")

    class FakeMonitor:
        @staticmethod
        def stop():
            calls.append(("monitor_stop", None))
            return {"accepted_samples": 12}

    evidence = tmp_path / "scene.jsonl"
    return_code = local_runner._stop_for_gate_failure(
        FakeConvergeRun,
        FakeMonitor(),
        {"status": "needs_judgment", "reason": "gpu_monitor_exited"},
        evidence_path=evidence,
    )

    event = json.loads(evidence.read_text(encoding="utf-8"))
    assert return_code == local_runner.NEEDS_JUDGMENT_EXIT
    assert calls == [("cancel", 120), ("monitor_stop", None)]
    assert event["cooperative_stop_completed"] is False
    assert event["cooperative_stop_error"] == {
        "error_type": "RuntimeError",
        "error": "cancel failed",
    }
    assert event["monitor_stop_completed"] is True


def test_local_runner_target_limit_preserves_tag_modes_and_adds_scene_only():
    from services import local_runner

    assert local_runner._target_limit_dimensions_allowed(["tags_wd"]) is True
    assert local_runner._target_limit_dimensions_allowed(["tags_ram"]) is True
    assert local_runner._target_limit_dimensions_allowed(
        ["tags_wd", "tags_ram"]
    ) is True
    assert local_runner._target_limit_dimensions_allowed(["scene"]) is True
    assert local_runner._target_limit_dimensions_allowed(["face"]) is False
    assert local_runner._target_limit_dimensions_allowed(["scene", "tags_wd"]) is False


@pytest.mark.parametrize(
    ("dimensions", "monitor", "window", "measurement", "expected"),
    [
        (["scene"], "worker", 15, 300, True),
        (["scene"], None, 15, 300, False),
        (["scene"], "worker", 10, 300, False),
        (["scene"], "worker", 15, 299, False),
        (["scene", "tags_wd"], "worker", 15, 300, False),
        (["tags_wd"], "worker", 15, 300, False),
    ],
)
def test_local_runner_enables_strict_scene_telemetry_only_for_exact_gate(
    dimensions, monitor, window, measurement, expected,
):
    from services import local_runner

    assert local_runner._scene_performance_telemetry_enabled(
        dimensions=dimensions,
        gpu_monitor_ssh=monitor,
        gpu_window_seconds=window,
        measurement_seconds=measurement,
    ) is expected


def test_scene_finalization_stops_monitor_first_and_uses_frozen_snapshot():
    from services import local_runner

    calls = []
    frozen = {
        "measurement_complete": True,
        "monitor_failed": False,
        "reader_error": None,
    }

    class Monitor:
        @staticmethod
        def stop():
            calls.append("stop")
            return frozen

    def finalize(snapshot):
        calls.append(("finalize", snapshot))
        return {"status": "passed", "reason": "gate_passed"}

    result, failure = local_runner._finalize_scene_after_monitor_stop(
        Monitor(), finalize,
    )

    assert failure is None
    assert result == {"status": "passed", "reason": "gate_passed"}
    assert calls == ["stop", ("finalize", frozen)]


def test_scene_monitor_stop_failure_never_calls_finalizer():
    from services import local_runner

    calls = []

    class Monitor:
        @staticmethod
        def stop():
            calls.append("stop")
            raise RuntimeError("reader thread did not stop")

    result, failure = local_runner._finalize_scene_after_monitor_stop(
        Monitor(), lambda _snapshot: calls.append("finalize"),
    )

    assert result is None
    assert calls == ["stop"]
    assert failure["reason"] == "gpu_monitor_stop_failed"


def test_scene_unexpected_exit_keeps_final_window_raw_but_not_processable():
    from services import local_runner

    final_window = {"event": "gpu_window", "window_index": 20}

    class Monitor:
        @staticmethod
        def unexpected_exit():
            return True

        @staticmethod
        def restart():
            return "GPU activity monitor restart failed: mocked"

        @staticmethod
        def drain_events():
            return [final_window]

    raw, processable, failure = local_runner._read_gpu_event_batch(
        Monitor(), dimension="scene",
    )

    assert raw == [final_window]
    assert processable == []
    assert failure == {
        "status": "needs_judgment",
        "reason": "gpu_monitor_exited",
        "dimension": "scene",
    }


def test_monitor_transient_exit_restarts_and_pipeline_continues():
    from services import local_runner

    window = {"event": "gpu_window", "window_index": 1}
    calls = {"restart": 0, "drain": 0}

    class Monitor:
        @staticmethod
        def unexpected_exit():
            # 第一次检查为 True（监控断连），restart 后恢复为 False
            return calls["restart"] == 0

        @staticmethod
        def restart():
            calls["restart"] += 1
            return None

        @staticmethod
        def drain_events():
            calls["drain"] += 1
            return [window]

    raw, processable, failure = local_runner._read_gpu_event_batch(
        Monitor(), dimension="tags_wd",
    )

    assert calls["restart"] == 1  # 自动重启一次
    assert failure is None  # pipeline 不中断
    assert processable == [window]


def test_local_runner_unexpected_runtime_failure_cleans_every_owned_resource(
    monkeypatch, tmp_path,
):
    import json
    from services import local_runner

    calls = []
    evidence = tmp_path / "runner.jsonl"

    class ConvergeRun:
        @staticmethod
        def cancel_and_wait(timeout=None):
            calls.append(("cancel", timeout))
            return True

    class Monitor:
        @staticmethod
        def stop():
            calls.append(("monitor_stop", None))
            return {"monitor_failed": False}

    class Aggregate:
        @staticmethod
        def stop():
            calls.append(("aggregate_stop", None))
            return None

    def fail_after_start(_argv, resources):
        resources.update({
            "converge_run": ConvergeRun,
            "monitor": Monitor(),
            "aggregate_service": Aggregate(),
            "evidence_path": evidence,
            "runtime_started": True,
        })
        raise RuntimeError("main loop failed")

    monkeypatch.setattr(local_runner, "_run_main", fail_after_start)

    assert local_runner.main([]) == local_runner.NEEDS_JUDGMENT_EXIT
    assert calls == [
        ("cancel", 120),
        ("monitor_stop", None),
        ("aggregate_stop", None),
    ]
    events = [
        json.loads(line)
        for line in evidence.read_text(encoding="utf-8").splitlines()
    ]
    assert events[0]["reason"] == "local_runner_unexpected_failure"
    assert events[0]["error_type"] == "RuntimeError"
    assert events[0]["error"] == "main loop failed"


def test_local_runner_cleanup_preserves_primary_and_all_secondary_failures(
    monkeypatch, tmp_path,
):
    import json
    from services import local_runner

    calls = []

    class ConvergeRun:
        @staticmethod
        def cancel_and_wait(timeout=None):
            calls.append(("cancel", timeout))
            raise RuntimeError("cancel failed")

    class Monitor:
        @staticmethod
        def stop():
            calls.append(("monitor_stop", None))
            raise RuntimeError("monitor failed")

    class Aggregate:
        @staticmethod
        def stop():
            calls.append(("aggregate_stop", None))
            raise RuntimeError("aggregate failed")

    monkeypatch.setattr(
        local_runner,
        "_close_tag_aggregate_resources",
        lambda: (
            calls.append(("aggregate_close", None))
            or (_ for _ in ()).throw(RuntimeError("close failed"))
        ),
    )
    evidence = tmp_path / "cleanup.jsonl"
    event = local_runner._cleanup_owned_resources(
        {
            "converge_run": ConvergeRun,
            "runtime_started": True,
            "monitor": Monitor(),
            "aggregate_service": Aggregate(),
            "evidence_path": evidence,
        },
        {
            "status": "needs_judgment",
            "reason": "first_failure",
            "error": "primary",
        },
    )

    assert calls == [
        ("cancel", 120),
        ("monitor_stop", None),
        ("aggregate_stop", None),
        ("aggregate_close", None),
    ]
    assert event["reason"] == "first_failure"
    assert event["error"] == "primary"
    assert [item["stage"] for item in event["secondary_failures"]] == [
        "controller_cancel",
        "monitor_stop",
        "aggregate_stop",
        "aggregate_close",
    ]
    assert json.loads(evidence.read_text(encoding="utf-8")) == event


def test_supervisor_paths_are_profile_scoped(tmp_path):
    from services import local_process_control

    log_path = local_process_control.default_supervisor_log(tmp_path, profile="photos_test")
    pid_path = local_process_control.supervisor_pid_path(tmp_path, profile="photos_test")

    assert str(tmp_path / "logs" / "photos_test_local") in log_path
    assert pid_path == str(tmp_path / "logs" / "photos_test_local" / "supervisor.pid")
    assert "legacy_local" not in log_path
    assert "legacy_local" not in pid_path


def test_local_supervisor_attempt_log_uses_profile_dir(tmp_path, monkeypatch):
    from services import local_supervisor

    monkeypatch.setattr(local_supervisor, "REPO", str(tmp_path))

    args = local_supervisor._parse_args(["--profile", "photos_test"])

    assert local_supervisor._log_dir(args) == str(tmp_path / "logs" / "photos_test_local")


def test_f_wd_full_resume_cmd_is_pure_cmd_and_fail_closed():
    import subprocess
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts" / "run_f_wd_full_resume.cmd"

    assert script.is_file()
    text = script.read_text(encoding="utf-8").lower()
    assert "powershell" not in text
    assert ".ps1" not in text
    for required in (
        "1785691299.80",
        "--scope all",
        "tags_wd:enabled=true",
        "tags_ram:enabled=false",
        "thumbnail:enabled=false",
        "scene:enabled=false",
        "search:enabled=false",
        "face:enabled=false",
        "llm:enabled=false",
        "--max-attempts 0",
        "--max-both-idle-samples 300",
        "pragma quick_check;",
        "run_p100_dual_workers.sh status",
        "local_port=18788+%%i",
        "remote_port=8788+%%i",
        "manual-controller-scan-",
        'set /p "tag_check="<"!tag_check_log!"',
        'set /p "sig_check="<"!sig_check_log!"',
        'set /p "checkpoint="<"!checkpoint_log!"',
    ):
        assert required in text
    assert "--minimum-items-per-second" not in text
    broken_command_captures = [
        line
        for line in text.splitlines()
        if line.lstrip().startswith("for /f")
        and any(executable in line for executable in ("%wmic%", "%sqlite%", "%python%"))
    ]
    assert broken_command_captures == []

    result = subprocess.run(
        ["cmd.exe", "/d", "/c", str(script), "--help"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "run_f_wd_full_resume.cmd" in result.stdout
