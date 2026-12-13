# PURPOSE: Verify immutable numeric evidence for a fail-closed formal Scene bubble.
# WHEN: Change formal Scene failure capture, GPU windows, or diagnostic snapshots.
# MAINTAIN: Use deterministic fakes and assert the exact persisted failure contract.
# DO NOT: Contact Workers, inspect media, or touch profile databases.

import json
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ("role", "builder_raises", "expected_error"),
    [
        ("candidate", False, "contains a GPU bubble"),
        ("candidate", True, "outside its monotonic window"),
        ("baseline", False, "formal GPU sample was rejected"),
    ],
    ids=(
        "candidate-completed-bubble-window",
        "candidate-pending-invalid-window",
        "baseline-continues-after-bubble-window",
    ),
)
def test_formal_scene_failure_persists_completed_or_pending_numeric_window(
    tmp_path,
    monkeypatch,
    role,
    builder_raises,
    expected_error,
):
    from scripts import p100_gpu_activity_monitor
    from scripts import run_scene_performance_campaign as runner
    from scripts import scene_pipeline_performance
    from scripts.scene_scratch_authorization import (
        build_scene_formal_execution_config,
    )
    from services import converge_run, processing_settings, signatures

    start_snapshot = {
        "observed_monotonic": 1000.0,
        "durations_ms": {},
        "counts": {},
        "queues": {},
    }
    end_snapshot = {
        "observed_monotonic": 1015.0,
        "durations_ms": {},
        "counts": {},
        "queues": {},
    }
    aggregate_snapshot = {
        "applied_generation": 1,
        "pending_generations": 0,
        "oldest_pending_age_ms": 0.0,
        "observed_monotonic": 1015.0,
    }
    captured_window = {
        "window_id": 1,
        "items_per_second": 25.0,
        "durations_ms": {"prepare_wait_ms": 250.0},
        "queues": {"prepare_occupancy": 0},
        "aggregate": aggregate_snapshot,
        "gpu": {
            "both_idle_samples": 1,
            "samples": [{"sample_index": 7}],
        },
    }

    class Monitor:
        def __init__(self, *_args, **_kwargs):
            self.calls = 0

        @staticmethod
        def start():
            return None

        def drain_events(self):
            self.calls += 1
            if self.calls == 1:
                return [{
                    "event": "gpu_measurement_started",
                    "measurement_start_monotonic": 1000.0,
                    "scene_pipeline_snapshot": start_snapshot,
                }]
            if self.calls == 2:
                return [{
                    "event": "gpu_window",
                    "window_index": 1,
                    "aligned_samples": 15,
                    "both_idle_samples": 1,
                    "samples": [{"sample_index": 7}],
                    "scene_pipeline_snapshot": end_snapshot,
                    "scene_aggregate_snapshot": aggregate_snapshot,
                }]
            if self.calls == 3 and role == "baseline":
                return [{"event": "gpu_sample_rejected"}]
            return []

        @staticmethod
        def snapshot():
            return {
                "accepted_samples": 15,
                "both_idle_samples": 1,
                "measurement_complete": False,
            }

        @staticmethod
        def unexpected_exit():
            return False

        @staticmethod
        def stop(timeout=None):
            assert timeout is not None
            return {
                "accepted_samples": 15,
                "both_idle_samples": 1,
                "measurement_complete": False,
                "reader_error": None,
                "consumer_error": None,
            }

    class Worker:
        ident = 1

        def __init__(self, *, target, name, daemon=False):
            self.alive = False
            assert daemon is True

        def start(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            assert timeout is not None
            self.alive = False

    class Gate:
        @staticmethod
        def stop():
            return None

        @staticmethod
        def stop_and_wait(timeout):
            assert timeout is not None
            return True

    class Recorder:
        phase = None

        def begin_phase(self, phase):
            self.phase = phase

        def snapshot(self):
            return {
                "phase": self.phase,
                "committed_file_ids": (),
                "phase_file_ids": {
                    "warmup": (),
                    "measurement": (),
                    "drain": (),
                },
            }

    resources = {
        "source_read_workers": 2,
        "source_prefetch_files": 2,
        "source_prefetch_mb": 2,
        "remote_queue_depth": 2,
        "scene_batch_size": 1,
        "worker_max_concurrent": 1,
    }
    authorization = SimpleNamespace(
        role=role,
        campaign=SimpleNamespace(document={"gpu_warmup_items": 1}),
        runtime={
            "monitor_ssh_target": "unused",
            "execution_config": build_scene_formal_execution_config(
                worker_endpoints=(
                    "http://127.0.0.1:18788",
                    "http://127.0.0.1:18789",
                ),
                effective_resources=resources,
            ),
        },
    )
    state = {
        "success": 0,
        "errors": 0,
        "fatal_error": None,
        "scene_pipeline_timings": {},
    }

    def scene_runner(file_ids, _universe, current_state, **_kwargs):
        current_state["success"] += len(file_ids)

    monkeypatch.setattr(p100_gpu_activity_monitor, "DmonStreamMonitor", Monitor)
    monkeypatch.setattr(runner.threading, "Thread", Worker)
    monkeypatch.setattr(
        converge_run, "create_scene_scheduling_gate", lambda: Gate()
    )
    monkeypatch.setattr(signatures, "scene_signature", lambda: "scene-signature")
    monkeypatch.setattr(
        processing_settings,
        "set_runtime_dimension_input_sources",
        lambda _value: object(),
    )
    monkeypatch.setattr(
        processing_settings,
        "reset_runtime_dimension_input_sources",
        lambda _token: None,
    )
    def build_window(**_kwargs):
        if builder_raises:
            raise ValueError("GPU sample falls outside its monotonic window")
        return captured_window

    monkeypatch.setattr(
        scene_pipeline_performance,
        "build_scene_pipeline_window",
        build_window,
    )
    monkeypatch.setattr(
        runner,
        "_pipeline_snapshot",
        lambda _state, *, observed_monotonic: {
            "observed_monotonic": observed_monotonic,
            "completed_items": 1,
        },
    )
    monkeypatch.setattr(
        runner,
        "_aggregate_snapshot",
        lambda _service, *, fresh: {
            "applied_generation": 1,
            "fresh": fresh,
        },
    )

    with pytest.raises((RuntimeError, ValueError), match=expected_error):
        runner._run_formal_phases(
            (1, 2),
            {1: (), 2: ()},
            state,
            scene_runner,
            {
                "scene_input_source": processing_settings.INPUT_ORIGINAL,
                "scene_performance_telemetry": True,
            },
            Recorder(),
            authorization=authorization,
            scratch_runtime=SimpleNamespace(
                aggregate_service=object(),
                run_root=str(tmp_path),
            ),
        )

    document = json.loads(
        (tmp_path / "needs-judgment.json").read_text(encoding="ascii")
    )
    assert document["schema"] == "scene_campaign_needs_judgment.v2"
    assert document["diagnostics"]["failure_phase"] == "measurement"
    if builder_raises:
        assert document["diagnostics"]["windows"] == []
        assert document["diagnostics"]["pending_gpu_window"] == {
            "event": "gpu_window",
            "window_index": 1,
            "aligned_samples": 15,
            "both_idle_samples": 1,
            "samples": [{"sample_index": 7}],
        }
    else:
        assert document["diagnostics"]["windows"] == [captured_window]
        assert "pending_gpu_window" not in document["diagnostics"]
    assert document["diagnostics"]["monitor_snapshot"][
        "both_idle_samples"
    ] == 1
    assert document["diagnostics"]["pipeline_snapshot"][
        "completed_items"
    ] == 1
    assert document["diagnostics"]["aggregate_snapshot"] == {
        "applied_generation": 1,
        "fresh": True,
    }
