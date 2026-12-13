# PURPOSE: Define strict local contracts for Scene telemetry windows and fixed dual-P100 measurements.
# WHEN: Change Scene timing categories, aggregate lag evidence, or paired GPU measurement validation.
# MAINTAIN: Use numeric synthetic telemetry only and keep the 300-pair/20-window gate fail closed.
# DO NOT: Contact P100, inspect media, write databases, or weaken the fixed measurement contract.
from __future__ import annotations

import copy

import pytest


DURATION_KEYS = (
    "source_read_ms",
    "source_read_wait_ms",
    "prepare_ms",
    "prepare_wait_ms",
    "inference_ms",
    "inference_wait_ms",
    "persistence_ms",
    "persistence_wait_ms",
    "worker_semaphore_wait_ms",
    "worker_decode_ms",
    "worker_preprocess_ms",
    "worker_gpu_lock_wait_ms",
    "worker_gpu_ms",
    "worker_format_ms",
    "worker_total_ms",
    "http_ms",
    "route_wait_ms",
    "source_store_commit_ms",
    "signature_checkpoint_ms",
)

COUNT_KEYS = (
    "completed_items",
    "errors",
    "retries",
    "oom_errors",
    "persistence_failures",
    "transport_attempts",
    "transport_retries",
    "telemetry_failures",
    "prepare_batches",
    "prepare_items",
    "inference_batches",
    "inference_items",
    "persistence_batches",
    "persistence_items",
    "worker_timing_batches",
    "scene_rows",
    "source_store_items",
    "signature_items",
    "checkpoint_items",
)

QUEUE_KEYS = (
    "source_read_occupancy",
    "prepare_occupancy",
    "inference_occupancy",
    "persistence_occupancy",
)


def _snapshot(multiplier=0):
    return {
        "observed_monotonic": 1000.0 + 15.0 * multiplier,
        "durations_ms": {
            key: float((index + 1) * multiplier)
            for index, key in enumerate(DURATION_KEYS)
        },
        "counts": {
            **{key: 0 for key in COUNT_KEYS},
            "completed_items": 150 * multiplier,
            "transport_attempts": 10 * multiplier,
            "scene_rows": 3750 * multiplier,
            "source_store_items": 150 * multiplier,
            "signature_items": 150 * multiplier,
            "checkpoint_items": 150 * multiplier,
        },
        "queues": {key: multiplier for key in QUEUE_KEYS},
    }


def _gpu_window(window_index, start):
    samples = []
    for offset in range(15):
        sample_index = (window_index - 1) * 15 + offset + 1
        observed = start + offset + 0.5
        interval_end = observed + 0.1
        samples.append({
            "sample_index": sample_index,
            "accepted": True,
            "pairing_skew_ms": 100.0,
            "interval_start_monotonic": interval_end - 1.0,
            "interval_end_monotonic": interval_end,
            "gpus": {
                "0": {
                    "sm_percent": 50,
                    "framebuffer_mb": 2000,
                    "observed_monotonic": observed,
                },
                "1": {
                    "sm_percent": 60,
                    "framebuffer_mb": 2100,
                    "observed_monotonic": observed + 0.1,
                },
            },
        })
    return {
        "event": "gpu_window",
        "window_index": window_index,
        "aligned_samples": 15,
        "both_idle_samples": 0,
        "samples": samples,
    }


def _synchronize_interval_evidence(samples):
    previous_end = None
    for sample in samples:
        interval_end = max(
            gpu["observed_monotonic"] for gpu in sample["gpus"].values()
        )
        sample["interval_start_monotonic"] = (
            interval_end - 1.0 if previous_end is None else previous_end
        )
        sample["interval_end_monotonic"] = interval_end
        previous_end = interval_end


def _add_fixed_rate_timing(gpu_window):
    for sample in gpu_window["samples"]:
        captured = sample["interval_end_monotonic"]
        scheduled = captured - 0.1
        sample["fixed_rate"] = {
            "schema": "p100_fixed_rate_timing.v1",
            "sequence": sample["sample_index"],
            "scheduled_monotonic": scheduled,
            "captured_monotonic": captured,
            "receipt_monotonic": captured + 0.05,
            "capture_lateness_ms": 100.0,
            "receipt_drift_ms": 150.0,
            "remote_scheduled_monotonic": scheduled - 900.0,
            "remote_captured_monotonic": captured - 900.0,
            "gpu_uuids": {"0": "GPU-fixed-zero", "1": "GPU-fixed-one"},
        }
    return gpu_window


def _aggregate(generation):
    return {
        "applied_generation": generation,
        "pending_generations": 0,
        "oldest_pending_age_ms": 0.0,
        "observed_monotonic": 1000.0 + 15.0 * generation,
    }


def _window(index, completed_items=150):
    from scripts.scene_pipeline_performance import build_scene_pipeline_window

    before = _snapshot(index - 1)
    after = _snapshot(index)
    after["counts"]["completed_items"] = (
        before["counts"]["completed_items"] + completed_items
    )
    after["counts"]["scene_rows"] = (
        before["counts"]["scene_rows"] + completed_items * 25
    )
    for key in ("source_store_items", "signature_items", "checkpoint_items"):
        after["counts"][key] = before["counts"][key] + completed_items
    start = 1000.0 + (index - 1) * 15.0
    return build_scene_pipeline_window(
        window_id=index,
        start_monotonic=start,
        end_monotonic=start + 15.0,
        before=before,
        after=after,
        aggregate=_aggregate(index),
        gpu_window=_gpu_window(index, start),
    )


def _monitor_snapshot():
    return {
        "measurement_start_monotonic": 1000.0,
        "measurement_end_monotonic": 1299.6,
        "aligned_samples": 300,
        "accepted_samples": 300,
        "rejected_samples": 0,
        "partial_window_samples": 0,
        "monitor_failed": False,
        "shutdown_samples": 0,
        "missing_samples": 0,
        "measurement_complete": True,
    }


def _aggregate_audit():
    return {
        "status": "equivalent",
        "sources": {
            source: {"equivalent": True}
            for source in ("wd", "ram", "scene", "user")
        },
    }


def test_scene_window_builder_physically_separates_durations_counts_and_queues():
    from scripts.scene_pipeline_performance import (
        build_scene_pipeline_window,
        validate_scene_pipeline_window,
    )

    before = _snapshot(1)
    after = _snapshot(2)
    window = build_scene_pipeline_window(
        window_id=2,
        start_monotonic=1015.0,
        end_monotonic=1030.0,
        before=before,
        after=after,
        aggregate=_aggregate(2),
        gpu_window=_gpu_window(2, 1015.0),
    )

    assert validate_scene_pipeline_window(window) == window
    assert window["schema"] == "scene_pipeline_window.v1"
    assert window["monotonic"] == {
        "start": 1015.0,
        "end": 1030.0,
        "elapsed_seconds": 15.0,
        "unit": "seconds",
    }
    assert window["controller"] == {
        "start_snapshot_monotonic": 1015.0,
        "end_snapshot_monotonic": 1030.0,
        "aggregate_snapshot_monotonic": 1030.0,
    }
    assert set(window["durations_ms"]) == set(DURATION_KEYS)
    assert set(window["counts"]) == set(COUNT_KEYS)
    assert set(window["queues"]) == set(QUEUE_KEYS)
    assert window["durations_ms"]["worker_gpu_ms"] == float(
        DURATION_KEYS.index("worker_gpu_ms") + 1
    )
    assert window["counts"]["transport_attempts"] == 10
    assert window["queues"] == after["queues"]
    assert len(window["gpu"]["samples"]) == 15
    assert window["items_per_second"] == 10.0


def _receipt(sequence, committed_at, file_ids):
    return {
        "seq": sequence,
        "phase": "measurement",
        "commit_monotonic": float(committed_at),
        "file_ids": list(file_ids),
        "row_count": 25 * len(file_ids),
        "batch_digest": f"{sequence:064x}",
    }


def test_scene_receipt_window_uses_durable_commit_times_without_controller_snapshot():
    from scripts.scene_pipeline_performance import (
        build_scene_receipt_window,
        validate_scene_receipt_window,
    )

    window = build_scene_receipt_window(
        window_id=1,
        start_monotonic=1000.0,
        end_monotonic=1015.0,
        receipts=(
            _receipt(3, 1000.001, (7, 8)),
            _receipt(4, 1015.0, (9,)),
        ),
        gpu_window=_gpu_window(1, 1000.0),
    )

    assert validate_scene_receipt_window(window) == window
    assert window["schema"] == "scene_pipeline_receipt_window.v1"
    assert set(window) == {
        "schema", "window_id", "monotonic", "receipts", "counts", "gpu",
        "items_per_second",
    }
    assert window["counts"] == {
        "completed_items": 3,
        "scene_rows": 75,
        "source_store_items": 3,
        "signature_items": 3,
        "checkpoint_items": 3,
    }
    assert window["items_per_second"] == 0.2


@pytest.mark.parametrize("committed_at", (1000.0, 1015.001))
def test_scene_receipt_window_rejects_commits_outside_open_closed_boundary(
    committed_at,
):
    from scripts.scene_pipeline_performance import build_scene_receipt_window

    with pytest.raises(ValueError, match="receipt commit.*window"):
        build_scene_receipt_window(
            window_id=1,
            start_monotonic=1000.0,
            end_monotonic=1015.0,
            receipts=(_receipt(3, committed_at, (7,)),),
            gpu_window=_gpu_window(1, 1000.0),
        )


def test_scene_receipt_window_rejects_wrong_row_count_and_duplicate_sequence():
    from scripts.scene_pipeline_performance import build_scene_receipt_window

    wrong_rows = _receipt(3, 1001.0, (7,))
    wrong_rows["row_count"] = 24
    with pytest.raises(ValueError, match="25 Scene rows"):
        build_scene_receipt_window(
            window_id=1,
            start_monotonic=1000.0,
            end_monotonic=1015.0,
            receipts=(wrong_rows,),
            gpu_window=_gpu_window(1, 1000.0),
        )

    with pytest.raises(ValueError, match="strictly increasing"):
        build_scene_receipt_window(
            window_id=1,
            start_monotonic=1000.0,
            end_monotonic=1015.0,
            receipts=(
                _receipt(3, 1001.0, (7,)),
                _receipt(3, 1002.0, (8,)),
            ),
            gpu_window=_gpu_window(1, 1000.0),
        )


def test_scene_measurement_accepts_twenty_receipt_backed_windows():
    from scripts.scene_pipeline_performance import (
        build_scene_receipt_window,
        finalize_scene_measurement,
    )

    windows = []
    for index in range(1, 21):
        start = 1000.0 + (index - 1) * 15.0
        windows.append(build_scene_receipt_window(
            window_id=index,
            start_monotonic=start,
            end_monotonic=start + 15.0,
            receipts=(_receipt(index, start + 14.0, (index,)),),
            gpu_window=_gpu_window(index, start),
        ))

    result = finalize_scene_measurement(
        windows=windows,
        measurement_start_monotonic=1000.0,
        measurement_end_monotonic=1300.0,
        monitor_snapshot=_monitor_snapshot(),
        aggregate_audit=_aggregate_audit(),
        role="candidate",
    )

    assert result["status"] == "passed"
    assert result["complete_windows"] == 20
    assert result["median_items_per_second"] == 0.066667


def test_scene_measurement_rejects_receipt_sequence_gap_across_windows():
    from scripts.scene_pipeline_performance import (
        build_scene_receipt_window,
        finalize_scene_measurement,
    )

    windows = []
    for index in range(1, 21):
        start = 1000.0 + (index - 1) * 15.0
        sequence = index if index < 10 else index + 1
        windows.append(build_scene_receipt_window(
            window_id=index,
            start_monotonic=start,
            end_monotonic=start + 15.0,
            receipts=(_receipt(sequence, start + 14.0, (index,)),),
            gpu_window=_gpu_window(index, start),
        ))

    with pytest.raises(ValueError, match="receipt sequences.*consecutive"):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=1000.0,
            measurement_end_monotonic=1300.0,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
            role="candidate",
        )

def _move_final_gpu_pair_past_logical_window(window, seconds):
    samples = window["gpu"]["samples"]
    current_final = max(
        gpu["observed_monotonic"]
        for gpu in samples[-1]["gpus"].values()
    )
    logical_end = window["monotonic"]["end"]
    total_shift = logical_end + seconds - current_final
    for index, sample in enumerate(samples):
        shift = total_shift * index / (len(samples) - 1)
        for gpu in sample["gpus"].values():
            gpu["observed_monotonic"] += shift
    _synchronize_interval_evidence(samples)


def test_scene_window_accepts_existing_500ms_gpu_boundary_tolerance():
    from scripts.scene_pipeline_performance import validate_scene_pipeline_window

    window = _window(1)
    _move_final_gpu_pair_past_logical_window(window, 0.499)

    assert validate_scene_pipeline_window(window) == window


def test_scene_window_rejects_gpu_boundary_beyond_existing_500ms_tolerance():
    from scripts.scene_pipeline_performance import validate_scene_pipeline_window

    window = _window(1)
    _move_final_gpu_pair_past_logical_window(window, 0.501)

    with pytest.raises(ValueError, match="outside its monotonic window"):
        validate_scene_pipeline_window(window)


def test_scene_window_builder_rejects_counts_disguised_as_milliseconds():
    from scripts.scene_pipeline_performance import build_scene_pipeline_window

    before = _snapshot(1)
    after = _snapshot(2)
    before["durations_ms"]["transport_attempts"] = 0.0
    after["durations_ms"]["transport_attempts"] = 1.0

    with pytest.raises(ValueError, match="durations_ms keys"):
        build_scene_pipeline_window(
            window_id=2,
            start_monotonic=1015.0,
            end_monotonic=1030.0,
            before=before,
            after=after,
            aggregate=_aggregate(2),
            gpu_window=_gpu_window(2, 1015.0),
        )


def test_scene_window_validator_rejects_non_fifteen_second_external_window():
    from scripts.scene_pipeline_performance import validate_scene_pipeline_window

    window = _window(1)
    window["monotonic"]["end"] += 1.0
    window["monotonic"]["elapsed_seconds"] += 1.0
    window["items_per_second"] = (
        window["counts"]["completed_items"] / 16.0
    )

    with pytest.raises(ValueError, match="exactly 15 seconds"):
        validate_scene_pipeline_window(window)


def test_scene_window_builder_rejects_controller_snapshot_time_drift():
    from scripts.scene_pipeline_performance import build_scene_pipeline_window

    before = _snapshot(0)
    after = _snapshot(1)
    after["observed_monotonic"] = 1015.501

    with pytest.raises(ValueError, match="end snapshot.*500 milliseconds"):
        build_scene_pipeline_window(
            window_id=1,
            start_monotonic=1000.0,
            end_monotonic=1015.0,
            before=before,
            after=after,
            aggregate=_aggregate(1),
            gpu_window=_gpu_window(1, 1000.0),
        )


def test_fixed_rate_gpu_window_preserves_real_capture_and_receipt_evidence():
    from scripts.scene_pipeline_performance import _validate_gpu_window

    result = _validate_gpu_window(
        _add_fixed_rate_timing(_gpu_window(1, 1000.0))
    )

    timing = result["samples"][0]["fixed_rate"]
    assert timing["schema"] == "p100_fixed_rate_timing.v1"
    assert timing["sequence"] == 1
    assert timing["scheduled_monotonic"] == pytest.approx(1000.5)
    assert timing["captured_monotonic"] == pytest.approx(1000.6)
    assert timing["receipt_monotonic"] == pytest.approx(1000.65)
    assert timing["capture_lateness_ms"] == 100.0
    assert timing["receipt_drift_ms"] == 150.0
    assert timing["gpu_uuids"] == {
        "0": "GPU-fixed-zero", "1": "GPU-fixed-one",
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("capture_lateness_ms", 500.001, "capture lateness"),
        ("receipt_drift_ms", 500.001, "receipt drift"),
    ),
)
def test_fixed_rate_gpu_window_rejects_late_or_drifting_samples(
    field, value, message,
):
    from scripts.scene_pipeline_performance import _validate_gpu_window

    gpu_window = _add_fixed_rate_timing(_gpu_window(1, 1000.0))
    gpu_window["samples"][0]["fixed_rate"][field] = value

    with pytest.raises(ValueError, match=message):
        _validate_gpu_window(gpu_window)


def test_fixed_scene_measurement_returns_median_of_twenty_window_rates():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index, completed_items=150 + index) for index in range(1, 21)]
    result = finalize_scene_measurement(
        windows=windows,
        measurement_start_monotonic=999.9,
        measurement_end_monotonic=1300.1,
        monitor_snapshot=_monitor_snapshot(),
        aggregate_audit=_aggregate_audit(),
    )

    assert result == {
        "schema": "scene_pipeline_measurement.v1",
        "status": "passed",
        "accepted_pairs": 300,
        "complete_windows": 20,
        "elapsed_seconds": 300.2,
        "median_items_per_second": 10.7,
        "both_idle_samples": 0,
    }


def _mark_first_gpu_pair_both_idle(windows):
    sample = windows[0]["gpu"]["samples"][0]
    for gpu in sample["gpus"].values():
        gpu["sm_percent"] = 0
    windows[0]["gpu"]["both_idle_samples"] = 1


def test_baseline_measurement_records_bubbles_without_calling_them_passed():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index, completed_items=150 + index) for index in range(1, 21)]
    _mark_first_gpu_pair_both_idle(windows)

    result = finalize_scene_measurement(
        windows=windows,
        measurement_start_monotonic=999.9,
        measurement_end_monotonic=1300.1,
        monitor_snapshot=_monitor_snapshot(),
        aggregate_audit=_aggregate_audit(),
        role="baseline",
    )

    assert result["status"] == "measured_with_bubbles"
    assert result["median_items_per_second"] == 10.7
    assert result["both_idle_samples"] == 1


@pytest.mark.parametrize("role", ("candidate", "final"))
def test_candidate_and_final_measurements_still_reject_any_gpu_bubble(role):
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    _mark_first_gpu_pair_both_idle(windows)

    with pytest.raises(ValueError, match="both_idle_samples must be zero"):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
            role=role,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda windows, monitor: monitor.update(rejected_samples=1), "rejected"),
        (lambda windows, monitor: monitor.update(missing_samples=1), "missing"),
        (lambda windows, monitor: monitor.update(shutdown_samples=1), "shutdown"),
        (lambda windows, monitor: monitor.update(partial_window_samples=1), "partial"),
        (lambda windows, monitor: monitor.update(monitor_failed=True), "monitor failure"),
        (
            lambda windows, monitor: monitor.update(measurement_complete=False),
            "incomplete",
        ),
        (lambda windows, monitor: monitor.update(aligned_samples=301), "exactly 300"),
        (lambda windows, monitor: windows.pop(), "exactly 20"),
        (
            lambda windows, monitor: windows[0]["gpu"]["samples"][0].update(
                pairing_skew_ms=500.001
            ),
            "pairing skew",
        ),
    ],
)
def test_fixed_scene_measurement_rejects_invalid_monitor_sequences(mutation, message):
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    monitor = _monitor_snapshot()
    mutation(windows, monitor)

    with pytest.raises(ValueError, match=message):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=monitor,
            aggregate_audit=_aggregate_audit(),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("errors", 1, "errors"),
        ("retries", 1, "retries"),
        ("oom_errors", 1, "oom"),
        ("persistence_failures", 1, "persistence"),
        ("transport_retries", 1, "transport"),
        ("scene_rows", 3749, "25 Scene rows"),
        ("source_store_items", 149, "source-store"),
        ("signature_items", 149, "signature"),
        ("checkpoint_items", 149, "checkpoint"),
    ],
)
def test_fixed_scene_measurement_rejects_processing_or_alignment_failures(
    field, value, message,
):
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    windows[5]["counts"][field] = value

    with pytest.raises(ValueError, match=message):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )


def test_fixed_scene_measurement_rejects_extension_and_boundary_drift():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    extended = copy.deepcopy(windows)
    extended[-1]["gpu"]["samples"].append(
        copy.deepcopy(extended[-1]["gpu"]["samples"][-1])
    )

    with pytest.raises(ValueError, match="15 accepted"):
        finalize_scene_measurement(
            windows=extended,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )
    with pytest.raises(ValueError, match="start.*500 milliseconds"):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=1000.501,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )
    with pytest.raises(ValueError, match="end.*500 milliseconds"):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1299.499,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda windows: windows[0]["gpu"]["samples"][-1]["gpus"].update({
                "0": {
                    "sm_percent": 50,
                    "framebuffer_mb": 2000,
                    "observed_monotonic": 1015.0,
                },
                "1": {
                    "sm_percent": 60,
                    "framebuffer_mb": 2100,
                    "observed_monotonic": 1015.1,
                },
            }),
            "interval end",
        ),
        (
            lambda windows: windows[0]["gpu"]["samples"][5]["gpus"].update({
                "0": {
                    "sm_percent": 50,
                    "framebuffer_mb": 2000,
                    "observed_monotonic": 1003.0,
                },
                "1": {
                    "sm_percent": 60,
                    "framebuffer_mb": 2100,
                    "observed_monotonic": 1003.1,
                },
            }),
            "interval end",
        ),
        (
            lambda windows: windows[0]["gpu"]["samples"][0].update(
                pairing_skew_ms=499.0
            ),
            "does not match observed",
        ),
        (
            lambda windows: windows[0]["gpu"]["samples"][0]["gpus"][
                "1"
            ].update(observed_monotonic=1001.0000004),
            "pairing skew exceeds",
        ),
    ],
)
def test_fixed_scene_measurement_rejects_noncontiguous_sample_timestamps(
    mutation, message,
):
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    mutation(windows)

    with pytest.raises(ValueError, match=message):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )


def test_fixed_scene_measurement_allows_final_window_pending_before_drain():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    windows[-1]["aggregate"] = {
        "applied_generation": 19,
        "pending_generations": 1,
        "oldest_pending_age_ms": 10.0,
        "observed_monotonic": 1300.0,
    }

    result = finalize_scene_measurement(
        windows=windows,
        measurement_start_monotonic=999.9,
        measurement_end_monotonic=1300.1,
        monitor_snapshot=_monitor_snapshot(),
        aggregate_audit=_aggregate_audit(),
    )

    assert result["status"] == "passed"


def test_fixed_scene_measurement_requires_exact_public_ids():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    shifted_windows = [_window(index) for index in range(1, 21)]
    for window in shifted_windows:
        window["window_id"] += 10
        window["gpu"]["window_index"] += 10
    with pytest.raises(ValueError, match="window ids must be exactly 1 through 20"):
        finalize_scene_measurement(
            windows=shifted_windows,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )

    shifted_samples = [_window(index) for index in range(1, 21)]
    for window in shifted_samples:
        for sample in window["gpu"]["samples"]:
            sample["sample_index"] += 100
    with pytest.raises(ValueError, match="sample indexes must be exactly 1 through 300"):
        finalize_scene_measurement(
            windows=shifted_samples,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )


def test_fixed_scene_measurement_rejects_packed_or_cross_window_gpu_samples():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    packed = [_window(index) for index in range(1, 21)]
    first_start = packed[0]["monotonic"]["start"]
    for offset, sample in enumerate(packed[0]["gpu"]["samples"]):
        sample["gpus"]["0"]["observed_monotonic"] = first_start + 0.01 * offset
        sample["gpus"]["1"]["observed_monotonic"] = first_start + 0.01 * offset + 0.1
    _synchronize_interval_evidence(packed[0]["gpu"]["samples"])
    with pytest.raises(ValueError, match="one-second cadence"):
        finalize_scene_measurement(
            windows=packed,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )

    cross_window_gap = [_window(index) for index in range(1, 21)]
    for gpu in cross_window_gap[1]["gpu"]["samples"][0]["gpus"].values():
        gpu["observed_monotonic"] += 0.6
    for gpu in cross_window_gap[1]["gpu"]["samples"][1]["gpus"].values():
        gpu["observed_monotonic"] += 0.3
    _synchronize_interval_evidence(cross_window_gap[1]["gpu"]["samples"])
    with pytest.raises(ValueError, match="one-second cadence"):
        finalize_scene_measurement(
            windows=cross_window_gap,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )


def test_fixed_scene_measurement_binds_samples_to_measurement_boundaries():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    late_start = [_window(index) for index in range(1, 21)]
    for offset, sample in enumerate(late_start[0]["gpu"]["samples"]):
        observed = 1001.6 + 0.9 * offset
        sample["gpus"]["0"]["observed_monotonic"] = observed
        sample["gpus"]["1"]["observed_monotonic"] = observed + 0.1
    _synchronize_interval_evidence(late_start[0]["gpu"]["samples"])
    with pytest.raises(ValueError, match="measurement start cadence"):
        finalize_scene_measurement(
            windows=late_start,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )


def test_fixed_scene_measurement_rejects_elapsed_shorter_than_300_seconds():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    with pytest.raises(ValueError, match="shorter than 300 seconds"):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=1000.0,
            measurement_end_monotonic=1299.9,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )


def test_fixed_scene_measurement_records_intermediate_aggregate_lag():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    windows[4]["aggregate"].update(
        pending_generations=1,
        oldest_pending_age_ms=10.0,
    )
    result = finalize_scene_measurement(
        windows=windows,
        measurement_start_monotonic=999.9,
        measurement_end_monotonic=1300.1,
        monitor_snapshot=_monitor_snapshot(),
        aggregate_audit=_aggregate_audit(),
    )

    assert result["status"] == "passed"


def test_fixed_scene_measurement_requires_canonical_aggregate_equivalence():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    audit = _aggregate_audit()
    audit["sources"]["scene"]["equivalent"] = False
    with pytest.raises(ValueError, match="aggregate audit.*scene"):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=audit,
        )


@pytest.mark.parametrize(
    ("audit", "message"),
    [
        (None, "aggregate audit must be a mapping"),
        ({"status": "mismatch", "sources": {}}, "status must be equivalent"),
        (
            {
                "status": "equivalent",
                "sources": {
                    source: {"equivalent": True}
                    for source in ("wd", "ram", "scene")
                },
            },
            "sources must be exactly",
        ),
    ],
)
def test_fixed_scene_measurement_rejects_incomplete_aggregate_audit(
    audit, message,
):
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    with pytest.raises(ValueError, match=message):
        finalize_scene_measurement(
            windows=[_window(index) for index in range(1, 21)],
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=audit,
        )


def test_fixed_scene_measurement_rejects_any_telemetry_delivery_failure():
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    windows = [_window(index) for index in range(1, 21)]
    windows[7]["counts"]["telemetry_failures"] = 1

    with pytest.raises(ValueError, match="telemetry failures must be zero"):
        finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=999.9,
            measurement_end_monotonic=1300.1,
            monitor_snapshot=_monitor_snapshot(),
            aggregate_audit=_aggregate_audit(),
        )


def test_scene_window_does_not_compare_per_item_cpu_service_sum_to_wall_total():
    from scripts.scene_pipeline_performance import build_scene_pipeline_window

    before = _snapshot(0)
    after = _snapshot(1)
    after["durations_ms"]["worker_decode_ms"] = 1000.0
    after["durations_ms"]["worker_preprocess_ms"] = 2000.0
    after["durations_ms"]["worker_total_ms"] = 50.0

    window = build_scene_pipeline_window(
        window_id=1,
        start_monotonic=1000.0,
        end_monotonic=1015.0,
        before=before,
        after=after,
        aggregate=_aggregate(1),
        gpu_window=_gpu_window(1, 1000.0),
    )

    assert window["durations_ms"]["worker_decode_ms"] == 1000.0
    assert window["durations_ms"]["worker_preprocess_ms"] == 2000.0
    assert window["durations_ms"]["worker_total_ms"] == 50.0


def test_scene_performance_harness_cycles_one_fixed_numeric_id_sequence():
    from scripts.scene_pipeline_performance import (
        build_scene_campaign_contract,
        build_scene_cycle_file_ids,
    )

    assert build_scene_cycle_file_ids(
        [7, 2, 11], target_items=8,
    ) == (7, 2, 11, 7, 2, 11, 7, 2)

    for invalid in ([7, 7], [7, 0], [7, True], []):
        with pytest.raises(ValueError):
            build_scene_cycle_file_ids(invalid, target_items=8)

    contract = build_scene_campaign_contract(
        campaign_id="campaign-1",
        seed_file_ids=[7, 2, 11],
        gpu_warmup_items=64,
        verified_items_per_second=10.1,
        throughput_evidence={
            "path": "evidence.json",
            "sha256": "a" * 64,
            "field": "scene_items_per_second",
            "value": 10.1,
        },
        bindings={"source_files_digest": "b" * 64},
    )
    assert contract["campaign_throughput_ceiling"] == 81
    assert contract["max_inflight_items"] == 8192
    assert contract["target_count"] == 64 + 81 * 300 + 8192
    assert len(contract["target_file_ids"]) == contract["target_count"]


def test_scene_scratch_layout_rejects_escape_and_calls_canonical_runner(tmp_path):
    from scripts.scene_pipeline_performance import (
        resolve_scene_scratch_layout,
        run_scene_scratch_harness,
    )

    scratch = tmp_path / ".codex-runtime" / "campaign" / "scratch"
    layout = resolve_scene_scratch_layout(scratch, "run-1")
    calls = []

    def canonical(file_ids, universe, state, **kwargs):
        calls.append((file_ids, universe, state, kwargs))
        state["success"] += len(file_ids)

    state = {"success": 0}
    result = run_scene_scratch_harness(
        declared_file_ids=(7, 2, 11, 7),
        consume_items=3,
        universe={7: "a", 2: "b", 11: "c"},
        state=state,
        scratch_layout=layout,
        scene_runner=canonical,
        batch_size=32,
    )

    assert calls == [(
        (7, 2, 11),
        {7: "a", 2: "b", 11: "c"},
        state,
        {"batch_size": 32, "scene_performance_telemetry": True},
    )]
    assert result["completed_items"] == 3
    with pytest.raises(ValueError, match="measurement_run_id"):
        resolve_scene_scratch_layout(scratch, "../escape")


def test_scene_performance_comparison_rejects_caller_built_dicts():
    from scripts.scene_pipeline_performance import compare_scene_performance_runs

    with pytest.raises(TypeError, match="Path"):
        compare_scene_performance_runs(
            baseline={"status": "passed"},
            candidates=[{"status": "passed"}],
            final={"status": "passed"},
        )


def test_scene_performance_comparison_fails_without_a_faster_final_run():
    from scripts.scene_pipeline_performance import scene_resource_rank

    baseline = dict(zip(
        ("source_read_workers", "source_prefetch_files", "source_prefetch_mb",
         "remote_queue_depth", "scene_batch_size", "worker_max_concurrent"),
        (2, 64, 512, 4, 32, 2),
    ))
    candidate = {**baseline, "scene_batch_size": 64}
    assert scene_resource_rank(candidate, baseline) == (
        7000000, 1, 2, 64, 512, 4, 64, 2,
    )
