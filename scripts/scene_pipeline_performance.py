# PURPOSE: Build and validate numeric Scene pipeline telemetry and fixed dual-P100 measurements.
# WHEN: Connect local Scene timing snapshots or evaluate an approved isolated performance run.
# MAINTAIN: Keep duration, count, queue, aggregate, and GPU units physically separate and fail closed.
# DO NOT: Start runtimes, contact P100, inspect media, write databases, tune parameters, or weaken gates.
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import statistics

from scripts.scene_pipeline_scratch import (
    resolve_scene_scratch_layout,
    run_scene_scratch_harness,
)


WINDOW_SCHEMA = "scene_pipeline_window.v1"
RECEIPT_WINDOW_SCHEMA = "scene_pipeline_receipt_window.v1"
MEASUREMENT_SCHEMA = "scene_pipeline_measurement.v1"
PAIRS_PER_WINDOW = 15
MEASUREMENT_PAIRS = 300
MEASUREMENT_WINDOWS = 20
MAXIMUM_PAIRING_SKEW_MS = 500.0
MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS = 0.5
MINIMUM_SAMPLE_INTERVAL_SECONDS = 0.5
MAXIMUM_SAMPLE_INTERVAL_SECONDS = 1.5
AGGREGATE_SOURCES = frozenset({"wd", "ram", "scene", "user"})
RESOURCE_KEYS = (
    "source_read_workers", "source_prefetch_files", "source_prefetch_mb",
    "remote_queue_depth", "scene_batch_size", "worker_max_concurrent",
)
MAX_INFLIGHT_ITEMS = 128 * 64
FAILURE_COUNT_KEYS = (
    "errors", "retries", "oom_errors", "monitor_failures",
    "telemetry_failures", "persistence_failures", "aggregate_divergence",
)

DURATION_KEYS = frozenset({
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
})

COUNT_KEYS = frozenset({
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
})

QUEUE_KEYS = frozenset({
    "source_read_occupancy",
    "prepare_occupancy",
    "inference_occupancy",
    "persistence_occupancy",
})

RECEIPT_COUNT_KEYS = frozenset({
    "completed_items",
    "scene_rows",
    "source_store_items",
    "signature_items",
    "checkpoint_items",
})

AGGREGATE_KEYS = frozenset({
    "applied_generation",
    "pending_generations",
    "oldest_pending_age_ms",
    "observed_monotonic",
})


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _number(value, name, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    if integer and (not isinstance(value, int) or isinstance(value, bool)):
        raise ValueError(f"{name} must be an integer count")
    return int(value) if integer else numeric


def _exact_keys(value, expected, name):
    actual = set(_mapping(value, name))
    if actual != set(expected):
        raise ValueError(
            f"{name} keys must be exactly {sorted(expected)}; got {sorted(actual)}"
        )


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _digest(value):
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _digest_text(value, name):
    text = str(value)
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return text


def _snapshot(snapshot, name):
    snapshot = _mapping(snapshot, name)
    if set(snapshot) != {
        "observed_monotonic", "durations_ms", "counts", "queues",
    }:
        raise ValueError(
            f"{name} keys must be exactly observed_monotonic, durations_ms, "
            "counts, queues"
        )
    _number(snapshot["observed_monotonic"], f"{name}.observed_monotonic")
    _exact_keys(snapshot["durations_ms"], DURATION_KEYS, "durations_ms")
    _exact_keys(snapshot["counts"], COUNT_KEYS, "counts")
    _exact_keys(snapshot["queues"], QUEUE_KEYS, "queues")
    for key, value in snapshot["durations_ms"].items():
        _number(value, f"durations_ms.{key}")
    for key, value in snapshot["counts"].items():
        _number(value, f"counts.{key}", integer=True)
    for key, value in snapshot["queues"].items():
        _number(value, f"queues.{key}", integer=True)
    return snapshot


def _delta(before, after, keys, name, *, integer=False):
    result = {}
    for key in keys:
        value = after[key] - before[key]
        if value < 0:
            raise ValueError(f"{name}.{key} cumulative value moved backwards")
        result[key] = int(value) if integer else float(value)
    return result


def _validate_aggregate(aggregate):
    _exact_keys(aggregate, AGGREGATE_KEYS, "aggregate")
    result = {
        "applied_generation": _number(
            aggregate["applied_generation"],
            "aggregate.applied_generation",
            integer=True,
        ),
        "pending_generations": _number(
            aggregate["pending_generations"],
            "aggregate.pending_generations",
            integer=True,
        ),
        "oldest_pending_age_ms": _number(
            aggregate["oldest_pending_age_ms"],
            "aggregate.oldest_pending_age_ms",
        ),
        "observed_monotonic": _number(
            aggregate["observed_monotonic"],
            "aggregate.observed_monotonic",
        ),
    }
    if result["pending_generations"] == 0 and result["oldest_pending_age_ms"] != 0:
        raise ValueError("aggregate oldest pending age must be zero when nothing is pending")
    return result


def _validate_gpu_sample(sample):
    sample = _mapping(sample, "gpu sample")
    required = {
        "sample_index", "accepted", "pairing_skew_ms",
        "interval_start_monotonic", "interval_end_monotonic", "gpus",
    }
    allowed = (required, required | {"fixed_rate"})
    if set(sample) not in allowed:
        raise ValueError(f"gpu sample keys must be exactly {sorted(required)}")
    index = _number(sample["sample_index"], "gpu sample index", integer=True)
    if index < 1:
        raise ValueError("gpu sample index must be positive")
    if sample["accepted"] is not True:
        raise ValueError("gpu window may contain only accepted samples")
    skew = _number(sample["pairing_skew_ms"], "GPU pairing skew")
    if skew > MAXIMUM_PAIRING_SKEW_MS:
        raise ValueError("GPU pairing skew exceeds 500 milliseconds")
    interval_start = _number(
        sample["interval_start_monotonic"], "GPU interval start",
    )
    interval_end = _number(
        sample["interval_end_monotonic"], "GPU interval end",
    )
    if interval_end <= interval_start:
        raise ValueError("GPU interval end must follow its start")
    gpus = _mapping(sample["gpus"], "gpu sample gpus")
    if len(gpus) < 1:
        raise ValueError("gpu sample must contain at least one GPU")
    normalized_gpus = {}
    for gpu_id, values in gpus.items():
        values = _mapping(values, f"gpu {gpu_id}")
        expected = {"sm_percent", "framebuffer_mb", "observed_monotonic"}
        if set(values) != expected:
            raise ValueError(f"gpu {gpu_id} sample fields are incomplete")
        sm = _number(values["sm_percent"], f"gpu {gpu_id} sm_percent", integer=True)
        if sm > 100:
            raise ValueError(f"gpu {gpu_id} sm_percent exceeds 100")
        normalized_gpus[str(gpu_id)] = {
            "sm_percent": sm,
            "framebuffer_mb": _number(
                values["framebuffer_mb"],
                f"gpu {gpu_id} framebuffer_mb",
                integer=True,
            ),
            "observed_monotonic": _number(
                values["observed_monotonic"],
                f"gpu {gpu_id} observed_monotonic",
            ),
        }
    actual_skew = (
        max(value["observed_monotonic"] for value in normalized_gpus.values())
        - min(value["observed_monotonic"] for value in normalized_gpus.values())
    ) * 1000.0
    if actual_skew > MAXIMUM_PAIRING_SKEW_MS:
        raise ValueError("GPU pairing skew exceeds 500 milliseconds")
    if not math.isclose(skew, actual_skew, rel_tol=0.0, abs_tol=0.001):
        raise ValueError("GPU pairing skew does not match observed monotonic timestamps")
    pair_end = max(
        value["observed_monotonic"] for value in normalized_gpus.values()
    )
    if not math.isclose(
        interval_end, pair_end, rel_tol=0.0, abs_tol=1e-9,
    ):
        raise ValueError("GPU interval end does not match paired observations")
    result = {
        "sample_index": index,
        "accepted": True,
        "pairing_skew_ms": skew,
        "interval_start_monotonic": interval_start,
        "interval_end_monotonic": interval_end,
        "gpus": normalized_gpus,
    }
    if "fixed_rate" in sample:
        timing = _mapping(sample["fixed_rate"], "fixed-rate timing")
        expected = {
            "schema", "sequence", "scheduled_monotonic",
            "captured_monotonic", "receipt_monotonic",
            "capture_lateness_ms", "receipt_drift_ms",
            "remote_scheduled_monotonic", "remote_captured_monotonic",
            "gpu_uuids",
        }
        if set(timing) != expected:
            raise ValueError("fixed-rate timing fields are incomplete")
        if timing["schema"] != "p100_fixed_rate_timing.v1":
            raise ValueError("fixed-rate timing schema is unsupported")
        sequence = _positive_int(timing["sequence"], "fixed-rate sequence")
        scheduled = _number(
            timing["scheduled_monotonic"], "fixed-rate scheduled time",
        )
        captured = _number(
            timing["captured_monotonic"], "fixed-rate captured time",
        )
        receipt = _number(
            timing["receipt_monotonic"], "fixed-rate receipt time",
        )
        capture_lateness = _number(
            timing["capture_lateness_ms"], "fixed-rate capture lateness",
        )
        receipt_drift = timing["receipt_drift_ms"]
        if (
            isinstance(receipt_drift, bool)
            or not isinstance(receipt_drift, (int, float))
            or not math.isfinite(float(receipt_drift))
        ):
            raise ValueError("fixed-rate receipt drift must be finite")
        receipt_drift = float(receipt_drift)
        remote_scheduled = _number(
            timing["remote_scheduled_monotonic"],
            "fixed-rate remote scheduled time",
        )
        remote_captured = _number(
            timing["remote_captured_monotonic"],
            "fixed-rate remote captured time",
        )
        if capture_lateness > MAXIMUM_PAIRING_SKEW_MS:
            raise ValueError("fixed-rate capture lateness exceeds 500 milliseconds")
        if abs(receipt_drift) > MAXIMUM_PAIRING_SKEW_MS:
            raise ValueError("fixed-rate receipt drift exceeds 500 milliseconds")
        if not math.isclose(captured, interval_end, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("fixed-rate capture does not match GPU interval end")
        if not math.isclose(
            capture_lateness, (captured - scheduled) * 1000.0,
            rel_tol=0.0, abs_tol=0.001,
        ):
            raise ValueError("fixed-rate capture lateness is inconsistent")
        if not math.isclose(
            receipt_drift, (receipt - scheduled) * 1000.0,
            rel_tol=0.0, abs_tol=0.001,
        ):
            raise ValueError("fixed-rate receipt drift is inconsistent")
        if not math.isclose(
            capture_lateness, (remote_captured - remote_scheduled) * 1000.0,
            rel_tol=0.0, abs_tol=0.001,
        ):
            raise ValueError("fixed-rate remote capture lateness is inconsistent")
        gpu_uuids = _mapping(timing["gpu_uuids"], "fixed-rate GPU UUIDs")
        if set(gpu_uuids) != set(normalized_gpus):
            raise ValueError("fixed-rate GPU UUID identity is incomplete")
        normalized_uuids = {
            str(gpu_id): str(uuid) for gpu_id, uuid in gpu_uuids.items()
        }
        if (
            any(not uuid for uuid in normalized_uuids.values())
            or len(set(normalized_uuids.values())) != len(normalized_uuids)
        ):
            raise ValueError("fixed-rate GPU UUID identity is invalid")
        result["fixed_rate"] = {
            "schema": "p100_fixed_rate_timing.v1",
            "sequence": sequence,
            "scheduled_monotonic": scheduled,
            "captured_monotonic": captured,
            "receipt_monotonic": receipt,
            "capture_lateness_ms": capture_lateness,
            "receipt_drift_ms": receipt_drift,
            "remote_scheduled_monotonic": remote_scheduled,
            "remote_captured_monotonic": remote_captured,
            "gpu_uuids": normalized_uuids,
        }
    return result


def _validate_gpu_window(gpu_window):
    gpu_window = _mapping(gpu_window, "gpu_window")
    required = {
        "event", "window_index", "aligned_samples", "both_idle_samples", "samples",
    }
    if set(gpu_window) != required:
        raise ValueError(f"gpu_window keys must be exactly {sorted(required)}")
    if gpu_window["event"] != "gpu_window":
        raise ValueError("gpu_window event must be gpu_window")
    window_index = _number(
        gpu_window["window_index"], "gpu window index", integer=True,
    )
    aligned = _number(
        gpu_window["aligned_samples"], "gpu aligned samples", integer=True,
    )
    both_idle = _number(
        gpu_window["both_idle_samples"], "gpu both idle samples", integer=True,
    )
    samples = gpu_window["samples"]
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        raise ValueError("gpu samples must be a sequence")
    if aligned != PAIRS_PER_WINDOW or len(samples) != PAIRS_PER_WINDOW:
        raise ValueError("each GPU window requires exactly 15 accepted pairs")
    normalized = [_validate_gpu_sample(sample) for sample in samples]
    indexes = [sample["sample_index"] for sample in normalized]
    if indexes != list(range(indexes[0], indexes[0] + PAIRS_PER_WINDOW)):
        raise ValueError("GPU sample indexes must be consecutive within a window")
    fixed = [sample.get("fixed_rate") for sample in normalized]
    if any(value is not None for value in fixed):
        if not all(value is not None for value in fixed):
            raise ValueError("fixed-rate evidence must cover the complete GPU window")
        sequences = [value["sequence"] for value in fixed]
        if sequences != list(range(sequences[0], sequences[0] + PAIRS_PER_WINDOW)):
            raise ValueError("fixed-rate sample sequences must be consecutive")
        scheduled = [value["scheduled_monotonic"] for value in fixed]
        if any(
            not math.isclose(current - previous, 1.0, rel_tol=0.0, abs_tol=1e-6)
            for previous, current in zip(scheduled, scheduled[1:])
        ):
            raise ValueError("fixed-rate schedule must preserve exact one-second cadence")
    for previous, current in zip(normalized, normalized[1:]):
        if not math.isclose(
            previous["interval_end_monotonic"],
            current["interval_start_monotonic"],
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError("GPU sample intervals must be contiguous")
    for gpu_id in normalized[0]["gpus"]:
        observed = [
            sample["gpus"][gpu_id]["observed_monotonic"]
            for sample in normalized
        ]
        if any(
            current <= previous
            for previous, current in zip(observed, observed[1:])
        ):
            raise ValueError("GPU sample timestamps must be strictly increasing")
    pair_times = [
        max(
            gpu["observed_monotonic"]
            for gpu in sample["gpus"].values()
        )
        for sample in normalized
    ]
    if any(
        not MINIMUM_SAMPLE_INTERVAL_SECONDS
        <= current - previous
        <= MAXIMUM_SAMPLE_INTERVAL_SECONDS
        for previous, current in zip(pair_times, pair_times[1:])
    ):
        raise ValueError("GPU samples must preserve one-second cadence")
    actual_idle = sum(
        all(gpu["sm_percent"] == 0 for gpu in sample["gpus"].values())
        for sample in normalized
    )
    if both_idle != actual_idle:
        raise ValueError("GPU both-idle count does not match samples")
    return {
        "window_index": window_index,
        "aligned_samples": aligned,
        "both_idle_samples": both_idle,
        "samples": normalized,
    }


def build_scene_pipeline_window(*, window_id, start_monotonic, end_monotonic,
                                before, after, aggregate, gpu_window):
    """Build one strict 15-second window from two cumulative pipeline snapshots."""
    window_id = _number(window_id, "window_id", integer=True)
    if window_id < 1:
        raise ValueError("window_id must be positive")
    start = _number(start_monotonic, "start_monotonic")
    end = _number(end_monotonic, "end_monotonic")
    if end <= start:
        raise ValueError("window monotonic end must be after start")
    elapsed = end - start
    if not math.isclose(elapsed, 15.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Scene pipeline window must span exactly 15 seconds")
    before = _snapshot(before, "before")
    after = _snapshot(after, "after")
    before_observed = float(before["observed_monotonic"])
    after_observed = float(after["observed_monotonic"])
    if abs(before_observed - start) > MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS:
        raise ValueError(
            "Controller start snapshot must align within 500 milliseconds"
        )
    if abs(after_observed - end) > MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS:
        raise ValueError(
            "Controller end snapshot must align within 500 milliseconds"
        )
    durations = _delta(
        before["durations_ms"], after["durations_ms"], DURATION_KEYS,
        "durations_ms",
    )
    counts = _delta(
        before["counts"], after["counts"], COUNT_KEYS, "counts", integer=True,
    )
    queues = {key: int(after["queues"][key]) for key in QUEUE_KEYS}
    gpu = _validate_gpu_window(gpu_window)
    if gpu["window_index"] != window_id:
        raise ValueError("GPU window index must match Scene window_id")
    aggregate = _validate_aggregate(aggregate)
    if (
        abs(aggregate["observed_monotonic"] - end)
        > MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS
    ):
        raise ValueError(
            "Aggregate snapshot must align within 500 milliseconds"
        )
    result = {
        "schema": WINDOW_SCHEMA,
        "window_id": window_id,
        "monotonic": {
            "start": start,
            "end": end,
            "elapsed_seconds": elapsed,
            "unit": "seconds",
        },
        "controller": {
            "start_snapshot_monotonic": before_observed,
            "end_snapshot_monotonic": after_observed,
            "aggregate_snapshot_monotonic": aggregate[
                "observed_monotonic"
            ],
        },
        "durations_ms": durations,
        "counts": counts,
        "queues": queues,
        "aggregate": aggregate,
        "gpu": gpu,
        "items_per_second": counts["completed_items"] / elapsed,
    }
    return validate_scene_pipeline_window(result)


def _scene_receipt(value, *, start, end):
    value = _mapping(value, "receipt")
    required = {
        "seq", "phase", "commit_monotonic", "file_ids", "row_count",
        "batch_digest",
    }
    _exact_keys(value, required, "receipt")
    sequence = _positive_int(value["seq"], "receipt seq")
    if value["phase"] != "measurement":
        raise ValueError("receipt phase must be measurement")
    committed_at = _number(
        value["commit_monotonic"], "receipt commit_monotonic",
    )
    if not start < committed_at <= end:
        raise ValueError("receipt commit is outside its open-closed window")
    file_ids = tuple(
        _positive_int(file_id, "receipt file id")
        for file_id in value["file_ids"]
    )
    if not file_ids:
        raise ValueError("receipt file_ids must not be empty")
    rows = _positive_int(value["row_count"], "receipt row_count")
    if rows != 25 * len(file_ids):
        raise ValueError("receipt must contain exactly 25 Scene rows per item")
    digest = _digest_text(value["batch_digest"], "receipt batch_digest")
    return {
        "seq": sequence,
        "phase": "measurement",
        "commit_monotonic": committed_at,
        "file_ids": list(file_ids),
        "row_count": rows,
        "batch_digest": digest,
    }


def build_scene_receipt_window(*, window_id, start_monotonic, end_monotonic,
                               receipts, gpu_window):
    """Build one exact window from fsynced Scene commit receipts and GPU samples."""
    window_id = _positive_int(window_id, "window_id")
    start = _number(start_monotonic, "start_monotonic")
    end = _number(end_monotonic, "end_monotonic")
    elapsed = end - start
    if not math.isclose(elapsed, 15.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Scene receipt window must span exactly 15 seconds")
    if not isinstance(receipts, Sequence) or isinstance(receipts, (str, bytes)):
        raise ValueError("receipts must be a sequence")
    normalized = [
        _scene_receipt(value, start=start, end=end) for value in receipts
    ]
    sequences = [value["seq"] for value in normalized]
    if any(current <= previous for previous, current in zip(sequences, sequences[1:])):
        raise ValueError("receipt sequences must be strictly increasing")
    completed = sum(len(value["file_ids"]) for value in normalized)
    rows = sum(value["row_count"] for value in normalized)
    counts = {
        "completed_items": completed,
        "scene_rows": rows,
        "source_store_items": completed,
        "signature_items": completed,
        "checkpoint_items": completed,
    }
    gpu = _validate_gpu_window(gpu_window)
    if gpu["window_index"] != window_id:
        raise ValueError("GPU window index must match Scene window_id")
    return validate_scene_receipt_window({
        "schema": RECEIPT_WINDOW_SCHEMA,
        "window_id": window_id,
        "monotonic": {
            "start": start,
            "end": end,
            "elapsed_seconds": elapsed,
            "unit": "seconds",
        },
        "receipts": normalized,
        "counts": counts,
        "gpu": gpu,
        "items_per_second": completed / elapsed,
    })


def validate_scene_receipt_window(window):
    """Validate numeric throughput backed only by durable commit receipts."""
    window = _mapping(window, "window")
    required = {
        "schema", "window_id", "monotonic", "receipts", "counts", "gpu",
        "items_per_second",
    }
    if set(window) != required or window.get("schema") != RECEIPT_WINDOW_SCHEMA:
        raise ValueError("invalid scene_pipeline_receipt_window.v1 structure")
    window_id = _positive_int(window["window_id"], "window_id")
    monotonic = _mapping(window["monotonic"], "monotonic")
    _exact_keys(
        monotonic,
        {"start", "end", "elapsed_seconds", "unit"},
        "monotonic",
    )
    if monotonic["unit"] != "seconds":
        raise ValueError("monotonic unit must be seconds")
    start = _number(monotonic["start"], "monotonic.start")
    end = _number(monotonic["end"], "monotonic.end")
    elapsed = _number(
        monotonic["elapsed_seconds"], "monotonic.elapsed_seconds",
    )
    if (
        end <= start
        or not math.isclose(end - start, elapsed, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(elapsed, 15.0, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise ValueError("Scene receipt window must span exactly 15 seconds")
    receipts = window["receipts"]
    if not isinstance(receipts, Sequence) or isinstance(receipts, (str, bytes)):
        raise ValueError("receipts must be a sequence")
    normalized = [
        _scene_receipt(value, start=start, end=end) for value in receipts
    ]
    sequences = [value["seq"] for value in normalized]
    if any(current <= previous for previous, current in zip(sequences, sequences[1:])):
        raise ValueError("receipt sequences must be strictly increasing")
    if list(receipts) != normalized:
        raise ValueError("receipt fields are not canonical")
    completed = sum(len(value["file_ids"]) for value in normalized)
    rows = sum(value["row_count"] for value in normalized)
    counts = _mapping(window["counts"], "counts")
    _exact_keys(counts, RECEIPT_COUNT_KEYS, "counts")
    expected_counts = {
        "completed_items": completed,
        "scene_rows": rows,
        "source_store_items": completed,
        "signature_items": completed,
        "checkpoint_items": completed,
    }
    if dict(counts) != expected_counts:
        raise ValueError("receipt counts do not match durable batches")
    gpu = _validate_gpu_window({"event": "gpu_window", **window["gpu"]})
    if gpu["window_index"] != window_id:
        raise ValueError("GPU window index must match Scene window_id")
    rate = _number(window["items_per_second"], "items_per_second")
    if not math.isclose(rate, completed / elapsed, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("items_per_second does not match receipt items")
    return window


def validate_scene_pipeline_window(window):
    """Validate and return a numeric-only ``scene_pipeline_window.v1`` mapping."""
    window = _mapping(window, "window")
    required = {
        "schema", "window_id", "monotonic", "controller", "durations_ms",
        "counts", "queues", "aggregate", "gpu", "items_per_second",
    }
    if set(window) != required or window.get("schema") != WINDOW_SCHEMA:
        raise ValueError("invalid scene_pipeline_window.v1 structure")
    _number(window["window_id"], "window_id", integer=True)
    monotonic = _mapping(window["monotonic"], "monotonic")
    if set(monotonic) != {"start", "end", "elapsed_seconds", "unit"}:
        raise ValueError("monotonic fields are incomplete")
    if monotonic["unit"] != "seconds":
        raise ValueError("monotonic unit must be seconds")
    start = _number(monotonic["start"], "monotonic.start")
    end = _number(monotonic["end"], "monotonic.end")
    elapsed = _number(monotonic["elapsed_seconds"], "monotonic.elapsed_seconds")
    if end <= start or not math.isclose(end - start, elapsed, abs_tol=1e-9):
        raise ValueError("monotonic elapsed time is inconsistent")
    if not math.isclose(elapsed, 15.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Scene pipeline window must span exactly 15 seconds")
    controller = _mapping(window["controller"], "controller")
    controller_keys = {
        "start_snapshot_monotonic", "end_snapshot_monotonic",
        "aggregate_snapshot_monotonic",
    }
    _exact_keys(controller, controller_keys, "controller")
    controller_start = _number(
        controller["start_snapshot_monotonic"],
        "controller.start_snapshot_monotonic",
    )
    controller_end = _number(
        controller["end_snapshot_monotonic"],
        "controller.end_snapshot_monotonic",
    )
    aggregate_observed = _number(
        controller["aggregate_snapshot_monotonic"],
        "controller.aggregate_snapshot_monotonic",
    )
    if abs(controller_start - start) > MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS:
        raise ValueError(
            "Controller start snapshot must align within 500 milliseconds"
        )
    if abs(controller_end - end) > MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS:
        raise ValueError(
            "Controller end snapshot must align within 500 milliseconds"
        )
    if abs(aggregate_observed - end) > MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS:
        raise ValueError(
            "Aggregate snapshot must align within 500 milliseconds"
        )
    _exact_keys(window["durations_ms"], DURATION_KEYS, "durations_ms")
    _exact_keys(window["counts"], COUNT_KEYS, "counts")
    _exact_keys(window["queues"], QUEUE_KEYS, "queues")
    for key, value in window["durations_ms"].items():
        _number(value, f"durations_ms.{key}")
    for key, value in window["counts"].items():
        _number(value, f"counts.{key}", integer=True)
    for key, value in window["queues"].items():
        _number(value, f"queues.{key}", integer=True)
    aggregate = _validate_aggregate(window["aggregate"])
    if not math.isclose(
        aggregate["observed_monotonic"], aggregate_observed,
        rel_tol=0.0, abs_tol=1e-9,
    ):
        raise ValueError("aggregate snapshot timestamp is inconsistent")
    gpu = _validate_gpu_window({"event": "gpu_window", **window["gpu"]})
    if gpu["window_index"] != window["window_id"]:
        raise ValueError("GPU window index must match Scene window_id")
    minimum_gpu_observed = start - MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS
    maximum_gpu_observed = end + MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS
    for gpu_id in gpu["samples"][0]["gpus"]:
        observed = [
            sample["gpus"][gpu_id]["observed_monotonic"]
            for sample in gpu["samples"]
        ]
        if any(
            value < minimum_gpu_observed or value > maximum_gpu_observed
            for value in observed
        ):
            raise ValueError("GPU sample falls outside its monotonic window")
        if any(current <= previous for previous, current in zip(observed, observed[1:])):
            raise ValueError("GPU sample timestamps must be strictly increasing")
    rate = _number(window["items_per_second"], "items_per_second")
    expected_rate = window["counts"]["completed_items"] / elapsed
    if not math.isclose(rate, expected_rate, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("items_per_second does not match completed items")
    return window


def _require_zero(counts, key, label=None):
    if counts[key] != 0:
        raise ValueError(f"{label or key} must be zero")


def _validate_aggregate_audit(audit):
    audit = _mapping(audit, "aggregate audit")
    if audit.get("status") != "equivalent":
        raise ValueError("aggregate audit status must be equivalent")
    sources = _mapping(audit.get("sources"), "aggregate audit sources")
    if set(sources) != AGGREGATE_SOURCES:
        raise ValueError(
            "aggregate audit sources must be exactly wd, ram, scene, user"
        )
    for source in sorted(AGGREGATE_SOURCES):
        source_result = _mapping(
            sources[source], f"aggregate audit source {source}",
        )
        if source_result.get("equivalent") is not True:
            raise ValueError(f"aggregate audit source {source} is not equivalent")
    return audit


def finalize_scene_measurement(*, windows, measurement_start_monotonic,
                               measurement_end_monotonic, monitor_snapshot,
                               aggregate_audit, role="candidate"):
    """Validate one complete measurement and apply its role-specific bubble gate."""
    if role not in {"baseline", "candidate", "final"}:
        raise ValueError("measurement role must be baseline, candidate, or final")
    if not isinstance(windows, Sequence) or isinstance(windows, (str, bytes)):
        raise ValueError("windows must be a sequence")
    if len(windows) != MEASUREMENT_WINDOWS:
        raise ValueError("measurement requires exactly 20 complete windows")
    schemas = {
        window.get("schema")
        for window in windows
        if isinstance(window, Mapping)
    }
    if len(schemas) != 1:
        raise ValueError("measurement windows must use one schema")
    receipt_backed = schemas == {RECEIPT_WINDOW_SCHEMA}
    validator = (
        validate_scene_receipt_window
        if receipt_backed
        else validate_scene_pipeline_window
    )
    validated = [validator(window) for window in windows]
    ids = [window["window_id"] for window in validated]
    if ids != list(range(1, MEASUREMENT_WINDOWS + 1)):
        raise ValueError("window ids must be exactly 1 through 20")
    for previous, current in zip(validated, validated[1:]):
        if not math.isclose(
            previous["monotonic"]["end"], current["monotonic"]["start"],
            rel_tol=0.0, abs_tol=1e-6,
        ):
            raise ValueError("measurement windows must be contiguous")
    if receipt_backed:
        receipt_sequences = [
            receipt["seq"]
            for window in validated
            for receipt in window["receipts"]
        ]
        if any(
            current != previous + 1
            for previous, current in zip(
                receipt_sequences, receipt_sequences[1:]
            )
        ):
            raise ValueError(
                "measurement receipt sequences must be consecutive"
            )

    start = _number(measurement_start_monotonic, "measurement start")
    end = _number(measurement_end_monotonic, "measurement end")
    first_start = validated[0]["monotonic"]["start"]
    final_end = validated[-1]["monotonic"]["end"]
    if abs(start - first_start) > MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS:
        raise ValueError("measurement start must align within 500 milliseconds")
    if abs(end - final_end) > MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS:
        raise ValueError("measurement end must align within 500 milliseconds")
    elapsed = end - start
    if elapsed < 300.0:
        raise ValueError("measurement is shorter than 300 seconds")
    if elapsed > 300.5:
        raise ValueError("measurement must span 300 seconds without extension")

    monitor = _mapping(monitor_snapshot, "monitor_snapshot")
    for key in ("aligned_samples", "accepted_samples"):
        if _number(monitor.get(key), f"monitor {key}", integer=True) != MEASUREMENT_PAIRS:
            raise ValueError("measurement requires exactly 300 paired samples")
    failure_fields = {
        "rejected_samples": "rejected samples",
        "missing_samples": "missing samples",
        "shutdown_samples": "shutdown samples",
        "partial_window_samples": "partial window samples",
    }
    for key, label in failure_fields.items():
        if _number(monitor.get(key), f"monitor {key}", integer=True) != 0:
            raise ValueError(f"measurement contains {label}")
    if monitor.get("monitor_failed") is not False:
        raise ValueError("monitor failure invalidates measurement")
    if monitor.get("measurement_complete") is not True:
        raise ValueError("monitor measurement is incomplete")
    monitor_start = _number(
        monitor.get("measurement_start_monotonic"),
        "monitor measurement start",
    )
    if not math.isclose(
        monitor_start, start, rel_tol=0.0,
        abs_tol=MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS,
    ):
        raise ValueError(
            "monitor measurement start must align within 500 milliseconds"
        )
    monitor_end = _number(
        monitor.get("measurement_end_monotonic"),
        "monitor measurement end",
    )
    if not math.isclose(
        monitor_end, end, rel_tol=0.0,
        abs_tol=MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS,
    ):
        raise ValueError(
            "monitor measurement end must align within 500 milliseconds"
        )

    samples = [sample for window in validated for sample in window["gpu"]["samples"]]
    if len(samples) != MEASUREMENT_PAIRS:
        raise ValueError("measurement requires exactly 300 accepted GPU pairs")
    indexes = [sample["sample_index"] for sample in samples]
    if indexes != list(range(1, MEASUREMENT_PAIRS + 1)):
        raise ValueError("GPU sample indexes must be exactly 1 through 300")
    if any(sample["pairing_skew_ms"] > MAXIMUM_PAIRING_SKEW_MS for sample in samples):
        raise ValueError("GPU pairing skew exceeds 500 milliseconds")
    pair_times = [
        max(
            gpu["observed_monotonic"]
            for gpu in sample["gpus"].values()
        )
        for sample in samples
    ]
    first_interval = pair_times[0] - monitor_start
    if not (
        MINIMUM_SAMPLE_INTERVAL_SECONDS
        <= first_interval
        <= MAXIMUM_SAMPLE_INTERVAL_SECONDS
    ):
        raise ValueError(
            "first GPU pair must preserve measurement start cadence"
        )
    if any(
        not MINIMUM_SAMPLE_INTERVAL_SECONDS
        <= current - previous
        <= MAXIMUM_SAMPLE_INTERVAL_SECONDS
        for previous, current in zip(pair_times, pair_times[1:])
    ):
        raise ValueError("GPU samples must preserve one-second cadence")
    final_sample_lag = end - pair_times[-1]
    if not 0.0 <= final_sample_lag <= MAXIMUM_CONTROLLER_SNAPSHOT_DRIFT_SECONDS:
        raise ValueError(
            "final GPU pair must align within 500 milliseconds"
        )

    both_idle = sum(window["gpu"]["both_idle_samples"] for window in validated)
    if role != "baseline" and both_idle != 0:
        raise ValueError("both_idle_samples must be zero")
    for window in validated:
        counts = window["counts"]
        if receipt_backed:
            completed = counts["completed_items"]
            if counts["scene_rows"] != completed * 25:
                raise ValueError(
                    "each completed item must persist exactly 25 Scene rows"
                )
            for key in (
                "source_store_items", "signature_items", "checkpoint_items",
            ):
                if counts[key] != completed:
                    raise ValueError(
                        f"{key} must align with completed items"
                    )
            continue
        for key, label in (
            ("errors", "errors"),
            ("retries", "retries"),
            ("oom_errors", "oom errors"),
            ("persistence_failures", "persistence failures"),
            ("transport_retries", "transport retries"),
            ("telemetry_failures", "telemetry failures"),
        ):
            _require_zero(counts, key, label)
        completed = counts["completed_items"]
        if counts["scene_rows"] != completed * 25:
            raise ValueError("each completed item must persist exactly 25 Scene rows")
        if counts["source_store_items"] != completed:
            raise ValueError("source-store item count must align with completed items")
        if counts["signature_items"] != completed:
            raise ValueError("signature item count must align with completed items")
        if counts["checkpoint_items"] != completed:
            raise ValueError("checkpoint item count must align with completed items")
    _validate_aggregate_audit(aggregate_audit)

    median_rate = statistics.median(
        window["items_per_second"] for window in validated
    )
    return {
        "schema": MEASUREMENT_SCHEMA,
        "status": (
            "measured_with_bubbles"
            if both_idle
            else "passed"
        ),
        "accepted_pairs": MEASUREMENT_PAIRS,
        "complete_windows": MEASUREMENT_WINDOWS,
        "elapsed_seconds": round(elapsed, 3),
        "median_items_per_second": round(float(median_rate), 6),
        "both_idle_samples": both_idle,
    }


def build_scene_cycle_file_ids(seed_file_ids, *, target_items):
    """Build the fixed declared target by cycling one unique numeric seed."""
    if not isinstance(seed_file_ids, Sequence) or isinstance(
        seed_file_ids, (str, bytes)
    ):
        raise ValueError("seed_file_ids must be a sequence")
    seed = tuple(
        _positive_int(value, "seed file id") for value in seed_file_ids
    )
    if not seed:
        raise ValueError("seed_file_ids must not be empty")
    if len(seed) != len(set(seed)):
        raise ValueError("seed_file_ids must be unique")
    target_items = _positive_int(target_items, "target_items")
    return tuple(seed[index % len(seed)] for index in range(target_items))


def build_scene_campaign_contract(
    *, campaign_id, seed_file_ids, gpu_warmup_items,
    verified_items_per_second, throughput_evidence, bindings,
):
    """Freeze workload math and immutable identities before baseline."""
    campaign_id = str(campaign_id).strip()
    if not campaign_id:
        raise ValueError("campaign_id is required")
    warmup = _positive_int(gpu_warmup_items, "gpu_warmup_items")
    rate = _number(verified_items_per_second, "verified_items_per_second")
    if rate <= 0:
        raise ValueError("verified Scene throughput evidence is required")
    evidence = dict(_mapping(throughput_evidence, "throughput_evidence"))
    if set(evidence) != {"path", "sha256", "field", "value"}:
        raise ValueError("throughput evidence fields are incomplete")
    _digest_text(evidence["sha256"], "throughput evidence sha256")
    if not str(evidence["path"]).strip() or not str(evidence["field"]).strip():
        raise ValueError("throughput evidence path and field are required")
    evidence_rate = _number(evidence["value"], "throughput evidence value")
    if not math.isclose(rate, evidence_rate, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("throughput evidence numeric value does not match")
    binding_map = dict(_mapping(bindings, "bindings"))
    if not binding_map:
        raise ValueError("campaign bindings are required")

    seed = tuple(_positive_int(value, "seed file id") for value in seed_file_ids)
    if not seed or len(seed) != len(set(seed)):
        raise ValueError("seed file IDs must be nonempty and unique")
    ceiling = math.ceil(max(1.0, rate) * 8)
    target_count = warmup + math.ceil(ceiling * 300) + MAX_INFLIGHT_ITEMS
    target = build_scene_cycle_file_ids(seed, target_items=target_count)
    contract = {
        "schema": "scene_performance_campaign.v1",
        "campaign_id": campaign_id,
        "gpu_warmup_items": warmup,
        "verified_items_per_second": rate,
        "throughput_evidence": evidence,
        "campaign_throughput_ceiling": ceiling,
        "max_inflight_items": MAX_INFLIGHT_ITEMS,
        "target_count": target_count,
        "seed_file_ids": seed,
        "target_file_ids": target,
        "seed_digest": _digest(seed),
        "target_digest": _digest(target),
        "ordered_resource_keys": RESOURCE_KEYS,
        "ordered_resource_digest": _digest(RESOURCE_KEYS),
        "bindings": binding_map,
    }
    contract["contract_digest"] = _digest(contract)
    return contract

def scene_resource_rank(candidate, baseline):
    """Return the fixed lexicographic resource-cost tuple."""
    candidate = _mapping(candidate, "candidate resources")
    baseline = _mapping(baseline, "baseline resources")
    if set(candidate) != set(RESOURCE_KEYS) or set(baseline) != set(RESOURCE_KEYS):
        raise ValueError("effective resource keys must match the fixed order")
    candidate_values = tuple(_positive_int(
        candidate[key], f"candidate {key}",
    ) for key in RESOURCE_KEYS)
    baseline_values = tuple(_positive_int(
        baseline[key], f"baseline {key}",
    ) for key in RESOURCE_KEYS)
    scaled_cost = sum(
        math.ceil(value * 1_000_000 / base)
        for value, base in zip(candidate_values, baseline_values)
    )
    changed = sum(
        value != base for value, base in zip(candidate_values, baseline_values)
    )
    return (scaled_cost, changed, *candidate_values)


def compare_scene_performance_runs(*, baseline, candidates, final):
    """Compatibility name with a fail-closed, Path-only manifest boundary."""
    from scripts.scene_performance_artifacts import (
        compare_scene_performance_manifests,
    )

    return compare_scene_performance_manifests(
        baseline_manifest=baseline,
        candidate_manifests=candidates,
        final_manifest=final,
    )
