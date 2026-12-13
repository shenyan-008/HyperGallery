# PURPOSE: Execute one externally authorized isolated Scene performance campaign.
# WHEN: Run baseline, candidate, or final Scene measurements after the P100 user gate.
# MAINTAIN: Compose canonical scratch, inference, monitor, receipt, evidence, and manifest APIs.
# DO NOT: Accept synthetic authority, use configured profile databases, persist credentials, or inspect media.
"""Dedicated fail-closed Scene performance campaign CLI."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time

from scripts.scene_scratch_authorization import (
    load_scene_scratch_authorization,
    verify_scene_formal_runtime_binding,
)


NEEDS_JUDGMENT_EXIT = 30
FORMAL_AUTHORIZATION_TYPE = "user-approved-p100"


def open_scene_scratch_runtime(**kwargs):
    """Import the scratch owner only after formal authority is verified."""
    from scripts.scene_pipeline_scratch import open_scene_scratch_runtime as open_runtime

    return open_runtime(**kwargs)


@contextmanager
def _temporary_environment(values):
    previous = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            os.environ[key] = str(value)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _load_source_universe(authorization) -> dict:
    """Load numeric/path metadata through one query-only files database."""
    if authorization.runtime["input_mode"] not in {
        "campaign-bound-original",
        "campaign-bound-thumbnail",
    }:
        raise ValueError("formal Scene input mode is not campaign-bound")
    source_root = Path(authorization.runtime["source_root"]["path"])
    if not source_root.is_absolute() or not source_root.is_dir():
        raise ValueError("formal Scene source root is invalid")
    source_root = source_root.resolve(strict=True)
    database = Path(authorization.campaign.source_files_database).resolve(
        strict=True
    )
    connection = sqlite3.connect(
        f"{database.as_uri()}?mode=ro",
        uri=True,
    )
    try:
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute(
            "SELECT id,relative_path,extension,file_type FROM files "
            "WHERE is_excluded=0 AND file_type='image' ORDER BY id"
        ).fetchall()
    finally:
        connection.close()
    universe = {}
    for file_id, relative_path, extension, file_type in rows:
        if (
            isinstance(file_id, bool)
            or not isinstance(file_id, int)
            or file_id <= 0
            or not isinstance(relative_path, str)
            or not relative_path.strip()
        ):
            raise ValueError("formal source database contains invalid metadata")
        relative = Path(relative_path.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("formal source relative path escapes its root")
        absolute = (source_root / relative).resolve(strict=False)
        try:
            absolute.relative_to(source_root)
        except ValueError as exc:
            raise ValueError(
                "formal source relative path escapes its root"
            ) from exc
        if file_id in universe:
            raise ValueError("formal source database contains duplicate IDs")
        universe[file_id] = (
            str(absolute),
            relative_path,
            str(extension or ""),
            str(file_type),
        )
    targets = tuple(authorization.campaign.target_file_ids)
    if not universe or not set(targets) <= set(universe):
        raise ValueError("formal campaign targets are absent from source files")
    available_digest = hashlib.sha256(
        json.dumps(
            tuple(universe),
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    if available_digest != authorization.campaign.available_file_ids_digest:
        raise ValueError("formal source universe available-ID digest drifted")
    return universe


def _pipeline_snapshot(state, *, observed_monotonic):
    from services.local_runner import _scene_pipeline_snapshot

    return _scene_pipeline_snapshot(
        state,
        observed_monotonic=observed_monotonic,
    )


def _aggregate_snapshot(service, *, fresh):
    from services.local_runner import _scene_aggregate_snapshot

    return _scene_aggregate_snapshot(service, fresh=fresh)


def _fixed_gpu_window_bounds(event):
    """Return the exact 15-second grid carried by fixed-rate GPU evidence."""
    samples = event.get("samples") if isinstance(event, dict) else None
    if not isinstance(samples, list) or len(samples) != 15:
        raise RuntimeError("formal GPU window has no complete fixed-rate grid")
    scheduled = []
    sequences = []
    for sample in samples:
        timing = sample.get("fixed_rate") if isinstance(sample, dict) else None
        if (
            not isinstance(timing, dict)
            or timing.get("schema") != "p100_fixed_rate_timing.v1"
        ):
            raise RuntimeError("formal GPU window lacks fixed-rate evidence")
        sequence = timing.get("sequence")
        value = timing.get("scheduled_monotonic")
        if (
            isinstance(sequence, bool) or not isinstance(sequence, int)
            or sequence < 1 or isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise RuntimeError("formal GPU fixed-rate evidence is invalid")
        sequences.append(sequence)
        scheduled.append(float(value))
    if sequences != list(range(sequences[0], sequences[0] + 15)):
        raise RuntimeError("formal GPU fixed-rate sequence is not contiguous")
    if any(abs(current - previous - 1.0) > 1e-6
           for previous, current in zip(scheduled, scheduled[1:])):
        raise RuntimeError("formal GPU fixed-rate grid drifted")
    return scheduled[0] - 1.0, scheduled[-1]


def _receipt_window_document(batch):
    fields = (
        "seq", "phase", "commit_monotonic", "file_ids", "row_count",
        "batch_digest",
    )
    if not isinstance(batch, dict) or any(key not in batch for key in fields):
        raise RuntimeError("formal Scene batch receipt is incomplete")
    return {key: batch[key] for key in fields}


def _build_receipt_windows(gpu_windows, batches):
    from scripts.scene_pipeline_performance import build_scene_receipt_window

    measurement_receipts = [
        _receipt_window_document(batch)
        for batch in batches
        if isinstance(batch, dict) and batch.get("phase") == "measurement"
    ]
    assigned = []
    windows = []
    for specification in gpu_windows:
        start = float(specification["start_monotonic"])
        end = float(specification["end_monotonic"])
        receipts = [
            receipt
            for receipt in measurement_receipts
            if start < float(receipt["commit_monotonic"]) <= end
        ]
        assigned.extend(receipts)
        windows.append(build_scene_receipt_window(
            window_id=int(specification["window_id"]),
            start_monotonic=start,
            end_monotonic=end,
            receipts=receipts,
            gpu_window=specification["gpu_window"],
        ))
    if assigned != measurement_receipts:
        raise RuntimeError(
            "formal Scene measurement receipt falls outside GPU windows"
        )
    return windows


def _close_measurement_boundary(
    *,
    event,
    gate,
    recorder,
):
    """Linearize the exact 300-pair boundary before any drain commit."""
    cumulative = event.get("cumulative") or {}
    measurement_end = cumulative.get("measurement_end_monotonic")
    if (
        not isinstance(measurement_end, (int, float))
        or isinstance(measurement_end, bool)
    ):
        raise RuntimeError("final GPU window has no measurement end")
    gate.stop()
    execution = recorder.begin_phase("drain")
    if execution is None:
        execution = recorder.snapshot()
    return {"scene_execution_boundary": execution}


def _worker_environment(authorization) -> dict[str, str]:
    runtime = authorization.runtime
    execution = runtime["execution_config"]
    resources = execution["resources"]
    return {
        "AISMART_GPU_PROCESS_TRANSPORT": execution["transport"],
        "AISMART_GPU_PROCESS_WORKER_URLS": ",".join(
            execution["worker_endpoints"]
        ),
        "AISMART_SOURCE_READ_MODE": execution["source_read_mode"],
        "AISMART_SOURCE_READ_WORKERS": resources[
            "source_read_workers"
        ],
        "AISMART_SOURCE_PREFETCH_FILES": resources[
            "source_prefetch_files"
        ],
        "AISMART_SOURCE_PREFETCH_MB": resources[
            "source_prefetch_mb"
        ],
        "AISMART_SCENE_BATCH": resources["scene_batch_size"],
    }


def _preflight_workers(authorization) -> dict:
    from services import converge_run, gpu_remote_inference

    runtime = gpu_remote_inference.preflight(["scene"])
    expected_endpoints = set(authorization.runtime["worker_endpoints"])
    targets = tuple(runtime.get("targets") or ())
    if (
        len(targets) < 1
        or {target.get("endpoint") for target in targets}
        != expected_endpoints
        or runtime.get("workload_hashes", {}).get("scene")
        != authorization.runtime["worker_scene_config_hash"]
    ):
        raise RuntimeError("formal Scene Worker binding mismatch")
    resources = authorization.runtime["effective_resources"]
    expected_deployments = {
        value["endpoint"]: {
            key: value[key]
            for key in (
                "worker_id",
                "release",
                "image_digest",
                "model_version",
            )
        }
        for value in authorization.runtime["worker_deployments"]
    }
    if any(
        target.get("worker_identity")
        != expected_deployments.get(target.get("endpoint"))
        for target in targets
    ):
        raise RuntimeError(
            "formal Scene Worker deployment identity mismatch"
        )
    if (
        resources["remote_queue_depth"]
        != gpu_remote_inference.recommended_queue_depth(["scene"])
        or resources["source_read_workers"]
        != max(1, min(8, converge_run._source_reader_count()))
        or resources["scene_batch_size"]
        != converge_run._scene_batch_size()
        or any(
            target.get("request_capacity")
            != resources["worker_max_concurrent"]
            for target in targets
        )
    ):
        raise RuntimeError("formal Scene Worker resource binding mismatch")
    return runtime


def _execution_contract(authorization) -> dict:
    runtime = authorization.runtime
    return {
        "repository_head": runtime["repository"]["head"],
        "artifact_digest": runtime["artifact"]["sha256"],
        "config_sha256": runtime["config"]["sha256"],
        "config_digest": runtime["config"]["canonical_digest"],
        "worker_model_digest": runtime["worker_model_digest"],
        "effective_resources": dict(runtime["effective_resources"]),
    }


def _state_failure_counts(state, monitor_snapshot) -> dict:
    from scripts.scene_pipeline_performance import FAILURE_COUNT_KEYS

    metrics = state.get("scene_pipeline_timings") or {}
    values = {
        "errors": int(metrics.get("errors", state.get("errors", 0))),
        "retries": int(metrics.get("retries", 0)),
        "oom_errors": int(metrics.get("oom_errors", 0)),
        "monitor_failures": int(bool(
            monitor_snapshot.get("monitor_failed")
            or monitor_snapshot.get("reader_error")
            or monitor_snapshot.get("consumer_error")
        )),
        "telemetry_failures": int(metrics.get("telemetry_failures", 0)),
        "persistence_failures": int(
            metrics.get("persistence_failures", 0)
        ),
        "aggregate_divergence": 0,
    }
    if set(values) != set(FAILURE_COUNT_KEYS):
        raise RuntimeError("formal Scene failure counters are incomplete")
    return values


def _add_secondary(primary, secondary, label):
    if secondary is None:
        return primary
    if primary is None:
        return secondary
    primary.add_note(f"{label}: {type(secondary).__name__}: {secondary}")
    return primary


def _formal_input_overrides(
    processing_settings,
    scene_input_source: str,
) -> dict[str, str]:
    if scene_input_source not in {
        processing_settings.INPUT_ORIGINAL,
        processing_settings.INPUT_THUMBNAIL,
    }:
        raise ValueError("formal Scene input source is invalid")
    overrides = {
        dimension: processing_settings.INPUT_ORIGINAL
        for dimension in processing_settings.DIMENSION_INPUT_DEFAULTS
    }
    overrides["scene"] = scene_input_source
    return overrides


def _write_needs_judgment(
    scratch_runtime,
    *,
    reason,
    state,
    diagnostics=None,
) -> Path:
    path = Path(scratch_runtime.run_root) / "needs-judgment.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="ascii"))
        if existing.get("status") != "needs_judgment":
            raise RuntimeError("existing failure evidence is not needs_judgment")
        return path
    document = {
        "schema": (
            "scene_campaign_needs_judgment.v2"
            if diagnostics is not None
            else "scene_campaign_needs_judgment.v1"
        ),
        "status": "needs_judgment",
        "reason": f"{type(reason).__name__}: {reason}",
        "observed_at_unix": time.time(),
        "state": {
            "done": int(state.get("done", 0)),
            "success": int(state.get("success", 0)),
            "errors": int(state.get("errors", 0)),
            "fatal_error": state.get("fatal_error"),
        },
    }
    if diagnostics is not None:
        if not isinstance(diagnostics, dict):
            raise TypeError("needs_judgment diagnostics must be a mapping")
        document["diagnostics"] = diagnostics
    payload = json.dumps(
        document,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    if path.read_bytes() != payload:
        raise RuntimeError("needs_judgment evidence write verification failed")
    return path


def _run_formal_phases(
    prefix,
    universe,
    state,
    scene_runner,
    kwargs,
    recorder,
    *,
    authorization,
    scratch_runtime,
):
    from scripts.p100_gpu_activity_monitor import DmonStreamMonitor
    from services import converge_run, processing_settings

    execution_config = authorization.runtime["execution_config"]
    scene_input_source = execution_config["scene_input_source"]
    measurement_config = execution_config["measurement"]
    cleanup_config = execution_config["cleanup"]
    measurement_pairs = int(measurement_config["paired_samples"])
    window_samples = int(measurement_config["window_samples"])
    warmup_count = int(
        authorization.campaign.document["gpu_warmup_items"]
    )
    if warmup_count <= 0 or warmup_count >= len(prefix):
        raise RuntimeError("formal Scene campaign has invalid warmup work")

    recorder.begin_phase("warmup")
    source_token = processing_settings.set_runtime_dimension_input_sources(
        _formal_input_overrides(processing_settings, scene_input_source)
    )
    try:
        from services import signatures

        if (
            signatures.SCENE_STORAGE_TOP_K
            != execution_config["scene_top_k"]
            or kwargs.get("scene_performance_telemetry")
            is not execution_config["require_complete_timings"]
        ):
            raise RuntimeError(
                "formal Scene code differs from its execution config"
            )
        current_signature = signatures.scene_signature()
        scene_kwargs = {
            **kwargs,
            "scene_input_source": scene_input_source,
        }
        scene_runner(
            prefix[:warmup_count],
            universe,
            state,
            **scene_kwargs,
        )
    finally:
        processing_settings.reset_runtime_dimension_input_sources(
            source_token
        )
    if (
        int(state.get("success", 0)) != warmup_count
        or int(state.get("errors", 0)) != 0
        or state.get("fatal_error")
    ):
        raise RuntimeError("formal Scene warmup did not complete exactly")

    gate = converge_run.create_scene_scheduling_gate()
    boundary = {}

    def state_snapshot():
        return converge_run.snapshot_scene_run_state(state)

    def close_boundary(event):
        result = _close_measurement_boundary(
            event=event,
            gate=gate,
            recorder=recorder,
        )
        boundary.update(result)
        return result

    from services.local_runner import _resolve_monitor_gpu_ids

    try:
        monitor_gpu_ids = _resolve_monitor_gpu_ids(
            os.environ.get("AISMART_P100_GPU_IDS", ""),
            authorization.runtime["monitor_ssh_target"],
        )
    except Exception:
        monitor_gpu_ids = (0, 1)
    monitor = DmonStreamMonitor(
        authorization.runtime["monitor_ssh_target"],
        gpu_ids=monitor_gpu_ids,
        window_samples=window_samples,
        delay=1,
        measurement_samples=measurement_pairs,
        sample_interval_seconds=measurement_config[
            "sample_interval_seconds"
        ],
        synchronize_measurement=measurement_config["synchronize"],
        measurement_complete_sink=close_boundary,
        measurement_start_timeout_seconds=measurement_config[
            "start_timeout_seconds"
        ],
        fixed_rate=True,
    )
    worker_error = []
    measurement_ready = threading.Event()

    def run_measurement_and_drain():
        token = processing_settings.set_runtime_dimension_input_sources(
            _formal_input_overrides(processing_settings, scene_input_source)
        )
        try:
            scene_runner(
                prefix[warmup_count:],
                universe,
                state,
                scheduling_gate=gate,
                measurement_ready_event=measurement_ready,
                **scene_kwargs,
            )
        except BaseException as exc:
            worker_error.append(exc)
        finally:
            processing_settings.reset_runtime_dimension_input_sources(token)

    worker = threading.Thread(
        target=run_measurement_and_drain,
        name="formal-scene-campaign",
        daemon=True,
    )
    gpu_windows = []
    windows = []
    measurement_start = None
    primary = None
    failure_phase = None
    monitor_snapshot = {}
    first_failure_monitor_snapshot = {}
    monitor_started = False
    try:
        worker.start()
        if not measurement_ready.wait(
            timeout=float(measurement_config["start_timeout_seconds"])
        ):
            raise RuntimeError(
                "formal Scene pipeline did not reach measurement readiness"
            )
        monitor.start()
        monitor_started = True
        start_deadline = (
            time.monotonic()
            + float(measurement_config["start_timeout_seconds"])
        )
        while measurement_start is None:
            for event in monitor.drain_events():
                if event.get("event") == "gpu_sample_rejected":
                    raise RuntimeError("formal GPU sample was rejected")
                if event.get("event") == "gpu_window":
                    raise RuntimeError(
                        "formal GPU window arrived before its start boundary"
                    )
                if event.get("event") != "gpu_measurement_started":
                    continue
                if measurement_start is not None:
                    raise RuntimeError(
                        "formal GPU measurement start was emitted twice"
                    )
                measurement_start = float(
                    event["measurement_start_monotonic"]
                )
            monitor_snapshot = monitor.snapshot()
            if monitor.unexpected_exit():
                raise RuntimeError("formal Scene GPU monitor failed")
            if (
                measurement_start is None
                and time.monotonic() >= start_deadline
            ):
                raise RuntimeError(
                    "formal Scene GPU measurement did not start in time"
                )
            if measurement_start is None:
                time.sleep(0.05)
        recorder.set_measurement_end_monotonic(
            measurement_start
            + measurement_pairs
            * float(measurement_config["sample_interval_seconds"])
        )
        recorder.begin_phase("measurement")
        while True:
            for event in monitor.drain_events():
                if event.get("event") == "gpu_sample_rejected":
                    raise RuntimeError("formal GPU sample was rejected")
                if event.get("event") == "gpu_measurement_started":
                    raise RuntimeError(
                        "formal GPU measurement start was emitted twice"
                    )
                if event.get("event") != "gpu_window":
                    continue
                if measurement_start is None:
                    raise RuntimeError(
                        "formal Scene window has no start boundary"
                    )
                window_id = len(gpu_windows) + 1
                window_start, window_end = _fixed_gpu_window_bounds(event)
                expected_start = (
                    measurement_start if not gpu_windows
                    else float(gpu_windows[-1]["end_monotonic"])
                )
                if abs(window_start - expected_start) > 1e-6:
                    raise RuntimeError("formal GPU windows are not contiguous")
                gpu_window = {
                    key: event[key]
                    for key in (
                        "event",
                        "window_index",
                        "aligned_samples",
                        "both_idle_samples",
                        "samples",
                    )
                }
                gpu_windows.append({
                    "window_id": window_id,
                    "start_monotonic": window_start,
                    "end_monotonic": window_end,
                    "gpu_window": gpu_window,
                })
                if (
                    authorization.role != "baseline"
                    and int(gpu_window["both_idle_samples"]) != 0
                ):
                    raise RuntimeError(
                        "formal Scene measurement contains a GPU bubble"
                    )
            monitor_snapshot = monitor.snapshot()
            if monitor.unexpected_exit():
                raise RuntimeError("formal Scene GPU monitor failed")
            if (
                monitor_snapshot.get("measurement_complete") is True
                and len(gpu_windows) == measurement_pairs // window_samples
                and boundary
            ):
                break
            if not worker.is_alive():
                if worker_error:
                    raise worker_error[0]
                raise RuntimeError(
                    "formal Scene campaign exhausted before 300 samples"
                )
            time.sleep(0.05)
    except BaseException as exc:
        primary = exc
        try:
            first_failure_monitor_snapshot = dict(monitor.snapshot())
        except BaseException as snapshot_error:
            primary = _add_secondary(
                primary,
                snapshot_error,
                "first failure monitor snapshot failed",
            )
        try:
            failure_phase = recorder.snapshot().get("phase")
        except BaseException as phase_error:
            primary = _add_secondary(
                primary,
                phase_error,
                "failure phase snapshot failed",
            )
    if not boundary:
        gate.stop()
        try:
            if recorder.snapshot()["phase"] == "measurement":
                recorder.begin_phase("drain")
        except BaseException as exc:
            primary = _add_secondary(
                primary, exc, "drain transition failed"
            )
    if not gate.stop_and_wait(
        timeout=cleanup_config["safe_drain_timeout_seconds"]
    ):
        primary = _add_secondary(
            primary,
            RuntimeError("formal Scene accepted work exceeded drain timeout"),
            "drain timeout",
        )
    if worker.ident is not None:
        worker.join(timeout=cleanup_config["worker_join_timeout_seconds"])
        if worker.is_alive():
            primary = _add_secondary(
                primary,
                RuntimeError(
                    "formal Scene worker exceeded its bounded join timeout"
                ),
                "worker join timeout",
            )
    if worker_error:
        primary = _add_secondary(
            primary, worker_error[0], "Scene worker failed"
        )
    if monitor_started:
        try:
            monitor_snapshot = monitor.stop(
                timeout=cleanup_config["monitor_stop_timeout_seconds"]
            )
        except BaseException as exc:
            primary = _add_secondary(primary, exc, "monitor stop failed")
    if primary is not None:
        failure_state = state_snapshot()
        diagnostics = None
        try:
            diagnostics = {
                "failure_phase": str(failure_phase or "unknown"),
                "windows": list(windows),
                "monitor_snapshot": dict(monitor_snapshot),
                "first_failure_monitor_snapshot": dict(
                    first_failure_monitor_snapshot
                ),
                "post_stop_monitor_snapshot": dict(monitor_snapshot),
                "pipeline_snapshot": _pipeline_snapshot(
                    failure_state,
                    observed_monotonic=time.monotonic(),
                ),
                "aggregate_snapshot": _aggregate_snapshot(
                    scratch_runtime.aggregate_service,
                    fresh=True,
                ),
            }
            if gpu_windows:
                diagnostics["gpu_windows"] = list(gpu_windows)
        except BaseException as exc:
            primary = _add_secondary(
                primary,
                exc,
                "failure diagnostics snapshot failed",
            )
        try:
            _write_needs_judgment(
                scratch_runtime,
                reason=primary,
                state=failure_state,
                diagnostics=diagnostics,
            )
        except BaseException as exc:
            primary = _add_secondary(
                primary,
                exc,
                "needs_judgment evidence failed",
            )
        raise primary
    failures = _state_failure_counts(state, monitor_snapshot)
    if primary is None:
        try:
            windows = _build_receipt_windows(
                gpu_windows,
                recorder.batch_snapshot(),
            )
        except BaseException as exc:
            primary = exc
    if primary is not None:
        try:
            _write_needs_judgment(
                scratch_runtime,
                reason=primary,
                state=state_snapshot(),
            )
        except BaseException as exc:
            primary = _add_secondary(
                primary,
                exc,
                "needs_judgment evidence failed",
            )
        raise primary
    if (
        any(failures.values())
        or len(windows) != measurement_pairs // window_samples
        or monitor_snapshot.get("measurement_complete") is not True
    ):
        primary = RuntimeError(
            "formal Scene measurement failed its exact gate"
        )
        try:
            _write_needs_judgment(
                scratch_runtime,
                reason=primary,
                state=state_snapshot(),
            )
        except BaseException as exc:
            primary = _add_secondary(
                primary,
                exc,
                "needs_judgment evidence failed",
            )
        raise primary
    execution = recorder.snapshot()
    return {
        "consumed_file_ids": execution["committed_file_ids"],
        "windows": windows,
        "monitor_snapshot": monitor_snapshot,
        "measurement_start_monotonic": measurement_start,
        "measurement_end_monotonic": monitor_snapshot[
            "measurement_end_monotonic"
        ],
        "failure_counts": failures,
        "current_scene_signature": current_signature,
        "execution_boundary": boundary["scene_execution_boundary"],
    }


def _write_measurement_and_manifest(
    authorization,
    scratch_runtime,
    harness_result,
    phase_result,
) -> Path:
    from scripts.scene_performance_artifacts import (
        build_scene_performance_run_manifest,
        write_scene_manifest_exclusive,
    )
    from scripts.scene_pipeline_performance import finalize_scene_measurement

    seal = scratch_runtime.execution_seal
    phases = seal["phase_file_ids"]
    measured = tuple(phases["measurement"])
    measured_from_windows = sum(
        int(window["counts"]["completed_items"])
        for window in phase_result["windows"]
    )
    if (
        tuple(harness_result["consumed_file_ids"])
        != tuple(seal["committed_file_ids"])
        or measured_from_windows != len(measured)
    ):
        raise RuntimeError("formal Scene execution and telemetry differ")
    finalize_scene_measurement(
        windows=phase_result["windows"],
        measurement_start_monotonic=phase_result[
            "measurement_start_monotonic"
        ],
        measurement_end_monotonic=phase_result[
            "measurement_end_monotonic"
        ],
        monitor_snapshot=phase_result["monitor_snapshot"],
        aggregate_audit=scratch_runtime.aggregate_audit,
        role=authorization.role,
    )
    execution = {
        "scheduled_file_ids": list(measured),
        "consumed_items": len(measured),
        "completed_items": len(measured),
        "committed_file_ids": seal["committed_file_ids"],
        "warmup_file_ids": phases["warmup"],
        "measurement_file_ids": phases["measurement"],
        "drain_file_ids": phases["drain"],
        "execution_contract_digest": seal["execution_contract_digest"],
        "execution_seal_digest": seal["seal_digest"],
    }
    evidence = {
        "schema": "scene_performance_measurement_evidence.v1",
        "measurement_start_monotonic": phase_result[
            "measurement_start_monotonic"
        ],
        "measurement_end_monotonic": phase_result[
            "measurement_end_monotonic"
        ],
        "windows": phase_result["windows"],
        "monitor_snapshot": phase_result["monitor_snapshot"],
        "failure_counts": phase_result["failure_counts"],
        "execution": execution,
        "current_scene_signature": phase_result[
            "current_scene_signature"
        ],
    }
    evidence_path = (
        Path(scratch_runtime.evidence_directory)
        / f"{authorization.measurement_run_id}-measurement.json"
    )
    write_scene_manifest_exclusive(evidence_path, evidence)
    runtime = authorization.runtime
    selected = runtime["selected_candidate_manifest"]
    document = build_scene_performance_run_manifest(
        role=authorization.role,
        measurement_run_id=authorization.measurement_run_id,
        campaign_manifest=authorization.campaign_path,
        repository_root=Path(runtime["repository"]["path"]),
        artifact=Path(runtime["artifact"]["path"]),
        config=Path(runtime["config"]["path"]),
        input_file=Path(runtime["input"]["path"]),
        resources=Path(runtime["resources"]["path"]),
        baseline_resources=runtime["baseline_resources"],
        scratch_authorization=authorization.path,
        scratch_receipt=Path(scratch_runtime.receipt_path),
        measurement_evidence=evidence_path,
        selected_candidate_manifest=(
            None if selected is None else Path(selected["path"])
        ),
    )
    manifest_path = Path(scratch_runtime.manifest_path)
    write_scene_manifest_exclusive(manifest_path, document)
    expected = json.dumps(
        document,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"
    if manifest_path.read_bytes() != expected:
        raise RuntimeError("formal Scene manifest write verification failed")
    return manifest_path


def run_scene_performance_campaign(authorization_path: Path):
    """Run one exact, isolated, externally authorized Scene measurement."""
    if not isinstance(authorization_path, Path) or not authorization_path.is_absolute():
        raise ValueError("authorization must be an absolute Path")
    authorization = load_scene_scratch_authorization(authorization_path)
    if authorization.authorization_type != FORMAL_AUTHORIZATION_TYPE:
        raise ValueError("formal Scene runner requires user-approved-p100 authorization")
    verify_scene_formal_runtime_binding(
        authorization.runtime,
        actual_entrypoint=Path(__file__),
    )
    universe = _load_source_universe(authorization)
    state = {
        "running": True,
        "done": 0,
        "success": 0,
        "errors": 0,
        "fatal_error": None,
        "current_dimension": "",
        "status_text": "",
        "scene_pipeline_timings": {},
        "scene_telemetry_events": [],
    }
    phase_result = {}
    scratch = None
    try:
        with _temporary_environment(_worker_environment(authorization)):
            _preflight_workers(authorization)
            with open_scene_scratch_runtime(
                scratch_authorization=authorization.path,
            ) as scratch:
                from scripts.scene_pipeline_scratch import (
                    run_scene_scratch_harness,
                )

                def drive(*args):
                    result = _run_formal_phases(
                        *args,
                        authorization=authorization,
                        scratch_runtime=scratch,
                    )
                    phase_result.update(result)
                    return result["consumed_file_ids"]

                harness_result = run_scene_scratch_harness(
                    declared_file_ids=authorization.campaign.target_file_ids,
                    consume_items=authorization.campaign.target_count,
                    universe=universe,
                    state=state,
                    scratch_runtime=scratch,
                    batch_size=authorization.runtime[
                        "effective_resources"
                    ]["scene_batch_size"],
                    execution_contract=_execution_contract(authorization),
                    phase_driver=drive,
                )
        return _write_measurement_and_manifest(
            authorization,
            scratch,
            harness_result,
            phase_result,
        )
    except BaseException as exc:
        if scratch is not None:
            try:
                _write_needs_judgment(
                    scratch,
                    reason=exc,
                    state=state,
                )
            except BaseException as evidence_error:
                exc = _add_secondary(
                    exc,
                    evidence_error,
                    "needs_judgment evidence failed",
                )
        raise exc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorization", required=True)
    raw = list(sys.argv[1:] if argv is None else argv)
    authorization_flags = sum(
        item == "--authorization"
        or item.startswith("--authorization=")
        for item in raw
    )
    if authorization_flags != 1:
        parser.error("--authorization must be provided exactly once")
    args = parser.parse_args(raw)
    try:
        authorization_path = Path(args.authorization)
        manifest = run_scene_performance_campaign(authorization_path)
        role = load_scene_scratch_authorization(authorization_path).role
    except BaseException as exc:
        print(
            f"SCENE_CAMPAIGN=needs_judgment:{type(exc).__name__}:{exc}",
            flush=True,
        )
        return NEEDS_JUDGMENT_EXIT
    marker = "baseline_measured" if role == "baseline" else "passed"
    print(f"SCENE_CAMPAIGN={marker}:{manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
