# PURPOSE: Service-backed local profile runner for the unified CLI.
# WHEN: Run via python -m services.local_runner from cli.py supervise/process.
# MAINTAIN: Keep processing orchestration here, not in scripts/.
# DO NOT: Write source libraries or add one-off script behavior.
import argparse
import json
import os
from pathlib import Path
import sys
import time


NEEDS_JUDGMENT_EXIT = 30
TAG_DIMENSIONS = {"tags_wd", "tags_ram"}
GPU_MEASURED_DIMENSIONS = {"tags_wd", "tags_ram", "scene"}
FULL_RERUN_DIMENSIONS = {"tags_wd", "tags_ram", "scene"}
REPO_ROOT = Path(__file__).resolve().parents[1]


class _NeedsJudgment(RuntimeError):
    def __init__(self, failure):
        super().__init__(str(failure.get("reason", "needs_judgment")))
        self.failure = dict(failure)


def _configure_stdio():
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def _print_input_sources(state):
    print("input_sources=", state.get("input_sources", {}), flush=True)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run local gallery convergence through services.")
    parser.add_argument("--profile", default="local")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--scope", default="stale_missing", choices=["stale_missing", "stale", "all"])
    parser.add_argument("--dim", action="append", default=[])
    parser.add_argument("--resume-key", default=None)
    parser.add_argument("--change-key", default=None)
    parser.add_argument("--read-order", default="path")
    parser.add_argument("--source-read-mode", default=os.environ.get("AISMART_SOURCE_READ_MODE", "parallel"))
    parser.add_argument("--source-read-workers", type=int, default=0)
    parser.add_argument("--target-limit", type=int, default=0)
    parser.add_argument("--gpu-monitor-ssh", default=None)
    parser.add_argument("--gpu-ids", default=os.environ.get("AISMART_P100_GPU_IDS", ""))
    parser.add_argument("--gpu-window-seconds", type=int, default=15)
    parser.add_argument("--gpu-warmup-items", type=int, default=0)
    parser.add_argument("--measurement-seconds", type=int, default=0)
    parser.add_argument("--max-both-idle-samples", type=int, default=300)
    parser.add_argument("--evidence-jsonl", default=None)
    parser.add_argument("--full-rerun-manifest", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _configure(args):
    from services import source_read_policy

    os.environ["AISMART_PROFILE"] = args.profile
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")
    mode = source_read_policy.normalize_mode(args.source_read_mode)
    source_read_policy.validate_read_order(mode, args.read_order)
    os.environ["AISMART_SOURCE_READ_MODE"] = mode
    if args.source_read_workers:
        os.environ["AISMART_SOURCE_READ_WORKERS"] = str(args.source_read_workers)
    if args.target_limit and args.target_limit > 0:
        os.environ["AISMART_TAG_TARGET_LIMIT"] = str(args.target_limit)
    if mode in ("leaf-serial", "read-once-fanout"):
        os.environ["AISMART_CONVERGE_CONCURRENT"] = "0"
    if args.limit and args.limit > 0:
        os.environ["AISMART_CONVERGE_LIMIT"] = str(args.limit)
    return mode


def _resolve_monitor_gpu_ids(raw: str, ssh_target) -> tuple[int, ...]:
    """Resolve the GPU set for the activity monitor.

    A pinned comma-separated list via --gpu-ids or AISMART_P100_GPU_IDS wins.
    Otherwise the set adapts to every GPU the remote host reports.
    """
    raw = str(raw or "").strip()
    if raw:
        values = [int(value) for value in raw.split(",") if str(value).strip()]
        if not values or any(value < 0 for value in values):
            raise ValueError(f"invalid GPU id list: {raw!r}")
        return tuple(dict.fromkeys(values))
    if not ssh_target:
        raise ValueError("GPU monitoring requires a remote SSH target")
    import subprocess

    completed = subprocess.run(
        ["ssh", ssh_target, "nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=30,
    )
    values = [
        int(line.strip())
        for line in completed.stdout.splitlines()
        if str(line).strip().isdigit()
    ]
    if not values:
        raise RuntimeError("remote nvidia-smi reported no GPU indexes")
    return tuple(sorted(values))


def _evaluate_tag_gate(*, success, start_success, elapsed_seconds, activity,
                       measurement_seconds, max_both_idle_samples):
    aligned = int((activity or {}).get("aligned_samples", 0))
    both_idle = int((activity or {}).get("both_idle_samples", 0))
    elapsed = float(elapsed_seconds)
    throughput = (
        max(0, int(success) - int(start_success)) / elapsed
        if elapsed > 0.0 else 0.0
    )
    result = {
        "aligned_samples": aligned,
        "both_idle_samples": both_idle,
        "elapsed_seconds": elapsed,
        "items_per_second": throughput,
    }
    if both_idle > int(max_both_idle_samples):
        return {**result, "status": "needs_judgment", "reason": "gpu_both_idle"}
    if aligned < int(measurement_seconds):
        return {**result, "status": "collecting", "reason": "insufficient_samples"}
    return {**result, "status": "passed", "reason": "gate_passed"}


def _write_evidence(path, event):
    if not path:
        return
    raw_target = Path(path)
    if raw_target.is_symlink():
        raise RuntimeError("refusing to write tag gate evidence through a symlink")
    target = raw_target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def _resolve_full_rerun_manifest_path(value):
    if not value:
        raise ValueError("full rerun manifest path is required")
    target = Path(value)
    if not target.is_absolute():
        raise ValueError("full rerun manifest path must be absolute")
    runtime_root = (REPO_ROOT / ".codex-runtime").resolve()
    resolved = target.resolve(strict=False)
    try:
        resolved.relative_to(runtime_root)
    except ValueError as exc:
        raise ValueError("full rerun manifest path must be under .codex-runtime") from exc
    probe = target
    while probe != probe.parent:
        if probe.exists() and (
            probe.is_symlink()
            or bool(getattr(probe, "is_junction", lambda: False)())
        ):
            raise ValueError("full rerun manifest path must not traverse a link")
        if probe == runtime_root:
            break
        probe = probe.parent
    return resolved


def _load_or_create_full_rerun_manifest(path, expected):
    target = Path(path)
    if target.exists():
        if target.is_symlink() or not target.is_file():
            raise ValueError("full rerun manifest must be a regular file")
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("full rerun manifest is unreadable") from exc
        if existing != expected:
            raise ValueError("full rerun manifest mismatch")
        return existing
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve(strict=False) != target:
        raise ValueError("full rerun manifest path changed during creation")
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(expected, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return expected


def _prepare_full_rerun_manifest(
    args, dims, scopes, pipeline_overrides, converge_run,
):
    selected = [
        dimension for dimension in dims
        if dimension in FULL_RERUN_DIMENSIONS and scopes.get(dimension) == "all"
    ]
    if not selected:
        if args.full_rerun_manifest:
            raise ValueError("full rerun manifest requires scope=all")
        return None
    # Only enforce the internal .codex-runtime campaign manifest gate when
    # explicitly requested via --full-rerun-manifest or an active rerun anchor.
    campaign_gated = bool(
        args.full_rerun_manifest
        or (os.environ.get("AISMART_TAG_RERUN_STARTED_AT") or "").strip()
    )
    if not campaign_gated:
        return None
    if len(selected) != 1 or len(dims) != 1:
        raise ValueError(
            "full rerun requires exactly one enabled WD, RAM, or Scene dimension"
        )
    path = _resolve_full_rerun_manifest_path(args.full_rerun_manifest)
    expected = converge_run.build_full_rerun_manifest(
        scopes, pipeline_overrides=pipeline_overrides
    )
    return _load_or_create_full_rerun_manifest(path, expected)


def _stop_gpu_monitor(monitor):
    if monitor is None:
        return {}, None
    try:
        return monitor.stop(), None
    except BaseException as exc:
        return {}, {
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _stop_for_gate_failure(converge_run, monitor, result, *, evidence_path):
    stopped = False
    cooperative_stop_error = None
    try:
        stopped = converge_run.cancel_and_wait(timeout=120)
    except BaseException as exc:
        cooperative_stop_error = {
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    activity, monitor_stop_error = _stop_gpu_monitor(monitor)
    monitor_stop_completed = (
        monitor_stop_error is None
        and "monitor_stop_error" not in result
    )
    event = {
        **dict(result),
        "event": "needs_judgment",
        "cooperative_stop_completed": bool(stopped),
        "monitor_stop_completed": monitor_stop_completed,
        "gpu_activity": activity,
    }
    if monitor_stop_error is not None:
        event["monitor_stop_error"] = monitor_stop_error
    if cooperative_stop_error is not None:
        event["cooperative_stop_error"] = cooperative_stop_error
    _write_evidence(evidence_path, event)
    print("TAG_GATE=" + json.dumps(event, sort_keys=True), flush=True)
    return NEEDS_JUDGMENT_EXIT


def _numeric_timings(state):
    key = (
        "scene_pipeline_timings"
        if state.get("current_dimension") == "scene"
        else "tag_pipeline_timings"
    )
    return {
        str(name): value
        for name, value in (state.get(key) or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _scene_pipeline_snapshot(state, *, observed_monotonic=None):
    from scripts import scene_pipeline_performance as performance

    observed = (
        time.monotonic()
        if observed_monotonic is None else float(observed_monotonic)
    )
    metrics = state.get("scene_pipeline_timings") or {}
    duration_sources = {
        "route_wait_ms": "worker_route_wait_ms",
        "http_ms": "worker_http_ms",
    }
    durations = {
        key: float(metrics.get(duration_sources.get(key, key), 0.0))
        for key in performance.DURATION_KEYS
    }
    counts = {
        key: int(metrics.get(key, 0))
        for key in performance.COUNT_KEYS
    }
    queue_sources = {
        "source_read_occupancy": "source_read_queue_occupancy",
        "prepare_occupancy": "prepare_queue_occupancy",
        "inference_occupancy": "inference_queue_occupancy",
        "persistence_occupancy": "persistence_queue_occupancy",
    }
    queues = {
        key: int(metrics.get(source, 0))
        for key, source in queue_sources.items()
    }
    return {
        "observed_monotonic": observed,
        "durations_ms": durations,
        "counts": counts,
        "queues": queues,
    }


def _scene_aggregate_snapshot(service, *, fresh=False):
    if service is None:
        raise RuntimeError("Scene aggregate telemetry is unavailable")
    snapshot = service.source_snapshot("scene") if fresh else service.snapshot()
    scene = (snapshot.get("sources") or {}).get("scene")
    if snapshot.get("enabled") is not True or not isinstance(scene, dict):
        raise RuntimeError("Scene aggregate telemetry is unavailable")
    return {
        "applied_generation": int(scene["applied_generation"]),
        "pending_generations": int(scene["pending_generations"]),
        "oldest_pending_age_ms": (
            float(scene["oldest_pending_age_seconds"]) * 1000.0
        ),
        "observed_monotonic": float(
            snapshot.get("observed_monotonic_seconds", 0.0)
        ),
    }


def _scene_gpu_event_enricher(converge_run, aggregate_service):
    def enrich(_event):
        state = converge_run.get_state()
        observed = time.monotonic()
        return {
            "scene_pipeline_snapshot": _scene_pipeline_snapshot(
                state, observed_monotonic=observed,
            ),
            "scene_aggregate_snapshot": _scene_aggregate_snapshot(
                aggregate_service, fresh=True,
            ),
        }

    return enrich


def _scene_aggregate_generation_fence(service):
    if service is None:
        raise RuntimeError("Scene aggregate generation fence is unavailable")
    snapshot = service.snapshot(fresh=True)
    sources = snapshot.get("sources") or {}
    expected = {"wd", "ram", "scene", "user"}
    if snapshot.get("enabled") is not True or set(sources) != expected:
        raise RuntimeError("Scene aggregate generation fence is incomplete")
    result = {}
    for source in sorted(expected):
        values = sources[source]
        source_generation = int(values["source_generation"])
        applied_generation = int(values["applied_generation"])
        pending_generations = int(values["pending_generations"])
        if (
            pending_generations != 0
            or source_generation != applied_generation
        ):
            raise RuntimeError(
                f"Scene aggregate generation fence is pending for {source}"
            )
        result[source] = {
            "source_generation": source_generation,
            "applied_generation": applied_generation,
            "pending_generations": pending_generations,
        }
    return result


def _run_scene_aggregate_audit(config, aggregate_service, *, evidence_path):
    from scripts.audit_tag_policy import audit_tag_policy

    before = _scene_aggregate_generation_fence(aggregate_service)
    result = audit_tag_policy(
        config.DATABASE_DIR,
        profile=config.DATABASE_PROFILE,
        aggregate_database=config.TAGS_AGGREGATE_DB_PATH,
    )
    after = _scene_aggregate_generation_fence(aggregate_service)
    if before != after:
        raise RuntimeError("Scene aggregate generation changed during audit")
    _write_evidence(evidence_path, {
        "event": "scene_aggregate_equivalence_audit",
        "dimension": "scene",
        "generation_fence": {"before": before, "after": after},
        "audit": result,
    })
    return result


def _finalize_scene_gate(*, config, aggregate_service, windows,
                         measurement_start_monotonic,
                         measurement_end_monotonic, monitor_snapshot,
                         evidence_path):
    try:
        aggregate_audit = _run_scene_aggregate_audit(
            config, aggregate_service, evidence_path=evidence_path,
        )
    except BaseException as exc:
        return {
            "status": "needs_judgment",
            "reason": "scene_aggregate_audit_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    try:
        from scripts.scene_pipeline_performance import (
            finalize_scene_measurement,
        )

        return finalize_scene_measurement(
            windows=windows,
            measurement_start_monotonic=measurement_start_monotonic,
            measurement_end_monotonic=measurement_end_monotonic,
            monitor_snapshot=monitor_snapshot,
            aggregate_audit=aggregate_audit,
        )
    except BaseException as exc:
        return {
            "status": "needs_judgment",
            "reason": "scene_measurement_invalid",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _measurement_ready(*, dimension, gate_passed, measured_samples,
                       required_samples):
    if str(dimension) == "scene" and "scene" in gate_passed:
        return False
    return int(measured_samples) >= int(required_samples)


def _target_limit_dimensions_allowed(dimensions):
    selected = list(dimensions or ())
    return (
        selected in (["tags_wd"], ["tags_ram"], ["scene"])
        or set(selected) == {"tags_wd", "tags_ram"} and len(selected) == 2
    )


def _scene_performance_telemetry_enabled(
    *, dimensions, gpu_monitor_ssh, gpu_window_seconds, measurement_seconds,
):
    return (
        list(dimensions or ()) == ["scene"]
        and bool(gpu_monitor_ssh)
        and int(gpu_window_seconds) == 15
        and int(measurement_seconds) == 300
    )


def _resolve_monitor_gpu_ids(raw: str, ssh_target) -> tuple[int, ...]:
    """Resolve the GPU set for the activity monitor.

    The caller may pin an explicit comma-separated list via --gpu-ids or the
    AISMART_P100_GPU_IDS environment variable. When nothing is pinned the set
    adapts to every GPU the remote host reports through nvidia-smi.
    """
    raw = str(raw or "").strip()
    if raw:
        values = [int(value) for value in raw.split(",") if str(value).strip()]
        if not values or any(value < 0 for value in values):
            raise ValueError(f"invalid GPU id list: {raw!r}")
        return tuple(dict.fromkeys(values))
    if not ssh_target:
        raise ValueError("GPU monitoring requires a remote SSH target")
    import subprocess

    completed = subprocess.run(
        ["ssh", ssh_target, "nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=30,
    )
    values = [
        int(line.strip())
        for line in completed.stdout.splitlines()
        if str(line).strip().isdigit()
    ]
    if not values:
        raise RuntimeError("remote nvidia-smi reported no GPU indexes")
    return tuple(sorted(values))


def _gpu_measured_dimensions(dimensions, *, strict_scene_telemetry):
    measured = set(dimensions or ()) & TAG_DIMENSIONS
    if strict_scene_telemetry and list(dimensions or ()) == ["scene"]:
        measured.add("scene")
    return measured


def _read_gpu_event_batch(monitor, *, dimension):
    raw_events = list(monitor.drain_events())
    failure = None
    for attempt in range(1, 4):
        if not monitor.unexpected_exit():
            break
        # 监控 SSH 瞬断：自动重启监控，pipeline 继续跑（不中断打标）
        restart_error = monitor.restart()
        if restart_error is not None:
            failure = {
                "status": "needs_judgment",
                "reason": "gpu_monitor_exited",
                "dimension": dimension,
            }
            break
        if attempt < 3:
            time.sleep(5)
    if failure is None and monitor.unexpected_exit():
        failure = {
            "status": "needs_judgment",
            "reason": "gpu_monitor_exited",
            "dimension": dimension,
        }
    elif (
        dimension == "scene"
        and sum(event.get("event") == "gpu_window" for event in raw_events) > 1
    ):
        failure = {
            "status": "needs_judgment",
            "reason": "scene_telemetry_window_backlog",
            "dimension": dimension,
        }
    return raw_events, ([] if failure is not None else raw_events), failure


def _finalize_scene_after_monitor_stop(monitor, finalize):
    activity, monitor_stop_error = _stop_gpu_monitor(monitor)
    if monitor_stop_error is not None:
        return None, {
            "status": "needs_judgment",
            "reason": "gpu_monitor_stop_failed",
            "monitor_stop_error": monitor_stop_error,
        }
    if (
        not isinstance(activity, dict)
        or activity.get("reader_error")
        or activity.get("monitor_failed") is not False
        or activity.get("measurement_complete") is not True
    ):
        return None, {
            "status": "needs_judgment",
            "reason": "gpu_monitor_invalid_final_snapshot",
            "gpu_activity": activity,
        }
    return finalize(activity), None


def _finish_strict_scene_measurement(
    *, converge_run, monitor, aggregate_service, resources, finalize,
    freeze_timeout,
):
    try:
        frozen = converge_run.freeze_scene_scheduling_and_wait(
            timeout=freeze_timeout
        )
    except BaseException as exc:
        return None, {
            "status": "needs_judgment",
            "reason": "scene_scheduling_freeze_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    if not frozen:
        return None, {
            "status": "needs_judgment",
            "reason": "scene_scheduling_freeze_timeout",
        }

    try:
        final_state = converge_run.get_state()
    except BaseException as exc:
        return None, {
            "status": "needs_judgment",
            "reason": "strict_scene_post_drain_invalid",
            "violations": ["controller_state_unavailable"],
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    state_failure = _strict_scene_post_drain_failure(final_state)
    if state_failure is not None:
        return None, state_failure

    activity, monitor_failure = _finalize_scene_after_monitor_stop(
        monitor, lambda snapshot: snapshot,
    )
    if monitor_failure is not None:
        return None, monitor_failure
    resources["monitor"] = None

    if aggregate_service is None:
        return None, {
            "status": "needs_judgment",
            "reason": "scene_aggregate_stop_failed",
            "error_type": "RuntimeError",
            "error": "Scene aggregate service is unavailable",
        }
    try:
        fatal = aggregate_service.stop(drain=True)
    except BaseException as exc:
        return None, {
            "status": "needs_judgment",
            "reason": "scene_aggregate_stop_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    if fatal is not None:
        return None, {
            "status": "needs_judgment",
            "reason": "scene_aggregate_stop_failed",
            "error_type": str(
                fatal.get("error_type", "AggregateSyncError")
            ),
            "error": str(fatal.get("error", fatal)),
        }
    try:
        return finalize(activity), None
    except BaseException as exc:
        return None, {
            "status": "needs_judgment",
            "reason": "scene_finalization_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _strict_scene_post_drain_failure(state):
    if not isinstance(state, dict):
        return {
            "status": "needs_judgment",
            "reason": "strict_scene_post_drain_invalid",
            "violations": ["controller_state_invalid"],
        }
    violations = []
    if state.get("running"):
        violations.append("controller_running")
    fatal_error = state.get("fatal_error")
    if fatal_error:
        violations.append("controller_fatal_error")
    try:
        controller_errors = int(state.get("errors", 0))
    except (TypeError, ValueError):
        controller_errors = None
    if controller_errors is None or controller_errors > 0:
        violations.append("controller_errors")

    metrics = state.get("scene_pipeline_timings")
    if not isinstance(metrics, dict):
        metrics = {}
        violations.append("scene_pipeline_timings_invalid")
    count_keys = (
        "errors",
        "retries",
        "oom_errors",
        "persistence_failures",
        "transport_retries",
        "telemetry_failures",
    )
    queue_keys = (
        "source_read_queue_occupancy",
        "prepare_queue_occupancy",
        "inference_queue_occupancy",
        "persistence_queue_occupancy",
        "prepare_claimed_occupancy",
        "persistence_claimed_occupancy",
    )
    counts = {}
    queues = {}
    for key in count_keys:
        value = metrics[key] if key in metrics else None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            value = None
        counts[key] = value
        if value is None or value != 0:
            violations.append(f"scene_pipeline_{key}")
    for key in queue_keys:
        value = metrics[key] if key in metrics else None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            value = None
        queues[key] = value
        if value is None or value != 0:
            violations.append(f"scene_pipeline_{key}")
    if not violations:
        return None
    return {
        "status": "needs_judgment",
        "reason": "strict_scene_post_drain_invalid",
        "violations": violations,
        "fatal_error": fatal_error,
        "controller_errors": controller_errors,
        "scene_pipeline_counts": counts,
        "scene_queue_occupancy": queues,
    }


def _close_tag_aggregate_resources():
    from services.tag_aggregate import close_tag_aggregate_resources

    close_tag_aggregate_resources()


def _failure_detail(stage, exc):
    return {
        "stage": str(stage),
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _cleanup_owned_resources(resources, primary):
    """Best-effort ordered cleanup without replacing the first failure."""
    event = {**dict(primary), "event": "needs_judgment"}
    secondary = list(event.pop("secondary_failures", ()))
    converge_run = resources.get("converge_run")
    monitor = resources.get("monitor")
    aggregate_service = resources.get("aggregate_service")
    cooperative_completed = False
    monitor_completed = monitor is None
    aggregate_completed = aggregate_service is None

    if resources.get("runtime_started") and converge_run is not None:
        try:
            cooperative_completed = bool(
                converge_run.cancel_and_wait(timeout=120)
            )
            if not cooperative_completed:
                secondary.append({
                    "stage": "controller_cancel_timeout",
                    "error_type": "TimeoutError",
                    "error": "Controller did not stop within 120 seconds",
                })
        except BaseException as exc:
            secondary.append(_failure_detail("controller_cancel", exc))
    try:
        if monitor is not None:
            monitor.stop()
            monitor_completed = True
    except BaseException as exc:
        secondary.append(_failure_detail("monitor_stop", exc))
    finally:
        resources["monitor"] = None
    try:
        if aggregate_service is not None:
            fatal = aggregate_service.stop()
            aggregate_completed = fatal is None
            if fatal is not None:
                secondary.append({
                    "stage": "aggregate_stop",
                    "error_type": str(
                        fatal.get("error_type", "AggregateSyncError")
                    ),
                    "error": str(fatal.get("error", fatal)),
                })
    except BaseException as exc:
        secondary.append(_failure_detail("aggregate_stop", exc))
    finally:
        resources["aggregate_service"] = None
    try:
        _close_tag_aggregate_resources()
    except BaseException as exc:
        secondary.append(_failure_detail("aggregate_close", exc))

    event.update({
        "cooperative_stop_completed": cooperative_completed,
        "monitor_stop_completed": monitor_completed,
        "aggregate_stop_completed": aggregate_completed,
        "secondary_failures": secondary,
    })
    try:
        _write_evidence(resources.get("evidence_path"), event)
    except BaseException as exc:
        event["secondary_failures"].append(
            _failure_detail("evidence_write", exc)
        )
    print("TAG_GATE=" + json.dumps(event, sort_keys=True), flush=True)
    return event


def _finish_with_tag_aggregate(code, service, *, evidence_path):
    failures = []
    primary = None
    try:
        if service is not None:
            fatal = service.stop()
            if fatal is not None:
                primary = dict(fatal)
    except BaseException as exc:
        failures.append(_failure_detail("aggregate_stop", exc))
    try:
        _close_tag_aggregate_resources()
    except BaseException as exc:
        failures.append(_failure_detail("aggregate_close", exc))
    if primary is not None or failures:
        fatal = primary or {
            "event": "needs_judgment",
            "status": "needs_judgment",
            "reason": "tag_aggregate_cleanup_failed",
        }
        if failures:
            fatal["secondary_failures"] = [
                *fatal.get("secondary_failures", ()),
                *failures,
            ]
        try:
            _write_evidence(evidence_path, fatal)
        except BaseException as exc:
            fatal["secondary_failures"].append(
                _failure_detail("evidence_write", exc)
            )
        print("TAG_AGGREGATE_SYNC=" + json.dumps(fatal, sort_keys=True), flush=True)
        return NEEDS_JUDGMENT_EXIT
    return int(code)


def _run_main(argv=None, resources=None):
    resources = resources if resources is not None else {}
    _configure_stdio()
    args = _parse_args(argv)
    resources["evidence_path"] = args.evidence_jsonl
    mode = _configure(args)

    import config
    from services import converge_run, pipeline_config
    resources["converge_run"] = converge_run

    pc = pipeline_config.resolve_pipeline(
        args.profile, dim_specs=args.dim, resume_key=args.resume_key,
        change_key=args.change_key, read_order=args.read_order, source_read_mode=mode)
    dims = [dim for dim in pc.enabled_dimensions() if dim != "llm"]
    if args.target_limit > 0 and not _target_limit_dimensions_allowed(dims):
        print(
            "ERROR: --target-limit requires one WD, RAM, or Scene dimension",
            flush=True,
        )
        return 2
    if args.gpu_monitor_ssh and not (1 <= args.gpu_window_seconds <= 60):
        print("ERROR: --gpu-window-seconds must be between 1 and 60", flush=True)
        return 2
    if args.gpu_monitor_ssh and args.measurement_seconds < args.gpu_window_seconds:
        print("ERROR: --measurement-seconds must cover at least one GPU window", flush=True)
        return 2
    strict_scene_telemetry = _scene_performance_telemetry_enabled(
        dimensions=dims,
        gpu_monitor_ssh=args.gpu_monitor_ssh,
        gpu_window_seconds=args.gpu_window_seconds,
        measurement_seconds=args.measurement_seconds,
    )
    pipeline_overrides = pipeline_config.explicit_dimension_overrides(args.dim)
    scopes = {dim: args.scope for dim in dims}
    print("=== %s local runner ===" % config.CURRENT_PROFILE, flush=True)
    print("  source      :", config.SOURCE_DIR, flush=True)
    print("  database    :", config.DATABASE_DIR, flush=True)
    print("  scope       :", args.scope, "limit:", args.limit or "ALL", flush=True)
    print("  read_order  :", pc.read_order, "source_read_mode:", pc.source_read_mode, flush=True)
    print("  dims        :", dims, flush=True)
    if args.dry_run:
        print("  DRY-RUN: not starting convergence.", flush=True)
        return 0
    try:
        full_rerun_manifest = _prepare_full_rerun_manifest(
            args, dims, scopes, pipeline_overrides, converge_run
        )
    except ValueError as exc:
        print("ERROR: %s" % exc, flush=True)
        return 2
    try:
        from services.tag_aggregate_sync import start_tag_aggregate_sync_if_enabled

        tag_aggregate_sync = start_tag_aggregate_sync_if_enabled("local-runner")
        resources["aggregate_service"] = tag_aggregate_sync
    except BaseException as exc:
        print("FATAL: tag aggregate startup failed: %s" % exc, flush=True)
        return 20
    measured_dimensions = _gpu_measured_dimensions(
        dims, strict_scene_telemetry=strict_scene_telemetry,
    )
    if not converge_run.start(
        scopes,
        read_order=pc.read_order,
        source_read_mode=pc.source_read_mode,
        pipeline_overrides=pipeline_overrides,
        full_rerun_manifest=full_rerun_manifest,
        scene_performance_telemetry=strict_scene_telemetry,
    ):
        print("ERROR: convergence already running", flush=True)
        return 1
    resources["runtime_started"] = True
    last = None
    started = time.time()
    next_timing_report = time.monotonic()
    monitor = None
    gate_dimension = None
    dimension_start_success = 0
    measurement_start_success = 0
    measurement_started = 0.0
    measurement_start_samples = 0
    scene_pipeline_before = None
    scene_window_origin = None
    scene_windows = []
    gate_passed = set()
    gate_failure = None
    while True:
        state = converge_run.get_state()
        now = time.monotonic()
        current_dimension = state.get("current_dimension", "")
        if (
            args.gpu_monitor_ssh
            and current_dimension in measured_dimensions
            and current_dimension != gate_dimension
        ):
            if monitor is not None:
                _activity, monitor_stop_error = _stop_gpu_monitor(monitor)
                if monitor_stop_error is not None:
                    gate_failure = {
                        "status": "needs_judgment",
                        "reason": "gpu_monitor_stop_failed",
                        "dimension": gate_dimension,
                        "monitor_stop_error": monitor_stop_error,
                    }
                else:
                    monitor = None
                    resources["monitor"] = None
            if gate_failure is None:
                gate_dimension = current_dimension
                dimension_start_success = int(state.get("success", 0))
                measurement_start_samples = 0
                scene_pipeline_before = None
                scene_window_origin = None
                scene_windows = []
        if (
            args.gpu_monitor_ssh
            and gate_dimension in measured_dimensions
            and current_dimension == gate_dimension
            and monitor is None
            and gate_failure is None
            and not (
                gate_dimension == "scene" and gate_dimension in gate_passed
            )
            and int(state.get("success", 0)) - dimension_start_success
                >= int(args.gpu_warmup_items)
        ):
            from scripts.p100_gpu_activity_monitor import DmonStreamMonitor

            strict_scene = (
                strict_scene_telemetry and gate_dimension == "scene"
            )
            monitor_launch_monotonic = time.monotonic()
            monitor_gpu_ids = _resolve_monitor_gpu_ids(args.gpu_ids, args.gpu_monitor_ssh)
            monitor = DmonStreamMonitor(
                args.gpu_monitor_ssh,
                gpu_ids=monitor_gpu_ids,
                window_samples=args.gpu_window_seconds,
                delay=1,
                measurement_samples=(
                    args.measurement_seconds if strict_scene else None
                ),
                sample_interval_seconds=1.0,
                synchronize_measurement=True,
                event_enricher=(
                    _scene_gpu_event_enricher(
                        converge_run, tag_aggregate_sync,
                    )
                    if strict_scene else None
                ),
            )
            resources["monitor"] = monitor
            measurement_started = 0.0 if strict_scene else time.monotonic()
            monitor.start()
            measurement_start_success = int(state.get("success", 0))
            measurement_start_samples = 0
            if strict_scene:
                scene_pipeline_before = None
                scene_window_origin = None
                scene_windows = []
            gate_started_event = {
                "event": "tag_gate_started",
                "dimension": gate_dimension,
                "start_success": measurement_start_success,
                "monitor_launch_monotonic": monitor_launch_monotonic,
            }
            if not strict_scene:
                gate_started_event["measurement_start_monotonic"] = (
                    measurement_started
                )
            _write_evidence(args.evidence_jsonl, gate_started_event)
        if monitor is not None and gate_failure is None:
            raw_gpu_events, gpu_events, event_batch_failure = (
                _read_gpu_event_batch(monitor, dimension=gate_dimension)
            )
            for gpu_event in raw_gpu_events:
                _write_evidence(args.evidence_jsonl, {
                    **gpu_event, "dimension": gate_dimension,
                })
            if event_batch_failure is not None:
                gate_failure = event_batch_failure
            for gpu_event in gpu_events:
                if gpu_event.get("event") == "gpu_sample_rejected":
                    gate_failure = {
                        "status": "needs_judgment",
                        "reason": "gpu_sample_rejected",
                        "dimension": gate_dimension,
                        "gpu_activity": gpu_event,
                    }
                    break
                if gpu_event.get("event") == "gpu_measurement_started":
                    if gate_dimension == "scene":
                        measurement_started = float(
                            gpu_event["measurement_start_monotonic"]
                        )
                        scene_window_origin = measurement_started
                        scene_pipeline_before = gpu_event.get(
                            "scene_pipeline_snapshot"
                        )
                    continue
                if gpu_event.get("event") != "gpu_window":
                    continue
                if int(gpu_event.get("both_idle_samples", 0)) > int(
                    args.max_both_idle_samples
                ):
                    gate_failure = {
                        "status": "needs_judgment",
                        "reason": "gpu_both_idle",
                        "dimension": gate_dimension,
                        "gpu_activity": gpu_event,
                    }
                    break
                cumulative = gpu_event.get("cumulative") or {}
                if gate_dimension == "scene" and gate_dimension not in gate_passed:
                    try:
                        from scripts.scene_pipeline_performance import (
                            build_scene_pipeline_window,
                        )

                        window_id = len(scene_windows) + 1
                        window_start = (
                            scene_window_origin + (window_id - 1) * 15.0
                        )
                        scene_pipeline_after = gpu_event[
                            "scene_pipeline_snapshot"
                        ]
                        scene_window = build_scene_pipeline_window(
                            window_id=window_id,
                            start_monotonic=window_start,
                            end_monotonic=window_start + 15.0,
                            before=scene_pipeline_before,
                            after=scene_pipeline_after,
                            aggregate=gpu_event[
                                "scene_aggregate_snapshot"
                            ],
                            gpu_window={
                                key: gpu_event[key]
                                for key in (
                                    "event", "window_index", "aligned_samples",
                                    "both_idle_samples", "samples",
                                )
                            },
                        )
                        scene_windows.append(scene_window)
                        scene_pipeline_before = scene_pipeline_after
                        _write_evidence(args.evidence_jsonl, scene_window)
                    except BaseException as exc:
                        gate_failure = {
                            "status": "needs_judgment",
                            "reason": "scene_telemetry_invalid",
                            "dimension": gate_dimension,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                        break
                measured_samples = int(cumulative.get("accepted_samples", 0)) - int(
                    measurement_start_samples
                )
                if (
                    args.measurement_seconds > 0
                    and _measurement_ready(
                        dimension=gate_dimension,
                        gate_passed=gate_passed,
                        measured_samples=measured_samples,
                        required_samples=args.measurement_seconds,
                    )
                ):
                    if gate_dimension == "scene":
                        result, monitor_failure = (
                            _finish_strict_scene_measurement(
                                converge_run=converge_run,
                                monitor=monitor,
                                aggregate_service=tag_aggregate_sync,
                                resources=resources,
                                freeze_timeout=120,
                                finalize=lambda frozen_activity:
                                _finalize_scene_gate(
                                    config=config,
                                    aggregate_service=tag_aggregate_sync,
                                    windows=scene_windows,
                                    measurement_start_monotonic=(
                                        measurement_started
                                    ),
                                    measurement_end_monotonic=float(
                                        gpu_event[
                                            "scene_pipeline_snapshot"
                                        ]["observed_monotonic"]
                                    ),
                                    monitor_snapshot=frozen_activity,
                                    evidence_path=args.evidence_jsonl,
                                ),
                            )
                        )
                        if monitor_failure is not None:
                            gate_failure = {
                                **monitor_failure,
                                "dimension": gate_dimension,
                            }
                            break
                        monitor = None
                        result["event"] = "scene_pipeline_measurement"
                    else:
                        result = _evaluate_tag_gate(
                            success=state.get("success", 0),
                            start_success=measurement_start_success,
                            elapsed_seconds=now - measurement_started,
                            activity={
                                "aligned_samples": args.measurement_seconds,
                                "both_idle_samples": 0,
                            },
                            measurement_seconds=args.measurement_seconds,
                            max_both_idle_samples=args.max_both_idle_samples,
                        )
                        result["event"] = "tag_gate_measurement"
                    result["dimension"] = gate_dimension
                    _write_evidence(args.evidence_jsonl, result)
                    print("TAG_GATE=" + json.dumps(result, sort_keys=True), flush=True)
                    if result["status"] != "passed":
                        gate_failure = result
                        break
                    gate_passed.add(gate_dimension)
                    if gate_dimension != "scene":
                        measurement_start_success = int(state.get("success", 0))
                        measurement_started = now
                        measurement_start_samples = int(
                            cumulative.get("accepted_samples", 0)
                        )
        if (
            tag_aggregate_sync is not None
            and tag_aggregate_sync.fatal_error is not None
            and gate_failure is None
        ):
            gate_failure = {
                **tag_aggregate_sync.fatal_error,
                "dimension": current_dimension,
            }
        if gate_failure is not None:
            raise _NeedsJudgment(gate_failure)
        line = "dim=%s done=%s/%s success=%s errors=%s" % (
            state.get("current_dimension", ""), state.get("done"), state.get("total"),
            state.get("success"), state.get("errors"))
        if line != last:
            elapsed = int(time.time() - started)
            print("[%dm%02ds] %s | %s" % (elapsed // 60, elapsed % 60, line, state.get("status_text", "")),
                  flush=True)
            last = line
        if now >= next_timing_report:
            timing_event = {
                "event": "tag_pipeline_progress",
                "dimension": current_dimension,
                "done": int(state.get("done", 0)),
                "success": int(state.get("success", 0)),
                "errors": int(state.get("errors", 0)),
                "pipeline_timings": _numeric_timings(state),
            }
            print("PIPELINE=" + json.dumps(timing_event, sort_keys=True), flush=True)
            _write_evidence(args.evidence_jsonl, timing_event)
            next_timing_report = now + 15.0
        if not state.get("running"):
            break
        time.sleep(1.0)
    final_state = converge_run.get_state()
    if monitor is not None:
        final_activity, monitor_stop_error = _stop_gpu_monitor(monitor)
        if monitor_stop_error is not None:
            raise _NeedsJudgment({
                "status": "needs_judgment",
                "reason": "gpu_monitor_stop_failed",
                "dimension": gate_dimension,
                "monitor_stop_error": monitor_stop_error,
            })
        monitor = None
        resources["monitor"] = None
        if int(final_activity.get("both_idle_samples", 0)) > int(
            args.max_both_idle_samples
        ):
            raise _NeedsJudgment({
                "status": "needs_judgment",
                "reason": "gpu_both_idle",
                "dimension": gate_dimension,
                "gpu_activity": final_activity,
            })
    required_gate_dimensions = {
        dimension for dimension in measured_dimensions
        if int((final_state.get("per_dimension") or {}).get(dimension, 0)) > 0
    }
    if (
        args.gpu_monitor_ssh
        and args.measurement_seconds > 0
        and not required_gate_dimensions.issubset(gate_passed)
    ):
        raise _NeedsJudgment({
            "status": "needs_judgment",
            "reason": "insufficient_samples",
            "missing_dimensions": sorted(
                required_gate_dimensions - gate_passed
            ),
        })
    print("per_dimension=", final_state.get("per_dimension"), flush=True)
    _print_input_sources(final_state)
    if final_state.get("error_summary"):
        print("error_summary=", final_state["error_summary"], flush=True)
        print("error_samples=", final_state.get("error_samples", []), flush=True)
    if final_state.get("fatal_error"):
        print("FATAL:", final_state["fatal_error"], flush=True)
        raise _NeedsJudgment({
            "status": "needs_judgment",
            "reason": "convergence_fatal_error",
            "fatal_error": final_state["fatal_error"],
        })
    if final_state.get("errors") or final_state.get("consistency_ok") is False:
        raise _NeedsJudgment({
            "status": "needs_judgment",
            "reason": "convergence_incomplete",
            "errors": int(final_state.get("errors", 0)),
            "consistency_ok": final_state.get("consistency_ok"),
        })
    return 0


def main(argv=None):
    resources = {}
    try:
        code = _run_main(argv, resources)
    except _NeedsJudgment as exc:
        _cleanup_owned_resources(resources, exc.failure)
        return NEEDS_JUDGMENT_EXIT
    except BaseException as exc:
        owns_runtime = bool(
            resources.get("runtime_started")
            or resources.get("monitor") is not None
            or resources.get("aggregate_service") is not None
        )
        if not owns_runtime:
            raise
        failure = {
            "status": "needs_judgment",
            "reason": "local_runner_unexpected_failure",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _cleanup_owned_resources(resources, failure)
        return NEEDS_JUDGMENT_EXIT

    if "aggregate_service" not in resources:
        return int(code)
    aggregate_service = resources.pop("aggregate_service")
    return _finish_with_tag_aggregate(
        code,
        aggregate_service,
        evidence_path=resources.get("evidence_path"),
    )


if __name__ == "__main__":
    sys.exit(main())
