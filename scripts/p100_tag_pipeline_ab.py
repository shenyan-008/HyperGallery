# PURPOSE: Run and evaluate fail-closed Controller-level P100 tag pipeline A/B trials.
# WHEN: Decide whether bounded Worker capacity removes real WD/RAM pipeline bubbles.
# MAINTAIN: Require paired trials, anonymous semantic evidence, and numeric GPU activity.
# DO NOT: Treat direct Worker scaling as Controller overlap, expose media data, or weaken gates.
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import time
import uuid


SCHEMA = "p100-tag-pipeline-ab"
SCHEMA_VERSION = 1
TRIAL_SCHEMA = "p100-tag-pipeline-trial"
DRIFT_SCHEMA = "p100-tag-association-drift"
CAPACITY_SEQUENCE = [1, 2, 2, 1, 1, 2]


class AbAcceptanceError(RuntimeError):
    pass


class DmonMonitor:
    def __init__(self, ssh_target: str, *, popen=subprocess.Popen):
        self.ssh_target = str(ssh_target)
        self._popen = popen
        self._process = None

    def start(self) -> None:
        if self._process is not None:
            raise AbAcceptanceError("GPU activity monitor is already running")
        self._process = self._popen(
            [
                "ssh", self.ssh_target, "nvidia-smi", "dmon", "-i", "0,1",
                "-s", "um", "-d", "1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def stop(self) -> dict:
        if self._process is None:
            raise AbAcceptanceError("GPU activity monitor was not started")
        process = self._process
        self._process = None
        process.terminate()
        try:
            output, _stderr = process.communicate(timeout=10)
        except subprocess.TimeoutExpired as error:
            raise AbAcceptanceError("GPU activity monitor did not stop normally") from error
        from scripts.p100_gpu_activity_monitor import summarize_dmon

        return summarize_dmon(output, skip_samples=0)


def wait_for_trial(get_state, *, warmup_items, monitor, clock=time.perf_counter,
                   poll=lambda: time.sleep(1.0)) -> dict:
    measurement_started = None
    measurement_start_success = 0
    monitor_started = False
    try:
        while True:
            state = dict(get_state())
            if state.get("fatal_error") or int(state.get("errors", 0)):
                raise AbAcceptanceError("Controller trial failed before acceptance")
            success = int(state.get("success", 0))
            if measurement_started is None and success >= int(warmup_items):
                monitor.start()
                monitor_started = True
                measurement_start_success = success
                measurement_started = float(clock())
            if not state.get("running"):
                break
            poll()
        if measurement_started is None:
            raise AbAcceptanceError("Controller trial ended before the warmup completed")
        steady_seconds = float(clock()) - measurement_started
        steady_items = int(state.get("success", 0)) - measurement_start_success
        if steady_seconds <= 0.0 or steady_items <= 0:
            raise AbAcceptanceError("Controller trial has no measurable steady-state work")
        activity = monitor.stop()
        monitor_started = False
    except Exception:
        if monitor_started:
            try:
                monitor.stop()
            except Exception:
                pass
        raise
    timings = {
        str(name): float(value)
        for name, value in (state.get("tag_pipeline_timings") or {}).items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    }
    return {
        "state": state,
        "steady_items": steady_items,
        "steady_seconds": steady_seconds,
        "steady_items_per_second": steady_items / steady_seconds,
        "pipeline_timings": timings,
        "gpu_activity": activity,
    }


def processed_file_ids_digest(database_dir, profile: str, dimension: str,
                              started_at: float) -> dict:
    if dimension not in {"tags_wd", "tags_ram"}:
        raise AbAcceptanceError("processed file digest requires a tag dimension")
    path = Path(database_dir).resolve() / f"{profile}_tag_sig.db"
    if path.is_symlink() or not path.is_file():
        raise AbAcceptanceError("artifact signature database is unavailable")
    digest = hashlib.sha256()
    count = 0
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute(
            "SELECT file_id FROM artifact_sig "
            "WHERE dimension=? AND updated_at>=? ORDER BY file_id",
            (dimension, float(started_at)),
        )
        for (file_id,) in rows:
            digest.update(int(file_id).to_bytes(8, "big", signed=False))
            count += 1
    return {"count": count, "sha256": digest.hexdigest()}


def anonymous_tag_drift(baseline_dir, candidate_dir, profile: str,
                        workload: str) -> dict:
    if workload not in {"wd", "ram"}:
        raise AbAcceptanceError("tag drift workload must be wd or ram")
    baseline_dir = Path(baseline_dir).resolve()
    candidate_dir = Path(candidate_dir).resolve()
    if baseline_dir == candidate_dir:
        raise AbAcceptanceError("tag drift profiles must be distinct")
    paths = [
        directory / f"{profile}_tag_stores" / f"{profile}_tags_{workload}.db"
        for directory in (baseline_dir, candidate_dir)
    ]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise AbAcceptanceError("tag drift database is unavailable")

    from scripts.gallery_app_oracle import _connection, _tag_association_summary

    summaries = []
    for path in paths:
        with closing(_connection(path)) as connection:
            summaries.append(_tag_association_summary(connection, workload))
    query = (
        "SELECT ft.file_id,t.name,ft.confidence "
        "FROM file_tags ft JOIN tags t ON t.id=ft.tag_id "
        "WHERE ft.source=? ORDER BY ft.file_id,t.name"
    )
    changed_file_ids = set()
    added_labels = 0
    removed_labels = 0
    confidence_changed = 0
    max_abs_confidence_delta = 0
    delta_buckets = {"1": 0, "2_5": 0, "6_10": 0, "gt_10": 0}

    with closing(sqlite3.connect(paths[0].as_uri() + "?mode=ro", uri=True)) as left_connection, \
         closing(sqlite3.connect(paths[1].as_uri() + "?mode=ro", uri=True)) as right_connection:
        left_connection.execute("PRAGMA query_only=ON")
        right_connection.execute("PRAGMA query_only=ON")
        left_rows = iter(left_connection.execute(query, (workload,)))
        right_rows = iter(right_connection.execute(query, (workload,)))
        left = next(left_rows, None)
        right = next(right_rows, None)
        while left is not None or right is not None:
            left_key = (int(left[0]), str(left[1])) if left is not None else None
            right_key = (int(right[0]), str(right[1])) if right is not None else None
            if right is None or (left is not None and left_key < right_key):
                removed_labels += 1
                changed_file_ids.add(left_key[0])
                left = next(left_rows, None)
                continue
            if left is None or right_key < left_key:
                added_labels += 1
                changed_file_ids.add(right_key[0])
                right = next(right_rows, None)
                continue
            left_confidence = int(left[2] or 0)
            right_confidence = int(right[2] or 0)
            if left_confidence != right_confidence:
                delta = abs(right_confidence - left_confidence)
                confidence_changed += 1
                max_abs_confidence_delta = max(max_abs_confidence_delta, delta)
                if delta == 1:
                    delta_buckets["1"] += 1
                elif delta <= 5:
                    delta_buckets["2_5"] += 1
                elif delta <= 10:
                    delta_buckets["6_10"] += 1
                else:
                    delta_buckets["gt_10"] += 1
                changed_file_ids.add(left_key[0])
            left = next(left_rows, None)
            right = next(right_rows, None)

    changed_digest = hashlib.sha256()
    for file_id in sorted(changed_file_ids):
        changed_digest.update(int(file_id).to_bytes(8, "big", signed=False))
    return {
        "schema": DRIFT_SCHEMA,
        "schema_version": 1,
        "workload": workload,
        "baseline": summaries[0],
        "candidate": summaries[1],
        "row_delta": int(summaries[1]["rows"]) - int(summaries[0]["rows"]),
        "changed_files": len(changed_file_ids),
        "changed_file_ids_sha256": changed_digest.hexdigest(),
        "added_labels": added_labels,
        "removed_labels": removed_labels,
        "confidence_changed": confidence_changed,
        "max_abs_confidence_delta": max_abs_confidence_delta,
        "confidence_delta_buckets": delta_buckets,
    }


def _validated_worker_state(worker_state, expected_capacity, ram_execution_batch):
    if (
        not isinstance(worker_state, dict)
        or worker_state.get("schema") != "p100-worker-state"
        or int(worker_state.get("schema_version", -1)) != 1
    ):
        raise AbAcceptanceError("Worker state evidence is invalid")
    workers = worker_state.get("workers") or []
    if (
        len(workers) != 2
        or sorted(int(item.get("physical_gpu", -1)) for item in workers) != [0, 1]
        or any(
            int(item.get("request_capacity", -1)) != int(expected_capacity)
            or int(item.get("ram_execution_batch", -1)) != int(ram_execution_batch)
            or len(str(item.get("cwd_sha256", ""))) != 64
            for item in workers
        )
    ):
        raise AbAcceptanceError("Worker state does not match the trial configuration")
    return workers


def run_controller_trial(
    *, source_dir, database_dir, baseline_dir, profile, workload,
    expected_capacity, ram_execution_batch, worker_state, ssh_target,
    limit=1280, poll_seconds=0.25,
) -> dict:
    if workload not in {"wd", "ram"}:
        raise AbAcceptanceError("trial workload must be wd or ram")
    if int(limit) != 1280:
        raise AbAcceptanceError("Controller A/B trials require exactly 1280 files")
    if int(expected_capacity) not in {1, 2}:
        raise AbAcceptanceError("trial capacity must be 1 or 2")
    if int(ram_execution_batch) not in {1, 16, 32}:
        raise AbAcceptanceError("RAM execution batch must be 1, 16, or 32")
    source_dir = Path(source_dir).resolve()
    database_dir = Path(database_dir).resolve()
    baseline_dir = Path(baseline_dir).resolve()
    repository_database = Path(__file__).resolve().parents[1] / "database"
    if (
        ".codex-runtime" not in database_dir.parts
        or database_dir == repository_database
        or repository_database in database_dir.parents
    ):
        raise AbAcceptanceError(
            "trial database must use an isolated .codex-runtime target"
        )
    if database_dir == baseline_dir or baseline_dir in database_dir.parents:
        raise AbAcceptanceError("trial profile must be separate from its baseline")
    workers = _validated_worker_state(
        worker_state, expected_capacity, ram_execution_batch
    )
    if "config" in sys.modules:
        raise AbAcceptanceError("trial environment must be configured before importing config")
    from scripts.run_named_profile import build_environment

    os.environ.update(build_environment(
        profile, source_dir, database_dir, base=os.environ
    ))
    os.environ.update({
        "AISMART_CONVERGE_LIMIT": str(limit),
        "AISMART_SOURCE_READ_MODE": "read-once-fanout",
        "AISMART_SOURCE_READ_WORKERS": "2",
        "AISMART_CONVERGE_CONCURRENT": "0",
    })
    import config
    from services import converge_run, gpu_remote_inference
    from services.profile_snapshot import validate_profile_directory
    from scripts.gallery_app_oracle import tag_association_summaries

    if (
        Path(config.SOURCE_DIR).resolve() != source_dir
        or Path(config.DATABASE_DIR).resolve() != database_dir
    ):
        raise AbAcceptanceError("named profile environment did not select the trial paths")
    for candidate in (baseline_dir, database_dir):
        validate_profile_directory(
            candidate, source_dir, profile,
            expected_files=3977, expected_images=3967,
            expected_databases=8,
        )
    baseline_tags = tag_association_summaries(baseline_dir, profile)
    before_tags = tag_association_summaries(database_dir, profile)
    if before_tags != baseline_tags:
        raise AbAcceptanceError("trial tag associations differ from the baseline before processing")
    runtime = gpu_remote_inference.preflight([workload])
    targets = runtime.get("targets") or []
    if (
        len(targets) != 2
        or any(len(target.get("gpu_ids") or []) != 1 for target in targets)
        or any(int(target.get("request_capacity", -1)) != int(expected_capacity)
               for target in targets)
    ):
        raise AbAcceptanceError("remote routes do not match the trial capacity")
    dimension = "tags_wd" if workload == "wd" else "tags_ram"
    started_at = time.time()
    if not converge_run.start(
        {dimension: "all"},
        read_order="leaf-folder",
        source_read_mode="read-once-fanout",
    ):
        raise AbAcceptanceError("Controller refused to start the isolated trial")
    measured = wait_for_trial(
        converge_run.get_state,
        warmup_items=64 if workload == "wd" else 128,
        monitor=DmonMonitor(ssh_target),
        poll=lambda: time.sleep(float(poll_seconds)),
    )
    state = measured["state"]
    if (
        int(state.get("success", -1)) != int(limit)
        or int(state.get("errors", -1)) != 0
        or int(state.get("tag_persistence_retries", -1)) != 0
        or state.get("fatal_error")
    ):
        raise AbAcceptanceError("Controller trial did not complete exactly once without errors")
    processed = processed_file_ids_digest(
        database_dir, profile, dimension, started_at
    )
    if int(processed["count"]) != int(limit):
        raise AbAcceptanceError("trial signature updates do not match the required file count")
    after_tags = tag_association_summaries(database_dir, profile)
    if after_tags != baseline_tags:
        raise AbAcceptanceError("trial changed tag association semantics")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
        timeout=30, check=True,
    ).stdout.strip()
    return {
        "schema": TRIAL_SCHEMA,
        "schema_version": 1,
        "run_id": str(uuid.uuid4()),
        "profile": str(profile),
        "workload": workload,
        "request_capacity": int(expected_capacity),
        "ram_execution_batch": int(ram_execution_batch),
        "git_head": head,
        "processed_file_count": int(processed["count"]),
        "processed_file_ids_sha256": processed["sha256"],
        "tag_association_sha256": after_tags[dimension]["association_sha256"],
        "steady_items": measured["steady_items"],
        "steady_seconds": measured["steady_seconds"],
        "steady_items_per_second": measured["steady_items_per_second"],
        "errors": int(state.get("errors", 0)),
        "retries": int(state.get("tag_persistence_retries", 0)),
        "pipeline_timings": measured["pipeline_timings"],
        "gpu_activity": measured["gpu_activity"],
        "workers": workers,
    }


def _one_value(trials, key, message):
    values = {trial.get(key) for trial in trials}
    if len(values) != 1 or None in values:
        raise AbAcceptanceError(message)
    return values.pop()


def evaluate_trials(trials, minimum_speedup=1.05) -> dict:
    trials = list(trials)
    if len(trials) != 6:
        raise AbAcceptanceError("exactly six paired trials are required")
    if [trial.get("request_capacity") for trial in trials] != CAPACITY_SEQUENCE:
        raise AbAcceptanceError("capacity sequence must be 1,2,2,1,1,2")
    if any(
        trial.get("schema") != TRIAL_SCHEMA
        or int(trial.get("schema_version", -1)) != 1
        for trial in trials
    ):
        raise AbAcceptanceError("trial schema is invalid")
    workload = _one_value(trials, "workload", "workload drift across trials")
    if workload not in {"wd", "ram"}:
        raise AbAcceptanceError("trial workload must be wd or ram")
    git_head = _one_value(trials, "git_head", "Git HEAD drift across trials")
    ram_batch = _one_value(
        trials, "ram_execution_batch", "RAM execution batch drift across trials"
    )
    processed_digest = _one_value(
        trials, "processed_file_ids_sha256", "processed file set drift"
    )
    association_digest = _one_value(
        trials, "tag_association_sha256", "tag association drift"
    )
    throughputs = []
    for trial in trials:
        if int(trial.get("errors", -1)) != 0 or int(trial.get("retries", -1)) != 0:
            raise AbAcceptanceError("trial contains errors or retries")
        throughput = float(trial.get("steady_items_per_second", 0.0))
        if not math.isfinite(throughput) or throughput <= 0.0:
            raise AbAcceptanceError("trial throughput is invalid")
        workers = trial.get("workers") or []
        if (
            len(workers) != 2
            or sorted(int(item.get("physical_gpu", -1)) for item in workers) != [0, 1]
            or len({int(item.get("pid", -1)) for item in workers}) != 2
        ):
            raise AbAcceptanceError("trial Worker mapping is invalid")
        activity = trial.get("gpu_activity") or {}
        if int(activity.get("aligned_samples", 0)) < 1:
            raise AbAcceptanceError("trial GPU activity is missing")
        if trial["request_capacity"] == 2 and int(
            activity.get("both_idle_samples", -1)
        ) != 0:
            raise AbAcceptanceError("capacity 2 has nonzero both-idle samples")
        throughputs.append(throughput)
    baseline = statistics.median(
        value for value, trial in zip(throughputs, trials)
        if trial["request_capacity"] == 1
    )
    candidate = statistics.median(
        value for value, trial in zip(throughputs, trials)
        if trial["request_capacity"] == 2
    )
    speedup = candidate / baseline
    if speedup < float(minimum_speedup):
        raise AbAcceptanceError("capacity 2 did not reach the five percent throughput gate")
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "status": "passed",
        "workload": workload,
        "git_head": git_head,
        "ram_execution_batch": int(ram_batch),
        "capacity_sequence": list(CAPACITY_SEQUENCE),
        "processed_file_ids_sha256": processed_digest,
        "tag_association_sha256": association_digest,
        "baseline_median_items_per_second": baseline,
        "candidate_median_items_per_second": candidate,
        "speedup": speedup,
        "minimum_speedup": float(minimum_speedup),
    }


def _write_new(path: Path, value: dict) -> None:
    if path.exists() or path.is_symlink():
        raise AbAcceptanceError(f"refusing to overwrite A/B evidence: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--source-dir", type=Path, required=True)
    run.add_argument("--database-dir", type=Path, required=True)
    run.add_argument("--baseline-dir", type=Path, required=True)
    run.add_argument("--profile", default="test")
    run.add_argument("--workload", choices=("wd", "ram"), required=True)
    run.add_argument("--expected-capacity", type=int, choices=(1, 2), required=True)
    run.add_argument("--ram-execution-batch", type=int, choices=(1, 16, 32), required=True)
    run.add_argument("--worker-state", type=Path, required=True)
    run.add_argument("--ssh", required=True)
    run.add_argument("--limit", type=int, default=1280)
    run.add_argument("--poll-seconds", type=float, default=0.25)
    run.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--trial", action="append", type=Path, required=True)
    compare.add_argument("--minimum-speedup", type=float, default=1.05)
    compare.add_argument("--output", type=Path, required=True)
    diagnose = commands.add_parser("diagnose")
    diagnose.add_argument("--baseline-dir", type=Path, required=True)
    diagnose.add_argument("--candidate-dir", type=Path, required=True)
    diagnose.add_argument("--profile", default="test")
    diagnose.add_argument("--workload", choices=("wd", "ram"), required=True)
    diagnose.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        result = run_controller_trial(
            source_dir=args.source_dir,
            database_dir=args.database_dir,
            baseline_dir=args.baseline_dir,
            profile=args.profile,
            workload=args.workload,
            expected_capacity=args.expected_capacity,
            ram_execution_batch=args.ram_execution_batch,
            worker_state=json.loads(args.worker_state.read_text(encoding="utf-8")),
            ssh_target=args.ssh,
            limit=args.limit,
            poll_seconds=args.poll_seconds,
        )
    elif args.command == "compare":
        result = evaluate_trials(
            [json.loads(path.read_text(encoding="utf-8")) for path in args.trial],
            minimum_speedup=args.minimum_speedup,
        )
    else:
        result = anonymous_tag_drift(
            args.baseline_dir, args.candidate_dir, args.profile, args.workload
        )
    _write_new(args.output, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
