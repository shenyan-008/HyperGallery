# PURPOSE: Calibrate one Windows RTX GPU with numeric-only real test-library workload evidence.
# WHEN: Select bounded execution batches before RTX bare-metal full-library processing.
# MAINTAIN: Read thumbnail BLOBs read-only, validate every result, and never print paths or tokens.
# DO NOT: Download models, write profile databases, inspect media, or contact non-local Workers.
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import threading
import time


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

WORKLOADS = ("search", "wd", "ram", "scene")


def _load_thumbnail_payloads(count: int) -> list[bytes]:
    import config

    uri = Path(config.THUMBNAIL_DB_PATH).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        rows = connection.execute(
            "SELECT data FROM thumbnails WHERE length(data) > 0 ORDER BY key LIMIT ?",
            (int(count),),
        ).fetchall()
    finally:
        connection.close()
    payloads = [bytes(row[0]) for row in rows]
    if len(payloads) != count:
        raise RuntimeError("profile thumbnail database has insufficient benchmark payloads")
    return payloads


def _gpu_sample() -> tuple[int, int] | None:
    completed = subprocess.run(
        [
            "nvidia-smi.exe", "--id=0",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, timeout=5, check=False,
    )
    if completed.returncode:
        return None
    try:
        memory, utilization = completed.stdout.strip().splitlines()[0].split(",")
        return int(memory.strip()), int(utilization.strip())
    except (IndexError, ValueError):
        return None


def _sample_until(stopped: threading.Event, samples: list[tuple[int, int]]) -> None:
    while not stopped.wait(0.1):
        value = _gpu_sample()
        if value is not None:
            samples.append(value)


def _summarize(workload, request_size, durations, gpu_samples):
    if not durations:
        raise ValueError("at least one measurement is required")
    median_seconds = statistics.median(float(value) for value in durations)
    nonzero = sum(int(utilization) > 0 for _memory, utilization in gpu_samples)
    sample_count = len(gpu_samples)
    return {
        "workload": str(workload),
        "request_size": int(request_size),
        "runs_seconds": [float(value) for value in durations],
        "median_seconds": median_seconds,
        "effective_items_per_second": int(request_size) / median_seconds,
        "validated_items": int(request_size) * len(durations),
        "peak_memory_mib": max((int(memory) for memory, _util in gpu_samples), default=0),
        "gpu_nonzero_samples": nonzero,
        "gpu_sample_count": sample_count,
        "gpu_nonzero_percent": (nonzero * 100.0 / sample_count) if sample_count else 0.0,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--workload", required=True, choices=WORKLOADS)
    parser.add_argument("--request-size", type=int, choices=range(1, 65), default=64)
    parser.add_argument("--iterations", type=int, choices=range(1, 11), default=3)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    from services import gpu_remote_inference
    from scripts.p100_dual_gpu_benchmark import _infer

    payloads = _load_thumbnail_payloads(args.request_size)
    runtime = gpu_remote_inference.preflight([args.workload])
    targets = runtime.get("targets") or []
    if len(targets) != 1 or len(targets[0].get("gpu_ids") or []) != 1:
        raise RuntimeError("RTX benchmark requires exactly one one-GPU Worker target")
    route = {
        "endpoint": targets[0]["endpoint"],
        "token": targets[0]["token"],
        "gpu_id": int(targets[0]["gpu_ids"][0]),
    }
    if route["endpoint"] not in {"http://127.0.0.1:8790", "http://localhost:8790"}:
        raise RuntimeError("RTX benchmark is restricted to the local Worker")

    _infer(runtime, route, payloads, args.workload)
    durations = []
    samples = []
    first_sample = _gpu_sample()
    if first_sample is not None:
        samples.append(first_sample)
    stopped = threading.Event()
    sampler = threading.Thread(target=_sample_until, args=(stopped, samples), daemon=True)
    sampler.start()
    try:
        for _index in range(args.iterations):
            started = time.perf_counter()
            completed = _infer(runtime, route, payloads, args.workload)
            elapsed = time.perf_counter() - started
            if completed != args.request_size:
                raise RuntimeError("RTX benchmark did not validate every requested result")
            durations.append(elapsed)
    finally:
        stopped.set()
        sampler.join(timeout=5)
    last_sample = _gpu_sample()
    if last_sample is not None:
        samples.append(last_sample)
    result = _summarize(args.workload, args.request_size, durations, samples)
    result.update({
        "config_hash": runtime["config_hash"],
        "gpu_id": route["gpu_id"],
        "iterations": args.iterations,
        "result_valid_percent": 100.0,
    })
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
