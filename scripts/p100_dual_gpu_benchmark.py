# PURPOSE: Measure serial versus concurrent dual-GPU media inference.
# WHEN: Quantify whether two P100 GPUs provide near-2x inference throughput.
# MAINTAIN: Warm both routes, validate every result, and report raw timings and speedup.
# DO NOT: Use production media, write databases, persist payloads, or print credentials.
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.p100_media_smoke import _payloads


def _batch_size(workload):
    if workload == "wd":
        return 32
    if workload == "search":
        return 8
    if workload == "scene":
        return 32
    return 64


def _test_scene_payloads(count, profile):
    if profile != "test":
        raise RuntimeError("Places365 benchmark is restricted to the test profile")
    repository_root = Path(__file__).resolve().parents[1]
    os.environ["AISMART_LIBRARY_FORCE_NAMED_PROFILES"] = "1"
    os.environ["AISMART_LIBRARY_PROFILES"] = "test"
    os.environ["AISMART_LIBRARY_TEST_SOURCE_DIR"] = str(repository_root / "Photos_TEST")
    os.environ["AISMART_LIBRARY_TEST_DATABASE_DIR"] = str(repository_root / "database" / "test")
    os.environ["AISMART_DEFAULT_PROFILE"] = profile
    import config
    from services.thumb_store import make_thumbnail_key

    files_uri = Path(config.DATABASE_PATH).resolve().as_uri() + "?mode=ro"
    thumbs_uri = Path(config.THUMBNAIL_DB_PATH).resolve().as_uri() + "?mode=ro"
    files_connection = sqlite3.connect(files_uri, uri=True)
    thumbs_connection = sqlite3.connect(thumbs_uri, uri=True)
    try:
        rows = files_connection.execute(
            "SELECT relative_path FROM files "
            "WHERE is_excluded=0 AND file_type='image' ORDER BY id"
        )
        payloads = []
        for (relative_path,) in rows:
            key = make_thumbnail_key(relative_path)
            item = thumbs_connection.execute(
                "SELECT data FROM thumbnails WHERE key=?", (key,)
            ).fetchone()
            if item and item[0]:
                payloads.append(bytes(item[0]))
            if len(payloads) == count:
                break
    finally:
        files_connection.close()
        thumbs_connection.close()
    if len(payloads) != count:
        raise RuntimeError("test profile does not contain enough current thumbnails")
    return payloads


def _infer(runtime, route, payloads, workload, timing_sink=None):
    from services import gpu_remote_inference

    results = gpu_remote_inference._post(
        route, runtime, "image", [workload], payloads, timing_sink=timing_sink
    )
    if len(results) != len(payloads):
        raise RuntimeError("GPU worker returned an incomplete benchmark batch")
    for result in results:
        if workload == "search":
            vector = gpu_remote_inference.decode_embedding(result[workload])
            if int(vector.size) != 1152:
                raise RuntimeError("GPU worker returned an invalid search embedding")
            continue
        if workload == "scene":
            gpu_remote_inference.decode_scenes(result[workload])
            continue
        tags = result[workload]["tags"]
        if not tags or not all(math.isfinite(float(tag["score"])) for tag in tags):
            raise RuntimeError("GPU worker returned invalid benchmark tags")
    return len(results)


def _measure(runtime, routes, payloads, workload, concurrent, timing_sink=None):
    started = time.perf_counter()
    if concurrent:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(_infer, runtime, route, payloads, workload, timing_sink)
                for route in routes
            ]
            completed = sum(future.result() for future in futures)
    else:
        completed = sum(
            _infer(runtime, route, payloads, workload, timing_sink) for route in routes
        )
    return time.perf_counter() - started, completed


def _steady_lane(runtime, route, payloads, workload, batches, barrier, timing_sink=None):
    barrier.wait(timeout=30)
    return sum(
        _infer(runtime, route, payloads, workload, timing_sink) for _ in range(batches)
    )


def _measure_steady(
    runtime, routes, payloads, workload, batches_per_lane, timing_sink=None
):
    lanes_per_route = 2
    lane_count = len(routes) * lanes_per_route
    barrier = threading.Barrier(lane_count)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=lane_count) as pool:
        futures = [
            pool.submit(
                _steady_lane,
                runtime,
                route,
                payloads,
                workload,
                batches_per_lane,
                barrier,
                timing_sink,
            )
            for route in routes
            for _ in range(lanes_per_route)
        ]
        completed = sum(future.result() for future in futures)
    return time.perf_counter() - started, completed


def _measurement_metadata(routes, timing_samples):
    names = sorted({name for sample in timing_samples for name in sample})
    summaries = {}
    for name in names:
        values = [float(sample[name]) for sample in timing_samples if name in sample]
        summaries[name] = {
            "count": len(values),
            "mean": statistics.fmean(values),
            "max": max(values),
            "total": sum(values),
        }
    return {
        "benchmark_scope": "dual_gpu_worker_scaling_only",
        "controller_pipeline": False,
        "request_capacities": [
            int(route.get("request_capacity", 1)) for route in routes
        ],
        "timings_ms": summaries,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=("wd", "ram", "search", "scene"), default="ram")
    parser.add_argument("--profile", default="test")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--steady-batches", type=int, default=0)
    parser.add_argument("--steady-only", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.steady_batches <= 100:
        parser.error("--steady-batches must be between 0 and 100")
    if args.steady_only and not args.steady_batches:
        parser.error("--steady-only requires --steady-batches")

    from services import gpu_remote_inference

    batch_size = args.batch_size or _batch_size(args.workload)
    if not 1 <= batch_size <= 64:
        parser.error("--batch-size must be between 1 and 64")
    payloads = (
        _test_scene_payloads(batch_size, args.profile)
        if args.workload == "scene"
        else _payloads(batch_size)
    )
    runtime = gpu_remote_inference.preflight([args.workload])
    routes = [
        {
            "endpoint": target["endpoint"],
            "token": target["token"],
            "gpu_id": int(target["gpu_ids"][0]),
            "request_capacity": int(target.get("request_capacity", 1)),
        }
        for target in runtime["targets"]
        if len(target["gpu_ids"]) == 1
    ]
    if len(routes) != 2:
        raise RuntimeError(f"benchmark requires two one-GPU worker endpoints, got {routes}")

    for route in routes:
        _infer(runtime, route, payloads, args.workload)
    timing_samples = []
    timing_lock = threading.Lock()

    def collect_timing(values):
        with timing_lock:
            timing_samples.append(dict(values))

    if args.steady_only:
        steady_seconds, steady_items = _measure_steady(
            runtime, routes, payloads, args.workload, args.steady_batches, collect_timing
        )
        result = {
            "workload": args.workload,
            "worker_endpoints": [route["endpoint"] for route in routes],
            "target_count": len(runtime["targets"]),
            "batch_size": batch_size,
            "steady_batches_per_lane": args.steady_batches,
            "steady_inflight_per_worker": 2,
            "steady_items": steady_items,
            "steady_items_per_second": steady_items / steady_seconds,
            "steady_seconds": steady_seconds,
        }
        result.update(_measurement_metadata(routes, timing_samples))
        print(json.dumps(result, sort_keys=True))
        return 0
    measurements = {"serial": [], "parallel": []}
    completed = 0
    for mode in ("serial", "parallel") * 3:
        elapsed, count = _measure(
            runtime, routes, payloads, args.workload,
            concurrent=mode == "parallel", timing_sink=collect_timing,
        )
        measurements[mode].append(elapsed)
        completed += count

    serial_seconds = statistics.median(measurements["serial"])
    parallel_seconds = statistics.median(measurements["parallel"])
    speedup = serial_seconds / parallel_seconds
    result = {
        "workload": args.workload,
        "worker_endpoints": [route["endpoint"] for route in routes],
        "target_count": len(runtime["targets"]),
        "items_per_measurement": batch_size * 2,
        "validated_items": completed,
        "serial_runs_seconds": measurements["serial"],
        "parallel_runs_seconds": measurements["parallel"],
        "serial_median_seconds": serial_seconds,
        "parallel_median_seconds": parallel_seconds,
        "speedup": speedup,
        "two_gpu_efficiency_percent": speedup * 50.0,
    }
    result.update(_measurement_metadata(routes, timing_samples))
    if args.steady_batches:
        steady_seconds, steady_items = _measure_steady(
            runtime, routes, payloads, args.workload, args.steady_batches, collect_timing
        )
        result.update({
            "steady_batches_per_lane": args.steady_batches,
            "steady_inflight_per_worker": 2,
            "steady_items": steady_items,
            "steady_items_per_second": steady_items / steady_seconds,
            "steady_seconds": steady_seconds,
        })
        result.update(_measurement_metadata(routes, timing_samples))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
