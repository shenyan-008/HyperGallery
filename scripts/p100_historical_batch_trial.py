# PURPOSE: Run one historical Controller RAM trial with a strictly synchronized dual-P100 monitor.
# WHEN: Compare isolated RAM execution batches without including AI or operator wait time in GPU samples.
# MAINTAIN: Keep the Controller command identical across batches and persist path-free numeric evidence.
# DO NOT: Read media visually, expose tokens, alter Worker behavior, or overwrite evidence files.
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.p100_gpu_activity_monitor import summarize_dmon


SUCCESS_PATTERN = re.compile(r"\[process\] finished: success (\d+), errors (\d+)")
MONITOR_SAMPLES = 180


class HistoricalTrialError(RuntimeError):
    pass


def _first_aligned_samples(output: str, sample_count: int) -> str:
    kept = []
    counts = {0: 0, 1: 0}
    for line in str(output).splitlines():
        fields = line.split()
        if len(fields) < 9 or not fields[0].isdigit():
            continue
        gpu_id = int(fields[0])
        if gpu_id in counts and counts[gpu_id] < sample_count:
            kept.append(line)
            counts[gpu_id] += 1
    if any(count != sample_count for count in counts.values()):
        raise HistoricalTrialError("fixed dmon output is shorter than the Controller window")
    return "\n".join(kept)


class FixedCountDmonMonitor:
    def __init__(self, ssh_target: str, *, popen=subprocess.Popen):
        self.ssh_target = str(ssh_target)
        self._popen = popen
        self._process = None

    def start(self) -> None:
        if self._process is not None:
            raise HistoricalTrialError("GPU activity monitor is already running")
        self._process = self._popen(
            [
                "ssh", self.ssh_target, "nvidia-smi", "dmon", "-i", "0,1",
                "-s", "um", "-d", "1", "-c", str(MONITOR_SAMPLES),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def stop(self, elapsed_seconds: float) -> dict:
        if self._process is None:
            raise HistoricalTrialError("GPU activity monitor was not started")
        process = self._process
        self._process = None
        output, stderr = process.communicate(timeout=MONITOR_SAMPLES + 30)
        if process.returncode != 0:
            raise HistoricalTrialError(
                "fixed dmon monitor failed: " + (stderr or "unknown error").strip()
            )
        full = summarize_dmon(output)
        target = min(MONITOR_SAMPLES, max(2, int(math.ceil(elapsed_seconds))))
        result = summarize_dmon(_first_aligned_samples(output, target))
        result["captured_samples"] = int(full["aligned_samples"])
        result["controller_sample_target"] = target
        return result


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _git_head(directory: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout.strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssh", required=True)
    parser.add_argument("--token-path", required=True)
    parser.add_argument("--worker-url", action="append", required=True)
    parser.add_argument("--worker-state", type=Path, required=True)
    parser.add_argument("--worker-commit", required=True)
    parser.add_argument("--worker-artifact-sha256", required=True)
    parser.add_argument("--controller-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--database-dir", type=Path, required=True)
    parser.add_argument("--profile", default="test")
    parser.add_argument("--ram-execution-batch", type=int, choices=(1, 16), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    repository_root = Path(__file__).resolve().parents[1]
    controller_dir = args.controller_dir.resolve()
    source_dir = args.source_dir.resolve()
    database_dir = args.database_dir.resolve()
    output = args.output.resolve()
    stdout_path = output.with_suffix(output.suffix + ".stdout.log")
    stderr_path = output.with_suffix(output.suffix + ".stderr.log")
    for path in (output, stdout_path, stderr_path):
        if path.exists() or path.is_symlink():
            raise HistoricalTrialError(f"refusing to overwrite evidence: {path.name}")
    if len(args.worker_url) != 2 or len(set(args.worker_url)) != 2:
        raise HistoricalTrialError("exactly two distinct Worker URLs are required")
    if not controller_dir.joinpath("cli.py").is_file():
        raise HistoricalTrialError("historical Controller cli.py is unavailable")
    worker_state = json.loads(args.worker_state.read_text(encoding="utf-8"))
    workers = worker_state.get("workers") or []
    if (
        len(workers) != 2
        or any(int(item.get("ram_execution_batch", -1)) != args.ram_execution_batch for item in workers)
        or any(int(item.get("request_capacity", -1)) != 2 for item in workers)
    ):
        raise HistoricalTrialError("Worker state does not match the requested historical trial")

    command = [
        sys.executable,
        str(repository_root / "scripts" / "run_with_worker_token.py"),
        "--ssh", args.ssh,
        "--token-path", args.token_path,
    ]
    for url in args.worker_url:
        command.extend(("--worker-url", url))
    command.extend((
        "--", sys.executable,
        str(repository_root / "scripts" / "run_named_profile.py"),
        "--profile", args.profile,
        "--source-dir", str(source_dir),
        "--database-dir", str(database_dir),
        "--", sys.executable,
        str(controller_dir / "cli.py"),
        "--profile", args.profile,
        "process",
        "--scope", "all",
        "--limit", "1280",
        "--only", "tags_ram",
        "--read-order", "leaf-folder",
        "--source-read-mode", "read-once-fanout",
        "--source-read-workers", "2",
        "--poll-interval", "0.25",
    ))

    monitor = FixedCountDmonMonitor(args.ssh)
    monitor.start()
    started = time.perf_counter()
    completed = None
    activity = None
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
    finally:
        elapsed = time.perf_counter() - started
        activity = monitor.stop(elapsed)

    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    _write_new(stdout_path, stdout)
    _write_new(stderr_path, stderr)
    matches = SUCCESS_PATTERN.findall(stdout)
    success = int(matches[-1][0]) if matches else -1
    errors = int(matches[-1][1]) if matches else -1
    result = {
        "schema": "p100-historical-batch-trial",
        "schema_version": 1,
        "profile": args.profile,
        "workload": "ram",
        "limit": 1280,
        "ram_execution_batch": args.ram_execution_batch,
        "request_capacity": 2,
        "worker_commit": args.worker_commit,
        "worker_artifact_sha256": args.worker_artifact_sha256.lower(),
        "controller_commit": _git_head(controller_dir),
        "workers": workers,
        "elapsed_seconds": elapsed,
        "items_per_second": 1280.0 / elapsed,
        "success": success,
        "errors": errors,
        "return_code": int(completed.returncode),
        "gpu_activity": activity,
        "stdout_sha256": _sha256_text(stdout),
        "stderr_sha256": _sha256_text(stderr),
    }
    _write_new(output, json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    if completed.returncode != 0 or success != 1280 or errors != 0:
        raise HistoricalTrialError("historical Controller trial did not complete cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
