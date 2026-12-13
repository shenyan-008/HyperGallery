# PURPOSE: Capture path-free PID-to-GPU evidence for two isolated P100 Workers.
# WHEN: Record exact Worker identity before Controller-level P100 trials.
# MAINTAIN: Read only whitelisted process variables and hash the validated working directory.
# DO NOT: Read tokens, print paths, change processes, inspect media, or contact inference endpoints.
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import PurePosixPath, Path
import subprocess


class WorkerStateError(RuntimeError):
    pass


def _run_text(run, command) -> str:
    result = run(
        command, capture_output=True, text=True, timeout=30, check=True
    )
    return str(result.stdout).strip()


def _csv_map(output: str, key_type=str) -> dict:
    values = {}
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            continue
        values[key_type(fields[0])] = fields[1]
    return values


def _process_environment(run, ssh_target: str, pid: int) -> dict[str, str]:
    names = (
        "CUDA_VISIBLE_DEVICES",
        "AISMART_MEDIA_MAX_CONCURRENT",
        "AISMART_RAM_EXECUTION_BATCH",
    )
    pattern = "|".join(names)
    command = (
        f"grep -z -E '^({pattern})=' /proc/{pid}/environ "
        "| tr '\\0' '\\n'"
    )
    output = _run_text(run, ["ssh", ssh_target, command])
    values = {}
    for line in output.splitlines():
        name, separator, value = line.partition("=")
        if separator and name in names:
            values[name] = value
    if set(values) != set(names):
        raise WorkerStateError("Worker process environment evidence is incomplete")
    return values


def capture_worker_state(
    ssh_target, pids, expected_dir, *, expected_capacity,
    expected_ram_execution_batch, run=subprocess.run,
) -> dict:
    pids = [int(pid) for pid in pids]
    if len(pids) != 2 or len(set(pids)) != 2 or any(pid < 1 for pid in pids):
        raise WorkerStateError("exactly two distinct positive Worker PIDs are required")
    expected_dir = str(PurePosixPath(str(expected_dir)))
    gpu_uuids = _csv_map(_run_text(run, [
        "ssh", ssh_target, "nvidia-smi", "--query-gpu=index,uuid",
        "--format=csv,noheader,nounits",
    ]), int)
    process_uuids = _csv_map(_run_text(run, [
        "ssh", ssh_target, "nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
        "--format=csv,noheader,nounits",
    ]), int)
    uuid_to_gpu = {uuid: index for index, uuid in gpu_uuids.items()}
    workers = []
    for pid in pids:
        cwd = _run_text(run, [
            "ssh", ssh_target, "readlink", "-f", f"/proc/{pid}/cwd",
        ])
        if cwd != expected_dir:
            raise WorkerStateError("Worker cwd does not match the expected candidate")
        environment = _process_environment(run, ssh_target, pid)
        gpu_uuid = process_uuids.get(pid)
        physical_gpu = uuid_to_gpu.get(gpu_uuid)
        if physical_gpu is None or int(environment["CUDA_VISIBLE_DEVICES"]) != physical_gpu:
            raise WorkerStateError("Worker PID-to-GPU mapping is inconsistent")
        if int(environment["AISMART_MEDIA_MAX_CONCURRENT"]) != int(expected_capacity):
            raise WorkerStateError("Worker capacity does not match the trial")
        if int(environment["AISMART_RAM_EXECUTION_BATCH"]) != int(
            expected_ram_execution_batch
        ):
            raise WorkerStateError("Worker RAM execution batch does not match the trial")
        workers.append({
            "pid": pid,
            "physical_gpu": int(physical_gpu),
            "logical_gpu": 0,
            "gpu_uuid": str(gpu_uuid),
            "cwd_sha256": hashlib.sha256(cwd.encode("utf-8")).hexdigest(),
            "request_capacity": int(expected_capacity),
            "ram_execution_batch": int(expected_ram_execution_batch),
        })
    workers.sort(key=lambda item: item["physical_gpu"])
    if [item["physical_gpu"] for item in workers] != [0, 1]:
        raise WorkerStateError("Workers must map one-to-one to physical GPUs 0 and 1")
    return {"schema": "p100-worker-state", "schema_version": 1, "workers": workers}


def _write_new(path: Path, value: dict) -> None:
    if path.exists() or path.is_symlink():
        raise WorkerStateError(f"refusing to overwrite Worker evidence: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssh", required=True)
    parser.add_argument("--pid", action="append", type=int, required=True)
    parser.add_argument("--expected-dir", required=True)
    parser.add_argument("--expected-capacity", type=int, choices=(1, 2), required=True)
    parser.add_argument("--expected-ram-execution-batch", type=int, choices=(1, 16, 32), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = capture_worker_state(
        args.ssh, args.pid, args.expected_dir,
        expected_capacity=args.expected_capacity,
        expected_ram_execution_batch=args.expected_ram_execution_batch,
    )
    _write_new(args.output, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
