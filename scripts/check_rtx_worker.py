# PURPOSE: Perform one authenticated scoped RTX Worker preflight and print numeric evidence.
# WHEN: Validate a single model without loading unrelated Worker models or reading media.
# MAINTAIN: Report workload, route count, GPU IDs, and configuration hash only.
# DO NOT: Print credentials, model paths, labels, source metadata, or media content.
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOCAL_ENDPOINTS = {"http://127.0.0.1:8790", "http://localhost:8790"}


def apply_diagnostic_overrides(url: str | None, token_file: Path | None) -> None:
    if not url and token_file is None:
        return
    if not url or token_file is None:
        raise RuntimeError("--url and --token-file must be provided together")
    endpoint = url.rstrip("/")
    if endpoint not in LOCAL_ENDPOINTS:
        raise RuntimeError("RTX diagnostic requires exactly one local Worker")
    token_path = token_file.expanduser().resolve()
    if not token_path.is_file() or token_path.stat().st_size == 0:
        raise RuntimeError("RTX diagnostic token file is missing or empty")
    os.environ["AISMART_GPU_PROCESS_WORKER_URL"] = endpoint
    os.environ["AISMART_GPU_PROCESS_WORKER_TOKEN_FILE"] = str(token_path)


def summarize(runtime: dict, workload: str) -> dict:
    targets = list(runtime.get("targets") or [])
    config_hash = str(runtime.get("config_hash") or "")
    if not targets or len(config_hash) != 64:
        raise RuntimeError("RTX Worker scoped preflight is incomplete")
    gpu_ids = sorted({
        int(gpu_id)
        for target in targets
        for gpu_id in target.get("gpu_ids", [])
    })
    if not gpu_ids:
        raise RuntimeError("RTX Worker scoped preflight exposed no GPU")
    return {
        "workload": workload,
        "routes": len(targets),
        "gpu_ids": gpu_ids,
        "config_hash": config_hash,
    }


def summarize_diagnostic(response: dict, workload: str) -> dict:
    media = response.get("capabilities", {}).get("gpu_workloads", {})
    smoke = media.get("smoke_by_gpu", {})
    statuses = {}
    for gpu_id, workloads in smoke.items():
        value = workloads.get(workload)
        statuses[str(int(gpu_id))] = "ok" if value is True else str(value).split(":", 1)[0]
    return {
        "workload": workload,
        "available": bool(media.get("available")),
        "gpu_ids": [int(value) for value in media.get("gpu_ids", [])],
        "config_hash": str(media.get("config_hash") or ""),
        "smoke_status_by_gpu": statuses,
    }


def summarize_face_diagnostic(response: dict) -> dict:
    face = response.get("capabilities", {}).get("face_inference", {})
    return {
        "workload": "face",
        "available": bool(face.get("available")),
        "gpu_ids": [int(value) for value in face.get("gpu_ids", [])],
        "config_hash": str(face.get("config_hash") or ""),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=("search", "wd", "ram", "scene"), required=True)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--url")
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args(argv)
    apply_diagnostic_overrides(args.url, args.token_file)
    from services import gpu_remote_inference

    if args.diagnose:
        endpoints = gpu_remote_inference._endpoints()
        if len(endpoints) != 1 or endpoints[0] not in LOCAL_ENDPOINTS:
            raise RuntimeError("RTX diagnostic requires exactly one local Worker")
        response = gpu_remote_inference._json_get(
            endpoints[0] + "/v1/handshake?workloads=" + args.workload,
            gpu_remote_inference._token(),
        )
        result = summarize_diagnostic(response, args.workload)
    else:
        result = summarize(gpu_remote_inference.preflight([args.workload]), args.workload)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
