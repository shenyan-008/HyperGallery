# PURPOSE: Verify the remote Python runtime required for Gallery P100 face processing.
# WHEN: Run on a configured CUDA host before any Gallery source file is transferred or processed.
# MAINTAIN: Report JSON-only capability facts without loading Gallery databases or media.
# DO NOT: Read source photos, connect to Gallery SQLite files, download models, or change runtime configuration.
"""Emit a small, machine-readable P100 face-runtime capability report."""

from __future__ import annotations

import json


def main() -> int:
    report: dict[str, object] = {"ok": False}
    try:
        import torch

        report["torch_version"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["gpu_count"] = int(torch.cuda.device_count())
        report["gpu_names"] = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
    except Exception as exc:
        report["torch_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import onnxruntime as ort

        report["onnxruntime_version"] = ort.__version__
        report["onnxruntime_providers"] = ort.get_available_providers()
    except Exception as exc:
        report["onnxruntime_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import insightface

        report["insightface_version"] = insightface.__version__
    except Exception as exc:
        report["insightface_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import faiss

        report["faiss_version"] = getattr(faiss, "__version__", "unknown")
        report["faiss_gpu_count"] = int(getattr(faiss, "get_num_gpus", lambda: 0)())
        report["faiss_gpu_ivfflat_available"] = bool(
            hasattr(faiss, "GpuIndexIVFFlat")
            and hasattr(faiss, "StandardGpuResources")
        )
    except Exception as exc:
        report["faiss_error"] = f"{type(exc).__name__}: {exc}"

    report["face_runtime_ok"] = bool(
        report.get("cuda_available")
        and int(report.get("gpu_count", 0)) >= 2
        and "CUDAExecutionProvider" in report.get("onnxruntime_providers", [])
        and "insightface_version" in report
    )
    report["faiss_runtime_ok"] = bool(
        int(report.get("faiss_gpu_count", 0)) >= 2
        and report.get("faiss_gpu_ivfflat_available")
    )
    report["ok"] = bool(report["face_runtime_ok"] and report["faiss_runtime_ok"])
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
