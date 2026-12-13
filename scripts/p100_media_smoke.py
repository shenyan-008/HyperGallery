# PURPOSE: Exercise one authenticated GPU media batch using generated images only.
# WHEN: Diagnose or validate a remote WD/RAM Worker without accessing a Gallery library.
# MAINTAIN: Keep output numeric and avoid persisting media, tokens, or source paths.
# DO NOT: Read Gallery media, write a database, or print Worker credentials.
from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _payloads(count: int) -> list[bytes]:
    values = []
    for index in range(count):
        image = Image.new("RGB", (48, 48), ((31 * index) % 256, 127, 223))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        values.append(buffer.getvalue())
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=("wd", "ram"), required=True)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args(argv)
    if not 1 <= args.count <= 64:
        parser.error("--count must be between 1 and 64")

    from services import gpu_remote_inference

    runtime = gpu_remote_inference.preflight([args.workload])
    results = gpu_remote_inference.infer_batch(_payloads(args.count), [args.workload])
    tag_counts = []
    finite = True
    for result in results:
        tags = result[args.workload]["tags"]
        tag_counts.append(len(tags))
        finite = finite and all(math.isfinite(float(tag["score"])) for tag in tags)
    gpu_ids = sorted({int(gpu_id) for target in runtime["targets"] for gpu_id in target["gpu_ids"]})
    print(json.dumps({
        "workload": args.workload,
        "items": len(results),
        "tag_counts": tag_counts,
        "finite_scores": finite,
        "worker_gpu_ids": gpu_ids,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
