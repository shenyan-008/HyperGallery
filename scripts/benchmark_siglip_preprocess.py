# PURPOSE: Compare slow and fast SigLIP image preprocessing with generated images only.
# WHEN: Diagnose CPU preparation gaps before changing the P100 search runtime.
# MAINTAIN: Keep inputs synthetic, report numeric timings, and verify tensor compatibility.
# DO NOT: Read Gallery media, load the embedding model, download files, or write databases.
from __future__ import annotations

import argparse
import json
import math
import statistics
import time

from PIL import Image


def _images(count: int):
    return [
        Image.new(
            "RGB",
            (1600 + (index % 3) * 137, 1200 + (index % 2) * 113),
            ((index * 31) % 256, (index * 67) % 256, (index * 101) % 256),
        )
        for index in range(count)
    ]


def _measure(processor, images, rounds: int):
    processor(images=images, return_tensors="pt")
    timings = []
    output = None
    for _ in range(rounds):
        started = time.perf_counter()
        output = processor(images=images, return_tensors="pt")["pixel_values"]
        timings.append(time.perf_counter() - started)
    return output, timings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args(argv)
    if not 1 <= args.count <= 64 or not 1 <= args.rounds <= 20:
        parser.error("count must be 1..64 and rounds must be 1..20")

    import torch
    from transformers import AutoImageProcessor

    images = _images(args.count)
    slow = AutoImageProcessor.from_pretrained(
        args.model_dir, local_files_only=True, use_fast=False
    )
    fast = AutoImageProcessor.from_pretrained(
        args.model_dir, local_files_only=True, use_fast=True
    )
    slow_output, slow_runs = _measure(slow, images, args.rounds)
    fast_output, fast_runs = _measure(fast, images, args.rounds)
    same_shape = tuple(slow_output.shape) == tuple(fast_output.shape)
    max_abs_difference = (
        float(torch.max(torch.abs(slow_output - fast_output)).item())
        if same_shape else math.inf
    )
    slow_median = statistics.median(slow_runs)
    fast_median = statistics.median(fast_runs)
    print(json.dumps({
        "count": args.count,
        "fast_class": type(fast).__name__,
        "fast_median_seconds": fast_median,
        "fast_runs_seconds": fast_runs,
        "max_abs_difference": max_abs_difference,
        "same_shape": same_shape,
        "shape": list(fast_output.shape),
        "slow_class": type(slow).__name__,
        "slow_median_seconds": slow_median,
        "slow_runs_seconds": slow_runs,
        "speedup": slow_median / fast_median,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
