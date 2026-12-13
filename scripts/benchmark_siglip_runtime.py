# PURPOSE: Measure generated SigLIP preprocessing, H2D, and CUDA forward stages.
# WHEN: Localize P100 search request gaps without reading a Gallery library.
# MAINTAIN: Use synthetic images, synchronize CUDA timing, and report numeric results.
# DO NOT: Read media, download models, write databases, or persist generated payloads.
from __future__ import annotations

import argparse
import json
import statistics
import time

from PIL import Image


def _images(count: int):
    return [
        Image.new("RGB", (48, 48), ((index * 31) % 256, 127, 223))
        for index in range(count)
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args(argv)
    if not 1 <= args.count <= 64 or not 1 <= args.rounds <= 20:
        parser.error("count must be 1..64 and rounds must be 1..20")

    import torch
    from transformers import AutoImageProcessor, AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda:0")
    processor = AutoImageProcessor.from_pretrained(
        args.model_dir, local_files_only=True, use_fast=False
    )
    model = AutoModel.from_pretrained(
        args.model_dir,
        local_files_only=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to(device=device, dtype=torch.float32).eval()
    images = _images(args.count)

    warm = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    with torch.inference_mode():
        model.get_image_features(pixel_values=warm)
    torch.cuda.synchronize()

    preprocess_runs = []
    copy_runs = []
    forward_runs = []
    wall_runs = []
    dimensions = []
    for _ in range(args.rounds):
        wall_started = time.perf_counter()
        preprocess_started = time.perf_counter()
        cpu_batch = processor(images=images, return_tensors="pt")["pixel_values"]
        preprocess_runs.append(time.perf_counter() - preprocess_started)

        copy_start = torch.cuda.Event(enable_timing=True)
        copy_end = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        copy_start.record()
        gpu_batch = cpu_batch.to(device=device, dtype=torch.float32)
        copy_end.record()
        with torch.inference_mode():
            vectors = model.get_image_features(pixel_values=gpu_batch)
            vectors = vectors / vectors.norm(dim=-1, keepdim=True)
        forward_end.record()
        forward_end.synchronize()
        copy_runs.append(copy_start.elapsed_time(copy_end) / 1000.0)
        forward_runs.append(copy_end.elapsed_time(forward_end) / 1000.0)
        wall_runs.append(time.perf_counter() - wall_started)
        dimensions.append(int(vectors.shape[-1]))

    print(json.dumps({
        "batch": args.count,
        "copy_median_seconds": statistics.median(copy_runs),
        "copy_runs_seconds": copy_runs,
        "device": str(device),
        "dimensions": dimensions,
        "forward_median_seconds": statistics.median(forward_runs),
        "forward_runs_seconds": forward_runs,
        "preprocess_median_seconds": statistics.median(preprocess_runs),
        "preprocess_runs_seconds": preprocess_runs,
        "wall_median_seconds": statistics.median(wall_runs),
        "wall_runs_seconds": wall_runs,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
