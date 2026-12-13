# PURPOSE: Verify that a Faiss build executes IVF-Flat train/add/search kernels on each P100.
# WHEN: Run after building or upgrading the isolated aismart-p100 environment.
# MAINTAIN: Keep inputs synthetic, bounded, deterministic, and representative of the production worker.
# DO NOT: Read Gallery databases, embeddings, source media, or modify GPU configuration.
import argparse
import json
import os
import subprocess
import sys


def verify_device(physical_device):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_device)
    import faiss
    import numpy as np

    rng = np.random.default_rng(20260714 + int(physical_device))
    vectors = rng.normal(size=(8192, 512)).astype(np.float32)
    faiss.normalize_L2(vectors)
    resources = faiss.StandardGpuResources()
    config = faiss.GpuIndexIVFFlatConfig()
    config.device = 0
    config.useFloat16 = False
    index = faiss.GpuIndexIVFFlat(
        resources, 512, 256, faiss.METRIC_INNER_PRODUCT, config
    )
    index.train(vectors[:4096])
    index.add(vectors)
    index.nprobe = 16
    scores, indices = index.search(vectors[:128], 33)
    if scores.shape != (128, 33) or indices.shape != (128, 33):
        raise RuntimeError("unexpected Faiss GPU result shape")
    if not np.isfinite(scores).all() or (indices < 0).all():
        raise RuntimeError("Faiss GPU search returned invalid results")
    print(json.dumps({
        "physical_device": int(physical_device),
        "faiss_version": faiss.__version__,
        "compile_options": faiss.get_compile_options(),
        "vectors": len(vectors),
        "dimension": vectors.shape[1],
        "passed": True,
    }), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--child-device", type=int)
    args = parser.parse_args()
    if args.child_device is not None:
        verify_device(args.child_device)
        return 0
    results = []
    for value in args.devices.split(","):
        device = int(value.strip())
        completed = subprocess.run(
            [sys.executable, __file__, "--child-device", str(device)],
            check=True, text=True, capture_output=True,
        )
        results.append(json.loads(completed.stdout.strip().splitlines()[-1]))
    print(json.dumps({"devices": results, "passed": True}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
