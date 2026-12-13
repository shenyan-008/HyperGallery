# PURPOSE: Verify the authorized Places365 checkpoint and its offline ONNX export numerically.
# WHEN: Regenerate or deploy the P100-compatible Places365 ONNX artifact.
# MAINTAIN: Use deterministic tensors, strict hashes, and numeric output only.
# DO NOT: Download models, read Gallery media, write profile data, or print class names.
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


MODEL_NAME = "rope_vit_reg4_b14_capi-places365"
CHECKPOINT_SHA256 = "4d3ef700eb0d454c9406e9b5c11f70106b46ed4a6ca24c1d89a60097ad78ea9a"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", default=f"models/{MODEL_NAME}.pt"
    )
    parser.add_argument(
        "--onnx", default=f"models/{MODEL_NAME}.onnx"
    )
    parser.add_argument(
        "--metadata", default=f"models/{MODEL_NAME}.onnx_metadata.json"
    )
    parser.add_argument("--fixed-batch", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 <= args.fixed_batch <= 64:
        parser.error("--fixed-batch must be between 0 and 64")

    checkpoint = Path(args.checkpoint).resolve()
    onnx_path = Path(args.onnx).resolve()
    metadata_path = Path(args.metadata).resolve()
    if _sha256(checkpoint) != CHECKPOINT_SHA256:
        raise RuntimeError("Places365 checkpoint SHA256 does not match the authorized artifact")

    import numpy as np
    import onnxruntime as ort
    import torch
    import birder

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    class_to_idx = metadata.get("class_to_idx") or {}
    if (
        len(class_to_idx) != 365
        or sorted(int(value) for value in class_to_idx.values()) != list(range(365))
        or len(set(class_to_idx)) != 365
    ):
        raise RuntimeError("Places365 ONNX metadata class mapping is invalid")

    model, model_info = birder.load_pretrained_model(
        MODEL_NAME,
        dst=checkpoint,
        inference=True,
        device=torch.device("cpu"),
        dtype=torch.float32,
        progress_bar=False,
    )
    if model_info.class_to_idx != class_to_idx:
        raise RuntimeError("Places365 exported class order differs from the checkpoint")

    values = torch.linspace(-1.0, 1.0, 3 * 224 * 224, dtype=torch.float32)
    sample = values.reshape(1, 3, 224, 224)
    with torch.inference_mode():
        expected = model(sample).detach().cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    actual = session.run(None, {input_name: sample.numpy()})[0]
    repeated = session.run(
        None, {input_name: np.concatenate((sample.numpy(), sample.numpy()), axis=0)}
    )[0]
    max_abs_error = float(np.max(np.abs(expected - actual)))
    if actual.shape != (1, 365) or repeated.shape != (2, 365):
        raise RuntimeError("Places365 ONNX does not preserve the dynamic batch signature")
    if max_abs_error > 1e-4:
        raise RuntimeError("Places365 ONNX logits differ from the reference model")
    if not np.array_equal(np.argsort(-expected[0])[:5], np.argsort(-actual[0])[:5]):
        raise RuntimeError("Places365 ONNX Top-5 differs from the reference model")

    fixed_batch_verified = 0
    if args.fixed_batch:
        options = ort.SessionOptions()
        options.add_free_dimension_override_by_name("s77", args.fixed_batch)
        fixed_session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        fixed_input = np.repeat(sample.numpy(), args.fixed_batch, axis=0)
        fixed_actual = fixed_session.run(
            None, {fixed_session.get_inputs()[0].name: fixed_input}
        )[0]
        if fixed_actual.shape != (args.fixed_batch, 365):
            raise RuntimeError("Places365 fixed-batch ONNX output shape is invalid")
        if float(np.max(np.abs(fixed_actual[0] - actual[0]))) > 1e-4:
            raise RuntimeError("Places365 fixed-batch logits differ from the dynamic session")
        fixed_batch_verified = args.fixed_batch

    print(json.dumps({
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "onnx_sha256": _sha256(onnx_path),
        "metadata_sha256": _sha256(metadata_path),
        "class_count": len(class_to_idx),
        "dynamic_batch": True,
        "max_abs_error": max_abs_error,
        "top5_equal": True,
        "fixed_batch_verified": fixed_batch_verified,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
