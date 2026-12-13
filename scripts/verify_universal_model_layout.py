# PURPOSE: Verify that an authorized universal Worker model root contains every required file.
# WHEN: A deployment launcher validates a model root before starting any container.
# MAINTAIN: Keep this offline, read-only, and aligned with the Worker model paths.
# DO NOT: Download weights, modify models, inspect media, or contact external services.
from __future__ import annotations

import argparse
from pathlib import Path
import sys


REQUIRED_FILES = (
    "models/buffalo_l/1k3d68.onnx",
    "models/buffalo_l/2d106det.onnx",
    "models/buffalo_l/det_10g.onnx",
    "models/buffalo_l/genderage.onnx",
    "models/buffalo_l/w600k_r50.onnx",
    "embedding/siglip2-so400m-384/model.safetensors",
    "embedding/siglip2-so400m-384/config.json",
    "embedding/siglip2-so400m-384/preprocessor_config.json",
    "wd_tagger/model.onnx",
    "wd_tagger/selected_tags.csv",
    "ram_plus/ram_plus_swin_large_14m.pth",
    "scene/rope_vit_reg4_b14_capi-places365.onnx",
    "scene/rope_vit_reg4_b14_capi-places365.onnx_metadata.json",
)


def missing_files(model_root: str | Path) -> list[str]:
    root = Path(model_root)
    return [relative for relative in REQUIRED_FILES if not (root / relative).is_file()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify an authorized universal Gallery Worker model root."
    )
    parser.add_argument("--model-root", required=True)
    args = parser.parse_args(argv)
    missing = missing_files(args.model_root)
    if missing:
        print("Universal model root is incomplete. Missing files:", file=sys.stderr)
        for relative in missing:
            print(f"- {relative}", file=sys.stderr)
        return 2
    print("Universal model root layout verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
