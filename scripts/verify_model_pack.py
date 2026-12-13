# PURPOSE: Verify a signed local Gallery model pack without network access or model downloads.
# WHEN: An operator receives an offline pack before importing it into a Worker model directory.
# MAINTAIN: Accept explicit filesystem paths only and return a minimal machine-readable summary.
# DO NOT: Fetch URLs, install models, rewrite pack files, or print credentials.
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.model_pack import ModelPackError, verify_model_pack


def _local_path(value: str) -> Path:
    if "://" in value:
        raise argparse.ArgumentTypeError("only local filesystem paths are accepted")
    return Path(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a local signed Gallery model pack")
    parser.add_argument("--pack", required=True, type=_local_path)
    parser.add_argument("--public-key", required=True, type=_local_path)
    args = parser.parse_args()
    if not args.pack.is_dir() or not args.public_key.is_file():
        parser.error("--pack must be a local directory and --public-key must be a local file")
    try:
        manifest = verify_model_pack(args.pack, args.public_key.read_bytes())
    except ModelPackError as error:
        parser.error(str(error))
    print(json.dumps({
        "schema": manifest["schema"],
        "version": manifest["version"],
        "worker_config_hash": manifest["worker_config_hash"],
        "entries": len(manifest["entries"]),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
