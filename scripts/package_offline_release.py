# PURPOSE: Provide the offline CLI for assembling or verifying a signed Gallery release directory.
# WHEN: Approved, already-built release artifacts are prepared for offline delivery.
# MAINTAIN: Keep all inputs explicit and perform no build, network, install, or publication action.
# DO NOT: Infer artifacts, overwrite output, download models, or publish a release.
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.offline_release import assemble_offline_release, verify_offline_release


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    assemble = subparsers.add_parser("assemble")
    assemble.add_argument("--build-root", type=Path, required=True)
    assemble.add_argument("--installers-root", type=Path, required=True)
    assemble.add_argument("--templates-root", type=Path, required=True)
    assemble.add_argument("--release-config", type=Path, required=True)
    assemble.add_argument("--destination", type=Path, required=True)
    assemble.add_argument("--worker-config-hash", required=True)
    assemble.add_argument("--signing-key", type=Path, required=True)
    assemble.add_argument("--model-pack", type=Path)
    assemble.add_argument("--model-public-key", type=Path)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--root", type=Path, required=True)
    verify.add_argument("--public-key", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "verify":
        result = verify_offline_release(args.root, args.public_key.read_bytes())
    else:
        if bool(args.model_pack) != bool(args.model_public_key):
            parser.error("--model-pack and --model-public-key must be supplied together")
        result = assemble_offline_release(
            build_root=args.build_root,
            installers_root=args.installers_root,
            templates_root=args.templates_root,
            release_config=args.release_config,
            destination=args.destination,
            worker_config_hash=args.worker_config_hash,
            signing_key=args.signing_key.read_bytes(),
            model_pack=args.model_pack,
            model_public_key=(
                args.model_public_key.read_bytes() if args.model_public_key else None
            ),
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
