# PURPOSE: Deliver verified Buffalo-L files and one exact Docker image to a P100 host.
# WHEN: Prepare the authorized unified model root or stream a validated Worker image.
# MAINTAIN: Copy only missing files, compare full hashes, and avoid image archives.
# DO NOT: Overwrite mismatched models, use registries, print tokens, or delete remote state.
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


FACE_MODEL_FILES = (
    "1k3d68.onnx",
    "2d106det.onnx",
    "det_10g.onnx",
    "genderage.onnx",
    "w600k_r50.onnx",
)
AUTHORIZED_REMOTE_ROOT = PurePosixPath("/home/user/gallery-universal-worker")
DEFAULT_REMOTE_MODEL_ROOT = AUTHORIZED_REMOTE_ROOT / "models"
DEFAULT_REMOTE_FACE_ROOT = str(DEFAULT_REMOTE_MODEL_ROOT / "models" / "buffalo_l")
DEFAULT_REMOTE_HELPER = str(
    AUTHORIZED_REMOTE_ROOT / "scripts" / "p100_container_delivery.py"
)
IMAGE_ID_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_face_manifest(source_root) -> dict:
    source_root = Path(source_root)
    missing = [name for name in FACE_MODEL_FILES if not (source_root / name).is_file()]
    if missing:
        raise RuntimeError("Buffalo-L model is incomplete: " + ",".join(missing))
    return {
        name: {
            "size": (source_root / name).stat().st_size,
            "sha256": _sha256(source_root / name),
        }
        for name in FACE_MODEL_FILES
    }


def inspect_face_models(target_root, manifest) -> dict:
    target_root = Path(target_root)
    result = {"matching": [], "missing": [], "mismatched": []}
    for name in FACE_MODEL_FILES:
        expected = manifest.get(name)
        if not isinstance(expected, dict):
            raise ValueError(f"manifest entry is missing: {name}")
        target = target_root / name
        if not target.is_file():
            result["missing"].append(name)
        elif (
            target.stat().st_size == int(expected.get("size", -1))
            and _sha256(target) == expected.get("sha256")
        ):
            result["matching"].append(name)
        else:
            result["mismatched"].append(name)
    return result


def require_no_model_mismatch(result):
    mismatched = list(result.get("mismatched") or [])
    if mismatched:
        raise RuntimeError(
            "refusing to overwrite mismatched P100 models: " + ",".join(mismatched)
        )
    return result


def validate_remote_face_root(value: str) -> str:
    path = PurePosixPath(value)
    if str(path) != DEFAULT_REMOTE_FACE_ROOT:
        raise ValueError("remote path is outside the authorized P100 model root")
    return str(path)


def image_transfer_commands(image: str, ssh_target: str):
    if not image.strip() or not ssh_target.strip():
        raise ValueError("image and SSH target are required")
    return ["docker", "save", image], ["ssh", ssh_target, "docker", "load"]


def require_same_image_id(local_id: str, remote_id: str) -> str:
    local_id = local_id.strip().lower()
    remote_id = remote_id.strip().lower()
    if not IMAGE_ID_PATTERN.fullmatch(local_id) or not IMAGE_ID_PATTERN.fullmatch(
        remote_id
    ):
        raise RuntimeError("Docker returned an invalid full image ID")
    if local_id != remote_id:
        raise RuntimeError(f"image ID mismatch: local={local_id} remote={remote_id}")
    return local_id


def _run_json(command, *, input_text=None):
    completed = subprocess.run(
        command,
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"command failed with exit code {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    return json.loads(completed.stdout)


def _remote_model_check(ssh_target, helper, root, manifest):
    return _run_json(
        [
            "ssh", ssh_target, "python3", helper, "check-models",
            "--model-root", root, "--manifest-stdin",
        ],
        input_text=json.dumps(manifest, sort_keys=True),
    )


def sync_face_models(
    ssh_target,
    source_root,
    remote_root=DEFAULT_REMOTE_FACE_ROOT,
    remote_helper=DEFAULT_REMOTE_HELPER,
):
    source_root = Path(source_root).resolve()
    if not source_root.is_absolute():
        raise ValueError("Buffalo-L source root must be absolute")
    remote_root = validate_remote_face_root(remote_root)
    manifest = build_face_manifest(source_root)
    initial = require_no_model_mismatch(
        _remote_model_check(ssh_target, remote_helper, remote_root, manifest)
    )
    if initial["missing"]:
        subprocess.run(
            [
                "ssh", ssh_target, "python3", remote_helper, "prepare-model-root",
                "--model-root", remote_root,
            ],
            check=True,
        )
        for name in initial["missing"]:
            subprocess.run(
                ["scp", str(source_root / name), f"{ssh_target}:{remote_root}/{name}"],
                check=True,
            )
    final = require_no_model_mismatch(
        _remote_model_check(ssh_target, remote_helper, remote_root, manifest)
    )
    if final["missing"]:
        raise RuntimeError(
            "P100 model sync left missing files: " + ",".join(final["missing"])
        )
    return {"manifest": manifest, "result": final}


def _image_id(command):
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def transfer_image(ssh_target, image):
    local_id = _image_id([
        "docker", "image", "inspect", "--format", "{{.Id}}", image,
    ])
    save_command, load_command = image_transfer_commands(image, ssh_target)
    save = subprocess.Popen(save_command, stdout=subprocess.PIPE)
    if save.stdout is None:
        raise RuntimeError("docker save did not expose a stream")
    load = subprocess.Popen(load_command, stdin=save.stdout)
    save.stdout.close()
    load_status = load.wait()
    save_status = save.wait()
    if save_status or load_status:
        raise RuntimeError(
            f"streamed image transfer failed: save={save_status} load={load_status}"
        )
    remote_id = _image_id([
        "ssh", ssh_target, "docker", "image", "inspect", "--format", "{{.Id}}",
        image,
    ])
    return require_same_image_id(local_id, remote_id)


def _parser():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)

    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--source-root", required=True)

    check = subparsers.add_parser("check-models")
    check.add_argument("--model-root", required=True)
    check.add_argument("--manifest-stdin", action="store_true")

    prepare = subparsers.add_parser("prepare-model-root")
    prepare.add_argument("--model-root", required=True)

    sync = subparsers.add_parser("sync-face-models")
    sync.add_argument("--ssh", required=True)
    sync.add_argument("--source-root", required=True)

    image = subparsers.add_parser("transfer-image")
    image.add_argument("--ssh", required=True)
    image.add_argument("--image", required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.action == "manifest":
        print(json.dumps(build_face_manifest(args.source_root), sort_keys=True))
        return 0
    if args.action == "check-models":
        root = validate_remote_face_root(args.model_root)
        if not args.manifest_stdin:
            raise RuntimeError("check-models requires --manifest-stdin")
        result = inspect_face_models(root, json.load(sys.stdin))
        print(json.dumps(result, sort_keys=True))
        return 0
    if args.action == "prepare-model-root":
        Path(validate_remote_face_root(args.model_root)).mkdir(
            parents=True, exist_ok=True
        )
        print(json.dumps({"prepared": args.model_root}))
        return 0
    if args.action == "sync-face-models":
        print(json.dumps(sync_face_models(args.ssh, args.source_root), sort_keys=True))
        return 0
    if args.action == "transfer-image":
        print(json.dumps({"image_id": transfer_image(args.ssh, args.image)}))
        return 0
    raise RuntimeError(f"unsupported action: {args.action}")


if __name__ == "__main__":
    raise SystemExit(main())
