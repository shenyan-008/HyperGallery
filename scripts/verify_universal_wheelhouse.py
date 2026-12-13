# PURPOSE: Verify every manifest-pinned universal Worker wheel before a Docker pip install.
# WHEN: Docker mounts the host-prepared universal wheelhouse into a dependency stage.
# MAINTAIN: Reject unsafe names, nonregular files, size drift, and hash drift.
# DO NOT: Download, write, delete, follow symlinks, or inspect protected data.
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import sys


def _artifact_error(message: str) -> ValueError:
    return ValueError(f"wheelhouse verification failed: {message}")


def _safe_filename(value: object) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise _artifact_error("invalid artifact filename")
    if "/" in value or "\\" in value or Path(value).name != value:
        raise _artifact_error("unsafe artifact filename")
    return value


def _read_artifacts(manifest_path: Path) -> list[dict[str, object]]:
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _artifact_error("invalid manifest") from exc
    artifacts = document.get("artifacts") if isinstance(document, dict) else None
    if not isinstance(artifacts, list) or not artifacts:
        raise _artifact_error("missing artifacts")
    names: set[str] = set()
    checked: list[dict[str, object]] = []
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise _artifact_error("invalid artifact")
        name = _safe_filename(artifact.get("filename"))
        size = artifact.get("size")
        digest = artifact.get("sha256")
        if name in names or not isinstance(size, int) or size <= 0:
            raise _artifact_error("duplicate artifact or invalid size")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise _artifact_error("invalid SHA256")
        names.add(name)
        checked.append({"filename": name, "size": size, "sha256": digest})
    return checked


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(manifest_path: Path, wheelhouse: Path) -> None:
    for artifact in _read_artifacts(manifest_path):
        path = wheelhouse / str(artifact["filename"])
        try:
            metadata = path.lstat()
        except OSError as exc:
            raise _artifact_error(f"missing artifact: {artifact['filename']}") from exc
        if not stat.S_ISREG(metadata.st_mode):
            raise _artifact_error(f"artifact is not a regular file: {artifact['filename']}")
        if metadata.st_size != artifact["size"]:
            raise _artifact_error(f"artifact size mismatch: {artifact['filename']}")
        if _sha256(path) != artifact["sha256"]:
            raise _artifact_error(f"artifact SHA256 mismatch: {artifact['filename']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--wheelhouse", required=True)
    args = parser.parse_args(argv)
    try:
        verify(Path(args.manifest), Path(args.wheelhouse))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
