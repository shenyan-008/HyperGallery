# PURPOSE: Verify the standalone universal wheelhouse integrity verifier without network or Docker.
# WHEN: The verified host wheelhouse manifest or Docker bind-mount protocol changes.
# MAINTAIN: Exercise exact filenames, file types, sizes, and hashes with temporary artifacts only.
# DO NOT: Download wheels, invoke Docker, or inspect user data or credentials.
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_universal_wheelhouse.py"


def _write_manifest(path: Path, *, filename="wheel.whl", payload=b"verified", size=None, sha=None):
    path.write_text(json.dumps({"PURPOSE": "test", "artifacts": [{
        "filename": filename,
        "url": "https://example.invalid/wheel.whl",
        "size": len(payload) if size is None else size,
        "sha256": hashlib.sha256(payload).hexdigest() if sha is None else sha,
    }]}), encoding="utf-8")


def _run(manifest: Path, wheelhouse: Path):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--manifest", str(manifest), "--wheelhouse", str(wheelhouse)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_verifier_accepts_a_regular_exact_wheel(tmp_path: Path):
    payload = b"verified"
    manifest = tmp_path / "manifest.json"
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    (wheelhouse / "wheel.whl").write_bytes(payload)
    _write_manifest(manifest, payload=payload)

    result = _run(manifest, wheelhouse)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mode", ["size", "hash", "missing", "traversal"])
def test_verifier_rejects_invalid_wheelhouse_inputs(tmp_path: Path, mode: str):
    payload = b"verified"
    manifest = tmp_path / "manifest.json"
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    if mode != "missing":
        (wheelhouse / "wheel.whl").write_bytes(payload)
    kwargs = {}
    if mode == "size":
        kwargs["size"] = len(payload) + 1
    elif mode == "hash":
        kwargs["sha"] = "0" * 64
    elif mode == "traversal":
        kwargs["filename"] = "../wheel.whl"
    _write_manifest(manifest, payload=payload, **kwargs)

    result = _run(manifest, wheelhouse)

    assert result.returncode != 0


def test_verifier_rejects_duplicate_manifest_filename_replacement(tmp_path: Path):
    payload = b"verified"
    manifest = tmp_path / "manifest.json"
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    (wheelhouse / "wheel.whl").write_bytes(payload)
    artifact = {
        "filename": "wheel.whl",
        "url": "https://example.invalid/wheel.whl",
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    manifest.write_text(
        json.dumps({"PURPOSE": "test", "artifacts": [artifact, artifact]}), encoding="utf-8"
    )

    result = _run(manifest, wheelhouse)

    assert result.returncode != 0
