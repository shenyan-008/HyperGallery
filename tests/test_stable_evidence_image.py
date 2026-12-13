# PURPOSE: Prove held evidence handles prevent or survive real A-to-B-to-A path swaps.
# WHEN: Change stable evidence acquisition, JSON parsing, identity checks, or run evidence loading.
# MAINTAIN: Exercise actual filesystem renames on POSIX and mandatory deny-delete behavior on Windows.
# DO NOT: Open protected profiles, media, network, Workers, P100, or accept path-only pre/post stats.
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest


def _write(path: Path, value) -> bytes:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"
    path.write_bytes(payload)
    return payload


def test_stable_evidence_image_reads_strict_json_from_held_file(tmp_path):
    from scripts.stable_evidence_image import acquire_stable_evidence_image

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    path = evidence / "measurement.json"
    payload = _write(path, {"source": "A", "value": 1})
    with acquire_stable_evidence_image(
        evidence, {"measurement": path}
    ) as image:
        held = image.json("measurement")
        assert held.payload == payload
        assert held.sha256 == hashlib.sha256(payload).hexdigest()
        assert held.document == {"source": "A", "value": 1}
        assert held.path == path.resolve()


def test_stable_evidence_image_survives_or_blocks_real_a_b_a_swap(tmp_path):
    from scripts.stable_evidence_image import acquire_stable_evidence_image

    evidence = tmp_path / "evidence"
    replacement = tmp_path / "replacement"
    parked = tmp_path / "parked"
    evidence.mkdir()
    replacement.mkdir()
    a_path = evidence / "measurement.json"
    _write(a_path, {"source": "A"})
    _write(replacement / "measurement.json", {"source": "B"})

    with acquire_stable_evidence_image(
        evidence, {"measurement": a_path}
    ) as image:
        if os.name == "nt":
            with pytest.raises(OSError):
                evidence.rename(parked)
        else:
            evidence.rename(parked)
            replacement.rename(evidence)
            assert json.loads(
                (evidence / "measurement.json").read_text("ascii")
            ) == {"source": "B"}
            evidence.rename(replacement)
            parked.rename(evidence)
        assert image.json("measurement").document == {"source": "A"}


def test_stable_evidence_image_rejects_dict_path_and_nested_reference(tmp_path):
    from scripts.stable_evidence_image import acquire_stable_evidence_image

    evidence = tmp_path / "evidence"
    nested = evidence / "nested"
    nested.mkdir(parents=True)
    path = nested / "measurement.json"
    _write(path, {"source": "A"})
    with pytest.raises(TypeError, match="evidence directory must be a Path"):
        with acquire_stable_evidence_image(
            {"path": str(evidence)}, {"measurement": path}
        ):
            pass
    with pytest.raises(ValueError, match="direct child"):
        with acquire_stable_evidence_image(
            evidence, {"measurement": path}
        ):
            pass


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink replacement")
def test_stable_evidence_image_final_check_rejects_same_inode_symlink(tmp_path):
    from scripts.stable_evidence_image import acquire_stable_evidence_image

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    path = evidence / "measurement.json"
    parked = evidence / "parked.json"
    alias = evidence / "alias.json"
    _write(path, {"source": "A"})
    with acquire_stable_evidence_image(
        evidence, {"measurement": path}
    ) as image:
        path.rename(parked)
        path.symlink_to(parked)
        with pytest.raises(RuntimeError, match="reparse"):
            image.verify_stable()
        path.rename(alias)
        parked.rename(path)


def test_stable_evidence_image_rechecks_reparse_state_at_release(
    tmp_path,
    monkeypatch,
):
    import scripts.stable_evidence_image as stable

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    path = evidence / "measurement.json"
    _write(path, {"source": "A"})
    armed = False
    original = stable.has_reparse_component

    def reparse_after_acquisition(candidate):
        return armed or original(candidate)

    monkeypatch.setattr(
        stable, "has_reparse_component", reparse_after_acquisition
    )
    with stable.acquire_stable_evidence_image(
        evidence, {"measurement": path}
    ) as image:
        armed = True
        with pytest.raises(RuntimeError, match="reparse"):
            image.verify_stable()
        armed = False
