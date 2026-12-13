# PURPOSE: Prove Scene campaign v3 binds fixed scratch, contracts, seeds, protected refs, and target math.
# WHEN: Change Scene campaign schema, builder, loader, or campaign-bound evidence.
# MAINTAIN: Reuse only synthetic tmp fixtures and independently force every drift class.
# DO NOT: Open protected profiles, media, network, Workers, P100, or accept legacy campaign schemas.
from __future__ import annotations

import copy
import hashlib

import pytest

from test_scene_performance_artifacts import (
    _campaign_fixture,
    _digest,
    _seal,
    _write_json,
)


def test_campaign_loader_recomputes_real_evidence_and_canonical_digest(tmp_path):
    from scripts.scene_performance_campaign import load_scene_performance_campaign

    fixture = _campaign_fixture(tmp_path)
    verified = load_scene_performance_campaign(fixture["path"])
    assert verified.repository_root == fixture["repository_root"]
    assert verified.document["repository_root"] == {
        key: fixture["document"]["repository_root"][key]
        for key in ("path", "device", "inode")
    }
    assert fixture["document"]["schema"] == "scene_performance_campaign.v3"
    assert verified.approved_scratch_root == fixture["scratch_root"]
    assert verified.authorization_contract_digest
    assert set(verified.seed_database_map()) == {
        "wd", "ram", "scene", "user", "signatures", "aggregate",
    }
    assert set(verified.source_store_map()) == {"wd", "ram", "user"}
    assert verified.source_files_database == fixture["source_files_database"]
    assert verified.available_file_ids_digest == _digest(tuple(range(101, 251)))
    assert verified.target_count == 10593
    assert verified.target_file_ids[:5] == (101, 102, 103, 104, 105)

    forged = copy.deepcopy(fixture["document"])
    forged["throughput_evidence"]["canonical_digest"] = "0" * 64
    _write_json(fixture["path"], _seal(forged, "campaign_digest"))
    with pytest.raises(ValueError, match="throughput evidence canonical digest"):
        load_scene_performance_campaign(fixture["path"])


def test_campaign_rejects_repository_identity_tamper(tmp_path):
    from scripts.scene_performance_campaign import load_scene_performance_campaign

    fixture = _campaign_fixture(tmp_path)
    forged = copy.deepcopy(fixture["document"])
    forged["repository_root"]["inode"] += 1
    _write_json(fixture["path"], _seal(forged, "campaign_digest"))
    with pytest.raises(ValueError, match="repository root physical identity"):
        load_scene_performance_campaign(fixture["path"])


def test_campaign_rejects_v2_seed_and_protected_drift(tmp_path):
    from scripts.scene_performance_campaign import load_scene_performance_campaign

    fixture = _campaign_fixture(tmp_path)
    legacy = copy.deepcopy(fixture["document"])
    legacy["schema"] = "scene_performance_campaign.v2"
    _write_json(fixture["path"], _seal(legacy, "campaign_digest"))
    with pytest.raises(ValueError, match="campaign schema is unsupported"):
        load_scene_performance_campaign(fixture["path"])

    _write_json(fixture["path"], fixture["document"])
    fixture["seed_databases"]["wd"].write_bytes(b"drift")
    with pytest.raises(ValueError, match="wd seed database"):
        load_scene_performance_campaign(fixture["path"])

    identity_root = tmp_path / "identity-drift"
    identity_root.mkdir()
    fixture = _campaign_fixture(identity_root)
    forged = copy.deepcopy(fixture["document"])
    forged["approved_scratch_root"]["inode"] += 1
    _write_json(fixture["path"], _seal(forged, "campaign_digest"))
    with pytest.raises(ValueError, match="approved scratch root physical identity"):
        load_scene_performance_campaign(fixture["path"])

    forged = copy.deepcopy(fixture["document"])
    forged["required_protected_references"][-1]["inode"] += 1
    forged["required_protected_digest"] = "0" * 64
    _write_json(fixture["path"], _seal(forged, "campaign_digest"))
    with pytest.raises(
        ValueError, match="required protected reference physical identity"
    ):
        load_scene_performance_campaign(fixture["path"])


def test_campaign_loader_rejects_duplicate_nonfinite_and_relative_paths(tmp_path):
    from scripts.scene_performance_campaign import load_scene_performance_campaign

    malformed = tmp_path / "malformed.json"
    malformed.write_text('{"schema":"one","schema":"two"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_scene_performance_campaign(malformed)
    malformed.write_text('{"value":NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON value"):
        load_scene_performance_campaign(malformed)

    valid_root = tmp_path / "valid"
    valid_root.mkdir()
    fixture = _campaign_fixture(valid_root)
    forged = copy.deepcopy(fixture["document"])
    forged["worker_model"]["path"] = "relative/model.bin"
    _write_json(fixture["path"], _seal(forged, "campaign_digest"))
    with pytest.raises(ValueError, match="worker model must be an absolute path"):
        load_scene_performance_campaign(fixture["path"])


def test_campaign_binds_exact_files_database_and_protects_it(tmp_path):
    from scripts.scene_performance_campaign import load_scene_performance_campaign

    fixture = _campaign_fixture(tmp_path)
    source_manifest = fixture["seed_root"] / "source-files.json"
    reversed_ids = list(reversed(range(101, 251)))
    _write_json(source_manifest, {"file_ids": reversed_ids})
    forged = copy.deepcopy(fixture["document"])
    forged["source_files_manifest"] = {
        "path": str(source_manifest.resolve()),
        "sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        "canonical_digest": _digest({"file_ids": reversed_ids}),
    }
    _write_json(fixture["path"], _seal(forged, "campaign_digest"))
    with pytest.raises(ValueError, match="does not match the files database"):
        load_scene_performance_campaign(fixture["path"])

    other = tmp_path / "protected"
    other.mkdir()
    fixture = _campaign_fixture(other)
    forged = copy.deepcopy(fixture["document"])
    files_path = str(fixture["source_files_database"].resolve())
    forged["required_protected_references"] = [
        reference
        for reference in forged["required_protected_references"]
        if reference["path"] != files_path
    ]
    forged["required_protected_digest"] = _digest(
        forged["required_protected_references"]
    )
    _write_json(fixture["path"], _seal(forged, "campaign_digest"))
    with pytest.raises(ValueError, match="omit seed or files databases"):
        load_scene_performance_campaign(fixture["path"])
