# PURPOSE: Prove run v2 binds the campaign repository and exact committed measurement sequence.
# WHEN: Change Scene run manifest repository, receipt, measurement, or execution bindings.
# MAINTAIN: Use only tmp Git/SQLite/JSON and preserve order plus repeated file IDs.
# DO NOT: Open protected profiles, media, network, Workers, P100, or weaken exact comparison.
from __future__ import annotations

import copy
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_scene_performance_artifacts import (
    _campaign_fixture,
    _digest,
    _git_repository,
    _resources,
    _run_fixture,
    _seal,
    _shared_run_inputs,
    _write_json,
)


def _run(tmp_path):
    campaign = _campaign_fixture(tmp_path)
    repository, artifact, _, config, _, input_path = _shared_run_inputs(
        tmp_path
    )
    run = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="baseline",
        run_id="baseline-bindings",
        completed_per_window=150,
        resources=_resources(),
        baseline_resources=_resources(),
        artifact=artifact,
        config=config,
        input_path=input_path,
    )
    return campaign, run


def _shorten_measurement(run):
    measurement = json.loads(run["measurement"].read_text("utf-8"))
    execution = measurement["execution"]
    execution["scheduled_file_ids"].pop()
    execution["consumed_items"] -= 1
    execution["completed_items"] -= 1
    measurement["windows"][-1]["counts"]["completed_items"] -= 1
    _write_json(run["measurement"], measurement)
    payload = run["measurement"].read_bytes()
    return {
        "path": str(run["measurement"].resolve()),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "canonical_digest": _digest(measurement),
    }


def test_run_builder_rejects_repository_outside_campaign(tmp_path):
    from scripts.scene_performance_artifacts import (
        build_scene_performance_run_manifest,
    )

    _campaign, run = _run(tmp_path)
    other_base = tmp_path / "other"
    other_base.mkdir()
    other_repository = _git_repository(other_base)
    with pytest.raises(ValueError, match="campaign repository"):
        build_scene_performance_run_manifest(
            **{
                **run["builder_args"],
                "repository_root": other_repository,
            }
        )


def test_run_builder_rejects_committed_measurement_sequence_mismatch(tmp_path):
    from scripts.scene_performance_artifacts import (
        build_scene_performance_run_manifest,
    )

    _campaign, run = _run(tmp_path)
    _shorten_measurement(run)
    with pytest.raises(ValueError, match="committed file IDs"):
        build_scene_performance_run_manifest(**run["builder_args"])


def test_run_loader_rejects_committed_measurement_sequence_mismatch(tmp_path):
    from scripts.scene_performance_artifacts import load_scene_performance_run

    _campaign, run = _run(tmp_path)
    measurement_reference = _shorten_measurement(run)
    forged = copy.deepcopy(run["document"])
    forged["scratch"]["measurement_evidence"] = measurement_reference
    _write_json(run["path"], _seal(forged, "manifest_digest"))
    with pytest.raises(ValueError, match="committed file IDs"):
        load_scene_performance_run(run["path"])


def test_execution_binding_passes_held_signature_audit_set(tmp_path, monkeypatch):
    from scripts import scene_execution_binding, scene_execution_receipt

    signature_database = tmp_path / "signatures.db"
    signature_database.write_bytes(b"held-signature-image")
    signature_stat = signature_database.stat()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    seal_path = evidence / "scene-execution-seal.json"
    seal_path.write_text("{}", encoding="utf-8")
    execution_reference = {
        "path": str(seal_path),
        "sha256": "a" * 64,
        "canonical_digest": "b" * 64,
        "seal_digest": "c" * 64,
        "execution_binding_digest": "d" * 64,
    }
    authorization = SimpleNamespace(
        authorization_digest="e" * 64,
        campaign_digest="f" * 64,
        execution_binding_digest="d" * 64,
        target_digest="t" * 64,
    )

    @dataclass(frozen=True)
    class Receipt:
        output_references: dict
        execution_reference: dict
        authorization: object
        evidence_directory: Path
        scene_signature_database: Path
        document: dict
        execution_receipt: object = None

    receipt = Receipt(
        output_references={
            "scene_signature_database": {
                "path": str(signature_database),
                "device": int(signature_stat.st_dev),
                "inode": int(signature_stat.st_ino),
                "size_bytes": int(signature_stat.st_size),
                "nlink": int(signature_stat.st_nlink),
                "sha256": "9" * 64,
            }
        },
        execution_reference=execution_reference,
        authorization=authorization,
        evidence_directory=evidence,
        scene_signature_database=signature_database,
        document={
            "final_drain": {
                "sources": {
                    "scene": {
                        "source_generation": 1,
                        "applied_generation": 1,
                        "pending_generations": 0,
                    }
                }
            }
        },
    )

    class AuditSet:
        def image(self, label):
            assert label == "signatures"
            return SimpleNamespace(
                path=signature_database,
                device=int(signature_stat.st_dev),
                inode=int(signature_stat.st_ino),
                size_bytes=int(signature_stat.st_size),
                nlink=int(signature_stat.st_nlink),
                sha256="9" * 64,
            )

    held_seal = SimpleNamespace(
        sha256="a" * 64,
        canonical_digest="b" * 64,
        document={"batch_count": 1},
    )

    class EvidenceImage:
        def json(self, label):
            assert label in {"execution_seal_probe", "execution_seal"}
            return held_seal

    @contextmanager
    def held_evidence(*_args, **_kwargs):
        yield EvidenceImage()

    aggregate_fence = SimpleNamespace(
        to_document=lambda: {
            "final": {
                "scene": {
                    "source_generation": 1,
                    "applied_generation": 1,
                    "pending_generations": 0,
                }
            }
        }
    )

    def load_receipt(
        _evidence_image,
        *,
        signature_audit_set,
        signature_label,
        **_kwargs,
    ):
        assert signature_audit_set is audit_set
        assert signature_label == "signatures"
        return SimpleNamespace(
            document={
                "seal_digest": "c" * 64,
                "expected_file_ids_digest": "t" * 64,
            },
            execution_binding_digest="d" * 64,
            signature_database=signature_database,
            aggregate_fence=aggregate_fence,
        )

    audit_set = AuditSet()
    monkeypatch.setattr(
        scene_execution_binding,
        "acquire_stable_evidence_image",
        held_evidence,
    )
    monkeypatch.setattr(
        scene_execution_receipt,
        "load_scene_execution_receipt",
        load_receipt,
    )

    verified = scene_execution_binding.load_bound_scene_execution_receipt(
        receipt,
        audit_set,
    )

    assert verified.execution_receipt.document["seal_digest"] == "c" * 64
