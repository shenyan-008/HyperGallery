# PURPOSE: Reproduce adversarial Scene receipt gaps before changing production provenance code.
# WHEN: Close TOCTOU, campaign-root, execution, protected-binding, or evidence-directory review findings.
# MAINTAIN: Use only tmp numeric SQLite fixtures and assert the first missing fail-closed boundary.
# DO NOT: Open protected data, media, network, Workers, P100, processes, or governance files.
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import sqlite3

import pytest


_SUPPORT_PATH = Path(__file__).with_name(
    "test_scene_performance_artifacts.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "_scene_receipt_adversarial_support",
    _SUPPORT_PATH,
)
support = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(support)


def _configure_canonical_scene(monkeypatch):
    from services import converge_run, gpu_remote_inference, signatures

    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)
    monkeypatch.setattr(
        gpu_remote_inference,
        "infer_batch",
        lambda payloads, _dimensions, **_kwargs: [
            {"scene": index} for index, _payload in enumerate(payloads)
        ],
    )
    monkeypatch.setattr(
        gpu_remote_inference,
        "decode_scenes",
        lambda _value: [
            (f"executed-scene-{index:02d}", 1.0 - index / 100.0)
            for index in range(25)
        ],
    )
    monkeypatch.setattr(
        converge_run,
        "_load_scene_payload",
        lambda file_id, _metadata: f"payload-{file_id}".encode("ascii"),
    )
    monkeypatch.setattr(converge_run, "_scene_batch_size", lambda _value: 2)
    monkeypatch.setattr(
        converge_run,
        "_remote_infer_queue_depth",
        lambda _dimensions: 1,
    )
    monkeypatch.setattr(
        signatures,
        "scene_signature",
        lambda: "scene-current-signature",
    )


def _canonical_mutator(monkeypatch):
    _configure_canonical_scene(monkeypatch)

    def execute(scratch, execution_contract):
        from scripts.scene_pipeline_scratch import run_scene_scratch_harness

        state = {
            "running": True,
            "done": 0,
            "success": 0,
            "errors": 0,
        }
        evidence = run_scene_scratch_harness(
            declared_file_ids=tuple(range(101, 123)),
            consume_items=22,
            universe={
                file_id: (f"numeric-{file_id}",)
                for file_id in range(101, 123)
            },
            state=state,
            scratch_runtime=scratch,
            batch_size=2,
            execution_contract=execution_contract,
            phase_item_counts={
                "warmup": 1,
                "measurement": 20,
                "drain": 1,
            },
        )
        assert state["success"] == 22
        assert state["errors"] == 0
        assert evidence["completed_items"] == 22

    return execute


def _campaign(tmp_path, *, fixed_root):
    campaign = support._campaign_fixture(tmp_path)
    if fixed_root:
        root = (
            tmp_path
            / ".codex-runtime"
            / "tag-policy-scene-aggregate"
            / campaign["document"]["migration_run_id"]
            / "scratch"
        )
        root.mkdir(parents=True)
        campaign["scratch_root"] = root
    return campaign


def _run(tmp_path, monkeypatch, run_id="adversarial"):
    campaign = _campaign(tmp_path, fixed_root=True)
    repository, artifact, _, config, _, input_path = (
        support._shared_run_inputs(tmp_path)
    )
    run = support._run_fixture(
        tmp_path,
        campaign,
        repository,
        role="baseline",
        run_id=run_id,
        completed_per_window=1,
        resources=support._resources(),
        baseline_resources=support._resources(),
        artifact=artifact,
        config=config,
        input_path=input_path,
        scratch_mutator=_canonical_mutator(monkeypatch),
    )
    return campaign, run


def test_query_cannot_use_replaced_database_then_restore_original(
    tmp_path,
    monkeypatch,
):
    from scripts import scene_performance_artifacts as artifacts
    from scripts import scene_scratch_receipt as receipt_module

    _campaign_data, run = _run(tmp_path, monkeypatch, "query-swap")
    scene = run["scene_store"]
    replacement = run["run_root"] / "query-replacement.db"
    shutil.copy2(scene, replacement)
    connection = sqlite3.connect(replacement)
    try:
        connection.execute("PRAGMA user_version=37")
        connection.commit()
    finally:
        connection.close()
    expected_inode = scene.stat().st_ino
    queried_inodes = []
    original_acquire = receipt_module.acquire_sqlite_audit_set
    swapped = False

    @contextmanager
    def acquire_after_swap(paths):
        nonlocal swapped
        if "scene" not in paths:
            with original_acquire(paths) as audit_set:
                yield audit_set
            return
        assert not swapped
        swapped = True
        saved_original = run["run_root"] / "saved-original.db"
        queried_copy = run["run_root"] / "queried-copy.db"
        os.replace(scene, saved_original)
        os.replace(replacement, scene)
        try:
            with original_acquire(paths) as audit_set:
                queried_inodes.append(audit_set.image("scene").inode)
                yield audit_set
        finally:
            if scene.exists():
                os.replace(scene, queried_copy)
            if saved_original.exists():
                os.replace(saved_original, scene)

    monkeypatch.setattr(
        receipt_module,
        "acquire_sqlite_audit_set",
        acquire_after_swap,
    )
    with pytest.raises(
        (RuntimeError, ValueError),
        match="stable|identity|sha256|bound|replaced",
    ):
        artifacts.load_scene_performance_run(run["path"])
    assert queried_inodes
    assert queried_inodes[0] != expected_inode
    assert scene.stat().st_ino == expected_inode


def test_wal_and_shm_cannot_exist_only_during_audit_query(
    tmp_path,
    monkeypatch,
):
    from scripts import scene_performance_artifacts as artifacts
    from scripts import scene_scratch_receipt as receipt_module

    _campaign_data, run = _run(tmp_path, monkeypatch, "ephemeral-wal")
    scene = run["scene_store"]
    original_acquire = receipt_module.acquire_sqlite_audit_set
    attempted = False

    @contextmanager
    def acquire_then_attempt_writer(paths):
        nonlocal attempted
        if "scene" not in paths:
            with original_acquire(paths) as audit_set:
                yield audit_set
            return
        with original_acquire(paths) as audit_set:
            attempted = True
            writer = None
            try:
                writer = sqlite3.connect(scene, timeout=0.05)
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute(
                    "UPDATE tags SET created_time='ephemeral-wal' WHERE id=1"
                )
                writer.commit()
            except (OSError, sqlite3.Error) as exc:
                raise RuntimeError(
                    "transient WAL writer blocked by stable audit lease"
                ) from exc
            finally:
                if writer is not None:
                    writer.close()
            yield audit_set

    monkeypatch.setattr(
        receipt_module,
        "acquire_sqlite_audit_set",
        acquire_then_attempt_writer,
    )
    with pytest.raises(
        (RuntimeError, ValueError),
        match="WAL|SHM|sidecar|held image|path stat",
    ):
        artifacts.load_scene_performance_run(run["path"])
    assert attempted


def test_campaign_rejects_receipt_outside_fixed_migration_scratch_root(
    tmp_path,
    monkeypatch,
):
    campaign = _campaign(tmp_path, fixed_root=False)
    wrong_root = tmp_path / "wrong-scratch-root"
    wrong_root.mkdir()
    details = wrong_root.stat()
    forged = copy.deepcopy(campaign["document"])
    forged["approved_scratch_root"] = {
        "path": str(wrong_root.resolve()),
        "device": int(details.st_dev),
        "inode": int(details.st_ino),
    }
    support._write_json(
        campaign["path"],
        support._seal(forged, "campaign_digest"),
    )
    repository, artifact, _, config, _, input_path = (
        support._shared_run_inputs(tmp_path)
    )
    with pytest.raises(
        (RuntimeError, ValueError),
        match=(
            "campaign scratch root|migration scratch root|"
            "approved scratch root.*fixed campaign path"
        ),
    ):
        support._run_fixture(
            tmp_path,
            campaign,
            repository,
            role="baseline",
            run_id="wrong-campaign-root",
            completed_per_window=1,
            resources=support._resources(),
            baseline_resources=support._resources(),
            artifact=artifact,
            config=config,
            input_path=input_path,
            scratch_mutator=_canonical_mutator(monkeypatch),
        )


@pytest.mark.parametrize(
    "missing",
    ("seed_database", "protected_seed_binding"),
)
def test_receipt_rejects_missing_complete_seed_contract(
    tmp_path,
    monkeypatch,
    missing,
):
    from scripts.scene_scratch_receipt import (
        document_digest,
        load_scene_scratch_receipt,
    )

    _campaign_data, run = _run(tmp_path, monkeypatch, f"missing-{missing}")
    receipt_path = run["scratch_receipt"]
    document = copy.deepcopy(
        load_scene_scratch_receipt(receipt_path).document
    )
    if missing == "seed_database":
        document["seed_databases"].pop("aggregate")
    else:
        seed_scene_path = document["seed_databases"]["scene"]["path"]
        document["protected_identities"] = [
            item
            for item in document["protected_identities"]
            if item["path"] != seed_scene_path
        ]
    document.pop("receipt_digest")
    document["receipt_digest"] = document_digest(document)
    support._write_json(receipt_path, document)

    with pytest.raises(
        (RuntimeError, ValueError),
        match="seed|protected",
    ):
        load_scene_scratch_receipt(receipt_path)


def test_noop_scratch_open_close_cannot_create_acceptable_receipt(tmp_path):
    from scripts.scene_pipeline_scratch import open_scene_scratch_runtime
    from scripts.scene_performance_campaign import (
        load_scene_performance_campaign,
    )
    from scripts.scene_scratch_authorization import (
        build_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    campaign = support._campaign_fixture(tmp_path)
    verified_campaign = load_scene_performance_campaign(campaign["path"])
    authorization_path = tmp_path / "authorizations" / "noop.json"
    authorization_path.parent.mkdir()
    authorization = build_scene_scratch_authorization(
        authorization_path=authorization_path,
        campaign_manifest=campaign["path"],
        role="baseline",
        measurement_run_id="noop",
        approval_text_sha256=hashlib.sha256(
            b"synthetic noop approval"
        ).hexdigest(),
        issuer="synthetic-test-issuer",
        approved_at="2026-07-29T12:00:00+08:00",
    )
    write_scene_scratch_authorization_exclusive(
        authorization_path,
        authorization,
    )
    receipt_path = (
        verified_campaign.approved_scratch_root
        / "noop"
        / "scene-scratch-receipt.json"
    )
    with pytest.raises(
        (RuntimeError, ValueError),
        match="execution|committed|batch|seal",
    ):
        with open_scene_scratch_runtime(
            scratch_authorization=authorization_path,
        ):
            pass
    assert not receipt_path.exists()


def test_canonical_harness_rejects_caller_selected_unauthorized_prefix(
    tmp_path,
    monkeypatch,
):
    campaign = _campaign(tmp_path, fixed_root=True)
    repository, artifact, _, config, _, input_path = (
        support._shared_run_inputs(tmp_path)
    )
    _configure_canonical_scene(monkeypatch)

    def run_wrong_prefix(scratch, execution_contract):
        from scripts.scene_pipeline_scratch import run_scene_scratch_harness

        state = {
            "running": True,
            "done": 0,
            "success": 0,
            "errors": 0,
        }
        run_scene_scratch_harness(
            declared_file_ids=(102, 101),
            consume_items=2,
            universe={
                101: ("numeric-101",),
                102: ("numeric-102",),
            },
            state=state,
            scratch_runtime=scratch,
            batch_size=2,
            execution_contract=execution_contract,
            phase_item_counts={
                "warmup": 1,
                "measurement": 1,
                "drain": 1,
            },
        )

    with pytest.raises(
        (RuntimeError, ValueError),
        match="authorized.*prefix|campaign.*prefix|target.*prefix",
    ):
        support._run_fixture(
            tmp_path,
            campaign,
            repository,
            role="baseline",
            run_id="wrong-prefix",
            completed_per_window=1,
            resources=support._resources(),
            baseline_resources=support._resources(),
            artifact=artifact,
            config=config,
            input_path=input_path,
            scratch_mutator=run_wrong_prefix,
        )


def test_canonical_committed_scene_batch_can_create_execution_receipt(
    tmp_path,
    monkeypatch,
):
    from scripts.scene_performance_artifacts import load_scene_performance_run

    _campaign_data, run = _run(tmp_path, monkeypatch, "canonical-execution")
    verified = load_scene_performance_run(run["path"])
    assert verified.measurement_run_id == "canonical-execution"
    with sqlite3.connect(run["scene_store"]) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM file_tags WHERE file_id IN (101,102)"
        ).fetchone() == (50,)
    with sqlite3.connect(run["signature_store"]) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM artifact_sig "
            "WHERE dimension='scene' AND file_id IN (101,102)"
        ).fetchone() == (2,)


def test_scratch_receipt_binds_exact_execution_seal(
    tmp_path,
    monkeypatch,
):
    from scripts.scene_scratch_receipt import load_scene_scratch_receipt

    _campaign_data, run = _run(tmp_path, monkeypatch, "execution-binding")
    receipt = load_scene_scratch_receipt(run["scratch_receipt"])
    reference = receipt.document["execution_receipt"]
    assert set(reference) == {
        "path",
        "sha256",
        "canonical_digest",
        "seal_digest",
        "execution_binding_digest",
    }
    assert receipt.execution_receipt.document["seal_digest"] == (
        reference["seal_digest"]
    )


def test_execution_signature_check_runs_inside_sqlite_lease(
    tmp_path,
    monkeypatch,
):
    from scripts import scene_execution_receipt as execution_module
    from scripts import scene_scratch_receipt as receipt_module

    _campaign_data, run = _run(tmp_path, monkeypatch, "execution-db-lease")
    original_acquire = receipt_module.acquire_sqlite_audit_set
    original_verify = execution_module._verify_signature_database
    active_signature_leases = 0
    observed = False

    @contextmanager
    def tracked_acquire(paths):
        nonlocal active_signature_leases
        with original_acquire(paths) as audit_set:
            tracks_signature = "signatures" in paths
            if tracks_signature:
                active_signature_leases += 1
            try:
                yield audit_set
            finally:
                if tracks_signature:
                    active_signature_leases -= 1

    def verify_while_leased(batches, signature_audit_set, signature_label):
        nonlocal observed
        assert active_signature_leases > 0
        observed = True
        return original_verify(
            batches,
            signature_audit_set,
            signature_label,
        )

    monkeypatch.setattr(
        receipt_module,
        "acquire_sqlite_audit_set",
        tracked_acquire,
    )
    monkeypatch.setattr(
        execution_module,
        "_verify_signature_database",
        verify_while_leased,
    )
    receipt_module.load_scene_scratch_receipt(run["scratch_receipt"])
    assert observed
    assert active_signature_leases == 0


def test_receipt_handle_remains_stable_through_database_audit(
    tmp_path,
    monkeypatch,
):
    from scripts import scene_scratch_receipt as receipt_module

    campaign, run = _run(tmp_path, monkeypatch, "receipt-db-lease")
    receipt_path = run["scratch_receipt"]
    replacement = run["run_root"] / "replacement-receipt.json"
    parked = run["run_root"] / "parked-receipt.json"
    shutil.copy2(receipt_path, replacement)
    original_acquire = receipt_module.acquire_sqlite_audit_set
    attempted = False
    blocked = False

    @contextmanager
    def swap_during_database_lease(paths):
        nonlocal attempted, blocked
        with original_acquire(paths) as audit_set:
            attempted = True
            try:
                receipt_path.rename(parked)
                replacement.rename(receipt_path)
            except OSError:
                blocked = True
            yield audit_set

    monkeypatch.setattr(
        receipt_module,
        "acquire_sqlite_audit_set",
        swap_during_database_lease,
    )
    kwargs = {
        "scratch_receipt": receipt_path,
        "expected_receipt_sha256": hashlib.sha256(
            receipt_path.read_bytes()
        ).hexdigest(),
        "source_paths": campaign["source_stores"],
        "expected_file_ids": tuple(range(101, 123)),
        "current_signature": "scene-current-signature",
    }
    if os.name == "nt":
        result = receipt_module.audit_scene_scratch_databases(**kwargs)
        assert result["status"] == "equivalent"
        assert blocked
    else:
        with pytest.raises(
            (RuntimeError, ValueError),
            match="receipt|identity|path",
        ):
            receipt_module.audit_scene_scratch_databases(**kwargs)
    assert attempted


def test_receipt_rejects_replaced_evidence_directory(
    tmp_path,
    monkeypatch,
):
    from scripts import scene_performance_artifacts as artifacts

    _campaign_data, run = _run(tmp_path, monkeypatch, "evidence-swap")
    evidence = run["measurement"].parent
    original_evidence = run["run_root"] / "original-evidence"
    os.replace(evidence, original_evidence)
    evidence.mkdir()
    shutil.copy2(
        original_evidence / run["measurement"].name,
        run["measurement"],
    )

    with pytest.raises(
        (RuntimeError, ValueError),
        match="evidence.*identity|identity.*evidence",
    ):
        artifacts.load_scene_performance_run(run["path"])
