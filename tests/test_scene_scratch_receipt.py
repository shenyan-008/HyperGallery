# PURPOSE: Prove Scene run artifacts accept only receipt-bound scratch databases and full-seed-safe audits.
# WHEN: Change Scene scratch receipts, run manifest bindings, WAL checks, or prefix-aware result auditing.
# MAINTAIN: Reuse only tmp numeric fixtures from the focused artifact test module.
# DO NOT: Open protected profiles, media, network, Workers, P100, or governance files.
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sqlite3

import pytest


_SUPPORT_PATH = Path(__file__).with_name(
    "test_scene_performance_artifacts.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "_scene_performance_test_support",
    _SUPPORT_PATH,
)
support = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(support)


def _base_run(tmp_path, run_id, *, scratch_mutator=None):
    campaign = support._campaign_fixture(tmp_path)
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
        scratch_mutator=scratch_mutator,
    )
    return campaign, run


def test_run_loader_rejects_manual_run_root_without_scratch_receipt(tmp_path):
    from scripts.scene_performance_artifacts import load_scene_performance_run

    _campaign, run = _base_run(tmp_path, "manual-root")
    forged = dict(run["document"])
    forged["scratch"] = {
        "run_root": {"path": str(run["run_root"])},
        "scene_tag_database": {"path": str(run["scene_store"])},
        "scene_signature_database": {
            "path": str(run["signature_store"])
        },
        "aggregate_database": {"path": str(run["aggregate"])},
        "measurement_evidence": {
            "path": str(run["measurement"])
        },
    }
    support._write_json(
        run["path"],
        support._seal(forged, "manifest_digest"),
    )
    with pytest.raises(ValueError, match="scratch"):
        load_scene_performance_run(run["path"])


def test_run_loader_rejects_database_replacement_after_manifest_hash(
    tmp_path, monkeypatch,
):
    from scripts import scene_performance_artifacts as artifacts

    campaign, run = _base_run(tmp_path, "replace-after-hash")
    replacement = run["run_root"] / "replacement-scene.db"
    completed = sorted(set(campaign["document"]["target_file_ids"][:20]))
    support._create_source_store(replacement, "scene", completed)
    connection = sqlite3.connect(replacement)
    try:
        connection.execute("PRAGMA user_version=7")
        connection.commit()
    finally:
        connection.close()

    original_audit = artifacts._audit_scene_databases

    def replace_then_audit(**kwargs):
        os.replace(replacement, run["scene_store"])
        return original_audit(**kwargs)

    monkeypatch.setattr(
        artifacts,
        "_audit_scene_databases",
        replace_then_audit,
    )
    with pytest.raises((RuntimeError, ValueError), match="identity|sha256|receipt"):
        artifacts.load_scene_performance_run(run["path"])


def test_run_loader_rejects_writer_during_stable_audit_lease(
    tmp_path, monkeypatch,
):
    from scripts import scene_performance_artifacts as artifacts
    from scripts import scene_scratch_receipt

    _campaign, run = _base_run(tmp_path, "wal-after-inventory")
    original_acquire = scene_scratch_receipt.acquire_sqlite_audit_set
    injected = False

    @contextmanager
    def inject_wal(paths):
        nonlocal injected
        with original_acquire(paths) as audit_set:
            if "aggregate" in paths:
                injected = True
                writer = None
                try:
                    writer = sqlite3.connect(
                        run["aggregate"],
                        timeout=0.05,
                    )
                    writer.execute("PRAGMA journal_mode=WAL")
                    writer.execute("PRAGMA user_version=7")
                    writer.commit()
                except (OSError, sqlite3.Error) as exc:
                    raise RuntimeError(
                        "WAL writer was blocked by stable audit lease"
                    ) from exc
                finally:
                    if writer is not None:
                        writer.close()
            yield audit_set

    monkeypatch.setattr(
        scene_scratch_receipt,
        "acquire_sqlite_audit_set",
        inject_wal,
    )
    with pytest.raises(
        (RuntimeError, ValueError),
        match="WAL|wal|held image|path stat|sidecar",
    ):
        artifacts.load_scene_performance_run(run["path"])
    assert injected


def test_run_loader_accepts_full_seed_and_rejects_nonprefix_tamper(tmp_path):
    from scripts.scene_performance_artifacts import load_scene_performance_run

    normal_root = tmp_path / "normal"
    normal_root.mkdir()
    _campaign, run = _base_run(normal_root, "full-seed")
    verified = load_scene_performance_run(run["path"])
    assert verified.measurement_run_id == "full-seed"

    def mutate_nonprefix(scratch, execution_contract):
        from test_scene_execution_receipt import _record_execution_phases

        committed = tuple(scratch.campaign.target_file_ids[:22])
        _record_execution_phases(
            scratch,
            committed,
            {"warmup": 1, "measurement": 20, "drain": 1},
            execution_contract,
            armed_file_ids=tuple(scratch.campaign.target_file_ids),
        )
        for database, table, tag_column in (
            (scratch.scene_tag_database, "file_tags", "tag_id"),
            (
                scratch.aggregate_database,
                "aggregate_file_tags",
                "source_tag_id",
            ),
        ):
            connection = sqlite3.connect(database)
            try:
                connection.execute(
                    f"UPDATE {table} SET confidence=899 "
                    f"WHERE file_id=999 AND {tag_column}=1"
                )
                connection.commit()
            finally:
                connection.close()

    tamper_root = tmp_path / "tamper"
    tamper_root.mkdir()
    _campaign, tampered = _base_run(
        tamper_root,
        "nonprefix-tamper",
        scratch_mutator=mutate_nonprefix,
    )
    with pytest.raises(
        (RuntimeError, ValueError),
        match="nonprefix",
    ):
        load_scene_performance_run(tampered["path"])
