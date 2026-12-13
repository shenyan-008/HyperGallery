# PURPOSE: Prove Scene performance decisions are rebuilt from real, isolated files and SQLite evidence.
# WHEN: Change Scene campaign/run manifests, performance comparison, or scratch result auditing.
# MAINTAIN: Use only tmp Git, tmp JSON, and tmp SQLite with the canonical 20-window/300-pair contract.
# DO NOT: Open protected profiles, media, network, Workers, P100, or accept caller-built summary dicts.
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess

import pytest


SOURCES = ("wd", "ram", "scene", "user")
RESOURCE_KEYS = (
    "source_read_workers",
    "source_prefetch_files",
    "source_prefetch_mb",
    "remote_queue_depth",
    "scene_batch_size",
    "worker_max_concurrent",
)
FAILURE_KEYS = (
    "errors",
    "retries",
    "oom_errors",
    "monitor_failures",
    "telemetry_failures",
    "persistence_failures",
    "aggregate_divergence",
)


def test_exact_execution_sequence_rejects_receipt_window_batch_drift():
    from types import SimpleNamespace

    from scripts.scene_performance_artifacts import (
        _require_exact_execution_sequence,
    )

    batch = {
        "seq": 2,
        "phase": "measurement",
        "commit_monotonic": 1014.0,
        "file_ids": [2],
        "row_count": 25,
        "batch_digest": "c" * 64,
    }
    execution_receipt = SimpleNamespace(
        measurement_file_ids=(2,),
        committed_file_ids=(1, 2, 3),
        phase_file_ids=(
            ("warmup", (1,)),
            ("measurement", (2,)),
            ("drain", (3,)),
        ),
        batches=(
            {**batch, "seq": 1, "phase": "warmup", "file_ids": [1]},
            batch,
            {**batch, "seq": 3, "phase": "drain", "file_ids": [3]},
        ),
        document={
            "execution_contract_digest": "a" * 64,
            "seal_digest": "b" * 64,
        },
    )
    receipt = SimpleNamespace(execution_receipt=execution_receipt)
    measurement = {
        "execution": {
            "committed_file_ids": [1, 2, 3],
            "warmup_file_ids": [1],
            "measurement_file_ids": [2],
            "drain_file_ids": [3],
            "execution_contract_digest": "a" * 64,
            "execution_seal_digest": "b" * 64,
        },
        "windows": [{
            "schema": "scene_pipeline_receipt_window.v1",
            "receipts": [dict(batch)],
        }],
    }

    _require_exact_execution_sequence(receipt, (2,), measurement)
    measurement["windows"][0]["receipts"][0]["batch_digest"] = "d" * 64
    with pytest.raises(ValueError, match="window receipts.*sealed"):
        _require_exact_execution_sequence(receipt, (2,), measurement)


DURATION_KEYS = (
    "source_read_ms",
    "source_read_wait_ms",
    "prepare_ms",
    "prepare_wait_ms",
    "inference_ms",
    "inference_wait_ms",
    "persistence_ms",
    "persistence_wait_ms",
    "worker_semaphore_wait_ms",
    "worker_decode_ms",
    "worker_preprocess_ms",
    "worker_gpu_lock_wait_ms",
    "worker_gpu_ms",
    "worker_format_ms",
    "worker_total_ms",
    "http_ms",
    "route_wait_ms",
    "source_store_commit_ms",
    "signature_checkpoint_ms",
)
COUNT_KEYS = (
    "completed_items",
    "errors",
    "retries",
    "oom_errors",
    "persistence_failures",
    "transport_attempts",
    "transport_retries",
    "telemetry_failures",
    "prepare_batches",
    "prepare_items",
    "inference_batches",
    "inference_items",
    "persistence_batches",
    "persistence_items",
    "worker_timing_batches",
    "scene_rows",
    "source_store_items",
    "signature_items",
    "checkpoint_items",
)
QUEUE_KEYS = (
    "source_read_occupancy",
    "prepare_occupancy",
    "inference_occupancy",
    "persistence_occupancy",
)


def _canonical_bytes(value):
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _digest(value):
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _seal(document, field):
    result = copy.deepcopy(document)
    result.pop(field, None)
    result[field] = _digest(result)
    return result


def _write_json(path, value):
    Path(path).write_bytes(_canonical_bytes(value) + b"\n")


def _git(args, cwd):
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_repository(tmp_path):
    root = tmp_path / "repository"
    if (root / ".git").is_dir():
        return root
    root.mkdir()
    _git(["init"], root)
    _git(["config", "user.email", "scene-test@example.invalid"], root)
    _git(["config", "user.name", "Scene Test"], root)
    (root / "artifact-source.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(["add", "artifact-source.py"], root)
    _git(["commit", "-m", "initial"], root)
    return root


def _snapshot(multiplier, completed_per_window):
    completed = completed_per_window * multiplier
    return {
        "observed_monotonic": 1000.0 + 15.0 * multiplier,
        "durations_ms": {
            key: float((index + 1) * multiplier)
            for index, key in enumerate(DURATION_KEYS)
        },
        "counts": {
            **{key: 0 for key in COUNT_KEYS},
            "completed_items": completed,
            "transport_attempts": 10 * multiplier,
            "scene_rows": completed * 25,
            "source_store_items": completed,
            "signature_items": completed,
            "checkpoint_items": completed,
        },
        "queues": {key: multiplier for key in QUEUE_KEYS},
    }


def _gpu_window(window_index, start):
    samples = []
    for offset in range(15):
        sample_index = (window_index - 1) * 15 + offset + 1
        observed = start + offset + 0.5
        interval_end = observed + 0.1
        samples.append({
            "sample_index": sample_index,
            "accepted": True,
            "pairing_skew_ms": 100.0,
            "interval_start_monotonic": interval_end - 1.0,
            "interval_end_monotonic": interval_end,
            "gpus": {
                "0": {
                    "sm_percent": 50,
                    "framebuffer_mb": 2000,
                    "observed_monotonic": observed,
                },
                "1": {
                    "sm_percent": 60,
                    "framebuffer_mb": 2100,
                    "observed_monotonic": observed + 0.1,
                },
            },
        })
    return {
        "event": "gpu_window",
        "window_index": window_index,
        "aligned_samples": 15,
        "both_idle_samples": 0,
        "samples": samples,
    }


def _window(index, completed_per_window):
    from scripts.scene_pipeline_performance import build_scene_pipeline_window

    before = _snapshot(index - 1, completed_per_window)
    after = _snapshot(index, completed_per_window)
    start = 1000.0 + (index - 1) * 15.0
    return build_scene_pipeline_window(
        window_id=index,
        start_monotonic=start,
        end_monotonic=start + 15.0,
        before=before,
        after=after,
        aggregate={
            "applied_generation": index,
            "pending_generations": 0,
            "oldest_pending_age_ms": 0.0,
            "observed_monotonic": start + 15.0,
        },
        gpu_window=_gpu_window(index, start),
    )


def _measurement_evidence(
    target_file_ids,
    completed_per_window,
    *,
    offset=0,
    execution_seal,
):
    completed = completed_per_window * 20
    return {
        "schema": "scene_performance_measurement_evidence.v1",
        "measurement_start_monotonic": 1000.0,
        "measurement_end_monotonic": 1300.0,
        "windows": [
            _window(index, completed_per_window)
            for index in range(1, 21)
        ],
        "monitor_snapshot": {
            "measurement_start_monotonic": 1000.0,
            "measurement_end_monotonic": 1299.6,
            "aligned_samples": 300,
            "accepted_samples": 300,
            "rejected_samples": 0,
            "partial_window_samples": 0,
            "monitor_failed": False,
            "shutdown_samples": 0,
            "missing_samples": 0,
            "measurement_complete": True,
        },
        "failure_counts": {key: 0 for key in FAILURE_KEYS},
        "execution": {
            "scheduled_file_ids": list(
                target_file_ids[offset:offset + completed]
            ),
            "consumed_items": completed,
            "completed_items": completed,
            "committed_file_ids": execution_seal["committed_file_ids"],
            "warmup_file_ids": execution_seal["phase_file_ids"]["warmup"],
            "measurement_file_ids": execution_seal[
                "phase_file_ids"
            ]["measurement"],
            "drain_file_ids": execution_seal["phase_file_ids"]["drain"],
            "execution_contract_digest": execution_seal[
                "execution_contract_digest"
            ],
            "execution_seal_digest": execution_seal["seal_digest"],
        },
        "current_scene_signature": "scene-current-signature",
    }


def _create_source_store(path, source, file_ids):
    from models.database import initialize_tag_store

    initialize_tag_store(source, str(path))
    connection = sqlite3.connect(path)
    try:
        tag_count = 25 if source == "scene" else 1
        connection.executemany(
            "INSERT INTO tags(id,name,created_time) VALUES (?,?,?)",
            [
                (
                    tag_id,
                    f"{source}-tag-{tag_id:02d}",
                    "2026-01-01 00:00:00",
                )
                for tag_id in range(1, tag_count + 1)
            ],
        )
        rows = []
        for file_id in file_ids:
            for tag_id in range(1, tag_count + 1):
                rows.append((
                    int(file_id),
                    tag_id,
                    900,
                    source,
                    tag_id if source == "scene" else None,
                ))
        connection.executemany(
            "INSERT INTO file_tags"
            "(file_id,tag_id,confidence,source,rank) VALUES (?,?,?,?,?)",
            rows,
        )
        connection.execute(
            "UPDATE tag_store_meta SET generation=1 WHERE id=1"
        )
        connection.commit()
    finally:
        connection.close()


def _create_signature_database(path, file_ids):
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            "CREATE TABLE artifact_sig("
            "file_id INTEGER NOT NULL,dimension TEXT NOT NULL,"
            "signature TEXT NOT NULL,updated_at REAL NOT NULL,"
            "PRIMARY KEY(file_id,dimension));"
            "CREATE TABLE artifact_failure("
            "file_id INTEGER NOT NULL,dimension TEXT NOT NULL,"
            "signature TEXT NOT NULL,error_code TEXT NOT NULL,"
            "updated_at REAL NOT NULL,PRIMARY KEY(file_id,dimension));"
        )
        connection.executemany(
            "INSERT INTO artifact_sig VALUES (?,?,?,?)",
            [
                (int(file_id), "scene", "scene-current-signature", 1.0)
                for file_id in file_ids
            ],
        )
        connection.commit()
    finally:
        connection.close()


def _create_aggregate(path, source_paths):
    from services.tag_aggregate import create_aggregate_schema

    connection = sqlite3.connect(path)
    try:
        create_aggregate_schema(
            connection,
            source_states={source: (1, 0) for source in SOURCES},
        )
        for source in SOURCES:
            source_connection = sqlite3.connect(source_paths[source])
            try:
                tags = source_connection.execute(
                    "SELECT id,name,created_time FROM tags ORDER BY id"
                ).fetchall()
                rows = source_connection.execute(
                    "SELECT file_id,tag_id,source,confidence,rank "
                    "FROM file_tags ORDER BY file_id,tag_id,source"
                ).fetchall()
            finally:
                source_connection.close()
            connection.executemany(
                "INSERT INTO aggregate_tags"
                "(store_source,source_tag_id,name,created_time) VALUES (?,?,?,?)",
                [(source, *row) for row in tags],
            )
            connection.executemany(
                "INSERT INTO aggregate_file_tags"
                "(store_source,file_id,source_tag_id,row_source,confidence,rank)"
                " VALUES (?,?,?,?,?,?)",
                [(source, *row) for row in rows],
            )
        connection.commit()
    finally:
        connection.close()


def _campaign_fixture(tmp_path):
    from scripts.scene_performance_artifacts import (
        build_scene_performance_campaign,
        write_scene_manifest_exclusive,
    )

    seed_root = tmp_path / "seed-profile"
    seed_root.mkdir()
    throughput = seed_root / "throughput.json"
    seed_manifest = seed_root / "profile.json"
    source_files = seed_root / "source-files.json"
    source_files_database = seed_root / "files.db"
    worker_model = seed_root / "scene-model.bin"
    measurement_contract = seed_root / "measurement-contract.json"
    scratch_contract = seed_root / "scratch-contract.json"
    authorization_contract = seed_root / "authorization-contract.json"
    scene_file_ids = list(range(101, 251))
    _write_json(throughput, {"verified_items_per_second": 1.0})
    _write_json(seed_manifest, {"profile": "numeric-seed"})
    _write_json(source_files, {"file_ids": scene_file_ids})
    connection = sqlite3.connect(source_files_database)
    try:
        connection.execute(
            "CREATE TABLE files("
            "id INTEGER PRIMARY KEY,file_type TEXT,is_excluded INTEGER)"
        )
        connection.executemany(
            "INSERT INTO files(id,file_type,is_excluded) VALUES(?,?,?)",
            [(file_id, "image", 0) for file_id in scene_file_ids],
        )
        connection.commit()
    finally:
        connection.close()
    worker_model.write_bytes(b"scene-model-v1")
    _write_json(
        measurement_contract,
        {"schema": "scene_measurement_contract.v1", "pairs": 300, "windows": 20},
    )
    _write_json(
        scratch_contract,
        {"schema": "scene_scratch_contract.v1", "isolated": True},
    )
    _write_json(
        authorization_contract,
        {"schema": "scene_scratch_authorization_contract.v1", "external": True},
    )
    source_stores = {}
    for index, source in enumerate(("wd", "ram", "user"), 1):
        path = seed_root / f"{source}.db"
        _create_source_store(path, source, [900 + index])
        source_stores[source] = path
    seed_scene = seed_root / "scene.db"
    seed_signatures = seed_root / "signatures.db"
    seed_aggregate = seed_root / "aggregate.db"
    _create_source_store(seed_scene, "scene", [*scene_file_ids, 999])
    _create_signature_database(seed_signatures, [*scene_file_ids, 999])
    connection = sqlite3.connect(seed_signatures)
    try:
        connection.execute(
            "INSERT INTO artifact_sig VALUES(999,'thumbnail','thumb',1.0)"
        )
        connection.commit()
    finally:
        connection.close()
    _create_aggregate(
        seed_aggregate,
        {**source_stores, "scene": seed_scene},
    )
    connection = sqlite3.connect(seed_aggregate)
    try:
        assert connection.execute(
            "PRAGMA journal_mode=WAL"
        ).fetchone()[0] == "wal"
    finally:
        connection.close()
    repository_root = _git_repository(tmp_path)
    scratch_root = (
        repository_root
        / ".codex-runtime"
        / "tag-policy-scene-aggregate"
        / "migration-1"
        / "scratch"
    )
    scratch_root.mkdir(parents=True)
    protected_root = tmp_path / "protected-root"
    protected_root.mkdir()
    seed_databases = {
        **source_stores,
        "scene": seed_scene,
        "signatures": seed_signatures,
        "aggregate": seed_aggregate,
    }
    campaign = build_scene_performance_campaign(
        campaign_id="campaign-1",
        migration_run_id="migration-1",
        repository_root=repository_root,
        throughput_evidence_path=throughput,
        throughput_json_pointer="/verified_items_per_second",
        seed_profile_root=seed_root,
        seed_profile_manifest=seed_manifest,
        source_files_manifest=source_files,
        source_files_database=source_files_database,
        seed_databases=seed_databases,
        required_protected_paths=[protected_root],
        worker_model=worker_model,
        measurement_contract=measurement_contract,
        scratch_contract=scratch_contract,
        authorization_contract=authorization_contract,
        seed_file_ids=scene_file_ids,
        gpu_warmup_items=1,
    )
    campaign_path = tmp_path / "scene-performance-campaign.json"
    write_scene_manifest_exclusive(campaign_path, campaign)
    return {
        "path": campaign_path,
        "document": campaign,
        "seed_root": seed_root,
        "throughput": throughput,
        "source_files_database": source_files_database,
        "source_stores": source_stores,
        "seed_scene": seed_scene,
        "seed_signatures": seed_signatures,
        "seed_aggregate": seed_aggregate,
        "seed_databases": seed_databases,
        "protected_root": protected_root,
        "repository_root": repository_root,
        "scratch_root": scratch_root,
    }


def _resources(value=1):
    return {key: value for key in RESOURCE_KEYS}


def _execution_contract(repository, artifact, config, campaign, resources):
    config_document = json.loads(config.read_text("utf-8"))
    return {
        "repository_head": _git(["rev-parse", "HEAD"], repository).lower(),
        "artifact_digest": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "config_digest": _digest(config_document),
        "worker_model_digest": campaign["document"]["worker_model"]["sha256"],
        "effective_resources": dict(resources),
    }


def _run_fixture(
    tmp_path,
    campaign,
    repository,
    *,
    role,
    run_id,
    completed_per_window,
    resources,
    baseline_resources,
    artifact,
    config,
    input_path,
    selected_candidate_manifest=None,
    run_root=None,
    manifest_name="run-manifest.json",
    scratch_mutator=None,
):
    from scripts.scene_performance_artifacts import (
        build_scene_performance_run_manifest,
        write_scene_manifest_exclusive,
    )
    from scripts.scene_pipeline_scratch import open_scene_scratch_runtime
    from scripts.scene_scratch_authorization import (
        build_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    if run_root is not None or manifest_name != "run-manifest.json":
        raise ValueError("scratch receipt owns the exact run root and manifest")
    authorization_path = (
        tmp_path / "scratch-authorizations" / f"{run_id}.json"
    )
    authorization_path.parent.mkdir(exist_ok=True)
    authorization_document = build_scene_scratch_authorization(
        authorization_path=authorization_path,
        campaign_manifest=campaign["path"],
        role=role,
        measurement_run_id=run_id,
        approval_text_sha256=hashlib.sha256(
            f"synthetic approval:{role}:{run_id}".encode("ascii")
        ).hexdigest(),
        issuer="synthetic-test-issuer",
        approved_at="2026-07-29T12:00:00+08:00",
    )
    write_scene_scratch_authorization_exclusive(
        authorization_path, authorization_document
    )
    campaign_document = json.loads(campaign["path"].read_text("utf-8"))
    target = campaign_document["target_file_ids"]
    completed = completed_per_window * 20
    phase_counts = {
        "warmup": 1,
        "measurement": completed,
        "drain": 1,
    }
    committed_prefix = tuple(target[:completed + 2])
    execution_contract = _execution_contract(
        repository,
        artifact,
        config,
        campaign,
        resources,
    )
    with open_scene_scratch_runtime(
        scratch_authorization=authorization_path,
    ) as scratch:
        if scratch_mutator is not None:
            scratch_mutator(scratch, execution_contract)
        else:
            from test_scene_execution_receipt import (
                _record_execution_phases,
            )

            _record_execution_phases(
                scratch,
                committed_prefix,
                phase_counts,
                execution_contract,
                armed_file_ids=tuple(target),
            )
    run_root = Path(scratch.run_root)
    measurement = Path(scratch.evidence_directory) / (
        f"{run_id}-measurement.json"
    )
    resources_path = run_root / f"{run_id}-resources.json"
    _write_json(
        measurement,
        _measurement_evidence(
            target,
            completed_per_window,
            offset=1,
            execution_seal=scratch.execution_seal,
        ),
    )
    _write_json(resources_path, resources)
    scene_store = Path(scratch.scene_tag_database)
    signature_store = Path(scratch.scene_signature_database)
    aggregate = Path(scratch.aggregate_database)
    builder_args = {
        "role": role,
        "measurement_run_id": run_id,
        "campaign_manifest": campaign["path"],
        "repository_root": repository,
        "artifact": artifact,
        "config": config,
        "input_file": input_path,
        "resources": resources_path,
        "baseline_resources": baseline_resources,
        "scratch_authorization": authorization_path,
        "scratch_receipt": Path(scratch.receipt_path),
        "measurement_evidence": measurement,
        "selected_candidate_manifest": selected_candidate_manifest,
    }
    document = build_scene_performance_run_manifest(**builder_args)
    manifest = Path(scratch.manifest_path)
    write_scene_manifest_exclusive(manifest, document)
    return {
        "path": manifest,
        "document": document,
        "builder_args": builder_args,
        "run_root": run_root,
        "measurement": measurement,
        "resources": resources_path,
        "scene_store": scene_store,
        "signature_store": signature_store,
        "aggregate": aggregate,
        "scratch_receipt": Path(scratch.receipt_path),
        "scratch_authorization": authorization_path,
    }


def _shared_run_inputs(tmp_path):
    repository = _git_repository(tmp_path)
    artifact_v1 = tmp_path / "artifact-v1.bin"
    artifact_v2 = tmp_path / "artifact-v2.bin"
    config_v1 = tmp_path / "config-v1.json"
    config_v2 = tmp_path / "config-v2.json"
    input_path = tmp_path / "input.json"
    artifact_v1.write_bytes(b"artifact-v1")
    artifact_v2.write_bytes(b"artifact-v2")
    _write_json(config_v1, {"version": 1})
    _write_json(config_v2, {"version": 2})
    _write_json(input_path, {"fixed_input": True})
    return repository, artifact_v1, artifact_v2, config_v1, config_v2, input_path


@pytest.mark.parametrize("drift", ["head", "artifact", "config", "input", "resources"])
def test_run_loader_recomputes_head_artifact_config_input_resources(tmp_path, drift):
    from scripts.scene_performance_artifacts import load_scene_performance_run

    campaign = _campaign_fixture(tmp_path)
    (
        repository,
        artifact,
        _artifact_v2,
        config,
        _config_v2,
        input_path,
    ) = _shared_run_inputs(tmp_path)
    run = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="baseline",
        run_id="baseline",
        completed_per_window=150,
        resources=_resources(),
        baseline_resources=_resources(),
        artifact=artifact,
        config=config,
        input_path=input_path,
    )
    assert load_scene_performance_run(run["path"]).measurement_run_id == "baseline"

    if drift == "head":
        (repository / "artifact-source.py").write_text(
            "VALUE = 2\n", encoding="utf-8"
        )
        _git(["add", "artifact-source.py"], repository)
        _git(["commit", "-m", "drift"], repository)
    elif drift == "artifact":
        artifact.write_bytes(b"artifact-drift")
    elif drift == "config":
        _write_json(config, {"version": 99})
    elif drift == "input":
        _write_json(input_path, {"fixed_input": False})
    else:
        _write_json(run["resources"], _resources(2))

    with pytest.raises(ValueError, match=drift):
        load_scene_performance_run(run["path"])


def test_run_loader_reuses_exact_20_window_300_pair_finalizer(tmp_path):
    from scripts.scene_performance_artifacts import (
        build_scene_performance_run_manifest,
        load_scene_performance_run,
    )

    campaign = _campaign_fixture(tmp_path)
    repository, artifact, _, config, _, input_path = _shared_run_inputs(tmp_path)
    run = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="baseline",
        run_id="baseline",
        completed_per_window=150,
        resources=_resources(),
        baseline_resources=_resources(),
        artifact=artifact,
        config=config,
        input_path=input_path,
    )
    assert load_scene_performance_run(run["path"]).median_items_per_second == 10.0

    evidence = json.loads(run["measurement"].read_text("utf-8"))
    evidence["windows"].pop()
    _write_json(run["measurement"], evidence)
    _write_json(
        run["path"],
        build_scene_performance_run_manifest(**run["builder_args"]),
    )
    with pytest.raises(ValueError, match="exactly 20 complete windows"):
        load_scene_performance_run(run["path"])


def test_run_loader_allows_complete_bubbles_only_for_baseline(tmp_path):
    from scripts.scene_performance_artifacts import (
        build_scene_performance_run_manifest,
        load_scene_performance_run,
    )

    campaign = _campaign_fixture(tmp_path)
    repository, artifact, _, config, _, input_path = _shared_run_inputs(tmp_path)

    for role in ("baseline", "candidate"):
        run = _run_fixture(
            tmp_path,
            campaign,
            repository,
            role=role,
            run_id=f"{role}-with-bubble",
            completed_per_window=150,
            resources=_resources(),
            baseline_resources=_resources(),
            artifact=artifact,
            config=config,
            input_path=input_path,
        )
        evidence = json.loads(run["measurement"].read_text("utf-8"))
        sample = evidence["windows"][0]["gpu"]["samples"][0]
        for gpu in sample["gpus"].values():
            gpu["sm_percent"] = 0
        evidence["windows"][0]["gpu"]["both_idle_samples"] = 1
        _write_json(run["measurement"], evidence)
        _write_json(
            run["path"],
            build_scene_performance_run_manifest(**run["builder_args"]),
        )

        if role == "baseline":
            loaded = load_scene_performance_run(run["path"])
            assert loaded.median_items_per_second == 10.0
        else:
            with pytest.raises(
                ValueError,
                match="both_idle_samples must be zero",
            ):
                load_scene_performance_run(run["path"])


def test_run_loader_rejects_v1_without_fallback(tmp_path):
    from scripts.scene_performance_artifacts import load_scene_performance_run

    campaign = _campaign_fixture(tmp_path)
    repository, artifact, _, config, _, input_path = _shared_run_inputs(tmp_path)
    run = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="baseline",
        run_id="baseline-v2",
        completed_per_window=150,
        resources=_resources(),
        baseline_resources=_resources(),
        artifact=artifact,
        config=config,
        input_path=input_path,
    )
    legacy = copy.deepcopy(run["document"])
    legacy["schema"] = "scene_performance_run_manifest.v1"
    _write_json(run["path"], _seal(legacy, "manifest_digest"))
    with pytest.raises(ValueError, match="run manifest schema is unsupported"):
        load_scene_performance_run(run["path"])


@pytest.mark.skipif(os.name != "nt", reason="Windows junction contract")
def test_run_loader_rejects_junction_traversal_before_database_audit(tmp_path):
    from scripts.scene_performance_artifacts import load_scene_performance_run

    campaign = _campaign_fixture(tmp_path)
    repository, artifact, _, config, _, input_path = _shared_run_inputs(tmp_path)
    run = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="baseline",
        run_id="baseline",
        completed_per_window=150,
        resources=_resources(),
        baseline_resources=_resources(),
        artifact=artifact,
        config=config,
        input_path=input_path,
    )
    sentinel = run["run_root"] / "sentinel.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    alias = tmp_path / "run-alias"
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(alias), str(run["run_root"])],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.skip(f"junction unavailable: {result.stderr.strip()}")
    try:
        with pytest.raises(ValueError, match="reparse point"):
            load_scene_performance_run(alias / run["path"].name)
    finally:
        os.rmdir(alias)
    assert sentinel.read_text("utf-8") == "preserve"


@pytest.mark.parametrize("corruption", ["scene_rows", "signature", "aggregate"])
def test_run_loader_audits_scene_rows_signatures_and_aggregate(tmp_path, corruption):
    from scripts.scene_performance_artifacts import (
        build_scene_performance_run_manifest,
        load_scene_performance_run,
    )

    campaign = _campaign_fixture(tmp_path)
    repository, artifact, _, config, _, input_path = _shared_run_inputs(tmp_path)
    run = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="baseline",
        run_id="baseline",
        completed_per_window=150,
        resources=_resources(),
        baseline_resources=_resources(),
        artifact=artifact,
        config=config,
        input_path=input_path,
    )
    assert load_scene_performance_run(run["path"]).median_items_per_second == 10.0

    if corruption == "scene_rows":
        database = run["scene_store"]
        sql = "DELETE FROM file_tags WHERE id=(SELECT MIN(id) FROM file_tags)"
    elif corruption == "signature":
        database = run["signature_store"]
        sql = "UPDATE artifact_sig SET signature='wrong'"
    else:
        database = run["aggregate"]
        sql = (
            "DELETE FROM aggregate_file_tags WHERE rowid="
            "(SELECT MIN(rowid) FROM aggregate_file_tags WHERE store_source='scene')"
        )
    connection = sqlite3.connect(database)
    try:
        connection.execute(sql)
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(
        (ValueError, RuntimeError),
        match="identity|sha256|receipt|signature checkpoint",
    ):
        load_scene_performance_run(run["path"])


def test_comparator_discloses_bubbly_baseline_and_rejects_invalid_runs(tmp_path):
    from scripts.scene_performance_artifacts import (
        build_scene_performance_run_manifest,
        compare_scene_performance_manifests,
    )

    campaign = _campaign_fixture(tmp_path)
    repository, artifact_v1, artifact_v2, config_v1, config_v2, input_path = (
        _shared_run_inputs(tmp_path)
    )
    baseline_resources = _resources()
    candidate_resources = {**baseline_resources, "source_read_workers": 2}
    baseline = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="baseline",
        run_id="baseline",
        completed_per_window=150,
        resources=baseline_resources,
        baseline_resources=baseline_resources,
        artifact=artifact_v1,
        config=config_v1,
        input_path=input_path,
    )
    baseline_evidence = json.loads(
        baseline["measurement"].read_text("utf-8")
    )
    baseline_sample = baseline_evidence["windows"][0]["gpu"]["samples"][0]
    for gpu in baseline_sample["gpus"].values():
        gpu["sm_percent"] = 0
    baseline_evidence["windows"][0]["gpu"]["both_idle_samples"] = 1
    _write_json(baseline["measurement"], baseline_evidence)
    baseline["document"] = build_scene_performance_run_manifest(
        **baseline["builder_args"]
    )
    _write_json(baseline["path"], baseline["document"])
    candidate = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="candidate",
        run_id="candidate",
        completed_per_window=165,
        resources=candidate_resources,
        baseline_resources=baseline_resources,
        artifact=artifact_v2,
        config=config_v2,
        input_path=input_path,
    )
    final = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="final",
        run_id="final",
        completed_per_window=160,
        resources=candidate_resources,
        baseline_resources=baseline_resources,
        artifact=artifact_v2,
        config=config_v2,
        input_path=input_path,
        selected_candidate_manifest=candidate["path"],
    )

    result = compare_scene_performance_manifests(
        baseline_manifest=baseline["path"],
        candidate_manifests=[candidate["path"]],
        final_manifest=final["path"],
    )
    assert result["status"] == "passed"
    assert result["baseline_measurement_status"] == "measured_with_bubbles"
    assert result["baseline_both_idle_samples"] == 1
    assert result["selected_candidate_run_id"] == "candidate"
    assert result["final_run_id"] == "final"

    slow_candidate = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="candidate",
        run_id="slow-candidate",
        completed_per_window=145,
        resources=candidate_resources,
        baseline_resources=baseline_resources,
        artifact=artifact_v2,
        config=config_v2,
        input_path=input_path,
    )
    with pytest.raises(RuntimeError, match="needs_judgment"):
        compare_scene_performance_manifests(
            baseline_manifest=baseline["path"],
            candidate_manifests=[slow_candidate["path"]],
            final_manifest=final["path"],
        )

    slow_final = _run_fixture(
        tmp_path,
        campaign,
        repository,
        role="final",
        run_id="slow-final",
        completed_per_window=150,
        resources=candidate_resources,
        baseline_resources=baseline_resources,
        artifact=artifact_v2,
        config=config_v2,
        input_path=input_path,
        selected_candidate_manifest=candidate["path"],
    )
    with pytest.raises(RuntimeError, match="needs_judgment"):
        compare_scene_performance_manifests(
            baseline_manifest=baseline["path"],
            candidate_manifests=[candidate["path"]],
            final_manifest=slow_final["path"],
        )

    final["resources"].write_text(
        json.dumps(candidate_resources, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_json(
        final["path"],
        build_scene_performance_run_manifest(**final["builder_args"]),
    )
    with pytest.raises(ValueError, match="final run resources"):
        compare_scene_performance_manifests(
            baseline_manifest=baseline["path"],
            candidate_manifests=[candidate["path"]],
            final_manifest=final["path"],
        )
    _write_json(final["resources"], candidate_resources)
    final["document"] = build_scene_performance_run_manifest(
        **final["builder_args"]
    )
    _write_json(final["path"], final["document"])

    with pytest.raises(TypeError, match="Path"):
        compare_scene_performance_manifests(
            baseline_manifest=baseline["document"],
            candidate_manifests=[candidate["path"]],
            final_manifest=final["path"],
        )

    with pytest.raises(ValueError, match="exact run root"):
        _run_fixture(
            tmp_path,
            campaign,
            repository,
            role="candidate",
            run_id="shared-candidate",
            completed_per_window=165,
            resources=candidate_resources,
            baseline_resources=baseline_resources,
            artifact=artifact_v2,
            config=config_v2,
            input_path=input_path,
            run_root=baseline["run_root"],
            manifest_name="shared-candidate-manifest.json",
        )

    bad_final = copy.deepcopy(final["document"])
    bad_final["selected_candidate_manifest_digest"] = baseline["document"][
        "manifest_digest"
    ]
    _write_json(final["path"], _seal(bad_final, "manifest_digest"))
    with pytest.raises(ValueError, match="selected candidate"):
        compare_scene_performance_manifests(
            baseline_manifest=baseline["path"],
            candidate_manifests=[candidate["path"]],
            final_manifest=final["path"],
        )

    _write_json(final["path"], final["document"])
    artifact_v2.write_bytes(b"tampered-after-first-comparison")
    with pytest.raises(ValueError, match="artifact"):
        compare_scene_performance_manifests(
            baseline_manifest=baseline["path"],
            candidate_manifests=[candidate["path"]],
            final_manifest=final["path"],
        )
