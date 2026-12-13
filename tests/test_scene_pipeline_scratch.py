# PURPOSE: Lock Scene performance scratch stores to explicit temporary SQLite identities. WHEN: Change scratch orchestration, Scene persistence injection, or aggregate synchronization. MAINTAIN: Use only tmp/fake numeric data and canonical production persistence functions. DO NOT: Open protected profiles, media, network, Workers, or patch global runtime configuration.
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import sqlite3

import pytest
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker


SOURCES = ("wd", "ram", "scene", "user")


class _ExecutionRecorder:
    def __init__(self):
        self.batches = []

    def record_committed_batch(self, **document):
        self.batches.append(document)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _seed_bundle(tmp_path):
    from models.database import initialize_tag_store
    from services.signature_store import record_signature
    from services.tag_aggregate import AggregateRuntimeState, create_aggregate_schema

    seed = tmp_path / "seed"
    seed.mkdir()
    sources = {}
    for source in SOURCES:
        path = seed / f"seed-tags-{source}.db"
        initialize_tag_store(source, str(path))
        sources[source] = path

    signature = seed / "seed-signatures.db"
    record_signature(
        99,
        "thumbnail",
        "seed-signature",
        database_path=str(signature),
    )

    aggregate = seed / "seed-aggregate.db"
    connection = sqlite3.connect(aggregate)
    try:
        create_aggregate_schema(
            connection,
            source_states={source: (0, 0) for source in SOURCES},
        )
        connection.commit()
    finally:
        connection.close()

    runtime = AggregateRuntimeState(
        enabled=True,
        reason="scratch_test",
        aggregate_path=str(aggregate),
        receipt_path="",
        applied_generations=(0, 0, 0, 0),
        applied_change_ids=(0, 0, 0, 0),
        source_schema_sha256={},
    )
    return sources, signature, aggregate, runtime


def _write_json(path, document):
    path.write_text(
        json.dumps(
            document,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="ascii",
    )


def _scratch_authorization(
    tmp_path,
    sources,
    signature,
    aggregate,
    *,
    run_id,
    protected_paths=(),
    seed_file_ids=(1,),
):
    from scripts.scene_performance_campaign import (
        build_scene_performance_campaign,
    )
    from scripts.scene_performance_artifacts import (
        write_scene_manifest_exclusive,
    )
    from scripts.scene_scratch_authorization import (
        build_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    contract = tmp_path / f"contract-{run_id}"
    contract.mkdir()
    repository = contract / "repository"
    repository.mkdir()
    migration_run_id = f"migration-{run_id}"
    (
        repository
        / ".codex-runtime"
        / "tag-policy-scene-aggregate"
        / migration_run_id
        / "scratch"
    ).mkdir(parents=True)
    profile = contract / "profile"
    profile.mkdir()
    throughput = contract / "throughput.json"
    profile_manifest = profile / "profile.json"
    source_files = contract / "source-files.json"
    source_files_database = contract / "files.db"
    worker_model = contract / "worker-model.bin"
    measurement_contract = contract / "measurement-contract.json"
    scratch_contract = contract / "scratch-contract.json"
    authorization_contract = contract / "authorization-contract.json"
    _write_json(throughput, {"verified_items_per_second": 1.0})
    _write_json(profile_manifest, {"profile": "numeric-only"})
    _write_json(source_files, {"file_ids": list(seed_file_ids)})
    connection = sqlite3.connect(source_files_database)
    try:
        connection.execute(
            "CREATE TABLE files("
            "id INTEGER PRIMARY KEY,file_type TEXT,is_excluded INTEGER)"
        )
        connection.executemany(
            "INSERT INTO files(id,file_type,is_excluded) VALUES(?,?,?)",
            [(file_id, "image", 0) for file_id in seed_file_ids],
        )
        connection.commit()
    finally:
        connection.close()
    worker_model.write_bytes(b"synthetic-scene-model")
    _write_json(measurement_contract, {"schema": "measurement.v1"})
    _write_json(scratch_contract, {"schema": "scratch.v1"})
    _write_json(authorization_contract, {"schema": "authorization.v1"})
    campaign = build_scene_performance_campaign(
        campaign_id=f"campaign-{run_id}",
        migration_run_id=migration_run_id,
        repository_root=repository,
        throughput_evidence_path=throughput,
        throughput_json_pointer="/verified_items_per_second",
        seed_profile_root=profile,
        seed_profile_manifest=profile_manifest,
        source_files_manifest=source_files,
        source_files_database=source_files_database,
        seed_databases={
            **sources,
            "signatures": signature,
            "aggregate": aggregate,
        },
        required_protected_paths=tuple(
            Path(path) for path in protected_paths
        ),
        worker_model=worker_model,
        measurement_contract=measurement_contract,
        scratch_contract=scratch_contract,
        authorization_contract=authorization_contract,
        seed_file_ids=list(seed_file_ids),
        gpu_warmup_items=1,
    )
    campaign_path = contract / "campaign.json"
    write_scene_manifest_exclusive(campaign_path, campaign)
    authorization_path = contract / "authorization.json"
    authorization = build_scene_scratch_authorization(
        authorization_path=authorization_path,
        campaign_manifest=campaign_path,
        role="baseline",
        measurement_run_id=run_id,
        approval_text_sha256=hashlib.sha256(
            f"synthetic approval:{run_id}".encode("ascii")
        ).hexdigest(),
        issuer="synthetic-test-issuer",
        approved_at="2026-07-29T12:00:00+08:00",
    )
    write_scene_scratch_authorization_exclusive(
        authorization_path,
        authorization,
    )
    return authorization_path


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
            (f"scene-{index:02d}", 1.0 - index / 100.0)
            for index in range(25)
        ],
    )
    monkeypatch.setattr(
        converge_run,
        "_load_scene_payload",
        lambda file_id, _metadata: f"payload-{file_id}".encode("ascii"),
    )
    monkeypatch.setattr(converge_run, "_scene_batch_size", lambda _value: 1)
    monkeypatch.setattr(
        converge_run,
        "_remote_infer_queue_depth",
        lambda _dimensions: 1,
    )
    monkeypatch.setattr(signatures, "scene_signature", lambda: "scene-sig")


def _run_canonical_scene(scratch):
    from scripts.scene_pipeline_scratch import run_scene_scratch_harness

    state = {
        "running": True,
        "done": 0,
        "success": 0,
        "errors": 0,
    }
    result = run_scene_scratch_harness(
        declared_file_ids=(1, 1, 1),
        consume_items=3,
        universe={1: ("numeric-only",)},
        state=state,
        scratch_runtime=scratch,
        batch_size=1,
        execution_contract={
            "repository_head": "1" * 40,
            "artifact_digest": "2" * 64,
            "config_sha256": "3" * 64,
            "config_digest": "4" * 64,
            "worker_model_digest": "5" * 64,
            "effective_resources": {
                "source_read_workers": 1,
                "source_prefetch_files": 1,
                "source_prefetch_mb": 1,
                "remote_queue_depth": 1,
                "scene_batch_size": 1,
                "worker_max_concurrent": 1,
            },
        },
        phase_item_counts={
            "warmup": 1,
            "measurement": 1,
            "drain": 1,
        },
    )
    assert state["success"] == 3
    assert state["errors"] == 0
    assert result["consumed_file_ids"] == (1, 1, 1)


def test_formal_scratch_driver_arms_full_target_and_returns_actual_prefix(
    tmp_path,
    monkeypatch,
):
    from types import SimpleNamespace

    from scripts.scene_pipeline_scratch import run_scene_scratch_harness
    from services import converge_run

    class Recorder:
        def arm(self, file_ids, *, execution_contract):
            self.file_ids = tuple(file_ids)
            self.execution_contract = execution_contract

    recorder = Recorder()
    runtime = SimpleNamespace(
        layout={
            "measurement_run_id": "formal-run",
            "run_root": str(tmp_path),
            "scene_tag_database": str(tmp_path / "scene.db"),
        },
        campaign=SimpleNamespace(
            document={"target_file_ids": [1, 2, 3, 4]}
        ),
        scene_execution_recorder=recorder,
        scene_tag_session_factory=object(),
        scene_signature_database=str(tmp_path / "signatures.db"),
        connection_guard=object(),
    )
    monkeypatch.setattr(
        converge_run,
        "_run_scene_dimension",
        lambda *_args, **_kwargs: pytest.fail(
            "formal phase driver owns the canonical invocation"
        ),
    )
    state = {"running": True, "success": 0}

    def drive(prefix, _universe, state, _runner, _kwargs, _recorder):
        state["success"] += 2
        return prefix[:2]

    result = run_scene_scratch_harness(
        declared_file_ids=(1, 2, 3, 4),
        consume_items=4,
        universe={file_id: ("numeric-only",) for file_id in range(1, 5)},
        state=state,
        scratch_runtime=runtime,
        execution_contract={
            "repository_head": "1" * 40,
            "artifact_digest": "2" * 64,
            "config_sha256": "3" * 64,
            "config_digest": "4" * 64,
            "worker_model_digest": "5" * 64,
            "effective_resources": {
                "source_read_workers": 1,
                "source_prefetch_files": 1,
                "source_prefetch_mb": 1,
                "remote_queue_depth": 1,
                "scene_batch_size": 1,
                "worker_max_concurrent": 1,
            },
        },
        phase_driver=drive,
    )

    assert recorder.file_ids == (1, 2, 3, 4)
    assert result["consumed_items"] == 2
    assert result["completed_items"] == 2
    assert result["consumed_file_ids"] == (1, 2)


def _connection_path(connection):
    row = connection.execute("PRAGMA database_list").fetchone()
    return Path(row[2]).resolve()


def test_connection_guards_run_before_wal_or_schema_and_explicit_parent_is_required(
    tmp_path,
):
    from models.database import _create_sync_engine
    from services import signature_store

    engine_path = tmp_path / "engine.db"
    observed = []

    def guard(connection, expected_path):
        observed.append((
            _connection_path(connection),
            connection.execute("PRAGMA journal_mode").fetchone()[0],
            Path(expected_path).resolve(),
        ))

    engine = _create_sync_engine(
        str(engine_path),
        connection_guard=guard,
    )
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    finally:
        engine.dispose()

    assert observed == [(engine_path.resolve(), "delete", engine_path.resolve())]

    missing_parent = tmp_path / "missing" / "signatures.db"
    with pytest.raises(FileNotFoundError, match="parent"):
        signature_store.record_signature(
            1,
            "scene",
            "sig",
            database_path=str(missing_parent),
            connection_guard=guard,
        )
    assert not missing_parent.exists()


@pytest.mark.parametrize(
    "explicit_dependencies",
    [
        {"scene_tag_session_factory": object()},
        {"scene_signature_database": "scratch-signatures.db"},
        {"connection_guard": object()},
        {
            "scene_tag_session_factory": object(),
            "connection_guard": object(),
        },
        {
            "scene_signature_database": "scratch-signatures.db",
            "connection_guard": object(),
        },
    ],
)
def test_remote_scene_persistence_rejects_every_partial_explicit_binding(
    monkeypatch,
    explicit_dependencies,
):
    from services import converge_run

    opened = []
    monkeypatch.setattr(
        converge_run,
        "_replace_scene_tags_batch",
        lambda *_args, **_kwargs: opened.append("tags") or [],
    )

    with pytest.raises(ValueError, match="requires tag session, signature path"):
        converge_run._persist_remote_scene_batch(
            [],
            "scene-sig",
            **explicit_dependencies,
        )

    assert opened == []


def test_canonical_remote_scene_writes_only_explicit_tag_and_signature_stores(
    tmp_path, monkeypatch,
):
    import config
    from models import database
    from models.database import _create_sync_engine, initialize_tag_store
    from services import converge_run, gpu_remote_inference, signature_store, signatures

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    tag_path = scratch / "scene-tags.db"
    signature_path = scratch / "scene-signatures.db"
    initialize_tag_store("scene", str(tag_path))
    engine = _create_sync_engine(str(tag_path))
    factory = sessionmaker(bind=engine)

    poison = tmp_path / "global-must-not-open.db"
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(poison))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(tmp_path / "thumb_sig.db"),
        "tags_wd": str(tmp_path / "tag_sig.db"),
        "tags_ram": str(tmp_path / "tag_sig.db"),
        "scene": str(tmp_path / "tag_sig.db"),
        "face": str(tmp_path / "face_sig.db"),
        "search": str(tmp_path / "search_sig.db"),
        "color": str(tmp_path / "color_sig.db"),
    })

    monkeypatch.setattr(
        database,
        "get_tag_session",
        lambda *_args, **_kwargs: pytest.fail("global tag session was used"),
    )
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
            (f"scene-{index:02d}", 1.0 - index / 100.0)
            for index in range(25)
        ],
    )
    monkeypatch.setattr(
        converge_run,
        "_load_scene_payload",
        lambda file_id, _metadata: f"payload-{file_id}".encode("ascii"),
    )
    monkeypatch.setattr(converge_run, "_scene_batch_size", lambda _value: 2)
    monkeypatch.setattr(converge_run, "_remote_infer_queue_depth", lambda _dims: 1)
    monkeypatch.setattr(signatures, "scene_signature", lambda: "scene-sig")

    expected_paths = {tag_path.resolve(), signature_path.resolve()}

    def guard(connection, _declared_path):
        assert _connection_path(connection) in expected_paths

    state = {
        "running": True,
        "done": 0,
        "success": 0,
        "errors": 0,
    }
    execution_recorder = _ExecutionRecorder()
    try:
        converge_run._run_scene_dimension(
            (1, 2),
            {1: ("unused-1",), 2: ("unused-2",)},
            state,
            batch_size=2,
            scene_tag_session_factory=factory,
            scene_signature_database=str(signature_path),
            connection_guard=guard,
            scene_execution_recorder=execution_recorder,
        )
    finally:
        engine.dispose()

    assert state["success"] == 2
    assert state["errors"] == 0
    assert len(execution_recorder.batches) == 1
    with sqlite3.connect(tag_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM file_tags").fetchone() == (50,)
        assert connection.execute(
            "SELECT MIN(rank),MAX(rank),COUNT(DISTINCT file_id) FROM file_tags"
        ).fetchone() == (1, 25, 2)
    with sqlite3.connect(signature_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM artifact_sig WHERE dimension='scene'"
        ).fetchone() == (2,)
    assert not poison.exists()
    harness_source = inspect.getsource(
        __import__(
            "scripts.scene_pipeline_performance",
            fromlist=["run_scene_scratch_harness"],
        ).run_scene_scratch_harness
    )
    assert "sqlite3" not in harness_source
    assert "config" not in harness_source
    assert "environ" not in harness_source


def test_canonical_scratch_harness_persists_and_drains_equivalent_aggregate(
    tmp_path, monkeypatch,
):
    from scripts.scene_pipeline_scratch import (
        open_scene_scratch_runtime,
        run_scene_scratch_harness,
    )
    from services import converge_run, gpu_remote_inference, signatures

    sources, signature, aggregate, _runtime = _seed_bundle(tmp_path)
    authorization = _scratch_authorization(
        tmp_path,
        sources,
        signature,
        aggregate,
        run_id="canonical",
        seed_file_ids=(1, 2, 3),
    )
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
            (f"scene-{index:02d}", 1.0 - index / 100.0)
            for index in range(25)
        ],
    )
    monkeypatch.setattr(
        converge_run,
        "_load_scene_payload",
        lambda file_id, _metadata: f"payload-{file_id}".encode("ascii"),
    )
    monkeypatch.setattr(converge_run, "_scene_batch_size", lambda _value: 2)
    monkeypatch.setattr(converge_run, "_remote_infer_queue_depth", lambda _dims: 1)
    monkeypatch.setattr(signatures, "scene_signature", lambda: "scene-sig")
    state = {"running": True, "done": 0, "success": 0, "errors": 0}

    with open_scene_scratch_runtime(
        scratch_authorization=authorization,
    ) as runtime:
        result = run_scene_scratch_harness(
            declared_file_ids=(1, 2, 3),
            consume_items=3,
            universe={1: ("unused-1",), 2: ("unused-2",), 3: ("unused-3",)},
            state=state,
            scratch_runtime=runtime,
            batch_size=2,
            execution_contract={
                "repository_head": "1" * 40,
                "artifact_digest": "2" * 64,
                "config_sha256": "3" * 64,
                "config_digest": "4" * 64,
                "worker_model_digest": "5" * 64,
                "effective_resources": {
                    "source_read_workers": 1,
                    "source_prefetch_files": 1,
                    "source_prefetch_mb": 1,
                    "remote_queue_depth": 1,
                    "scene_batch_size": 1,
                    "worker_max_concurrent": 1,
                },
            },
            phase_item_counts={
                "warmup": 1,
                "measurement": 1,
                "drain": 1,
            },
        )
        assert result["consumed_file_ids"] == (1, 2, 3)

    assert state["success"] == 3
    assert state["errors"] == 0
    assert runtime.final_snapshot["pending_generations"] == 0
    assert runtime.aggregate_audit["status"] == "equivalent"
    for database in (
        runtime.scene_tag_database,
        runtime.scene_signature_database,
        runtime.aggregate_database,
    ):
        assert not Path(str(database) + "-wal").exists()
        assert not Path(str(database) + "-shm").exists()
    with sqlite3.connect(runtime.scene_tag_database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM file_tags").fetchone() == (75,)
    with sqlite3.connect(runtime.scene_signature_database) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM artifact_sig WHERE dimension='scene'"
        ).fetchone() == (3,)
    with sqlite3.connect(runtime.aggregate_database) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM aggregate_file_tags "
            "WHERE store_source='scene'"
        ).fetchone() == (75,)


def test_canonical_local_scene_uses_explicit_scratch_persistence(
    tmp_path, monkeypatch,
):
    import config
    from models import database
    from models.database import _create_sync_engine, initialize_tag_store
    from services import converge_run, gpu_remote_inference, signatures

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    tag_path = scratch / "local-scene-tags.db"
    signature_path = scratch / "local-scene-signatures.db"
    initialize_tag_store("scene", str(tag_path))
    expected_paths = {tag_path.resolve(), signature_path.resolve()}

    def guard(connection, _declared_path):
        assert _connection_path(connection) in expected_paths

    engine = _create_sync_engine(str(tag_path), connection_guard=guard)
    factory = sessionmaker(bind=engine)
    poison = tmp_path / "global-must-not-open.db"
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(poison))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(tmp_path / "thumb_sig.db"),
        "tags_wd": str(tmp_path / "tag_sig.db"),
        "tags_ram": str(tmp_path / "tag_sig.db"),
        "scene": str(tmp_path / "tag_sig.db"),
        "face": str(tmp_path / "face_sig.db"),
        "search": str(tmp_path / "search_sig.db"),
        "color": str(tmp_path / "color_sig.db"),
    })

    monkeypatch.setattr(
        database,
        "get_tag_session",
        lambda *_args, **_kwargs: pytest.fail("global tag session was used"),
    )
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: False)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda _path: True)
    monkeypatch.setattr(
        converge_run,
        "_input_path_for_dimension",
        lambda *_args: ("numeric-only-placeholder", None),
    )
    monkeypatch.setattr(
        converge_run,
        "_scene_topk",
        lambda *_args: [
            (f"local-{index:02d}", 1.0 - index / 100.0)
            for index in range(25)
        ],
    )
    monkeypatch.setattr(signatures, "scene_signature", lambda: "local-sig")
    state = {"running": True, "done": 0, "success": 0, "errors": 0}
    execution_recorder = _ExecutionRecorder()
    try:
        converge_run._run_scene_dimension(
            (7,),
            {7: ("numeric-only-placeholder",)},
            state,
            scene_tag_session_factory=factory,
            scene_signature_database=str(signature_path),
            connection_guard=guard,
            scene_execution_recorder=execution_recorder,
        )
    finally:
        engine.dispose()

    assert state["running"] is True
    assert state["done"] == 1
    assert state["success"] == 1
    assert state["errors"] == 0
    assert state["current_dimension"] == "scene"
    with sqlite3.connect(tag_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM file_tags").fetchone() == (25,)
    with sqlite3.connect(signature_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM artifact_sig WHERE dimension='scene'"
        ).fetchone() == (1,)
    assert not poison.exists()


def test_explicit_aggregate_service_uses_exact_four_sources_and_private_lease(
    tmp_path,
):
    from services.tag_aggregate_sync import TagAggregateSyncService

    sources, _signature, _aggregate, runtime = _seed_bundle(tmp_path)
    lease_root = tmp_path / "lease"
    lease_root.mkdir()
    opened = set()

    def guard(connection, _declared_path):
        opened.add(_connection_path(connection))

    service = TagAggregateSyncService(
        "scratch-test",
        poll_seconds=0.01,
        runtime=runtime,
        source_paths={source: str(path) for source, path in sources.items()},
        lease_root=str(lease_root),
        connection_guard=guard,
    ).start()
    assert service.enabled is True
    assert service.owns_lease is True
    assert service.stop(drain=True) is None
    snapshot = service.snapshot()
    assert snapshot["pending_generations"] == 0
    assert set(snapshot["sources"]) == set(SOURCES)
    assert Path(runtime.aggregate_path).resolve() in opened
    assert {path.resolve() for path in sources.values()} <= opened
    assert (lease_root / ".tag_aggregate_writer.lock").exists()

    for invalid in (
        {source: str(path) for source, path in sources.items() if source != "user"},
        {**{source: str(path) for source, path in sources.items()}, "extra": "x"},
    ):
        with pytest.raises(ValueError, match="exactly"):
            TagAggregateSyncService(
                "scratch-test",
                runtime=runtime,
                source_paths=invalid,
                lease_root=str(lease_root),
                connection_guard=guard,
            )


def test_open_scratch_runtime_online_backs_up_three_ledgers_and_preserves_seeds(
    tmp_path,
    monkeypatch,
):
    from scripts.scene_pipeline_scratch import (
        load_scene_scratch_receipt,
        open_scene_scratch_runtime,
    )

    sources, signature, aggregate, _runtime = _seed_bundle(tmp_path)
    seed_paths = [*sources.values(), signature, aggregate]
    before = {str(path): _sha256(path) for path in seed_paths}
    authorization = _scratch_authorization(
        tmp_path,
        sources,
        signature,
        aggregate,
        run_id="baseline-1",
    )
    _configure_canonical_scene(monkeypatch)

    with open_scene_scratch_runtime(
        scratch_authorization=authorization,
    ) as runtime:
        assert Path(runtime.run_root).is_dir()
        assert Path(runtime.scene_tag_database).is_file()
        assert Path(runtime.scene_signature_database).is_file()
        assert Path(runtime.aggregate_database).is_file()
        assert runtime.source_paths["scene"] == runtime.scene_tag_database
        assert runtime.source_paths["wd"] == str(sources["wd"].resolve())
        assert runtime.aggregate_service.enabled is True
        _run_canonical_scene(runtime)

    assert {str(path): _sha256(path) for path in seed_paths} == before
    assert runtime.final_snapshot["pending_generations"] == 0
    assert runtime.aggregate_audit["status"] == "equivalent"
    assert set(runtime.backup_evidence) == {
        "scene_tag_database",
        "scene_signature_database",
        "aggregate_database",
    }
    receipt = load_scene_scratch_receipt(Path(runtime.receipt_path))
    assert receipt.measurement_run_id == "baseline-1"
    assert receipt.run_root == Path(runtime.run_root)
    assert receipt.scene_tag_database == Path(runtime.scene_tag_database)
    assert receipt.scene_signature_database == Path(
        runtime.scene_signature_database
    )
    assert receipt.aggregate_database == Path(runtime.aggregate_database)
    assert receipt.seed_scene_database == sources["scene"].resolve()
    assert receipt.seed_signature_database == signature.resolve()
    assert receipt.seed_aggregate_database == aggregate.resolve()
    assert all(
        Path(path).stat().st_nlink == 1
        for path in (
            runtime.scene_tag_database,
            runtime.scene_signature_database,
            runtime.aggregate_database,
            runtime.receipt_path,
        )
    )


def test_scratch_runtime_rejects_existing_destination_and_seed_hardlink_collision(
    tmp_path,
):
    from scripts.scene_pipeline_scratch import open_scene_scratch_runtime
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization,
    )

    sources, signature, aggregate, _runtime = _seed_bundle(tmp_path)
    existing_authorization = _scratch_authorization(
        tmp_path,
        sources,
        signature,
        aggregate,
        run_id="existing",
    )
    load_scene_scratch_authorization(
        existing_authorization
    ).run_root.mkdir()
    with pytest.raises(FileExistsError, match="run"):
        with open_scene_scratch_runtime(
            scratch_authorization=existing_authorization,
        ):
            pass

    collision = tmp_path / "seed" / "signature-hardlink.db"
    try:
        os.link(sources["scene"], collision)
    except OSError as exc:
        pytest.skip(f"hard links unavailable: {exc}")
    hardlink_authorization = _scratch_authorization(
        tmp_path,
        sources,
        collision,
        aggregate,
        run_id="hardlink",
    )
    with pytest.raises(ValueError, match="identity"):
        with open_scene_scratch_runtime(
            scratch_authorization=hardlink_authorization,
        ):
            pass


def test_scratch_runtime_rejects_nonempty_seed_wal_before_backup(tmp_path):
    from scripts.scene_pipeline_scratch import open_scene_scratch_runtime

    sources, signature, aggregate, _runtime = _seed_bundle(tmp_path)
    writer = sqlite3.connect(sources["scene"])
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("INSERT INTO tags(name) VALUES ('wal-only')")
        writer.commit()
        wal = Path(str(sources["scene"]) + "-wal")
        assert wal.stat().st_size > 0
        authorization = _scratch_authorization(
            tmp_path,
            sources,
            signature,
            aggregate,
            run_id="nonempty-wal",
        )
        with pytest.raises(RuntimeError, match="nonempty WAL"):
            with open_scene_scratch_runtime(
                scratch_authorization=authorization,
            ):
                pass
        from scripts.scene_scratch_authorization import (
            load_scene_scratch_authorization,
        )

        assert not load_scene_scratch_authorization(
            authorization
        ).run_root.exists()
    finally:
        writer.close()


def test_scratch_layout_rejects_reparse_root_and_normalizes_extended_alias(
    tmp_path,
):
    from scripts.scene_pipeline_scratch import resolve_scene_scratch_layout

    scratch_root = tmp_path / ".codex-runtime" / "campaign" / "scratch"
    scratch_root.mkdir(parents=True)
    link = tmp_path / ".codex-runtime" / "linked" / "scratch"
    link.parent.mkdir()
    try:
        link.symlink_to(scratch_root, target_is_directory=True)
    except OSError as exc:
        link = None
        reparse_error = exc
    if link is not None:
        with pytest.raises(ValueError, match="symlink|junction"):
            resolve_scene_scratch_layout(link, "linked")
    elif os.name != "nt":
        pytest.fail(f"symlink creation unexpectedly failed: {reparse_error}")

    if os.name == "nt":
        extended = "\\\\?\\" + str(scratch_root)
        layout = resolve_scene_scratch_layout(extended, "extended")
        assert Path(layout["run_root"]) == scratch_root / "extended"


def test_explicit_aggregate_fatal_and_final_divergence_fail_closed(
    tmp_path,
    monkeypatch,
):
    from scripts.scene_pipeline_scratch import open_scene_scratch_runtime
    from services.tag_aggregate_sync import TagAggregateSyncService

    sources, signature, aggregate, runtime_state = _seed_bundle(tmp_path)
    connection = sqlite3.connect(sources["scene"])
    try:
        connection.execute(
            "UPDATE tag_store_meta SET generation=1 WHERE id=1"
        )
        connection.commit()
    finally:
        connection.close()
    lease_root = tmp_path / "fatal-lease"
    lease_root.mkdir()

    def guard(connection, _declared_path):
        assert _connection_path(connection).is_file()

    with pytest.raises(
        RuntimeError,
        match="pending change timestamp missing: scene",
    ):
        TagAggregateSyncService(
            "fatal-test",
            runtime=runtime_state,
            source_paths={
                source: str(path) for source, path in sources.items()
            },
            lease_root=str(lease_root),
            connection_guard=guard,
            immutable_sources={"wd", "ram", "user"},
        ).start()

    second = tmp_path / "second"
    second.mkdir()
    sources, signature, aggregate, _runtime = _seed_bundle(second)
    authorization = _scratch_authorization(
        second,
        sources,
        signature,
        aggregate,
        run_id="divergent",
    )
    _configure_canonical_scene(monkeypatch)
    with pytest.raises(RuntimeError, match="equivalence mismatch"):
        with open_scene_scratch_runtime(
            scratch_authorization=authorization,
        ) as scratch:
            _run_canonical_scene(scratch)
            connection = sqlite3.connect(scratch.aggregate_database)
            try:
                connection.execute(
                    "INSERT INTO aggregate_tags"
                    "(store_source,source_tag_id,name,created_time) "
                    "VALUES('scene',99,'phantom','2026-01-01 00:00:00')"
                )
                connection.commit()
            finally:
                connection.close()


def test_scratch_connection_guard_rejects_post_preflight_hardlink_replacement(
    tmp_path,
):
    from scripts.scene_pipeline_scratch import open_scene_scratch_runtime

    sources, signature, aggregate, _runtime = _seed_bundle(tmp_path)
    authorization = _scratch_authorization(
        tmp_path,
        sources,
        signature,
        aggregate,
        run_id="toctou",
    )

    with pytest.raises(RuntimeError, match="identity"):
        with open_scene_scratch_runtime(
            scratch_authorization=authorization,
        ) as runtime:
            replacement = Path(runtime.run_root) / "replacement.db"
            os.link(sources["scene"], replacement)
            os.replace(replacement, runtime.scene_signature_database)
            connection = sqlite3.connect(runtime.scene_signature_database)
            try:
                runtime.connection_guard(
                    connection,
                    runtime.scene_signature_database,
                )
            finally:
                connection.close()


def test_scratch_receipt_revalidates_declared_protected_identity(
    tmp_path,
    monkeypatch,
):
    from scripts.scene_pipeline_scratch import (
        load_scene_scratch_receipt,
        open_scene_scratch_runtime,
    )

    sources, signature, aggregate, _runtime = _seed_bundle(tmp_path)
    protected = tmp_path / "protected.bin"
    protected.write_bytes(b"protected-a")
    authorization = _scratch_authorization(
        tmp_path,
        sources,
        signature,
        aggregate,
        run_id="protected-identity",
        protected_paths=(protected,),
    )
    _configure_canonical_scene(monkeypatch)
    with open_scene_scratch_runtime(
        scratch_authorization=authorization,
    ) as runtime:
        _run_canonical_scene(runtime)
    load_scene_scratch_receipt(Path(runtime.receipt_path))

    replacement = tmp_path / "protected-replacement.bin"
    replacement.write_bytes(b"protected-b")
    os.replace(replacement, protected)
    with pytest.raises(
        (RuntimeError, ValueError),
        match="protected.*identity",
    ):
        load_scene_scratch_receipt(Path(runtime.receipt_path))


@pytest.mark.parametrize("failure_stage", ("start", "snapshot", "runtime"))
def test_scratch_runtime_acquisition_always_stops_service_then_disposes_engine(
    tmp_path,
    monkeypatch,
    failure_stage,
):
    from scripts import scene_pipeline_scratch

    sources, signature, aggregate, _runtime = _seed_bundle(tmp_path)
    authorization = _scratch_authorization(
        tmp_path,
        sources,
        signature,
        aggregate,
        run_id=f"cleanup-{failure_stage}",
    )
    events = []

    class Engine:
        def dispose(self):
            events.append("dispose")

    class Service:
        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            events.append("start")
            if failure_stage == "start":
                raise RuntimeError("injected start failure")
            return self

        def snapshot(self, **_kwargs):
            events.append("snapshot")
            if failure_stage == "snapshot":
                raise RuntimeError("injected snapshot failure")
            return {"pending_generations": 0}

        def stop(self, *, drain):
            assert drain is True
            events.append("stop")
            return None

    monkeypatch.setattr(
        scene_pipeline_scratch,
        "_create_sync_engine",
        lambda *_args, **_kwargs: Engine(),
    )
    monkeypatch.setattr(
        scene_pipeline_scratch,
        "TagAggregateSyncService",
        Service,
    )
    if failure_stage == "runtime":
        def fail_runtime(**_kwargs):
            events.append("runtime")
            raise RuntimeError("injected runtime failure")

        monkeypatch.setattr(
            scene_pipeline_scratch,
            "SceneScratchRuntime",
            fail_runtime,
        )
    with pytest.raises(RuntimeError, match=f"injected {failure_stage} failure"):
        with scene_pipeline_scratch.open_scene_scratch_runtime(
            scratch_authorization=authorization,
        ):
            pytest.fail("pre-yield acquisition failure unexpectedly yielded")
    assert events[-2:] == ["stop", "dispose"]
