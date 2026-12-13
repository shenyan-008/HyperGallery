# PURPOSE: Verify canonical Scene execution receipts and held signature-image validation.
# WHEN: Change explicit Scene persistence, execution receipts, or independent receipt loading.
# MAINTAIN: Use only tiny numeric temporary databases and held JSON/SQLite evidence.
# DO NOT: Open profile data, media, network, Workers, P100, or governance files.
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import pytest


def _state():
    return {
        "running": True,
        "done": 0,
        "success": 0,
        "errors": 0,
        "current_dimension": "",
        "status_text": "",
        "fatal_error": None,
    }


def _universe(count):
    return {
        file_id: (
            f"X:/test/{file_id}.jpg",
            f"folder/{file_id}.jpg",
            ".jpg",
            "image",
        )
        for file_id in range(1, count + 1)
    }


def _scene_result(file_id):
    return {
        "scene": {
            "scenes": [
                {
                    "name": f"scene-{file_id}-{index}",
                    "score": 1.0 - index / 100.0,
                }
                for index in range(25)
            ]
        }
    }


def _scene_pairs():
    return [
        (f"scene-{index}", 1.0 - index / 100.0)
        for index in range(25)
    ]


def _configure_remote(monkeypatch, converge_run):
    from services import gpu_remote_inference

    monkeypatch.setenv("AISMART_SOURCE_READ_WORKERS", "2")
    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "worker-api")
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)
    monkeypatch.setattr(
        converge_run,
        "_remote_infer_queue_depth",
        lambda _workloads: 4,
    )
    monkeypatch.setattr(
        converge_run,
        "_load_scene_payload",
        lambda file_id, _meta: str(file_id).encode("ascii"),
    )
    return gpu_remote_inference


def _execution_binding_digests():
    return {
        "authorization_digest": "a" * 64,
        "campaign_digest": "b" * 64,
        "execution_binding_digest": "c" * 64,
    }


def _execution_contract():
    return {
        "repository_head": "1" * 40,
        "artifact_digest": "2" * 64,
        "config_sha256": "3" * 64,
        "config_digest": "4" * 64,
        "worker_model_digest": "5" * 64,
        "effective_resources": {
            "source_read_workers": 1,
            "source_prefetch_files": 2,
            "source_prefetch_mb": 3,
            "remote_queue_depth": 4,
            "scene_batch_size": 5,
            "worker_max_concurrent": 6,
        },
    }


def _record_execution_phases(
    scratch,
    committed_prefix,
    phase_counts,
    execution_contract,
    *,
    armed_file_ids=None,
):
    from scripts.scene_execution_receipt import scene_change_payload_digest
    from services.tag_store import record_tag_store_change

    recorder = scratch.scene_execution_recorder
    recorder.arm(
        committed_prefix if armed_file_ids is None else armed_file_ids,
        execution_contract=execution_contract,
    )
    signature_path = Path(scratch.scene_signature_database)
    signature_details = signature_path.stat()
    session = scratch.scene_tag_session_factory()
    try:
        phase_offset = 0
        for phase, phase_count in phase_counts.items():
            recorder.begin_phase(phase)
            phase_ids = committed_prefix[
                phase_offset:phase_offset + phase_count
            ]
            for offset in range(0, len(phase_ids), 150):
                batch = phase_ids[offset:offset + 150]
                generation = record_tag_store_change(
                    session,
                    source="scene",
                    kind="replace_files",
                    file_ids=batch,
                    tag_ids=tuple(range(1, 26)),
                )
                session.commit()
                recorder.record_committed_batch(
                    file_ids=batch,
                    row_count=25 * len(batch),
                    signature="scene-current-signature",
                    generation=generation,
                    change_payload_digest=scene_change_payload_digest(batch),
                    signature_checkpoint={
                        "database_path": str(signature_path.resolve()),
                        "device": int(signature_details.st_dev),
                        "inode": int(signature_details.st_ino),
                        "updated_at": 1.0,
                    },
                )
            phase_offset += phase_count
    finally:
        session.close()


def _create_signature_database(path, rows):
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "CREATE TABLE artifact_sig ("
            "file_id INTEGER NOT NULL,dimension TEXT NOT NULL,"
            "signature TEXT NOT NULL,updated_at REAL NOT NULL,"
            "PRIMARY KEY(file_id,dimension))"
        )
        connection.executemany(
            "INSERT INTO artifact_sig"
            "(file_id,dimension,signature,updated_at) VALUES(?,?,?,?)",
            [
                (file_id, "scene", signature, timestamp)
                for file_id, signature, timestamp in rows
            ],
        )
        connection.commit()
    finally:
        connection.close()


def _signature_checkpoint(path, *, updated_at):
    details = path.stat()
    return {
        "database_path": str(path.resolve()),
        "device": int(details.st_dev),
        "inode": int(details.st_ino),
        "updated_at": float(updated_at),
    }


def _aggregate_fence(*, start_generation, end_generation):
    from scripts.scene_execution_receipt import SceneAggregateFence

    initial = {
        "wd": 3,
        "ram": 4,
        "scene": start_generation,
        "user": 5,
    }
    final = {**initial, "scene": end_generation}
    return SceneAggregateFence.from_value({
        stage: {
            source: {
                "source_generation": generation,
                "applied_generation": generation,
                "pending_generations": 0,
            }
            for source, generation in values.items()
        }
        for stage, values in (("initial", initial), ("final", final))
    })


def _scene_change_digest(file_ids):
    from scripts.scene_execution_receipt import scene_change_payload_digest

    return scene_change_payload_digest(tuple(file_ids))


def _load_receipt(image, signature_audit_set, batch_labels, **overrides):
    from scripts.scene_execution_receipt import load_scene_execution_receipt

    digests = _execution_binding_digests()
    digests.update(overrides)
    return load_scene_execution_receipt(
        image,
        arm_label="execution-arm",
        seal_label="execution-seal",
        batch_labels=batch_labels,
        signature_audit_set=signature_audit_set,
        signature_label="signatures",
        expected_authorization_digest=digests["authorization_digest"],
        expected_campaign_digest=digests["campaign_digest"],
        expected_execution_binding_digest=digests[
            "execution_binding_digest"
        ],
    )


def test_execution_receipt_uses_held_json_and_signature_image_across_path_swap(
    tmp_path,
    monkeypatch,
):
    from scripts import scene_execution_receipt
    from scripts.scene_execution_receipt import SceneExecutionRecorder
    from scripts.sqlite_audit_image import acquire_sqlite_audit_set
    from scripts.stable_evidence_image import acquire_stable_evidence_image

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    signature_path = tmp_path / "signatures.db"
    replacement = tmp_path / "replacement.db"
    _create_signature_database(
        signature_path,
        [
            (7, "scene-signature", 101.0),
            (8, "scene-signature", 100.0),
        ],
    )
    _create_signature_database(
        replacement,
        [
            (7, "wrong-path-signature", 999.0),
            (8, "wrong-path-signature", 999.0),
        ],
    )
    first_checkpoint = _signature_checkpoint(
        signature_path,
        updated_at=100.0,
    )
    second_checkpoint = {
        **first_checkpoint,
        "updated_at": 100.0,
    }
    final_checkpoint = {
        **first_checkpoint,
        "updated_at": 101.0,
    }
    recorder = SceneExecutionRecorder(
        evidence_directory=evidence,
        **_execution_binding_digests(),
    )
    recorder.arm((7, 8, 7), execution_contract=_execution_contract())
    recorder.begin_phase("warmup")
    with pytest.raises(ValueError, match="change payload"):
        recorder.record_committed_batch(
            file_ids=(7, 8),
            row_count=50,
            signature="scene-signature",
            generation=11,
            change_payload_digest="d" * 64,
            signature_checkpoint=first_checkpoint,
        )
    first = recorder.record_committed_batch(
        file_ids=(7,),
        row_count=25,
        signature="scene-signature",
        generation=11,
        change_payload_digest=_scene_change_digest((7,)),
        signature_checkpoint=first_checkpoint,
    )
    recorder.begin_phase("measurement")
    second = recorder.record_committed_batch(
        file_ids=(8,),
        row_count=25,
        signature="scene-signature",
        generation=12,
        change_payload_digest=_scene_change_digest((8,)),
        signature_checkpoint=second_checkpoint,
    )
    recorder.begin_phase("drain")
    third = recorder.record_committed_batch(
        file_ids=(7,),
        row_count=25,
        signature="scene-signature",
        generation=13,
        change_payload_digest=_scene_change_digest((7,)),
        signature_checkpoint=final_checkpoint,
    )
    seal = recorder.seal(
        aggregate_fence=_aggregate_fence(
            start_generation=10,
            end_generation=13,
        )
    )
    batch_paths = sorted(evidence.glob("scene-execution-batch-*.json"))
    held_files = {
        "execution-arm": evidence / "scene-execution-arm.json",
        "execution-seal": evidence / "scene-execution-seal.json",
        "execution-batch-1": batch_paths[0],
        "execution-batch-2": batch_paths[1],
        "execution-batch-3": batch_paths[2],
    }
    batch_labels = (
        "execution-batch-1",
        "execution-batch-2",
        "execution-batch-3",
    )

    with acquire_sqlite_audit_set(
        {"signatures": signature_path}
    ) as signature_audit_set:
        with acquire_stable_evidence_image(evidence, held_files) as image:
            monkeypatch.setattr(
                scene_execution_receipt,
                "_load_canonical_document",
                lambda *_args, **_kwargs: pytest.fail(
                    "execution loader reopened JSON evidence by path"
                ),
            )
            if os.name == "nt":
                with pytest.raises(OSError):
                    os.replace(replacement, signature_path)
                verified = _load_receipt(
                    image,
                    signature_audit_set,
                    batch_labels,
                )
            else:
                parked = tmp_path / "held-original.db"
                os.replace(signature_path, parked)
                os.replace(replacement, signature_path)
                try:
                    verified = _load_receipt(
                        image,
                        signature_audit_set,
                        batch_labels,
                    )
                finally:
                    os.replace(signature_path, replacement)
                    os.replace(parked, signature_path)
            with pytest.raises(ValueError, match="authorization"):
                _load_receipt(
                    image,
                    signature_audit_set,
                    batch_labels,
                    authorization_digest="f" * 64,
                )

    documents = [json.loads(path.read_bytes()) for path in batch_paths]
    assert documents == [first, second, third]
    assert first["prev_digest"] is None
    assert second["prev_digest"] == first["batch_digest"]
    assert third["prev_digest"] == second["batch_digest"]
    expected_ids_digest = hashlib.sha256(
        json.dumps(
            [7],
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    assert first["file_ids_digest"] == expected_ids_digest
    assert first["row_count"] == 25
    assert first["signature_checkpoint"] == first_checkpoint
    assert second["signature_checkpoint"] == second_checkpoint
    assert seal["committed_file_ids"] == [7, 8, 7]
    assert seal["last_batch_digest"] == third["batch_digest"]
    assert seal["phase_file_ids"] == {
        "warmup": [7],
        "measurement": [8],
        "drain": [7],
    }
    assert verified.committed_file_ids == (7, 8, 7)
    assert verified.measurement_file_ids == (8,)
    assert verified.signature_database == signature_path.resolve()
    assert verified.batch_paths == tuple(batch_paths)
    for path in [*batch_paths, evidence / "scene-execution-seal.json"]:
        document = json.loads(path.read_bytes())
        assert path.read_bytes() == (
            json.dumps(
                document,
                ensure_ascii=True,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
            + b"\n"
        )


def test_execution_receipt_seals_only_the_committed_authorized_prefix(
    tmp_path,
):
    from scripts.scene_execution_receipt import SceneExecutionRecorder
    from scripts.sqlite_audit_image import acquire_sqlite_audit_set
    from scripts.stable_evidence_image import acquire_stable_evidence_image

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    signature_path = tmp_path / "signatures.db"
    _create_signature_database(
        signature_path,
        [
            (1, "scene-signature", 100.0),
            (2, "scene-signature", 101.0),
        ],
    )
    checkpoint = _signature_checkpoint(signature_path, updated_at=101.0)
    recorder = SceneExecutionRecorder(
        evidence_directory=evidence,
        **_execution_binding_digests(),
    )
    recorder.arm((1, 2, 3, 4), execution_contract=_execution_contract())
    recorder.begin_phase("warmup")
    with pytest.raises(ValueError, match="armed expected prefix"):
        recorder.record_committed_batch(
            file_ids=(2,),
            row_count=25,
            signature="scene-signature",
            generation=1,
            change_payload_digest=_scene_change_digest((2,)),
            signature_checkpoint=checkpoint,
        )
    recorder.record_committed_batch(
        file_ids=(1,),
        row_count=25,
        signature="scene-signature",
        generation=1,
        change_payload_digest=_scene_change_digest((1,)),
        signature_checkpoint={**checkpoint, "updated_at": 100.0},
    )
    recorder.begin_phase("measurement")
    recorder.record_committed_batch(
        file_ids=(2,),
        row_count=25,
        signature="scene-signature",
        generation=2,
        change_payload_digest=_scene_change_digest((2,)),
        signature_checkpoint=checkpoint,
    )
    with pytest.raises(ValueError, match="drain"):
        recorder.seal(
            aggregate_fence=_aggregate_fence(
                start_generation=0,
                end_generation=2,
            )
        )
    boundary = recorder.begin_phase("drain")
    assert boundary["phase"] == "drain"
    assert boundary["phase_file_ids"] == {
        "warmup": (1,),
        "measurement": (2,),
        "drain": (),
    }
    seal = recorder.seal(
        aggregate_fence=_aggregate_fence(
            start_generation=0,
            end_generation=2,
        )
    )
    batch_paths = sorted(evidence.glob("scene-execution-batch-*.json"))
    held_files = {
        "execution-arm": evidence / "scene-execution-arm.json",
        "execution-seal": evidence / "scene-execution-seal.json",
        **{
            f"execution-batch-{index}": path
            for index, path in enumerate(batch_paths, start=1)
        },
    }
    with acquire_sqlite_audit_set(
        {"signatures": signature_path}
    ) as signature_audit_set:
        with acquire_stable_evidence_image(evidence, held_files) as image:
            verified = _load_receipt(
                image,
                signature_audit_set,
                ("execution-batch-1", "execution-batch-2"),
            )

    assert seal["committed_file_ids"] == [1, 2]
    assert seal["phase_file_ids"]["drain"] == []
    assert verified.committed_file_ids == (1, 2)
    assert verified.measurement_file_ids == (2,)


def test_execution_recorder_failed_seals_preserve_partial_evidence(tmp_path):
    from scripts.scene_execution_receipt import SceneExecutionRecorder

    signature_path = tmp_path / "signatures.db"
    _create_signature_database(
        signature_path,
        [(1, "scene-signature", 100.0)],
    )
    checkpoint = _signature_checkpoint(signature_path, updated_at=100.0)

    partial_directory = tmp_path / "partial"
    partial_directory.mkdir()
    partial = SceneExecutionRecorder(
        evidence_directory=partial_directory,
        **_execution_binding_digests(),
    )
    partial.arm((1, 2), execution_contract=_execution_contract())
    partial.begin_phase("warmup")
    partial.record_committed_batch(
        file_ids=(1,),
        row_count=25,
        signature="scene-signature",
        generation=1,
        change_payload_digest=_scene_change_digest((1,)),
        signature_checkpoint=checkpoint,
    )
    with pytest.raises(ValueError, match="warmup, measurement, and drain"):
        partial.seal(
            aggregate_fence=_aggregate_fence(
                start_generation=0,
                end_generation=1,
            )
        )
    assert (partial_directory / "scene-execution-batch-000001.json").is_file()
    assert not (partial_directory / "scene-execution-seal.json").exists()

    empty_directory = tmp_path / "empty"
    empty_directory.mkdir()
    empty = SceneExecutionRecorder(
        evidence_directory=empty_directory,
        **_execution_binding_digests(),
    )
    empty.arm((1,), execution_contract=_execution_contract())
    with pytest.raises(ValueError, match="at least one committed batch"):
        empty.seal(
            aggregate_fence=_aggregate_fence(
                start_generation=0,
                end_generation=0,
            )
        )

    fence_directory = tmp_path / "fence"
    fence_directory.mkdir()
    fence = SceneExecutionRecorder(
        evidence_directory=fence_directory,
        **_execution_binding_digests(),
    )
    fence.arm((1, 1, 1), execution_contract=_execution_contract())
    fence.begin_phase("warmup")
    fence.record_committed_batch(
        file_ids=(1,),
        row_count=25,
        signature="scene-signature",
        generation=1,
        change_payload_digest=_scene_change_digest((1,)),
        signature_checkpoint=checkpoint,
    )
    fence.begin_phase("measurement")
    fence.record_committed_batch(
        file_ids=(1,),
        row_count=25,
        signature="scene-signature",
        generation=2,
        change_payload_digest=_scene_change_digest((1,)),
        signature_checkpoint=checkpoint,
    )
    fence.begin_phase("drain")
    fence.record_committed_batch(
        file_ids=(1,),
        row_count=25,
        signature="scene-signature",
        generation=3,
        change_payload_digest=_scene_change_digest((1,)),
        signature_checkpoint=checkpoint,
    )
    with pytest.raises(ValueError, match="aggregate fence"):
        fence.seal(aggregate_fence={"before": 0, "after": 1})
    assert not (fence_directory / "scene-execution-seal.json").exists()


def test_execution_recorder_rejects_phase_gaps_reversal_and_stalled_clock(
    tmp_path,
    monkeypatch,
):
    from scripts import scene_execution_receipt
    from scripts.scene_execution_receipt import SceneExecutionRecorder

    signature_path = tmp_path / "signatures.db"
    _create_signature_database(
        signature_path,
        [(1, "scene-signature", 100.0)],
    )
    checkpoint = _signature_checkpoint(signature_path, updated_at=100.0)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    recorder = SceneExecutionRecorder(
        evidence_directory=evidence,
        **_execution_binding_digests(),
    )
    recorder.arm((1, 1, 1), execution_contract=_execution_contract())
    with pytest.raises(ValueError, match="warmup, measurement, drain"):
        recorder.begin_phase("measurement")
    monkeypatch.setattr(
        scene_execution_receipt.time,
        "monotonic",
        iter((1.0, 2.0, 2.0)).__next__,
    )
    recorder.begin_phase("warmup")
    recorder.record_committed_batch(
        file_ids=(1,),
        row_count=25,
        signature="scene-signature",
        generation=1,
        change_payload_digest=_scene_change_digest((1,)),
        signature_checkpoint=checkpoint,
    )
    with pytest.raises(ValueError, match="warmup, measurement, drain"):
        recorder.begin_phase("drain")
    recorder.begin_phase("measurement")
    recorder.record_committed_batch(
        file_ids=(1,),
        row_count=25,
        signature="scene-signature",
        generation=2,
        change_payload_digest=_scene_change_digest((1,)),
        signature_checkpoint=checkpoint,
    )
    with pytest.raises(ValueError, match="warmup, measurement, drain"):
        recorder.begin_phase("measurement")
    recorder.begin_phase("drain")
    with pytest.raises(RuntimeError, match="monotonic time did not advance"):
        recorder.record_committed_batch(
            file_ids=(1,),
            row_count=25,
            signature="scene-signature",
            generation=3,
            change_payload_digest=_scene_change_digest((1,)),
            signature_checkpoint=checkpoint,
        )


def test_signature_failure_after_tag_commit_writes_no_execution_batch(
    tmp_path,
    monkeypatch,
):
    from models.database import initialize_tag_store
    from scripts.scene_execution_receipt import SceneExecutionRecorder
    from services import converge_run, signature_store
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    tag_path = tmp_path / "scene.db"
    initialize_tag_store("scene", str(tag_path))
    engine = create_engine(f"sqlite:///{tag_path}")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    recorder = SceneExecutionRecorder(
        evidence_directory=evidence,
        **_execution_binding_digests(),
    )
    recorder.arm((1,), execution_contract=_execution_contract())
    recorder.begin_phase("warmup")

    def fail_signature(_rows, **_kwargs):
        raise RuntimeError("signature commit failed")

    monkeypatch.setattr(
        signature_store,
        "record_signatures_batch",
        fail_signature,
    )
    with pytest.raises(RuntimeError, match="signature commit failed"):
        converge_run._persist_remote_scene_batch(
            [(1, _scene_pairs())],
            "scene-signature",
            scene_tag_session_factory=sessionmaker(bind=engine),
            scene_signature_database=str(tmp_path / "signatures.db"),
            connection_guard=lambda _connection, _path: None,
            scene_execution_recorder=recorder,
        )
    with engine.connect() as connection:
        assert connection.execute(text(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        )).scalar_one() == 1
        assert connection.execute(text(
            "SELECT COUNT(*) FROM tag_store_changes"
        )).scalar_one() == 1
    assert not list(evidence.glob("scene-execution-batch-*.json"))
    engine.dispose()


def test_signature_checkpoint_uses_same_timestamp_as_execution_batch(tmp_path):
    from models.database import initialize_tag_store
    from services import converge_run
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    tag_path = tmp_path / "scene.db"
    initialize_tag_store("scene", str(tag_path))
    engine = create_engine(f"sqlite:///{tag_path}")
    signature_path = tmp_path / "signatures.db"
    calls = []

    class Recorder:
        def record_committed_batch(self, **kwargs):
            calls.append(kwargs)

    committed = converge_run._persist_remote_scene_batch(
        [(1, _scene_pairs())],
        "scene-signature",
        scene_tag_session_factory=sessionmaker(bind=engine),
        scene_signature_database=str(signature_path),
        connection_guard=lambda _connection, _path: None,
        scene_execution_recorder=Recorder(),
    )
    checkpoint = calls[0]["signature_checkpoint"]
    connection = sqlite3.connect(signature_path)
    try:
        stored = connection.execute(
            "SELECT signature,updated_at FROM artifact_sig "
            "WHERE file_id=1 AND dimension='scene'"
        ).fetchone()
    finally:
        connection.close()
    assert committed == [1]
    assert checkpoint["database_path"] == str(signature_path.resolve())
    assert checkpoint["updated_at"] > 0.0
    assert stored == ("scene-signature", checkpoint["updated_at"])
    engine.dispose()


def test_execution_recorder_is_required_only_with_explicit_persistence():
    from services import converge_run

    assert converge_run._validate_explicit_scene_persistence(
        None,
        None,
        None,
        None,
    ) is False
    with pytest.raises(ValueError, match="execution recorder"):
        converge_run._validate_explicit_scene_persistence(
            object(),
            "X:/scratch/signatures.db",
            lambda _connection, _path: None,
            None,
        )


def test_execution_recorder_failure_does_not_retry_http(monkeypatch):
    from services import converge_run

    gpu_remote_inference = _configure_remote(monkeypatch, converge_run)
    monkeypatch.setattr(
        converge_run,
        "_remote_infer_queue_depth",
        lambda _workloads: 1,
    )
    attempts = []

    def infer_batch(payloads, _workloads, **_kwargs):
        attempts.append(list(payloads))
        return [_scene_result(int(payload)) for payload in payloads]

    recorder = object()

    def fail_execution_receipt(_items, _signature, **kwargs):
        assert kwargs["scene_execution_recorder"] is recorder
        raise OSError("execution receipt write failed")

    monkeypatch.setattr(gpu_remote_inference, "infer_batch", infer_batch)
    monkeypatch.setattr(
        converge_run,
        "_persist_remote_scene_batch",
        fail_execution_receipt,
    )
    state = _state()
    converge_run._run_scene_dimension(
        [1, 2],
        _universe(2),
        state,
        batch_size=1,
        scene_tag_session_factory=object(),
        scene_signature_database="X:/scratch/signatures.db",
        connection_guard=lambda _connection, _path: None,
        scene_execution_recorder=recorder,
    )
    assert attempts == [[b"1"]]
    assert state["success"] == 0
    assert state["fatal_error"]["error_code"] == "scene_batch_commit_failed"


def test_execution_recorder_exposes_only_durable_batch_documents(tmp_path):
    from scripts.scene_execution_receipt import SceneExecutionRecorder

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    signature_path = tmp_path / "signatures.db"
    _create_signature_database(signature_path, [])
    recorder = SceneExecutionRecorder(
        evidence_directory=evidence,
        **_execution_binding_digests(),
    )
    recorder.arm((7,), execution_contract=_execution_contract())
    recorder.begin_phase("warmup")

    assert recorder.batch_snapshot() == ()
    committed = recorder.record_committed_batch(
        file_ids=(7,),
        row_count=25,
        signature="scene-signature",
        generation=1,
        change_payload_digest=_scene_change_digest((7,)),
        signature_checkpoint=_signature_checkpoint(
            signature_path,
            updated_at=1.0,
        ),
    )

    snapshot = recorder.batch_snapshot()
    assert len(snapshot) == 1
    assert snapshot[0] == committed
    assert (evidence / "scene-execution-batch-000001.json").is_file()
    snapshot[0]["file_ids"].append(99)
    assert recorder.batch_snapshot()[0]["file_ids"] == [7]


def test_execution_recorder_assigns_post_window_commits_to_drain(
    tmp_path,
    monkeypatch,
):
    from scripts import scene_execution_receipt as execution

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    signature_path = tmp_path / "signatures.db"
    _create_signature_database(signature_path, [])
    recorder = execution.SceneExecutionRecorder(
        evidence_directory=evidence,
        **_execution_binding_digests(),
    )
    recorder.arm((1, 2, 3), execution_contract=_execution_contract())
    checkpoint = _signature_checkpoint(signature_path, updated_at=1.0)
    observed = iter((900.0, 1014.999, 1015.001))
    monkeypatch.setattr(execution.time, "monotonic", lambda: next(observed))

    recorder.begin_phase("warmup")
    recorder.record_committed_batch(
        file_ids=(1,), row_count=25, signature="scene-signature",
        generation=1, change_payload_digest=_scene_change_digest((1,)),
        signature_checkpoint=checkpoint,
    )
    recorder.set_measurement_end_monotonic(1015.0)
    recorder.begin_phase("measurement")
    recorder.record_committed_batch(
        file_ids=(2,), row_count=25, signature="scene-signature",
        generation=2, change_payload_digest=_scene_change_digest((2,)),
        signature_checkpoint=checkpoint,
    )
    recorder.record_committed_batch(
        file_ids=(3,), row_count=25, signature="scene-signature",
        generation=3, change_payload_digest=_scene_change_digest((3,)),
        signature_checkpoint=checkpoint,
    )

    assert [batch["phase"] for batch in recorder.batch_snapshot()] == [
        "warmup", "measurement", "drain",
    ]
    boundary = recorder.begin_phase("drain")
    assert boundary["phase_file_ids"] == {
        "warmup": (1,),
        "measurement": (2,),
        "drain": (3,),
    }
