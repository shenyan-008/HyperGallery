# PURPOSE: Focused tests for bounded-memory dual-P100 face clustering helpers.
# WHEN: Run after changing the remote worker, staging validation, or large-face delegation.
# MAINTAIN: Use synthetic vectors and temporary files only.
# DO NOT: Open photos, production databases, SSH connections, or real GPU jobs.
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def _worker_module():
    path = Path("scripts/face_cluster_p100_worker.py")
    spec = importlib.util.spec_from_file_location("face_cluster_p100_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_topk_matches_numpy_reference():
    if os.name == "nt":
        probe = subprocess.run(
            [sys.executable, "-c", "import torch"], capture_output=True, check=False
        )
        if probe.returncode != 0:
            pytest.skip("local PyTorch DLL runtime is unavailable; covered by the P100 smoke test")
    try:
        import torch
    except (ImportError, OSError):
        pytest.skip("local PyTorch runtime is unavailable; covered by the P100 smoke test")
    worker = _worker_module()
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    corpus = torch.from_numpy(vectors)
    scores, indices = worker.exact_topk(
        torch, corpus, 0, len(vectors), top_k=2, candidate_chunk=2
    )
    expected = np.argsort(-(vectors @ vectors.T), axis=1)[:, :3]
    assert np.array_equal(indices.numpy(), expected)
    assert np.allclose(
        scores.numpy(), np.take_along_axis(vectors @ vectors.T, expected, axis=1)
    )


def test_labels_from_pairs_keeps_groups_and_drops_singletons():
    worker = _worker_module()
    pairs = np.array([[0, 1], [1, 0], [2, 3]], dtype=np.int32)
    labels = worker.labels_from_pairs(5, [pairs], min_samples=2)

    assert labels[0] == labels[1] >= 0
    assert labels[2] == labels[3] >= 0
    assert labels[0] != labels[2]
    assert labels[4] == -1


def test_checkpoint_refuses_parameter_drift_and_preserves_matching_run(tmp_path):
    worker = _worker_module()
    payload = {
        "engine": "faiss_ivfflat",
        "input_hash": "sample",
        "face_count": 10,
        "top_k": 32,
        "threshold": 0.55,
        "min_samples": 2,
        "nlist": 4,
        "nprobe": 2,
    }
    worker._prepare_checkpoint(tmp_path, payload)
    worker._prepare_checkpoint(tmp_path, payload)
    changed = dict(payload, nprobe=3)
    with pytest.raises(RuntimeError, match="checkpoint"):
        worker._prepare_checkpoint(tmp_path, changed)


def test_cpu_small_worker_clusters_without_cuda_or_faiss(tmp_path):
    worker = _worker_module()
    vectors = np.array(
        [[1, 0], [0.99, 0.01], [0, 1], [0.01, 0.99], [-1, 0]],
        dtype=np.float32,
    )
    embeddings = tmp_path / "embeddings.npy"
    np.save(embeddings, vectors)
    args = worker.build_parser().parse_args([
        "--embeddings", str(embeddings),
        "--output-dir", str(tmp_path),
        "--engine", "cpu_small",
        "--gpu-ids", "",
        "--top-k", "2",
        "--threshold", "0.8",
        "--min-samples", "2",
        "--input-hash", "cpu-sample",
    ])

    assert worker.run(args) == 0
    labels = np.load(tmp_path / "labels.attempt1.npy")
    summary = json.loads((tmp_path / "summary.attempt1.json").read_text(encoding="utf-8"))
    assert labels[0] == labels[1] >= 0
    assert labels[2] == labels[3] >= 0
    assert labels[0] != labels[2]
    assert labels[4] == -1
    assert summary["engine"] == "cpu_small"


def test_validate_result_rejects_stale_hash(tmp_path):
    from services.face_cluster_p100 import _validate_result

    labels_path = tmp_path / "labels.npy"
    summary_path = tmp_path / "summary.json"
    np.save(labels_path, np.array([0, 0], dtype=np.int32))
    summary_path.write_text(
        '{"input_hash":"wrong","face_count":2,"group_count":1}',
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="hash mismatch"):
        _validate_result(
            tmp_path,
            {"input_hash": "expected", "count": 2},
            summary_path,
            labels_path,
        )


def test_export_real_sample_is_bounded_and_evenly_spaced(tmp_path):
    from services.face_cluster_p100 import _export_real_sample

    database = tmp_path / "faces.db"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE faces (id INTEGER PRIMARY KEY, embedding BLOB)")
    for face_id in range(1, 2001):
        vector = np.array([face_id, 1.0, 2.0, 3.0], dtype=np.float32)
        connection.execute(
            "INSERT INTO faces (id,embedding) VALUES (?,?)",
            (face_id, vector.tobytes()),
        )
    connection.commit()
    connection.close()
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    snapshot = _export_real_sample(database, run_dir, sample_size=1000)

    ids = np.load(run_dir / "face_ids.npy")
    embeddings = np.load(run_dir / "embeddings.npy")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert snapshot["count"] == 1000
    assert snapshot["source_count"] == 2000
    assert snapshot["dimension"] == 4
    assert snapshot["production_write"] is False
    assert len(np.unique(ids)) == 1000
    assert ids[0] == 1 and ids[-1] == 2000
    assert embeddings.shape == (1000, 4)
    assert manifest == snapshot


def test_remote_settings_require_explicit_open_source_configuration(monkeypatch):
    from services.face_cluster_p100 import _safe_remote_settings

    for name in (
        "AISMART_FACE_CLUSTER_SSH",
        "AISMART_FACE_CLUSTER_REMOTE_DIR",
        "AISMART_FACE_CLUSTER_CONDA",
        "AISMART_FACE_CLUSTER_CONDA_ENV",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="disabled"):
        _safe_remote_settings()


def test_local_python_requires_an_existing_executable(monkeypatch, tmp_path):
    from services.face_cluster_p100 import _safe_local_python

    monkeypatch.setenv("AISMART_FACE_CLUSTER_LOCAL_PYTHON", str(tmp_path / "missing.exe"))
    with pytest.raises(ValueError, match="Python executable"):
        _safe_local_python()


def test_auto_backend_is_local_and_prefers_available_gpu(monkeypatch, tmp_path):
    from services import face_cluster_backends as backends

    for name in (
        "AISMART_FACE_CLUSTER_SSH",
        "AISMART_FACE_CLUSTER_REMOTE_DIR",
        "AISMART_FACE_CLUSTER_CONDA",
        "AISMART_FACE_CLUSTER_CONDA_ENV",
        "AISMART_FACE_CLUSTER_TRANSPORT",
        "AISMART_FACE_CLUSTER_BACKEND",
        "AISMART_FACE_CLUSTER_ENGINE",
        "AISMART_FACE_CLUSTER_LOCAL_PYTHON",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        backends,
        "_probe_runtime",
        lambda *_args: {
            "faiss_cpu": True, "faiss_gpu": True, "gpu_count": 2,
            "gpu_ids": [0, 1], "gpu_smoke_by_id": {"0": True, "1": True},
        },
    )
    monkeypatch.setattr(
        backends.shutil,
        "disk_usage",
        lambda _path: type("DiskUsage", (), {"free": 10**12})(),
    )

    plan = backends.preflight_cluster(5000, 512, tmp_path)

    assert plan.backend == "faiss-gpu"
    assert plan.transport == "local"
    assert plan.gpu_ids == (0, 1)


def test_worker_api_auto_uses_only_healthy_reported_gpu_ids(monkeypatch, tmp_path):
    from services import face_cluster_backends as backends

    monkeypatch.setenv("AISMART_FACE_CLUSTER_TRANSPORT", "worker-api")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_BACKEND", "auto")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_URL", "https://worker.example")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_TOKEN", "secret")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_GPU_IDS", "auto")
    monkeypatch.delenv("AISMART_FACE_CLUSTER_ENGINE", raising=False)
    monkeypatch.setattr(backends, "_probe_runtime", lambda *_args: {
        "faiss_cpu": True, "faiss_gpu": True, "gpu_count": 3,
        "gpu_ids": [0, 2], "gpu_smoke_by_id": {"0": True, "1": "failed", "2": True},
        "disk_free": 10**12,
    })
    monkeypatch.setattr(
        backends.shutil, "disk_usage",
        lambda _path: type("DiskUsage", (), {"free": 10**12})(),
    )

    plan = backends.preflight_cluster(100, 512, tmp_path)

    assert plan.backend == "faiss-gpu"
    assert plan.gpu_ids == (0, 2)


def test_worker_api_probe_uses_cluster_scoped_handshake(monkeypatch):
    from services import face_cluster_backends as backends
    from services import face_worker_client

    calls = []

    def scoped_handshake(endpoint, token, workloads=None):
        calls.append((endpoint, token, workloads))
        return {
            "protocol": "1.2",
            "capabilities": {
                "faiss_cpu_smoke": True,
                "faiss_gpu_smoke": True,
                "faiss_gpu_smoke_by_id": {"0": True, "1": True},
                "faiss_gpu_ids": [0, 1],
                "gpus": [{"id": 0}, {"id": 1}],
                "disk_free": 10**12,
            },
        }

    monkeypatch.setattr(face_worker_client, "handshake", scoped_handshake)

    result = backends._probe_runtime(
        "worker-api",
        None,
        {"endpoint": "https://worker.example", "token": "secret"},
    )

    assert calls == [("https://worker.example", "secret", ("cluster",))]
    assert result["faiss_gpu"] is True
    assert result["gpu_ids"] == [0, 1]


def test_worker_api_reads_token_from_protected_file(monkeypatch, tmp_path):
    from services import face_cluster_backends as backends

    token_path = tmp_path / "worker-token"
    token_path.write_text("file-secret\n", encoding="utf-8")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_TRANSPORT", "worker-api")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_BACKEND", "faiss-gpu")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_URL", "https://worker.example")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE", str(token_path))
    monkeypatch.delenv("AISMART_FACE_CLUSTER_WORKER_TOKEN", raising=False)
    monkeypatch.setenv("AISMART_FACE_CLUSTER_GPU_IDS", "0")
    captured = []

    def probe(_transport, _python, remote):
        captured.append(dict(remote))
        return {
            "faiss_cpu": True, "faiss_gpu": True, "gpu_count": 1,
            "gpu_ids": [0], "gpu_smoke_by_id": {"0": True}, "disk_free": 10**12,
        }

    monkeypatch.setattr(backends, "_probe_runtime", probe)
    monkeypatch.setattr(
        backends.shutil, "disk_usage",
        lambda _path: type("DiskUsage", (), {"free": 10**12})(),
    )

    plan = backends.preflight_cluster(100, 512, tmp_path / "staging")

    assert plan.backend == "faiss-gpu"
    assert captured[0]["token"] == "file-secret"


def test_worker_api_rejects_direct_and_file_token_conflict(monkeypatch, tmp_path):
    from services import face_cluster_backends as backends

    token_path = tmp_path / "worker-token"
    token_path.write_text("file-secret", encoding="utf-8")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_TRANSPORT", "worker-api")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_URL", "https://worker.example")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_TOKEN", "direct-secret")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE", str(token_path))

    with pytest.raises(RuntimeError, match="both direct and file"):
        backends.preflight_cluster(100, 512, tmp_path / "staging")


def test_auto_backend_refuses_ssh_guessing(monkeypatch, tmp_path):
    from services import face_cluster_backends as backends

    monkeypatch.setenv("AISMART_FACE_CLUSTER_TRANSPORT", "ssh")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_SSH", "user@10.20.0.10")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_REMOTE_DIR", "/home/user/gallery")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_CONDA", "/home/user/miniconda3/bin/conda")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_CONDA_ENV", "aismart")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_BACKEND", "auto")
    monkeypatch.delenv("AISMART_FACE_CLUSTER_ENGINE", raising=False)
    monkeypatch.setattr(
        backends,
        "_probe_runtime",
        lambda *_args: {"faiss_cpu": True, "faiss_gpu": True, "gpu_count": 2},
    )

    with pytest.raises(RuntimeError, match="not allowed with SSH"):
        backends.preflight_cluster(10000, 512, tmp_path)


def test_complete_ssh_flags_do_not_select_remote_transport_implicitly(monkeypatch, tmp_path):
    from services import face_cluster_backends as backends

    monkeypatch.delenv("AISMART_FACE_CLUSTER_TRANSPORT", raising=False)
    monkeypatch.delenv("AISMART_FACE_CLUSTER_BACKEND", raising=False)
    monkeypatch.delenv("AISMART_FACE_CLUSTER_ENGINE", raising=False)
    monkeypatch.delenv("AISMART_FACE_CLUSTER_LOCAL_PYTHON", raising=False)
    monkeypatch.setenv("AISMART_FACE_CLUSTER_SSH", "user@10.20.0.10")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_REMOTE_DIR", "/home/user/gallery")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_CONDA", "/home/user/miniconda3/bin/conda")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_CONDA_ENV", "aismart")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_GPU_IDS", "0,1")
    monkeypatch.setattr(
        backends,
        "_probe_runtime",
        lambda *_args: {"faiss_cpu": True, "faiss_gpu": True, "gpu_count": 2},
    )
    monkeypatch.setattr(backends, "_run_json", lambda *_args: {"free": 10**12})
    monkeypatch.setattr(
        backends.shutil,
        "disk_usage",
        lambda _path: type("DiskUsage", (), {"free": 10**12})(),
    )

    plan = backends.preflight_cluster(10000, 512, tmp_path)

    assert plan.backend == "faiss-gpu"
    assert plan.transport == "local"
    assert plan.gpu_ids == (0, 1)


def test_backend_validation_supports_faiss_cpu_and_single_or_multi_gpu():
    from services.face_cluster_backends import _validate_backend

    capabilities = {"faiss_cpu": True, "faiss_gpu": True, "gpu_count": 2}
    _validate_backend("faiss-cpu", 1_000_000, (), capabilities)
    _validate_backend("faiss-gpu", 1_000_000, (0,), capabilities)
    _validate_backend("faiss-gpu", 1_000_000, (0, 1), capabilities)
    with pytest.raises(RuntimeError, match="not available"):
        _validate_backend("faiss-gpu", 1_000_000, (2,), capabilities)

    sparse = {
        "faiss_cpu": True, "faiss_gpu": True, "gpu_count": 2,
        "gpu_ids": [0, 2], "gpu_smoke_by_id": {"0": True, "2": True},
    }
    _validate_backend("faiss-gpu", 1_000_000, (0, 2), sparse)
    with pytest.raises(RuntimeError, match="not available"):
        _validate_backend("faiss-gpu", 1_000_000, (1,), sparse)


def test_cpu_small_hard_limit_is_enforced_before_export(monkeypatch, tmp_path):
    from services import face_cluster_backends as backends

    monkeypatch.setenv("AISMART_FACE_CLUSTER_BACKEND", "cpu-small")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_TRANSPORT", "local")
    monkeypatch.delenv("AISMART_FACE_CLUSTER_ENGINE", raising=False)
    monkeypatch.setattr(
        backends,
        "_probe_runtime",
        lambda *_args: {"faiss_cpu": False, "faiss_gpu": False, "gpu_count": 0},
    )

    with pytest.raises(RuntimeError, match="at most 5000"):
        backends.preflight_cluster(5001, 512, tmp_path)


def test_cluster_preflight_failure_happens_before_run_or_export(monkeypatch, tmp_path):
    import config
    from services import face_cluster_p100 as service

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_unassigned_shape", lambda *_args: (10000, 512))
    monkeypatch.setattr(
        service,
        "preflight_cluster",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("preflight failed")),
    )
    monkeypatch.setattr(
        service,
        "_export_unassigned",
        lambda *_args, **_kwargs: pytest.fail("export must not run before preflight succeeds"),
    )

    with pytest.raises(RuntimeError, match="preflight failed"):
        service.cluster_unassigned_faces(object(), object(), object())
    assert not (tmp_path / "face_cluster_runs").exists()


def test_face_cluster_cli_defaults_to_non_applying_stage():
    import cli

    args = cli.build_parser().parse_args(["--profile", "local", "face-cluster"])
    assert args.apply is False
    assert args.action == "stage"
    assert args.func is cli.cmd_face_cluster


def test_face_cluster_cli_exposes_portable_actions_and_explicit_transport():
    import cli

    args = cli.build_parser().parse_args([
        "--profile", "local", "face-cluster", "--action", "plan",
        "--backend", "faiss-cpu", "--transport", "local",
    ])
    assert args.action == "plan"
    assert args.backend == "faiss-cpu"
    assert args.transport == "local"
    status = cli.build_parser().parse_args(["--profile", "local", "face-status", "--json"])
    assert status.json is True
    assert status.func is cli.cmd_face_status
    resume = cli.build_parser().parse_args([
        "--profile", "local", "face-cluster", "--action", "resume",
        "--run-dir", "run", "--backend", "faiss-cpu", "--transport", "ssh",
    ])
    assert resume.action == "resume"
    worker = cli.build_parser().parse_args([
        "--profile", "local", "face-cluster", "--action", "plan",
        "--backend", "faiss-cpu", "--transport", "worker-api",
        "--worker-url", "https://worker.example", "--worker-token", "secret",
    ])
    assert worker.transport == "worker-api"


def test_resume_reuses_export_and_stages_new_backend(tmp_path, monkeypatch):
    import hashlib
    import config
    from services import face_cluster_p100 as service
    from services.face_cluster_backends import ClusterPlan

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    run_dir = tmp_path / "face_cluster_runs" / "run-1"
    run_dir.mkdir(parents=True)
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    np.save(run_dir / "embeddings.npy", embeddings)
    np.save(run_dir / "face_ids.npy", np.array([1, 2], dtype=np.int64))
    np.save(run_dir / "det_scores.npy", np.array([0.9, 0.8], dtype=np.float32))
    snapshot = {
        "count": 2, "dimension": 2, "max_face_id": 2, "data_version": 1,
        "input_hash": "input-hash", "backend": "faiss-gpu", "transport": "ssh",
        "gpu_ids": [0, 1],
    }
    (run_dir / "manifest.json").write_text(json.dumps(snapshot), encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps({"state": "failed"}), encoding="utf-8")
    plan = ClusterPlan(
        "faiss-cpu", "ssh", "python", (), host="host", remote_root="/remote",
        conda_env="env", conda_executable="/conda",
    )
    monkeypatch.setattr(service, "preflight_cluster", lambda *_args: plan)
    monkeypatch.setattr(service, "_assert_snapshot_unchanged", lambda *_args, **_kwargs: None)

    def fake_compute(candidate, current_snapshot, current_plan, **options):
        assert candidate == run_dir
        assert current_plan.backend == "faiss-cpu"
        assert options["reuse_remote"] is True
        labels = np.array([0, -1], dtype=np.int32)
        labels_path = run_dir / "labels.attempt3.npy"
        np.save(labels_path, labels)
        summary = {
            "input_hash": current_snapshot["input_hash"], "face_count": 2,
            "group_count": 1, "assigned_count": 1, "unassigned_count": 1,
            "labels_file": labels_path.name,
            "labels_hash": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
            "engine": "faiss_cpu",
        }
        summary_path = run_dir / "summary.attempt3.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        return summary_path, labels_path

    monkeypatch.setattr(service, "_compute", fake_compute)
    with pytest.raises(service.FaceClusterApprovalRequired):
        service.resume_staged_cluster(object(), object(), run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    state = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["backend"] == "faiss-cpu"
    assert state["state"] == "staged"


def test_apply_staged_cluster_refuses_external_run_directory(tmp_path, monkeypatch):
    import config
    from services.face_cluster_p100 import apply_staged_cluster

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "database"))
    with pytest.raises(ValueError, match="inside"):
        apply_staged_cluster(None, None, None, tmp_path / "untrusted-run")


def test_large_cluster_delegation_precedes_full_orm_load():
    source = Path("services/face_recognition.py").read_text(encoding="utf-8")
    delegation = source.index("cluster_unassigned_faces")
    full_load = source.index(
        "session.query(Face).filter(Face.person_id.is_(None)).all()"
    )
    assert delegation < full_load


def test_apply_result_writes_groups_atomically(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from models.database import Face, FacesBase, Person
    from services.face_cluster_p100 import _apply_result

    engine = create_engine("sqlite:///:memory:")
    FacesBase.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        for face_id, det_score in enumerate((0.5, 0.9, 0.8, 0.7, 0.6), start=1):
            session.add(Face(
                id=face_id,
                file_id=face_id,
                bbox_x1=0,
                bbox_y1=0,
                bbox_x2=10,
                bbox_y2=10,
                det_score=det_score,
                embedding=np.array([1.0, 0.0], dtype=np.float32).tobytes(),
            ))
        session.commit()
        np.save(tmp_path / "face_ids.npy", np.arange(1, 6, dtype=np.int64))
        np.save(tmp_path / "det_scores.npy", np.array(
            [0.5, 0.9, 0.8, 0.7, 0.6], dtype=np.float32
        ))
        labels = np.array([0, 0, 1, 1, -1], dtype=np.int32)

        assert _apply_result(session, Face, Person, tmp_path, labels) == 2
        persons = session.query(Person).order_by(Person.id).all()
        faces = session.query(Face).order_by(Face.id).all()

        assert [(person.face_count, person.cover_face_id) for person in persons] == [
            (2, 2),
            (2, 3),
        ]
        assert [face.person_id for face in faces] == [1, 1, 2, 2, None]
    finally:
        session.close()


def test_apply_loader_requires_staged_state_and_authoritative_files(tmp_path):
    from services.face_cluster_p100 import _load_staged_result

    (tmp_path / "manifest.json").write_text(json.dumps({
        "backend": "faiss-cpu", "transport": "local", "gpu_ids": [],
    }), encoding="utf-8")
    (tmp_path / "run.json").write_text(json.dumps({
        "state": "failed", "backend": "faiss-cpu", "transport": "local", "gpu_ids": [],
        "summary_file": "summary.attempt1.json", "labels_file": "labels.attempt1.npy",
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="state=staged"):
        _load_staged_result(tmp_path)


def test_apply_loader_rejects_run_manifest_backend_mismatch(tmp_path):
    from services.face_cluster_p100 import _load_staged_result

    (tmp_path / "manifest.json").write_text(json.dumps({
        "backend": "faiss-cpu", "transport": "local", "gpu_ids": [],
    }), encoding="utf-8")
    (tmp_path / "run.json").write_text(json.dumps({
        "state": "staged", "backend": "faiss-gpu", "transport": "local", "gpu_ids": [],
        "summary_file": "summary.attempt1.json", "labels_file": "labels.attempt1.npy",
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="disagree on backend"):
        _load_staged_result(tmp_path)


def test_exact_snapshot_check_detects_same_count_different_embeddings():
    import hashlib
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from models.database import Face, FacesBase
    from services.face_cluster_p100 import _assert_snapshot_unchanged

    engine = create_engine("sqlite:///:memory:")
    FacesBase.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        embedding = np.array([1.0, 0.0], dtype=np.float32).tobytes()
        session.add(Face(id=1, file_id=1, bbox_x1=0, bbox_y1=0, bbox_x2=1, bbox_y2=1,
                         det_score=1.0, embedding=embedding))
        session.commit()
        digest = hashlib.sha256()
        digest.update((1).to_bytes(8, "little"))
        digest.update(np.array([0.0, 1.0], dtype=np.float32).tobytes())
        snapshot = {"count": 1, "max_face_id": 1, "input_hash": digest.hexdigest()}
        with pytest.raises(RuntimeError, match="exact unassigned"):
            _assert_snapshot_unchanged(session, Face, snapshot, check_data_version=False, exact=True)
    finally:
        session.close()


def test_verify_repairs_metadata_and_apply_is_idempotent(tmp_path, monkeypatch):
    import hashlib
    import config
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from models.database import Face, FacesBase, Person
    from services.face_cluster_p100 import apply_staged_cluster, verify_staged_cluster

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    run_dir = tmp_path / "face_cluster_runs" / "run-1"
    run_dir.mkdir(parents=True)
    engine = create_engine("sqlite:///:memory:")
    FacesBase.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        vectors = np.array([[1.0, 0.0], [0.99, 0.01]], dtype=np.float32)
        digest = hashlib.sha256()
        for face_id, vector in enumerate(vectors, start=1):
            blob = vector.tobytes()
            digest.update(face_id.to_bytes(8, "little"))
            digest.update(blob)
            session.add(Face(
                id=face_id, file_id=face_id, bbox_x1=0, bbox_y1=0, bbox_x2=1, bbox_y2=1,
                det_score=0.9, embedding=blob,
            ))
        session.commit()
        np.save(run_dir / "face_ids.npy", np.array([1, 2], dtype=np.int64))
        np.save(run_dir / "det_scores.npy", np.array([0.9, 0.8], dtype=np.float32))
        np.save(run_dir / "embeddings.npy", vectors)
        labels_path = run_dir / "labels.attempt3.npy"
        np.save(labels_path, np.array([0, 0], dtype=np.int32))
        manifest = {
            "count": 2, "dimension": 2, "max_face_id": 2, "data_version": 1,
            "input_hash": digest.hexdigest(), "backend": "faiss-cpu",
            "transport": "local", "gpu_ids": [],
        }
        summary = {
            "input_hash": digest.hexdigest(), "face_count": 2, "group_count": 1,
            "assigned_count": 2, "unassigned_count": 0, "labels_file": labels_path.name,
            "labels_hash": hashlib.sha256(labels_path.read_bytes()).hexdigest(), "engine": "faiss_cpu",
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (run_dir / "summary.attempt3.json").write_text(json.dumps(summary), encoding="utf-8")
        (run_dir / "run.json").write_text(json.dumps({
            "state": "staged", "backend": "faiss-gpu", "transport": "ssh", "gpu_ids": [0],
            "summary_file": "summary.attempt3.json", "labels_file": labels_path.name,
        }), encoding="utf-8")
        assert verify_staged_cluster(session, Face, run_dir)["sealed"] is True
        repaired = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert repaired["backend"] == "faiss-cpu"
        assert apply_staged_cluster(session, Face, Person, run_dir) == 1
        assert apply_staged_cluster(session, Face, Person, run_dir) == 1
        assert session.query(Face).filter(Face.person_id.isnot(None)).count() == 2
    finally:
        session.close()
