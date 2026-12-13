# PURPOSE: Stage, validate, and atomically apply face clusters across CPU or CUDA backends.
# WHEN: FaceRecognitionService delegates an unassigned face collection.
# MAINTAIN: Preserve the existing cluster_faces integer return contract.
# DO NOT: Send photos or face crops to the remote worker, or apply stale results.
import gc
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import config
from services.face_cluster_backends import ClusterPlan, preflight_cluster, preflight_local_fallback

logger = logging.getLogger(__name__)


class FaceClusterApprovalRequired(RuntimeError):
    pass


def _setting(name, default):
    return os.environ.get(name, default)


def _safe_remote_settings():
    host = _setting("AISMART_FACE_CLUSTER_SSH", "").strip()
    remote_root = _setting("AISMART_FACE_CLUSTER_REMOTE_DIR", "").strip()
    conda_env = _setting("AISMART_FACE_CLUSTER_CONDA_ENV", "").strip()
    conda_executable = _setting("AISMART_FACE_CLUSTER_CONDA", "").strip()
    if not all((host, remote_root, conda_env, conda_executable)):
        raise RuntimeError(
            "remote face clustering is disabled; configure AISMART_FACE_CLUSTER_* in .env"
        )
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+", host):
        raise ValueError("invalid AISMART_FACE_CLUSTER_SSH")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", remote_root):
        raise ValueError("invalid AISMART_FACE_CLUSTER_REMOTE_DIR")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", conda_env):
        raise ValueError("invalid AISMART_FACE_CLUSTER_CONDA_ENV")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", conda_executable):
        raise ValueError("invalid AISMART_FACE_CLUSTER_CONDA")
    return host, remote_root.rstrip("/"), conda_env, conda_executable


def _safe_local_python():
    value = _setting("AISMART_FACE_CLUSTER_LOCAL_PYTHON", "").strip()
    if not value:
        return None
    executable = Path(value).expanduser().resolve()
    if not executable.is_file():
        raise ValueError("AISMART_FACE_CLUSTER_LOCAL_PYTHON must point to a Python executable")
    return executable


def _run(command, description):
    logger.info("face cluster: %s", description)
    return subprocess.run(command, check=True, text=True)


def _database_version(session):
    return int(session.connection().exec_driver_sql("PRAGMA data_version").scalar())


def _write_json_atomically(path, value):
    partial = Path(str(path) + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(partial, path)


def _set_run_state(run_dir, state, **details):
    path = Path(run_dir) / "run.json"
    payload = {}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(details)
    payload["state"] = state
    payload["updated_at"] = datetime.now().isoformat()
    _write_json_atomically(path, payload)


def _load_staged_result(run_dir):
    """Load only the authoritative result named by a consistent staged run."""
    run_dir = Path(run_dir)
    run_path = run_dir / "run.json"
    manifest_path = run_dir / "manifest.json"
    if not run_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("staged run metadata is incomplete")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    snapshot = json.loads(manifest_path.read_text(encoding="utf-8"))
    if run.get("state") == "applied":
        return run, snapshot, None, None
    if run.get("state") != "staged":
        raise RuntimeError("face cluster apply requires run state=staged")
    for key in ("backend", "transport", "gpu_ids"):
        if run.get(key) != snapshot.get(key):
            raise RuntimeError(f"run and manifest disagree on {key}")
    summary_name = run.get("summary_file")
    labels_name = run.get("labels_file")
    if not summary_name or not labels_name:
        raise RuntimeError("staged run does not name its authoritative result files")
    if Path(summary_name).name != summary_name or Path(labels_name).name != labels_name:
        raise RuntimeError("staged result filenames must not contain paths")
    summary_path = run_dir / summary_name
    labels_path = run_dir / labels_name
    if not summary_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError("authoritative staged result file is missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("labels_file") != labels_name:
        raise RuntimeError("run and summary disagree on labels file")
    return run, snapshot, summary_path, labels_path


def _unassigned_shape(session, Face):
    query = session.query(Face.id, Face.embedding).filter(Face.person_id.is_(None))
    count = query.count()
    first = query.order_by(Face.id).first()
    if first is None:
        return 0, 0
    if not first.embedding or len(first.embedding) % 4:
        raise ValueError("face embedding byte length is not float32-aligned")
    return int(count), len(first.embedding) // 4


def _export_unassigned(session, Face, run_dir, plan=None):
    import numpy as np

    query = session.query(Face.id, Face.embedding, Face.det_score).filter(
        Face.person_id.is_(None)
    )
    count = query.count()
    first = query.order_by(Face.id).first()
    if not first:
        return None
    if len(first.embedding) % 4:
        raise ValueError("face embedding byte length is not float32-aligned")
    dimension = len(first.embedding) // 4
    ids_path = run_dir / "face_ids.npy"
    embeddings_path = run_dir / "embeddings.npy"
    scores_path = run_dir / "det_scores.npy"
    ids = np.lib.format.open_memmap(ids_path, mode="w+", dtype=np.int64, shape=(count,))
    embeddings = np.lib.format.open_memmap(
        embeddings_path, mode="w+", dtype=np.float32, shape=(count, dimension)
    )
    scores = np.lib.format.open_memmap(
        scores_path, mode="w+", dtype=np.float32, shape=(count,)
    )
    digest = hashlib.sha256()
    max_face_id = 0
    for index, row in enumerate(query.order_by(Face.id).yield_per(4096)):
        if len(row.embedding) != dimension * 4:
            raise ValueError(f"face {row.id} has an inconsistent embedding size")
        ids[index] = row.id
        embeddings[index] = np.frombuffer(row.embedding, dtype=np.float32)
        scores[index] = row.det_score or 0.0
        digest.update(int(row.id).to_bytes(8, "little", signed=False))
        digest.update(row.embedding)
        max_face_id = row.id
    ids.flush()
    embeddings.flush()
    scores.flush()
    snapshot = {
        "count": count,
        "dimension": dimension,
        "max_face_id": max_face_id,
        "input_hash": digest.hexdigest(),
        "data_version": _database_version(session),
    }
    if plan is not None:
        snapshot.update(plan.manifest_values())
    _write_json_atomically(run_dir / "manifest.json", snapshot)
    return snapshot


def _export_real_sample(faces_db, run_dir, sample_size=1000):
    """Export a bounded real embedding sample without reading media or scanning BLOBs."""
    import numpy as np

    sample_size = int(sample_size)
    if sample_size < 2 or sample_size > 10000:
        raise ValueError("sample_size must be between 2 and 10000")
    database_uri = Path(faces_db).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(database_uri, uri=True, timeout=30)
    connection.execute("PRAGMA query_only = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    try:
        source_count, min_face_id, max_face_id = connection.execute(
            "SELECT COUNT(*), MIN(id), MAX(id) FROM faces"
        ).fetchone()
        if not source_count:
            raise RuntimeError("faces database has no embeddings")
        wanted = min(sample_size, int(source_count))
        targets = np.linspace(
            int(min_face_id), int(max_face_id), num=wanted, dtype=np.int64
        )
        rows = []
        seen = set()
        for target in targets:
            row = connection.execute(
                "SELECT id, embedding FROM faces "
                "WHERE embedding IS NOT NULL AND id>=? ORDER BY id LIMIT 1",
                (int(target),),
            ).fetchone()
            if row is not None and int(row[0]) not in seen:
                seen.add(int(row[0]))
                rows.append(row)
        if len(rows) != wanted:
            raise RuntimeError(
                "unable to obtain bounded real embedding sample; "
                "the selected face-id range contains missing embeddings"
            )
    finally:
        connection.close()

    first_embedding = bytes(rows[0][1])
    if len(first_embedding) % 4:
        raise ValueError("face embedding byte length is not float32-aligned")
    dimension = len(first_embedding) // 4
    face_ids = np.empty(len(rows), dtype=np.int64)
    embeddings = np.empty((len(rows), dimension), dtype=np.float32)
    digest = hashlib.sha256()
    for index, (face_id, embedding_blob) in enumerate(rows):
        embedding = bytes(embedding_blob)
        if len(embedding) != dimension * 4:
            raise ValueError(f"face {face_id} has an inconsistent embedding size")
        face_ids[index] = int(face_id)
        embeddings[index] = np.frombuffer(embedding, dtype=np.float32)
        digest.update(int(face_id).to_bytes(8, "little", signed=False))
        digest.update(embedding)

    np.save(run_dir / "face_ids.npy", face_ids)
    np.save(run_dir / "embeddings.npy", embeddings)
    snapshot = {
        "count": len(rows),
        "source_count": int(source_count),
        "dimension": dimension,
        "min_face_id": int(face_ids.min()),
        "max_face_id": int(face_ids.max()),
        "input_hash": digest.hexdigest(),
        "sampling": "evenly_spaced_face_ids",
        "production_write": False,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(snapshot, indent=2), encoding="utf-8"
    )
    return snapshot


def smoke_test_real_embeddings(faces_db, sample_size=1000):
    """Run the configured production protocol on real vectors without applying labels."""
    run_root = Path(config.DATABASE_DIR) / "face_cluster_smoke"
    run_root.mkdir(parents=True, exist_ok=True)
    run_dir = run_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=False, exist_ok=False)
    snapshot = _export_real_sample(faces_db, run_dir, sample_size=sample_size)
    plan = preflight_cluster(snapshot["count"], snapshot["dimension"], run_root)
    snapshot.update(plan.manifest_values())
    _write_json_atomically(run_dir / "manifest.json", snapshot)
    summary_path, labels_path = _compute(run_dir, snapshot, plan)
    summary, _labels = _validate_result(
        run_dir, snapshot, summary_path, labels_path
    )
    return {"run_dir": str(run_dir), "snapshot": snapshot, "summary": summary}


def _worker_engine(plan):
    legacy = _setting("AISMART_FACE_CLUSTER_ENGINE", "").strip()
    if plan.backend == "faiss-gpu" and legacy in {"exact_topk", "faiss_ivfflat"}:
        return legacy
    return plan.worker_engine


def _worker_command(python, run_dir, snapshot, plan, attempt, query_batch):
    return [
        str(python),
        str(Path(__file__).resolve().parents[1] / "scripts" / "face_cluster_p100_worker.py"),
        "--embeddings", str(run_dir / "embeddings.npy"),
        "--output-dir", str(run_dir),
        "--gpu-ids", ",".join(str(value) for value in plan.gpu_ids),
        "--top-k", str(int(_setting("AISMART_FACE_CLUSTER_TOP_K", "32"))),
        "--threshold", str(float(config.FACE_CLUSTER_THRESH)),
        "--min-samples", str(int(_setting("AISMART_FACE_CLUSTER_MIN_SAMPLES", "2"))),
        "--engine", _worker_engine(plan),
        "--nlist", str(int(_setting("AISMART_FACE_CLUSTER_NLIST", "32768"))),
        "--nprobe", str(int(_setting("AISMART_FACE_CLUSTER_NPROBE", "16"))),
        "--train-size", str(int(_setting("AISMART_FACE_CLUSTER_TRAIN_SIZE", "262144"))),
        "--add-batch", str(int(_setting("AISMART_FACE_CLUSTER_ADD_BATCH", "131072"))),
        "--query-batch", str(query_batch),
        "--candidate-chunk", "262144",
        "--attempt", str(attempt),
        "--input-hash", snapshot["input_hash"],
    ]


def _local_compute(run_dir, snapshot, plan, *, attempt: int = 1, output_namespace: str = ""):
    output_dir = (Path(run_dir) / output_namespace) if output_namespace else Path(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = _worker_command(plan.python, run_dir, snapshot, plan, attempt, query_batch=512)
    if output_namespace:
        out_idx = cmd.index("--output-dir") + 1
        cmd[out_idx] = str(output_dir)
    _run(
        cmd,
        f"run local {plan.backend} face clustering",
    )
    summary_name = f"summary.attempt{attempt}.json"
    labels_name = f"labels.attempt{attempt}.npy"
    if output_namespace:
        shutil.copy2(output_dir / summary_name, Path(run_dir) / summary_name)
        shutil.copy2(output_dir / labels_name, Path(run_dir) / labels_name)
    return Path(run_dir) / summary_name, Path(run_dir) / labels_name


def _remote_snapshot_matches(host, remote_run, snapshot, embeddings_path):
    try:
        manifest_result = subprocess.run(
            ["ssh", host, "cat", f"{remote_run}/manifest.json"],
            check=True, text=True, capture_output=True, timeout=60,
        )
        remote_snapshot = json.loads(manifest_result.stdout)
        size_result = subprocess.run(
            ["ssh", host, "stat", "-c", "%s", f"{remote_run}/embeddings.npy"],
            check=True, text=True, capture_output=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return False
    return (
        remote_snapshot.get("input_hash") == snapshot.get("input_hash")
        and int(remote_snapshot.get("count", -1)) == int(snapshot.get("count", -2))
        and int(remote_snapshot.get("dimension", -1)) == int(snapshot.get("dimension", -2))
        and int(size_result.stdout.strip()) == Path(embeddings_path).stat().st_size
    )


def _remote_compute(
    run_dir, snapshot, plan=None, *, reuse_remote=False,
    attempts=((1, 512), (2, 256)), output_namespace="",
):
    if plan is None:
        host, remote_root, conda_env, conda_executable = _safe_remote_settings()
        plan = ClusterPlan(
            backend="faiss-gpu",
            transport="ssh",
            python=sys.executable,
            gpu_ids=tuple(int(value) for value in _setting("AISMART_FACE_CLUSTER_GPU_IDS", "0,1").split(",")),
            host=host,
            remote_root=remote_root,
            conda_env=conda_env,
            conda_executable=conda_executable,
        )
    host = plan.host
    remote_root = plan.remote_root
    conda_env = plan.conda_env
    conda_executable = plan.conda_executable
    worker_path = Path(__file__).resolve().parents[1] / "scripts" / "face_cluster_p100_worker.py"
    remote_run = f"{remote_root}/runs/{run_dir.name}"
    _run(["ssh", host, "mkdir", "-p", remote_run], "create remote run directory")
    remote_output = f"{remote_run}/{output_namespace}" if output_namespace else remote_run
    if output_namespace:
        _run(["ssh", host, "mkdir", "-p", remote_output], "create remote resume directory")
    if reuse_remote and not _remote_snapshot_matches(
        host, remote_run, snapshot, run_dir / "embeddings.npy"
    ):
        raise RuntimeError("remote exported snapshot is unavailable or does not match")
    upload_files = [str(worker_path), str(run_dir / "manifest.json")]
    if not reuse_remote:
        upload_files.insert(1, str(run_dir / "embeddings.npy"))
    _run(
        ["scp", *upload_files, f"{host}:{remote_run}/"],
        "upload worker and manifest" if reuse_remote else "upload worker and embeddings",
    )

    last_error = None
    for attempt, query_batch in attempts:
        command = " ".join(
            [
                shlex.quote(conda_executable), "run", "-n", shlex.quote(conda_env), "python",
                shlex.quote(f"{remote_run}/face_cluster_p100_worker.py"),
                "--embeddings", shlex.quote(f"{remote_run}/embeddings.npy"),
                "--output-dir", shlex.quote(remote_output),
                "--gpu-ids", shlex.quote(",".join(str(value) for value in plan.gpu_ids)),
                "--top-k", str(int(_setting("AISMART_FACE_CLUSTER_TOP_K", "32"))),
                "--threshold", str(float(config.FACE_CLUSTER_THRESH)),
                "--min-samples", str(int(_setting("AISMART_FACE_CLUSTER_MIN_SAMPLES", "2"))),
                "--engine", shlex.quote(_worker_engine(plan)),
                "--nlist", str(int(_setting("AISMART_FACE_CLUSTER_NLIST", "32768"))),
                "--nprobe", str(int(_setting("AISMART_FACE_CLUSTER_NPROBE", "16"))),
                "--train-size", str(int(_setting("AISMART_FACE_CLUSTER_TRAIN_SIZE", "262144"))),
                "--add-batch", str(int(_setting("AISMART_FACE_CLUSTER_ADD_BATCH", "131072"))),
                "--query-batch", str(query_batch),
                "--candidate-chunk", "262144",
                "--attempt", str(attempt),
                "--input-hash", shlex.quote(snapshot["input_hash"]),
            ]
        )
        try:
            _run(["ssh", host, command], f"run remote {plan.backend} clustering attempt {attempt}")
            summary_name = f"summary.attempt{attempt}.json"
            labels_name = f"labels.attempt{attempt}.npy"
            _run(
                [
                    "scp",
                    f"{host}:{remote_output}/{summary_name}",
                    f"{host}:{remote_output}/{labels_name}",
                    str(run_dir),
                ],
                "download staged cluster result",
            )
            return run_dir / summary_name, run_dir / labels_name
        except subprocess.CalledProcessError as exc:
            last_error = exc
            logger.warning("remote %s clustering attempt %d failed", plan.backend, attempt)
    raise RuntimeError("remote %s clustering failed after two attempts" % plan.backend) from last_error


def _compact_labels_array(raw_labels):
    import numpy as np

    arr = np.asarray(raw_labels, dtype=np.int32).reshape(-1).copy()
    valid = arr >= 0
    if valid.any():
        unique_vals, inv = np.unique(arr[valid], return_inverse=True)
        if not np.array_equal(unique_vals, np.arange(len(unique_vals), dtype=np.int32)):
            arr[valid] = inv.astype(np.int32)
    else:
        arr[:] = -1
    return arr


def _write_npy_atomically_local(target: Path, array) -> None:
    import numpy as np

    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
    try:
        with open(partial, "wb") as fh:
            np.save(fh, array)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(partial, target)
    except Exception:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _remote_compute_universal(run_dir, snapshot, plan):
    """Execute clustering via universal remote_compute (http_lan + https), with local fallback if remote_preferred."""
    import numpy as np
    from services import remote_compute as _rc

    run_dir = Path(run_dir)
    emb_file = run_dir / "embeddings.npy"
    embeddings = np.load(emb_file, mmap_mode="r")
    thresh = float(config.FACE_CLUSTER_THRESH)
    min_samples = int(_setting("AISMART_FACE_CLUSTER_MIN_SAMPLES", str(getattr(config, "FACE_CLUSTER_MIN_SAMPLES", 2))))
    top_k = int(_setting("AISMART_FACE_CLUSTER_TOP_K", "32"))
    try:
        raw_labels = _rc.remote_cluster_embeddings(
            embeddings,
            thresh=thresh,
            min_samples=min_samples,
            top_k=top_k,
            embeddings_path=emb_file,
        )
    except _rc.RemoteComputeUnavailable:
        del embeddings
        if _rc.is_remote_only("face_cluster"):
            raise
        logger.warning("remote_compute face_cluster unavailable; falling back to local backend")
        local_plan = preflight_local_fallback(
            int(snapshot["count"]), int(snapshot["dimension"]), run_dir.parent
        )
        snapshot.update(local_plan.manifest_values())
        _write_json_atomically(run_dir / "manifest.json", snapshot)
        _set_run_state(run_dir, "computing", **local_plan.manifest_values())
        return _local_compute(run_dir, snapshot, local_plan)
    finally:
        embeddings = None

    labels = _compact_labels_array(raw_labels)
    if labels.shape != (int(snapshot["count"]),):
        raise RuntimeError("remote_compute face_cluster returned mismatched label count")

    labels_path = run_dir / "labels.attempt1.npy"
    _write_npy_atomically_local(labels_path, labels)
    labels_hash = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    valid = labels >= 0
    group_count = int(labels[valid].max() + 1) if valid.any() else 0
    summary = {
        "attempt": 1,
        "face_count": int(snapshot["count"]),
        "group_count": group_count,
        "assigned_count": int(valid.sum()),
        "unassigned_count": int((~valid).sum()),
        "top_k": top_k,
        "threshold": thresh,
        "input_hash": snapshot["input_hash"],
        "labels_file": labels_path.name,
        "labels_hash": labels_hash,
        "engine": plan.worker_engine,
    }
    summary_path = run_dir / "summary.attempt1.json"
    _write_json_atomically(summary_path, summary)
    return summary_path, labels_path


def _compute(run_dir, snapshot, plan=None, **remote_options):
    if plan is None:
        local_python = _safe_local_python()
        if local_python is not None:
            plan = ClusterPlan("faiss-gpu", "local", str(local_python), (0, 1))
        else:
            return _remote_compute(run_dir, snapshot, **remote_options)
    if plan.transport == "remote-compute":
        return _remote_compute_universal(run_dir, snapshot, plan)
    if plan.transport == "local":
        attempts = remote_options.get("attempts") or ((1, 512),)
        first_attempt = int(attempts[0][0]) if attempts else 1
        return _local_compute(
            run_dir,
            snapshot,
            plan,
            attempt=first_attempt,
            output_namespace=str(remote_options.get("output_namespace") or ""),
        )
    if plan.transport == "worker-api":
        from services.face_worker_client import run_cluster

        parameters = {
            "top_k": int(_setting("AISMART_FACE_CLUSTER_TOP_K", "32")),
            "threshold": float(config.FACE_CLUSTER_THRESH),
            "min_samples": int(_setting("AISMART_FACE_CLUSTER_MIN_SAMPLES", "2")),
            "nlist": int(_setting("AISMART_FACE_CLUSTER_NLIST", "32768")),
            "nprobe": int(_setting("AISMART_FACE_CLUSTER_NPROBE", "16")),
            "train_size": int(_setting("AISMART_FACE_CLUSTER_TRAIN_SIZE", "262144")),
            "add_batch": int(_setting("AISMART_FACE_CLUSTER_ADD_BATCH", "131072")),
        }
        nodes = [(plan.endpoint, plan.token), *list(plan.fallback_nodes)]
        return run_cluster(nodes, run_dir, snapshot, plan, plan.worker_engine, parameters)
    return _remote_compute(run_dir, snapshot, plan, **remote_options)


def _validate_result(run_dir, snapshot, summary_path, labels_path):
    import numpy as np

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    labels = np.load(labels_path, mmap_mode="r")
    if summary.get("input_hash") != snapshot["input_hash"]:
        raise RuntimeError("remote result input hash mismatch")
    if int(summary.get("face_count", -1)) != snapshot["count"]:
        raise RuntimeError("remote result face count mismatch")
    if labels.shape != (snapshot["count"],) or labels.dtype != np.int32:
        raise RuntimeError("remote result label array is invalid")
    if summary.get("labels_file") and summary["labels_file"] != labels_path.name:
        raise RuntimeError("remote result labels filename mismatch")
    if snapshot.get("backend"):
        expected_engines = {
            "cpu-small": {"cpu_small"},
            "faiss-cpu": {"faiss_cpu"},
            "faiss-gpu": {"faiss_gpu", "faiss_ivfflat", "exact_topk"},
        }[snapshot["backend"]]
        if summary.get("engine") not in expected_engines:
            raise RuntimeError("remote result backend mismatch")
        expected_labels_hash = summary.get("labels_hash")
        if not expected_labels_hash:
            raise RuntimeError("remote result labels hash is missing")
        if hashlib.sha256(labels_path.read_bytes()).hexdigest() != expected_labels_hash:
            raise RuntimeError("remote result labels hash mismatch")
    valid = labels >= 0
    group_count = int(labels[valid].max() + 1) if valid.any() else 0
    if group_count != int(summary.get("group_count", -1)):
        raise RuntimeError("remote result group count mismatch")
    if group_count and not np.array_equal(np.unique(labels[valid]), np.arange(group_count)):
        raise RuntimeError("remote result group ids are not compact")
    if int(summary.get("assigned_count", valid.sum())) != int(valid.sum()):
        raise RuntimeError("remote result assigned count mismatch")
    if int(summary.get("unassigned_count", (~valid).sum())) != int((~valid).sum()):
        raise RuntimeError("remote result unassigned count mismatch")
    return summary, labels


def _assert_snapshot_unchanged(
    session, Face, snapshot, check_data_version=True, exact=False, expected_ids=None
):
    snapshot_max_id = int(snapshot["max_face_id"])
    scoped_filter = (Face.person_id.is_(None), Face.id <= snapshot_max_id)
    count = session.query(Face.id).filter(*scoped_filter).count()
    max_face_id = session.query(Face.id).filter(*scoped_filter).order_by(
        Face.id.desc()
    ).limit(1).scalar()
    if count != int(snapshot["count"]) or int(max_face_id or 0) != snapshot_max_id:
        raise RuntimeError("faces database changed while remote clustering was running")

    total_unassigned = session.query(Face.id).filter(Face.person_id.is_(None)).count()
    incremental_appended = total_unassigned > count

    need_exact = bool(exact)
    if check_data_version and "data_version" in snapshot:
        if _database_version(session) != int(snapshot["data_version"]):
            if incremental_appended or "input_hash" in snapshot:
                # Verify that the staged face prefix [<= max_face_id] is bit-for-bit intact
                need_exact = True
            else:
                raise RuntimeError("faces database data_version changed during remote clustering")

    if need_exact:
        digest = hashlib.sha256()
        rows = session.query(Face.id, Face.embedding).filter(
            *scoped_filter
        ).order_by(Face.id).yield_per(4096)
        seen = 0
        for face_id, embedding in rows:
            if expected_ids is not None and int(expected_ids[seen]) != int(face_id):
                raise RuntimeError("staged face id sequence no longer matches the database")
            if embedding is None:
                raise RuntimeError(f"unassigned face {face_id} has no embedding")
            digest.update(int(face_id).to_bytes(8, "little", signed=False))
            digest.update(bytes(embedding))
            seen += 1
        if seen != int(snapshot["count"]) or digest.hexdigest() != snapshot["input_hash"]:
            raise RuntimeError("exact unassigned face snapshot changed after clustering")


def _rmtree_run_dir(target: Path) -> None:
    if not target.exists() or target.is_symlink():
        return

    def _onerror(func, path, _exc_info):
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            func(path)
        except OSError:
            pass

    shutil.rmtree(target, onerror=_onerror)


def _cleanup_cluster_runs(
    run_root: Path,
    *,
    keep_run: Path | None = None,
    purge_binaries_in: Path | None = None,
) -> None:
    """Auto-delete superseded/aborted face_cluster_runs/* directories and applied binary artifacts."""
    if _setting("AISMART_KEEP_FACE_CLUSTER_RUNS", "0") == "1":
        return
    run_root = Path(run_root)
    if not run_root.is_dir():
        return
    gc.collect()
    keep_resolved = keep_run.resolve() if keep_run is not None else None
    purge_resolved = purge_binaries_in.resolve() if purge_binaries_in is not None else None

    if purge_resolved is not None and purge_resolved.is_dir():
        for item in list(purge_resolved.iterdir()):
            if item.name in {"run.json", "manifest.json"}:
                continue
            try:
                if item.is_dir() and not item.is_symlink():
                    _rmtree_run_dir(item)
                else:
                    item.unlink(missing_ok=True)
            except OSError:
                pass

    for entry in sorted(run_root.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        resolved = entry.resolve()
        if keep_resolved is not None and resolved == keep_resolved:
            continue
        if purge_resolved is not None and resolved == purge_resolved:
            continue
        _rmtree_run_dir(entry)


def _apply_result(session, Face, Person, run_dir, labels, receipt=None):
    import numpy as np

    ids = np.load(run_dir / "face_ids.npy", mmap_mode="r")
    scores = np.load(run_dir / "det_scores.npy", mmap_mode="r")
    valid_positions = np.flatnonzero(labels >= 0)
    if len(valid_positions) == 0:
        session.commit()
        return 0
    valid_labels = labels[valid_positions]
    order = np.lexsort(
        (ids[valid_positions], -scores[valid_positions], valid_labels)
    )
    ordered_positions = valid_positions[order]
    ordered_labels = labels[ordered_positions]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_labels)) + 1]
    ends = np.r_[starts[1:], len(ordered_positions)]
    group_count = len(starts)
    base_person_id = int(session.query(Person.id).order_by(Person.id.desc()).limit(1).scalar() or 0)
    existing_count = session.query(Person).count()
    now = datetime.now().isoformat(sep=" ")
    connection = session.connection()
    raw = connection.connection.driver_connection

    person_rows = []
    for group_id, (start, end) in enumerate(zip(starts, ends)):
        cover_face_id = int(ids[ordered_positions[start]])
        person_id = base_person_id + group_id + 1
        person_rows.append(
            (
                person_id,
                f"人物 {existing_count + group_id + 1}",
                cover_face_id,
                int(end - start),
                0,
                now,
                now,
            )
        )
        if len(person_rows) >= 10000:
            raw.executemany(
                "INSERT INTO persons (id,name,cover_face_id,face_count,is_hidden,created_time,updated_time) VALUES (?,?,?,?,?,?,?)",
                person_rows,
            )
            person_rows.clear()
    if person_rows:
        raw.executemany(
            "INSERT INTO persons (id,name,cover_face_id,face_count,is_hidden,created_time,updated_time) VALUES (?,?,?,?,?,?,?)",
            person_rows,
        )

    connection.exec_driver_sql(
        "CREATE TEMP TABLE p100_cluster_assignments (face_id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL)"
    )
    for start in range(0, len(valid_positions), 50000):
        positions = valid_positions[start:start + 50000]
        assignments = [
            (int(ids[pos]), base_person_id + int(labels[pos]) + 1) for pos in positions
        ]
        raw.executemany(
            "INSERT INTO p100_cluster_assignments (face_id,person_id) VALUES (?,?)",
            assignments,
        )
    updated = connection.exec_driver_sql(
        "UPDATE faces SET person_id=(SELECT person_id FROM p100_cluster_assignments WHERE face_id=faces.id) "
        "WHERE person_id IS NULL AND id IN (SELECT face_id FROM p100_cluster_assignments)"
    )
    if int(updated.rowcount or 0) != len(valid_positions):
        raise RuntimeError("cluster apply refused because one or more faces are no longer unassigned")
    if receipt is not None:
        connection.exec_driver_sql(
            "UPDATE face_cluster_applies SET status='applied', groups=?, assigned=?, updated_at=? "
            "WHERE run_id=? AND status='applying'",
            (group_count, len(valid_positions), now, receipt),
        )
    session.commit()
    return group_count


def apply_staged_cluster(session, Face, Person, run_dir):
    """Apply one validated staged run without recomputing or re-exporting vectors."""
    run_root = (Path(config.DATABASE_DIR) / "face_cluster_runs").resolve()
    candidate = Path(run_dir).resolve()
    try:
        candidate.relative_to(run_root)
    except ValueError as exc:
        raise ValueError("staged run must be inside the configured face_cluster_runs directory") from exc
    run, snapshot, summary_path, labels_path = _load_staged_result(candidate)
    connection = session.connection()
    connection.exec_driver_sql(
        "CREATE TABLE IF NOT EXISTS face_cluster_applies ("
        "run_id TEXT PRIMARY KEY, input_hash TEXT NOT NULL, labels_hash TEXT NOT NULL, "
        "status TEXT NOT NULL, groups INTEGER NOT NULL DEFAULT 0, "
        "assigned INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    if run.get("state") == "applied":
        receipt = run.get("apply_receipt")
        row = connection.exec_driver_sql(
            "SELECT groups,status FROM face_cluster_applies WHERE run_id=?", (receipt,)
        ).fetchone()
        if not row or row[1] != "applied":
            raise RuntimeError("applied run has no matching database receipt")
        return int(row[0])
    if not run.get("sealed") or run.get("verified_input_hash") != snapshot.get("input_hash"):
        raise RuntimeError("staged run must be explicitly verified and sealed before apply")
    summary, labels = _validate_result(candidate, snapshot, summary_path, labels_path)
    import numpy as np
    expected_ids = np.load(candidate / "face_ids.npy", mmap_mode="r")
    _assert_snapshot_unchanged(
        session, Face, snapshot, check_data_version=False, exact=True, expected_ids=expected_ids
    )
    del expected_ids
    for name in ("face_ids.npy", "det_scores.npy"):
        expected = run.get("artifact_hashes", {}).get(name)
        if not expected or hashlib.sha256((candidate / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"sealed artifact changed after verification: {name}")
    labels_hash = summary["labels_hash"]
    receipt = hashlib.sha256(
        (candidate.name + "\0" + snapshot["input_hash"] + "\0" + labels_hash).encode("utf-8")
    ).hexdigest()
    existing = connection.exec_driver_sql(
        "SELECT groups,status,input_hash,labels_hash FROM face_cluster_applies WHERE run_id=?",
        (receipt,),
    ).fetchone()
    if existing:
        del labels
        if existing[1] != "applied" or existing[2] != snapshot["input_hash"] or existing[3] != labels_hash:
            raise RuntimeError("cluster apply receipt is incomplete or inconsistent")
        _set_run_state(candidate, "applied", applied_groups=int(existing[0]), apply_receipt=receipt)
        _cleanup_cluster_runs(run_root, purge_binaries_in=candidate)
        return int(existing[0])
    now = datetime.now().isoformat(sep=" ")
    connection.exec_driver_sql(
        "INSERT INTO face_cluster_applies "
        "(run_id,input_hash,labels_hash,status,created_at,updated_at) VALUES (?,?,?,?,?,?)",
        (receipt, snapshot["input_hash"], labels_hash, "applying", now, now),
    )
    try:
        groups = _apply_result(session, Face, Person, candidate, labels, receipt=receipt)
    except Exception:
        session.rollback()
        raise
    finally:
        labels = None
    _set_run_state(candidate, "applied", applied_groups=groups, apply_receipt=receipt)
    _cleanup_cluster_runs(run_root, purge_binaries_in=candidate)
    return groups


def verify_staged_cluster(session, Face, run_dir):
    """Validate and seal an existing staged run without assigning any person."""
    import numpy as np

    run_root = (Path(config.DATABASE_DIR) / "face_cluster_runs").resolve()
    candidate = Path(run_dir).resolve()
    try:
        candidate.relative_to(run_root)
    except ValueError as exc:
        raise ValueError("staged run must be inside the configured face_cluster_runs directory") from exc
    run_path = candidate / "run.json"
    manifest_path = candidate / "manifest.json"
    if not run_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("staged run metadata is incomplete")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    snapshot = json.loads(manifest_path.read_text(encoding="utf-8"))
    if run.get("state") != "staged":
        raise RuntimeError("only a staged run can be verified")
    summary_name = run.get("summary_file")
    labels_name = run.get("labels_file")
    if not summary_name or not labels_name or Path(summary_name).name != summary_name or Path(labels_name).name != labels_name:
        raise RuntimeError("staged run result filenames are invalid")
    summary_path = candidate / summary_name
    labels_path = candidate / labels_name
    _validate_result(candidate, snapshot, summary_path, labels_path)
    ids = np.load(candidate / "face_ids.npy", mmap_mode="r")
    scores = np.load(candidate / "det_scores.npy", mmap_mode="r")
    if ids.shape != (int(snapshot["count"]),) or ids.dtype != np.int64:
        raise RuntimeError("staged face id artifact is invalid")
    if scores.shape != (int(snapshot["count"]),) or scores.dtype != np.float32:
        raise RuntimeError("staged detection score artifact is invalid")
    _assert_snapshot_unchanged(
        session, Face, snapshot, check_data_version=False, exact=True, expected_ids=ids
    )
    hashes = {
        name: hashlib.sha256((candidate / name).read_bytes()).hexdigest()
        for name in ("face_ids.npy", "det_scores.npy")
    }
    _set_run_state(
        candidate, "staged", sealed=True, verified_input_hash=snapshot["input_hash"],
        artifact_hashes=hashes, backend=snapshot.get("backend"),
        transport=snapshot.get("transport"), gpu_ids=snapshot.get("gpu_ids", []),
        verified_at=datetime.now().isoformat(),
    )
    return {"sealed": True, "input_hash": snapshot["input_hash"], "artifact_hashes": hashes}


def plan_unassigned_faces(session, Face):
    """Preflight one clustering run without exporting or modifying face data."""
    run_root = Path(config.DATABASE_DIR) / "face_cluster_runs"
    count, dimension = _unassigned_shape(session, Face)
    if count == 0:
        return {"face_count": 0, "dimension": 0, "ready": True}
    plan = preflight_cluster(count, dimension, run_root)
    return {
        "face_count": count,
        "dimension": dimension,
        "ready": True,
        **plan.manifest_values(),
    }


def resume_staged_cluster(session, Face, run_dir):
    """Reuse a completed export with a newly preflighted backend; never apply labels."""
    import numpy as np

    run_root = (Path(config.DATABASE_DIR) / "face_cluster_runs").resolve()
    candidate = Path(run_dir).resolve()
    try:
        candidate.relative_to(run_root)
    except ValueError as exc:
        raise ValueError("resumed run must be inside the configured face_cluster_runs directory") from exc
    manifest_path = candidate / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("resumed run manifest is missing")
    snapshot = json.loads(manifest_path.read_text(encoding="utf-8"))
    embeddings = np.load(candidate / "embeddings.npy", mmap_mode="r")
    face_ids = np.load(candidate / "face_ids.npy", mmap_mode="r")
    scores = np.load(candidate / "det_scores.npy", mmap_mode="r")
    expected_count = int(snapshot["count"])
    expected_dimension = int(snapshot["dimension"])
    if embeddings.shape != (expected_count, expected_dimension) or embeddings.dtype != np.float32:
        raise RuntimeError("resumed embedding snapshot is invalid")
    if face_ids.shape != (expected_count,) or face_ids.dtype != np.int64:
        raise RuntimeError("resumed face id snapshot is invalid")
    if scores.shape != (expected_count,) or scores.dtype != np.float32:
        raise RuntimeError("resumed detection score snapshot is invalid")
    _assert_snapshot_unchanged(session, Face, snapshot, check_data_version=False)
    plan = preflight_cluster(expected_count, expected_dimension, run_root)
    previous_state = {}
    run_state_path = candidate / "run.json"
    if run_state_path.exists():
        previous_state = json.loads(run_state_path.read_text(encoding="utf-8"))
        if previous_state.get("state") == "applied":
            raise RuntimeError("an applied cluster run cannot be resumed")
    prior_backend = previous_state.get("backend") or snapshot.get("backend")
    reuse_same_dir = (prior_backend is None) or (prior_backend == plan.backend)
    output_ns = "" if reuse_same_dir else ("resume-%s" % plan.backend)
    del embeddings, face_ids, scores
    snapshot.update(plan.manifest_values())
    _write_json_atomically(manifest_path, snapshot)
    _set_run_state(
        candidate, "computing", error=None, error_type=None,
        resumed_from_state=previous_state.get("state", "unknown"),
        **plan.manifest_values(),
    )
    try:
        summary_path, labels_path = _compute(
            candidate, snapshot, plan, reuse_remote=True,
            attempts=((3, 512), (4, 256)),
            output_namespace=output_ns,
        )
        _set_run_state(candidate, "validating")
        summary, _labels = _validate_result(candidate, snapshot, summary_path, labels_path)
        del _labels
    except Exception as exc:
        _set_run_state(candidate, "failed", error_type=type(exc).__name__, error=str(exc))
        raise
    _set_run_state(
        candidate, "staged", summary_file=summary_path.name, labels_file=labels_path.name,
        **plan.manifest_values(),
    )
    _cleanup_cluster_runs(run_root, keep_run=candidate)
    raise FaceClusterApprovalRequired(
        f"{plan.backend} result staged at {candidate}; use action=apply to write assignments"
    )


def cluster_unassigned_faces(session, Face, Person):
    run_root = Path(config.DATABASE_DIR) / "face_cluster_runs"
    count, dimension = _unassigned_shape(session, Face)
    if count == 0:
        return 0
    plan = preflight_cluster(count, dimension, run_root)
    run_dir = run_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=True, exist_ok=True)
    _set_run_state(run_dir, "exporting", **plan.manifest_values())
    snapshot = _export_unassigned(session, Face, run_dir, plan=plan)
    if snapshot is None:
        _rmtree_run_dir(run_dir)
        return 0
    session.commit()
    _set_run_state(run_dir, "computing")
    try:
        summary_path, labels_path = _compute(run_dir, snapshot, plan)
        _set_run_state(run_dir, "validating")
        summary, labels = _validate_result(
            run_dir, snapshot, summary_path, labels_path
        )
    except Exception as exc:
        _set_run_state(run_dir, "failed", error_type=type(exc).__name__, error=str(exc))
        raise
    _set_run_state(
        run_dir, "staged", summary_file=summary_path.name, labels_file=labels_path.name,
        **plan.manifest_values(),
    )
    logger.info("%s face cluster staged: %s", plan.backend, summary)
    if _setting("AISMART_FACE_CLUSTER_APPLY", "0") != "1":
        del labels
        _cleanup_cluster_runs(run_root, keep_run=run_dir)
        raise FaceClusterApprovalRequired(
            f"{plan.backend} result staged at {run_dir}; set AISMART_FACE_CLUSTER_APPLY=1 to apply"
        )
    _assert_snapshot_unchanged(session, Face, snapshot)
    try:
        groups = _apply_result(session, Face, Person, run_dir, labels)
    finally:
        labels = None
    _set_run_state(run_dir, "applied", applied_groups=groups)
    _cleanup_cluster_runs(run_root, purge_binaries_in=run_dir)
    return groups
