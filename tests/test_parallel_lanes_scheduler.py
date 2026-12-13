# PURPOSE: Comprehensive unit tests for Milestone 4 Backend — 3-Lane Parallel Pipeline Scheduler,
#          batched lock-free NVMe ThumbnailStore.load_many prefetch, batched/fused face+search
#          remote fanout, live throughput/ETA/cluster telemetry, and CLI remote/LAN controls.
# WHEN: Run whenever modifying services/converge_run.py, services/cli_command_center.py, or cli.py.
# MAINTAIN: Use isolated tmp_path databases and synthetic bytes only; never touch production DBs.
# DO NOT: Access database/f, database/photos, F:\library, or real network sockets.
from __future__ import annotations

import base64
import sqlite3
import subprocess
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


def _install_mock_remote_compute(monkeypatch, **overrides):
    """Install an isolated mock services.remote_compute module without touching network/SSL."""
    import services

    rc = types.ModuleType("services.remote_compute")

    class RemoteComputeUnavailable(RuntimeError):
        def __init__(self, message: str, *, uncompleted_batches: list | None = None):
            super().__init__(message)
            self.uncompleted_batches = list(uncompleted_batches or [])

    rc.RemoteComputeUnavailable = RemoteComputeUnavailable
    rc.REMOTE_JSON_BATCH_MAX_BYTES = 24 * 1024 * 1024
    rc._policy = {
        "mode": "local",
        "remote_concurrency": 4,
        "remote_batch_size": 24,
        "remote_video_batch_size": 2,
        "avif_speed": 8,
        "worker_cpu_threads": 0,
        "workloads": {},
        "workload_configs": {},
        "node_configs": {},
    }
    rc._targets = [{"node_id": "gpu-workstation"}, {"node_id": "gpu-node-linux"}]
    rc._cluster_capacity = 7
    rc.pipeline_settings_calls = []

    def get_compute_policy():
        return dict(rc._policy)

    def effective_mode(workload: str) -> str:
        wl = (rc._policy.get("workloads") or {}).get(workload, "inherit")
        return wl if wl in ("local", "remote_preferred", "remote_only") else rc._policy["mode"]

    def should_try_remote(workload: str) -> bool:
        return effective_mode(workload) in ("remote_preferred", "remote_only")

    def is_remote_only(workload: str) -> bool:
        return effective_mode(workload) == "remote_only"

    def _candidate_targets(_workload: str):
        return list(rc._targets)

    def _estimate_cluster_capacity(_workload, _pol):
        return int(rc._cluster_capacity)

    def get_remote_pipeline_settings(workload=None, *, max_concurrency_cap=None):
        rc.pipeline_settings_calls.append((workload, max_concurrency_cap))
        conc = min(32, max(4, int(rc._cluster_capacity) * 2))
        if max_concurrency_cap is not None:
            conc = min(conc, max(1, int(max_concurrency_cap)))
        return {
            "concurrency": conc,
            "batch_size": int(rc._policy.get("remote_batch_size", 24)),
            "video_batch_size": 2,
            "avif_speed": 8,
            "worker_cpu_threads": 0,
        }

    def pipelined_remote_batches(batches, call_fn, *, concurrency=None, should_cancel=None):
        for batch in batches:
            if should_cancel and should_cancel():
                return
            try:
                yield batch, call_fn(batch)
            except RemoteComputeUnavailable as exc:
                raise RemoteComputeUnavailable(str(exc), uncompleted_batches=[batch]) from exc

    def get_cluster_live_telemetry():
        return {
            "mode": rc._policy["mode"],
            "inflight_total": 3,
            "nodes": [
                {"node_id": "gpu-workstation", "endpoint": "http://10.20.0.5:8790", "inflight": 1, "online": True, "gpu_count": 2, "cpu_count": 32},
                {"node_id": "gpu-node-linux", "endpoint": "http://192.168.1.20:8790", "inflight": 2, "online": True, "gpu_count": 5, "cpu_count": 36},
            ],
        }

    rc.get_compute_policy = get_compute_policy
    rc.effective_mode = effective_mode
    rc.should_try_remote = should_try_remote
    rc.is_remote_only = is_remote_only
    rc._candidate_targets = _candidate_targets
    rc._estimate_cluster_capacity = _estimate_cluster_capacity
    rc.get_remote_pipeline_settings = get_remote_pipeline_settings
    rc.pipelined_remote_batches = pipelined_remote_batches
    rc.get_cluster_live_telemetry = get_cluster_live_telemetry

    for k, v in overrides.items():
        setattr(rc, k, v)

    monkeypatch.setitem(sys.modules, "services.remote_compute", rc)
    monkeypatch.setattr(services, "remote_compute", rc, raising=False)
    return rc


def _install_mock_ondemand_and_gpu_remote(monkeypatch):
    """Provide lightweight stubs for gpu_remote_inference and ondemand_pipeline without PIL/CUDA."""
    import services

    gri = types.ModuleType("services.gpu_remote_inference")
    gri.enabled = lambda: False
    gri.recommended_queue_depth = lambda _workloads=None: 4
    gri.release_workload = lambda _workload: None
    monkeypatch.setitem(sys.modules, "services.gpu_remote_inference", gri)
    monkeypatch.setattr(services, "gpu_remote_inference", gri, raising=False)

    fri = types.ModuleType("services.face_remote_inference")
    fri.enabled = lambda: False
    monkeypatch.setitem(sys.modules, "services.face_remote_inference", fri)
    monkeypatch.setattr(services, "face_remote_inference", fri, raising=False)

    odp = types.ModuleType("services.ondemand_pipeline")
    odp._load_tagging_image = lambda *a, **kw: (None, "thumbnail_hits")
    odp._persist_remote_tag_batch = lambda dimension, items, **kw: None
    odp._remote_tag_pairs_batch = lambda images, workload, **kw: [[] for _ in images]
    odp._run_ram_tagger = lambda *a, **kw: None
    odp._run_wd_tagger = lambda *a, **kw: None
    odp._prepare_local_tag_input = lambda *a, **kw: SimpleNamespace(close=lambda: None)
    odp._crop_face_to_blob = lambda *a, **kw: b"crop-jpeg"
    monkeypatch.setitem(sys.modules, "services.ondemand_pipeline", odp)
    monkeypatch.setattr(services, "ondemand_pipeline", odp, raising=False)
    return gri, fri, odp


@pytest.fixture(autouse=True)
def _isolated_converge_env(tmp_path, monkeypatch):
    import config
    from services import converge_run, signature_store

    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    src_dir = tmp_path / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir))
    monkeypatch.setattr(config, "SOURCE_DIR", str(src_dir))
    monkeypatch.setattr(config, "DATABASE_PATH", str(db_dir / "files.db"))
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", str(db_dir / "thumbnails.db"))
    monkeypatch.setattr(config, "FACES_DB_PATH", str(db_dir / "faces.db"))
    monkeypatch.setattr(config, "COLORS_DB_PATH", str(db_dir / "colors.db"), raising=False)
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(db_dir / "settings.db"))
    monkeypatch.setattr(config, "ITOI_PARQUET_PATH", str(db_dir / "features.parquet"))
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(db_dir / "sig.db"))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(db_dir / "thumb_sig.db"),
        "tags_wd": str(db_dir / "tag_sig.db"),
        "tags_ram": str(db_dir / "tag_sig.db"),
        "scene": str(db_dir / "tag_sig.db"),
        "face": str(db_dir / "face_sig.db"),
        "search": str(db_dir / "search_sig.db"),
        "color": str(db_dir / "color_sig.db"),
    })
    signature_store.reset_schema_cache()

    converge_run._state.update(
        running=False, total=0, done=0, success=0, errors=0,
        current_dimension="", status_text="", per_dimension={},
        dimension_progress={}, faces_found=0,
        items_per_sec=0.0, eta_seconds=None,
        active_lanes={"hdd": None, "nvme_cpu": None, "nvme_gpu": None},
        cluster_telemetry={"mode": "local", "inflight_total": 0, "nodes": []},
        already_done=0, total_work=0, total_files=0, pending_total=0,
        dimension_done={}, dimension_pending={},
        thumb_prereq=0, consistency_ok=None, audit_report="", consistency={},
        error_summary={}, error_samples=[], fanout_successes={}, fatal_error=None,
        known_terminal_failures=0, search_index_vectors=0, search_stage_vectors=0,
        scene_telemetry_events=[], owner_task_id=None,
    )
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(
        converge_run,
        "_audit_face_completion",
        lambda universe_ids, current_signature: ({"healthy": True}, str(db_dir / "face_audit.json")),
    )
    monkeypatch.setattr(
        converge_run,
        "_audit_thumbnail_completion",
        lambda universe, current_signature: ({"healthy": True}, str(db_dir / "thumb_audit.json")),
    )
    monkeypatch.setattr(
        converge_run,
        "_thumbnail_present_file_ids",
        lambda universe: {int(fid) for fid in universe},
    )
    yield
    signature_store.reset_schema_cache()


# ── 1. Batched Lock-Free NVMe ThumbnailStore.load_many Prefetch ──────────────


def test_prefetched_media_inputs_batches_256_keys_without_lru_cache_thrash(tmp_path, monkeypatch):
    from services import converge_run
    from services.thumb_store import ThumbnailStore, make_thumbnail_key

    store = ThumbnailStore(str(tmp_path / "nvme_thumbs.db"), cache_size_mb=8)
    store.initialize()
    try:
        # Insert 600 thumbnails directly via SQLite so store._cache starts completely empty.
        conn = sqlite3.connect(store.db_path)
        try:
            conn.executemany(
                "INSERT INTO thumbnails (key, data, mime_type, size) VALUES (?, ?, 'image/avif', ?)",
                [(f"album/img_{i:04d}", f"thumb-bytes-{i}".encode("ascii"), len(f"thumb-bytes-{i}")) for i in range(1, 601)],
            )
            conn.commit()
        finally:
            conn.close()

        assert store._cache_bytes == 0
        load_many_calls = []
        orig_load_many = store.load_many

        def tracked_load_many(keys, *, populate_cache=True):
            load_many_calls.append((list(keys), populate_cache))
            return orig_load_many(keys, populate_cache=populate_cache)

        monkeypatch.setattr(store, "load_many", tracked_load_many)
        monkeypatch.setattr(
            store,
            "load",
            lambda _key: (_ for _ in ()).throw(AssertionError("serial store.load() must not be called")),
        )

        universe = {
            i: (f"X:/offline/img_{i:04d}.jpg", f"album\\img_{i:04d}.jpg", ".jpg", "image")
            for i in range(1, 601)
        }
        # Add edge-case entries: missing metadata, empty relative_path, and missing thumbnail BLOB
        universe[602] = ("X:/offline/empty_rel.jpg", "", ".jpg", "image")
        universe[603] = ("X:/offline/missing_blob.jpg", "album/not_in_db.jpg", ".jpg", "image")

        out = list(
            converge_run._iter_prefetched_media_inputs(
                range(1, 604),
                universe,
                store,
                should_stop=lambda: False,
                chunk_size=256,
            )
        )

        # 603 total items -> chunks of 256, 256, and 91 (89 valid keys in chunk 3)
        assert [len(keys) for keys, _pop in load_many_calls] == [256, 256, 89]
        assert all(pop is False for _keys, pop in load_many_calls)
        assert store._cache_bytes == 0 and len(store._cache) == 0

        assert len(out) == 603
        for idx in range(600):
            fid, _meta, payload, is_thumb = out[idx]
            assert fid == idx + 1
            assert payload == f"thumb-bytes-{fid}".encode("ascii")
            assert is_thumb is True

        # 601: missing metadata, 602: empty key, 603: missing blob
        for idx in (600, 601, 602):
            _fid, _meta, exc, is_thumb = out[idx]
            assert isinstance(exc, FileNotFoundError)
            assert is_thumb is True
    finally:
        store.close()


def test_tag_color_and_scene_wire_prefetched_load_many_and_preserve_fallback(tmp_path, monkeypatch):
    from models import database
    from services import converge_run, signature_store, signatures, thumb_store
    from services.thumb_store import ThumbnailStore

    rc = _install_mock_remote_compute(monkeypatch)
    _gri, _fri, odp = _install_mock_ondemand_and_gpu_remote(monkeypatch)
    rc._policy["mode"] = "remote_preferred"
    rc._policy["remote_batch_size"] = 16

    store = ThumbnailStore(str(tmp_path / "shared_thumbs.db"), cache_size_mb=4)
    store.initialize()
    conn = sqlite3.connect(store.db_path)
    try:
        conn.executemany(
            "INSERT INTO thumbnails (key, data, mime_type, size) VALUES (?, ?, 'image/avif', 8)",
            [(f"dir/f_{i}", f"payload{i}".encode("ascii")) for i in range(1, 41)],
        )
        conn.commit()
    finally:
        conn.close()

    load_many_batches = []
    orig_load_many = store.load_many
    monkeypatch.setattr(
        store,
        "load_many",
        lambda keys, *, populate_cache=True: (
            load_many_batches.append((len(keys), populate_cache))
            or orig_load_many(keys, populate_cache=populate_cache)
        ),
    )
    monkeypatch.setattr(
        store,
        "load",
        lambda _k: (_ for _ in ()).throw(AssertionError("serial load forbidden")),
    )
    monkeypatch.setattr(thumb_store, "get_thumb_store", lambda: store)
    monkeypatch.setattr(converge_run, "_dimension_source", lambda _dim: "thumbnail")

    universe = {
        i: (f"X:/offline/f_{i}.jpg", f"dir/f_{i}.jpg", ".jpg", "image")
        for i in range(1, 41)
    }

    # 1) _run_tag_dimension remote + mid-stream fallback after 1st batch of 16
    persisted_wd = []
    monkeypatch.setattr(
        odp,
        "_persist_remote_tag_batch",
        lambda _dim, items, **kw: persisted_wd.extend(fid for fid, _ in items),
    )
    wd_calls = {"n": 0}

    def fake_infer_ai(payloads, workloads, extensions=None):
        if workloads == ["wd"]:
            wd_calls["n"] += 1
            if wd_calls["n"] == 2:
                raise rc.RemoteComputeUnavailable("worker rebooting")
            return [{"wd": {"tags": [{"name": "1girl", "score": 0.92}]}} for _ in payloads]
        if workloads == ["scene"]:
            return [{
                "scene": {
                    "scenes": [{"name": f"sc_{k}", "score": 0.5} for k in range(25)]
                }
            } for _ in payloads]
        raise AssertionError(f"unexpected workloads: {workloads}")

    rc.remote_infer_ai = fake_infer_ai
    local_wd_fids = []
    monkeypatch.setattr(
        odp, "_run_wd_tagger", lambda fid, *_a, **_kw: local_wd_fids.append(fid)
    )

    st_wd = {
        "running": True, "done": 0, "success": 0, "errors": 0,
        "dimension_progress": {"tags_wd": {"total": 40, "done": 0, "success": 0, "errors": 0}},
    }
    converge_run._run_tag_dimension("tags_wd", list(range(1, 41)), universe, st_wd)
    # 16 persisted remotely + exact 24 remaining fell back locally (0 lost despite 40 prefetched!)
    assert persisted_wd == list(range(1, 17))
    assert local_wd_fids == list(range(17, 41))
    assert st_wd["done"] == 40 and st_wd["success"] == 40 and st_wd["errors"] == 0
    assert st_wd["dimension_progress"]["tags_wd"] == {"total": 40, "done": 40, "success": 40, "errors": 0}

    # 2) _run_scene_dimension remote with prefetched load_many
    scene_persisted = []
    monkeypatch.setattr(
        converge_run,
        "_persist_remote_scene_batch",
        lambda items, _sig, **_kw: scene_persisted.extend(fid for fid, _ in items) or [f for f, _ in items],
    )
    st_sc = {
        "running": True, "done": 0, "success": 0, "errors": 0,
        "dimension_progress": {"scene": {"total": 40, "done": 0, "success": 0, "errors": 0}},
    }
    converge_run._run_scene_dimension(list(range(1, 41)), universe, st_sc)
    assert scene_persisted == list(range(1, 41))
    assert st_sc["dimension_progress"]["scene"] == {"total": 40, "done": 40, "success": 40, "errors": 0}

    # 3) Local _run_color_dimension with batched load_many + terminal decode failure recording
    rc._policy["mode"] = "local"
    colors_engine = create_engine("sqlite:///" + str(tmp_path / "colors.db"))
    database.ColorsBase.metadata.create_all(colors_engine)
    monkeypatch.setattr(database, "get_colors_session", sessionmaker(bind=colors_engine))

    fake_color_mod = types.ModuleType("services.color_extract")

    class UnidentifiedImageError(OSError):
        pass

    def fake_extract_colors(src):
        assert isinstance(src, bytes)
        if src == b"payload5":
            raise UnidentifiedImageError("corrupt image bytes")
        return '[{"hex":"#112233","h":210,"s":50,"l":13,"pct":100}]'

    fake_color_mod.extract_convergence_colors = fake_extract_colors
    fake_color_mod.init_color_process = lambda: None
    monkeypatch.setitem(sys.modules, "services.color_extract", fake_color_mod)
    monkeypatch.setattr(converge_run, "_color_worker_count", lambda _c: 1)

    st_col = {
        "running": True, "done": 0, "success": 0, "errors": 0,
        "dimension_progress": {"color": {"total": 10, "done": 0, "success": 0, "errors": 0}},
    }
    converge_run._run_color_dimension(list(range(1, 11)), universe, st_col)
    assert st_col["done"] == 10 and st_col["success"] == 9 and st_col["errors"] == 1
    assert st_col["dimension_progress"]["color"] == {"total": 10, "done": 10, "success": 9, "errors": 1}
    # File 5 recorded as terminal failure in artifact_failure, NOT false signature in artifact_sig
    assert signature_store.get_signature(5, "color") is None
    assert 5 in signature_store.current_failure_file_ids("color", signatures.color_signature())
    assert all(pop is False for _cnt, pop in load_many_batches)

    store.close()
    colors_engine.dispose()


# ── 2. Batched Face Persistence + Fused ["face", "search"] Remote Fanout ─────


def test_persist_remote_face_batch_single_sqlite_commit_person_resync_and_faces_found(tmp_path, monkeypatch):
    from models import database
    from models.database import Face, FaceScan, FacesBase, Person
    from services import converge_run, signature_store

    faces_engine = create_engine("sqlite:///" + str(tmp_path / "faces_batch.db"))
    FacesBase.metadata.create_all(faces_engine)
    SessionLocal = sessionmaker(bind=faces_engine)

    # Seed an existing Person linked to file_id=1 so resync is exercised
    seed_s = SessionLocal()
    try:
        emb0 = np.ones(512, dtype=np.float32).tobytes()
        person = Person(name="TestPerson", face_count=2)
        seed_s.add(person)
        seed_s.flush()
        f_old1 = Face(file_id=1, person_id=person.id, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10, det_score=0.95, embedding=emb0)
        f_old99 = Face(file_id=99, person_id=person.id, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10, det_score=0.80, embedding=emb0)
        seed_s.add_all([f_old1, f_old99])
        seed_s.flush()
        person.cover_face_id = f_old1.id
        person_id = person.id
        keep_face_id = f_old99.id
        seed_s.commit()
    finally:
        seed_s.close()

    commit_calls = []

    def tracked_faces_session():
        s = SessionLocal()
        orig_commit = s.commit
        s.commit = lambda: (commit_calls.append(1), orig_commit())[1]
        return s

    monkeypatch.setattr(database, "get_faces_session", tracked_faces_session)

    emb_b64 = base64.b64encode(np.full(512, 0.25, dtype=np.float32).tobytes()).decode("ascii")
    crop_b64 = base64.b64encode(b"jpeg-crop-bytes").decode("ascii")
    items_with_faces = [
        (1, [
            {"bbox": [10, 20, 50, 60], "det_score": 0.91, "embedding_b64": emb_b64, "crop_b64": crop_b64, "age": 24, "gender": "F"},
            {"bbox": [70, 20, 110, 60], "det_score": 0.88, "embedding_b64": emb_b64, "crop_b64": crop_b64, "age": 26, "gender": "M"},
        ]),
        (2, []),  # 0-face image
        (3, [
            {"bbox": [5, 5, 45, 45], "det_score": 0.97, "embedding_b64": emb_b64, "crop_b64": crop_b64, "age": 30, "gender": "F"},
        ]),
    ]
    state = {"faces_found": 0}
    total_faces = converge_run._persist_remote_face_batch(items_with_faces, "face-sig-v1", state)

    assert total_faces == 3
    assert state["faces_found"] == 3
    assert len(commit_calls) == 1  # Strictly ONE SQLite commit for the entire batch!

    verify_s = SessionLocal()
    try:
        assert verify_s.query(Face).filter(Face.file_id == 1).count() == 2
        assert verify_s.query(Face).filter(Face.file_id == 2).count() == 0
        assert verify_s.query(Face).filter(Face.file_id == 3).count() == 1
        scans = {row.file_id: row.face_count for row in verify_s.query(FaceScan).all()}
        assert scans == {1: 2, 2: 0, 3: 1}
        refreshed_person = verify_s.get(Person, person_id)
        assert refreshed_person.face_count == 1
        assert refreshed_person.cover_face_id == keep_face_id
    finally:
        verify_s.close()
        faces_engine.dispose()

    for fid in (1, 2, 3):
        assert signature_store.get_signature(fid, "face") == "face-sig-v1"


def test_read_once_fanout_fuses_face_and_search_and_batches_face_only(tmp_path, monkeypatch):
    from models import database
    from models.database import Face, FaceScan, FacesBase
    from services import converge_run, signature_store, thumbnail_persistence

    rc = _install_mock_remote_compute(monkeypatch)
    _install_mock_ondemand_and_gpu_remote(monkeypatch)
    rc._policy["mode"] = "remote_only"
    rc._policy["remote_batch_size"] = 32
    rc._cluster_capacity = 1  # deterministic single batch worker per queue

    faces_engine = create_engine("sqlite:///" + str(tmp_path / "fanout_faces.db"))
    FacesBase.metadata.create_all(faces_engine)
    monkeypatch.setattr(database, "get_faces_session", sessionmaker(bind=faces_engine))

    src_dir = tmp_path / "fanout_src"
    src_dir.mkdir()
    universe = {}
    for fid in range(1, 11):
        p = src_dir / f"img_{fid:02d}.jpg"
        p.write_bytes(f"raw-jpeg-{fid}".encode("ascii"))
        universe[fid] = (str(p), f"img_{fid:02d}.jpg", ".jpg", "image")

    ai_requests = []
    req_lock = threading.Lock()
    vec_b64 = base64.b64encode(np.linspace(0.1, 1.0, 16, dtype=np.float32).tobytes()).decode("ascii")
    face_emb_b64 = base64.b64encode(np.ones(512, dtype=np.float32).tobytes()).decode("ascii")

    def fake_remote_infer_ai(payloads, workloads, extensions=None):
        with req_lock:
            ai_requests.append((list(workloads), list(payloads), list(extensions or [])))
        out = []
        for _ in payloads:
            entry = {}
            if "face" in workloads:
                entry["face"] = {
                    "faces": [{
                        "bbox": [1, 2, 20, 30],
                        "det_score": 0.93,
                        "embedding_b64": face_emb_b64,
                        "crop_b64": "",
                        "age": 22,
                        "gender": "F",
                    }]
                }
            if "search" in workloads:
                entry["search"] = {"embedding_b64": vec_b64}
            out.append(entry)
        return out

    rc.remote_infer_ai = fake_remote_infer_ai

    monkeypatch.setattr(
        converge_run,
        "_fanout_thumbnail_from_bytes",
        lambda fid, meta, fb, sig: {"success": True, "orig_width": 100, "orig_height": 100, "relative_path": meta[1]},
    )
    monkeypatch.setattr(
        thumbnail_persistence,
        "persist_thumbnail_batch",
        lambda rows, results, sig: (
            signature_store.record_signatures_batch([(r["file_id"], "thumbnail", sig) for r in rows]),
            {"success_count": len(results), "failed_count": 0},
        )[1],
    )

    committed_search = []

    class FakeSearchCommitBuffer:
        stage = None

        def accept(self, rows):
            committed_search.extend((fid, rel) for fid, rel, _vec in rows)
            return [(fid, rel) for fid, rel, _vec in rows]

        def flush(self):
            return []

    state = {
        "running": True,
        "done": 0,
        "success": 0,
        "errors": 0,
        "faces_found": 0,
        "per_dimension": {"thumbnail": 10, "face": 10, "search": 6},
        "dimension_progress": {
            "thumbnail": {"total": 10, "done": 0, "success": 0, "errors": 0},
            "face": {"total": 10, "done": 0, "success": 0, "errors": 0},
            "search": {"total": 6, "done": 0, "success": 0, "errors": 0},
        },
    }

    # Files 1..6 need BOTH face + search; files 7..10 need face ONLY!
    converge_run._run_read_once_fanout(
        ordered_ids=list(range(1, 11)),
        universe=universe,
        state=state,
        thumbnail_ids=set(range(1, 11)),
        face_ids=set(range(1, 11)),
        search_ids=set(range(1, 7)),
        thumb_sig="tsig",
        face_sig="fsig",
        search_sig="ssig",
        search_commit_buffer=FakeSearchCommitBuffer(),
    )

    fused_calls = [req for req in ai_requests if req[0] == ["face", "search"]]
    face_only_calls = [req for req in ai_requests if req[0] == ["face"]]
    search_only_calls = [req for req in ai_requests if req[0] == ["search"]]

    # Files 1..6 fused into ONE ["face", "search"] call; files 7..10 batched into ONE ["face"] call!
    assert len(fused_calls) == 1 and len(fused_calls[0][1]) == 6
    assert len(face_only_calls) == 1 and len(face_only_calls[0][1]) == 4
    assert search_only_calls == []

    assert state["done"] == 26 and state["success"] == 26 and state["errors"] == 0
    assert state["faces_found"] == 10
    assert state["dimension_progress"] == {
        "thumbnail": {"total": 10, "done": 10, "success": 10, "errors": 0},
        "face": {"total": 10, "done": 10, "success": 10, "errors": 0},
        "search": {"total": 6, "done": 6, "success": 6, "errors": 0},
    }
    assert sorted(fid for fid, _rel in committed_search) == [1, 2, 3, 4, 5, 6]
    assert signature_store.current_file_ids("face", "fsig") == set(range(1, 11))
    assert signature_store.current_file_ids("search", "ssig") == set(range(1, 7))

    s = sessionmaker(bind=faces_engine)()
    try:
        assert s.query(Face).count() == 10
        assert s.query(FaceScan).count() == 10
    finally:
        s.close()
        faces_engine.dispose()


def test_read_once_fanout_remote_search_unavailable_falls_back_locally(tmp_path, monkeypatch):
    from services import converge_run, signature_store

    rc = _install_mock_remote_compute(monkeypatch)
    _install_mock_ondemand_and_gpu_remote(monkeypatch)
    rc._policy["mode"] = "remote_preferred"

    def fail_remote(*_a, **_kw):
        raise rc.RemoteComputeUnavailable("workers temporarily unreachable")

    rc.remote_infer_ai = fail_remote

    src_dir = tmp_path / "fallback_src"
    src_dir.mkdir()
    universe = {}
    for fid in (1, 2, 3):
        p = src_dir / f"{fid}.jpg"
        p.write_bytes(b"\xff\xd8\xff\xe0synthetic")
        universe[fid] = (str(p), f"{fid}.jpg", ".jpg", "image")

    fake_img_search = types.ModuleType("services.image_search")

    class SearchModelUnavailable(RuntimeError):
        pass

    fake_img_search.SearchModelUnavailable = SearchModelUnavailable
    fake_img_search.get_search_engine = lambda: SimpleNamespace()
    monkeypatch.setitem(sys.modules, "services.image_search", fake_img_search)

    monkeypatch.setattr(converge_run, "_encoding_search_engine", lambda: SimpleNamespace())
    monkeypatch.setattr(converge_run, "_prepare_search_tensor", lambda _eng, fb: fb)
    monkeypatch.setattr(
        converge_run,
        "_forward_search_tensor",
        lambda _eng, _prep: np.ones(8, dtype=np.float32),
    )

    class FakeSearchCommitBuffer:
        stage = None

        def accept(self, rows):
            return [(fid, rel) for fid, rel, _vec in rows]

        def flush(self):
            return []

    state = {
        "running": True, "done": 0, "success": 0, "errors": 0, "fatal_error": None,
        "dimension_progress": {"search": {"total": 3, "done": 0, "success": 0, "errors": 0}},
    }
    converge_run._run_read_once_fanout(
        ordered_ids=[1, 2, 3],
        universe=universe,
        state=state,
        thumbnail_ids=set(),
        face_ids=set(),
        search_ids={1, 2, 3},
        thumb_sig="t",
        face_sig="f",
        search_sig="s-fallback",
        search_commit_buffer=FakeSearchCommitBuffer(),
    )

    assert state["fatal_error"] is None
    assert state["done"] == 3 and state["success"] == 3 and state["errors"] == 0
    assert signature_store.current_file_ids("search", "s-fallback") == {1, 2, 3}


# ── 3. Bottleneck-Aware 3-Lane Parallel Pipeline Scheduler ───────────────────


def test_three_lane_parallel_scheduler_starts_ready_nvme_lanes_at_t0_and_runs_tail_after_thumbnails(
    tmp_path, monkeypatch
):
    from services import converge_run, disk_guard, signature_store, signatures

    rc = _install_mock_remote_compute(monkeypatch)
    _install_mock_ondemand_and_gpu_remote(monkeypatch)
    rc._policy["mode"] = "remote_only"
    rc._cluster_capacity = 5

    # Track disk_guard startup calls
    guard_calls = []
    orig_ensure = disk_guard.ensure_project_temp_dir
    orig_prune = disk_guard.prune_stale_temp_files
    monkeypatch.setattr(
        disk_guard,
        "ensure_project_temp_dir",
        lambda *a, **kw: (guard_calls.append("ensure"), orig_ensure(*a, **kw))[1],
    )
    monkeypatch.setattr(
        disk_guard,
        "prune_stale_temp_files",
        lambda *a, **kw: (guard_calls.append("prune"), orig_prune(*a, **kw))[1],
    )

    # Universe of 4 files: files {1, 2} ALREADY have current thumbnails; files {3, 4} need thumb_regen!
    universe = {
        i: (str(tmp_path / f"img_{i}.jpg"), f"img_{i}.jpg", ".jpg", "image")
        for i in (1, 2, 3, 4)
    }
    for p, *_ in universe.values():
        with open(p, "wb") as fh:
            fh.write(b"fake-jpg")

    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: dict(universe))
    monkeypatch.setattr(converge_run, "_thumbnail_present_file_ids", lambda _u: {1, 2})

    cur = signatures.current_signatures()
    for fid in (1, 2):
        signature_store.record_signature(fid, "thumbnail", cur["thumbnail"])

    # Stub search index / staging store so run_convergence doesn't load FAISS/PyTorch
    fake_sis = types.ModuleType("services.search_index_store")
    fake_sis.load_current_index = lambda *_a: (SimpleNamespace(ntotal=0), {"format": 2})
    fake_sis.load_current_manifest = lambda *_a: (None, None)
    fake_sis.current_vector_store_path = lambda *_a: None
    monkeypatch.setitem(sys.modules, "services.search_index_store", fake_sis)

    fake_sap = types.ModuleType("services.search_artifact_publish")
    fake_sap.resume_pending_recycle = lambda *_a: None
    monkeypatch.setitem(sys.modules, "services.search_artifact_publish", fake_sap)

    fake_sfs = types.ModuleType("services.search_feature_store")

    class SearchFeatureStageError(RuntimeError):
        pass

    class SearchFeatureCommitBuffer:
        stage = None

        def __init__(self, *_a, **_kw):
            pass

        def flush(self):
            return []

        def close(self):
            pass

    fake_sfs.SearchFeatureStageError = SearchFeatureStageError
    fake_sfs.SearchFeatureCommitBuffer = SearchFeatureCommitBuffer
    monkeypatch.setitem(sys.modules, "services.search_feature_store", fake_sfs)

    fake_ssp = types.ModuleType("services.search_source_policy")
    fake_ssp.terminal_source_exceptions = lambda *_a: {}
    monkeypatch.setitem(sys.modules, "services.search_source_policy", fake_ssp)

    monkeypatch.setattr(
        converge_run,
        "_publish_search_commit_buffer",
        lambda *_a, **_kw: {"vector_count": 4, "source_excluded_count": 0},
    )

    # 3-party barrier proving Lane 1 (hdd), Lane 2 (nvme_cpu ready), and Lane 3 (nvme_gpu ready)
    # all execute concurrently at T=0s BEFORE Lane 1 finishes thumbnail generation!
    t0_barrier = threading.Barrier(3, timeout=4.0)
    t0_snap_barrier = threading.Barrier(3, timeout=4.0)
    events_lock = threading.Lock()
    timeline = []
    observed_mid_lanes = {}
    observed_lane3_caps = []

    def fake_fanout(ordered_ids, _uni, state, **kwargs):
        with events_lock:
            timeline.append(("hdd_fanout_enter", list(ordered_ids)))
        t0_barrier.wait()
        snap = converge_run.get_state()
        observed_mid_lanes.update(snap["active_lanes"])
        t0_snap_barrier.wait()
        time.sleep(0.05)  # Keep HDD GPU active while Lane 3 ready work checks concurrency cap
        # Record new thumbnails for {3, 4}
        signature_store.record_signatures_batch([
            (fid, "thumbnail", kwargs["thumb_sig"]) for fid in kwargs["thumbnail_ids"]
        ])
        n_work = len(kwargs["thumbnail_ids"]) + len(kwargs["face_ids"]) + len(kwargs["search_ids"])
        with converge_run._lock:
            state["done"] += n_work
            state["success"] += n_work
            state["faces_found"] += 5
            converge_run._bump_dimension_progress_locked(
                state, "thumbnail", done=len(kwargs["thumbnail_ids"]), success=len(kwargs["thumbnail_ids"])
            )
            converge_run._bump_dimension_progress_locked(
                state, "face", done=len(kwargs["face_ids"]), success=len(kwargs["face_ids"])
            )
            converge_run._bump_dimension_progress_locked(
                state, "search", done=len(kwargs["search_ids"]), success=len(kwargs["search_ids"])
            )
        with events_lock:
            timeline.append(("hdd_fanout_exit", list(kwargs["thumbnail_ids"])))

    def fake_color(file_ids, _uni, state):
        fids = list(file_ids)
        with events_lock:
            timeline.append(("color", fids))
        if fids == [1, 2]:
            t0_barrier.wait()
            t0_snap_barrier.wait()
        with converge_run._lock:
            state["done"] += len(fids)
            state["success"] += len(fids)
            converge_run._bump_dimension_progress_locked(state, "color", done=len(fids), success=len(fids))

    def fake_tag(dimension, file_ids, _uni, state):
        fids = list(file_ids)
        wl = "wd" if dimension == "tags_wd" else "ram"
        pipe = converge_run._resolve_lane_remote_pipeline_settings(wl)
        with events_lock:
            timeline.append((dimension, fids))
            observed_lane3_caps.append((dimension, tuple(fids), pipe["concurrency"]))
        if dimension == "tags_wd" and fids == [1, 2]:
            t0_barrier.wait()
            t0_snap_barrier.wait()
        with converge_run._lock:
            state["done"] += len(fids)
            state["success"] += len(fids)
            converge_run._bump_dimension_progress_locked(state, dimension, done=len(fids), success=len(fids))

    def fake_scene(file_ids, _uni, state, batch_size=None, scene_performance_telemetry=False):
        fids = list(file_ids)
        pipe = converge_run._resolve_lane_remote_pipeline_settings("scene")
        with events_lock:
            timeline.append(("scene", fids))
            observed_lane3_caps.append(("scene", tuple(fids), pipe["concurrency"]))
        with converge_run._lock:
            state["done"] += len(fids)
            state["success"] += len(fids)
            converge_run._bump_dimension_progress_locked(state, "scene", done=len(fids), success=len(fids))

    monkeypatch.setattr(converge_run, "_run_read_once_fanout", fake_fanout)
    monkeypatch.setattr(converge_run, "_run_color_dimension", fake_color)
    monkeypatch.setattr(converge_run, "_run_tag_dimension", fake_tag)
    monkeypatch.setattr(converge_run, "_run_scene_dimension", fake_scene)
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda _dim: None)

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {
            "thumbnail": "stale_missing",
            "color": "stale_missing",
            "search": "stale_missing",
            "face": "stale_missing",
            "tags_wd": "stale_missing",
            "tags_ram": "stale_missing",
            "scene": "stale_missing",
        },
        source_read_mode="read-once-fanout",
    )

    # 1. disk_guard temp setup + stale pruning ran at convergence start
    assert guard_calls == ["ensure", "prune"]

    # 2. At T=0s, all 3 hardware lanes were active simultaneously
    assert observed_mid_lanes["hdd"] == "read-once-fanout"
    assert observed_mid_lanes["nvme_cpu"] == "color"
    assert observed_mid_lanes["nvme_gpu"] == "tags_wd"

    # 3. Ready items [1, 2] started before HDD fanout exited; tail items [3, 4] ran strictly AFTER hdd_fanout_exit!
    fanout_exit_idx = timeline.index(("hdd_fanout_exit", [3, 4]))
    assert timeline.index(("color", [1, 2])) < fanout_exit_idx
    assert timeline.index(("tags_wd", [1, 2])) < fanout_exit_idx
    assert timeline.index(("color", [3, 4])) > fanout_exit_idx
    assert timeline.index(("tags_wd", [3, 4])) > fanout_exit_idx
    assert timeline.index(("tags_ram", [3, 4])) > timeline.index(("tags_wd", [3, 4]))
    assert timeline.index(("scene", [3, 4])) > timeline.index(("tags_ram", [3, 4]))

    # 4. Lane 3 dynamically capped concurrency (=5) while HDD GPU was active, and uncapped (=10) once HDD GPU finished!
    cap_map = {(dim, fids): conc for dim, fids, conc in observed_lane3_caps}
    assert cap_map[("tags_wd", (1, 2))] == 5
    assert cap_map[("tags_wd", (3, 4))] == 10
    assert cap_map[("tags_ram", (3, 4))] == 10
    assert cap_map[("scene", (3, 4))] == 10

    # 5. Backward-compatible per_dimension (ints) + new dimension_progress (dicts) + telemetry
    final = converge_run.get_state()
    assert final["fatal_error"] is None
    assert final["errors"] == 0
    assert final["total"] == 2 + 4 * 6  # 2 thumbnails + 4*6 other dimensions = 26
    assert final["done"] == 26 and final["success"] == 26
    assert final["faces_found"] == 5
    assert all(isinstance(v, int) for v in final["per_dimension"].values())
    assert final["per_dimension"]["thumbnail"] == 2
    assert final["per_dimension"]["color"] == 4
    assert final["dimension_progress"] == {
        "thumbnail": {"total": 2, "done": 2, "success": 2, "errors": 0},
        "color": {"total": 4, "done": 4, "success": 4, "errors": 0},
        "search": {"total": 4, "done": 4, "success": 4, "errors": 0},
        "face": {"total": 4, "done": 4, "success": 4, "errors": 0},
        "tags_wd": {"total": 4, "done": 4, "success": 4, "errors": 0},
        "tags_ram": {"total": 4, "done": 4, "success": 4, "errors": 0},
        "scene": {"total": 4, "done": 4, "success": 4, "errors": 0},
    }
    assert final["active_lanes"] == {"hdd": None, "nvme_cpu": None, "nvme_gpu": None}
    assert final["eta_seconds"] == 0
    assert isinstance(final["items_per_sec"], float) and final["items_per_sec"] > 0.0
    assert final["cluster_telemetry"]["inflight_total"] == 3


def test_three_lane_scheduler_skips_tail_dependents_when_thumbnail_fails_and_closes_accounting(
    tmp_path, monkeypatch
):
    from services import converge_run, signature_store

    _install_mock_remote_compute(monkeypatch)
    _install_mock_ondemand_and_gpu_remote(monkeypatch)

    universe = {
        3: (str(tmp_path / "ok.jpg"), "ok.jpg", ".jpg", "image"),
        4: (str(tmp_path / "corrupt.jpg"), "corrupt.jpg", ".jpg", "image"),
    }
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: dict(universe))
    monkeypatch.setattr(converge_run, "_thumbnail_present_file_ids", lambda _u: set())

    def fake_regen_thumbs(_fids, _uni, thumb_sig, state):
        # File 3 succeeds, file 4 fails terminally!
        signature_store.record_signature(3, "thumbnail", thumb_sig)
        signature_store.record_failures_batch([{
            "file_id": 4,
            "dimension": "thumbnail",
            "signature": thumb_sig,
            "error_code": "corrupt_image",
            "failure_stage": "decode",
            "failure_class": "source",
            "reason_key": "corrupt_image",
            "reason_text": "Corrupt header",
            "retry_disposition": "skip_until_source_or_config_changes",
            "diagnostic_version": 1,
        }])
        with converge_run._lock:
            state["done"] += 2
            state["success"] += 1
            state["errors"] += 1
            converge_run._bump_dimension_progress_locked(state, "thumbnail", done=2, success=1, errors=1)

    color_seen = []
    wd_seen = []

    def fake_color(fids, _uni, state):
        color_seen.extend(fids)
        with converge_run._lock:
            state["done"] += len(fids)
            state["success"] += len(fids)
            converge_run._bump_dimension_progress_locked(state, "color", done=len(fids), success=len(fids))

    def fake_wd(dim, fids, _uni, state):
        wd_seen.extend((dim, fid) for fid in fids)
        with converge_run._lock:
            state["done"] += len(fids)
            state["success"] += len(fids)
            converge_run._bump_dimension_progress_locked(state, dim, done=len(fids), success=len(fids))

    monkeypatch.setattr(converge_run, "_regen_thumbnails", fake_regen_thumbs)
    monkeypatch.setattr(converge_run, "_run_color_dimension", fake_color)
    monkeypatch.setattr(converge_run, "_run_tag_dimension", fake_wd)
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda _dim: None)

    converge_run._state["running"] = True
    converge_run.run_convergence({
        "thumbnail": "stale_missing",
        "color": "stale_missing",
        "tags_wd": "stale_missing",
    })

    # Only file 3 (whose thumbnail succeeded) entered color and tags_wd; file 4 was skipped & accounted!
    assert color_seen == [3]
    assert wd_seen == [("tags_wd", 3)]
    final = converge_run.get_state()
    assert final["total"] == 6
    assert final["done"] == 6
    assert final["success"] == 3
    assert final["errors"] == 3
    assert final["dimension_progress"]["color"] == {"total": 2, "done": 2, "success": 1, "errors": 1}
    assert final["dimension_progress"]["tags_wd"] == {"total": 2, "done": 2, "success": 1, "errors": 1}


# ── 4. Live Telemetry Bridge & CLI Controls ──────────────────────────────────


def test_live_telemetry_rate_eta_and_cli_command_center_owner_progress(monkeypatch):
    from services import cli_command_center as cc
    from services import converge_run

    rc = _install_mock_remote_compute(monkeypatch)
    rc._policy["mode"] = "remote_preferred"

    with converge_run._lock:
        converge_run._run_started_mono = time.monotonic() - 2.0
        converge_run._run_finished_mono = None
        converge_run._rate_samples.clear()
        converge_run._rate_samples.append((converge_run._run_started_mono, 0))
        converge_run._state.update(
            running=True,
            owner_task_id="cli-telemetry-99",
            total=100,
            done=40,
            success=39,
            errors=1,
            faces_found=17,
            active_lanes={"hdd": "read-once-fanout", "nvme_cpu": "color", "nvme_gpu": "tags_wd"},
            dimension_progress={"color": {"total": 50, "done": 20, "success": 20, "errors": 0}},
        )

    with cc._lock:
        monkeypatch.setattr(cc, "_tasks", {
            "cli-telemetry-99": {"key": "update_all", "_progress_reported": False}
        })

    progress = cc._owner_progress("cli-telemetry-99")
    assert progress is not None
    assert progress["faces_found"] == 17
    assert progress["active_lanes"] == {
        "hdd": "read-once-fanout", "nvme_cpu": "color", "nvme_gpu": "tags_wd"
    }
    assert progress["dimension_progress"]["color"]["done"] == 20
    assert 10.0 <= progress["items_per_sec"] <= 30.0
    assert isinstance(progress["eta_seconds"], int) and progress["eta_seconds"] > 0
    assert progress["cluster_telemetry"]["mode"] == "remote_preferred"
    assert len(progress["cluster_telemetry"]["nodes"]) == 2


def test_cli_remote_search_skips_torch_probe_and_exposes_scene_update_all_and_allow_lan_http(
    tmp_path, monkeypatch
):
    import cli
    import config
    from services import converge_run, worker_registry

    rc = _install_mock_remote_compute(monkeypatch)
    _install_mock_ondemand_and_gpu_remote(monkeypatch)

    # 1) Remote search active with targets -> returns True WITHOUT invoking local torch subprocess!
    rc._policy["mode"] = "remote_preferred"
    rc._targets = [{"node_id": "gpu-node-linux"}]
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *a, **kw: pytest.fail("local torch probe must be skipped when remote search is active"),
    )
    assert cli._search_runtime_is_safe(["search"]) is True

    # 2) remote_only -> returns True even if targets are not yet cached
    rc._policy["mode"] = "remote_only"
    rc._targets = []
    assert cli._search_runtime_is_safe(["search"]) is True

    # 3) remote_preferred with ZERO targets -> falls back to local torch probe
    rc._policy["mode"] = "remote_preferred"
    rc._targets = []
    probed = []
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda cmd, **kw: (probed.append(cmd), subprocess.CompletedProcess(cmd, 0, stdout="2.5.1", stderr=""))[1],
    )
    assert cli._search_runtime_is_safe(["search"]) is True
    assert len(probed) == 1

    # 4) cli.py task scene, task tags, and task update_all
    captured_tasks = []
    monkeypatch.setattr(
        converge_run,
        "start",
        lambda scopes, **kwargs: (captured_tasks.append((dict(scopes), kwargs)), True)[1],
    )
    monkeypatch.setattr(cli, "_wait_convergence", lambda _tid=None: 0)
    monkeypatch.setattr(cli, "_schedule_tag_stats_for_dimensions", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_schedule_tag_directory_index_for_dimensions", lambda *_a, **_kw: None)

    assert cli.main(["task", "scene"]) == 0
    assert cli.main(["task", "tags"]) == 0
    assert cli.main(["task", "update_all"]) == 0

    assert captured_tasks[0][0] == {"scene": "stale_missing"}
    assert captured_tasks[0][1]["source_read_mode"] is None
    assert captured_tasks[1][0] == {"tags_wd": "stale_missing", "tags_ram": "stale_missing"}
    assert captured_tasks[2][0] == {
        "thumbnail": "stale_missing",
        "color": "stale_missing",
        "search": "stale_missing",
        "face": "stale_missing",
        "tags_wd": "stale_missing",
        "tags_ram": "stale_missing",
        "scene": "stale_missing",
    }
    assert captured_tasks[2][1]["source_read_mode"] == "read-once-fanout"

    # 5) cli.py worker-node --allow-lan-http flag forwarding
    reg_calls = []
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(
        worker_registry,
        "register_node",
        lambda db_dir, nid, ep, tok, prio=100, *, allow_lan_http=None: (
            reg_calls.append((db_dir, nid, ep, tok, prio, allow_lan_http)),
            {"node_id": nid, "endpoint": ep, "priority": prio, "capabilities": {}},
        )[1],
    )

    rc_lan = cli.main([
        "worker-node",
        "--action", "register",
        "--node-id", "gpu-node-linux",
        "--endpoint", "http://192.168.1.20:8790",
        "--token-env", "GALLERY_WORKER_TOKEN",
        "--priority", "20",
        "--allow-lan-http",
    ])
    assert rc_lan == 0
    assert reg_calls[-1] == (
        str(tmp_path), "gpu-node-linux", "http://192.168.1.20:8790", "GALLERY_WORKER_TOKEN", 20, True
    )

    rc_https = cli.main([
        "worker-node",
        "--action", "register",
        "--node-id", "tls-worker",
        "--endpoint", "https://worker.local:8790",
        "--token-env", "GALLERY_WORKER_TOKEN",
    ])
    assert rc_https == 0
    assert reg_calls[-1] == (
        str(tmp_path), "tls-worker", "https://worker.local:8790", "GALLERY_WORKER_TOKEN", 100, None
    )


def test_fused_remote_nvme_gpu_slice_uploads_once_for_wd_ram_scene(monkeypatch):
    from services import converge_run, ondemand_pipeline, thumb_store

    rc = _install_mock_remote_compute(monkeypatch)
    _install_mock_ondemand_and_gpu_remote(monkeypatch)
    rc._policy["mode"] = "remote_preferred"

    infer_calls = []
    persisted_tags = []
    persisted_scenes = []

    def _fake_infer(payloads, workloads, *, extensions=None, model_spec=None):
        infer_calls.append((len(payloads), list(workloads)))
        scenes_25 = [{"name": f"sc_{i}", "score": 0.04} for i in range(25)]
        return [
            {
                "wd": {"tags": [{"name": "1girl", "score": 0.91}]},
                "ram": {"tags": [{"name": "portrait", "score": 0.88}]},
                "scene": {"scenes": scenes_25},
            }
            for _ in payloads
        ]

    rc.remote_infer_ai = _fake_infer

    class _FakeThumbStore:
        def load_many(self, keys, *, populate_cache=False):
            return {k: (b"fake-avif-bytes", "image/avif") for k in keys}

    monkeypatch.setattr(thumb_store, "get_thumb_store", lambda: _FakeThumbStore())
    monkeypatch.setattr(
        ondemand_pipeline,
        "_persist_remote_tag_batch",
        lambda dim, items: persisted_tags.append((dim, [fid for fid, _ in items])),
    )
    monkeypatch.setattr(
        converge_run,
        "_persist_remote_scene_batch",
        lambda items, sig: persisted_scenes.append((sig, [fid for fid, _ in items])),
    )

    universe = {i: (f"/lib/{i}.jpg", f"{i}.jpg", ".jpg", "image") for i in range(1, 11)}
    state = {
        "running": True,
        "done": 0,
        "success": 0,
        "errors": 0,
        "fatal_error": None,
        "dimension_progress": {
            "tags_wd": {"done": 0, "success": 0, "errors": 0},
            "tags_ram": {"done": 0, "success": 0, "errors": 0},
            "scene": {"done": 0, "success": 0, "errors": 0},
        },
    }
    handled = converge_run._run_fused_remote_nvme_gpu_slice(
        ["tags_wd", "tags_ram", "scene"],
        list(range(1, 11)),
        universe,
        state,
        "v2|scene|test",
    )

    # All 10 files uploaded ONCE with ["wd", "ram", "scene"] instead of 3 separate passes!
    assert sum(cnt for cnt, _ in infer_calls) == 10
    assert all(wls == ["wd", "ram", "scene"] for _, wls in infer_calls)
    assert handled == {
        "tags_wd": set(range(1, 11)),
        "tags_ram": set(range(1, 11)),
        "scene": set(range(1, 11)),
    }
    assert state["done"] == 30
    assert state["success"] == 30
    assert state["errors"] == 0
    assert len(persisted_scenes) == 1 and persisted_scenes[0][1] == list(range(1, 11))
