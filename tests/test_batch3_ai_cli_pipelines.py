# PURPOSE: Regression tests for Batch 3 fixes (AI pipelines, faces, thumbnails, search, LLM, CLI/converge, ops scripts).
# WHEN: Run after modifying any Batch 3 module.
# MAINTAIN: Pure-sync isolated tests only; never load real AI weights or touch production DBs/photos.
# DO NOT: Access database/f, database/photos, D:\Photos, F:\library, or network endpoints.
from __future__ import annotations

import asyncio
import contextlib
import importlib
import importlib.util
import io
import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def _run_coro_sync(coro):
    """Drive a coroutine to completion without creating an asyncio event loop (sandbox-safe)."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value
    finally:
        coro.close()


async def _inline_to_thread(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def _load_script_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ── 1. ondemand_pipeline ─────────────────────────────────────────────────────


def test_ondemand_detect_disguise_riff_avi_wav_vs_webp():
    from services.ondemand_pipeline import _detect_disguise

    avi_head = b"RIFF\x24\x00\x00\x00AVI LIST"
    wav_head = b"RIFF\x24\x00\x00\x00WAVEfmt "
    webp_head = b"RIFF\x24\x00\x00\x00WEBPVP8 "

    assert _detect_disguise(avi_head, ".avi") == (False, "")
    assert _detect_disguise(wav_head, ".wav") == (False, "")
    assert _detect_disguise(webp_head, ".webp") == (False, "")
    disguised, reason = _detect_disguise(webp_head, ".jpg")
    assert disguised is True
    assert ".webp" in reason and ".jpg" in reason


def test_ondemand_video_never_reads_full_file_into_ram(tmp_path, monkeypatch):
    from services import ondemand_pipeline, thumbnail

    video = tmp_path / "huge.avi"
    video.write_bytes(b"RIFF\x24\x00\x00\x00AVI " + b"\x00" * 4096)

    read_sizes = []
    real_open = open

    class TrackingFile:
        def __init__(self, fh):
            self._fh = fh

        def read(self, n=-1):
            read_sizes.append(n)
            return self._fh.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._fh.__exit__(*args)

    monkeypatch.setattr("builtins.open", lambda p, mode="r", *a, **kw: (
        TrackingFile(real_open(p, mode, *a, **kw))
        if str(p) == str(video) and "rb" in mode
        else real_open(p, mode, *a, **kw)
    ))

    seen_src_data = []
    monkeypatch.setattr(
        thumbnail,
        "generate_thumbnail",
        lambda abs_p, rel_p, ext, ft, src_data=None, **kw: (
            seen_src_data.append(src_data)
            or {"success": True, "orig_width": 1280, "orig_height": 720, "error_code": "", "diagnostic": {}, "metadata_error": ""}
        ),
    )

    res = ondemand_pipeline.process_file_ondemand(1, str(video), "huge.avi", ".avi", "video")
    assert res["success"] is True
    assert res["is_disguised"] == 0
    assert seen_src_data == [None]
    assert read_sizes and all(n > 0 and n <= 128 for n in read_sizes)


def test_ondemand_gpu_queue_bounded_no_bytes_and_checks_ram(monkeypatch):
    from services import ondemand_pipeline as pipeline

    with pipeline._gpu_lock:
        pipeline._gpu_queue.clear()
        pipeline._gpu_worker_running = True  # prevent spawning thread during inspection

    try:
        monkeypatch.setattr(pipeline, "_check_model_available", lambda name: name == "ram")
        assert pipeline._gpu_queue.maxlen == pipeline._GPU_QUEUE_MAXSIZE

        big_bytes = b"X" * 1024
        for i in range(pipeline._GPU_QUEUE_MAXSIZE + 20):
            pipeline._enqueue_async_tasks(i, f"img_{i}.jpg", "image", big_bytes)

        with pipeline._gpu_lock:
            assert len(pipeline._gpu_queue) == pipeline._GPU_QUEUE_MAXSIZE
            assert all(item[3] is None for item in pipeline._gpu_queue)
    finally:
        with pipeline._gpu_lock:
            pipeline._gpu_queue.clear()
            pipeline._gpu_worker_running = False


def test_ondemand_color_signature_not_recorded_when_persist_fails(tmp_path, monkeypatch):
    from services import ondemand_pipeline, signature_store, thumbnail

    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (32, 32), (200, 50, 50)).save(img_path, format="JPEG")

    monkeypatch.setattr(
        thumbnail,
        "generate_thumbnail",
        lambda *a, **kw: {"success": True, "orig_width": 32, "orig_height": 32, "error_code": "", "diagnostic": {}, "metadata_error": ""},
    )
    monkeypatch.setattr(ondemand_pipeline, "_extract_colors_from_image", lambda _img: '[{"hex":"#C83232"}]')
    monkeypatch.setattr(ondemand_pipeline, "_persist_file_color", lambda _fid, _c: False)
    monkeypatch.setattr(ondemand_pipeline, "_enqueue_async_tasks", lambda *a, **kw: None)

    sig_calls = []
    monkeypatch.setattr(signature_store, "record_signature", lambda *a, **kw: sig_calls.append(a))

    res = ondemand_pipeline.process_file_ondemand(9, str(img_path), "sample.jpg", ".jpg", "image")
    assert res["success"] is True
    assert res["colors_json"] == '[{"hex":"#C83232"}]'
    assert sig_calls == []


def test_ondemand_match_new_faces_does_not_double_count_person_face_count(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from models.database import FacesBase, Face, Person
    from services.ondemand_pipeline import _match_new_faces_to_persons

    engine = create_engine(f"sqlite:///{tmp_path / 'faces.db'}")
    FacesBase.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes()
        person = Person(name="Alice", face_count=1)
        session.add(person)
        session.flush()
        f1 = Face(file_id=1, person_id=person.id, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10,
                  det_score=0.95, embedding=emb)
        session.add(f1)
        session.flush()
        person.cover_face_id = f1.id

        f2 = Face(file_id=2, person_id=None, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10,
                  det_score=0.90, embedding=emb)
        session.add(f2)
        session.commit()

        _match_new_faces_to_persons(session, 2)
        session.refresh(person)
        session.refresh(f2)
        assert f2.person_id == person.id
        assert person.face_count == 2
    finally:
        session.close()
        engine.dispose()


def test_ondemand_clip_encoding_uses_idmap_add_with_ids_under_lock(tmp_path, monkeypatch):
    from services import image_search, ondemand_pipeline

    img_path = tmp_path / "clip.jpg"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(img_path, format="JPEG")

    added_ids = []

    class FakeIDMapIndex:
        d = 4
        ntotal = 1

        def add(self, _vec):
            raise AssertionError("must not call plain add() on IDMap index")

        def add_with_ids(self, vec, ids):
            added_ids.append((vec.shape, ids.tolist()))
            self.ntotal += len(ids)

    fake_faiss = SimpleNamespace(
        IndexIDMap=FakeIDMapIndex,
        IndexIDMap2=FakeIDMapIndex,
        normalize_L2=lambda arr: None,
    )

    class FakeTensor:
        def unsqueeze(self, _): return self
        def to(self, _): return self
        def norm(self, dim=-1, keepdim=True): return 1.0
        def __truediv__(self, _): return self
        def cpu(self): return self
        def numpy(self): return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    class FakeTorch:
        @staticmethod
        def no_grad():
            return _NoGrad()

    fake_engine = SimpleNamespace(
        _initialized=True,
        _model_type="clip",
        _device="cpu",
        _index_lock=threading.RLock(),
        _index_returns_file_ids=True,
        _clip_preprocess=lambda _img: FakeTensor(),
        _clip_model=SimpleNamespace(encode_image=lambda _t: FakeTensor()),
        index=FakeIDMapIndex(),
        file_mapping=[],
    )

    monkeypatch.setattr(image_search, "get_search_engine", lambda: fake_engine)
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)

    ondemand_pipeline._run_clip_encoding(42, str(img_path), None)
    assert added_ids == [((1, 4), [42])]
    assert fake_engine.file_mapping == []


# ── 2. jpeg_thumbnail_cache ──────────────────────────────────────────────────


def test_jpeg_thumbnail_cache_closes_connections_and_uses_posix_paths(tmp_path):
    from services.jpeg_thumbnail_cache import JpegThumbnailCache

    opened = []
    closed = []
    orig_connect = JpegThumbnailCache._connect

    class TrackedConn:
        def __init__(self, conn):
            self._conn = conn
            opened.append(conn)

        def __enter__(self):
            self._conn.__enter__()
            return self._conn

        def __exit__(self, *args):
            return self._conn.__exit__(*args)

        def close(self):
            closed.append(self._conn)
            return self._conn.close()

        def __getattr__(self, name):
            return getattr(self._conn, name)

    with patch.object(JpegThumbnailCache, "_connect", lambda self: TrackedConn(orig_connect(self))):
        cache = JpegThumbnailCache(
            tmp_path / "jcache",
            max_bytes=10 * 1024 * 1024,
            low_bytes=8 * 1024 * 1024,
            min_free_bytes=0,
            min_free_ratio=0.0,
            background_flush=False,
        )
        valid_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9"
        res1 = cache.get_or_create(b"fake-avif-1", lambda _d, _q: valid_jpeg)
        res2 = cache.get_or_create(b"fake-avif-1", lambda _d, _q: valid_jpeg)
        _stats = cache.stats()
        cache.close()

    assert res1.cache_hit is False
    assert res2.cache_hit is True
    assert len(opened) > 0
    assert len(opened) == len(closed)

    conn = sqlite3.connect(tmp_path / "jcache" / "index.sqlite3")
    try:
        rel_paths = [row[0] for row in conn.execute("SELECT relative_path FROM entries").fetchall()]
    finally:
        conn.close()
    assert len(rel_paths) == 1
    assert "\\" not in rel_paths[0]
    assert "/" in rel_paths[0]


# ── 3. Faces & P100 Worker ───────────────────────────────────────────────────


def test_face_service_rejects_self_merge_and_recluster_is_safe_on_failure(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import models.database as db_mod
    from models.database import FacesBase, Face, FaceScan, Person
    from services.face_recognition import FaceRecognitionService

    svc = FaceRecognitionService()
    with pytest.raises(ValueError, match="itself"):
        svc.merge_persons(5, 5)

    engine = create_engine(f"sqlite:///{tmp_path / 'faces.db'}")
    FacesBase.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(db_mod, "get_faces_session", Session)

    s = Session()
    try:
        emb1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes()
        emb2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32).tobytes()
        p = Person(name="Named Person", face_count=2)
        s.add(p)
        s.flush()
        f1 = Face(file_id=1, person_id=p.id, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10, det_score=0.9, embedding=emb1)
        f2 = Face(file_id=2, person_id=p.id, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10, det_score=0.8, embedding=emb2)
        s.add_all([f1, f2])
        s.add_all([
            FaceScan(file_id=1, signature="s", face_count=1, updated_at=1.0),
            FaceScan(file_id=2, signature="s", face_count=1, updated_at=1.0),
            FaceScan(file_id=3, signature="s", face_count=0, updated_at=1.0),
        ])
        s.commit()
    finally:
        s.close()

    # Verify get_stats counts FaceScan (3 scanned images including 0-face file 3), not just Face (2)
    class FakeFileSession:
        def query(self, _m): return self
        def filter_by(self, **_kw): return self
        def count(self): return 5
        def close(self): pass

    monkeypatch.setattr(db_mod, "get_session", lambda: FakeFileSession())
    stats = svc.get_stats()
    assert stats["scanned_images"] == 3
    assert stats["pending_images"] == 2

    # Inject clustering failure -> existing Person must NOT be wiped
    import sklearn.cluster
    monkeypatch.setattr(sklearn.cluster, "DBSCAN", lambda **kw: (_ for _ in ()).throw(RuntimeError("cluster boom")))
    with pytest.raises(RuntimeError, match="cluster boom"):
        svc.recluster()

    s2 = Session()
    try:
        persons = s2.query(Person).all()
        assert len(persons) == 1
        assert persons[0].name == "Named Person"
    finally:
        s2.close()
        engine.dispose()


def test_routes_faces_validation_and_config_persistence(tmp_path, monkeypatch):
    import config
    from fastapi import HTTPException
    from routes import faces

    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "settings.db"))
    monkeypatch.setattr(asyncio, "to_thread", _inline_to_thread)

    # Blank / whitespace person name -> 422
    with pytest.raises(HTTPException) as exc:
        _run_coro_sync(faces.update_person(1, faces.PersonUpdate(name="   ")))
    assert exc.value.status_code == 422

    # Invalid face config -> 422
    with pytest.raises(HTTPException) as exc2:
        _run_coro_sync(faces.update_face_config(faces.FaceConfigUpdate(cluster_thresh=1.5)))
    assert exc2.value.status_code == 422

    # Valid face config -> persisted in settings_store
    saved = _run_coro_sync(faces.update_face_config(faces.FaceConfigUpdate(cluster_thresh=0.62, min_samples=3)))
    assert saved["cluster_thresh"] == pytest.approx(0.62)
    assert saved["min_samples"] == 3
    loaded = _run_coro_sync(faces.get_face_config())
    assert loaded["cluster_thresh"] == pytest.approx(0.62)
    assert loaded["min_samples"] == 3

    # page_size max is 1000
    param = faces.get_person_files.__defaults__[1]
    assert any(getattr(m, "le", None) == 1000 for m in getattr(param, "metadata", ())) or getattr(param, "le", None) == 1000


def test_face_cluster_p100_worker_handles_empty_edges_and_single_face(tmp_path):
    worker = _load_script_module("batch3_p100_worker", "scripts/face_cluster_p100_worker.py")

    empty_edges = tmp_path / "edges.cpu.attempt1.bin"
    empty_edges.write_bytes(b"")
    pairs = worker._read_pairs(empty_edges)
    assert pairs.shape == (0, 2)
    assert pairs.dtype == np.int32

    # Single face in _faiss_cpu_worker produces 0-byte edge file without crashing
    one_emb = tmp_path / "one.npy"
    np.save(one_emb, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    out_edges = tmp_path / "edges.single.bin"
    fake_faiss = SimpleNamespace(normalize_L2=lambda x: None)
    with patch.dict(sys.modules, {"faiss": fake_faiss}):
        worker._faiss_cpu_worker(str(one_emb), str(out_edges), 8, 0.55, 16, 4, 16, 16, 16)
    assert out_edges.is_file() and out_edges.stat().st_size == 0


# ── 4. tag_directory_index ───────────────────────────────────────────────────


def test_tag_directory_index_temp_store_pythonpath_and_scheduler_requeue(tmp_path, monkeypatch):
    from services import tag_directory_index as tdi

    db_path = tmp_path / "idx.sqlite"
    conn = tdi._connect_index(db_path, readonly=False)
    try:
        assert tuple(conn.execute("PRAGMA temp_store").fetchone()) == (2,)
    finally:
        conn.close()

    # _build_worker_pythonpath keeps project + in-workspace env, strips foreign venv
    in_ws = tmp_path / ".envs" / "clean" / "site-packages"
    in_ws.mkdir(parents=True)
    foreign = tmp_path.parent / "foreign_venv_xyz"
    raw = os.pathsep.join([str(in_ws), str(foreign)])
    built = tdi._build_worker_pythonpath(tmp_path, raw)
    parts = built.split(os.pathsep)
    assert str(tmp_path.resolve()) in parts
    assert str(in_ws.resolve()) in parts
    assert str(foreign.resolve()) not in parts

    # _scheduler_loop requeues failed items instead of dropping them
    monkeypatch.setattr(tdi, "_SCHEDULER_MAX_RETRIES", 2)
    monkeypatch.setattr(tdi, "_SCHEDULER_RETRY_BASE_SECONDS", 0.001)
    attempts = []

    def always_fail(**kwargs):
        attempts.append(kwargs)
        raise RuntimeError("transient db busy")

    monkeypatch.setattr(tdi, "update_index", always_fail)
    with tdi._scheduler_lock:
        tdi._pending_sources.clear()
        tdi._pending_file_ids.clear()
        tdi._pending_sources.add("wd")
        tdi._pending_file_ids.add(77)
    try:
        tdi._scheduler_loop()
        assert len(attempts) == 2
        with tdi._scheduler_lock:
            assert "wd" in tdi._pending_sources
            assert 77 in tdi._pending_file_ids
    finally:
        with tdi._scheduler_lock:
            tdi._pending_sources.clear()
            tdi._pending_file_ids.clear()
            tdi._scheduler_thread = None


# ── 5. Thumbnails & Update Route ─────────────────────────────────────────────


def test_thumbnail_max_image_pixels_untouched_and_ffprobe_na():
    prev = Image.MAX_IMAGE_PIXELS
    assert prev is not None
    import services.thumbnail as thumb_mod

    importlib.reload(thumb_mod)
    assert Image.MAX_IMAGE_PIXELS == prev

    with thumb_mod._scoped_pillow_pixel_limit(500_000_000):
        assert Image.MAX_IMAGE_PIXELS == 500_000_000
    assert Image.MAX_IMAGE_PIXELS == prev

    assert thumb_mod._parse_ffprobe_float("N/A", default=1.0) == 1.0
    assert thumb_mod._parse_ffprobe_float("  ", default=2.5) == 2.5
    assert thumb_mod._parse_ffprobe_float("-3", default=1.0) == 1.0
    assert thumb_mod._parse_ffprobe_float("12.5", default=1.0) == 12.5
    assert thumb_mod._safe_positive_int("N/A") == 0
    assert thumb_mod._safe_positive_int("1920") == 1920


def test_thumb_store_save_batch_updates_lru_and_cache_bytes(tmp_path):
    from services.thumb_store import ThumbnailStore

    store = ThumbnailStore(str(tmp_path / "thumbs.db"), cache_size_mb=1)
    store.initialize()
    try:
        store.save("a/1", b"old_bytes", "image/avif")
        assert store._cache_bytes == len(b"old_bytes")
        store.save_batch([
            {"key": "a/1", "data": b"new_longer_bytes", "mime_type": "image/avif"},
            {"key": "a/2", "data": b"second", "mime_type": "image/avif"},
        ])
        assert store.load("a/1") == (b"new_longer_bytes", "image/avif")
        assert store._cache_bytes == len(b"new_longer_bytes") + len(b"second")
    finally:
        store.close()


def test_routes_update_concurrent_thumbnail_guard_and_census_guard(tmp_path, monkeypatch):
    import config
    from fastapi import HTTPException
    from routes import update

    with update._thumb_lock:
        update._thumb_state["running"] = True
    try:
        res = _run_coro_sync(update.trigger_thumbnail(force=0))
        assert res["status"] == "already_running"
    finally:
        with update._thumb_lock:
            update._thumb_state["running"] = False

    # Batch 1 security fix preserved: census outside SOURCE_DIR raises 403
    src = tmp_path / "photos"
    src.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(config, "SOURCE_DIR", str(src))
    with pytest.raises(HTTPException) as exc:
        _run_coro_sync(update.trigger_scan_census(source=str(outside)))
    assert exc.value.status_code == 403

    # force=1 sqlite reset error returns status='error' and releases running flag
    monkeypatch.setattr(asyncio, "to_thread", _inline_to_thread)
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: (_ for _ in ()).throw(OSError("db unavailable")))
    res_err = _run_coro_sync(update.trigger_thumbnail(force=1))
    assert res_err["status"] == "error"
    assert "缩略图数据库清理失败" in res_err["message"]
    assert update._thumb_state["running"] is False


# ── 6. Search & Video Engines ────────────────────────────────────────────────


def test_image_search_cuda0_release_and_no_silent_mobilenet_fallback(monkeypatch):
    from services import image_search

    cleared = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: cleared.append(1)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    engine = image_search.ImageSearchEngine.__new__(image_search.ImageSearchEngine)
    engine._device = "cuda:0"
    engine._clip_model = object()
    engine._torch_model = None
    engine._cnn_model = None
    engine._clip_preprocess = None
    engine._transform = None
    engine._model_type = "clip"
    engine.release_model()
    assert cleared == [1]

    # _load_model must NOT silently fall back to MobileNet when ITOI_MODEL=='clip'
    monkeypatch.setattr(image_search, "ITOI_MODEL", "clip")
    monkeypatch.setattr(engine, "_configure_local_runtime", lambda: None)
    monkeypatch.setattr(engine, "_load_clip", lambda: (_ for _ in ()).throw(FileNotFoundError("missing")))
    monkeypatch.setattr(engine, "_load_mobilenet", lambda: pytest.fail("must not fall back to MobileNet"))
    with pytest.raises(image_search.SearchModelUnavailable):
        engine._load_model()


def test_video_search_release_model_and_cpu_only(monkeypatch):
    from services import video_search

    cleared = []

    class _FakeDevice:
        def __init__(self, name):
            self.type = name

        def __str__(self):
            return self.type

    fake_torch = SimpleNamespace(
        device=lambda name: _FakeDevice(name),
        cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: cleared.append(1)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("AISMART_APP_CPU_ONLY", "1")

    engine = video_search.VideoSearchEngine(parquet_path="dummy.parquet")
    assert str(engine._device) == "cpu"

    engine._device = "cuda:0"
    engine._clip_model = object()
    engine._model_type = "clip"
    engine._initialized = True
    engine.release_model()
    assert engine._clip_model is None
    assert engine._initialized is False
    assert cleared == [1]


# ── 7. LLM & Descriptions ────────────────────────────────────────────────────


def test_llm_description_guards_max_pixels_gif_none_duration_and_interruptible_sleep(tmp_path):
    prev = Image.MAX_IMAGE_PIXELS
    assert prev is not None
    import services.llm_description as llm_mod

    importlib.reload(llm_mod)
    assert Image.MAX_IMAGE_PIXELS == prev

    fake_gif = SimpleNamespace(info={"duration": None})
    assert llm_mod._safe_gif_duration_ms(fake_gif) == 100.0
    assert llm_mod._safe_gif_duration_ms(SimpleNamespace(info={"duration": "bad"})) == 100.0
    assert llm_mod._safe_gif_duration_ms(SimpleNamespace(info={"duration": 50})) == 50.0

    ev = threading.Event()
    t = threading.Timer(0.05, ev.set)
    t.start()
    started = time.monotonic()
    try:
        cancelled = llm_mod._interruptible_sleep(10.0, ev)
    finally:
        t.cancel()
    assert cancelled is True
    assert time.monotonic() - started < 1.5


def test_description_find_escapes_brackets(tmp_path, monkeypatch):
    from services import description

    sub = tmp_path / "[Artist] Gallery [2026]"
    sub.mkdir(parents=True)
    target = sub / "[01] photo [v2].jpg_2026_01_01_12_00_00.txt"
    target.write_text("hello", encoding="utf-8")

    monkeypatch.setattr(description, "DESCRIPTION_DIR", str(tmp_path))
    found = description.find_description_file(
        "[01] photo [v2].jpg",
        relative_path="[Artist] Gallery [2026]/[01] photo [v2].jpg",
    )
    assert found == str(target)


# ── 8. CLI, Command Center, Local Control, Diagnostics, Tag ──────────────────


def test_cli_import_does_not_strip_kmp_and_cluster_calls_service(monkeypatch):
    monkeypatch.setenv("KMP_DUPLICATE_LIB_OK", "TRUE")
    import cli

    importlib.reload(cli)
    assert os.environ.get("KMP_DUPLICATE_LIB_OK") == "TRUE"

    called = []
    from services import face_recognition

    monkeypatch.setattr(cli, "_apply_profile", lambda _p: None)
    monkeypatch.setattr(
        face_recognition,
        "get_face_service",
        lambda: SimpleNamespace(cluster_faces=lambda: called.append("cluster") or 3),
    )
    rc = cli.cmd_task(SimpleNamespace(
        profile="iso", task_name="cluster", task_id=None, cancel_event=None,
    ))
    assert rc == 0
    assert called == ["cluster"]


def test_cli_command_center_prunes_completed_and_sanitizes_errors(monkeypatch):
    from services import cli_command_center as cc

    monkeypatch.setattr(cc, "_tasks", {})
    monkeypatch.setattr(cc, "_queues", {})
    monkeypatch.setattr(cc, "_latest_by_key", {})
    monkeypatch.setattr(cc, "_execution_generation_by_key", {})
    monkeypatch.setattr(cc, "_seq", 0)
    monkeypatch.setattr(cc, "_MAX_COMPLETED_TASKS", 5)

    for i in range(12):
        tid = f"old-{i}"
        cc._tasks[tid] = {
            "task_id": tid, "key": "scan", "execution_generation": i + 1, "argv": [],
            "running": False, "queued": False, "cancelled": False, "done": True,
            "cancel_requested": False, "cancel_confirmed": False, "_cancel_time": None,
            "return_code": 0, "error": "", "started_at": float(i), "finished_at": float(i),
            "_cancel_event": threading.Event(),
        }
    cc._latest_by_key["scan"] = "old-11"
    with cc._lock:
        cc._prune_completed_tasks_locked()
    # 5 retained completed + 1 protected latest = 6
    assert len(cc._tasks) == 6
    assert "old-11" in cc._tasks

    # Error sanitization: no raw Traceback leaked to clients
    import cli
    monkeypatch.setattr(cli, "main", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("secret boom")))
    tid = cc._register_locked("scan", ["task", "scan"])
    cc._tasks[tid]["running"] = True
    cc._run_task(tid)
    snap = cc.get_task("scan", tid)
    assert snap["return_code"] == 1
    assert snap["error"] == "secret boom"
    assert "Traceback" not in snap["error"]


def test_cli_command_center_releases_owner_outside_lock_before_done(monkeypatch):
    from services import cli_command_center as cc
    from services import converge_run
    import cli

    monkeypatch.setattr(cc, "_tasks", {})
    monkeypatch.setattr(cc, "_queues", {})
    monkeypatch.setattr(cc, "_latest_by_key", {})
    monkeypatch.setattr(cc, "_execution_generation_by_key", {})
    monkeypatch.setattr(cc, "_seq", 0)

    observed = []

    def fake_release(owner_id):
        # Must NOT hold cc._lock when called (acquire(blocking=False) succeeds)
        acquired = cc._lock.acquire(blocking=False)
        if acquired:
            cc._lock.release()
        done_flag = cc._tasks[owner_id]["done"]
        observed.append((owner_id, acquired, done_flag))

    monkeypatch.setattr(converge_run, "release_owner_state", fake_release)
    monkeypatch.setattr(cli, "main", lambda *_a, **_kw: 0)

    tid = cc._register_locked("thumbnail", ["task", "thumbnail"])
    cc._tasks[tid]["running"] = True
    cc._run_task(tid)

    assert observed == [(tid, True, False)]
    assert cc._tasks[tid]["done"] is True


def test_cli_fatal_error_recoverable_false_stops_while_transient_retries(monkeypatch):
    import cli
    from services import converge_run

    monkeypatch.setattr(cli, "_apply_profile", lambda _p: None)
    monkeypatch.setattr(cli, "_search_runtime_is_safe", lambda _dims: True)
    monkeypatch.setattr(cli, "_schedule_tag_directory_index_for_dimensions", lambda *_a, **_kw: None)

    args = cli.build_parser().parse_args([
        "--profile", "iso", "process", "--only", "thumbnail",
        "--poll-interval", "0",
    ])
    args.cooldown = 1

    # Case 1: recoverable=False MUST NOT retry
    non_rec_calls = []
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    def start_non_rec(*_a, **_kw):
        non_rec_calls.append(1)
        return True

    monkeypatch.setattr(converge_run, "start", start_non_rec)
    monkeypatch.setattr(
        converge_run,
        "get_state",
        lambda: {"running": False, "errors": 1, "fatal_error": {"error_code": "denied", "recoverable": False}},
    )
    rc = cli.cmd_process(args)
    assert rc == 1
    assert len(non_rec_calls) == 1
    assert sleeps == []

    # Case 2: fatal_error WITHOUT recoverable=False retries until success
    rec_calls = []

    def start_rec(*_a, **_kw):
        rec_calls.append(1)
        return True

    def get_rec_state():
        if len(rec_calls) == 1:
            return {"running": False, "errors": 1, "fatal_error": {"error_code": "transient"}}
        return {"running": False, "errors": 0, "fatal_error": None, "consistency_ok": True}

    monkeypatch.setattr(converge_run, "start", start_rec)
    monkeypatch.setattr(converge_run, "get_state", get_rec_state)
    rc2 = cli.cmd_process(args)
    assert rc2 == 0
    assert len(rec_calls) == 2
    assert len(sleeps) == 1


def test_file_integrity_periodic_commit_and_tagger_missing_weights(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import config
    import models.database as db_mod
    from models.database import Base, File
    from services import file_integrity, ram_tagger, wd_tagger

    src = tmp_path / "src"
    src.mkdir()
    for i in range(5):
        Image.new("RGB", (8, 8), (i * 10, 0, 0)).save(src / f"img_{i}.jpg", format="JPEG")

    engine = create_engine(f"sqlite:///{tmp_path / 'files.db'}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    s = Session()
    try:
        for i in range(5):
            s.add(File(
                absolute_path=str(src / f"img_{i}.jpg"),
                filename=f"img_{i}.jpg",
                relative_path=f"img_{i}.jpg",
                file_type="image",
                extension=".jpg",
                size=100,
                is_excluded=0,
            ))
        s.commit()
    finally:
        s.close()

    commits = []

    def tracked_session():
        sess = Session()
        orig_commit = sess.commit

        def counted_commit():
            commits.append(1)
            return orig_commit()

        sess.commit = counted_commit
        return sess

    monkeypatch.setattr(config, "SOURCE_DIR", str(src))
    monkeypatch.setattr(db_mod, "get_session", tracked_session)
    monkeypatch.setattr(file_integrity, "_INTEGRITY_COMMIT_INTERVAL", 2)

    try:
        stats = file_integrity.batch_check_integrity()
        assert stats["total"] == 5
        assert stats["clean"] == 5
        # 5 items with interval=2 -> commits at 2, 4, and final 5 = 3 commits
        assert len(commits) == 3
    finally:
        engine.dispose()

    # Taggers raise explicit FileNotFoundError when weights are missing
    monkeypatch.setattr(ram_tagger, "_CKPT", str(tmp_path / "missing_ram.pth"))
    rt = ram_tagger.RamTagger()
    with pytest.raises(FileNotFoundError):
        rt.ensure_loaded()

    monkeypatch.setattr(wd_tagger, "CACHE_DIR", str(tmp_path / "missing_wd_dir"))
    wt = wd_tagger.WDTagger()
    with pytest.raises(FileNotFoundError):
        wt._load_model()


def test_local_process_control_exact_profile_token_matching():
    from services import local_process_control as lpc

    row_f = {"CommandLine": "python cli.py --profile f serve"}
    row_f_eq = {"CommandLine": "python cli.py --profile=f serve"}
    row_f_test = {"CommandLine": "python cli.py --profile f_test serve"}
    row_f_test_eq = {"CommandLine": "python cli.py --profile=f_test serve"}

    assert lpc._row_profile_matches(row_f, "f") is True
    assert lpc._row_profile_matches(row_f_eq, "f") is True
    assert lpc._row_profile_matches(row_f_test, "f") is False
    assert lpc._row_profile_matches(row_f_test_eq, "f") is False
    assert lpc._row_profile_matches(row_f_test, "f_test") is True


def test_local_runner_allows_open_source_scope_all_and_blocks_symlink(tmp_path, monkeypatch):
    from services import local_runner

    monkeypatch.delenv("AISMART_TAG_RERUN_STARTED_AT", raising=False)
    args = SimpleNamespace(scope="all", full_rerun_manifest=None)
    assert local_runner._prepare_full_rerun_manifest(args, ["tags_wd", "scene"], {"tags_wd": "all", "scene": "all"}, {}, None) is None

    # Symlink check happens before resolve()
    real_file = tmp_path / "real.jsonl"
    real_file.write_text("", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    with patch.object(Path, "is_symlink", lambda p: p == link):
        with pytest.raises(RuntimeError, match="symlink"):
            local_runner._write_evidence(link, {"event": "test"})


def test_image_failure_diagnostics_recognizes_heic_and_avif():
    from services import image_failure_diagnostics as diag

    heic_head = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic"
    avif_head = b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1"

    heic_res = diag.classify_source_failure("image_payload_decode_failed", ".heic", heic_head)
    avif_res = diag.classify_source_failure("image_payload_decode_failed", ".avif", avif_head)

    assert heic_res["observed_format"] == "heic"
    assert heic_res["observed_mime"] == "image/heic"
    assert heic_res["failure_class"] != "content_not_image"
    assert avif_res["observed_format"] == "avif"
    assert avif_res["observed_mime"] == "image/avif"
    assert avif_res["failure_class"] != "content_not_image"


def test_services_tag_imports_cleanly():
    import services.tag as tag_mod

    assert hasattr(tag_mod, "TAGS_DIR")
    assert callable(tag_mod.load_tags_from_json)


# ── 9. Runtime & Ops Scripts ─────────────────────────────────────────────────


def test_audit_persistence_reads_face_sig_db(tmp_path, monkeypatch):
    audit = _load_script_module("batch3_audit_persistence", "scripts/audit_persistence.py")

    profile = "iso"
    files_db = tmp_path / f"{profile}_files.db"
    faces_db = tmp_path / f"{profile}_faces.db"
    thumbs_db = tmp_path / f"{profile}_thumbnails.db"
    thumb_sig = tmp_path / f"{profile}_thumb_sig.db"
    face_sig = tmp_path / f"{profile}_face_sig.db"

    with contextlib.closing(sqlite3.connect(files_db)) as c, c:
        c.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, relative_path TEXT, file_type TEXT, is_excluded INTEGER)")
        c.execute("INSERT INTO files VALUES (1, 'a.jpg', 'image', 0)")
    with contextlib.closing(sqlite3.connect(thumbs_db)) as c, c:
        c.execute("CREATE TABLE thumbnails (key TEXT PRIMARY KEY, data BLOB)")
        c.execute("INSERT INTO thumbnails VALUES ('a', X'00')")
    with contextlib.closing(sqlite3.connect(thumb_sig)) as c, c:
        c.execute("CREATE TABLE artifact_sig (file_id INTEGER, dimension TEXT, signature TEXT)")
        c.execute("INSERT INTO artifact_sig VALUES (1, 'thumbnail', 'v2')")
    with contextlib.closing(sqlite3.connect(faces_db)) as c, c:
        c.execute("CREATE TABLE faces (id INTEGER PRIMARY KEY, file_id INTEGER, person_id INTEGER)")
        c.execute("CREATE TABLE face_scans (file_id INTEGER PRIMARY KEY, face_count INTEGER)")
        c.execute("INSERT INTO face_scans VALUES (1, 0)")
    with contextlib.closing(sqlite3.connect(face_sig)) as c, c:
        c.execute("CREATE TABLE artifact_sig (file_id INTEGER, dimension TEXT, signature TEXT)")
        c.execute("INSERT INTO artifact_sig VALUES (1, 'face', 'v2')")

    out = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", [
        "audit_persistence.py",
        "--database-dir", str(tmp_path),
        "--profile", profile,
        "--output", str(out),
    ])
    audit.main()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["face_scans"]["scan_file_ids_without_face_signature"] == 0
    assert report["face_scans"]["face_signature_file_ids_without_scan"] == 0
    dims = {row["dimension"]: row["rows"] for row in report["artifact_signatures"]}
    assert dims == {"face": 1, "thumbnail": 1}


def test_photos_public_tunnel_on_link_tun_routes_gbk_decode_and_disconnect_clear(tmp_path):
    tunnel = _load_script_module("batch3_tunnel", "scripts/photos_public_tunnel.py")

    # English On-link TUN route
    en_output = """
          0.0.0.0          0.0.0.0          On-link       198.18.0.1      0
          0.0.0.0          0.0.0.0      192.168.1.1    192.168.1.100    281
    """
    routes_en = tunnel.parse_windows_default_routes(en_output)
    assert routes_en[0] == (0, "On-link", "198.18.0.1")
    assert tunnel.select_non_tun_bind_address(routes_en) == "192.168.1.100"

    # Chinese 在链路上 TUN route encoded in GBK
    zh_output = """
          0.0.0.0          0.0.0.0             在链路上       198.18.0.1      0
          0.0.0.0          0.0.0.0      192.168.1.1    192.168.1.100    281
    """
    decoded_gbk = tunnel._decode_windows_output(zh_output.encode("gbk"))
    routes_zh = tunnel.parse_windows_default_routes(decoded_gbk)
    assert routes_zh[0] == (0, "在链路上", "198.18.0.1")
    assert tunnel.select_non_tun_bind_address(routes_zh) == "192.168.1.100"

    # _connected_event clears on disconnect
    fake_ssh = tmp_path / "ssh.exe"
    fake_key = tmp_path / "key"
    fake_ssh.write_bytes(b"")
    fake_key.write_bytes(b"")
    cfg = tunnel.TunnelConfig(
        remote_user="u", remote_host="1.2.3.4", remote_port=1, public_port=2,
        local_host="127.0.0.1", local_port=3, key_path=fake_key,
        ssh_executable=fake_ssh, log_path=tmp_path / "t.log",
    )

    class _ShortProc:
        def __init__(self):
            self.stderr = io.StringIO("debug1: remote forward success for: listen 127.0.0.1:1\n")

        def poll(self): return 0
        def wait(self, timeout=None): return 255
        def terminate(self): pass

    sup = tunnel.PhotosTunnelSupervisor(
        cfg, wait_for_local=False, bind_detector=lambda _e: None,
        popen_factory=lambda *a, **kw: _ShortProc(), emit=lambda _m: None, once=True,
    )
    rc, connected, _err = sup._run_single_attempt(None)
    assert rc == 255
    assert connected is True
    assert sup._connected_event.is_set() is False


def test_local_gallery_launcher_root_env_syspath_and_port_open(tmp_path):
    launcher = _load_script_module("batch3_launcher", "scripts/local_gallery_launcher.py")

    # runtime_environment respects passed root
    tools = tmp_path / ".envs" / "ffmpeg" / "bin"
    tools.mkdir(parents=True)
    (tools / "ffmpeg.exe").touch()
    (tools / "ffprobe.exe").touch()
    env = launcher.runtime_environment(tmp_path / "py" / "python.exe", {"PATH": "sys"}, root=tmp_path)
    assert env["PATH"].split(os.pathsep)[0] == str(tools)

    # _configure_photos_gpu removes exact inserted entry, not index 0
    sentinel = str(tmp_path / "pushed_by_import")
    custom_root = tmp_path / "proj"
    custom_root.mkdir()
    orig_sys_path = list(sys.path)

    class _FakeMod:
        @staticmethod
        def configure_local_gpu(_env, _req, default_gpu=False):
            return "gpu-ok"

    def fake_import(name, *a, **kw):
        if name == "services.local_gpu_selection":
            sys.path.insert(0, sentinel)
            return _FakeMod()
        return orig_import(name, *a, **kw)

    orig_import = __import__
    try:
        with patch("builtins.__import__", side_effect=fake_import):
            assert launcher._configure_photos_gpu(custom_root, "sy", {}, None) == "gpu-ok"
        assert sentinel in sys.path
        assert str(custom_root) not in sys.path
    finally:
        sys.path[:] = orig_sys_path

    # Refuses cleanly when port is already open (without crashing with Errno 10048)
    (custom_root / "cli.py").write_text("", encoding="utf-8")
    err_buf = io.StringIO()
    with patch.object(launcher, "repository_root", return_value=custom_root), \
            patch.object(launcher, "clean_environment", return_value={}), \
            patch.object(launcher, "choose_runtime", return_value=(Path("py.exe"), "deps OK")), \
            patch.object(launcher, "_is_local_port_open", return_value=True), \
            patch.object(launcher.subprocess, "call") as call_mock, \
            patch("sys.stderr", err_buf), \
            patch("sys.stdout", io.StringIO()):
        rc = launcher.main(["--profile", "f"])
    assert rc == 1
    call_mock.assert_not_called()
    assert "already listening" in err_buf.getvalue()


# ── 9. Real Cold-Start & Concurrency Regression Guards ────────────────────────


def test_converge_thumbnail_present_ids_handles_missing_and_empty_db(tmp_path, monkeypatch):
    import config
    from services import converge_run

    missing_db = tmp_path / "missing_thumbnails.db"
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", str(missing_db))
    assert converge_run._thumbnail_present_file_ids({1: ("a.jpg", "a.jpg", ".jpg", "image")}) == set()

    empty_db = tmp_path / "empty_thumbnails.db"
    empty_db.write_bytes(b"")
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", str(empty_db))
    assert converge_run._thumbnail_present_file_ids({1: ("a.jpg", "a.jpg", ".jpg", "image")}) == set()

    no_table_db = tmp_path / "no_table_thumbnails.db"
    con = sqlite3.connect(str(no_table_db))
    con.execute("CREATE TABLE other (id INTEGER)")
    con.commit()
    con.close()
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", str(no_table_db))
    assert converge_run._thumbnail_present_file_ids({1: ("a.jpg", "a.jpg", ".jpg", "image")}) == set()


def test_thumb_store_get_thumb_store_concurrent_cold_start(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import config
    from services import thumb_store

    db_path = tmp_path / "fresh_thumbs.db"
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", str(db_path))
    monkeypatch.setattr(thumb_store, "_store", None)

    barrier = threading.Barrier(8)

    def worker(idx: int):
        barrier.wait(timeout=5)
        store = thumb_store.get_thumb_store()
        key = f"album/photo_{idx}"
        assert store.exists(key) is False
        store.save(key, f"payload-{idx}".encode("utf-8"), mime_type="image/avif")
        return store.load(key)

    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(worker, range(8)))
        assert len(results) == 8
        for idx, (data, mime) in enumerate(results):
            assert data == f"payload-{idx}".encode("utf-8")
            assert mime == "image/avif"
    finally:
        if thumb_store._store is not None:
            thumb_store._store.close()
        monkeypatch.setattr(thumb_store, "_store", None)


def test_converge_unsafe_search_and_scene_import_error_are_non_recoverable(monkeypatch):
    from services import converge_run

    # 1. search without read-once-fanout sets recoverable=False
    monkeypatch.setattr(converge_run, "_image_universe", lambda **kw: {1: ("a.jpg", "a.jpg", ".jpg", "image")})
    monkeypatch.setattr(converge_run, "_adopt_existing_artifacts_as_current_signatures", lambda *a, **kw: None)
    monkeypatch.setattr(converge_run, "_release_dimensions", lambda *a, **kw: None)
    converge_run.run_convergence(
        {"search": "stale_missing"},
        source_read_mode="parallel",
        read_order="path",
    )
    st = converge_run.get_state()
    assert st["fatal_error"]["error_code"] == "unsafe_search_schedule"
    assert st["fatal_error"]["recoverable"] is False

    # 2. local Scene ImportError sets recoverable=False
    with converge_run._lock:
        converge_run._state["running"] = True
        converge_run._state["fatal_error"] = None
        converge_run._state["errors"] = 0
        converge_run._state["done"] = 0
    monkeypatch.setattr(converge_run, "_scene_model", lambda: (_ for _ in ()).throw(ImportError("birder missing")))
    try:
        converge_run._run_scene_dimension(
            [1],
            {1: ("a.jpg", "a.jpg", ".jpg", "image")},
            converge_run._state,
        )
        assert converge_run._state["fatal_error"]["error_code"] == "scene_model_unavailable"
        assert converge_run._state["fatal_error"]["recoverable"] is False
    finally:
        with converge_run._lock:
            converge_run._state["running"] = False
            converge_run._state["fatal_error"] = None


def test_initializer_fresh_scan_updates_fts5_for_new_files(tmp_path):
    """Verify services/initializer.py incrementally updates FTS5 right after scan inserts new files."""
    src = Path(__file__).resolve().parents[1] / "services" / "initializer.py"
    code = src.read_text(encoding="utf-8")
    assert "update_fts_for_files(sorted(fts_ids))" in code
    assert "if new_rels or changed_file_ids:" in code
