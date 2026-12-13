# PURPOSE: Verify Milestone 3 4.52M-scale storage, vectorized color search, zero-leak search/tag/cluster artifacts,
#          resumable multi-GPU video search, FP16/remote-compute face clustering, and SQL scene tag aggregation.
# MAINTAIN: Use isolated tmp_path directories and synthetic media/vectors only; never touch database/f, database/photos, or F:\library.

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


def _install_sandbox_fallbacks_if_needed(monkeypatch) -> None:
    """Provide lightweight ssl / pyarrow / PIL shims ONLY when restricted Windows sandbox blocks native DLL init."""
    try:
        from PIL import Image as _real_pil_image  # noqa: F401
    except ImportError:
        pil_pkg = ModuleType("PIL")
        pil_img_mod = ModuleType("PIL.Image")
        pil_ops_mod = ModuleType("PIL.ImageOps")

        class _UnidentifiedImageError(OSError):
            pass

        class _FakeImage:
            def __init__(self, mode="RGB", size=(32, 24)):
                self.mode = mode
                self.size = (int(size[0]), int(size[1]))
                self.width, self.height = self.size
                self.info = {}

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def convert(self, mode):
                return _FakeImage(mode, self.size)

            def resize(self, size, *_a, **_kw):
                return _FakeImage(self.mode, size)

            def split(self):
                return (_FakeImage("L", self.size),) * 4

            def paste(self, *_a, **_kw):
                pass

            def save(self, fp, format=None, **_kw):
                payload = f"FAKEIMG:{format or 'PNG'}:{self.width}x{self.height}".encode("ascii")
                if hasattr(fp, "write"):
                    fp.write(payload)
                else:
                    Path(fp).write_bytes(payload)

            def close(self):
                pass

        def _open_img(source):
            raw = source.read() if hasattr(source, "read") else Path(source).read_bytes()
            if not raw or not raw.startswith(b"FAKEIMG:"):
                raise _UnidentifiedImageError("unrecognized image")
            dims = raw.decode("ascii").split(":")[-1].split("x")
            return _FakeImage("RGB", (int(dims[0]), int(dims[1])))

        pil_img_mod.MAX_IMAGE_PIXELS = 178956970
        pil_img_mod.LANCZOS = 1
        pil_img_mod.Resampling = SimpleNamespace(LANCZOS=1)
        pil_img_mod.UnidentifiedImageError = _UnidentifiedImageError
        pil_img_mod.new = lambda mode, size, color=None: _FakeImage(mode, size)
        pil_img_mod.open = _open_img
        pil_ops_mod.exif_transpose = lambda im: im
        pil_pkg.Image = pil_img_mod
        pil_pkg.ImageOps = pil_ops_mod
        pil_pkg.UnidentifiedImageError = _UnidentifiedImageError
        pil_File_mod = ModuleType("PIL.ImageFile")
        pil_File_mod.LOAD_TRUNCATED_IMAGES = False
        pil_pkg.ImageFile = pil_File_mod

        monkeypatch.setitem(sys.modules, "PIL", pil_pkg)
        monkeypatch.setitem(sys.modules, "PIL.Image", pil_img_mod)
        monkeypatch.setitem(sys.modules, "PIL.ImageOps", pil_ops_mod)
        monkeypatch.setitem(sys.modules, "PIL.ImageFile", pil_File_mod)
    try:
        import ssl  # noqa: F401
    except ImportError:
        fake_ssl = ModuleType("ssl")
        fake_ssl.SSLContext = object
        fake_ssl.CERT_REQUIRED = 2
        fake_ssl.PROTOCOL_TLS_CLIENT = 16
        fake_ssl.create_default_context = lambda *a, **kw: SimpleNamespace(
            load_verify_locations=lambda *a2, **k2: None,
            check_hostname=True,
            verify_mode=2,
        )
        monkeypatch.setitem(sys.modules, "ssl", fake_ssl)

    try:
        import pyarrow  # noqa: F401
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        import pickle

        pa = ModuleType("pyarrow")
        pq = ModuleType("pyarrow.parquet")

        class _Schema:
            def __init__(self, names):
                self.names = list(names)

            def equals(self, other, check_metadata=False):
                return list(self.names) == list(getattr(other, "names", []))

        class _Column:
            def __init__(self, values):
                self._values = list(values)

            def to_pylist(self):
                return list(self._values)

        class _Batch:
            def __init__(self, data: dict[str, list]):
                self._data = data

            def to_pydict(self):
                return {k: list(v) for k, v in self._data.items()}

        class _Table:
            def __init__(self, data: dict[str, list]):
                self._data = {
                    k: (v._values if isinstance(v, _Column) else list(v))
                    for k, v in data.items()
                }
                self.schema = _Schema(self._data.keys())
                self.num_rows = len(next(iter(self._data.values()), []))

            def __getitem__(self, key):
                return _Column(self._data[key])

            def to_pydict(self):
                return {k: list(v) for k, v in self._data.items()}

            def cast(self, _schema):
                return self

        class _ParquetWriter:
            def __init__(self, where, schema, compression=None):
                self._where = Path(where)
                self.schema = schema
                self._cols = {name: [] for name in schema.names}

            def write_table(self, table, row_group_size=None):
                d = table.to_pydict()
                for name in self.schema.names:
                    self._cols[name].extend(d.get(name, []))

            def close(self):
                with open(self._where, "wb") as fh:
                    pickle.dump(self._cols, fh, protocol=pickle.HIGHEST_PROTOCOL)

        class _ParquetFile:
            def __init__(self, source):
                with open(source, "rb") as fh:
                    self._cols = pickle.load(fh)
                self.schema_arrow = _Schema(self._cols.keys())

            def iter_batches(self, columns=None, batch_size=65536):
                names = list(columns) if columns is not None else list(self._cols.keys())
                total = len(next(iter(self._cols.values()), []))
                step = max(1, int(batch_size))
                for start in range(0, total, step):
                    end = min(total, start + step)
                    yield _Batch({name: self._cols[name][start:end] for name in names})

        def _write_table(table, where, **kwargs):
            with open(where, "wb") as fh:
                pickle.dump(table.to_pydict(), fh, protocol=pickle.HIGHEST_PROTOCOL)

        def _read_table(source, columns=None):
            with open(source, "rb") as fh:
                cols = pickle.load(fh)
            if columns is not None:
                cols = {k: cols[k] for k in columns}
            return _Table(cols)

        pa.table = lambda data: _Table(data)
        pa.array = lambda values, type=None: _Column(values)
        pa.string = lambda: "string"
        pa.float64 = lambda: "float64"
        pa.int64 = lambda: "int64"
        pa.binary = lambda: "binary"
        pa.timestamp = lambda unit: f"timestamp[{unit}]"
        pa.parquet = pq
        pq.ParquetWriter = _ParquetWriter
        pq.ParquetFile = _ParquetFile
        pq.write_table = _write_table
        pq.read_table = _read_table

        monkeypatch.setitem(sys.modules, "pyarrow", pa)
        monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq)


# ──────────────────────────────────────────────────────────────────────────────
# 1. ThumbnailStore.load_many chunking (>999 keys) & populate_cache=False
#    + unlocked pyvips concurrency & batched store.save_batch
# ──────────────────────────────────────────────────────────────────────────────

def test_thumb_store_load_many_chunks_over_999_and_skips_lru_when_disabled(tmp_path):
    from services.thumb_store import ThumbnailStore

    store = ThumbnailStore(str(tmp_path / "thumbs.db"), cache_size_mb=8)
    store.initialize()
    try:
        items = [
            {"key": f"album/img_{i:04d}", "data": f"blob-{i}".encode("ascii"), "mime_type": "image/avif"}
            for i in range(2150)
        ]
        conn = store._get_conn()
        conn.executemany(
            "INSERT INTO thumbnails (key, data, mime_type, size) VALUES (?, ?, ?, ?)",
            [(it["key"], it["data"], it["mime_type"], len(it["data"])) for it in items],
        )
        conn.commit()

        statements: list[str] = []
        conn.set_trace_callback(statements.append)

        req_keys = [it["key"] for it in items] + ["album/missing_key", "album/img_0001"]
        loaded = store.load_many(req_keys, populate_cache=False)

        selects = [
            s for s in statements
            if s.lstrip().upper().startswith("SELECT KEY, DATA, MIME_TYPE")
        ]
        # 2151 unique uncached keys -> ceil(2151 / 900) == 3 SQLite queries (<999 params each)
        assert len(selects) == 3
        assert len(loaded) == 2150
        assert loaded["album/img_0000"] == (b"blob-0", "image/avif")
        assert loaded["album/img_2149"] == (b"blob-2149", "image/avif")
        assert len(store._cache) == 0
        assert store._cache_bytes == 0

        # Default populate_cache=True still populates the LRU cache
        populated = store.load_many(["album/img_0005", "album/img_0006"])
        assert len(populated) == 2
        assert len(store._cache) == 2
        assert store._cache_bytes > 0
    finally:
        store.close()


def test_pyvips_unlocked_parallelism_and_batch_save_commits_in_batches(tmp_path, monkeypatch):
    _install_sandbox_fallbacks_if_needed(monkeypatch)
    import config
    from concurrent.futures import ThreadPoolExecutor
    from services import thumb_store, thumbnail

    # 1) Verify _generate_image_bytes_pyvips runs concurrently across threads without _PYVIPS_LOCK
    active = 0
    peak_active = 0
    lock = threading.Lock()
    barrier = threading.Barrier(3)

    def _concurrent_unlocked(_src):
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            barrier.wait(timeout=3.0)
            return True, b"avif", "image/avif", 100, 100
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(thumbnail, "_generate_image_bytes_pyvips_unlocked", _concurrent_unlocked)
    with ThreadPoolExecutor(max_workers=3) as pool:
        out = list(pool.map(thumbnail._generate_image_bytes_pyvips, ["1.jpg", "2.jpg", "3.jpg"]))
    assert len(out) == 3
    assert peak_active == 3

    # 2) Verify generate_thumbnails_batch commits via store.save_batch instead of 1-by-1 save()
    monkeypatch.setenv("AISMART_REMOTE_COMPUTE_MODE", "local")
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "settings.db"))
    monkeypatch.setattr(thumbnail, "PYVIPS_AVAILABLE", False)
    monkeypatch.setenv("AISMART_THUMB_PROCESS_WORKERS", "0")
    monkeypatch.setenv("AISMART_THUMB_WORKERS", "4")

    store = thumb_store.ThumbnailStore(str(tmp_path / "batch_thumbs.db"), cache_size_mb=4)
    store.initialize()
    save_batch_calls = []
    single_save_calls = []
    orig_save_batch = store.save_batch
    orig_save = store.save

    def _spy_save_batch(batch_items):
        save_batch_calls.append(len(batch_items))
        return orig_save_batch(batch_items)

    def _spy_save(key, data, mime="image/avif"):
        single_save_calls.append(key)
        return orig_save(key, data, mime)

    monkeypatch.setattr(store, "save_batch", _spy_save_batch)
    monkeypatch.setattr(store, "save", _spy_save)
    monkeypatch.setattr(thumb_store, "get_thumb_store", lambda: store)

    from PIL import Image

    records = []
    for idx in range(12):
        img_path = tmp_path / f"sample_{idx}.png"
        Image.new("RGB", (32, 24), (idx * 15, 100, 180)).save(img_path)
        records.append({
            "id": idx + 1,
            "absolute_path": str(img_path),
            "relative_path": f"sub/sample_{idx}.png",
            "extension": ".png",
            "file_type": "image",
        })

    try:
        results = thumbnail.generate_thumbnails_batch(records, overwrite=True)
        assert len(results) == 12
        assert all(r["success"] and r["artifact_created"] for r in results)
        assert single_save_calls == []
        assert sum(save_batch_calls) == 12
        assert len(save_batch_calls) < 12  # Batched into 1 commit instead of 12 commits!
        assert store.count() == 12
    finally:
        store.close()


# ──────────────────────────────────────────────────────────────────────────────
# 2. Vectorized search_colors_fast equivalence, 0-color guard & top_k
# ──────────────────────────────────────────────────────────────────────────────

def _legacy_search_colors_reference(h_arr, s_arr, l_arr, pct_arr, file_ids, offsets, th, ts, tl, threshold):
    dh = np.minimum(np.abs(h_arr - th), 360 - np.abs(h_arr - th)) / 180.0
    ds = np.abs(s_arr - ts) / 100.0
    dl = np.abs(l_arr - tl) / 100.0
    dist = (dh * 2.0) ** 2 + (dl * 1.2) ** 2 + (ds * 0.8) ** 2
    weight = np.maximum(pct_arr / 100.0, 0.05)
    scores = dist / weight
    results = []
    for i in range(len(file_ids)):
        start, end = int(offsets[i]), int(offsets[i + 1])
        if end <= start:
            continue
        min_score = float(np.min(scores[start:end]))
        if min_score <= threshold:
            results.append((int(file_ids[i]), min_score))
    results.sort(key=lambda x: x[1])
    return results


def test_vectorized_color_search_matches_legacy_reference_and_handles_zero_guard(tmp_path, monkeypatch):
    from models import database
    from services import color_extract as ce

    engine = create_engine("sqlite:///" + str(tmp_path / "colors.db"))
    database.ColorsBase.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    monkeypatch.setattr(database, "get_colors_session", SessionLocal)

    rng = np.random.default_rng(42)
    session = SessionLocal()
    try:
        for fid in range(1, 501):
            n_c = int(rng.integers(1, 11))
            palette = [
                {
                    "hex": "#112233",
                    "h": int(rng.integers(0, 360)),
                    "s": int(rng.integers(0, 101)),
                    "l": int(rng.integers(0, 101)),
                    "pct": int(rng.integers(1, 60)),
                }
                for _ in range(n_c)
            ]
            session.add(database.FileColor(file_id=fid, dominant_colors=json.dumps(palette)))
        session.add(database.FileColor(file_id=501, dominant_colors="[]"))
        session.add(database.FileColor(file_id=502, dominant_colors="not-json"))
        session.commit()
    finally:
        session.close()

    try:
        ce.invalidate_color_cache()
        snap = ce._build_color_cache()
        assert snap["file_ids"].dtype == np.int64
        assert snap["file_offsets"].dtype == np.int32
        assert len(snap["file_offsets"]) == len(snap["file_ids"]) + 1 == 501
        assert len(ce._color_cache["ranges"]) == 500  # lazy backward-compat property

        for target_h, target_s, target_l, thresh in [
            (0, 90, 50, 1.5),
            (358, 80, 45, 2.5),
            (180, 40, 60, 0.8),
            (240, 10, 90, 3.0),
        ]:
            fast_res = ce.search_colors_fast(target_h, target_s, target_l, threshold=thresh)
            ref_res = _legacy_search_colors_reference(
                snap["h"], snap["s"], snap["l"], snap["pct"],
                snap["file_ids"], snap["file_offsets"],
                target_h, target_s, target_l, thresh,
            )
            assert len(fast_res) == len(ref_res)
            assert [fid for fid, _ in fast_res] == [fid for fid, _ in ref_res]
            for (_f1, s1), (_f2, s2) in zip(fast_res, ref_res):
                assert s1 == pytest.approx(s2, rel=1e-6)
                assert isinstance(_f1, int) and isinstance(s1, float)

            top5 = ce.search_colors_fast(target_h, target_s, target_l, threshold=thresh, top_k=5)
            assert top5 == ref_res[:5]

        # Explicit 0-color segment guard test
        with ce._color_cache_lock:
            ce._color_cache.clear()
            ce._color_cache.update({
                "file_ids": np.array([10, 20, 30], dtype=np.int64),
                "file_offsets": np.array([0, 1, 1, 2], dtype=np.int32),  # file 20 has 0 colors!
                "h": np.array([10.0, 12.0], dtype=np.float32),
                "s": np.array([80.0, 80.0], dtype=np.float32),
                "l": np.array([50.0, 50.0], dtype=np.float32),
                "pct": np.array([100.0, 100.0], dtype=np.float32),
                "ready": True,
            })
        guarded = ce.search_colors_fast(10, 80, 50, threshold=1.0)
        assert [fid for fid, _ in guarded] == [10, 30]
    finally:
        ce.invalidate_color_cache()
        engine.dispose()


# ──────────────────────────────────────────────────────────────────────────────
# 3. SearchFeatureCommitBuffer WAL + tolerant resume + recycle auto-purge
# ──────────────────────────────────────────────────────────────────────────────

def test_search_stage_wal_tolerant_resume_and_recycle_auto_purge(tmp_path, monkeypatch):
    _install_sandbox_fallbacks_if_needed(monkeypatch)
    from services import search_artifact_publish as sap
    from services.search_feature_store import SearchFeatureCommitBuffer, stage_path
    from services.search_index_store import current_vector_store_path, load_current_index

    sig = "v2|search|clip-vit-h-14|sha256=" + "a" * 64 + "|fp32|src=original"
    anchor = tmp_path / "f_features.parquet"

    def _vec(x: float, y: float) -> bytes:
        return np.asarray([x, y], dtype=np.float32).tobytes()

    # Step 1: Commit 3 vectors under expected_rows=5, confirm WAL + NORMAL
    with SearchFeatureCommitBuffer(anchor, sig, expected_rows=5, run_id="gen1", checkpoint_rows=2) as buf:
        buf.accept([
            (1, "a/1.jpg", _vec(1.0, 0.0)),
            (2, "a/2.jpg", _vec(0.0, 1.0)),
            (3, "a/3.jpg", _vec(0.6, 0.8)),
        ])
        buf.flush()
        assert buf.stage.pragmas() == {"journal_mode": "wal", "synchronous": 1}
        assert buf.stage.row_count() == 3

    # Step 2: Simulate incremental scan adding/removing files while paused (expected_rows changes 5 -> 4, ID 1 removed)
    with SearchFeatureCommitBuffer(anchor, sig, expected_rows=4, checkpoint_rows=2) as resumed_buf:
        assert resumed_buf.run_id == "gen1"
        assert resumed_buf.stage.file_ids() == [1, 2, 3]
        resumed_buf.accept([
            (4, "a/4.jpg", _vec(-1.0, 0.0)),
            (5, "a/5.jpg", _vec(0.0, -1.0)),
        ])
        resumed_buf.flush()

        audit_disk_reads = []
        orig_audit_faiss = sap._audit_faiss
        monkeypatch.setattr(sap, "_audit_faiss", lambda p: audit_disk_reads.append(p) or orig_audit_faiss(p))

        manifest1 = sap.publish_search_generation(
            anchor,
            resumed_buf.stage,
            {2: "a/2.jpg", 3: "a/3.jpg", 4: "a/4.jpg", 5: "a/5.jpg"},
        )
        assert manifest1["vector_count"] == 4
        # In-memory FAISS verification succeeded -> 0 redundant disk reads of .faiss during publish!
        assert audit_disk_reads == []

    first_vec_store = Path(current_vector_store_path(anchor, sig))
    assert first_vec_store.is_file()
    assert not stage_path(anchor).exists()

    # Step 3: Publish generation 2 and verify .gallery-recycle/search/ predecessor Parquet/FAISS are auto-purged!
    with SearchFeatureCommitBuffer(anchor, sig, expected_rows=4, run_id="gen2", checkpoint_rows=2) as buf2:
        buf2.accept([(6, "a/6.jpg", _vec(0.7, 0.7))])
        buf2.flush()
        manifest2 = sap.publish_search_generation(
            anchor,
            buf2.stage,
            {2: "a/2.jpg", 3: "a/3.jpg", 4: "a/4.jpg", 6: "a/6.jpg"},
        )
        assert manifest2["vector_count"] == 4

    assert not first_vec_store.exists()
    recycle_root = tmp_path / ".gallery-recycle" / "search"
    if recycle_root.exists():
        assert list(recycle_root.rglob("*.parquet")) == []
        assert list(recycle_root.rglob("*.faiss")) == []
        assert list(recycle_root.rglob("*.sqlite*")) == []

    idx, loaded_manifest = load_current_index(anchor, sig)
    assert idx.ntotal == 4
    assert loaded_manifest["run_id"] == "gen2"


# ──────────────────────────────────────────────────────────────────────────────
# 4. VideoSearchEngine SQLite WAL staging resume, corrupt-video isolation,
#    True Incremental Parquet retention, and Multi-Node Semaphore(2) dispatch
# ──────────────────────────────────────────────────────────────────────────────

def test_video_search_staging_resume_corrupt_isolation_and_parquet_retention(tmp_path, monkeypatch):
    _install_sandbox_fallbacks_if_needed(monkeypatch)
    import config
    from services import video_search as vs

    monkeypatch.setenv("AISMART_REMOTE_COMPUTE_MODE", "local")
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    parquet_path = tmp_path / "f_video_features.parquet"

    engine = vs.VideoSearchEngine.__new__(vs.VideoSearchEngine)
    engine.parquet_path = str(parquet_path)
    engine.index = None
    engine.frame_records = []
    engine._initialized = True
    engine._model_type = "clip"
    engine._index_type = None
    engine._embedding_dim = 4
    engine._init_lock = threading.Lock()
    engine._index_lock = threading.Lock()
    engine._device = "cpu"
    engine._clip_model = object()
    engine._clip_preprocess = None
    engine._torch_model = None
    engine._transform = None
    engine._remote_encoder_signature = "clip:ViT-H-14:test:fp32"
    engine._task_state = vs.VideoIndexTaskState()
    engine.task_state.start()

    # Create 10 synthetic video files on disk (9 valid + 1 corrupt)
    video_files = []
    for i in range(10):
        vp = tmp_path / f"vid_{i:02d}.mp4"
        vp.write_bytes(f"video-bytes-{i}".encode("ascii"))
        video_files.append(str(vp))
    corrupt_video = video_files[9]

    encode_calls: list[str] = []
    cancel_on_ninth = {"armed": True}

    def _fake_extract(vpath: str):
        encode_calls.append(vpath)
        if cancel_on_ninth["armed"] and len(encode_calls) == 9:
            engine.task_state.request_cancel()
            raise vs.VideoIndexCancelledError("simulated pause after 8 staged videos")
        if vpath == corrupt_video:
            raise ValueError("corrupt MP4 container header")
        idx = (video_files.index(vpath) + 1) if vpath in video_files else 99
        vec = np.array([float(idx), 1.0, 0.5, 0.25], dtype=np.float32)
        return [{"video_path": vpath, "timestamp_sec": 1.0, "feature_vector": vec.tobytes()}]

    monkeypatch.setattr(engine, "_extract_video_records", _fake_extract)

    # Run 1: Cancelled at video #9 -> first 8 videos must be persisted in .staging.sqlite (WAL)!
    with pytest.raises(vs.VideoIndexCancelledError):
        engine.build_index(video_files)

    staging_file = Path(f"{parquet_path}.staging.sqlite")
    assert staging_file.is_file()
    assert len(encode_calls) == 9

    # Run 2: Resume -> first 8 staged videos are NOT re-encoded, corrupt video #10 is isolated in .failures.json,
    #        all 9 valid videos publish to Parquet, and .staging.sqlite is immediately deleted!
    engine.task_state.finish({})
    engine.task_state.start()
    cancel_on_ninth["armed"] = False
    encode_calls.clear()

    report = engine.build_index(video_files)
    assert report["published"] is True
    assert report["resumed_from_stage"] == 8
    assert report["decoded"] == 9
    assert report["failed"] == 1
    assert set(encode_calls) == {video_files[8], corrupt_video}
    assert parquet_path.is_file()
    assert not staging_file.exists()
    assert not Path(f"{staging_file}-wal").exists()

    failures_file = Path(f"{parquet_path}.failures.json")
    assert failures_file.is_file()
    failures_data = json.loads(failures_file.read_text(encoding="utf-8"))["failures"]
    assert corrupt_video in failures_data

    # Run 3: Subsequent incremental_update skips unchanged corrupt video without re-encoding!
    encode_calls.clear()
    inc_report = engine.incremental_update([corrupt_video])
    assert inc_report["skipped_corrupt"] == 1
    assert encode_calls == []

    # Run 4: True Incremental Parquet Update (modify vid_00, delete vid_01, add vid_10 -> retain 7 unchanged!)
    Path(video_files[0]).write_bytes(b"modified-video-bytes-00000")
    new_vid = str(tmp_path / "vid_10.mp4")
    Path(new_vid).write_bytes(b"brand-new-video-10")
    updated_universe = [video_files[0]] + video_files[2:9] + [new_vid]

    encode_calls.clear()
    rebuild_report = engine.build_index(updated_universe)
    assert rebuild_report["published"] is True
    assert rebuild_report["retained"] == 7
    assert set(encode_calls) == {video_files[0], new_vid}
    indexed_set = {r["video_path"] for r in engine.frame_records}
    assert video_files[1] not in indexed_set
    assert new_vid in indexed_set and len(indexed_set) == 9


def test_video_search_parallel_remote_dispatch_bounds_hdd_semaphore(tmp_path, monkeypatch):
    _install_sandbox_fallbacks_if_needed(monkeypatch)
    import base64
    from services import remote_compute as _rc
    from services import video_search as vs

    parquet_path = tmp_path / "remote_video.parquet"
    engine = vs.VideoSearchEngine.__new__(vs.VideoSearchEngine)
    engine.parquet_path = str(parquet_path)
    engine.index = None
    engine.frame_records = []
    engine._initialized = True
    engine._model_type = "clip"
    engine._index_type = None
    engine._embedding_dim = 0
    engine._init_lock = threading.Lock()
    engine._index_lock = threading.Lock()
    engine._device = "cpu"
    engine._clip_model = None
    engine._torch_model = None
    engine._remote_encoder_signature = None
    engine._task_state = vs.VideoIndexTaskState()
    engine.task_state.start()

    vpaths = []
    for i in range(6):
        p = tmp_path / f"rvid_{i}.mp4"
        p.write_bytes(b"x" * 4096)
        vpaths.append(str(p))

    active_remote = 0
    peak_remote = 0
    guard = threading.Lock()

    def _fake_remote_index(vpath, *, model_spec=None):
        nonlocal active_remote, peak_remote
        with guard:
            active_remote += 1
            peak_remote = max(peak_remote, active_remote)
        try:
            time.sleep(0.03)
            vec = np.array([1.0, 0.5, 0.25, 0.125], dtype=np.float32)
            return {
                "dimension": 4,
                "encoder_signature": "clip:ViT-H-14:remote:fp32",
                "records": [{
                    "timestamp_sec": 0.5,
                    "vector_b64": base64.b64encode(vec.tobytes()).decode("ascii"),
                }],
            }
        finally:
            with guard:
                active_remote -= 1

    monkeypatch.setattr(_rc, "should_try_remote", lambda wl: wl == "video_search")
    monkeypatch.setattr(_rc, "get_remote_pipeline_settings", lambda wl=None: {"concurrency": 4})
    monkeypatch.setattr(_rc, "remote_index_video", _fake_remote_index)

    rep = engine.build_index(vpaths)
    assert rep["published"] is True
    assert rep["decoded"] == 6
    assert peak_remote >= 2  # Executed concurrently across remote GPU workers
    assert engine._get_hdd_semaphore()._value == 2  # Semaphore(2) cleanly released


# ──────────────────────────────────────────────────────────────────────────────
# 5. Face clustering FP16, universal remote_compute, shard resume, run cleanup,
#    and OOM-free vectorized FaceRecognitionService incremental centroids
# ──────────────────────────────────────────────────────────────────────────────

def test_face_worker_fp16_default_and_shard_edge_reuse(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "face_cluster_p100_worker_m3",
        Path(__file__).resolve().parents[1] / "scripts" / "face_cluster_p100_worker.py",
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    # Verify GpuIndexIVFFlatConfig receives co.useFloat16 = True by default and False when disabled
    recorded_fp16 = []

    class _FakeGpuConfig:
        def __init__(self):
            self.device = -1
            self.useFloat16 = False

    class _FakeGpuIndex:
        def __init__(self, _res, dim, nlist, _metric, cfg):
            recorded_fp16.append(bool(cfg.useFloat16))
            self.nprobe = 1

        def train(self, _x):
            pass

        def add(self, _x):
            pass

        def search(self, queries, k):
            n = len(queries)
            scores = np.ones((n, k), dtype=np.float32) * 0.95
            indices = np.zeros((n, k), dtype=np.int64)
            return scores, indices

    fake_faiss = SimpleNamespace(
        StandardGpuResources=lambda: object(),
        GpuIndexIVFFlatConfig=_FakeGpuConfig,
        GpuIndexIVFFlat=_FakeGpuIndex,
        METRIC_INNER_PRODUCT=0,
        normalize_L2=lambda arr: None,
    )
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)

    emb_path = tmp_path / "embs.npy"
    np.save(emb_path, np.ones((6, 4), dtype=np.float32))

    monkeypatch.delenv("AISMART_FACE_CLUSTER_FP16", raising=False)
    worker._faiss_gpu_worker(0, str(emb_path), 0, 3, str(tmp_path / "edges.gpu0.attempt1.bin"), 2, 0.8, 2, 1, 6, 6, 2)
    monkeypatch.setenv("AISMART_FACE_CLUSTER_FP16", "0")
    worker._faiss_gpu_worker(1, str(emb_path), 3, 6, str(tmp_path / "edges.gpu1.attempt1.bin"), 2, 0.8, 2, 1, 6, 6, 2)

    assert recorded_fp16 == [True, False]
    assert worker._find_reusable_completed_edge(tmp_path, "edges.gpu0") == tmp_path / "edges.gpu0.attempt1.bin"


def test_face_cluster_remote_compute_and_superseded_run_auto_purge(tmp_path, monkeypatch):
    _install_sandbox_fallbacks_if_needed(monkeypatch)
    import config
    from models import database
    from services import face_cluster_backends as backends
    from services import face_cluster_p100 as p100
    from services import remote_compute as _rc

    monkeypatch.setenv("AISMART_REMOTE_COMPUTE_MODE", "local")
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setenv("AISMART_FACE_CLUSTER_APPLY", "0")
    monkeypatch.delenv("AISMART_FACE_CLUSTER_TRANSPORT", raising=False)

    # Create stale/failed run directory to verify auto-purge
    stale_run = tmp_path / "face_cluster_runs" / "20200101-000000-stale"
    stale_run.mkdir(parents=True)
    (stale_run / "embeddings.npy").write_bytes(b"stale-8gb")
    (stale_run / "run.json").write_text(json.dumps({"state": "failed"}), encoding="utf-8")

    monkeypatch.setattr(_rc, "should_try_remote", lambda wl: wl == "face_cluster")
    monkeypatch.setattr(_rc, "is_remote_only", lambda wl: False)
    monkeypatch.setattr(_rc, "_select_ordered_targets", lambda wl: [{
        "node_id": "gpu-node-linux",
        "endpoint": "http://192.168.1.20:8790",
        "handshake": {"capabilities": {"faiss_gpu_ids": [0, 1, 2, 3, 4], "faiss_cpu_smoke": True}},
        "exec_plan": {"device": "auto", "effective_gpu_ids": [0, 1, 2, 3, 4]},
        "summary": {"gpu_ids": [0, 1, 2, 3, 4]},
    }])
    monkeypatch.setattr(
        backends.shutil, "disk_usage",
        lambda _p: SimpleNamespace(free=50 * 1024**3),
    )
    monkeypatch.setattr(
        _rc, "remote_cluster_embeddings",
        lambda embs, **kw: np.array([0, 0, 1, 1], dtype=np.int32),
    )

    engine = create_engine("sqlite:///" + str(tmp_path / "faces.db"))
    database.FacesBase.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        vecs = [
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.01, 0.99, 0.0, 0.0], dtype=np.float32),
        ]
        for idx, v in enumerate(vecs, start=1):
            session.add(database.Face(
                id=idx, file_id=idx, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10,
                det_score=0.9, embedding=v.tobytes(),
            ))
        session.commit()

        with pytest.raises(p100.FaceClusterApprovalRequired):
            p100.cluster_unassigned_faces(session, database.Face, database.Person)

        run_dirs = sorted(p for p in (tmp_path / "face_cluster_runs").iterdir() if p.is_dir())
        assert len(run_dirs) == 1
        active_run = run_dirs[0]
        assert active_run.name != stale_run.name  # Stale run auto-deleted!

        # Append a new unassigned face (id=5 > snapshot max_face_id=4) while staged -> verify & apply still succeed!
        session.add(database.Face(
            id=5, file_id=5, bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10,
            det_score=0.85, embedding=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32).tobytes(),
        ))
        session.commit()

        assert p100.verify_staged_cluster(session, database.Face, active_run)["sealed"] is True
        assert p100.apply_staged_cluster(session, database.Face, database.Person, active_run) == 2
        # Heavy NPY files inside applied run are purged, while Face #5 remains cleanly unassigned!
        assert not (active_run / "embeddings.npy").exists()
        assert session.query(database.Face).filter(database.Face.id == 5).one().person_id is None
    finally:
        session.close()
        engine.dispose()


def test_face_recognition_incremental_centroids_and_similar_never_load_face_blobs(tmp_path, monkeypatch):
    _install_sandbox_fallbacks_if_needed(monkeypatch)
    import config
    from models import database
    from services.face_recognition import FaceRecognitionService

    engine = create_engine("sqlite:///" + str(tmp_path / "faces_inc.db"))
    database.FacesBase.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    monkeypatch.setattr(database, "get_faces_session", SessionLocal)
    monkeypatch.setattr(config, "FACE_MATCH_THRESH", 0.75)

    s = SessionLocal()
    try:
        p1 = database.Person(id=1, name="Alice", face_count=2, cover_face_id=1)
        p2 = database.Person(id=2, name="Bob", face_count=1, cover_face_id=3)
        s.add_all([p1, p2])
        s.flush()
        s.add_all([
            database.Face(
                id=1, file_id=10, person_id=1, bbox_x1=0, bbox_y1=0, bbox_x2=5, bbox_y2=5,
                det_score=0.95, embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes(),
                face_image=b"NEVER_LOAD_BLOB_1",
            ),
            database.Face(
                id=2, file_id=11, person_id=1, bbox_x1=0, bbox_y1=0, bbox_x2=5, bbox_y2=5,
                det_score=0.90, embedding=np.array([0.98, 0.02, 0.0, 0.0], dtype=np.float32).tobytes(),
                face_image=b"NEVER_LOAD_BLOB_2",
            ),
            database.Face(
                id=3, file_id=12, person_id=2, bbox_x1=0, bbox_y1=0, bbox_x2=5, bbox_y2=5,
                det_score=0.92, embedding=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
                face_image=b"NEVER_LOAD_BLOB_3",
            ),
            # Unassigned face matching Alice's centroid
            database.Face(
                id=4, file_id=13, person_id=None, bbox_x1=0, bbox_y1=0, bbox_x2=5, bbox_y2=5,
                det_score=0.99, embedding=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32).tobytes(),
                face_image=b"NEVER_LOAD_BLOB_4",
            ),
            # Unassigned singleton face far from Alice & Bob
            database.Face(
                id=5, file_id=14, person_id=None, bbox_x1=0, bbox_y1=0, bbox_x2=5, bbox_y2=5,
                det_score=0.88, embedding=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32).tobytes(),
                face_image=b"NEVER_LOAD_BLOB_5",
            ),
        ])
        s.commit()
    finally:
        s.close()

    sql_log: list[str] = []
    from sqlalchemy import event

    @event.listens_for(engine, "before_cursor_execute")
    def _trace_sql(_conn, _cursor, statement, *_rest):
        sql_log.append(statement)

    try:
        svc = FaceRecognitionService()
        created = svc.cluster_faces()
        assert created == 1  # Face #4 matched Alice (Person 1), Face #5 created 1 new Person
        similar = svc.find_similar_faces(1, threshold=0.8, top_k=10)
        assert [item["face_id"] for item in similar] == [4, 2]
        # Confirm face_image BLOB column was NEVER selected in any SQL statement!
        assert not any("face_image" in stmt.lower() for stmt in sql_log)
    finally:
        engine.dispose()


# ──────────────────────────────────────────────────────────────────────────────
# 6. tag_directory_index temp_store=FILE, snapshot auto-purge & >50k switch
#    + tag_stats_inplace SQL GROUP BY ft.tag_id, ft.rank scene aggregation
# ──────────────────────────────────────────────────────────────────────────────

def _init_tag_env(tmp_path: Path, monkeypatch):
    import config
    from models.database import initialize_tag_store
    from services import tag_directory_index, tag_stats_inplace
    from services.tag_aggregate import close_tag_aggregate_resources

    db_dir = tmp_path / "database"
    stores_dir = db_dir / "tag_stores"
    stores_dir.mkdir(parents=True)
    files_path = db_dir / "files.db"

    with sqlite3.connect(files_path) as conn:
        conn.execute(
            "CREATE TABLE files("
            "id INTEGER PRIMARY KEY, relative_path TEXT NOT NULL, file_type TEXT NOT NULL, "
            "extension TEXT NOT NULL, modified_time TEXT, is_excluded INTEGER NOT NULL DEFAULT 0)"
        )
        conn.executemany(
            "INSERT INTO files VALUES(?,?,?,?,?,?)",
            [
                (i, f"DirA\\Sub{i % 2}\\img_{i}.jpg", "image", ".jpg", "2025-05-01 00:00:00", 0)
                for i in range(1, 9)
            ],
        )

    store_paths = {}
    for src in ("wd", "ram", "scene", "user"):
        sp = stores_dir / f"tags_{src}.db"
        initialize_tag_store(src, str(sp))
        store_paths[src] = sp

    with sqlite3.connect(store_paths["wd"]) as conn:
        conn.execute("INSERT INTO tags(id, name) VALUES(1, '1girl')")
        conn.executemany(
            "INSERT INTO file_tags(file_id, tag_id, confidence, source, rank) VALUES(?,?,?,?,?)",
            [(i, 1, 900, "wd", None) for i in range(1, 5)],
        )
        conn.execute("UPDATE tag_store_meta SET generation=1 WHERE id=1")
        conn.execute(
            "INSERT INTO tag_store_changes(generation,part_index,part_count,kind,payload_json) "
            "VALUES(1,0,1,'replace_files',?)",
            (json.dumps({"source": "wd", "file_ids": [1, 2, 3, 4], "tag_ids": []}),),
        )

    with sqlite3.connect(store_paths["scene"]) as conn:
        conn.executemany("INSERT INTO tags(id, name) VALUES(?, ?)", [(1, "beach"), (2, "forest")])
        conn.executemany(
            "INSERT INTO file_tags(file_id, tag_id, confidence, source, rank) VALUES(?,?,?,?,?)",
            [
                (1, 1, 920, "scene", 1),
                (2, 1, 840, "scene", 3),
                (3, 1, 760, "scene", 8),
                (4, 2, 880, "scene", 2),
            ],
        )
        conn.execute("UPDATE tag_store_meta SET generation=1 WHERE id=1")
        conn.execute(
            "INSERT INTO tag_store_changes(generation,part_index,part_count,kind,payload_json) "
            "VALUES(1,0,1,'replace_files',?)",
            (json.dumps({"source": "scene", "file_ids": [1, 2, 3, 4], "tag_ids": []}),),
        )

    monkeypatch.setattr(config, "DATABASE_PROFILE", "f", raising=False)
    monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir), raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(files_path), raising=False)
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores_dir), raising=False)
    monkeypatch.setattr(config, "TAGS_AGGREGATE_DB_PATH", str(stores_dir / "tags_all.db"), raising=False)
    for src, sp in store_paths.items():
        monkeypatch.setattr(config, f"TAGS_{src.upper()}_DB_PATH", str(sp), raising=False)
    monkeypatch.setenv("AISMART_TAG_DIRECTORY_INDEX_DIR", str(db_dir / "dir_index"))
    monkeypatch.setenv("AISMART_TAG_DIRECTORY_INDEX_PROFILES", "f")
    monkeypatch.setenv("AISMART_TAG_STATS_PROFILES", "f")

    tag_directory_index.reset_scheduler_for_tests()
    tag_stats_inplace.invalidate()
    close_tag_aggregate_resources()
    return tag_directory_index, tag_stats_inplace, store_paths, db_dir


def test_tag_directory_index_file_temp_store_snapshot_purge_and_50k_threshold_switch(tmp_path, monkeypatch):
    t_index, _t_stats, store_paths, db_dir = _init_tag_env(tmp_path, monkeypatch)
    idx_root = db_dir / "dir_index"

    # 1) Build first snapshot & verify PRAGMA temp_store == FILE (1) and logs/tmp exists
    built1 = t_index.build_full_index(run_id="snap-one")
    assert built1["status"] == "ready"
    snap1_path = Path(built1["database"])
    assert snap1_path.is_file()

    conn = t_index._connect_index(snap1_path, readonly=False)
    try:
        # SQLite PRAGMA temp_store: 1 == FILE
        assert tuple(conn.execute("PRAGMA temp_store").fetchone()) == (1,)
    finally:
        conn.close()
    assert (Path(__file__).resolve().parents[1] / "logs" / "tmp").is_dir()

    # Leave a stale pending file and build second snapshot -> both snap1 and stale pending must be purged!
    stale_pending = idx_root / "pending-abandoned.sqlite"
    stale_pending.write_bytes(b"stale")
    built2 = t_index.build_full_index(run_id="snap-two")
    assert built2["status"] == "ready"
    snap2_path = Path(built2["database"])
    assert snap2_path.is_file()
    assert not snap1_path.exists()
    assert not stale_pending.exists()

    # 2) Exceed AISMART_TAG_DIR_INCREMENTAL_MAX_FILES -> automatically switches to build_full_index(force=True)!
    monkeypatch.setenv("AISMART_TAG_DIR_INCREMENTAL_MAX_FILES", "3")
    with sqlite3.connect(store_paths["wd"]) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO file_tags(file_id, tag_id, confidence, source, rank) VALUES(?,?,?,?,?)",
            [(i, 1, 950, "wd", None) for i in range(5, 9)],
        )
        conn.execute("UPDATE tag_store_meta SET generation=2 WHERE id=1")
        conn.execute(
            "INSERT INTO tag_store_changes(generation,part_index,part_count,kind,payload_json) "
            "VALUES(2,0,1,'replace_files',?)",
            (json.dumps({"source": "wd", "file_ids": [5, 6, 7, 8], "tag_ids": []}),),
        )

    switched = t_index.update_index(sources=("wd",))
    assert switched["status"] == "ready"
    assert switched.get("switched_to_full_rebuild") is True
    assert switched.get("changed_files") == 4
    assert not snap2_path.exists()  # Superseded snap2 was also auto-purged on rebuild!
    remaining_snapshots = list(idx_root.glob("snapshot-*.sqlite*"))
    assert len(remaining_snapshots) == 1


def test_tag_stats_inplace_sql_scene_group_by_skips_cross_db_join_and_preserves_exact_ranks(tmp_path, monkeypatch):
    from services.tag_aggregate import TagFilterPolicy

    _t_index, t_stats, _store_paths, _db_dir = _init_tag_env(tmp_path, monkeypatch)

    executed_sql: list[str] = []
    orig_ro_conn = t_stats._read_only_connection

    def _traced_ro_conn(path):
        c = orig_ro_conn(path)
        if str(path).endswith("tags_scene.db"):
            c.set_trace_callback(executed_sql.append)
        return c

    monkeypatch.setattr(t_stats, "_read_only_connection", _traced_ro_conn)

    res = t_stats.build_tag_stats(source="scene", force=True)
    assert res["published"] is True

    scene_group_queries = [
        q for q in executed_sql
        if "from file_tags ft" in q.lower() and "group by ft.tag_id, ft.rank" in q.lower()
    ]
    assert len(scene_group_queries) == 1
    # Because is_excluded == 0 and MAX(id) == COUNT(*) and all 8 files are images, cross-DB JOIN is skipped!
    assert "join live_files.files" not in scene_group_queries[0].lower()

    monkeypatch.setattr(t_stats, "_read_only_connection", orig_ro_conn)
    stats_top5 = {it["id"]: it for it in t_stats.read_stats(TagFilterPolicy(scene_top_k=5))["items"]}
    stats_top25 = {it["id"]: it for it in t_stats.read_stats(TagFilterPolicy(scene_top_k=25))["items"]}

    assert stats_top5["scene:1"]["file_count"] == 2
    assert stats_top5["scene:1"]["avg_conf"] == pytest.approx((920.0 + 840.0) / 2.0)
    assert stats_top5["scene:2"]["file_count"] == 1
    assert stats_top5["scene:2"]["avg_conf"] == pytest.approx(880.0)

    assert stats_top25["scene:1"]["file_count"] == 3
    assert stats_top25["scene:1"]["avg_conf"] == pytest.approx((920.0 + 840.0 + 760.0) / 3.0)
