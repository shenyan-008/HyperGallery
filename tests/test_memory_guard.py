# PURPOSE: Comprehensive unit tests for services/memory_guard.py and all wired heavy loaders.
# WHEN: Run whenever modifying memory_guard.py, search/video/AI loaders, or FastAPI exception handlers.
# MAINTAIN: Use isolated tmp_path and monkeypatched memory budgets; never allocate real multi-GB buffers.
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_memory_guard_blocks_oversized_allocation_and_allows_safe(monkeypatch):
    from services import memory_guard as mg

    # Simulate an 8 GB NAS with 5.0 GB currently available
    monkeypatch.setattr(
        mg,
        "get_memory_info",
        lambda: {
            "total_bytes": 8 * 1024**3,
            "available_bytes": 5 * 1024**3,
            "host_total_bytes": 8 * 1024**3,
            "host_available_bytes": 5 * 1024**3,
            "cgroup_limit_bytes": None,
            "cgroup_used_bytes": None,
            "source": "proc_meminfo",
        },
    )
    # Safe budget = min(5GB * 0.75 = 3.75GB, 5GB - 0.5GB = 4.5GB) = 3.75 GB
    res = mg.check_memory_for_allocation("image_search_index", int(2.0 * 1024**3))
    assert res["ok"] is True and res["guarded"] is True

    # 19.93 GB FAISS index MUST be blocked cleanly
    with pytest.raises(mg.InsufficientMemoryError) as exc_info:
        mg.check_memory_for_allocation("image_search_index", int(19.93 * 1024**3), multiplier=1.15)
    err = exc_info.value
    assert err.feature == "image_search_index"
    detail = err.to_http_detail()
    assert detail["error_code"] == "insufficient_memory"
    assert detail["estimated_mb"] > detail["safe_budget_mb"]
    assert "以图搜图索引" in detail["detail"]


def test_memory_guard_respects_cgroup_tighter_than_host(monkeypatch):
    from services import memory_guard as mg

    # Simulate 64 GB host but 4 GB Docker container limit with 1.5 GB already used -> 2.5 GB avail
    monkeypatch.setattr(mg.os, "name", "posix")
    monkeypatch.setattr(mg, "_read_linux_proc_meminfo", lambda: (64 * 1024**3, 40 * 1024**3))
    monkeypatch.setattr(
        mg,
        "_read_linux_cgroup_memory",
        lambda: (4 * 1024**3, int(1.5 * 1024**3), "cgroup_v2"),
    )
    info = mg.get_memory_info()
    assert info["source"] == "cgroup_v2"
    assert info["total_bytes"] == 4 * 1024**3
    assert info["available_bytes"] == int(2.5 * 1024**3)

    # 3 GB allocation must be rejected under the 4 GB container limit
    with pytest.raises(mg.InsufficientMemoryError):
        mg.check_memory_for_allocation("video_search_index", 3 * 1024**3)


def test_memory_guard_disable_escape_hatch(monkeypatch):
    from services import memory_guard as mg

    monkeypatch.setenv("AISMART_MEMORY_GUARD_ENABLED", "0")
    monkeypatch.setattr(
        mg,
        "get_memory_info",
        lambda: {"total_bytes": 1024**3, "available_bytes": 256 * 1024**2},
    )
    res = mg.check_memory_for_allocation("image_search_index", 50 * 1024**3)
    assert res["ok"] is True and res["guarded"] is False


def test_search_index_store_blocks_before_faiss_read_index(tmp_path, monkeypatch):
    from services import memory_guard as mg
    from services import search_index_store as sis

    anchor = tmp_path / "f_features.parquet"
    idx_dir = Path(sis.index_dir(anchor))
    idx_dir.mkdir(parents=True, exist_ok=True)
    fake_idx = idx_dir / "index-run1.faiss"
    fake_idx.write_bytes(b"0" * 4096)
    (idx_dir / "manifest-run1.json").write_text(
        json.dumps({"format": 2, "generation_signature": "sig1", "index": "index-run1.faiss"}),
        encoding="utf-8",
    )
    (idx_dir / "current.json").write_text(
        json.dumps({"format": 2, "generation_signature": "sig1", "manifest": "manifest-run1.json"}),
        encoding="utf-8",
    )

    # Force memory guard to reject any file load
    monkeypatch.setattr(
        mg,
        "get_memory_info",
        lambda: {"total_bytes": 1024**3, "available_bytes": 128 * 1024**2},
    )
    faiss_called = []
    fake_faiss = SimpleNamespace(
        PyCallbackIOReader=lambda fn: fn,
        read_index=lambda _r: faiss_called.append(1),
    )
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)

    with pytest.raises(mg.InsufficientMemoryError) as exc_info:
        sis.load_current_index(str(anchor), "sig1")
    assert exc_info.value.feature == "image_search_index"
    assert faiss_called == [], "faiss.read_index must NEVER be called when memory guard blocks"


def test_image_pixels_guard_blocks_giant_collage_on_low_ram(monkeypatch):
    from services import memory_guard as mg

    monkeypatch.setattr(
        mg,
        "get_memory_info",
        lambda: {"total_bytes": 4 * 1024**3, "available_bytes": 1 * 1024**3},
    )
    # Normal 4000x3000 photo (96 MB) is fine
    assert mg.check_memory_for_image_pixels("image_decode", 4000, 3000)["ok"] is True
    # Giant 20000x15000 stitched collage (~2.4 GB RGBA+RGB) is blocked
    with pytest.raises(mg.InsufficientMemoryError):
        mg.check_memory_for_image_pixels("image_decode", 20000, 15000)


def test_fastapi_global_memory_guard_returns_503_json():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from starlette.responses import JSONResponse
    from services.memory_guard import InsufficientMemoryError

    test_app = FastAPI()

    @test_app.exception_handler(InsufficientMemoryError)
    async def _handler(_req, exc: InsufficientMemoryError):
        return JSONResponse(status_code=503, content=exc.to_http_detail())

    @test_app.get("/boom")
    def _boom():
        raise InsufficientMemoryError(
            "image_search_index",
            estimated_bytes=20 * 1024**3,
            available_bytes=6 * 1024**3,
            safe_budget_bytes=4 * 1024**3,
            total_bytes=8 * 1024**3,
        )

    client = TestClient(test_app)
    resp = client.get("/boom")
    assert resp.status_code == 503
    body = resp.json()
    assert body["error_code"] == "insufficient_memory"
    assert body["feature"] == "image_search_index"
    assert body["estimated_mb"] == 20480.0


def test_idle_ttl_eviction_and_touch_refresh(monkeypatch):
    import time
    from services import memory_guard as mg

    released = []
    mg.register_resident(
        "test_idle_res",
        lambda: released.append("unloaded"),
        estimated_bytes=2 * 1024**3,
        idle_ttl_sec=0.05,
    )
    assert "test_idle_res" in mg.get_resident_summary()
    mg.touch_resident("test_idle_res")
    assert mg.reclaim_idle_residents(force=False) == []
    time.sleep(0.08)
    reclaimed = mg.reclaim_idle_residents(force=False)
    assert reclaimed == ["test_idle_res"]
    assert released == ["unloaded"]
    assert "test_idle_res" not in mg.get_resident_summary()


def test_cross_engine_reclamation_frees_other_index_before_refusing(monkeypatch):
    from services import memory_guard as mg

    state = {"avail_gb": 2.0}

    def fake_mem():
        return {
            "total_bytes": 8 * 1024**3,
            "available_bytes": int(state["avail_gb"] * 1024**3),
        }

    monkeypatch.setattr(mg, "get_memory_info", fake_mem)

    def release_image_idx():
        # Unloading idle image search index frees 4 GB back to OS
        state["avail_gb"] += 4.0

    mg.register_resident(
        "image_search_index",
        release_image_idx,
        estimated_bytes=4 * 1024**3,
        idle_ttl_sec=300.0,
    )
    try:
        # Video search needs 3 GB (initially > 2 GB * 0.75 = 1.5 GB),
        # so memory_guard automatically evicts image_search_index -> 6 GB avail -> succeeds!
        res = mg.check_memory_for_allocation("video_search_index", 3 * 1024**3)
        assert res["ok"] is True
        assert state["avail_gb"] == 6.0
        assert "image_search_index" not in mg.get_resident_summary()
    finally:
        mg.unregister_resident("image_search_index")


def test_image_search_falls_back_to_streaming_parquet_when_memory_tight(tmp_path, monkeypatch):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from services import memory_guard as mg
    from services import search_index_store as sis
    from services.image_search import ImageSearchEngine

    sig = "v2|search|test|sig"
    anchor = tmp_path / "f_features.parquet"
    vec_store = tmp_path / "f_features-run1.parquet"
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    table = pa.table({
        "file_id": [10, 20, 30],
        "file_path": ["a.jpg", "b.jpg", "c.jpg"],
        "generation_signature": [sig, sig, sig],
        "feature_vector": [v1.tobytes(), v2.tobytes(), v3.tobytes()],
    })
    pq.write_table(table, vec_store)

    idx_dir = Path(sis.index_dir(anchor))
    idx_dir.mkdir(parents=True, exist_ok=True)
    (idx_dir / "index-run1.faiss").write_bytes(b"0" * 4096)
    (idx_dir / "manifest-run1.json").write_text(
        json.dumps({
            "format": 2,
            "generation_signature": sig,
            "vector_store": vec_store.name,
            "index": "index-run1.faiss",
            "index_size": 20 * 1024**3,
        }),
        encoding="utf-8",
    )
    (idx_dir / "current.json").write_text(
        json.dumps({"format": 2, "generation_signature": sig, "manifest": "manifest-run1.json"}),
        encoding="utf-8",
    )

    # Simulate an 8 GB NAS that cannot load the FAISS index into RAM
    monkeypatch.setattr(
        mg,
        "get_memory_info",
        lambda: {"total_bytes": 8 * 1024**3, "available_bytes": 128 * 1024**2},
    )

    engine = ImageSearchEngine.__new__(ImageSearchEngine)
    engine.parquet_path = str(anchor)
    engine.index = None
    engine.file_mapping = []
    engine._index_type = None
    engine._index_returns_file_ids = False
    engine._index_lock = __import__("threading").RLock()
    engine._init_lock = __import__("threading").Lock()
    engine._initialized = False
    monkeypatch.setattr(
        engine,
        "_file_paths_for_ids",
        lambda ids: {10: "a.jpg", 20: "b.jpg", 30: "c.jpg"},
    )

    assert engine._load_persistent_index(generation_signature=sig) is True
    assert engine.index is None
    assert engine._index_type == "parquet_streaming"

    hits = engine.search(query_embedding=v2, top_k=2, threshold=0.5)
    assert len(hits) == 1
    assert hits[0]["file_path"] == "b.jpg"
    assert hits[0]["similarity"] == 100.0


def test_video_search_falls_back_to_streaming_parquet_when_memory_tight(tmp_path, monkeypatch):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from services import memory_guard as mg
    from services.video_search import VideoSearchEngine

    sig = "clip:test"
    pq_path = tmp_path / "f_video_features.parquet"
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    table = pa.table({
        "video_path": ["clip_a.mp4", "clip_b.mp4"],
        "timestamp_sec": [1.5, 4.0],
        "feature_vector": [v1.tobytes(), v2.tobytes()],
        "encoder_signature": [sig, sig],
    })
    pq.write_table(table, pq_path)

    monkeypatch.setattr(
        mg,
        "get_memory_info",
        lambda: {"total_bytes": 4 * 1024**3, "available_bytes": 128 * 1024**2},
    )

    engine = VideoSearchEngine.__new__(VideoSearchEngine)
    engine.parquet_path = str(pq_path)
    engine.index = None
    engine.frame_records = []
    engine._index_type = None
    engine._index_lock = __import__("threading").RLock()
    engine._init_lock = __import__("threading").Lock()
    engine._initialized = False
    engine._remote_encoder_signature = sig
    monkeypatch.setattr(engine, "_resolve_read_parquet_path", lambda: str(pq_path))
    monkeypatch.setattr(engine, "encode_query_bytes", lambda _b: v2)

    engine._load_index_from_parquet()
    assert engine.index is None
    assert engine._index_type == "parquet_streaming"

    hits = engine.search_frames(b"fake-query", top_k=5, threshold=0.5)
    assert len(hits) == 1
    assert hits[0]["video_path"] == "clip_b.mp4"
    assert hits[0]["timestamp_sec"] == 4.0
    assert hits[0]["similarity"] == 100.0


def test_sqlite_memory_profile_tiers_and_override(monkeypatch):
    from services import memory_guard as mg

    monkeypatch.delenv("AISMART_SQLITE_CACHE_KB", raising=False)

    monkeypatch.setattr(mg, "get_memory_info", lambda: {"total_bytes": 8 * 1024**3, "available_bytes": 4 * 1024**3})
    low = mg.get_sqlite_memory_profile()
    assert low["tier"] == "low"
    assert low["db_cache_kb"] == -16000
    assert low["thumb_mmap_bytes"] == 268435456
    assert low["thumb_lru_mb"] == 128

    monkeypatch.setattr(mg, "get_memory_info", lambda: {"total_bytes": 16 * 1024**3, "available_bytes": 10 * 1024**3})
    med = mg.get_sqlite_memory_profile()
    assert med["tier"] == "medium"
    assert med["db_cache_kb"] == -32000
    assert med["thumb_mmap_bytes"] == 536870912

    monkeypatch.setattr(mg, "get_memory_info", lambda: {"total_bytes": 64 * 1024**3, "available_bytes": 48 * 1024**3})
    high = mg.get_sqlite_memory_profile()
    assert high["tier"] == "high"
    assert high["db_cache_kb"] == -64000
    assert high["thumb_mmap_bytes"] == 3000000000
    assert high["thumb_read_workers"] == 16

    monkeypatch.setenv("AISMART_SQLITE_CACHE_KB", "-12000")
    overridden = mg.get_sqlite_memory_profile()
    assert overridden["db_cache_kb"] == -12000


def test_idle_maintenance_runs_registered_hooks_and_thumb_store(tmp_path):
    from services import memory_guard as mg
    from services.thumb_store import ThumbnailStore

    db_path = tmp_path / "thumbs.db"
    store = ThumbnailStore(str(db_path))
    store.initialize()
    store.save("a/b", b"fake-avif-bytes")

    called = []
    mg.register_idle_maintenance("test_thumb_maint", lambda: (store.run_idle_maintenance(), called.append(1)), interval_sec=60.0)
    try:
        ran = mg.run_idle_maintenance(force=True)
        assert "test_thumb_maint" in ran
        assert called == [1]
    finally:
        mg.unregister_idle_maintenance("test_thumb_maint")
        mg.stop_reaper()
        store.close()


def test_gallery_order_hint_covers_resolution_and_created_time():
    from routes.gallery import _gallery_order_hint, LARGE_FOLDER_FILE_COUNT

    # Full library
    assert _gallery_order_hint(folder="", folder_size=None, sort_by="resolution") == "idx_files_excl_res_id_rp"
    assert _gallery_order_hint(folder="", folder_size=None, sort_by="created_time") == "idx_files_excl_ctime_id_rp"

    # Large folder
    assert _gallery_order_hint(
        folder="C\\MetArt.com", folder_size=LARGE_FOLDER_FILE_COUNT + 1000, sort_by="resolution"
    ) == "idx_files_excl_res_id_rp"
    assert _gallery_order_hint(
        folder="C\\MetArt.com", folder_size=LARGE_FOLDER_FILE_COUNT + 1000, sort_by="created_time"
    ) == "idx_files_excl_ctime_id_rp"

    # Small folder stays on range scan (no forced global index)
    assert _gallery_order_hint(folder="SmallDir", folder_size=200, sort_by="resolution") == ""
    assert _gallery_order_hint(folder="SmallDir", folder_size=200, sort_by="created_time") == ""
