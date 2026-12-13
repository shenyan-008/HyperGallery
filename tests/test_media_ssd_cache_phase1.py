from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_phase1_app(tmp_path, monkeypatch):
    import config
    from routes import ssd_cache as ssd_routes
    from routes import viewer as viewer_mod
    from services.media_ssd_cache import media_ssd_cache

    src_dir = tmp_path / "source"
    src_dir.mkdir(exist_ok=True)
    cache_dir = tmp_path / "ssd_cache"
    settings_db = tmp_path / "settings.db"

    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(settings_db))
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "db"))
    monkeypatch.setattr(config, "SOURCE_DIR", str(src_dir))
    monkeypatch.setattr(viewer_mod, "SOURCE_DIR", str(src_dir))
    media_ssd_cache.reset_metrics_for_tests()
    media_ssd_cache.update_config({
        "enabled": True,
        "cache_dir": str(cache_dir),
        "max_gb": 1.0,
        "min_free_gb": 0.5,
        "min_free_ratio": 0.01,
    })

    app = FastAPI()
    app.include_router(viewer_mod.viewer_router)
    app.include_router(ssd_routes.ssd_cache_router)
    return app, src_dir, cache_dir


def test_ssd_cache_smart_decay_protects_videos_over_cold_originals_and_enforces_probation(tmp_path, monkeypatch):
    import config
    from services.media_ssd_cache import (
        KIND_ORIGINAL_IMAGE,
        KIND_VIDEO_TRANSCODE,
        KIND_VIEWPORT_IMAGE,
        MediaSSDCache,
    )

    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "settings.db"))
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "db"))
    fake_clock = {"t": 1_700_000_000.0}
    fake_du = lambda _p: SimpleNamespace(total=100 * 1024**3, used=10 * 1024**3, free=90 * 1024**3)
    pool = MediaSSDCache(disk_usage_fn=fake_du, now_fn=lambda: fake_clock["t"])

    # Configure a tiny 0.25 GiB pool via update_config, then override max_gb in cache for tight math
    cache_dir = tmp_path / "pool"
    pool.update_config({
        "enabled": True,
        "cache_dir": str(cache_dir),
        "max_gb": 0.25,
        "min_free_gb": 0.5,
        "min_free_ratio": 0.01,
        "eviction_policy": "smart_decay",
        "half_life_days": 7.0,
    })
    # Force a tight 1 MiB cap directly in cached config to test deterministic eviction
    pool._config_cache["max_gb"] = 1.0 / 1024.0  # 1 MiB

    # 1. Insert protected video (350 KB, weight=3.0) + viewport (250 KB, weight=2.0)
    vid = pool.put_file_atomic(
        KIND_VIDEO_TRANSCODE, "v/clip.mkv", 1000, 1, data=b"V" * (350 * 1024), ext=".mp4", zone="protected"
    )
    vp = pool.put_file_atomic(
        KIND_VIEWPORT_IMAGE, "p/giant.jpg", 2000, 2, data=b"P" * (250 * 1024), ext=".webp", zone="protected"
    )
    assert vid is not None and vp is not None

    # 2. Flood cold originals into probation zone (5 × 120 KB = 600 KB > 20% probation cap ~204 KB)
    for i in range(5):
        fake_clock["t"] += 10.0
        pool.put_file_atomic(
            KIND_ORIGINAL_IMAGE, f"cold/img_{i}.jpg", 3000 + i, 3, data=b"O" * (120 * 1024), ext=".jpg", zone="probation"
        )

    # Video and viewport MUST survive the cold-original flood!
    assert pool.get_entry(KIND_VIDEO_TRANSCODE, "v/clip.mkv", 1000, 1) is not None
    assert pool.get_entry(KIND_VIEWPORT_IMAGE, "p/giant.jpg", 2000, 2) is not None
    stats = pool.get_stats()
    assert stats["probation_bytes"] <= int(0.25 * 1024 * 1024)


def test_ssd_cache_lru_ttl_expires_stale_entries_and_respects_disk_headroom(tmp_path, monkeypatch):
    import config
    from services.media_ssd_cache import KIND_ORIGINAL_IMAGE, MediaSSDCache

    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "settings.db"))
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "db"))
    fake_clock = {"t": 1_700_000_000.0}
    free_state = {"free": 50 * 1024**3}
    fake_du = lambda _p: SimpleNamespace(total=100 * 1024**3, used=50 * 1024**3, free=free_state["free"])
    pool = MediaSSDCache(disk_usage_fn=fake_du, now_fn=lambda: fake_clock["t"])
    pool.update_config({
        "enabled": True,
        "cache_dir": str(tmp_path / "ttl_pool"),
        "max_gb": 1.0,
        "min_free_gb": 10.0,
        "min_free_ratio": 0.05,
        "eviction_policy": "lru_ttl",
        "max_age_days": 7,
    })

    pool.put_file_atomic(KIND_ORIGINAL_IMAGE, "a.jpg", 100, 1, data=b"A" * 4096, ext=".jpg")
    assert pool.get_entry(KIND_ORIGINAL_IMAGE, "a.jpg", 100, 1) is not None

    # Advance 8 days -> expired and auto-removed on read/evict
    fake_clock["t"] += 8 * 86400.0
    assert pool.get_entry(KIND_ORIGINAL_IMAGE, "a.jpg", 100, 1) is None

    # Disk free headroom drops below min_free_gb (10 GB) -> refuses new writes safely
    free_state["free"] = 2 * 1024**3
    denied = pool.put_file_atomic(KIND_ORIGINAL_IMAGE, "b.jpg", 100, 2, data=b"B" * 4096, ext=".jpg")
    assert denied is None


def test_api_file_revisit_promotion_viewport_2k_and_ssd_settings_routes(tmp_path, monkeypatch):
    from PIL import Image

    app, src_dir, _ = _make_phase1_app(tmp_path, monkeypatch)
    client = TestClient(app)

    # Create a real 3200x2000 JPEG image
    pic = src_dir / "big_scene.jpg"
    Image.new("RGB", (3200, 2000), color=(40, 120, 200)).save(pic, format="JPEG", quality=92)

    # 1. First visit to /api/file -> miss (original_first_visit_cache=False, does NOT write cold file)
    r1 = client.get("/api/file/big_scene.jpg")
    assert r1.status_code == 200
    assert r1.headers.get("X-Media-Cache") == "miss"

    # 2. Second visit -> revisit>=2 promotes asynchronously into SSD cache protected zone
    r2 = client.get("/api/file/big_scene.jpg")
    assert r2.status_code == 200
    # Give background copy thread a moment to finish
    for _ in range(40):
        st = client.get("/api/media/ssd-cache/status").json()
        if st["buckets"]["original_image"]["count"] >= 1:
            break
        time.sleep(0.05)

    # 3. Third visit -> served directly from SSD cache!
    r3 = client.get("/api/file/big_scene.jpg")
    assert r3.status_code == 200
    assert r3.headers.get("X-Media-Cache") == "hit"
    assert r3.content == pic.read_bytes()

    # 4. 2K viewport proxy builds downscaled WebP/JPEG into SSD cache, second hit is cached + 304
    v1 = client.get("/api/file-viewport/big_scene.jpg?max_edge=1600")
    assert v1.status_code == 200
    assert v1.headers.get("X-Viewport-Proxy") == "1"
    assert v1.headers.get("X-Media-Cache") == "miss"
    assert v1.headers.get("Content-Encoding") == "identity"
    v_etag = v1.headers["ETag"]

    v2 = client.get("/api/file-viewport/big_scene.jpg?max_edge=1600")
    assert v2.status_code == 200
    assert v2.headers.get("X-Media-Cache") == "hit"

    v304 = client.get("/api/file-viewport/big_scene.jpg?max_edge=1600", headers={"If-None-Match": v_etag})
    assert v304.status_code == 304

    # 5. Settings update + clear route
    upd = client.post("/api/media/ssd-cache/config", json={"max_gb": 120, "eviction_policy": "lru"})
    assert upd.status_code == 200
    assert upd.json()["config"]["max_gb"] == 120.0
    assert upd.json()["config"]["eviction_policy"] == "lru"

    clr = client.post("/api/media/ssd-cache/clear", json={})
    assert clr.status_code == 200
    assert clr.json()["removed"] >= 2
    assert clr.json()["stats"]["total_entries"] == 0


def test_ssd_cache_rejects_unsafe_custom_paths_and_sweeps_orphaned_temps(tmp_path, monkeypatch):
    app, src_dir, cache_dir = _make_phase1_app(tmp_path, monkeypatch)
    from services.media_ssd_cache import media_ssd_cache
    client = TestClient(app)

    # 1. Rejects SOURCE_DIR, subdir inside SOURCE_DIR, DATABASE_DIR itself, and drive root
    for bad_dir in (
        str(src_dir),
        str(src_dir / "nested"),
        str(tmp_path / "db"),
        os.path.splitdrive(str(tmp_path))[0] + os.sep,
    ):
        r = client.post("/api/media/ssd-cache/config", json={"cache_dir": bad_dir})
        assert r.status_code == 400, f"expected 400 for unsafe cache_dir={bad_dir}, got {r.status_code}"

    # 2. Orphan stale dot-prefixed temp files are swept on evict while fresh ones survive
    stale_tmp = cache_dir / ".remux_crashed.mp4"
    fresh_tmp = cache_dir / ".tee_active.fmp4"
    stale_tmp.write_bytes(b"stale")
    fresh_tmp.write_bytes(b"fresh")
    old_ts = time.time() - 7200.0
    os.utime(stale_tmp, (old_ts, old_ts))

    cleaned = media_ssd_cache._cleanup_stale_temp_artifacts(cache_dir, max_age_sec=3600.0)
    assert cleaned >= 1
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()
