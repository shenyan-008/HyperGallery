from __future__ import annotations

import subprocess
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.media_tools import ffmpeg_executable


def _make_phase2_app(tmp_path, monkeypatch):
    import config
    from routes import ssd_cache as ssd_routes
    from routes import viewer as viewer_mod
    from services import video as video_mod
    from services.media_ssd_cache import media_ssd_cache
    from services.video_codec_cache import reset_codec_cache_for_tests

    src_dir = tmp_path / "source"
    src_dir.mkdir(exist_ok=True)
    db_dir = tmp_path / "db"
    db_dir.mkdir(exist_ok=True)
    cache_dir = tmp_path / "ssd_cache"

    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "settings.db"))
    monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir))
    monkeypatch.setattr(config, "SOURCE_DIR", str(src_dir))
    monkeypatch.setattr(viewer_mod, "SOURCE_DIR", str(src_dir))
    monkeypatch.setattr(video_mod, "SOURCE_DIR", str(src_dir))
    reset_codec_cache_for_tests()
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


def test_real_ffmpeg_codec_routing_l1_direct_l2_remux_l3_cached_transcode_and_ssd_sprite(tmp_path, monkeypatch):
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        pytest.skip("FFmpeg unavailable in test environment")

    app, src_dir, _ = _make_phase2_app(tmp_path, monkeypatch)
    client = TestClient(app)

    # 1. Real L1 native MP4 (8-bit H.264 + AAC)
    mp4_native = src_dir / "l1_native.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(mp4_native),
        ],
        check=True, timeout=20,
    )

    r_l1 = client.get("/api/video/l1_native.mp4", headers={"Range": "bytes=0-1023"})
    assert r_l1.status_code == 206
    assert r_l1.headers.get("X-Playback-Mode") == "direct"

    # 2. Real L2 MKV containing 8-bit H.264 + AAC -> lossless Remux into SSD cache (no video re-encode!)
    mkv_h264 = src_dir / "l2_h264.mkv"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(mp4_native),
            "-c", "copy", str(mkv_h264),
        ],
        check=True, timeout=20,
    )
    r_l2_1 = client.get("/api/video/l2_h264.mkv", headers={"Range": "bytes=0-1023"})
    assert r_l2_1.status_code == 206
    assert r_l2_1.headers.get("X-Playback-Mode") == "remux"
    assert r_l2_1.headers.get("X-Transcode-Route") == "local-remux:remux_copy_mp4"
    assert r_l2_1.headers.get("X-Media-Cache") == "miss"

    # Second open hits SSD cache directly!
    r_l2_2 = client.get("/api/video/l2_h264.mkv", headers={"Range": "bytes=0-1023"})
    assert r_l2_2.status_code == 206
    assert r_l2_2.headers.get("X-Transcode-Route") == "ssd-cache:remux"
    assert r_l2_2.headers.get("X-Media-Cache") == "hit"

    # 3. Real deceptive MP4 containing AC-3 audio (causes silent playback in browsers if direct-played!)
    mp4_ac3 = src_dir / "l2_ac3.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "ac3", "-shortest", str(mp4_ac3),
        ],
        check=True, timeout=20,
    )
    r_ac3 = client.get("/api/video/l2_ac3.mp4", headers={"Range": "bytes=0-1023"})
    assert r_ac3.status_code == 206
    assert r_ac3.headers.get("X-Playback-Mode") == "remux_audio"
    assert r_ac3.headers.get("X-Transcode-Route") == "local-remux:remux_aac_mp4"

    # 4. Real deceptive MP4 containing MPEG-4 ASP video (causes black screen in browsers!)
    mp4_mpeg4 = src_dir / "l3_mpeg4.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=2",
            "-c:v", "mpeg4", "-q:v", "5", str(mp4_mpeg4),
        ],
        check=True, timeout=20,
    )
    meta_mpeg4 = client.get("/api/video-meta/l3_mpeg4.mp4").json()
    assert meta_mpeg4["video_codec"] == "mpeg4"
    assert meta_mpeg4["needs_transcode"] is True
    assert meta_mpeg4["playback_mode"] == "transcode"

    # First play streams & tees into SSD cache
    r_l3_1 = client.get("/api/video/l3_mpeg4.mp4?sid=p2-tab")
    assert r_l3_1.status_code == 200
    assert len(r_l3_1.content) > 4096
    assert r_l3_1.headers.get("X-Media-Cache") == "miss"

    # Wait briefly for background faststart + SSD cache commit thread
    for _ in range(60):
        st = client.get("/api/media/ssd-cache/status").json()
        if st["by_kind"]["video_transcode"]["count"] >= 1:
            break
        time.sleep(0.05)

    # Second open hits SSD cache as native 206 Range seekable MP4 (even with zero GPU/transcode)!
    r_l3_2 = client.get("/api/video/l3_mpeg4.mp4", headers={"Range": "bytes=0-1023"})
    assert r_l3_2.status_code == 206
    assert r_l3_2.headers.get("X-Transcode-Route") == "ssd-cache:transcode"
    assert r_l3_2.headers.get("X-Media-Cache") == "hit"

    meta_after = client.get("/api/video-meta/l3_mpeg4.mp4").json()
    assert meta_after["cached_in_ssd"] is True
    assert meta_after["needs_transcode"] is False

    # 5. Video sprite stores cleanly into the unified SSD media cache pool
    sp = client.get("/api/video-sprite-meta/l1_native.mp4").json()
    assert sp["available"] is True
    st_final = client.get("/api/media/ssd-cache/status").json()
    assert st_final["by_kind"]["video_sprite"]["count"] >= 1
    assert st_final["buckets"]["video"]["count"] >= 4
