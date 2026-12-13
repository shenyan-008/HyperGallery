from __future__ import annotations

import subprocess

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.media_tools import ffmpeg_executable


def _make_phase3_app(tmp_path, monkeypatch):
    import config
    from routes import ssd_cache as ssd_routes
    from routes import viewer as viewer_mod
    from services import video as video_mod
    from services.media_ssd_cache import media_ssd_cache
    from services.video_codec_cache import reset_codec_cache_for_tests
    from services.video_hls_cache import hls_manager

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
    hls_manager.shutdown_all()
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


def test_real_ffmpeg_ondemand_hls_vod_playlist_random_seek_and_ssd_cache_reuse(tmp_path, monkeypatch):
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        pytest.skip("FFmpeg unavailable in test environment")

    app, src_dir, _ = _make_phase3_app(tmp_path, monkeypatch)
    client = TestClient(app)

    # Create a real 32s MKV video -> 8 segments of 4s (seg_00000 .. seg_00007)
    mkv = src_dir / "long_clip.mkv"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=32",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=32",
            "-c:v", "mpeg4", "-q:v", "6", "-c:a", "aac", "-shortest", str(mkv),
        ],
        check=True, timeout=30,
    )

    # 1. Request standard VOD M3U8 playlist
    r_m3u8 = client.get("/api/video-hls-playlist/long_clip.mkv?q=480p&sid=hls-tab-1")
    assert r_m3u8.status_code == 200
    assert "application/vnd.apple.mpegurl" in r_m3u8.headers["content-type"]
    body = r_m3u8.text
    assert "#EXTM3U" in body
    assert "#EXT-X-PLAYLIST-TYPE:VOD" in body
    assert "name=init.mp4" in body
    assert "name=seg_00000.m4s" in body
    assert "name=seg_00006.m4s" in body
    assert "#EXT-X-ENDLIST" in body

    # 2. Fetch init.mp4 and seg_00000.m4s -> triggers window 0..5 generation into SSD cache
    r_init = client.get("/api/video-hls-seg/long_clip.mkv?q=480p&sid=hls-tab-1&name=init.mp4")
    assert r_init.status_code == 200
    assert len(r_init.content) > 200
    assert b"ftyp" in r_init.content[:64]

    r_seg0 = client.get("/api/video-hls-seg/long_clip.mkv?q=480p&sid=hls-tab-1&name=seg_00000.m4s")
    assert r_seg0.status_code == 200
    assert len(r_seg0.content) > 500
    assert b"moof" in r_seg0.content[:1024]

    # 3. Random seek far ahead to seg_00006.m4s (24s mark) -> generates on-demand window starting at 6
    r_seg6 = client.get("/api/video-hls-seg/long_clip.mkv?q=480p&sid=hls-tab-1&name=seg_00006.m4s")
    assert r_seg6.status_code == 200
    assert len(r_seg6.content) > 500
    assert b"moof" in r_seg6.content[:1024]

    # Verify jumped fMP4 segment carries exact seek timestamp (~24s) via real ffprobe (critical for MSE seeking!)
    from services.media_tools import ffprobe_executable
    import json
    ffprobe = ffprobe_executable()
    if ffprobe:
        probe_mp4 = tmp_path / "probe_seg6.mp4"
        probe_mp4.write_bytes(r_init.content + r_seg6.content)
        pr = subprocess.run(
            [
                ffprobe, "-v", "error", "-select_streams", "v:0",
                "-read_intervals", "%+#1", "-show_entries", "packet=pts_time",
                "-of", "json", str(probe_mp4),
            ],
            capture_output=True, text=True, check=True, timeout=10,
        )
        pkts = json.loads(pr.stdout).get("packets") or []
        assert pkts, pr.stdout
        pts0 = float(pkts[0]["pts_time"])
        assert 23.0 <= pts0 <= 25.0, f"seg_00006 pts_time should align to ~24s, got {pts0}"

    # 4. Seeking BACK to seg_00000.m4s -> 0ms SSD cache HIT (reuses previously transcoded segment!)
    r_seg0_again = client.get("/api/video-hls-seg/long_clip.mkv?q=480p&sid=hls-tab-1&name=seg_00000.m4s")
    assert r_seg0_again.status_code == 200
    assert r_seg0_again.headers.get("X-Media-Cache") == "hit"
    assert r_seg0_again.content == r_seg0.content

    # 5. Verify HLS directory is registered and accounted inside unified SSD media cache pool
    stats = client.get("/api/media/ssd-cache/status").json()
    assert stats["by_kind"]["video_hls"]["count"] == 1
    assert stats["by_kind"]["video_hls"]["bytes"] > len(r_init.content) + len(r_seg0.content)

    # 6. Clearing video cache removes the HLS directory cleanly
    clr = client.post("/api/media/ssd-cache/clear", json={"kind": "video"})
    assert clr.status_code == 200
    assert clr.json()["stats"]["by_kind"]["video_hls"]["count"] == 0


def test_real_ffmpeg_hls_silent_and_odd_dimension_video(tmp_path, monkeypatch):
    """Verify silent videos (no audio track) & odd dimensions encode cleanly and report X-HLS-Has-Audio: 0."""
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        pytest.skip("FFmpeg unavailable in test environment")

    app, src_dir, _ = _make_phase3_app(tmp_path, monkeypatch)
    client = TestClient(app)

    # Create a real 12s silent video with ODD width/height (321x241) in MKV
    silent_mkv = src_dir / "silent_odd.mkv"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=321x241:rate=15:duration=12",
            "-an", "-c:v", "mpeg4", "-q:v", "6", str(silent_mkv),
        ],
        check=True, timeout=30,
    )

    r_m3u8 = client.get("/api/video-hls-playlist/silent_odd.mkv?q=original&sid=silent-tab")
    assert r_m3u8.status_code == 200
    assert r_m3u8.headers.get("X-HLS-Has-Audio") == "0"

    r_init = client.get("/api/video-hls-seg/silent_odd.mkv?q=original&sid=silent-tab&name=init.mp4")
    assert r_init.status_code == 200
    assert b"avcC" in r_init.content
    assert b"mp4a" not in r_init.content

    r_seg2 = client.get("/api/video-hls-seg/silent_odd.mkv?q=original&sid=silent-tab&name=seg_00002.m4s")
    assert r_seg2.status_code == 200
    assert b"moof" in r_seg2.content[:1024]
