from __future__ import annotations

import os
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


def test_detect_local_gpu_and_build_encoder_args(monkeypatch):
    from services import video as v

    nvenc_args = v.build_video_encoder_args("h264_nvenc", crf="23")
    assert nvenc_args[:2] == ["-c:v", "h264_nvenc"]
    assert "-cq" in nvenc_args

    cpu_args = v.build_video_encoder_args("libx264", crf="25", cpu_preset="ultrafast", baseline=True)
    assert cpu_args[:2] == ["-c:v", "libx264"]
    assert "-profile:v" in cpu_args

    # Respects explicit disable env var
    monkeypatch.setenv("AISMART_LOCAL_VIDEO_HWENC", "0")
    assert v.detect_local_gpu_video_encoder(force_refresh=True) is None


def test_serve_video_follows_local_gpu_then_remote_then_cpu(tmp_path, monkeypatch):
    from routes import viewer as viewer_mod
    from services import remote_compute as rc
    from services import video as video_mod

    mkv = tmp_path / "clip.mkv"
    mkv.write_bytes(b"fake-mkv")

    monkeypatch.setattr(viewer_mod, "SOURCE_DIR", str(tmp_path))
    monkeypatch.setattr(video_mod, "get_playable_video", lambda rel, ext: (str(mkv), True))
    monkeypatch.setattr("services.media_tools.ffmpeg_executable", lambda: "/usr/bin/ffmpeg")

    app = FastAPI()
    app.include_router(viewer_mod.viewer_router)
    client = TestClient(app)

    calls = []

    async def fake_local_stream(path, chunk_size=65536, *, encoder=None):
        calls.append(("local", encoder))
        yield b"LOCAL_MP4_CHUNK"

    async def fake_remote_stream(path, ext):
        calls.append(("remote", ext))
        yield b"REMOTE_MP4_CHUNK"

    monkeypatch.setattr(video_mod, "ffmpeg_transcode_stream", fake_local_stream)
    monkeypatch.setattr(rc, "remote_transcode_video_stream", fake_remote_stream)
    monkeypatch.setattr(rc, "is_remote_only", lambda wl: False)
    monkeypatch.setattr(rc, "should_try_remote", lambda wl: True)
    monkeypatch.setattr(rc, "_candidate_targets", lambda wl: [{"node_id": "gpu-node-linux"}])

    # Tier 1: Local GPU wins over remote and CPU
    calls.clear()
    monkeypatch.setattr(video_mod, "detect_local_gpu_video_encoder", lambda: "h264_nvenc")
    r1 = client.get("/api/video/clip.mkv")
    assert r1.status_code == 200
    assert r1.headers.get("X-Transcode-Route") == "local-gpu:h264_nvenc"
    assert calls == [("local", "h264_nvenc")]

    # Tier 2: No local GPU (e.g. NAS) -> uses remote compute node
    calls.clear()
    monkeypatch.setattr(video_mod, "detect_local_gpu_video_encoder", lambda: None)
    r2 = client.get("/api/video/clip.mkv")
    assert r2.status_code == 200
    assert r2.headers.get("X-Transcode-Route") == "remote"
    assert calls == [("remote", ".mkv")]

    # Tier 3: Neither local GPU nor remote node -> falls back to local CPU libx264
    calls.clear()
    monkeypatch.setattr(rc, "_candidate_targets", lambda wl: [])
    r3 = client.get("/api/video/clip.mkv")
    assert r3.status_code == 200
    assert r3.headers.get("X-Transcode-Route") == "local-cpu"
    assert calls == [("local", "libx264")]

    # Explicit remote_only skips local GPU
    calls.clear()
    monkeypatch.setattr(video_mod, "detect_local_gpu_video_encoder", lambda: "h264_nvenc")
    monkeypatch.setattr(rc, "is_remote_only", lambda wl: True)
    monkeypatch.setattr(rc, "_candidate_targets", lambda wl: [{"node_id": "gpu-node-linux"}])
    r4 = client.get("/api/video/clip.mkv")
    assert r4.status_code == 200
    assert r4.headers.get("X-Transcode-Route") == "remote"
    assert calls == [("remote", ".mkv")]
