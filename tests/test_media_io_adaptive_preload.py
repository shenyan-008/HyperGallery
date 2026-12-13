from __future__ import annotations

import asyncio
import os
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_viewer_app(tmp_path, monkeypatch):
    from routes import viewer as viewer_mod
    from services import video as video_mod

    monkeypatch.setattr(viewer_mod, "SOURCE_DIR", str(tmp_path))
    monkeypatch.setattr(video_mod, "SOURCE_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(viewer_mod.viewer_router)
    return app


def test_io_load_tracker_and_file_header(tmp_path, monkeypatch):
    from services.media_io_scheduler import media_io_tracker, transcode_registry

    media_io_tracker.reset()
    transcode_registry.reset()
    monkeypatch.setattr("services.media_io_scheduler._has_active_heavy_cli_task", lambda: False)

    img = tmp_path / "sample.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"A" * 4096)

    client = TestClient(_make_viewer_app(tmp_path, monkeypatch))
    r1 = client.get("/api/file/sample.jpg")
    assert r1.status_code == 200
    assert r1.headers.get("X-IO-Load") == "idle"
    assert r1.headers.get("Content-Encoding") == "identity"

    # 2 concurrent reads -> busy
    t1 = media_io_tracker.begin_original_read()
    t2 = media_io_tracker.begin_original_read()
    assert media_io_tracker.get_load_level() == "busy"

    # 3 concurrent reads -> heavy
    t3 = media_io_tracker.begin_original_read()
    assert media_io_tracker.get_load_level() == "heavy"

    media_io_tracker.end_original_read(0, t3)
    media_io_tracker.end_original_read(0, t2)
    media_io_tracker.end_original_read(0, t1)
    assert media_io_tracker.get_load_level() == "idle"

    # Slow throughput sample (<30 MB/s) -> busy
    media_io_tracker.begin_original_read()
    media_io_tracker.end_original_read(10 * 1024 * 1024, t1 - 2.0)  # <= 5 MB/s
    assert media_io_tracker.get_load_level() == "busy"

    # Active transcode -> heavy
    media_io_tracker.begin_transcode()
    r2 = client.get("/api/file/sample.jpg")
    assert r2.headers.get("X-IO-Load") == "heavy"
    status = client.get("/api/media/io-status").json()
    assert status["level"] == "heavy"
    assert status["active_transcodes"] == 1
    media_io_tracker.end_transcode()
    media_io_tracker.reset()


def test_transcode_session_preemption_kills_previous_stream():
    from services.media_io_scheduler import (
        media_io_tracker,
        transcode_registry,
        wrap_cancellable_transcode_stream,
    )

    async def _run():
        media_io_tracker.reset()
        transcode_registry.reset()

        closed_flags = []

        async def slow_stream(tag: str):
            try:
                yield f"{tag}-chunk1".encode()
                await asyncio.sleep(30.0)
                yield f"{tag}-chunk2".encode()
            finally:
                closed_flags.append(tag)

        lease1 = transcode_registry.acquire("tab-alpha")
        wrapped1 = wrap_cancellable_transcode_stream(slow_stream("v1"), lease1)
        first = await wrapped1.__anext__()
        assert first == b"v1-chunk1"
        assert transcode_registry.active_count() == 1

        # Start pulling chunk2 in background; meanwhile same tab switches to v2
        pull_task = asyncio.create_task(wrapped1.__anext__())
        await asyncio.sleep(0.02)

        lease2 = transcode_registry.acquire("tab-alpha")
        assert lease1.cancel_event.is_set() is True

        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(pull_task, timeout=1.0)
        assert "v1" in closed_flags
        assert transcode_registry.active_count() == 1

        lease2.release()
        assert transcode_registry.active_count() == 0
        media_io_tracker.reset()

    asyncio.run(_run())


def test_transcode_global_cap_preempts_oldest_session(monkeypatch):
    from services.media_io_scheduler import media_io_tracker, transcode_registry

    async def _run():
        monkeypatch.setenv("AISMART_MAX_CONCURRENT_TRANSCODES", "2")
        media_io_tracker.reset()
        transcode_registry.reset()

        l1 = transcode_registry.acquire("tab-1")
        l2 = transcode_registry.acquire("tab-2")
        assert transcode_registry.active_count() == 2
        assert not l1.cancel_event.is_set()

        l3 = transcode_registry.acquire("tab-3")
        assert l1.cancel_event.is_set() is True
        assert not l2.cancel_event.is_set()
        assert not l3.cancel_event.is_set()
        assert transcode_registry.active_count() == 2

        l1.release()
        l2.release()
        l3.release()
        assert transcode_registry.active_count() == 0
        media_io_tracker.reset()

    asyncio.run(_run())


def test_cancel_session_does_not_preempt_other_tabs_and_cancels_first_chunk(monkeypatch):
    from services.media_io_scheduler import (
        media_io_tracker,
        pull_first_chunk_cancellable,
        transcode_registry,
    )

    async def _run():
        monkeypatch.setenv("AISMART_MAX_CONCURRENT_TRANSCODES", "2")
        media_io_tracker.reset()
        transcode_registry.reset()

        l1 = transcode_registry.acquire("tab-a")
        l2 = transcode_registry.acquire("tab-b")
        assert transcode_registry.active_count() == 2

        # A third tab switching to native MP4 calls cancel_session("tab-c") -> MUST NOT preempt tab-a or tab-b!
        assert transcode_registry.cancel_session("tab-c") is False
        assert not l1.cancel_event.is_set()
        assert not l2.cancel_event.is_set()
        assert transcode_registry.active_count() == 2

        # Canceling tab-a during slow first-chunk startup aborts promptly
        async def slow_startup_gen():
            await asyncio.sleep(30.0)
            yield b"late-chunk"

        gen = slow_startup_gen()
        first_task = asyncio.create_task(pull_first_chunk_cancellable(gen, l1, poll_interval_sec=0.02))
        await asyncio.sleep(0.03)
        assert transcode_registry.cancel_session("tab-a") is True
        chunk = await asyncio.wait_for(first_task, timeout=1.0)
        assert chunk is None
        await gen.aclose()

        l1.release()
        l2.release()
        assert transcode_registry.active_count() == 0
        media_io_tracker.reset()

    asyncio.run(_run())


def test_sprite_async_cancels_ffmpeg_on_disconnect_and_stays_serial(tmp_path, monkeypatch):
    from services import video_sprite as vs
    from services.media_io_scheduler import media_io_tracker

    media_io_tracker.reset()
    cache_dir = tmp_path / "sprite_cache"
    cache_dir.mkdir()
    monkeypatch.setattr(vs, "_sprite_cache_dir", lambda: str(cache_dir))
    monkeypatch.setattr(vs, "ffmpeg_executable", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(vs, "_probe_video_info", lambda p: (60.0, 1280, 720))

    vid1 = tmp_path / "v1.mp4"
    vid2 = tmp_path / "v2.mp4"
    vid1.write_bytes(b"video-one")
    vid2.write_bytes(b"video-two")

    # 1. Disconnect kills running FFmpeg immediately and leaves no temp files
    killed = []

    class HangingProc:
        def __init__(self):
            self.returncode = None
            self._done = asyncio.Event()

        def kill(self):
            killed.append(True)
            self.returncode = -9
            self._done.set()

        async def wait(self):
            await self._done.wait()
            return self.returncode

    async def fake_exec_hanging(*args, **kwargs):
        return HangingProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_hanging)

    async def _test_cancel():
        disconnected = {"flag": False}

        async def is_disc():
            return disconnected["flag"]

        async def flip():
            await asyncio.sleep(0.06)
            disconnected["flag"] = True

        flipper = asyncio.create_task(flip())
        res = await vs.get_or_generate_sprite_async(
            str(vid1), is_disconnected=is_disc, poll_interval_sec=0.03
        )
        await flipper
        assert res is None
        assert len(killed) == 1
        assert list(cache_dir.glob("*.tmp.*")) == []

    asyncio.run(_test_cancel())

    # 2. Two concurrent sprite requests stay strictly serial (max inflight == 1)
    inflight = {"cur": 0, "max": 0}

    class FastProc:
        def __init__(self, out_path: str):
            self.out_path = out_path
            self.returncode = None

        def kill(self):
            self.returncode = -9

        async def wait(self):
            inflight["cur"] += 1
            inflight["max"] = max(inflight["max"], inflight["cur"])
            await asyncio.sleep(0.05)
            with open(self.out_path, "wb") as f:
                f.write(b"\xff\xd8\xff\xe0" + b"J" * 256)
            self.returncode = 0
            inflight["cur"] -= 1
            return 0

    async def fake_exec_fast(*args, **kwargs):
        return FastProc(str(args[-1]))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_fast)

    async def _test_serial():
        r1, r2 = await asyncio.gather(
            vs.get_or_generate_sprite_async(str(vid1), poll_interval_sec=0.02),
            vs.get_or_generate_sprite_async(str(vid2), poll_interval_sec=0.02),
        )
        assert r1 is not None and r2 is not None
        assert inflight["max"] == 1

    asyncio.run(_test_serial())
    media_io_tracker.reset()


def test_native_video_os_prewarm_endpoint_and_guards(tmp_path, monkeypatch):
    from services.media_io_scheduler import (
        media_io_tracker,
        prewarm_native_video_head_tail,
        reset_prewarm_state,
    )

    media_io_tracker.reset()
    reset_prewarm_state()
    monkeypatch.setattr("services.media_io_scheduler._has_active_heavy_cli_task", lambda: False)
    monkeypatch.setattr("services.media_io_scheduler._has_prewarm_memory_headroom", lambda: True)

    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"0" * (3 * 1024 * 1024))  # 3 MiB -> reads 1 MiB head + 512 KiB tail
    mkv = tmp_path / "clip.mkv"
    mkv.write_bytes(b"1" * 1024)
    jpg = tmp_path / "pic.jpg"
    jpg.write_bytes(b"2" * 1024)

    # Direct prewarm reads head (1 MiB) + tail (512 KiB) and respects cooldown
    res1 = prewarm_native_video_head_tail(str(mp4))
    assert res1["status"] == "warmed"
    assert res1["bytes_read"] == (1024 * 1024 + 512 * 1024)

    res2 = prewarm_native_video_head_tail(str(mp4))
    assert res2 == {"status": "skipped", "reason": "cooldown"}

    # Low memory skips prewarm cleanly
    reset_prewarm_state()
    monkeypatch.setattr("services.media_io_scheduler._has_prewarm_memory_headroom", lambda: False)
    assert prewarm_native_video_head_tail(str(mp4)) == {"status": "skipped", "reason": "low_memory"}

    # Endpoint checks: skips non-video and transcode-required mkv, schedules native mp4
    monkeypatch.setattr("services.media_io_scheduler._has_prewarm_memory_headroom", lambda: True)
    reset_prewarm_state()
    client = TestClient(_make_viewer_app(tmp_path, monkeypatch))

    r_jpg = client.post("/api/media/prewarm", json={"relative_path": "pic.jpg"})
    assert r_jpg.status_code == 200
    assert r_jpg.json()["status"] == "skipped"
    assert r_jpg.json()["reason"] == "not_video"

    r_mkv = client.post("/api/media/prewarm", json={"relative_path": "clip.mkv"})
    assert r_mkv.status_code == 200
    assert r_mkv.json()["status"] == "skipped"

    r_mp4 = client.post("/api/media/prewarm", json={"relative_path": "clip.mp4"})
    assert r_mp4.status_code == 200
    assert r_mp4.json()["status"] == "scheduled"
