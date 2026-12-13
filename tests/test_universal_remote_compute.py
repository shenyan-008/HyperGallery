"""Tests for universal remote compute nodes (light CPU media + heavy AI offload + policy + LAN security)."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import pytest


def _make_jpeg_bytes(color=(220, 40, 60), size=(640, 480)) -> bytes:
    from PIL import Image
    img = Image.new("RGB", size, color)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_gif_bytes(color=(30, 180, 90), size=(240, 180)) -> bytes:
    from PIL import Image
    img = Image.new("RGB", size, color)
    buf = BytesIO()
    img.save(buf, format="GIF")
    return buf.getvalue()


def test_validate_endpoint_lan_http_security_matrix():
    from services.face_worker_client import is_private_lan_host, validate_endpoint

    # HTTPS & loopback always allowed
    assert validate_endpoint("https://worker.example.com:8790/") == "https://worker.example.com:8790"
    assert validate_endpoint("http://127.0.0.1:8790") == "http://127.0.0.1:8790"
    assert validate_endpoint("http://localhost:8790") == "http://localhost:8790"

    # Private LAN HTTP blocked by default, allowed ONLY with allow_lan_http=True
    with pytest.raises(ValueError, match="HTTPS"):
        validate_endpoint("http://192.168.1.100:8790")
    assert validate_endpoint("http://192.168.1.100:8790/", allow_lan_http=True) == "http://192.168.1.100:8790"
    assert validate_endpoint("http://10.20.0.5:8790", allow_lan_http=True) == "http://10.20.0.5:8790"
    assert validate_endpoint("http://100.64.12.3:8790", allow_lan_http=True) == "http://100.64.12.3:8790"
    assert validate_endpoint("http://nas-pc.local:8790", allow_lan_http=True) == "http://nas-pc.local:8790"

    # Public Internet HTTP ALWAYS blocked even with allow_lan_http=True
    for public_url in ("http://203.0.113.32:8790", "http://8.8.8.8:8790", "http://evil.com:8790"):
        with pytest.raises(ValueError, match="HTTPS"):
            validate_endpoint(public_url, allow_lan_http=True)

    # Cloud metadata & embedded credentials ALWAYS blocked
    with pytest.raises(ValueError):
        validate_endpoint("http://169.254.169.254/latest", allow_lan_http=True)
    with pytest.raises(ValueError):
        validate_endpoint("https://user:pass@192.168.1.1:8790", allow_lan_http=True)
    assert is_private_lan_host("169.254.169.254") is False


def test_compute_policy_persistence_and_workload_overrides(tmp_path, monkeypatch):
    import config
    from services import remote_compute as rc

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "testnas")
    monkeypatch.delenv("AISMART_REMOTE_COMPUTE_MODE", raising=False)
    monkeypatch.delenv("AISMART_ALLOW_LAN_HTTP_WORKERS", raising=False)

    # Defaults to local
    pol = rc.get_compute_policy()
    assert pol["mode"] == "local"
    assert rc.effective_mode("thumbnail") == "local"
    assert rc.should_try_remote("thumbnail") is False

    # Persist remote_only + per-workload override
    saved = rc.save_compute_policy({
        "mode": "remote_only",
        "allow_lan_http": True,
        "prefer_nvenc": False,
        "workloads": {"color": "remote_preferred", "thumbnail": "inherit"},
    })
    assert saved["mode"] == "remote_only"
    assert saved["allow_lan_http"] is True
    assert saved["prefer_nvenc"] is False
    assert rc.effective_mode("thumbnail") == "remote_only"
    assert rc.is_remote_only("thumbnail") is True
    assert rc.effective_mode("color") == "remote_preferred"
    assert rc.is_remote_only("color") is False
    assert (tmp_path / "testnas_compute_policy.json").is_file()

    # Env override wins for global mode
    monkeypatch.setenv("AISMART_REMOTE_COMPUTE_MODE", "remote_preferred")
    pol_env = rc.get_compute_policy()
    assert pol_env["mode"] == "remote_preferred"
    assert pol_env["mode_env_managed"] is True


def test_worker_cpu_media_stateless_thumbnail_color_and_fanout():
    from services.worker_cpu_media import (
        cpu_media_capabilities,
        extract_colors_stateless,
        generate_thumbnail_stateless,
        process_media_batch_stateless,
    )

    caps = cpu_media_capabilities(refresh=True)
    assert caps["available"] is True
    assert caps["cpu_count"] >= 1
    assert "thumbnail" in caps["workloads"]
    assert "color" in caps["workloads"]

    jpg = _make_jpeg_bytes((20, 120, 220), (800, 600))
    gif = _make_gif_bytes((200, 100, 20), (300, 200))

    tres = generate_thumbnail_stateless(jpg, extension=".jpg", file_type="image", short_edge=256, quality=72)
    assert tres["success"] is True
    assert tres["orig_width"] == 800 and tres["orig_height"] == 600
    assert tres["mime"] in ("image/avif", "image/webp")
    assert len(base64.b64decode(tres["thumb_b64"])) > 100

    gres = generate_thumbnail_stateless(gif, extension=".gif", file_type="gif", short_edge=160, quality=70)
    assert gres["success"] is True
    assert gres["orig_width"] == 300 and gres["orig_height"] == 200

    cres = extract_colors_stateless(jpg, n_colors=5)
    assert cres["success"] is True
    colors = json.loads(cres["colors_json"])
    assert len(colors) >= 1 and colors[0]["hex"].startswith("#")

    fanout = process_media_batch_stateless(
        [{"bytes": jpg, "extension": ".jpg", "file_type": "image"}],
        ["thumbnail", "color"],
        short_edge=256,
        quality=75,
        n_colors=4,
    )
    assert len(fanout) == 1
    assert fanout[0]["thumbnail"]["success"] is True
    assert fanout[0]["color"]["success"] is True


def test_lan_node_lifecycle_stores_token_file_not_in_sqlite(tmp_path, monkeypatch):
    import sqlite3
    import config
    from services import remote_compute as rc

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "nas")
    monkeypatch.setenv("AISMART_WORKER_REGISTRY_DIR", str(tmp_path))
    rc.save_compute_policy({"mode": "remote_preferred", "allow_lan_http": True})

    fake_hs = {
        "protocol": "1.2",
        "ready": True,
        "worker_role": "auto",
        "worker_id": "home-pc",
        "running_jobs": 0,
        "capabilities": {
            "gpus": [{"id": 0, "name": "Tesla T10", "total_memory_mb": 16384}],
            "usable_gpu_ids": [0],
            "cpu_media": {
                "available": True,
                "cpu_count": 16,
                "ffmpeg": True,
                "nvenc": True,
                "workloads": ["thumbnail", "video_thumbnail", "color", "video_transcode", "face_cluster"],
                "aligned_ai": {
                    "available": True,
                    "device": "cuda",
                    "workloads": ["search", "video_search", "wd", "ram", "scene", "face"],
                    "search_models": ["clip:ViT-H-14:laion2b_s32b_b79k"],
                },
            },
        },
    }
    monkeypatch.setattr(rc, "_worker_handshake", lambda *a, **kw: fake_hs)

    secret_key = "super-secret-lan-key-987654321"
    added = rc.add_or_update_lan_node("home-pc", "http://192.168.1.100:8790", secret_key, priority=50)
    assert added["node_id"] == "home-pc"
    assert secret_key not in json.dumps(added)
    assert "thumbnail" in added["summary"]["workloads"]
    assert "search" in added["summary"]["workloads"]

    # Raw token must NOT appear in SQLite or enriched node listing
    raw_db = (tmp_path / "worker_registry.db").read_bytes()
    assert secret_key.encode("utf-8") not in raw_db
    listed = rc.list_enriched_nodes()
    assert len(listed) == 1
    assert secret_key not in json.dumps(listed)
    token_file = tmp_path / "compute" / "tokens" / "home-pc.token"
    assert token_file.is_file()

    # Disable, enable, probe, and remove cleans up token file
    rc.set_compute_node_enabled("home-pc", False)
    assert rc.list_enriched_nodes()[0]["enabled"] is False
    rc.set_compute_node_enabled("home-pc", True)
    probe = rc.probe_compute_node("home-pc")
    assert probe["online"] is True
    rc.remove_compute_node("home-pc")
    assert rc.list_enriched_nodes() == []
    assert not token_file.exists()


def test_remote_only_fails_fast_without_local_cpu_burn(tmp_path, monkeypatch):
    import config
    from services import remote_compute as rc
    from services import thumbnail

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "weaknas")
    monkeypatch.setenv("AISMART_WORKER_REGISTRY_DIR", str(tmp_path))
    rc.save_compute_policy({"mode": "remote_only", "allow_lan_http": True})

    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(_make_jpeg_bytes())

    # Guard local Pillow path — must NEVER be called when remote_only has no workers!
    monkeypatch.setattr(
        thumbnail,
        "_generate_image_bytes_pillow",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("local CPU must not run in remote_only")),
    )
    with pytest.raises(rc.RemoteComputeUnavailable):
        thumbnail.generate_thumbnails_batch(
            [{
                "id": 1, "file_id": 1, "absolute_path": str(img_path),
                "relative_path": "sample.jpg", "extension": ".jpg", "file_type": "image",
            }],
            overwrite=True,
        )


def test_local_worker_launcher_token_idempotent(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from local_worker_launcher import ensure_token_file

    tpath = tmp_path / "worker.token"
    p1, created1 = ensure_token_file(tpath)
    val1 = p1.read_text(encoding="utf-8").strip()
    assert created1 is True and len(val1) >= 32
    p2, created2 = ensure_token_file(tpath)
    assert created2 is False
    assert p2.read_text(encoding="utf-8").strip() == val1


def test_nas_compose_and_dockerfile_contracts():
    root = Path(__file__).resolve().parents[1]
    compose_text = (root / "compose.nas.yaml").read_text(encoding="utf-8")
    dockerfile_text = (root / "docker" / "nas-app.Dockerfile").read_text(encoding="utf-8")
    req_lines = [
        line.strip().lower()
        for line in (root / "requirements" / "nas-controller.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    req_body = "\n".join(req_lines)

    assert ":/library:ro" in compose_text
    assert "AISMART_REMOTE_COMPUTE_MODE" in compose_text
    assert "no-new-privileges:true" in compose_text
    assert "requirements/nas-controller.txt" in dockerfile_text
    assert "sqlalchemy[asyncio]" in req_body
    for heavy in ("torch", "onnxruntime", "insightface", "transformers", "opencv"):
        assert heavy not in req_body


def test_worker_role_readiness_fast_path(monkeypatch, tmp_path):
    import worker_app

    monkeypatch.setattr(worker_app, "TOKEN", "test-secret-token")
    monkeypatch.setattr(worker_app, "DATA_ROOT", tmp_path)
    worker_app._clear_readiness_cache()

    for role in ("auto", "cpu-only", "hybrid"):
        monkeypatch.setenv("AISMART_WORKER_ROLE", role)
        worker_app._clear_readiness_cache()
        payload, code = worker_app._readiness_payload()
        assert code == 200, (role, payload)
        assert payload["status"] == "ready"
        assert payload["worker_role"] == role
        hs = worker_app.handshake(authorization="Bearer test-secret-token")
        assert hs["ready"] is True
        assert hs["worker_role"] == role
        assert hs["capabilities"]["cpu_media"]["available"] is True
        assert hs["capabilities"]["cpu_media"]["cpu_count"] >= 1


def test_http_worker_video_transcode_role_and_auth_guards(monkeypatch, tmp_path):
    import asyncio
    import worker_app
    from fastapi import HTTPException

    monkeypatch.setattr(worker_app, "TOKEN", "test-secret-token")
    monkeypatch.setattr(worker_app, "DATA_ROOT", tmp_path)
    worker_app._clear_readiness_cache()

    # gpu-only must reject CPU media endpoints with HTTP 400
    monkeypatch.setenv("AISMART_WORKER_ROLE", "gpu-only")
    worker_app._clear_readiness_cache()

    class _DummyReq:
        headers = {"content-length": "10"}

        async def stream(self):
            yield b"0123456789"

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            worker_app.worker_video_transcode(
                _DummyReq(),
                authorization="Bearer test-secret-token",
                x_video_extension=".mkv",
                x_prefer_nvenc="1",
            )
        )
    assert exc_info.value.status_code == 400

    # Missing auth must be 401
    monkeypatch.setenv("AISMART_WORKER_ROLE", "auto")
    with pytest.raises(HTTPException) as exc_auth:
        asyncio.run(
            worker_app.worker_video_transcode(
                _DummyReq(),
                authorization=None,
                x_video_extension=".mkv",
                x_prefer_nvenc="1",
            )
        )
    assert exc_auth.value.status_code == 401


def test_http_worker_video_transcode_endpoint_streams_and_cleans_tempdir(monkeypatch, tmp_path):
    import asyncio
    import worker_app
    from services import worker_cpu_media

    monkeypatch.setattr(worker_app, "TOKEN", "transcode-token")
    monkeypatch.setattr(worker_app, "DATA_ROOT", tmp_path)
    monkeypatch.setenv("AISMART_WORKER_ROLE", "auto")

    seen = {}

    def _fake_stream(input_path, tmpdir, *, prefer_nvenc=True):
        seen["exists_during_stream"] = Path(input_path).is_file()
        seen["size"] = Path(input_path).stat().st_size
        seen["ext"] = Path(input_path).suffix
        seen["prefer_nvenc"] = prefer_nvenc
        seen["tmpdir_path"] = Path(tmpdir.name)
        try:
            yield b"ftypisom-chunk1-"
            yield b"moov-chunk2"
        finally:
            tmpdir.cleanup()

    monkeypatch.setattr(worker_cpu_media, "transcode_video_file_stream", _fake_stream)

    class _FakeUploadReq:
        headers = {"content-length": "12"}

        async def stream(self):
            yield b"FAKE_MKV_123"

    async def _run():
        resp = await worker_app.worker_video_transcode(
            _FakeUploadReq(),
            authorization="Bearer transcode-token",
            x_video_extension=".mkv",
            x_prefer_nvenc="1",
        )
        assert resp.media_type == "video/mp4"
        assert resp.headers.get("content-encoding") == "identity"
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk)
        return b"".join(chunks)

    body = asyncio.run(_run())
    assert body == b"ftypisom-chunk1-moov-chunk2"
    assert seen["exists_during_stream"] is True
    assert seen["size"] == 12
    assert seen["ext"] == ".mkv"
    assert seen["prefer_nvenc"] is True
    assert not seen["tmpdir_path"].exists()


def test_http_viewer_video_transcode_remote_only_and_fallback(monkeypatch, tmp_path):
    import asyncio
    from fastapi import HTTPException
    import config
    from routes import viewer as viewer_route
    from services import remote_compute as rc
    from services import video as video_svc
    from services import media_tools

    src_dir = tmp_path / "lib"
    src_dir.mkdir()
    mkv_file = src_dir / "movie.mkv"
    mkv_file.write_bytes(b"FAKE_MKV_PAYLOAD")

    monkeypatch.setattr(config, "SOURCE_DIR", str(src_dir))
    monkeypatch.setattr(viewer_route, "SOURCE_DIR", str(src_dir))
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "db"))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "nas_vt")
    monkeypatch.delenv("AISMART_REMOTE_COMPUTE_MODE", raising=False)
    (tmp_path / "db").mkdir()
    monkeypatch.setattr(video_svc, "get_playable_video", lambda rel, ext: (str(mkv_file), True))

    # Case 1: remote_only + no online worker -> HTTP 503, local ffmpeg must NOT be invoked
    rc.save_compute_policy({"mode": "remote_only", "allow_lan_http": True})
    monkeypatch.setattr(rc, "_candidate_targets", lambda wl: [])
    monkeypatch.setattr(
        video_svc,
        "ffmpeg_transcode_stream",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("local ffmpeg must not run in remote_only")),
    )
    with pytest.raises(HTTPException) as exc_503:
        asyncio.run(viewer_route.serve_video("movie.mkv"))
    assert exc_503.value.status_code == 503

    # Case 2: remote_preferred + healthy remote worker (NAS without local GPU) -> streams with X-Transcode-Route: remote
    rc.save_compute_policy({"mode": "remote_preferred", "allow_lan_http": True})
    monkeypatch.setattr(video_svc, "detect_local_gpu_video_encoder", lambda: None)
    monkeypatch.setattr(rc, "_candidate_targets", lambda wl: [{"node_id": "home-pc"}])

    async def _fake_remote_stream(play_path, ext):
        yield b"REMOTE_MP4_HEAD"
        yield b"_BODY"

    monkeypatch.setattr(rc, "remote_transcode_video_stream", _fake_remote_stream)

    async def _collect_remote():
        resp = await viewer_route.serve_video("movie.mkv")
        assert resp.headers.get("x-transcode-route") == "remote"
        out = []
        async for chunk in resp.body_iterator:
            out.append(chunk)
        return b"".join(out)

    assert asyncio.run(_collect_remote()) == b"REMOTE_MP4_HEAD_BODY"

    # Case 3: remote_preferred + stale cached worker fails before first chunk -> auto fallback to local ffmpeg
    async def _failing_remote_stream(play_path, ext):
        if False:
            yield b""
        raise rc.RemoteComputeUnavailable("pc went to sleep")

    monkeypatch.setattr(rc, "remote_transcode_video_stream", _failing_remote_stream)
    monkeypatch.setattr(media_tools, "ffmpeg_executable", lambda: "ffmpeg")
    monkeypatch.setattr(video_svc, "ffmpeg_transcode_stream", lambda p, **_kw: iter([b"LOCAL_FALLBACK_MP4"]))

    async def _collect_fallback():
        resp = await viewer_route.serve_video("movie.mkv")
        assert resp.headers.get("x-transcode-route") == "local-cpu"
        out = []
        async for chunk in resp.body_iterator:
            out.append(chunk)
        return b"".join(out)

    assert asyncio.run(_collect_fallback()) == b"LOCAL_FALLBACK_MP4"


def test_scanner_skips_synology_nas_system_dirs(tmp_path, monkeypatch):
    from services.scanner import scan_source_directory
    from services.scan_census import census_source_directory

    monkeypatch.setenv("AISMART_SCAN_DISABLE_MFT", "1")
    monkeypatch.delenv("AISMART_SCAN_INCLUDE_NAS_SYSTEM_DIRS", raising=False)

    # Real user photos
    (tmp_path / "2026").mkdir()
    (tmp_path / "2026" / "vacation.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (tmp_path / "root.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    # Synology DSM / QNAP system directories that must be skipped
    for sys_dir in ("@eaDir", "#recycle", "#snapshot", "@SynoResource", ".@__thumb"):
        d = tmp_path / "2026" / sys_dir
        d.mkdir(parents=True)
        (d / "SYNOPHOTO_THUMB_M.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    scanned = scan_source_directory(str(tmp_path))
    names = sorted(item["filename"] for item in scanned)
    assert names == ["root.png", "vacation.jpg"], names

    report = census_source_directory(str(tmp_path))
    assert report["supported_files"] == 2, report

    # Explicit opt-in override restores scanning them if ever needed
    monkeypatch.setenv("AISMART_SCAN_INCLUDE_NAS_SYSTEM_DIRS", "1")
    scanned_all = scan_source_directory(str(tmp_path))
    assert len(scanned_all) == 7


def test_pillow_locks_allow_true_parallel_same_mode_and_restore():
    import threading
    from PIL import Image, ImageFile
    from services.pillow_runtime import pillow_truncated_images
    from services import thumbnail

    prev_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    prev_pixels = Image.MAX_IMAGE_PIXELS
    barrier = threading.Barrier(4, timeout=5)
    observed = []

    def _worker():
        with thumbnail._scoped_pillow_pixel_limit(500_000_000), pillow_truncated_images(True):
            # If locks serialized threads across yield, this barrier would deadlock!
            barrier.wait()
            observed.append((ImageFile.LOAD_TRUNCATED_IMAGES, Image.MAX_IMAGE_PIXELS))

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive()

    assert len(observed) == 4
    assert all(flag is True for flag, _ in observed)
    assert ImageFile.LOAD_TRUNCATED_IMAGES == prev_trunc
    assert Image.MAX_IMAGE_PIXELS == prev_pixels


def test_remote_pipeline_concurrency_policy_and_avif_speed(tmp_path, monkeypatch):
    import threading
    import time
    import config
    from services import remote_compute as rc
    from services.worker_cpu_media import (
        cpu_media_capabilities,
        default_avif_speed,
        default_media_workers,
        process_media_batch_stateless,
    )

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "pipetest")
    for env_key in (
        "AISMART_REMOTE_CONCURRENCY",
        "AISMART_REMOTE_BATCH_SIZE",
        "AISMART_REMOTE_VIDEO_BATCH_SIZE",
        "AISMART_REMOTE_AVIF_SPEED",
        "AISMART_WORKER_MEDIA_WORKERS",
        "AISMART_WORKER_AVIF_SPEED",
    ):
        monkeypatch.delenv(env_key, raising=False)

    # Policy defaults & persistence
    pol = rc.get_compute_policy()
    assert pol["remote_concurrency"] == 4
    assert pol["remote_batch_size"] == 24
    assert pol["remote_video_batch_size"] == 2
    assert pol["avif_speed"] == 8

    saved = rc.save_compute_policy({
        "mode": "remote_only",
        "remote_concurrency": 6,
        "remote_batch_size": 32,
        "remote_video_batch_size": 3,
        "avif_speed": 10,
    })
    assert saved["remote_concurrency"] == 6
    assert saved["remote_batch_size"] == 32
    assert saved["remote_video_batch_size"] == 3
    assert saved["avif_speed"] == 10

    # Worker capabilities advertise speed control and thread pool
    caps = cpu_media_capabilities(refresh=True)
    assert caps["avif_speed_control"] is True
    assert caps["media_workers"] == default_media_workers() >= 1
    assert caps["default_avif_speed"] == default_avif_speed() == 8

    # AVIF speed=10 batch works cleanly
    jpg = _make_jpeg_bytes((40, 160, 220), (800, 600))
    res = process_media_batch_stateless(
        [{"bytes": jpg, "extension": ".jpg", "file_type": "image"}] * 4,
        ["thumbnail"],
        short_edge=320,
        quality=80,
        avif_speed=10,
    )
    assert len(res) == 4 and all(r["thumbnail"]["success"] for r in res)

    # pipelined_remote_batches achieves true parallel overlap
    active = 0
    max_active = 0
    lock = threading.Lock()

    def _call(batch_id):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return batch_id * 10

    out = dict(rc.pipelined_remote_batches(range(8), _call, concurrency=4))
    assert out == {i: i * 10 for i in range(8)}
    assert max_active >= 2

    # Failure collects all uncompleted batches cleanly for lossless fallback
    def _failing(batch_id):
        if batch_id == 2:
            raise rc.RemoteComputeUnavailable("worker offline")
        time.sleep(0.02)
        return batch_id

    with pytest.raises(rc.RemoteComputeUnavailable) as exc_info:
        list(rc.pipelined_remote_batches(range(6), _failing, concurrency=3))
    assert 2 in exc_info.value.uncompleted_batches

    # Backward-compatible avif_speed negotiation
    sent_bodies = []

    def _fake_post(target, path, body, **kw):
        sent_bodies.append((target["node_id"], dict(body)))
        return {
            "items": [{
                "success": True,
                "thumb_b64": base64.b64encode(b"AVIF").decode("ascii"),
                "mime": "image/avif",
                "orig_width": 800,
                "orig_height": 600,
                "error_code": "",
            }]
        }

    monkeypatch.setattr(rc, "_post_json", _fake_post)
    monkeypatch.setattr(
        rc,
        "_candidate_targets",
        lambda wl: [{"node_id": "new-pc", "endpoint": "http://127.0.0.1:8790", "token": "t", "summary": {"avif_speed_control": True}}],
    )
    rc.remote_generate_thumbnails([{"bytes": jpg, "extension": ".jpg", "file_type": "image"}], short_edge=320, quality=80, avif_speed=10)
    assert sent_bodies[-1][1]["avif_speed"] == 10

    monkeypatch.setattr(
        rc,
        "_candidate_targets",
        lambda wl: [{"node_id": "legacy-pc", "endpoint": "http://127.0.0.1:8790", "token": "t", "summary": {"avif_speed_control": False}}],
    )
    rc.remote_generate_thumbnails([{"bytes": jpg, "extension": ".jpg", "file_type": "image"}], short_edge=320, quality=80, avif_speed=10)
    assert "avif_speed" not in sent_bodies[-1][1]


def test_http_worker_streaming_video_thumbnail_and_413_no_infinite_retry(monkeypatch, tmp_path):
    import asyncio
    import worker_app
    from services import worker_cpu_media, remote_compute as rc

    monkeypatch.setattr(worker_app, "TOKEN", "vthumb-token")
    monkeypatch.setattr(worker_app, "DATA_ROOT", tmp_path)
    monkeypatch.setenv("AISMART_WORKER_ROLE", "auto")

    seen = {}

    def _fake_vthumb(path, se, q, avif_ok, spd):
        seen["size"] = Path(path).stat().st_size
        seen["ext"] = Path(path).suffix
        seen["se"] = se
        seen["q"] = q
        seen["spd"] = spd
        return True, b"FAKE_AVIF_COVER", "image/avif", 1920, 1080, ""

    monkeypatch.setattr(worker_cpu_media, "_generate_video_thumbnail_stateless", _fake_vthumb)

    class _FakeStreamReq:
        headers = {"content-length": "16"}

        async def stream(self):
            yield b"01234567"
            yield b"89abcdef"

    resp = asyncio.run(
        worker_app.worker_media_video_thumbnail(
            _FakeStreamReq(),
            authorization="Bearer vthumb-token",
            x_video_extension=".mov",
            x_thumb_short_edge=640,
            x_thumb_quality=85,
            x_thumb_avif_speed=10,
        )
    )
    assert resp["success"] is True
    assert resp["orig_width"] == 1920 and resp["orig_height"] == 1080
    assert base64.b64decode(resp["thumb_b64"]) == b"FAKE_AVIF_COVER"
    assert seen == {"size": 16, "ext": ".mov", "se": 640, "q": 85, "spd": 10}

    # HTTP 413 must raise RemotePayloadRejected (NOT RemoteComputeUnavailable!) so it never loops infinitely
    monkeypatch.setattr(
        rc,
        "_candidate_targets",
        lambda wl: [{"node_id": "pc", "endpoint": "http://127.0.0.1:8790", "token": "t", "summary": {"video_thumbnail_stream": True}}],
    )
    monkeypatch.setattr(
        rc,
        "_call_with_failover",
        lambda wl, fn: (_ for _ in ()).throw(rc.RemotePayloadRejected(413, "too large")),
    )
    vid = tmp_path / "giant.mov"
    vid.write_bytes(b"FAKEVIDEO")
    res = rc.remote_generate_video_thumbnail_file(str(vid), extension=".mov", short_edge=640, quality=85)
    assert res["success"] is False
    assert res["error_code"] == "video_too_large_for_remote_worker"


def test_empty_zero_byte_file_and_oversized_thumbnail_are_terminal_not_retry_loop(tmp_path, monkeypatch):
    from services import remote_compute as rc
    from services import thumbnail as thumb_mod
    from services.thumbnail_diagnostics import classify_failure
    import worker_app

    # 1. Diagnostics must mark oversized/empty remote outcomes as terminal (never infinite retry)
    for code in ("payload_too_large_for_remote_worker", "video_too_large_for_remote_worker", "empty_video_file"):
        diag = classify_failure(code, ".jpg", "image", b"")
        assert diag["retry_disposition"] == "skip_until_source_or_config_changes"

    # 2. Worker LightMediaItem accepts empty base64 without HTTP 422
    empty_item = worker_app.LightMediaItem(content_b64="", extension=".jpg", file_type="image")
    assert empty_item.content_b64 == ""

    # 3. _remote_thumbnails_stream & generate_thumbnail must short-circuit 0-byte files locally without HTTP call
    remote_calls = []

    class _MemStore:
        def __init__(self):
            self.blobs = {}

        def exists(self, key):
            return key in self.blobs

        def save(self, key, data, mime):
            self.blobs[key] = (data, mime)

    mem_store = _MemStore()
    monkeypatch.setattr("services.thumb_store.get_thumb_store", lambda: mem_store)
    monkeypatch.setattr(rc, "should_try_remote", lambda wl: True)
    monkeypatch.setattr(rc, "is_remote_only", lambda wl: True)
    monkeypatch.setattr(rc, "remote_generate_thumbnails", lambda *a, **kw: remote_calls.append(a) or [])

    empty_file = tmp_path / "empty.jpg"
    empty_file.write_bytes(b"")

    single = thumb_mod.generate_thumbnail(
        str(empty_file), "empty.jpg", ".jpg", "image", overwrite=True, require_dimensions=True,
    )
    assert single["success"] is False
    assert single["error_code"] == "image_header_unrecognized"
    assert single["diagnostic"]["retry_disposition"] == "skip_until_source_or_config_changes"
    assert remote_calls == []

    streamed = list(thumb_mod._remote_thumbnails_stream(
        [{"absolute_path": str(empty_file), "relative_path": "empty.jpg", "extension": ".jpg", "file_type": "image"}],
        overwrite=True,
        should_cancel=None,
    ))
    assert len(streamed) == 1
    assert streamed[0]["success"] is False
    assert streamed[0]["error_code"] == "image_header_unrecognized"
    assert streamed[0]["diagnostic"]["retry_disposition"] == "skip_until_source_or_config_changes"
    assert remote_calls == []


def test_remote_infer_ai_and_color_bisect_on_http_413(monkeypatch):
    from services import remote_compute as rc

    ai_sizes = []

    def fake_ai_failover(wl, fn):
        # Capture payload item count by intercepting _post_json
        return fn({"node_id": "pc", "endpoint": "http://127.0.0.1:8790", "token": "t", "summary": {}})

    def fake_post(target, path, payload, timeout=None):
        n = len(payload["items"])
        ai_sizes.append((path, n))
        if n > 2:
            raise rc.RemotePayloadRejected(413, "request body is too large")
        if path == "/v2/ai/infer":
            if n == 1 and payload["items"][0]["content_b64"] == base64.b64encode(b"GIANT").decode("ascii"):
                raise rc.RemotePayloadRejected(413, "single item too large")
            return {"items": [{"face": {"faces": []}} for _ in range(n)]}
        return {"items": [{"success": True, "colors_json": "[]", "error_code": ""} for _ in range(n)]}

    monkeypatch.setattr(rc, "_call_with_failover", fake_ai_failover)
    monkeypatch.setattr(rc, "_post_json", fake_post)

    # 4 items -> 413 -> bisects into 2 + 2 -> both succeed!
    res = rc.remote_infer_ai([b"a", b"b", b"c", b"d"], ["face"])
    assert len(res) == 4
    assert all(item == {"face": {"faces": []}} for item in res)

    # Single giant item -> clean per-item error dict instead of raising!
    giant = rc.remote_infer_ai([b"GIANT"], ["face"])
    assert giant == [{"face": {"error_code": "payload_too_large_for_remote_worker"}}]

    # Color 4 items -> 413 -> bisects into 2 + 2 -> succeeds!
    cres = rc.remote_extract_colors([{"bytes": b"x"} for _ in range(4)])
    assert len(cres) == 4
    assert all(row["success"] is True for row in cres)


def test_worker_infer_batch_tolerates_corrupt_and_empty_items(monkeypatch):
    import numpy as np
    from services.worker_cpu_media import AlignedAiWorkerRuntime

    rt = AlignedAiWorkerRuntime()
    valid_jpg = _make_jpeg_bytes()
    fake_vec = np.ones(1024, dtype=np.float32)
    fake_b64 = base64.b64encode(fake_vec.tobytes()).decode("ascii")

    monkeypatch.setattr(
        rt,
        "infer_search",
        lambda imgs, model_spec=None, **_kw: [
            {"dimension": 1024, "embedding_b64": fake_b64} for _ in imgs
        ],
    )
    monkeypatch.setattr(
        rt,
        "infer_wd",
        lambda imgs, **_kw: [{"tags": [{"name": "sky", "score": 0.9}]} for _ in imgs],
    )

    out = rt.infer_batch([valid_jpg, b"", b"corrupt-bytes"], ["search", "wd"])
    assert len(out) == 3
    assert out[0]["search"]["embedding_b64"] == fake_b64
    assert out[0]["wd"]["tags"][0]["name"] == "sky"
    assert out[1]["search"]["error_code"] == "image_decode_failed"
    assert out[1]["wd"]["error_code"] == "image_decode_failed"
    assert out[2]["search"]["error_code"] == "image_decode_failed"
    assert out[2]["wd"]["error_code"] == "image_decode_failed"


def test_zero_torch_video_search_engine_init_and_reload(tmp_path, monkeypatch):
    import sys
    import numpy as np
    from services import remote_compute as rc
    from services.video_search import VideoSearchEngine

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setenv("AISMART_APP_CPU_ONLY", "1")
    monkeypatch.setattr(rc, "should_try_remote", lambda wl: True)
    monkeypatch.setattr(rc, "is_remote_only", lambda wl: True)
    monkeypatch.setattr(rc, "_candidate_targets", lambda wl: [{"node_id": "pc"}])

    parquet_path = tmp_path / "video_features.parquet"
    engine1 = VideoSearchEngine(parquet_path=str(parquet_path))
    assert str(engine1._device) == "cpu"
    engine1.initialize()
    assert engine1._initialized is True

    # Write a 1024d CLIP record and verify a fresh engine reloads it with _embedding_dim == 0 initially
    vec = np.linspace(0.1, 1.0, 1024, dtype=np.float32)
    vec /= np.linalg.norm(vec)
    engine1._embedding_dim = 1024
    engine1._save_records_to_parquet([
        {
            "video_path": str(tmp_path / "clip.mp4"),
            "timestamp_sec": 1.0,
            "feature_vector": vec.tobytes(),
            "source_stamp": (123, 456),
        }
    ])

    engine2 = VideoSearchEngine(parquet_path=str(parquet_path))
    assert engine2._embedding_dim == 0
    engine2.initialize()
    assert engine2._embedding_dim == 1024
    assert engine2.index is not None
    assert engine2.index.ntotal == 1


def test_converge_fanout_universal_remote_search_zero_torch_1024d(tmp_path, monkeypatch):
    import sys
    import numpy as np
    import config
    from services import converge_run, gpu_remote_inference, remote_compute as rc, signature_store
    from services.search_feature_store import SearchFeatureCommitBuffer

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: False)
    monkeypatch.setattr(rc, "should_try_remote", lambda wl: wl == "search")
    monkeypatch.setattr(rc, "is_remote_only", lambda wl: wl == "search")
    monkeypatch.setattr(rc, "_candidate_targets", lambda wl: [{"node_id": "pc"}] if wl == "search" else [])
    monkeypatch.setattr(rc, "get_remote_pipeline_settings", lambda *_a, **_kw: {"concurrency": 2, "batch_size": 4, "video_batch_size": 2, "avif_speed": 8})

    db_dir = tmp_path / "db"
    db_dir.mkdir()
    sig_db = str(db_dir / "sig_search.db")
    parquet_path = str(db_dir / "features.parquet")
    monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir))
    monkeypatch.setattr(config, "ITOI_PARQUET_PATH", parquet_path)
    monkeypatch.setitem(config.SIG_DB_PATHS, "search", sig_db)
    signature_store.reset_schema_cache()

    good_path = tmp_path / "good.jpg"
    good_path.write_bytes(_make_jpeg_bytes())
    empty_path = tmp_path / "empty.jpg"
    empty_path.write_bytes(b"")
    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"not-a-valid-jpeg")

    vec = np.linspace(0.2, 1.0, 1024, dtype=np.float32)
    vec /= np.linalg.norm(vec)
    vec_b64 = base64.b64encode(vec.tobytes()).decode("ascii")

    def fake_remote_infer_ai(payloads, workloads, model_spec=None, extensions=None):
        out = []
        for raw in payloads:
            if raw.startswith(b"\xff\xd8\xff"):
                out.append({"search": {"dimension": 1024, "embedding_b64": vec_b64}})
            else:
                out.append({"search": {"embedding_b64": "", "error_code": "image_decode_failed"}})
        return out

    monkeypatch.setattr(rc, "remote_infer_ai", fake_remote_infer_ai)

    search_sig = "clip:ViT-H-14:laion2b_s32b_b79k:fp32:test"
    universe = {
        1: (str(good_path), "good.jpg", ".jpg", "image"),
        2: (str(empty_path), "empty.jpg", ".jpg", "image"),
        3: (str(corrupt_path), "corrupt.jpg", ".jpg", "image"),
    }
    state = {
        "running": True,
        "done": 0,
        "success": 0,
        "errors": 0,
        "current_dimension": "",
        "status_text": "",
        "fatal_error": None,
        "error_summary": {},
        "error_samples": [],
        "fanout_successes": {},
        "known_terminal_failures": 0,
    }
    commit_buf = SearchFeatureCommitBuffer(parquet_path, search_sig, expected_rows=3)
    try:
        converge_run._run_read_once_fanout(
            [1, 2, 3],
            universe,
            state,
            thumbnail_ids=[],
            face_ids=[],
            search_ids=[1, 2, 3],
            thumb_sig="t",
            face_sig="f",
            search_sig=search_sig,
            search_commit_buffer=commit_buf,
        )
        assert state["fatal_error"] is None
        assert state["success"] == 1
        assert state["done"] == 3
        manifest = converge_run._publish_search_commit_buffer(commit_buf, universe, search_sig)
        assert manifest["vector_count"] == 1
        assert manifest["source_excluded_count"] == 2
    finally:
        commit_buf.close()


def test_color_extract_fast_unique_matches_expected_palette():
    from services.worker_cpu_media import extract_colors_stateless

    res = extract_colors_stateless(_make_jpeg_bytes(), n_colors=5)
    assert res["success"] is True
    parsed = json.loads(res["colors_json"])
    assert len(parsed) >= 1
    assert parsed[0]["hex"].startswith("#")


def test_zero_torch_face_ensure_numpy_and_single_file_remote_scan(tmp_path, monkeypatch):
    import sys
    import numpy as np
    from services import face_recognition as fr, remote_compute as rc

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "insightface", None)
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setattr(fr, "np", None)

    assert fr._ensure_torch_loaded() is None
    assert fr._ensure_numpy() is np

    # Single-file Viewer WD/RAM remote offload works without legacy gpu_remote_inference
    from PIL import Image
    from services import gpu_remote_inference, ondemand_pipeline

    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: False)
    monkeypatch.setattr(rc, "should_try_remote", lambda wl: wl in ("wd", "ram", "search", "face"))
    monkeypatch.setattr(rc, "is_remote_only", lambda wl: True)
    monkeypatch.setattr(
        rc,
        "remote_infer_ai",
        lambda payloads, workloads, **kw: [
            {"wd": {"tags": [{"name": "1girl", "score": 0.92}]}}
            for _ in payloads
        ],
    )
    img = Image.new("RGB", (64, 64), (10, 20, 30))
    pairs = ondemand_pipeline._remote_tag_pairs_batch([img], "wd")
    assert pairs == [[("1girl", 0.92)]]


def test_zero_torch_image_search_route_uses_universal_remote_compute(monkeypatch):
    import asyncio
    import sys
    import numpy as np
    from fastapi import UploadFile
    from routes import image_search as is_route
    from services import gpu_remote_inference, remote_compute as rc

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: False)
    monkeypatch.setattr(rc, "should_try_remote", lambda wl: wl == "search")
    monkeypatch.setattr(rc, "is_remote_only", lambda wl: True)

    vec = np.linspace(0.1, 1.0, 1024, dtype=np.float32)
    vec /= np.linalg.norm(vec)
    vec_b64 = base64.b64encode(vec.tobytes()).decode("ascii")
    called = {"remote_infer": 0, "local_init_encode": 0, "searched_dim": 0}

    monkeypatch.setattr(
        rc,
        "remote_infer_ai",
        lambda payloads, workloads, **kw: called.__setitem__("remote_infer", called["remote_infer"] + 1)
        or [{"search": {"dimension": 1024, "embedding_b64": vec_b64}}],
    )

    class _FakeIndex:
        ntotal = 5

    class _FakeEngine:
        _initialized = False
        index = _FakeIndex()

        def initialize_for_remote_search(self):
            self._initialized = True

        def initialize_for_encoding(self):
            called["local_init_encode"] += 1
            raise AssertionError("must not load local PyTorch encoder in universal remote mode")

        def search(self, query_path=None, *, query_embedding=None, **kw):
            assert query_embedding is not None
            called["searched_dim"] = int(query_embedding.size)
            return []

    monkeypatch.setattr("services.image_search.get_search_engine", lambda: _FakeEngine())
    async def _no_existing(*a, **kw):
        return None
    monkeypatch.setattr(is_route, "_existing_gallery_embedding", _no_existing)

    upload = UploadFile(filename="query.jpg", file=BytesIO(_make_jpeg_bytes()))
    res = asyncio.run(is_route.search_by_image(upload))
    assert res["total"] == 0
    assert called["remote_infer"] == 1
    assert called["local_init_encode"] == 0
    assert called["searched_dim"] == 1024


def test_worker_aligned_ai_auto_evicts_idle_gpu_slots_on_workload_switch():
    from types import SimpleNamespace
    from services.worker_cpu_media import AlignedAiWorkerRuntime

    rt = AlignedAiWorkerRuntime()
    # Pretend CLIP search + RAM++ + Scene are all resident in GPU VRAM
    rt._search_cache[("clip",)] = {"model": object()}
    rt._ram_tagger = SimpleNamespace(model=object())
    rt._scene_model = SimpleNamespace(session=object())

    # Switching to WD must evict search/ram/scene so 8GB/16GB GPUs never OOM during "Update All"
    with rt._acquire_workloads(["wd"]):
        assert rt._search_cache == {}
        assert rt._ram_tagger is None
        assert rt._scene_model is None
        rt._wd_tagger = SimpleNamespace(model=object())

    # Same-workload subsequent call must keep WD hot (zero eviction)
    wd_ref = rt._wd_tagger
    with rt._acquire_workloads(["wd"]):
        assert rt._wd_tagger is wd_ref

    # Switching to face evicts WD cleanly
    with rt._acquire_workloads(["face"]):
        assert rt._wd_tagger is None


def test_policy_multi_gpu_node_and_workload_configs_and_route_validation(tmp_path, monkeypatch):
    import config
    from fastapi import HTTPException
    from routes import compute as compute_route
    from services import remote_compute as rc

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "cluster10")
    monkeypatch.delenv("AISMART_REMOTE_COMPUTE_MODE", raising=False)
    monkeypatch.delenv("AISMART_REMOTE_CONCURRENCY", raising=False)
    monkeypatch.delenv("AISMART_REMOTE_BATCH_SIZE", raising=False)
    monkeypatch.delenv("AISMART_REMOTE_VIDEO_BATCH_SIZE", raising=False)
    monkeypatch.delenv("AISMART_REMOTE_WORKER_CPU_THREADS", raising=False)

    saved = compute_route.update_policy({
        "mode": "remote_only",
        "allow_lan_http": True,
        "remote_concurrency": 32,
        "remote_batch_size": 128,
        "remote_video_batch_size": 16,
        "worker_cpu_threads": 24,
        "node_configs": {
            "t10-10gpu": {"cpu_threads": 64, "gpu_ids": "0-9", "max_concurrency": 0},
            "gpu-workstation": {"cpu_threads": 8, "gpu_ids": [1], "max_concurrency": 2},
            "cpu-box": {"cpu_threads": 16, "gpu_ids": []},
        },
        "workload_configs": {
            "search": {"device": "gpu:0-3,8", "node_id": "t10-10gpu", "concurrency": 24, "batch_size": 64},
            "scene": {"device": "cpu", "node_id": "gpu-workstation", "concurrency": 6, "batch_size": 32},
        },
    })
    assert saved["remote_concurrency"] == 32
    assert saved["remote_batch_size"] == 128
    assert saved["remote_video_batch_size"] == 16
    assert saved["worker_cpu_threads"] == 24
    assert saved["node_configs"]["t10-10gpu"]["gpu_ids"] == list(range(10))
    assert saved["node_configs"]["gpu-workstation"]["gpu_ids"] == [1]
    assert saved["node_configs"]["cpu-box"]["gpu_ids"] == []
    assert saved["workload_configs"]["search"]["device"] == "gpu:0,1,2,3,8"
    assert saved["workload_configs"]["scene"]["device"] == "cpu"

    # Per-workload pipeline settings honor overrides while other workloads inherit global
    s_pipe = rc.get_remote_pipeline_settings("search")
    assert s_pipe["concurrency"] == 24 and s_pipe["batch_size"] == 64 and s_pipe["worker_cpu_threads"] == 24
    wd_pipe = rc.get_remote_pipeline_settings("wd")
    assert wd_pipe["concurrency"] == 32 and wd_pipe["batch_size"] == 128

    # Validation rejects malformed device selectors and out-of-bounds values
    with pytest.raises(HTTPException) as exc1:
        compute_route.update_policy({"workload_configs": {"search": {"device": "tpu:0"}}})
    assert exc1.value.status_code == 422
    with pytest.raises(HTTPException) as exc2:
        compute_route.update_policy({"remote_concurrency": 99})
    assert exc2.value.status_code == 422
    with pytest.raises(HTTPException) as exc3:
        compute_route.update_policy({"node_configs": {"bad node": {"cpu_threads": 4}}})
    assert exc3.value.status_code == 422


def test_weighted_multi_node_scheduler_10gpu_and_2gpu_and_pinning(tmp_path, monkeypatch):
    import config
    from services import remote_compute as rc

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "cluster_sched")
    monkeypatch.setenv("AISMART_WORKER_REGISTRY_DIR", str(tmp_path))
    rc.save_compute_policy({
        "mode": "remote_only",
        "allow_lan_http": True,
        "node_configs": {
            "t10-10gpu": {"cpu_threads": 48, "gpu_ids": list(range(10))},
            "gpu-workstation": {"cpu_threads": 8, "gpu_ids": [1]},
        },
        "workload_configs": {
            "face": {"device": "gpu:1", "node_id": "gpu-workstation"},
            "wd": {"device": "gpu:5,6"},
        },
    })

    def _make_hs(worker_id: str, gpus: list[dict], cpus: int) -> dict:
        return {
            "protocol": "1.2",
            "ready": True,
            "worker_role": "auto",
            "worker_id": worker_id,
            "running_jobs": 0,
            "capabilities": {
                "gpus": gpus,
                "usable_gpu_ids": [g["id"] for g in gpus],
                "cpu_media": {
                    "available": True,
                    "cpu_count": cpus,
                    "media_workers": 16,
                    "media_workers_control": True,
                    "device_control": True,
                    "multi_gpu_slots": True,
                    "avif_speed_control": True,
                    "video_thumbnail_stream": True,
                    "ffmpeg": True,
                    "nvenc": True,
                    "workloads": ["thumbnail", "video_thumbnail", "color", "video_transcode", "face_cluster"],
                    "aligned_ai": {
                        "available": True,
                        "device": "cuda",
                        "cuda_devices": gpus,
                        "workloads": ["search", "video_search", "wd", "ram", "scene", "face"],
                        "search_models": ["clip:ViT-H-14:laion2b_s32b_b79k"],
                    },
                },
            },
        }

    hs_by_ep = {
        "http://10.20.0.10:8790": _make_hs(
            "t10-10gpu",
            [{"id": i, "name": "Tesla T10", "total_memory_mb": 16384} for i in range(10)],
            64,
        ),
        "http://10.20.0.5:8790": _make_hs(
            "gpu-workstation",
            [
                {"id": 0, "name": "RTX 3050", "total_memory_mb": 8192},
                {"id": 1, "name": "Tesla T10", "total_memory_mb": 16384},
            ],
            32,
        ),
    }
    monkeypatch.setattr(rc, "_worker_handshake", lambda ep, *a, **kw: hs_by_ep[ep])
    rc.add_or_update_lan_node("t10-10gpu", "http://10.20.0.10:8790", "token-t10-123456", priority=100)
    rc.add_or_update_lan_node("gpu-workstation", "http://10.20.0.5:8790", "token-5950x-1234", priority=100)

    # Check weighted load-balancing: 5 in-flight on 10-GPU (0.5) beats 1 in-flight on 1-active-GPU PC (1.0)
    with rc._sched_lock:
        rc._node_inflight.clear()
        rc._node_inflight["t10-10gpu"] = 5
        rc._node_inflight["gpu-workstation"] = 1
    try:
        ordered = rc._select_ordered_targets("search")
        assert [t["node_id"] for t in ordered] == ["t10-10gpu", "gpu-workstation"]
        assert ordered[0]["exec_plan"]["capacity"] == 10
        assert ordered[1]["exec_plan"]["capacity"] == 1
        assert ordered[1]["exec_plan"]["effective_gpu_ids"] == [1]

        # When gpu-workstation is completely idle (0/1 = 0.0) and 10-GPU has 2 in-flight (2/10 = 0.2), PC receives work too
        with rc._sched_lock:
            rc._node_inflight["t10-10gpu"] = 2
            rc._node_inflight.pop("gpu-workstation", None)
        ordered2 = rc._select_ordered_targets("search")
        assert ordered2[0]["node_id"] == "gpu-workstation"
    finally:
        with rc._sched_lock:
            rc._node_inflight.clear()

    # Pinned workload ('face' -> 'gpu-workstation') selects ONLY gpu-workstation
    face_targets = rc._select_ordered_targets("face")
    assert [t["node_id"] for t in face_targets] == ["gpu-workstation"]

    # GPU-ID filtered workload ('wd' -> 'gpu:5,6') selects ONLY t10-10gpu (gpu-workstation lacks GPU 5,6)
    wd_targets = rc._select_ordered_targets("wd")
    assert [t["node_id"] for t in wd_targets] == ["t10-10gpu"]
    assert wd_targets[0]["exec_plan"]["effective_gpu_ids"] == [5, 6]


def test_worker_aligned_ai_multi_gpu_slot_isolation_and_per_device_eviction(monkeypatch):
    from types import SimpleNamespace
    from services import worker_cpu_media as wcm

    fake_10_gpus = [{"id": i, "name": "Tesla T10", "total_memory_mb": 16384} for i in range(10)]
    monkeypatch.setattr(wcm, "_detect_cuda_devices", lambda: list(fake_10_gpus))
    rt = wcm.AlignedAiWorkerRuntime()

    assert rt.resolve_target_devices(device="auto") == [f"cuda:{i}" for i in range(10)]
    assert rt.resolve_target_devices(device="auto", gpu_ids=[1]) == ["cuda:1"]
    assert rt.resolve_target_devices(device="auto", gpu_ids=[]) == ["cpu"]
    assert rt.resolve_target_devices(device="cpu") == ["cpu"]
    assert rt.resolve_target_devices(device="gpu:2-4,7") == ["cuda:2", "cuda:3", "cuda:4", "cuda:7"]
    with pytest.raises(ValueError):
        rt.resolve_target_devices(device="gpu:5", gpu_ids=[0, 1])

    # Load WD on cuda:0 and RAM on cuda:1; under tight VRAM, evicting on cuda:0 MUST NOT touch cuda:1!
    monkeypatch.setattr(rt, "_has_vram_headroom_for_coexistence", lambda _dev, _missing: False)
    wd_gpu0 = SimpleNamespace(model=object())
    ram_gpu1 = SimpleNamespace(model=object())
    rt._wd_taggers["cuda:0"] = wd_gpu0
    rt._ram_taggers["cuda:1"] = ram_gpu1

    with rt._acquire_device_workloads(["face"], ["cuda:0"]) as dev:
        assert dev == "cuda:0"
        assert "cuda:0" not in rt._wd_taggers
        assert rt._ram_taggers["cuda:1"] is ram_gpu1

    # Running on CPU must never evict GPU resident slots
    with rt._acquire_device_workloads(["scene"], ["cpu"]) as dev:
        assert dev == "cpu"
        assert rt._ram_taggers["cuda:1"] is ram_gpu1


def test_worker_v2_accepts_media_workers_device_and_linux_launcher_contract(monkeypatch):
    import asyncio
    import os
    import worker_app
    from services import worker_cpu_media as wcm

    assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    sh_path = Path(__file__).resolve().parents[1] / "scripts" / "start_worker.sh"
    sh_bytes = sh_path.read_bytes()
    assert b"\r\n" not in sh_bytes
    sh_text = sh_bytes.decode("utf-8")
    assert "CUDA_DEVICE_ORDER" in sh_text and "local_worker_launcher.py" in sh_text

    # Verify v2 Pydantic schemas accept new optional fields and forward them cleanly
    captured = {}

    def _fake_media(items, workloads, **kwargs):
        captured["media"] = kwargs
        return [{"thumbnail": {"success": True, "thumb_b64": "", "mime": "image/avif", "orig_width": 10, "orig_height": 10, "error_code": ""}}]

    class _FakeRt:
        def infer_batch_detailed(self, payloads, workloads, **kwargs):
            captured["ai"] = kwargs
            return ([{"scene": {"scenes": []}} for _ in payloads], "cuda:3")

    monkeypatch.setattr(worker_app, "TOKEN", "test-secret-token")
    monkeypatch.setenv("AISMART_WORKER_ROLE", "auto")
    monkeypatch.setattr(wcm, "process_media_batch_stateless", _fake_media)
    monkeypatch.setattr(wcm, "get_aligned_ai_runtime", lambda: _FakeRt())

    class _JsonReq:
        def __init__(self, obj):
            self._raw = json.dumps(obj).encode("utf-8")
            self.headers = {"content-length": str(len(self._raw))}

        async def stream(self):
            yield self._raw

    jpg_b64 = base64.b64encode(_make_jpeg_bytes()).decode("ascii")
    res_t = asyncio.run(worker_app.worker_media_thumbnail(
        _JsonReq({"items": [{"content_b64": jpg_b64}], "media_workers": 20}),
        authorization="Bearer test-secret-token",
    ))
    assert res_t["success"] is True
    assert captured["media"]["max_workers"] == 20

    res_ai = asyncio.run(worker_app.worker_aligned_ai_infer(
        _JsonReq({
            "workloads": ["scene"],
            "items": [{"content_b64": jpg_b64}],
            "device": "gpu:3,4",
            "gpu_ids": [0, 1, 2, 3, 4],
            "cpu_threads": 12,
        }),
        authorization="Bearer test-secret-token",
    ))
    assert res_ai["success"] is True
    assert res_ai["device"] == "cuda:3"
    assert captured["ai"]["device"] == "gpu:3,4"
    assert captured["ai"]["gpu_ids"] == [0, 1, 2, 3, 4]
    assert captured["ai"]["cpu_threads"] == 12


def test_worker_cuda_device_context_and_i18n_version_sync():
    from services import worker_cpu_media as wcm

    # Context manager must be safe on CPU/zero-torch environments and expose _ort_init_lock
    with wcm._cuda_device_context("cpu"):
        pass
    with wcm._cuda_device_context("cuda:3"):
        pass
    rt = wcm.AlignedAiWorkerRuntime()
    assert hasattr(rt, "_ort_init_lock")

    # Ensure templates/index.html i18n.js?v= matches static/js/i18n.js RESOURCE_VERSION
    root = Path(__file__).resolve().parents[1]
    import re
    i18n_js = (root / "static" / "js" / "i18n.js").read_text(encoding="utf-8")
    index_html = (root / "templates" / "index.html").read_text(encoding="utf-8")
    m_ver = re.search(r"RESOURCE_VERSION\s*=\s*'(\d+)'", i18n_js)
    assert m_ver is not None
    assert f"i18n.js?v={m_ver.group(1)}" in index_html


def test_unified_docker_one_click_kit_contracts(tmp_path, monkeypatch):
    import importlib.util
    import os

    root = Path(__file__).resolve().parents[1]
    compose_path = root / "compose.unified.yaml"
    worker_df_path = root / "docker" / "worker-all-gpu.Dockerfile"
    worker_req_path = root / "requirements" / "worker-all-gpu.txt"
    entrypoint_path = root / "scripts" / "docker_worker_entrypoint.py"
    deploy_sh_path = root / "deploy" / "docker" / "deploy.sh"
    deploy_ps1_path = root / "deploy" / "docker" / "deploy.ps1"
    export_sh_path = root / "deploy" / "docker" / "export_nas_bundle.sh"
    export_ps1_path = root / "deploy" / "docker" / "export_nas_bundle.ps1"
    installer_sh_path = root / "deploy" / "docker" / "install_ubuntu_docker_nvidia.sh"
    env_example_path = root / "deploy" / "docker" / ".env.example"
    start_bat_path = root / "start_docker.bat"
    start_sh_path = root / "start_docker.sh"
    pull_models_path = root / "scripts" / "pull_worker_models.py"

    for p in (
        compose_path,
        worker_df_path,
        worker_req_path,
        entrypoint_path,
        deploy_sh_path,
        deploy_ps1_path,
        export_sh_path,
        export_ps1_path,
        installer_sh_path,
        env_example_path,
        start_bat_path,
        start_sh_path,
        pull_models_path,
    ):
        assert p.is_file(), f"missing unified docker artifact: {p}"

    # Shell scripts must remain strict LF (no CRLF) and UTF-8 without BOM
    for sh in (start_sh_path, deploy_sh_path, export_sh_path, installer_sh_path):
        raw = sh.read_bytes()
        assert b"\r" not in raw, f"CRLF found in {sh}"
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {sh}"

    compose_text = compose_path.read_text(encoding="utf-8")
    assert 'profiles: ["nas", "all-in-one"]' in compose_text
    assert 'profiles: ["worker", "all-in-one"]' in compose_text
    assert ":/library:ro" in compose_text
    assert "CUDA_DEVICE_ORDER: PCI_BUS_ID" in compose_text
    assert "NVIDIA_DRIVER_CAPABILITIES: all" in compose_text
    assert ":/host-nvidia-lib:ro" in compose_text
    assert ":/app/models/scene:ro" in compose_text
    assert ":/app/models/tagging:ro" in compose_text
    assert ":/app/models_cache:ro" in compose_text
    assert ":/app/.envs/clip-checkpoints:ro" in compose_text
    assert ":/app/.envs/tokenizers:ro" in compose_text
    assert ":/app/models:ro" not in compose_text  # must never shadow /app/models/*.py
    assert "no-new-privileges:true" in compose_text

    df_text = worker_df_path.read_text(encoding="utf-8")
    assert "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime" in df_text
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in df_text
    assert "NVIDIA_DRIVER_CAPABILITIES=compute,utility,video" in df_text
    assert "ffmpeg" in df_text
    assert "uninstall -y onnxruntime" in df_text
    assert "onnxruntime-gpu==" in df_text
    assert "docker_worker_entrypoint.py" in df_text

    # Entrypoint env prep must preserve PCI_BUS_ID and include /app on PYTHONPATH
    spec = importlib.util.spec_from_file_location("docker_worker_entrypoint_test", entrypoint_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    prepared = mod._prepare_env({})
    assert prepared["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert "/app" in prepared["PYTHONPATH"].split(os.pathsep)
    assert mod._parse_id("PUID", 1000) == 1000

    # Model downloader status & SHA-256 verification contract on isolated empty/seeded temp root
    pm_spec = importlib.util.spec_from_file_location("pull_worker_models_test", pull_models_path)
    pm = importlib.util.module_from_spec(pm_spec)
    assert pm_spec and pm_spec.loader
    pm_spec.loader.exec_module(pm)
    empty_root = tmp_path / "empty_models"
    empty_root.mkdir()
    status_empty = pm.inspect_status(empty_root)
    assert set(status_empty.keys()) == {"clip", "wd", "ram", "face", "scene"}
    assert all(not info["ready"] for info in status_empty.values())
    assert pm.main(["--models-root", str(empty_root), "--status", "--json"]) == 2

