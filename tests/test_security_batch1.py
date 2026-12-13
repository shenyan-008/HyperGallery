# PURPOSE: Behavioral regression tests for Batch 1 security, video, download, census, and LLM key fixes.
# WHEN: Run after modifying security middleware, viewer/video/download/update routes, or LLM provider credential handling.
# MAINTAIN: Keep fully isolated with temporary directories and mocked transports; never touch production libraries.
import asyncio
import io
import os
from pathlib import Path
import zipfile

from fastapi import FastAPI, HTTPException
import httpx
import pytest


def test_safe_join_blocks_traversal_and_symlink_escape(tmp_path, monkeypatch):
    from services.security import safe_join

    base = tmp_path / "library"
    outside = tmp_path / "outside"
    base.mkdir()
    outside.mkdir()
    secret = outside / "secret.jpg"
    secret.write_bytes(b"secret")

    with pytest.raises(HTTPException) as exc:
        safe_join(str(base), "../outside/secret.jpg")
    assert exc.value.status_code == 403

    link = base / "escape.jpg"
    try:
        os.symlink(secret, link)
    except (OSError, NotImplementedError):
        # Windows non-elevated shells may disallow os.symlink; simulate realpath resolving outside base.
        link.write_bytes(b"placeholder")
        real_realpath = os.path.realpath
        monkeypatch.setattr(
            os.path,
            "realpath",
            lambda p: str(secret) if os.path.normcase(os.path.abspath(p)) == os.path.normcase(str(link)) else real_realpath(p),
        )

    with pytest.raises(HTTPException) as exc2:
        safe_join(str(base), "escape.jpg", resolve_symlinks=True)
    assert exc2.value.status_code == 403


def test_viewer_file_sandboxes_svg_and_rejects_non_media(tmp_path, monkeypatch):
    from routes import viewer as viewer_mod

    source = tmp_path / "source"
    source.mkdir()
    (source / "vector.svg").write_text("<svg><script>alert(1)</script></svg>", encoding="utf-8")
    (source / "secret.env").write_text("API_KEY=123", encoding="utf-8")
    (source / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0test")
    monkeypatch.setattr(viewer_mod, "SOURCE_DIR", str(source))

    app = FastAPI()
    app.include_router(viewer_mod.viewer_router)

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r_svg = await client.get("/api/file/vector.svg")
            r_env = await client.get("/api/file/secret.env")
            r_jpg = await client.get("/api/file/photo.jpg")
            return r_svg, r_env, r_jpg

    r_svg, r_env, r_jpg = asyncio.run(_run())
    assert r_svg.status_code == 200
    assert "sandbox" in r_svg.headers.get("content-security-policy", "")
    assert r_svg.headers.get("x-content-type-options") == "nosniff"
    assert r_env.status_code == 403
    assert r_jpg.status_code == 200
    assert r_jpg.headers.get("x-content-type-options") == "nosniff"
    assert "content-security-policy" not in r_jpg.headers


def test_video_service_blocks_leading_slash_escape_and_empty_convert_dir(tmp_path, monkeypatch):
    from services import video as video_mod

    source = tmp_path / "source"
    outside = tmp_path / "outside"
    cwd_fake = tmp_path / "cwd"
    source.mkdir()
    outside.mkdir()
    cwd_fake.mkdir()
    (outside / "leak.mp4").write_bytes(b"outside")
    (cwd_fake / "clip.mp4").write_bytes(b"cwd-leak")
    (source / "clip.mkv").write_bytes(b"source-mkv")

    monkeypatch.setattr(video_mod, "SOURCE_DIR", str(source))
    monkeypatch.setattr(video_mod, "CONVERT_MP4_DIR", "")
    monkeypatch.chdir(cwd_fake)

    # Empty CONVERT_MP4_DIR must NEVER resolve against CWD!
    path, needs_transcode = video_mod.get_playable_video("clip.mkv", ".mkv")
    assert os.path.normcase(path) == os.path.normcase(str(source / "clip.mkv"))
    assert needs_transcode is True

    # Leading slash or traversal must stay inside SOURCE_DIR and never read outside
    path2, _ = video_mod.get_playable_video("/../outside/leak.mp4", ".mp4")
    assert path2 is None


def test_batch_download_streams_temp_zip_and_enforces_size_limit(tmp_path):
    from routes.download import _build_batch_zip_tempfile, _iter_and_cleanup_zip

    a = tmp_path / "a.jpg"
    b = tmp_path / "sub" / "a.jpg"
    b.parent.mkdir()
    a.write_bytes(b"AAAA\nBBBB")
    b.write_bytes(b"CCCC\nDDDD")

    with pytest.raises(HTTPException) as exc:
        _build_batch_zip_tempfile([(str(a), "a.jpg"), (str(b), "a.jpg")], max_bytes=10)
    assert exc.value.status_code == 413

    tmp_zip = _build_batch_zip_tempfile([(str(a), "a.jpg"), (str(b), "a.jpg")], max_bytes=1024)
    assert os.path.isfile(tmp_zip)
    raw = b"".join(_iter_and_cleanup_zip(tmp_zip))
    assert not os.path.exists(tmp_zip)
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        assert sorted(zf.namelist()) == ["a.jpg", "a_1.jpg"]
        assert zf.read("a.jpg") == b"AAAA\nBBBB"
        assert zf.read("a_1.jpg") == b"CCCC\nDDDD"


def test_scan_census_route_blocks_outside_source_dir(tmp_path, monkeypatch):
    import config
    from routes.update import update_router

    source = tmp_path / "source"
    outside = tmp_path / "outside"
    source.mkdir()
    outside.mkdir()
    (source / "a.jpg").write_bytes(b"x")
    (outside / "b.jpg").write_bytes(b"y")
    monkeypatch.setattr(config, "SOURCE_DIR", str(source))

    app = FastAPI()
    app.include_router(update_router)

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r_outside = await client.get("/api/update/scan/census", params={"source": str(outside)})
            r_traversal = await client.get("/api/update/scan/census", params={"source": "../outside"})
            r_inside = await client.get("/api/update/scan/census")
            return r_outside, r_traversal, r_inside

    r_outside, r_traversal, r_inside = asyncio.run(_run())
    assert r_outside.status_code == 403
    assert r_traversal.status_code == 403
    assert r_inside.status_code == 200
    assert r_inside.json()["supported_files"] == 1


def test_llm_saved_key_not_forwarded_to_different_origin_and_metadata_blocked(tmp_path, monkeypatch):
    import config
    from services import llm_provider_registry as registry

    monkeypatch.setattr(config, "LLM_PROVIDER_CONFIG_PATH", str(tmp_path / "providers.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_GLOBAL_CONFIG_PATH", str(tmp_path / "providers.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_CATALOG_CACHE_PATH", str(tmp_path / "catalog.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_MODEL_CACHE_PATH", str(tmp_path / "models.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_CATALOG_SEED_PATH", str(tmp_path / "api.json"))
    registry.reset_caches_for_tests()

    registry.upsert_provider({
        "id": "p1", "name": "P1", "base_url": "https://legit.example/v1",
        "api_key": "super-secret-9999", "model": "m1",
    })

    # Same origin reuses saved key
    rt_same = registry.preview_runtime({
        "id": "p1", "name": "P1", "base_url": "https://legit.example/v2", "model": "m1",
    })
    assert rt_same.api_key == "super-secret-9999"

    # Different origin MUST NOT receive saved key
    rt_evil = registry.preview_runtime({
        "id": "p1", "name": "P1", "base_url": "https://attacker.example/v1", "model": "m1",
    })
    assert rt_evil.api_key == ""

    # refresh_provider_models to different origin MUST NOT send saved key and disables redirects with auth
    seen = []

    class _Resp:
        status_code = 200
        def raise_for_status(self): return None
        def json(self): return {"data": [{"id": "m1"}]}

    monkeypatch.setattr(httpx, "get", lambda url, headers, timeout, follow_redirects: seen.append((url, headers, follow_redirects)) or _Resp())
    registry.refresh_provider_models("p1", "https://attacker.example/v1", use_saved_api_key=True)
    assert "Authorization" not in seen[0][1]

    registry.refresh_provider_models("p1", "https://legit.example/v1", use_saved_api_key=True)
    assert seen[1][1].get("Authorization") == "Bearer super-secret-9999"
    assert seen[1][2] is False  # follow_redirects disabled when sending Bearer token

    # Cloud metadata host blocked
    with pytest.raises(ValueError):
        registry._clean_url("http://169.254.169.254/latest/meta-data")


def test_app_middleware_order_runs_local_only_and_csrf_before_face_lease():
    import app as app_mod

    # In Starlette, app.user_middleware[0] is the outermost (runs FIRST on inbound requests).
    names = [m.cls.__name__ for m in app_mod.app.user_middleware]
    assert names.index("LocalOnlyMiddleware") < names.index("CSRFMiddleware")
    assert names.index("CSRFMiddleware") < names.index("FaceWriterLeaseMiddleware")
    assert names.index("FaceWriterLeaseMiddleware") < names.index("GZipMiddleware")
