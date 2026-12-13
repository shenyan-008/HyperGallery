# PURPOSE: Lock the thumbnail batch endpoint (task 4: break the browser 6-connection
# throughput wall) and the restart-stable md5 ETag, so they cannot silently regress.
# WHEN: routes/gallery.py thumbnail serving or services/thumb_store.py changes.
# MAINTAIN: Keep assertions focused on the wire contract (multipart shape, missing
# fallback semantics, header flags) — frontend depends on them.
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _parse_multipart(body: bytes, boundary: str):
    """极简 multipart 解析：[(name, content_type, data), ...]（仅供测试）"""
    parts = []
    delim = f"--{boundary}".encode()
    for chunk in body.split(delim):
        chunk = chunk.strip(b"\r\n")
        if not chunk or chunk == b"--":
            continue
        header_blob, _, data = chunk.partition(b"\r\n\r\n")
        headers = {}
        for line in header_blob.decode("utf-8").split("\r\n"):
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
        m = re.search(r'name="([^"]+)"', headers.get("content-disposition", ""))
        parts.append((m.group(1) if m else None, headers.get("content-type"), data))
    return parts


@pytest.fixture()
def client(tmp_path, monkeypatch):
    import services.thumb_store as thumb_store_mod

    store = thumb_store_mod.ThumbnailStore(str(tmp_path / "thumbs.db"), cache_size_mb=4)
    store.initialize()

    def _fake_get_store():
        return store

    monkeypatch.setattr(thumb_store_mod, "get_thumb_store", _fake_get_store)

    import routes.gallery as gallery_mod
    from routes.gallery import gallery_router

    app = FastAPI()
    app.include_router(gallery_router)
    return TestClient(app), store


def test_batch_returns_multipart_in_request_order(client):
    tc, store = client
    store.save("a/img1", b"\x11" * 10, "image/avif")
    store.save("a/img2", b"\x22" * 20, "image/avif")
    store.save("a/img3", b"\x33" * 30, "image/webp")

    r = tc.post("/api/thumbnails/batch", json={
        "paths": ["a/img1.png", "a/missing.png", "a/img3.png"]
    })
    assert r.status_code == 200
    ctype = r.headers["content-type"]
    assert ctype.startswith("multipart/form-data; boundary=")
    boundary = ctype.split("boundary=", 1)[1]
    parts = _parse_multipart(r.content, boundary)
    # 缺失的 img2 省略；下标保持请求顺序（i0、i2）
    assert [p[0] for p in parts] == ["i0", "i2"]
    by_name = {p[0]: p for p in parts}
    assert by_name["i0"][1] == "image/avif" and by_name["i0"][2] == b"\x11" * 10
    assert by_name["i2"][1] == "image/webp" and by_name["i2"][2] == b"\x33" * 30
    assert r.headers["x-batch-total"] == "3"
    assert r.headers["x-batch-hit"] == "2"


def test_batch_headers_bypass_gzip_and_cache(client):
    tc, store = client
    store.save("a/x", b"\x01" * 8, "image/avif")
    r = tc.post("/api/thumbnails/batch", json={"paths": ["a/x.png"]})
    assert r.status_code == 200
    # identity 必须存在：否则 GZip 中间件会压缩 MB 级不可压图像数据（CPU 灾难）
    assert r.headers["content-encoding"] == "identity"
    # 批响应不进浏览器缓存（复用由单张 7 天缓存 + 前端会话缓存负责）
    assert r.headers["cache-control"] == "no-store"


def test_batch_rejects_oversize_and_empty(client):
    tc, _ = client
    r = tc.post("/api/thumbnails/batch", json={"paths": []})
    assert r.status_code == 400
    r2 = tc.post("/api/thumbnails/batch", json={"paths": [f"a/{i}.png" for i in range(25)]})
    assert r2.status_code == 400


def test_batch_serves_full_24_parallel(client):
    tc, store = client
    for i in range(24):
        store.save(f"b/im{i}", bytes([i]) * 100, "image/avif")
    r = tc.post("/api/thumbnails/batch", json={"paths": [f"b/im{i}.png" for i in range(24)]})
    assert r.status_code == 200
    boundary = r.headers["content-type"].split("boundary=", 1)[1]
    parts = _parse_multipart(r.content, boundary)
    assert len(parts) == 24
    assert r.headers["x-batch-hit"] == "24"


def test_thumbnail_etag_is_restart_stable_md5(client):
    """ETag 必须跨进程稳定：md5(key_v2)，禁止内建 hash()（PYTHONHASHSEED 随机盐）。"""
    import hashlib

    tc, store = client
    store.save("c/pic", b"\x44" * 12, "image/avif")

    r1 = tc.get("/api/thumbnail/c/pic.png")
    assert r1.status_code == 200
    etag = r1.headers["etag"]
    expected = '"%s"' % hashlib.md5(b"c/pic_v2").hexdigest()[:16]
    assert etag == expected, f"ETag 应为稳定 md5：{etag} != {expected}"

    # 304 路径
    r2 = tc.get("/api/thumbnail/c/pic.png", headers={"If-None-Match": etag})
    assert r2.status_code == 304

    # 源码防线：不允许回到内建 hash()
    import routes.gallery as gallery_mod
    import inspect
    src = inspect.getsource(gallery_mod.get_thumbnail)
    assert "hash(etag_key)" not in src
    assert "hexdigest()" in src


def test_frontend_uses_batch_loader():
    """前端契约：批量加载器存在且懒加载/预热都走它（防回退到逐张直连）。"""
    from pathlib import Path

    gallery_js = (Path(__file__).resolve().parents[1] / "static" / "js" / "gallery.js").read_text(encoding="utf-8")
    assert "requestThumb" in gallery_js
    assert "warmThumbs" in gallery_js
    assert "_fetchThumbBatch" in gallery_js
    assert "THUMB_BATCH_SIZE: 24" in gallery_js
    assert "dataset.relPath" in gallery_js               # 批量按路径索引
    assert "rootMargin: '800px 0px'" in gallery_js        # 放大预取窗口
    assert "this.src.startsWith('blob:')" in gallery_js   # objectURL 失效回退
    # eager 前 24 张保持直连（浏览器 7 天 HTTP 缓存路径不回退）
    assert "this._eagerCount < 24" in gallery_js

    app_js = (Path(__file__).resolve().parents[1] / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "Gallery.warmThumbs" in app_js                # 预热走批量加载器
    assert "new Image()" not in app_js.split("_warmPageThumbs")[1].split("},")[0]  # 预热不再逐张 new Image
    assert "eagerPaths" in app_js
    assert "if (eagerPaths.has(key)) return;" in app_js
