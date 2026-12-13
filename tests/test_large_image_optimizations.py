# PURPOSE: Lock the task 1/3/8 large-image optimizations (original-image caching,
# streaming fallback, async decode, preload) so they cannot silently regress.
# WHEN: Viewer original-file serving or viewer.js image loading changes.
# MAINTAIN: Keep assertions focused on user-visible behavior and source contracts.
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_viewer_route_has_browser_cache_headers():
    source = (ROOT / "routes" / "viewer.py").read_text(encoding="utf-8")
    # 只检查 /api/file 原图接口段落，不误伤 video 路由的 Accept-Ranges: none
    file_section = source.split("@viewer_router.get(\"/file/{file_path:path}\")", 1)[1]
    file_section = file_section.split("@viewer_router.get(\"/video/{file_path:path}\")", 1)[0]

    assert "Cache-Control" in file_section
    assert "public, max-age=0, must-revalidate" in file_section
    assert '"Content-Encoding": "identity"' in file_section
    assert "ETag" in file_section
    assert "Last-Modified" in file_section
    assert "if-none-match" in file_section
    assert "if-modified-since" in file_section
    # 不应再手动声明 Range 能力（响应中的 Accept-Ranges: bytes 由 Starlette
    # FileResponse 自带且真实实现 206，属框架能力，无需也不应在我们代码里重复声明）
    assert "Accept-Ranges" not in file_section


def test_viewer_route_does_not_read_whole_file_into_memory_on_bad_timestamp():
    source = (ROOT / "routes" / "viewer.py").read_text(encoding="utf-8")

    # 必须使用流式返回，而不是整文件 read()
    assert "StreamingResponse" in source
    assert "def _iterfile():" in source
    assert "f.read(1024 * 1024)" in source
    # 旧的整文件读内存写法不允许出现
    assert "open(abs_path, 'rb').read()" not in source


def test_viewer_js_has_image_cache_and_preload():
    source = (ROOT / "static" / "js" / "viewer.js").read_text(encoding="utf-8")

    assert "_imageCache" in source
    assert "_getCachedImage" in source
    assert "_cacheImage" in source
    assert "_preloadSurrounding" in source
    assert "_buildFileUrl" in source
    assert "decoding = 'async'" in source
    assert "currentIndex - 3" in source
    assert "currentIndex + 3" in source
    # 缓存内存按解码后像素估算，而不是按文件大小
    assert "naturalWidth * img.naturalHeight * 4" in source
    # 加载中显示等待光标，避免误显示抓取手势
    assert "viewer-loading" in source


def test_viewer_css_has_loading_cursor():
    source = (ROOT / "static" / "css" / "viewer.css").read_text(encoding="utf-8")
    assert ".viewer-media.viewer-loading" in source
    assert "cursor: wait" in source


def test_viewer_js_syntax_is_valid():
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        return  # 环境无 node 时跳过语法检查，源码断言仍生效

    result = subprocess.run(
        [node, "--check", str(ROOT / "static" / "js" / "viewer.js")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _make_client(tmp_path, monkeypatch):
    """最小应用只挂 viewer 路由，SOURCE_DIR 指向临时目录（不碰真实 F 库）"""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.viewer as viewer_mod

    monkeypatch.setattr(viewer_mod, "SOURCE_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(viewer_mod.viewer_router)
    return TestClient(app)


def test_api_file_conditional_requests_return_304(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sub = tmp_path / "sub"
    sub.mkdir()
    payload = b"\x89PNG-fake-bytes" * 640  # ~10KB
    (sub / "pic.png").write_bytes(payload)

    r1 = client.get("/api/file/sub/pic.png")
    assert r1.status_code == 200
    assert r1.content == payload
    assert r1.headers["cache-control"] == "public, max-age=0, must-revalidate"
    etag = r1.headers["etag"]
    last_modified = r1.headers["last-modified"]

    r2 = client.get("/api/file/sub/pic.png", headers={"If-None-Match": etag})
    assert r2.status_code == 304
    assert r2.content == b""

    r3 = client.get("/api/file/sub/pic.png", headers={"If-Modified-Since": last_modified})
    assert r3.status_code == 304


def test_api_file_bad_timestamp_streams_without_full_read(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    target = tmp_path / "future.png"
    payload = b"\x89PNG-fake-bytes" * 640
    target.write_bytes(payload)

    # mtime 设到 400 年后 → 超出 datetime.now().year + 1 → 走 StreamingResponse 分支
    future = time.time() + 400 * 365 * 86400
    os.utime(target, (future, future))

    r = client.get("/api/file/future.png")
    assert r.status_code == 200
    assert r.content == payload
    assert r.headers["content-length"] == str(len(payload))
    assert r.headers["cache-control"] == "public, max-age=0, must-revalidate"


def test_viewer_reports_decode_limit_instead_of_a_vague_failure():
    """用户指令 #8：受支持格式的大图不能只给模糊的「加载失败」。

    实测 49152x30720（15.1 亿像素）Chromium 直接解码失败；此时必须明确说明
    超出浏览器解码上限并给出下载入口。
    """
    import json

    source = (ROOT / "static" / "js" / "viewer.js").read_text(encoding="utf-8")
    assert "_browserDecodeLimitMegapixels" in source
    assert "viewer.image_too_large" in source
    assert "/api/download/${file.id}" in source
    assert "viewer.download_original" in source

    # 下载按钮必须自带兜底文字：词典取不到时 data-i18n 会回退成元素原文本，
    # 没有原文本就会渲染成一个空白按钮（用户实测截图 2026-09-14）。
    assert 'data-i18n="viewer.download_original">下载原图</a>' in source
    # 词典请求必须带版本参数，避免浏览器用启发式缓存里的旧词典（新键全部取不到）。
    i18n_source = (ROOT / "static" / "js" / "i18n.js").read_text(encoding="utf-8")
    assert "RESOURCE_VERSION" in i18n_source
    assert "ui_i18n.json?v=" in i18n_source
    i18n = json.loads(
        (ROOT / "static" / "config" / "ui_i18n.json").read_text(encoding="utf-8")
    )["strings"]
    for key, placeholders in (
        ("viewer.image_too_large", ("{width}", "{height}", "{megapixels}", "{size}")),
        ("viewer.image_too_large_hint", ()),
        ("viewer.download_original", ()),
    ):
        entry = i18n[key]
        assert entry["zh"] and entry["en"], key
        for placeholder in placeholders:
            assert placeholder in entry["zh"] and placeholder in entry["en"], (key, placeholder)


def test_api_file_bypasses_gzip_so_originals_stream_at_disk_speed(tmp_path, monkeypatch):
    """I-0571：/api/file 必须带 Content-Encoding: identity。

    GZipMiddleware(minimum_size=500) 会把 ~500MB 的 JPEG 用单核 zlib 重压一遍：
    实测 168.6MB/s → 38.6MB/s（体积几乎不变），用户看到的就是"大图加载慢、
    硬盘只跑 40MB/s"。缩略图路由早就用 identity 规避（tests/test_thumbnail_batch.py），
    原图/视频/下载/人脸裁剪同样必须有。
    """
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from starlette.middleware.gzip import GZipMiddleware

    import routes.viewer as viewer_mod

    monkeypatch.setattr(viewer_mod, "SOURCE_DIR", str(tmp_path))
    app = FastAPI()
    app.add_middleware(GZipMiddleware, minimum_size=500)  # 与 app.py 完全同配置
    app.include_router(viewer_mod.viewer_router)
    client = TestClient(app)

    payload = bytes(range(256)) * 4096  # 1MB 不可压数据
    (tmp_path / "big.jpg").write_bytes(payload)

    r = client.get("/api/file/big.jpg", headers={"Accept-Encoding": "gzip, deflate, br"})
    assert r.status_code == 200
    assert r.headers["content-encoding"] == "identity"
    assert r.content == payload
    assert r.headers["content-length"] == str(len(payload))


def test_binary_routes_declare_identity_content_encoding():
    """所有直接返回原始二进制的路由都必须显式 identity（防止 GZip 回退）。"""
    root = ROOT / "routes"
    for name, route in (
        ("viewer.py", "/file/"),
        ("viewer.py", "/video/"),
        ("download.py", "/download/"),
        ("faces.py", "/crop/"),
    ):
        source = (root / name).read_text(encoding="utf-8")
        assert "Content-Encoding" in source and "identity" in source, name
    viewer_source = (root / "viewer.py").read_text(encoding="utf-8")
    assert viewer_source.count('"Content-Encoding": "identity"') >= 3
