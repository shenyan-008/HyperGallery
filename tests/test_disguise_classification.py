"""伪装文件与良性后缀不一致严格分级单元测试。"""

import io
import struct
import zipfile

import pytest

from models.database import File
from services.file_integrity import check_file_integrity, classify_disguise_severity


@pytest.mark.parametrize(
    ("reason", "ext", "file_type", "expected_real_ext"),
    [
        # file_integrity.py 格式 — 图片同大类后缀不一致
        ("真实类型 image/webp（.webp），伪装为 .jpg", ".jpg", "image", ".webp"),
        ("真实类型 image/png（.png），伪装为 .jpg", ".jpg", "image", ".png"),
        ("真实类型 image/jpeg（.jpg），伪装为 .png", ".png", "image", ".jpg"),
        ("真实类型 image/gif（.gif），伪装为 .jpg", ".jpg", "image", ".gif"),
        ("真实类型 image/webp（.webp），伪装为 .gif", ".gif", "gif", ".webp"),
        ("真实类型 image/heif（.heic），伪装为 .jpg", ".jpg", "image", ".heic"),
        ("真实类型 image/avif（.avif），伪装为 .jpg", ".jpg", "image", ".avif"),
        # file_integrity.py 格式 — 视频同大类后缀不一致
        ("真实类型 video/x-matroska（.mkv），伪装为 .mp4", ".mp4", "video", ".mkv"),
        ("真实类型 video/quicktime（.mov），伪装为 .mp4", ".mp4", "video", ".mov"),
        ("真实类型 video/x-flv（.flv），伪装为 .mp4", ".mp4", "video", ".flv"),
        ("真实类型 video/mp2t（.ts），伪装为 .mp4", ".mp4", "video", ".ts"),
        ("真实类型 video/mp4（.mp4），伪装为 .mov", ".mov", "video", ".mp4"),
        # ondemand_pipeline.py 格式 — 图片同大类后缀不一致
        ("文件头是 .webp 但扩展名是 .jpg", ".jpg", "image", ".webp"),
        ("文件头是 .png 但扩展名是 .jpg", ".jpg", "image", ".png"),
        ("文件头是 .jpg 但扩展名是 .png", ".png", "image", ".jpg"),
        ("文件头是 .gif 但扩展名是 .jpg", ".jpg", "image", ".gif"),
    ],
)
def test_benign_same_family_mismatch(reason, ext, file_type, expected_real_ext):
    info = classify_disguise_severity(1, reason, ext, file_type)
    assert info["level"] == "mismatch"
    assert info["real_ext"] == expected_real_ext
    assert info["declared_ext"] == ext


@pytest.mark.parametrize(
    ("reason", "ext", "file_type"),
    [
        # 危险非媒体伪装（可执行程序/压缩包/PDF/HTML/SVG）
        ("真实类型 application/x-dosexec（.exe），伪装为 .jpg", ".jpg", "image"),
        ("真实类型 application/x-executable（.exe），伪装为 .png", ".png", "image"),
        ("真实类型 application/zip（.zip），伪装为 .jpg", ".jpg", "image"),
        ("真实类型 application/x-rar-compressed（.rar），伪装为 .mp4", ".mp4", "video"),
        ("真实类型 application/pdf（.pdf），伪装为 .jpg", ".jpg", "image"),
        ("真实类型 text/html，伪装为 image（.jpg）", ".jpg", "image"),
        ("真实类型 application/x-shellscript，伪装为 video（.mp4）", ".mp4", "video"),
        # SVG 可含脚本，严禁归入良性白名单
        ("真实类型 image/svg+xml（.svg），伪装为 .jpg", ".jpg", "image"),
        # 跨大类伪装（视频 ↔ 图片）
        ("真实类型 video/mp4（.mp4），伪装为 .jpg", ".jpg", "image"),
        ("真实类型 image/png（.png），伪装为 .mp4", ".mp4", "video"),
        ("类型不匹配: 真实 video/webm，声称 .jpg", ".jpg", "image"),
        ("文件头是 .png 但扩展名是 .mp4", ".mp4", "video"),
        # file_type 与检测大类冲突（防止被篡改/错标）
        ("真实类型 image/webp（.webp），伪装为 .jpg", ".jpg", "video"),
        ("真实类型 video/x-matroska（.mkv），伪装为 .mp4", ".mp4", "image"),
        # 文件头无法识别 / 损坏 / 原因为空 / 未知原因 → 一律 Fail-Closed 判为 danger
        ("文件头无法识别（声称 .jpg，可能损坏或伪装）", ".jpg", "image"),
        ("文件头无法识别（声称 .mp4，可能损坏或伪装）", ".mp4", "video"),
        ("", ".jpg", "image"),
        ("未知异常原因", ".jpg", "image"),
    ],
)
def test_dangerous_or_unknown_always_fail_closed(reason, ext, file_type):
    info = classify_disguise_severity(1, reason, ext, file_type)
    assert info["level"] == "danger"


def test_clean_file_is_none():
    info = classify_disguise_severity(0, "真实类型 application/x-dosexec（.exe），伪装为 .jpg", ".jpg", "image")
    assert info["level"] == "none"
    assert info["real_ext"] == ""


def test_file_model_exposes_disguise_level():
    mismatch_file = File(
        id=1,
        filename="fan.jpg",
        relative_path="fan.jpg",
        absolute_path="/tmp/fan.jpg",
        extension=".jpg",
        file_type="image",
        is_disguised=1,
        disguise_reason="真实类型 image/webp（.webp），伪装为 .jpg",
    )
    g_dict = mismatch_file.to_gallery_dict()
    f_dict = mismatch_file.to_dict()
    assert g_dict["is_disguised"] == 1
    assert g_dict["disguise_level"] == "mismatch"
    assert g_dict["disguise_real_ext"] == ".webp"
    assert g_dict["disguise_reason"] == "真实类型 image/webp（.webp），伪装为 .jpg"
    assert f_dict["disguise_level"] == "mismatch"

    danger_file = File(
        id=2,
        filename="trojan.jpg",
        relative_path="trojan.jpg",
        absolute_path="/tmp/trojan.jpg",
        extension=".jpg",
        file_type="image",
        is_disguised=1,
        disguise_reason="真实类型 application/x-dosexec（.exe），伪装为 .jpg",
    )
    assert danger_file.to_gallery_dict()["disguise_level"] == "danger"
    assert danger_file.to_gallery_dict()["disguise_real_ext"] == ".exe"

    clean_file = File(
        id=3,
        filename="normal.jpg",
        relative_path="normal.jpg",
        absolute_path="/tmp/normal.jpg",
        extension=".jpg",
        file_type="image",
        size=1024,
        is_disguised=0,
        disguise_reason="",
    )
    assert clean_file.to_gallery_dict()["disguise_level"] == "none"
    assert clean_file.to_gallery_dict()["disguise_real_ext"] == ""

    empty_file = File(
        id=4,
        filename="broken.png",
        relative_path="broken.png",
        absolute_path="/tmp/broken.png",
        extension=".png",
        file_type="image",
        size=0,
        is_disguised=1,
        disguise_reason="文件头无法识别（声称 .png，可能损坏或伪装）",
    )
    assert empty_file.to_gallery_dict()["disguise_level"] == "empty"


def test_check_file_integrity_catches_empty_script_and_extended_binary(tmp_path):
    # 0 字节空文件
    empty = tmp_path / "zero.jpg"
    empty.write_bytes(b"")
    r_empty = check_file_integrity(str(empty), ".jpg")
    assert r_empty["is_disguised"] is True
    assert r_empty["reason"].startswith("空文件")
    assert classify_disguise_severity(1, r_empty["reason"], ".jpg", "image", size=0)["level"] == "empty"

    # HTML / 脚本 / SVG 伪装为 .heic（之前会漏报）
    html_fake = tmp_path / "payload.heic"
    html_fake.write_bytes(b"<!DOCTYPE html><script>alert(1)</script>")
    r_html = check_file_integrity(str(html_fake), ".heic")
    assert r_html["is_disguised"] is True
    assert classify_disguise_severity(1, r_html["reason"], ".heic", "image", size=40)["level"] == "danger"

    # 未知损坏数据伪装为 .avif / .webm（之前会漏报）
    bad_avif = tmp_path / "corrupt.avif"
    bad_avif.write_bytes(b"\x01\x02\x03\x04random_garbage_bytes")
    r_avif = check_file_integrity(str(bad_avif), ".avif")
    assert r_avif["is_disguised"] is True
    assert classify_disguise_severity(1, r_avif["reason"], ".avif", "image", size=24)["level"] == "danger"


def _minimal_png_bytes() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"
        + struct.pack(">I", 0) + b"IEND" + b"\xae\x42\x60\x82"
    )


def _minimal_jpeg_bytes() -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + b"\x00" * 64 + b"\xff\xd9"


def _minimal_webp_bytes() -> bytes:
    payload = b"WEBP" + b"VP8 " + struct.pack("<I", 4) + b"\x00\x00\x00\x00"
    return b"RIFF" + struct.pack("<I", len(payload)) + payload


def _minimal_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("secret.txt", b"hidden archive content")
    return buf.getvalue()


def test_polyglot_detection_and_zero_false_positives(tmp_path):
    # 1. 正常图片（无图种）→ 零误报
    normal_jpg = tmp_path / "normal.jpg"
    normal_jpg.write_bytes(_minimal_jpeg_bytes())
    assert check_file_integrity(str(normal_jpg), ".jpg")["is_disguised"] is False

    normal_png = tmp_path / "normal.png"
    normal_png.write_bytes(_minimal_png_bytes())
    assert check_file_integrity(str(normal_png), ".png")["is_disguised"] is False

    normal_webp = tmp_path / "normal.webp"
    normal_webp.write_bytes(_minimal_webp_bytes())
    assert check_file_integrity(str(normal_webp), ".webp")["is_disguised"] is False

    # 正常 JPEG 尾部带非压缩包填充（如相机 MakerNote 残留）→ 零误报
    padded_jpg = tmp_path / "padded.jpg"
    padded_jpg.write_bytes(_minimal_jpeg_bytes() + b"SONY_MAKERNOTE_TRAILING_BYTES_1234567890")
    assert check_file_integrity(str(padded_jpg), ".jpg")["is_disguised"] is False

    # 2. JPEG + ZIP 图种 → 精准检出 polyglot (.zip)
    jpg_zip = tmp_path / "tuzhong_zip.jpg"
    jpg_zip.write_bytes(_minimal_jpeg_bytes() + _minimal_zip_bytes())
    r_zip = check_file_integrity(str(jpg_zip), ".jpg")
    assert r_zip["is_disguised"] is True
    assert r_zip["real_extension"] == ".zip"
    assert "图种" in r_zip["reason"]
    info_zip = classify_disguise_severity(1, r_zip["reason"], ".jpg", "image", size=jpg_zip.stat().st_size)
    assert info_zip["level"] == "polyglot"
    assert info_zip["real_ext"] == ".zip"

    # 3. PNG + RAR5 图种 → 精准检出 polyglot (.rar)
    png_rar = tmp_path / "tuzhong_rar.png"
    png_rar.write_bytes(_minimal_png_bytes() + b"Rar!\x1a\x07\x01\x00" + b"\x00" * 40)
    r_rar = check_file_integrity(str(png_rar), ".png")
    assert r_rar["is_disguised"] is True
    assert r_rar["real_extension"] == ".rar"
    info_rar = classify_disguise_severity(1, r_rar["reason"], ".png", "image", size=png_rar.stat().st_size)
    assert info_rar["level"] == "polyglot"
    assert info_rar["real_ext"] == ".rar"

    # 4. WebP + 7Z 图种 → 精准检出 polyglot (.7z)
    webp_7z = tmp_path / "tuzhong_7z.webp"
    webp_7z.write_bytes(_minimal_webp_bytes() + b"7z\xbc\xaf\x27\x1c\x00\x04" + b"\x00" * 40)
    r_7z = check_file_integrity(str(webp_7z), ".webp")
    assert r_7z["is_disguised"] is True
    assert r_7z["real_extension"] == ".7z"
    info_7z = classify_disguise_severity(1, r_7z["reason"], ".webp", "image", size=webp_7z.stat().st_size)
    assert info_7z["level"] == "polyglot"
    assert info_7z["real_ext"] == ".7z"
