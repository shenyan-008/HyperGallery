# PURPOSE: Verify Pillow thumbnail error classification without opening production media.
# WHEN: Run after changing Pillow decode or thumbnail encoding behavior.
# MAINTAIN: Use only in-memory images and bytes.
# DO NOT: Read user libraries or write production thumbnail databases.
import io

from PIL import Image, ImageFile


def test_pillow_thumbnail_encodes_an_in_memory_jpeg():
    from services.thumbnail import _generate_image_bytes_pillow

    source = io.BytesIO()
    Image.new("RGB", (20, 10), (10, 20, 30)).save(source, format="JPEG")

    success, data, mime, width, height, error_code = _generate_image_bytes_pillow(
        "memory.jpg", source.getvalue()
    )

    assert success is True
    assert data
    assert mime in {"image/avif", "image/webp"}
    assert (width, height) == (20, 10)
    assert error_code == ""


def test_pillow_thumbnail_classifies_invalid_bytes_as_decode_failure():
    from services.thumbnail import _generate_image_bytes_pillow

    success, data, mime, width, height, error_code = _generate_image_bytes_pillow(
        "memory.jpg", b"not-an-image"
    )

    assert success is False
    assert data == b""
    assert mime == ""
    assert (width, height) == (0, 0)
    assert error_code == "image_header_unrecognized"


def test_pillow_thumbnail_accepts_recoverable_truncated_jpeg(monkeypatch):
    from services.thumbnail import _generate_image_bytes_pillow

    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    source = io.BytesIO()
    Image.new("RGB", (200, 100), (10, 20, 30)).save(source, format="JPEG")
    truncated = source.getvalue()[:-2]

    success, data, mime, width, height, error_code = _generate_image_bytes_pillow(
        "truncated.jpg", truncated
    )

    assert success is True
    assert data
    assert mime in {"image/avif", "image/webp"}
    assert (width, height) == (200, 100)
    assert error_code == ""
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False
