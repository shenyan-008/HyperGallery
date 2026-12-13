# tests/test_thumbnail_shortedge.py
"""pyvips thumbnail must bound the SHORT edge to THUMBNAIL_SHORT_EDGE (spec 2026-06-19 §5.1).

Guards the 2026-06-20 fix: the old pyvips path bounded the LONG edge; the review also
flagged small-image upscaling inconsistency (BUG-7) and zero-dim crash (BUG-9).
"""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pyvips = pytest.importorskip("pyvips", reason="pyvips not installed")
from PIL import Image  # noqa: E402
import config  # noqa: E402
from services.thumbnail import _generate_image_bytes_pyvips  # noqa: E402


def _short_edge(data: bytes) -> int:
    im = Image.open(io.BytesIO(data))
    return min(im.width, im.height)


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    # Every test in this file gets an EMPTY settings DB → resolver falls back to config default.
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "settings.db"))


@pytest.mark.parametrize("w,h", [(2000, 1200), (1200, 2000), (1500, 1500), (800, 640), (641, 640)])
def test_large_image_short_edge_equals_config(tmp_path, w, h):
    p = tmp_path / f"{w}x{h}.png"
    Image.new("RGB", (w, h), (120, 90, 40)).save(p)
    ok, data, mime, ow, oh = _generate_image_bytes_pyvips(str(p))
    assert ok and mime == "image/avif"
    assert (ow, oh) == (w, h)                                  # orig dims reported as-is
    assert _short_edge(data) == config.THUMBNAIL_SHORT_EDGE    # short edge, NOT long edge


@pytest.mark.parametrize("w,h", [(400, 300), (300, 400), (200, 200)])
def test_small_image_is_upscaled_to_config_short_edge(tmp_path, w, h):
    # BUG-7 fix: pyvips path upscales small images to short-edge, consistent with Pillow/GIF/PSD
    p = tmp_path / f"{w}x{h}.png"
    Image.new("RGB", (w, h), (10, 200, 50)).save(p)
    ok, data, mime, ow, oh = _generate_image_bytes_pyvips(str(p))
    assert ok
    assert _short_edge(data) == config.THUMBNAIL_SHORT_EDGE


def test_corrupt_file_returns_false_not_crash(tmp_path):
    # BUG-9: must not raise (zero-dim / unreadable header) — returns success=False
    p = tmp_path / "corrupt.png"
    p.write_bytes(b"not a real image at all")
    ok, data, mime, ow, oh = _generate_image_bytes_pyvips(str(p))
    assert ok is False
    assert data == b""


def test_web_setting_changes_generated_short_edge(tmp_path):
    # Setting thumbnail_short_edge via the store must change the produced thumbnail.
    from services import settings_store
    settings_store.set_setting("thumbnail_short_edge", "320")  # writes to the isolated temp db
    p = tmp_path / "land.png"
    Image.new("RGB", (2000, 1200), (120, 90, 40)).save(p)
    ok, data, mime, ow, oh = _generate_image_bytes_pyvips(str(p))
    assert ok
    assert _short_edge(data) == 320  # NOT config's 640 — the web setting won
