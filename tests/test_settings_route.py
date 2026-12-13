# tests/test_settings_route.py
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_get_settings_returns_effective_values(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setattr(config, "THUMBNAIL_SHORT_EDGE", 640)
    monkeypatch.setattr(config, "THUMBNAIL_QUALITY", 85)
    from routes.settings import get_settings
    out = asyncio.run(get_settings())
    assert out["thumbnail_short_edge"] == 640
    assert out["thumbnail_quality"] == 85


def test_post_thumbnail_persists_and_validates(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    from routes.settings import set_thumbnail_settings, ThumbnailSettings, get_settings
    ok = asyncio.run(set_thumbnail_settings(ThumbnailSettings(short_edge=512, quality=90)))
    assert ok["status"] == "ok"
    out = asyncio.run(get_settings())
    assert out["thumbnail_short_edge"] == 512 and out["thumbnail_quality"] == 90
    # validation
    bad = asyncio.run(set_thumbnail_settings(ThumbnailSettings(short_edge=10, quality=90)))
    assert bad["status"] == "error"



def test_dimension_input_settings_roundtrip(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    from routes.settings import (
        DimensionInputSettings,
        get_settings,
        set_dimension_input,
    )

    out = asyncio.run(get_settings())
    assert out["dimension_inputs"]["tags_wd"] == "thumbnail"
    assert out["dimension_inputs"]["search"] == "original"

    ok = asyncio.run(set_dimension_input(DimensionInputSettings(dimension="search", source="thumbnail")))
    assert ok == {"status": "ok", "dimension": "search", "source": "thumbnail"}
    out = asyncio.run(get_settings())
    assert out["dimension_inputs"]["search"] == "thumbnail"

    bad_dim = asyncio.run(set_dimension_input(DimensionInputSettings(dimension="thumbnail", source="original")))
    assert bad_dim["status"] == "error"
    bad_source = asyncio.run(set_dimension_input(DimensionInputSettings(dimension="search", source="small")))
    assert bad_source["status"] == "error"
