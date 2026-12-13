# PURPOSE: Tests for effective processing settings and runtime CLI overrides.
# WHEN: Run before/after changing services.processing_settings.
# MAINTAIN: Keep DB-backed settings isolated.
# DO NOT: Touch real user databases or source libraries.
"""Effective thumbnail params: web setting > ENV default > hardcoded."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _fresh(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    return config


def test_default_when_no_setting(tmp_path, monkeypatch):
    config = _fresh(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "THUMBNAIL_SHORT_EDGE", 640)
    monkeypatch.setattr(config, "THUMBNAIL_QUALITY", 85)
    from services import processing_settings as ps
    assert ps.get_thumbnail_short_edge() == 640
    assert ps.get_thumbnail_quality() == 85


def test_web_setting_overrides_default(tmp_path, monkeypatch):
    config = _fresh(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "THUMBNAIL_SHORT_EDGE", 640)
    from services import settings_store, processing_settings as ps
    settings_store.set_setting("thumbnail_short_edge", "512")
    assert ps.get_thumbnail_short_edge() == 512


def test_invalid_setting_falls_back_to_default(tmp_path, monkeypatch):
    config = _fresh(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "THUMBNAIL_QUALITY", 85)
    from services import settings_store, processing_settings as ps
    settings_store.set_setting("thumbnail_quality", "not-a-number")
    assert ps.get_thumbnail_quality() == 85


def test_out_of_range_short_edge_is_clamped(tmp_path, monkeypatch):
    config = _fresh(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "THUMBNAIL_SHORT_EDGE", 640)
    from services import settings_store, processing_settings as ps
    settings_store.set_setting("thumbnail_short_edge", "-5")
    assert ps.get_thumbnail_short_edge() == 64       # clamped to lower bound
    settings_store.set_setting("thumbnail_short_edge", "999999")
    assert ps.get_thumbnail_short_edge() == 4096     # clamped to upper bound


def test_out_of_range_quality_is_clamped(tmp_path, monkeypatch):
    config = _fresh(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "THUMBNAIL_QUALITY", 85)
    from services import settings_store, processing_settings as ps
    settings_store.set_setting("thumbnail_quality", "0")
    assert ps.get_thumbnail_quality() == 1
    settings_store.set_setting("thumbnail_quality", "500")
    assert ps.get_thumbnail_quality() == 100


def test_runtime_dimension_source_override_is_scoped(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    from services import processing_settings as ps

    assert ps.get_dimension_input_source("search") == "original"
    token = ps.set_runtime_dimension_input_sources({"search": "thumbnail"})
    try:
        assert ps.get_dimension_input_source("search") == "thumbnail"
        assert ps.get_dimension_input_source("face") == "original"
    finally:
        ps.reset_runtime_dimension_input_sources(token)

    assert ps.get_dimension_input_source("search") == "original"
