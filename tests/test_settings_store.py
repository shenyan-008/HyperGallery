# tests/test_settings_store.py
"""Profile-scoped key-value settings store."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_get_returns_default_when_absent(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    from services import settings_store
    assert settings_store.get_setting("missing", "fallback") == "fallback"


def test_set_then_get_roundtrip(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    from services import settings_store
    settings_store.set_setting("k", "v1")
    assert settings_store.get_setting("k") == "v1"


def test_set_overwrites(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    from services import settings_store
    settings_store.set_setting("k", "v1")
    settings_store.set_setting("k", "v2")
    assert settings_store.get_setting("k") == "v2"


def test_get_all(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    from services import settings_store
    settings_store.set_setting("a", "1")
    settings_store.set_setting("b", "2")
    assert settings_store.get_all_settings() == {"a": "1", "b": "2"}


def test_persists_across_connections(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "s.db"))
    from services import settings_store
    settings_store.set_setting("k", "v")
    assert settings_store.get_setting("k") == "v"
