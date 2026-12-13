# PURPOSE: Lock tag-hidden config store (per-library JSON, atomic, corruption-safe).
# WHEN: services/tag_hidden.py changes (eye-button hide/show feature).
# MAINTAIN: Use tmp_path for config dir; never touch real profile data.
# DO NOT: Read or write real database/f/tag_hidden.json or any sqlite file.

import json
import os

import config
import services.tag_hidden as th


def _point_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))


def test_load_missing_returns_empty_structure(tmp_path, monkeypatch):
    _point_config(tmp_path, monkeypatch)
    data = th.load()
    assert set(data["hidden"]) == {"wd", "ram", "scene", "user"}
    assert all(items == [] for items in data["hidden"].values())


def test_save_then_load_roundtrip(tmp_path, monkeypatch):
    _point_config(tmp_path, monkeypatch)
    data = {"hidden": {"wd": [1, 7239], "ram": [], "scene": [], "user": []}}
    th.save(data)
    assert th.load() == data
    # 原子写：无 .tmp 残留
    assert not os.path.exists(str(tmp_path / "tag_hidden.json.tmp"))


def test_corrupted_file_treated_as_empty(tmp_path, monkeypatch):
    _point_config(tmp_path, monkeypatch)
    (tmp_path / "tag_hidden.json").write_text("{broken json!!", encoding="utf-8")
    data = th.load()
    assert all(items == [] for items in data["hidden"].values())


def test_set_hidden_toggle(tmp_path, monkeypatch):
    _point_config(tmp_path, monkeypatch)
    assert th.is_hidden("wd", 7239) is False
    th.set_hidden("wd", 7239, True)
    assert th.is_hidden("wd", 7239) is True
    th.set_hidden("wd", 7239, False)
    assert th.is_hidden("wd", 7239) is False


def test_replace_source_all_hidden(tmp_path, monkeypatch):
    _point_config(tmp_path, monkeypatch)
    th.replace_source("wd", [1, 2, 3])
    assert th.is_hidden("wd", 1) is True
    assert th.is_hidden("wd", 3) is True
    assert th.is_hidden("ram", 1) is False
    th.replace_source("wd", [])
    assert th.is_hidden("wd", 1) is False


def test_hidden_sources_isolated(tmp_path, monkeypatch):
    _point_config(tmp_path, monkeypatch)
    th.set_hidden("wd", 5, True)
    th.set_hidden("ram", 7, True)
    assert th.is_hidden("wd", 7) is False
    assert th.is_hidden("ram", 5) is False
