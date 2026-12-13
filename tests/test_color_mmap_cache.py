import json
import os
import sqlite3
from types import SimpleNamespace

import numpy as np

from services import color_extract


def _make_fake_colors_db(db_path: str, rows: list[tuple[int, list[dict]]]) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS file_colors ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "file_id INTEGER NOT NULL UNIQUE, "
        "dominant_colors TEXT)"
    )
    for fid, palette in rows:
        conn.execute(
            "INSERT OR REPLACE INTO file_colors (file_id, dominant_colors) VALUES (?, ?)",
            (fid, json.dumps(palette)),
        )
    conn.commit()
    conn.close()


class _FakeSession:
    def __init__(self, db_path: str):
        self._conn = sqlite3.connect(db_path)

    def connection(self):
        return SimpleNamespace(connection=SimpleNamespace(driver_connection=self._conn))

    def close(self):
        self._conn.close()


def test_color_mmap_cache_roundtrip_and_auto_invalidation(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_colors.db")
    _make_fake_colors_db(
        db_path,
        [
            (101, [{"hex": "#FF0000", "h": 0, "s": 100, "l": 50, "pct": 80}]),
            (102, [{"hex": "#0000FF", "h": 240, "s": 100, "l": 50, "pct": 70}]),
            (103, [{"hex": "#00FF00", "h": 120, "s": 100, "l": 50, "pct": 60}]),
        ],
    )

    import config
    import models.database as db_mod

    monkeypatch.setattr(config, "COLORS_DB_PATH", db_path)
    monkeypatch.setattr(db_mod, "get_colors_session", lambda: _FakeSession(db_path))
    color_extract.invalidate_color_cache()

    # 1. Cold build: writes mmap cache to disk and returns exact results
    res_cold = color_extract.search_colors_fast(0.0, 100.0, 50.0, threshold=1.0)
    assert len(res_cold) == 1 and res_cold[0][0] == 101
    cache_dir = f"{db_path}.mmap_cache"
    assert os.path.exists(os.path.join(cache_dir, "current.json"))
    assert color_extract._color_cache.get("mmap") is True
    assert isinstance(color_extract._color_cache["h"], np.memmap)

    # 2. Simulate restart: clear in-memory dict ONLY, reload from disk mmap without full scan
    with color_extract._color_cache_lock:
        color_extract._color_cache.clear()
    res_mmap = color_extract.search_colors_fast(0.0, 100.0, 50.0, threshold=1.0)
    assert res_mmap == res_cold
    assert color_extract._color_cache.get("mmap") is True
    first_gen = color_extract._color_cache.get("gen")

    # 3. External DB modification (without calling invalidate_color_cache) auto-rebuilds
    _make_fake_colors_db(
        db_path,
        [
            (104, [{"hex": "#FF0500", "h": 1, "s": 100, "l": 50, "pct": 90}]),
        ],
    )
    with color_extract._color_cache_lock:
        color_extract._color_cache.clear()
    res_updated = color_extract.search_colors_fast(0.0, 100.0, 50.0, threshold=1.0)
    assert [fid for fid, _ in res_updated] == [101, 104]
    assert color_extract._color_cache.get("gen") != first_gen

    # 4. Explicit invalidation removes current.json and forces clean rebuild
    color_extract.invalidate_color_cache()
    assert not os.path.exists(os.path.join(cache_dir, "current.json"))
    res_after_inv = color_extract.search_colors_fast(240.0, 100.0, 50.0, threshold=1.0)
    assert len(res_after_inv) == 1 and res_after_inv[0][0] == 102
    assert os.path.exists(os.path.join(cache_dir, "current.json"))
