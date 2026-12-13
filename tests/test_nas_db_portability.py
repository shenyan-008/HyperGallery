"""Regression tests for Windows <-> Linux Synology NAS zero-friction database portability."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
import pytest
from fastapi import HTTPException


def test_auto_adopt_single_copied_database_profile(tmp_path: Path, monkeypatch):
    import config

    monkeypatch.delenv("AISMART_DISABLE_DB_PROFILE_AUTODETECT", raising=False)
    # 1. Empty directory keeps configured profile ('nas')
    assert config._resolve_effective_database_profile(str(tmp_path), "nas") == "nas"

    # 2. Single copied photos_files.db (plus view cache / checkpoint noise) auto-adopts 'photos'
    (tmp_path / "photos_files.db").write_bytes(b"SQLite format 3\x00")
    (tmp_path / "photos_files_view_cache.db").write_bytes(b"x")
    (tmp_path / "photos_files.db.scan_checkpoint.db").write_bytes(b"x")
    assert config._resolve_effective_database_profile(str(tmp_path), "nas") == "photos"

    # 3. If nas_files.db itself exists, 'nas' wins
    (tmp_path / "nas_files.db").write_bytes(b"SQLite format 3\x00")
    assert config._resolve_effective_database_profile(str(tmp_path), "nas") == "nas"

    # 4. Multiple foreign *_files.db is ambiguous -> keeps configured profile
    (tmp_path / "nas_files.db").unlink()
    (tmp_path / "f_files.db").write_bytes(b"SQLite format 3\x00")
    assert config._resolve_effective_database_profile(str(tmp_path), "nas") == "nas"


def test_safe_join_cross_os_separators_and_traversal_guard(tmp_path: Path):
    from services.security import safe_join

    sub = tmp_path / "MobileBackup" / "OZ"
    sub.mkdir(parents=True)
    img = sub / "IMG_001.jpg"
    img.write_bytes(b"jpeg")

    # Windows backslash DB relative_path resolved on current host (Linux or Windows)
    resolved = safe_join(str(tmp_path), r"MobileBackup\OZ\IMG_001.jpg", resolve_symlinks=True)
    assert Path(resolved) == img.resolve()

    # Forward-slash relative_path also resolves identically
    resolved_posix = safe_join(str(tmp_path), "MobileBackup/OZ/IMG_001.jpg", resolve_symlinks=True)
    assert Path(resolved_posix) == img.resolve()

    # Cross-separator traversal attempts must always raise 403
    with pytest.raises(HTTPException) as exc1:
        safe_join(str(tmp_path), r"..\..\etc\passwd")
    assert exc1.value.status_code == 403

    with pytest.raises(HTTPException) as exc2:
        safe_join(str(tmp_path), "../../etc/passwd")
    assert exc2.value.status_code == 403


def test_db_path_sep_and_folder_range_index_alignment(tmp_path: Path, monkeypatch):
    import config
    from services.security import (
        db_path_sep,
        folder_like_pattern,
        folder_range_pattern,
        invalidate_db_path_sep_cache,
        normalize_db_relpath,
    )

    win_db = tmp_path / "photos_files.db"
    conn = sqlite3.connect(str(win_db))
    conn.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, is_excluded INTEGER, relative_path TEXT)")
    conn.execute(
        "INSERT INTO files (id, is_excluded, relative_path) VALUES (1, 0, ?), (2, 0, ?)",
        (r"MobileBackup\OZ\a.jpg", r"MobileBackup\OZ2\b.jpg"),
    )
    conn.commit()
    conn.close()

    invalidate_db_path_sep_cache()
    monkeypatch.setattr(config, "DATABASE_PATH", str(win_db))

    assert db_path_sep() == "\\"
    assert normalize_db_relpath("MobileBackup/OZ/") == r"MobileBackup\OZ"
    lo, hi = folder_range_pattern("MobileBackup/OZ")
    assert lo == "MobileBackup\\OZ\\"
    assert folder_like_pattern("MobileBackup/OZ") == "MobileBackup\\OZ\\%"

    # Verify exact half-open range matches 'MobileBackup\OZ\a.jpg' and excludes sibling 'MobileBackup\OZ2\b.jpg'
    c2 = sqlite3.connect(str(win_db))
    matched = [
        r[0]
        for r in c2.execute(
            "SELECT id FROM files WHERE is_excluded=0 AND relative_path>=? AND relative_path<?",
            (lo, hi),
        ).fetchall()
    ]
    c2.close()
    assert matched == [1]


def test_video_search_cross_os_key_and_legacy_parquet_resolution(tmp_path: Path, monkeypatch):
    import config
    from services import video_search as vs

    monkeypatch.setattr(config, "SOURCE_DIR", "/library")
    existing = {
        r"D:\Photos\MobileBackup\OZ\clip01.mp4": ((1024, 999999), [{"video_path": r"D:\Photos\MobileBackup\OZ\clip01.mp4"}]),
    }
    matched = vs.VideoSearchEngine._find_cross_os_key("/library/MobileBackup/OZ/clip01.mp4", existing)
    assert matched == r"D:\Photos\MobileBackup\OZ\clip01.mp4"
    assert vs.VideoSearchEngine._find_cross_os_key("/library/Other/clip01.mp4", existing) is None

    # Legacy sy_video_features.parquet fallback when photos_video_features.parquet does not exist yet
    primary = tmp_path / "photos_video_features.parquet"
    legacy = tmp_path / "sy_video_features.parquet"
    legacy.write_bytes(b"PAR1")
    monkeypatch.setattr(vs, "VIDEO_SEARCH_PARQUET_PATH", str(primary))
    monkeypatch.setattr(vs, "_LEGACY_VIDEO_PARQUET_CANDIDATES", (str(legacy),))

    eng = vs.VideoSearchEngine()
    assert eng._resolve_read_parquet_path() == str(legacy)
    primary.write_bytes(b"PAR1")
    assert eng._resolve_read_parquet_path() == str(primary)
