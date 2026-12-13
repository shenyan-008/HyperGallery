# PURPOSE: tests for scripts/migrate_sig_split.py — per-dimension signature split
#   migration (count verification, sampling, legacy rename, idempotency).
# WHEN: run when changing the migration script or the signature routing.
# DO NOT: touch a real profile database — all fixtures use tmp databases.
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "migrate_sig_split.py"


def _seed_legacy(db_dir: Path, profile="f"):
    db_dir.mkdir(parents=True, exist_ok=True)
    legacy = db_dir / f"{profile}_artifact_sig.db"
    con = sqlite3.connect(str(legacy))
    con.execute(
        "CREATE TABLE artifact_sig (file_id INTEGER NOT NULL, dimension TEXT NOT NULL, "
        "signature TEXT NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY (file_id, dimension))"
    )
    con.execute(
        "CREATE TABLE artifact_failure (file_id INTEGER NOT NULL, dimension TEXT NOT NULL, "
        "signature TEXT NOT NULL, error_code TEXT NOT NULL, updated_at REAL NOT NULL, "
        "PRIMARY KEY (file_id, dimension))"
    )
    for i in range(1, 301):
        con.execute("INSERT INTO artifact_sig VALUES (?,?,?,?)", (i, "thumbnail", "thumb-sig", float(i)))
    for i in range(301, 601):
        con.execute("INSERT INTO artifact_sig VALUES (?,?,?,?)", (i, "tags_wd", "wd-sig", float(i)))
    for i in range(601, 701):
        con.execute("INSERT INTO artifact_sig VALUES (?,?,?,?)", (i, "face", "face-sig", float(i)))
    con.execute("INSERT INTO artifact_failure VALUES (1,'thumbnail','thumb-sig','decode_fail',1.0)")
    con.execute("INSERT INTO artifact_failure VALUES (301,'tags_wd','wd-sig','persist_fail',2.0)")
    con.commit()
    con.close()
    return legacy


def _run(db_dir: Path, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--profile", "f", "--database-dir", str(db_dir),
         "--batch-size", "100", *extra],
        capture_output=True, text=True, cwd=str(REPO), timeout=300,
    )


def _count(db: Path, dim: str, table="artifact_sig"):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    n = con.execute(f"SELECT COUNT(*) FROM {table} WHERE dimension=?", (dim,)).fetchone()[0]
    con.close()
    return n


def test_migrate_splits_and_verifies(tmp_path):
    db_dir = tmp_path / "database"
    _seed_legacy(db_dir)
    result = _run(db_dir)
    assert result.returncode == 0, result.stderr
    assert '"verification": "PASS"' in result.stdout
    assert _count(db_dir / "f_thumb_sig.db", "thumbnail") == 300
    assert _count(db_dir / "f_tag_sig.db", "tags_wd") == 300
    assert _count(db_dir / "f_face_sig.db", "face") == 100
    assert _count(db_dir / "f_thumb_sig.db", "thumbnail", "artifact_failure") == 1
    assert _count(db_dir / "f_tag_sig.db", "tags_wd", "artifact_failure") == 1


def test_migrate_legacy_rename(tmp_path):
    db_dir = tmp_path / "database"
    legacy = _seed_legacy(db_dir)
    result = _run(db_dir, "--legacy-rename")
    assert result.returncode == 0, result.stderr
    assert not legacy.exists()
    assert Path(str(legacy) + ".legacy").is_file()


def test_migrate_is_idempotent(tmp_path):
    db_dir = tmp_path / "database"
    _seed_legacy(db_dir)
    first = _run(db_dir)
    assert first.returncode == 0, first.stderr
    second = _run(db_dir)
    assert second.returncode == 0, second.stderr
    assert '"verification": "PASS"' in second.stdout
    # counts unchanged after the second pass
    assert _count(db_dir / "f_thumb_sig.db", "thumbnail") == 300
    assert _count(db_dir / "f_tag_sig.db", "tags_wd") == 300


def test_migrate_missing_legacy_fails_clean(tmp_path):
    db_dir = tmp_path / "database"
    db_dir.mkdir(parents=True)
    result = _run(db_dir)
    assert result.returncode == 2
    assert "not found" in (result.stdout + result.stderr)
