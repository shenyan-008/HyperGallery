# PURPOSE: Tests for metadata-only scanner census behavior.
# WHEN: Run before/after changing services.scan_census or CLI scan --census.
# MAINTAIN: Use temporary directories and metadata only.
# DO NOT: Open image bytes, write production DBs, or scan source libraries.
import os

import pytest


def test_census_counts_supported_and_unsupported_extensions(tmp_path, monkeypatch):
    from services import scan_census

    (tmp_path / "a.jpg").write_text("fake", encoding="utf-8")
    (tmp_path / "b.jpeg").write_text("fake", encoding="utf-8")
    (tmp_path / "c.heif").write_text("fake", encoding="utf-8")
    (tmp_path / "d.cr3").write_text("fake", encoding="utf-8")
    (tmp_path / "e.txt").write_text("fake", encoding="utf-8")

    report = scan_census.census_source_directory(
        str(tmp_path), supported_extensions={".jpg", ".jpeg", ".png"})

    assert report["total_files"] == 5
    assert report["supported_files"] == 2
    assert report["unsupported_files"] == 3
    assert report["extensions"][".jpg"] == {"count": 1, "supported": True}
    assert report["extensions"][".heif"] == {"count": 1, "supported": False}
    assert report["extensions"][".cr3"] == {"count": 1, "supported": False}


def test_census_detects_symlink_or_junction_without_following_by_default(tmp_path, monkeypatch):
    from services import scan_census

    target = tmp_path / "target"
    target.mkdir()
    (target / "inside.jpg").write_text("fake", encoding="utf-8")
    link = tmp_path / "linked"
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlink unavailable on this host: {exc}")

    no_follow = scan_census.census_source_directory(
        str(tmp_path), follow_links=False, supported_extensions={".jpg"})
    follow = scan_census.census_source_directory(
        str(tmp_path), follow_links=True, supported_extensions={".jpg"})

    assert no_follow["link_dirs_count"] == 1
    assert no_follow["supported_files"] == 1
    assert follow["supported_files"] == 2


def test_census_records_scandir_errors_without_crashing(tmp_path, monkeypatch):
    from services import scan_census

    real_scandir = scan_census.os.scandir

    def flaky_scandir(path):
        if os.fspath(path).endswith("bad"):
            raise PermissionError("blocked")
        return real_scandir(path)

    (tmp_path / "good").mkdir()
    (tmp_path / "good" / "a.jpg").write_text("fake", encoding="utf-8")
    (tmp_path / "bad").mkdir()
    monkeypatch.setattr(scan_census.os, "scandir", flaky_scandir)

    report = scan_census.census_source_directory(str(tmp_path), supported_extensions={".jpg"})

    assert report["supported_files"] == 1
    assert report["error_dirs_count"] == 1
    assert report["error_dirs"][0]["relative_path"].endswith("bad")
    assert "blocked" in report["error_dirs"][0]["error"]
