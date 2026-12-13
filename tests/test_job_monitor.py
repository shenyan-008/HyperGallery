# PURPOSE: Tests for the read-only local job monitor service.
# WHEN: Change services.job_monitor profile/log selection behavior.
# MAINTAIN: Keep tests metadata/log-only; never read source images or write DBs.
# DO NOT: Launch production processing or touch source libraries.
def test_monitor_latest_uses_profile_log_dir(tmp_path, monkeypatch):
    from services import job_monitor

    monkeypatch.setattr(job_monitor, "_REPO", str(tmp_path))
    legacy_dir = tmp_path / "logs" / "legacy_local"
    photos_test_dir = tmp_path / "logs" / "photos_test_local"
    legacy_dir.mkdir(parents=True)
    photos_test_dir.mkdir(parents=True)
    (legacy_dir / "attempt_001_old.log").write_text(
        "dim=face done=1/1 success=1 errors=0\n", encoding="utf-8")
    expected = photos_test_dir / "attempt_001_new.log"
    expected.write_text("dim=face done=2/2 success=2 errors=0\n", encoding="utf-8")

    assert job_monitor._latest("attempt_*.log", profile="photos_test") == str(expected)
