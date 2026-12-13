# PURPOSE: Verify hidden browser search samples remain restricted to matching test profiles.
# WHEN: Change browser sample profile support or acceptance environments.
# MAINTAIN: Test names only; never open profile databases or source media.
# DO NOT: Permit production profiles or mismatched profile selection.
import pytest
from types import SimpleNamespace


def test_browser_sample_profile_allows_matching_test_profiles_only():
    from scripts.run_search_browser_sample import _validate_test_profile

    _validate_test_profile("test", "test")
    _validate_test_profile("rtx3050", "rtx3050")

    with pytest.raises(ValueError, match="restricted to test profiles"):
        _validate_test_profile("f", "f")
    with pytest.raises(ValueError, match="does not match"):
        _validate_test_profile("rtx3050", "test")


def test_playwright_cli_search_keeps_source_path_in_captured_upload_only(tmp_path):
    from scripts.run_search_browser_sample import _run_playwright_cli_search

    source_path = tmp_path / "private.jpg"
    source_path.write_bytes(b"test-only")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((list(command), dict(kwargs)))
        stdout = ""
        if any(str(value).endswith("playwright_image_search_verify.js") for value in command):
            stdout = '### Result\n{"query_file_id":7,"api_first_similarity":100}\n'
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    result = _run_playwright_cli_search(
        "npx.cmd", source_path, 7, runner=fake_run
    )

    assert result == {"query_file_id": 7, "api_first_similarity": 100}
    assert len(calls) == 5
    upload_calls = [command for command, _kwargs in calls if "upload" in command]
    assert upload_calls == [[
        "npx.cmd", "--yes", "--package", "@playwright/cli",
        "playwright-cli", "upload", str(source_path),
    ]]
    assert all(kwargs["capture_output"] is True for _command, kwargs in calls)
    assert all(str(source_path) not in (kwargs.get("stdout") or "") for _command, kwargs in calls)
