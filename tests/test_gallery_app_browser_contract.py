# PURPOSE: Lock numeric-only browser acceptance for the final real Photos_TEST App.
# WHEN: Main page loading, API totals, or browser acceptance policy changes.
# MAINTAIN: Require real counts while blocking all media, fonts, and external requests.
# DO NOT: Start a browser, inspect media, screenshot, or expose private paths and labels.
from pathlib import Path


def test_gallery_app_browser_acceptance_is_real_numeric_and_media_blocked():
    source = (
        Path(__file__).resolve().parents[1]
        / "scripts" / "playwright_gallery_app_numeric.js"
    ).read_text("utf-8")

    assert "3977" in source
    assert "3967" in source
    assert "persons.total !== 51" in source
    assert "App.state.totalFiles" not in source
    assert "#total-info" in source
    assert "['image', 'media', 'font']" in source
    assert "successfulMediaResponses !== 0" in source
    assert "pageErrors !== 0" in source
    assert "window.__galleryAcceptance" in source
    assert "new URL(" not in source
    assert "page.screenshot" not in source
    assert "relative_path" not in source
    assert "filename" not in source


def test_python_browser_runner_preserves_the_same_privacy_contract():
    source = (
        Path(__file__).resolve().parents[1]
        / "scripts" / "playwright_gallery_app_numeric.py"
    ).read_text("utf-8")

    assert 'MEDIA_TYPES = {"image", "media", "font"}' in source
    assert '"registered_files": result["galleryTotal"]' in source
    assert 'result["personsTotal"] != 51' in source
    assert 'counters["successful_media_responses"]' in source
    assert 'counters["page_errors"]' in source
    assert "--simulate-person-gallery-race" in source
    assert "App._pageCache.clear()" in source
    assert "page.screenshot" not in source
    assert "relative_path" not in source
    assert "filename" not in source
