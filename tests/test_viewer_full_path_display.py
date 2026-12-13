from pathlib import Path


def test_viewer_info_bar_keeps_full_relative_path_in_title_and_label():
    js = Path('static/js/viewer.js').read_text(encoding='utf-8')

    assert '<span class="info-path" title="${safePath}">${safePath}</span>' in js
    assert "const safePath = this._escapeHtml(file.relative_path || '');" in js
    assert '_getFolder(file.relative_path)' not in js


def test_viewer_sidebar_contains_full_path_field():
    js = Path('static/js/viewer.js').read_text(encoding='utf-8')

    assert 'data-i18n="viewer.full_path"' in js
    assert 'viewer-file-meta-panel' in js
    assert 'viewer-file-path-value' in js
    assert "const safeRelPath = this._escapeHtml(file.relative_path || '');" in js
