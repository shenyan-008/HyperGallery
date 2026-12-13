# PURPOSE: Lock the EN/ZH switch and bounded source-local tag rendering contract.
# WHEN: Global locale state, tag sidebar grouping, or tag DOM rendering changes.
# MAINTAIN: Preserve raw source-qualified IDs and avoid media requests on locale changes.
# DO NOT: Open a browser, request media, or use production databases.

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_template_interpolation_is_not_mistaken_for_visible_copy():
    from scripts.audit_ui_localization import (
        _javascript_strings,
        _strip_template_interpolations,
    )

    assert _strip_template_interpolations("${file.filename}") == " "
    assert (
        _strip_template_interpolations(
            "Count: ${Math.min(page * size, total)}/${total}",
        )
        == "Count:  / "
    )
    nested = (
        "palette.innerHTML = `<div>${items.map(item => "
        "`<span>${item}</span>`).join('')}</div>`;"
    )
    strings = list(_javascript_strings(nested))
    assert len(strings) == 1
    assert strings[0][1] == "`"
    assert _strip_template_interpolations(strings[0][2]) == "<div> </div>"


def test_visible_sink_detection_ignores_nested_expression_literals():
    from scripts.audit_ui_localization import (
        _contains_visible_language,
        _is_visible_javascript_sink,
    )

    nested = "button.title = sidebar.classList.contains('desktop-collapsed')"
    condition = "output.textContent = status === 'tag_catalog_mismatch'"
    direct = "button.title = 'Hardcoded title'"
    branch = "button.title = collapsed ? 'Expand' : 'Collapse'"

    assert not _is_visible_javascript_sink(nested, nested.index("'desktop"))
    assert not _is_visible_javascript_sink(condition, condition.index("'tag_catalog"))
    assert _is_visible_javascript_sink(direct, direct.index("'Hardcoded"))
    assert _is_visible_javascript_sink(branch, branch.index("'Expand"))
    assert _is_visible_javascript_sink(branch, branch.index("'Collapse"))
    assert not _contains_visible_language("#FF5733")


def test_visible_ui_strings_are_resource_backed():
    from scripts.audit_ui_localization import JS_FILES, audit_ui_localization

    result = audit_ui_localization(ROOT)

    assert result["hardcoded_visible_strings"] == []
    assert result["missing_resource_keys"] == []
    assert result["invalid_resource_entries"] == []
    assert result["files_checked"] == 18
    assert "static/js/i18n.js" in JS_FILES
    assert "static/js/compute_nodes.js" in JS_FILES


def test_template_loads_locale_switch_before_application_scripts():
    template = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")

    assert 'id="locale-zh"' in template
    assert 'id="locale-en"' in template
    assert '/static/js/i18n.js' in template
    assert template.index('/static/js/i18n.js') < template.index('/static/js/app.js')


def test_locale_state_is_restricted_and_persistent():
    source = (ROOT / "static" / "js" / "i18n.js").read_text(encoding="utf-8")

    assert "aismart-locale" in source
    assert "new Set(['zh', 'en'])" in source
    assert "gallery:locale-changed" in source
    assert "localStorage.setItem" in source
    assert "ready" in source


def test_localized_modules_wait_for_locale_resource_before_initializing():
    localized_bootstraps = [
        "app.js",
        "batch_desc.js",
        "batch_tag.js",
        "compute_nodes.js",
        "faces.js",
        "filter.js",
        "mobile.js",
        "pagination.js",
        "search.js",
        "selection.js",
        "sidebar.js",
        "timeline.js",
        "viewer.js",
    ]

    for filename in localized_bootstraps:
        source = (ROOT / "static" / "js" / filename).read_text(encoding="utf-8")
        assert "GalleryI18n.ready.then" in source, filename


def test_sidebar_uses_catalog_categories_and_lazy_chunks():
    sidebar = (ROOT / "static" / "js" / "sidebar.js").read_text(encoding="utf-8")

    assert "/api/tags?${query}" in sidebar
    assert "tag.category_key" in sidebar
    assert ".category_zh" in sidebar
    assert ".category_en" in sidebar
    assert "/static/config/tag_categories.json" not in sidebar
    assert "__other__" not in sidebar
    assert "requestAnimationFrame" in sidebar
    assert "gallery:locale-changed" in sidebar
    assert "item.dataset.tagId = tag.id" in sidebar
    assert "item.dataset.tagName = tag.name" in sidebar


def test_sidebar_uses_source_local_filters_for_counts_and_selected_files():
    sidebar = (ROOT / "static" / "js" / "sidebar.js").read_text(encoding="utf-8")
    template = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    strings = json.loads(
        (ROOT / "static" / "config" / "ui_i18n.json").read_text(encoding="utf-8")
    )["strings"]

    for element_id in (
        "tag-filter-wd-min",
        "tag-filter-ram-min",
        "tag-filter-scene-top-k",
    ):
        assert f'id="{element_id}"' in template
    assert "aismart-tag-filters" in sidebar
    assert "AbortController" in sidebar
    assert "_tagFilterQuery" in sidebar
    assert "_tagFilterQuery(this._tagLocale)" in sidebar
    assert "/api/tags?${query}" in sidebar
    assert "/files?${query}" in sidebar
    for key in (
        "tags.filter.wd_min",
        "tags.filter.ram_min",
        "tags.filter.scene_top_k",
    ):
        assert key in strings


def test_locale_switch_preserves_expanded_groups_and_active_tag():
    sidebar = (ROOT / "static" / "js" / "sidebar.js").read_text(encoding="utf-8")
    create_item_prefix = sidebar.split("_createTagItem(tag)", 1)[1].split(
        "item.addEventListener('click'", 1
    )[0]

    assert "expandedGroupKeys" in sidebar
    assert "body.dataset.groupKey = groupKey" in sidebar
    assert "expandedGroupKeys.has(groupKey)" in sidebar
    assert "this._activeTagId === tag.id" in create_item_prefix
    assert "item.classList.add('active')" in create_item_prefix


def test_tag_ui_does_not_expose_backend_error_text():
    sidebar = (ROOT / "static" / "js" / "sidebar.js").read_text(encoding="utf-8")
    tags = (ROOT / "static" / "js" / "tags.js").read_text(encoding="utf-8")

    assert "err.detail" not in sidebar
    assert "alert(data.detail" not in tags
    assert "btn.title = llmData.message" not in tags
    assert "{ message: e.message }" not in tags


def test_compute_nodes_relocalizes_cached_rows_without_refetching():
    source = (ROOT / "static" / "js" / "compute_nodes.js").read_text(encoding="utf-8")
    locale_handler = source.split("gallery:locale-changed", 1)[1]

    assert "this.hasLoaded" in locale_handler
    assert "this.render(this.nodes)" in locale_handler
    assert "this.refresh()" not in locale_handler
