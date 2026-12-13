# PURPOSE: Lock complete Chinese display labels for every Places365 scene category.
# WHEN: Scene metadata, tag API payloads, or sidebar label rendering changes.
# MAINTAIN: Preserve raw English names as stable keys and localize display names only.
# DO NOT: Translate user-created tags or mutate persisted tag names.
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_places365_display_mapping_is_complete_and_chinese():
    from services.tag_localization import (
        localized_tag_fields,
        places365_display_name,
        places365_names,
        tag_display_name,
    )

    metadata = json.loads(
        (ROOT / "models" / "rope_vit_reg4_b14_capi-places365.onnx_metadata.json")
        .read_text(encoding="utf-8")
    )
    expected = set(metadata["class_to_idx"])

    assert places365_names() == expected
    assert all(not places365_display_name(name).isascii() for name in expected)
    assert tag_display_name("user_custom_tag") == "user_custom_tag"
    feet = localized_tag_fields("wd", "feet", "zh")
    assert feet["display_name_zh"]
    assert feet["display_name_en"] == "feet"
    canonical = localized_tag_fields("ram", "DVD", "zh")
    assert canonical["display_name"] == "DVD"
    assert canonical["display_name_en"] == "DVD"
    assert canonical["display_name_zh"] == "DVD"


def test_wd_general_two_level_fields_are_present():
    from services.tag_localization import localized_tag_fields

    fields = localized_tag_fields("wd", "nipple_clamps", "zh")
    assert fields["group_key"] == "adult"
    assert fields["group_zh"] == "成人内容"
    assert fields["group_en"] == "Adult Content"
    assert fields["subcategory_key"] == "bondage_fetish"
    assert fields["subcategory_zh"] == "恋物与捆绑"
    assert fields["subcategory_en"] == "Bondage & Fetish"


def test_wd_non_general_has_null_two_level_fields():
    from services.tag_localization import localized_tag_fields

    fields = localized_tag_fields("wd", "2b_(nier:automata)", "zh")
    assert fields["category_key"] == "character"
    assert fields["group_key"] is None
    assert fields["subcategory_key"] is None


def test_wd_general_all_tags_have_two_level_fields():
    from services.tag_catalog import load_catalog

    catalog = load_catalog("wd")
    general = [entry for entry in catalog.values() if entry["category_key"] == "general"]
    assert len(general) == 8106
    for entry in general:
        assert entry["group_key"] and entry["group_en"] and entry["group_zh"]
        assert entry["subcategory_key"] and entry["subcategory_en"] and entry["subcategory_zh"]
    non_general = [entry for entry in catalog.values() if entry["category_key"] != "general"]
    for entry in non_general:
        assert "group_key" not in entry and "subcategory_key" not in entry


def test_sidebar_renders_display_name_but_keeps_raw_tag_key():
    sidebar = (ROOT / "static" / "js" / "sidebar.js").read_text(encoding="utf-8")

    assert "tag.category_key" in sidebar
    assert "categoryTags[0].category_zh" in sidebar
    assert "categoryTags[0].category_en" in sidebar
    assert "item.dataset.tagName = tag.name" in sidebar


def test_sidebar_renders_two_level_wd_groups_with_adult_notice():
    sidebar = (ROOT / "static" / "js" / "sidebar.js").read_text(encoding="utf-8")

    assert "_renderCategoryBody" in sidebar
    assert "tag-group-header" in sidebar
    assert "_renderGroupBody" in sidebar
    assert "tag-subcategory-header" in sidebar
    assert "subcategory_zh" in sidebar
    assert "tags.adult_notice" in sidebar
    assert "tag-18plus-badge" in sidebar


def test_viewer_order_follows_justified_display_order():
    gallery_js = (ROOT / "static" / "js" / "gallery.js").read_text(encoding="utf-8")

    # 查看器必须跟随界面显示顺序：justified 按日期重排后记录 _displayOrder，
    # openViewer 用它而非原始数据数组
    assert "_displayOrder = null" in gallery_js          # renderFiles 重置
    assert "this._displayOrder = sortedKeys.flatMap" in gallery_js  # 记录实际显示顺序
    assert "this._displayOrder || this._lastRenderedFiles" in gallery_js  # openViewer 优先显示顺序


def test_unknown_persisted_model_key_uses_uncategorized_fallback(monkeypatch):
    import services.tag_localization as localization
    from services.tag_catalog import CatalogMismatchError

    def unknown(_source, _raw_name):
        raise CatalogMismatchError("unknown wd model key")

    monkeypatch.setattr(localization, "lookup_catalog_entry", unknown)
    monkeypatch.setattr(localization, "load_catalog", lambda _source: {"known": {}} , raising=False)

    fields = localization.localized_tag_fields("wd", "future_model_key", "zh")

    assert fields == {
        "display_name": "future_model_key",
        "display_name_en": "future_model_key",
        "display_name_zh": "future_model_key",
        "category_key": "uncategorized",
        "category_en": "Uncategorized",
        "category_zh": "\u672a\u5206\u7c7b",
    }


def test_catalog_corruption_still_fails_closed_during_localization(monkeypatch):
    import services.tag_localization as localization
    from services.tag_catalog import CatalogMismatchError

    def corrupt(*_args):
        raise CatalogMismatchError("cannot read catalog")

    monkeypatch.setattr(localization, "lookup_catalog_entry", corrupt)
    monkeypatch.setattr(localization, "load_catalog", corrupt, raising=False)

    with pytest.raises(CatalogMismatchError, match="tag_catalog_mismatch"):
        localization.localized_tag_fields("wd", "future_model_key", "en")
