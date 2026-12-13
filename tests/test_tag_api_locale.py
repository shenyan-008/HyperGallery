# PURPOSE: Lock locale-aware tag API fields, cache isolation, and raw-key stability.
# WHEN: Tag catalog localization or GET /api/tags behavior changes.
# MAINTAIN: Assert locale changes presentation only, never source-qualified IDs or counts.
# DO NOT: Read media or production databases.

import asyncio
import json

import pytest
from fastapi import HTTPException, Response


def test_localized_model_fields_keep_raw_key(monkeypatch):
    import services.tag_localization as localization

    monkeypatch.setattr(
        localization,
        "lookup_catalog_entry",
        lambda source, raw_name: {
            "source": source,
            "raw_name": raw_name,
            "name_en": raw_name,
            "name_zh": "蓝发",
            "category_key": "general",
            "category_en": "General",
            "category_zh": "通用",
        },
    )

    zh = localization.localized_tag_fields("wd", "blue_hair", "zh")
    en = localization.localized_tag_fields("wd", "blue_hair", "en")

    assert zh["display_name"] == "蓝发"
    assert en["display_name"] == "blue_hair"
    assert zh["display_name_en"] == en["display_name_en"] == "blue_hair"
    assert zh["category_key"] == en["category_key"] == "general"


def test_user_tag_is_not_machine_translated():
    from services.tag_localization import localized_tag_fields

    fields = localized_tag_fields("user", "用户自建", "en")
    assert fields["display_name"] == "用户自建"
    assert fields["display_name_en"] == "用户自建"
    assert fields["category_key"] == "user"


def test_tag_api_caches_zh_and_en_separately(monkeypatch):
    import routes.tags as tag_routes

    query_calls = []

    class Token:
        cache_identity = ("stable",)
        files_before = ("stable-files",)

    rows = [
        {"store_source": source, "source_tag_id": 1,
         "name": f"{source}_raw", "created_time": None, "file_count": 7}
        for source in tag_routes.TAG_STORE_SOURCES
    ]

    def snapshot(_policy):
        query_calls.append("snapshot")
        return rows, Token()

    def localized(source, name, lang):
        return {
            "display_name": f"{lang}-{source}",
            "display_name_en": name,
            "display_name_zh": f"中文-{source}",
            "category_key": "general" if source != "user" else "user",
            "category_en": "General" if source != "user" else "User / LLM",
            "category_zh": "通用" if source != "user" else "用户 / LLM",
        }

    monkeypatch.setattr(tag_routes, "read_tag_list_snapshot", snapshot)
    monkeypatch.setattr(tag_routes, "read_tag_view_revision", lambda: Token())
    monkeypatch.setattr(tag_routes, "localized_tag_fields", localized)
    tag_routes.invalidate_tags_cache()

    zh_first = asyncio.run(tag_routes.get_all_tags("zh"))
    en_first = asyncio.run(tag_routes.get_all_tags("en"))
    zh_cached = asyncio.run(tag_routes.get_all_tags("zh"))

    assert all(isinstance(response, Response) for response in (zh_first, en_first, zh_cached))
    zh_data = json.loads(zh_first.body)
    en_data = json.loads(en_first.body)
    assert [(row["id"], row["file_count"]) for row in zh_data] == [
        (row["id"], row["file_count"]) for row in en_data
    ]
    assert zh_data[0]["display_name"].startswith("zh-")
    assert en_data[0]["display_name"].startswith("en-")
    assert query_calls == ["snapshot", "snapshot"]


def test_tag_api_order_is_independent_of_language(monkeypatch):
    import routes.tags as tag_routes

    class Token:
        cache_identity = ("stable",)
        files_before = ("stable-files",)

    rows = []
    for source in tag_routes.TAG_STORE_SOURCES:
        rows.extend([
            {"store_source": source, "source_tag_id": 2,
             "name": f"{source}_b", "created_time": None, "file_count": 8},
            {"store_source": source, "source_tag_id": 1,
             "name": f"{source}_a", "created_time": None, "file_count": 7},
        ])

    def localized(source, name, lang):
        is_first = name.endswith("_a")
        names = {
            "display_name_en": "a-first" if is_first else "z-second",
            "display_name_zh": "z-first" if is_first else "a-second",
        }
        return {
            **names,
            "display_name": names[f"display_name_{lang}"],
            "category_key": "general",
            "category_en": "General",
            "category_zh": "通用",
        }

    monkeypatch.setattr(
        tag_routes, "read_tag_list_snapshot", lambda _policy: (rows, Token())
    )
    monkeypatch.setattr(tag_routes, "localized_tag_fields", localized)
    tag_routes.invalidate_tags_cache()

    zh_data = json.loads(asyncio.run(tag_routes.get_all_tags("zh")).body)
    en_data = json.loads(asyncio.run(tag_routes.get_all_tags("en")).body)
    expected_ids = [
        f"{source}:{tag_id}"
        for source in tag_routes.TAG_STORE_SOURCES
        for tag_id in (1, 2)
    ]

    assert [row["id"] for row in zh_data] == expected_ids
    assert [row["id"] for row in en_data] == expected_ids
    assert zh_data[0]["display_name"] == "z-first"
    assert en_data[0]["display_name"] == "a-first"


def test_tag_api_rejects_invalid_language():
    import routes.tags as tag_routes

    with pytest.raises(HTTPException) as error:
        asyncio.run(tag_routes.get_all_tags("fr"))
    assert error.value.status_code == 400
    assert error.value.detail == "invalid_language"
