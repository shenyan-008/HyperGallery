# PURPOSE: Lock one source-aware tag filter policy across direct, aggregate, and API reads.
# WHEN: Tag thresholds, tag list/file queries, or request validation changes.
# MAINTAIN: Use only temporary numeric SQLite profiles and exact stable error codes.
# DO NOT: Read media, protected databases, or runtime services.
"""Source-policy tag filtering contracts."""

import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _configure_filter_profile(monkeypatch, tmp_path, *, publish_aggregate):
    import config
    from models.database import initialize_tag_store
    from services.tag_aggregate import (
        build_aggregate_receipt_payload,
        close_tag_aggregate_resources,
        create_aggregate_schema,
        tag_aggregate_receipt_path,
    )

    close_tag_aggregate_resources()
    database_dir = tmp_path / "database" / "filter"
    stores = database_dir / "filter_tag_stores"
    stores.mkdir(parents=True)
    paths = {
        source: stores / f"filter_tags_{source}.db"
        for source in ("wd", "ram", "scene", "user")
    }
    aggregate = stores / "filter_tags_all.db"
    files = database_dir / "filter_files.db"
    monkeypatch.setattr(config, "DATABASE_PROFILE", "filter", raising=False)
    monkeypatch.setattr(config, "DATABASE_DIR", str(database_dir), raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(files), raising=False)
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores), raising=False)
    for source, path in paths.items():
        monkeypatch.setattr(
            config, f"TAGS_{source.upper()}_DB_PATH", str(path), raising=False
        )
        initialize_tag_store(source, str(path))
    monkeypatch.setattr(
        config, "TAGS_AGGREGATE_DB_PATH", str(aggregate), raising=False
    )

    connection = sqlite3.connect(files)
    try:
        connection.execute(
            "CREATE TABLE files ("
            "id INTEGER PRIMARY KEY, file_type TEXT NOT NULL, modified_time TEXT)"
        )
        connection.executemany(
            "INSERT INTO files(id,file_type) VALUES (?,?)",
            [(1, "image"), (2, "image"), (3, "video")],
        )
        connection.commit()
    finally:
        connection.close()

    tags = {
        "wd": [(1, "wd_keep"), (2, "wd_low"), (3, "wd_dangling")],
        "ram": [(1, "ram_keep"), (2, "ram_low"), (3, "ram_dangling")],
        "scene": [
            (1, "scene_keep"), (2, "scene_low"), (3, "scene_dangling")
        ],
        "user": [(1, "user_keep"), (2, "user_dangling")],
    }
    associations = {
        "wd": [
            (1, 1, 750, "wd", None),
            (2, 1, 749, "wd", None),
            (3, 1, 1000, "wd", None),
            (1, 2, 749, "wd", None),
            (999, 3, 1000, "wd", None),
        ],
        "ram": [
            (1, 1, 750, "ram", None),
            (2, 1, 749, "ram", None),
            (3, 1, 1000, "ram", None),
            (1, 2, 749, "ram", None),
            (999, 3, 1000, "ram", None),
        ],
        "scene": [
            (1, 1, 900, "scene", 5),
            (2, 1, 900, "scene", 6),
            (3, 1, 900, "scene", 1),
            (1, 2, 900, "scene", 6),
            (999, 3, 900, "scene", 1),
        ],
        "user": [
            (2, 1, 0, "user", None),
            (999, 2, 0, "user", None),
        ],
    }
    for source, path in paths.items():
        connection = sqlite3.connect(path)
        try:
            connection.executemany("INSERT INTO tags(id,name) VALUES (?,?)", tags[source])
            connection.executemany(
                "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) "
                "VALUES (?,?,?,?,?)",
                associations[source],
            )
            connection.commit()
        finally:
            connection.close()

    if publish_aggregate:
        connection = sqlite3.connect(aggregate)
        try:
            create_aggregate_schema(
                connection,
                source_states={source: (0, 0) for source in paths},
            )
            for source in paths:
                connection.executemany(
                    "INSERT INTO aggregate_tags(store_source,source_tag_id,name) "
                    "VALUES (?,?,?)",
                    [(source, tag_id, name) for tag_id, name in tags[source]],
                )
                connection.executemany(
                    "INSERT INTO aggregate_file_tags("
                    "store_source,file_id,source_tag_id,row_source,confidence,rank) "
                    "VALUES (?,?,?,?,?,?)",
                    [
                        (source, file_id, tag_id, row_source, confidence, rank)
                        for file_id, tag_id, confidence, row_source, rank
                        in associations[source]
                    ],
                )
            connection.commit()
        finally:
            connection.close()
        Path(tag_aggregate_receipt_path()).write_text(
            json.dumps(build_aggregate_receipt_payload(), sort_keys=True),
            encoding="utf-8",
        )
    return paths, aggregate, files


@pytest.mark.parametrize("publish_aggregate", [False, True])
def test_policy_filters_counts_and_files_identically_across_read_paths(
    monkeypatch, tmp_path, publish_aggregate
):
    from services.tag_aggregate import (
        TagFilterPolicy,
        close_tag_aggregate_resources,
        read_tag_files_snapshot,
        read_tag_list_snapshot,
    )

    _configure_filter_profile(
        monkeypatch, tmp_path, publish_aggregate=publish_aggregate
    )
    policy = TagFilterPolicy(
        wd_min_milli=750, ram_min_milli=750, scene_top_k=5
    )

    rows, token = read_tag_list_snapshot(policy)
    assert sorted([
        (row["store_source"], row["source_tag_id"], row["file_count"])
        for row in rows
    ]) == [
        ("ram", 1, 1),
        ("scene", 1, 1),
        ("user", 1, 1),
        ("wd", 1, 1),
    ]
    assert token.used_aggregate is publish_aggregate

    expected = {"wd": [1], "ram": [1], "scene": [1], "user": [2]}
    for source, file_ids in expected.items():
        (_tag, actual), file_token = read_tag_files_snapshot(
            source, 1, policy=policy
        )
        assert actual == file_ids
        assert file_token.used_aggregate is publish_aggregate

    for source, tag_id in (("wd", 3), ("ram", 3), ("scene", 3), ("user", 2)):
        (_tag, file_ids), _token = read_tag_files_snapshot(
            source, tag_id, policy=policy
        )
        assert file_ids == []
    close_tag_aggregate_resources()


@pytest.mark.parametrize(
    ("endpoint", "kwargs", "detail"),
    [
        ("list", {"wd_min": "0.499"}, "invalid_wd_min"),
        ("list", {"wd_min": "0.7500"}, "invalid_wd_min"),
        ("files", {"wd_min": "nan"}, "invalid_wd_min"),
        ("list", {"ram_min": "1.001"}, "invalid_ram_min"),
        ("files", {"ram_min": "value"}, "invalid_ram_min"),
        ("list", {"scene_top_k": "0"}, "invalid_scene_top_k"),
        ("files", {"scene_top_k": "26"}, "invalid_scene_top_k"),
        ("files", {"scene_top_k": "1.5"}, "invalid_scene_top_k"),
    ],
)
def test_tag_endpoints_reject_invalid_policy_with_stable_422(
    endpoint, kwargs, detail
):
    import routes.tags as tag_routes

    with pytest.raises(HTTPException) as caught:
        if endpoint == "list":
            asyncio.run(tag_routes.get_all_tags(**kwargs))
        else:
            asyncio.run(tag_routes.get_tag_files("wd:1", **kwargs))
    assert caught.value.status_code == 422
    assert caught.value.detail == detail


def test_list_cache_uses_normalized_policy_values(monkeypatch):
    import routes.tags as tag_routes
    from services.tag_aggregate import TagFilterPolicy

    calls = []

    class Token:
        cache_identity = ("stable",)
        files_before = ("stable-files",)

    def snapshot(policy):
        calls.append(policy)
        return [], Token()

    monkeypatch.setattr(tag_routes, "read_tag_list_snapshot", snapshot)
    monkeypatch.setattr(tag_routes, "read_tag_view_revision", lambda: Token())
    tag_routes.invalidate_tags_cache()

    first = asyncio.run(tag_routes.get_all_tags(
        lang="en", wd_min="0.750", ram_min="0.500", scene_top_k="25"
    ))
    second = asyncio.run(tag_routes.get_all_tags(
        lang="en", wd_min="0.75", ram_min="0.5", scene_top_k="25"
    ))

    assert first.body == second.body
    assert calls == [TagFilterPolicy(750, 500, 25)]


def test_files_endpoint_uses_same_policy_and_locale_fields(monkeypatch):
    import routes.tags as tag_routes
    from services.tag_aggregate import TagFilterPolicy

    captured = []

    class Token:
        cache_identity = ("stable",)

    def snapshot(source, tag_id, *, policy, max_attempts):
        captured.append((source, tag_id, policy, max_attempts))
        return ({
            "store_source": source,
            "source_tag_id": tag_id,
            "name": "raw_name",
            "created_time": None,
        }, []), Token()

    def localized(source, name, lang):
        return {
            "display_name": f"{lang}:{name}",
            "display_name_en": name,
            "display_name_zh": "localized",
            "category_key": "general",
            "category_en": "General",
            "category_zh": "Localized",
        }

    monkeypatch.setattr(tag_routes, "read_tag_files_snapshot", snapshot)
    monkeypatch.setattr(tag_routes, "tag_view_token_is_current", lambda _token: True)
    monkeypatch.setattr(tag_routes, "localized_tag_fields", localized)

    payload = asyncio.run(tag_routes.get_tag_files(
        "wd:7", lang="en", wd_min="0.875", ram_min="0.625", scene_top_k="9"
    ))

    assert captured == [("wd", 7, TagFilterPolicy(875, 625, 9), 1)]
    assert payload["tag"] == {
        "id": "wd:7",
        "source": "wd",
        "name": "raw_name",
        "display_name": "en:raw_name",
        "display_name_en": "raw_name",
        "display_name_zh": "localized",
        "category_key": "general",
        "category_en": "General",
        "category_zh": "Localized",
        "file_count": 0,
    }
