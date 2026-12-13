# PURPOSE: Verify in-place tag statistics and the catalog-first read contract.
# WHEN: Tag statistics storage, CLI, or tag routes change.
# MAINTAIN: Synthetic SQLite only; never touch database/f.
# DO NOT: Start a service or invoke the production F database.

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest


SOURCES = ("wd", "ram", "scene", "user")


def _make_files(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE files (id INTEGER PRIMARY KEY, file_type TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO files(id,file_type) VALUES (?,?)",
            [(1, "image"), (2, "image"), (3, "video"), (4, "image")],
        )


def _make_stores(paths: dict[str, Path]) -> None:
    from models.database import initialize_tag_store

    tags = {
        "wd": [(1, "wd_keep"), (2, "wd_zero"), (3, "wd_video"), (4, "wd_dangling")],
        "ram": [(1, "ram_keep"), (2, "ram_zero"), (3, "ram_video"), (4, "ram_dangling")],
        "scene": [(1, "scene_top"), (2, "scene_zero"), (3, "scene_video"), (4, "scene_dangling")],
        "user": [(1, "manual"), (2, "user_video"), (3, "user_dangling")],
    }
    rows = {
        "wd": [
            (1, 1, 900, "wd", None), (2, 1, 700, "wd", None),
            (2, 2, 700, "wd", None), (3, 3, 950, "wd", None),
            (999, 4, 980, "wd", None),
        ],
        "ram": [
            (1, 1, 750, "ram", None), (2, 1, 800, "ram", None),
            (2, 2, 600, "ram", None), (3, 3, 950, "ram", None),
            (999, 4, 980, "ram", None),
        ],
        "scene": [
            (1, 1, 900, "scene", 1), (2, 1, 800, "scene", 6),
            (1, 2, 700, "scene", 7), (3, 3, 950, "scene", 1),
            (999, 4, 980, "scene", 1),
        ],
        "user": [
            (1, 1, 1000, "user", None), (1, 1, 800, "llm", None),
            (2, 1, 800, "user", None), (3, 2, 1000, "user", None),
            (999, 3, 1000, "llm", None),
        ],
    }
    generations = {"wd": 7, "ram": 8, "scene": 9, "user": 10}
    for source, path in paths.items():
        initialize_tag_store(source, str(path))
        with sqlite3.connect(path) as connection:
            connection.executemany("INSERT INTO tags(id,name) VALUES (?,?)", tags[source])
            connection.executemany(
                "INSERT INTO file_tags(file_id,tag_id,confidence,source,rank) VALUES (?,?,?,?,?)",
                rows[source],
            )
            connection.execute(
                "UPDATE tag_store_meta SET generation=? WHERE id=1",
                (generations[source],),
            )


@pytest.fixture()
def tag_stats_profile(tmp_path, monkeypatch):
    import config
    from services.tag_aggregate import close_tag_aggregate_resources

    database_dir = tmp_path / "database"
    stores_dir = database_dir / "tag_stores"
    stores_dir.mkdir(parents=True)
    files_path = database_dir / "files.db"
    paths = {source: stores_dir / f"tags_{source}.db" for source in SOURCES}
    _make_files(files_path)
    _make_stores(paths)

    monkeypatch.setattr(config, "DATABASE_PROFILE", "f", raising=False)
    monkeypatch.setenv("AISMART_TAG_STATS_PROFILES", "f")
    monkeypatch.setattr(config, "DATABASE_DIR", str(database_dir), raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(files_path), raising=False)
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores_dir), raising=False)
    monkeypatch.setattr(
        config, "TAGS_AGGREGATE_DB_PATH", str(stores_dir / "tags_all.db"), raising=False
    )
    for source, path in paths.items():
        monkeypatch.setattr(config, f"TAGS_{source.upper()}_DB_PATH", str(path), raising=False)
    close_tag_aggregate_resources()

    import services.tag_stats as tag_stats
    tag_stats.invalidate()
    yield {"tag_stats": tag_stats, "files": files_path, "stores": paths, "root": tmp_path}
    tag_stats.invalidate()
    close_tag_aggregate_resources()


def _policy(*, wd=750, ram=750, scene=5):
    from services.tag_aggregate import TagFilterPolicy

    return TagFilterPolicy(wd_min_milli=wd, ram_min_milli=ram, scene_top_k=scene)


def _items(payload):
    return {str(item["id"]): item for item in payload.get("items", [])}


def test_build_writes_existing_stores_without_touching_source_relations(tag_stats_profile):
    tag_stats = tag_stats_profile["tag_stats"]
    before = {}
    for source, path in tag_stats_profile["stores"].items():
        with sqlite3.connect(path) as connection:
            before[source] = (
                connection.execute("SELECT COUNT(*) FROM tags").fetchone()[0],
                connection.execute("SELECT COUNT(*) FROM file_tags").fetchone()[0],
                connection.execute("SELECT generation FROM tag_store_meta WHERE id=1").fetchone()[0],
            )

    result = tag_stats.build_tag_stats()
    assert result["published"] is True
    for source, path in tag_stats_profile["stores"].items():
        with sqlite3.connect(path) as connection:
            assert {row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )} >= {"tag_stats", "tag_stats_build", "tag_stats_meta"}
            after = (
                connection.execute("SELECT COUNT(*) FROM tags").fetchone()[0],
                connection.execute("SELECT COUNT(*) FROM file_tags").fetchone()[0],
                connection.execute("SELECT generation FROM tag_store_meta WHERE id=1").fetchone()[0],
            )
        assert after == before[source]
    assert not list(tag_stats_profile["root"].rglob("f_tag_stats"))


def test_stats_match_current_filter_semantics_and_boundaries(tag_stats_profile):
    tag_stats = tag_stats_profile["tag_stats"]
    assert tag_stats.build_tag_stats()["published"] is True

    default = _items(tag_stats.read_stats(_policy()))
    assert default["wd:1"]["file_count"] == 1
    assert default["wd:1"]["avg_conf"] == pytest.approx(900.0)
    assert default["wd:2"]["file_count"] == 0
    assert default["wd:3"]["file_count"] == 0
    assert default["ram:1"]["file_count"] == 2
    assert default["ram:1"]["avg_conf"] == pytest.approx(775.0)
    assert default["scene:1"]["file_count"] == 1
    assert default["scene:1"]["avg_conf"] == pytest.approx(900.0)
    assert default["user:1"]["file_count"] == 2
    assert default["user:1"]["avg_conf"] == pytest.approx(866.6666667, rel=1e-6)

    boundary = _items(tag_stats.read_stats(_policy(wd=1000, ram=1000, scene=25)))
    assert boundary["wd:1"]["file_count"] == 0
    assert boundary["ram:1"]["file_count"] == 0
    assert boundary["scene:1"]["file_count"] == 2
    assert boundary["scene:1"]["avg_conf"] == pytest.approx(850.0)


def test_build_is_idempotent_and_web_read_does_not_scan_relations(tag_stats_profile, monkeypatch):
    tag_stats = tag_stats_profile["tag_stats"]
    first = tag_stats.build_tag_stats()
    second = tag_stats.build_tag_stats()
    assert first["published"] is True
    assert second["published"] is True
    assert all(value.get("skipped") is True for value in second["sources"].values())

    statements = []
    real_connect = sqlite3.connect

    def traced(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", traced)
    payload = tag_stats.read_stats(_policy())
    assert payload["state"] == "ready"
    sql = "\n".join(statements).lower()
    assert "file_tags" not in sql
    assert "attach database" not in sql


def test_stale_generation_keeps_last_good_values(tag_stats_profile):
    tag_stats = tag_stats_profile["tag_stats"]
    tag_stats.build_tag_stats()
    path = tag_stats_profile["stores"]["wd"]
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE tag_store_meta SET generation=generation+1 WHERE id=1")
    payload = tag_stats.read_stats(_policy())
    assert payload["state"] == "stale"
    assert _items(payload)["wd:1"]["file_count"] == 1


def test_status_never_schedules_or_builds(tag_stats_profile, monkeypatch):
    tag_stats = tag_stats_profile["tag_stats"]
    called = []
    monkeypatch.setattr(tag_stats, "build_tag_stats", lambda *a, **k: called.append(1))
    status = tag_stats.read_stats_status(_policy(), schedule_build=True)
    assert status["state"] == "missing"
    assert called == []


def test_catalog_route_is_metadata_only(tag_stats_profile, monkeypatch):
    import routes.tags as tag_routes

    endpoint = next(route.endpoint for route in tag_routes.tags_router.routes
                    if route.path == "/api/tags/catalog")
    calls = []
    monkeypatch.setattr(
        tag_stats_profile["tag_stats"], "build_tag_stats",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    response = asyncio.run(endpoint(lang="zh"))
    payload = json.loads(response.body)
    assert payload["items"]
    assert calls == []


def test_http_stats_read_never_calls_legacy_build_request(tag_stats_profile, monkeypatch):
    import routes.tags as tag_routes

    tag_stats = tag_stats_profile["tag_stats"]
    monkeypatch.setattr(
        tag_stats, "request_build",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("HTTP must not request a background build")
        ),
    )
    endpoint = next(route.endpoint for route in tag_routes.tags_router.routes
                    if route.path == "/api/tags/stats")
    response = asyncio.run(endpoint(wd_min="0.75", ram_min="0.75", scene_top_k="5"))
    assert response.status_code == 200


def test_generation_change_never_publishes_a_partial_rebuild(tag_stats_profile, monkeypatch):
    import services.tag_stats_inplace as inplace

    tag_stats = tag_stats_profile["tag_stats"]
    assert tag_stats.build_tag_stats()["published"] is True
    before = _items(tag_stats.read_stats(_policy()))["wd:1"]
    real_identity = inplace._source_identity
    calls = {"count": 0}

    def changing_identity(source):
        calls["count"] += 1
        value = real_identity(source)
        if source == "wd" and calls["count"] >= 2:
            return value[0] + 1, value[1]
        return value

    monkeypatch.setattr(inplace, "_source_identity", changing_identity)
    result = tag_stats.build_tag_stats(source="wd", force=True)
    assert result["published"] is False
    after = _items(tag_stats.read_stats(_policy()))["wd:1"]
    assert after == before


def test_catalog_cache_reuses_raw_rows_and_bulk_localization(tag_stats_profile, monkeypatch):
    import services.tag_stats_inplace as inplace

    calls = {"raw": 0, "localized": 0}
    real_raw = inplace._read_catalog_raw
    real_localize = inplace._localize_catalog_rows

    def traced_raw():
        calls["raw"] += 1
        return real_raw()

    def traced_localize(rows, lang):
        calls["localized"] += 1
        return real_localize(rows, lang)

    monkeypatch.setattr(inplace, "_read_catalog_raw", traced_raw)
    monkeypatch.setattr(inplace, "_localize_catalog_rows", traced_localize)
    first = tag_stats_profile["tag_stats"].read_catalog("zh")
    second = tag_stats_profile["tag_stats"].read_catalog("zh")
    assert first == second
    assert calls == {"raw": 1, "localized": 1}


def test_catalog_cache_invalidates_when_generation_changes(tag_stats_profile, monkeypatch):
    import services.tag_stats_inplace as inplace

    calls = []
    real_raw = inplace._read_catalog_raw

    def traced_raw():
        calls.append(1)
        return real_raw()

    monkeypatch.setattr(inplace, "_read_catalog_raw", traced_raw)
    tag_stats = tag_stats_profile["tag_stats"]
    first = tag_stats.read_catalog("zh")
    with sqlite3.connect(tag_stats_profile["stores"]["wd"]) as connection:
        connection.execute(
            "UPDATE tag_store_meta SET generation=generation+1 WHERE id=1"
        )
    second = tag_stats.read_catalog("zh")
    assert first[1] != second[1]
    assert len(calls) == 2


def test_bulk_localization_matches_single_item_contract(tag_stats_profile):
    import services.tag_stats_inplace as inplace
    from services.tag_localization import localized_tag_fields

    rows = [
        {"source": "wd", "source_tag_id": 1, "name": "wd_keep", "created_time": None},
        {"source": "user", "source_tag_id": 1, "name": "manual", "created_time": None},
    ]
    bulk = inplace._localize_catalog_rows(rows, "zh")
    assert bulk[0]["display_name"] == localized_tag_fields("wd", "wd_keep", "zh")["display_name"]
    assert bulk[0]["category_key"] == localized_tag_fields("wd", "wd_keep", "zh")["category_key"]
    assert bulk[1]["display_name"] == localized_tag_fields("user", "manual", "zh")["display_name"]
    assert bulk[1]["category_key"] == localized_tag_fields("user", "manual", "zh")["category_key"]


def test_stats_cache_reuses_complete_payload(tag_stats_profile, monkeypatch):
    import services.tag_stats_inplace as inplace

    tag_stats = tag_stats_profile["tag_stats"]
    assert tag_stats.build_tag_stats()["published"] is True
    calls = []
    real_builder = inplace._stats_payload_from_states

    def traced_builder(*args, **kwargs):
        calls.append(1)
        return real_builder(*args, **kwargs)

    monkeypatch.setattr(inplace, "_stats_payload_from_states", traced_builder)
    first = tag_stats.read_stats(_policy())
    second = tag_stats.read_stats(_policy())
    assert first == second
    assert len(calls) == 1


def test_stats_cache_invalidates_when_stats_revision_changes(tag_stats_profile):
    tag_stats = tag_stats_profile["tag_stats"]
    assert tag_stats.build_tag_stats()["published"] is True
    first = tag_stats.read_stats(_policy())
    with sqlite3.connect(tag_stats_profile["stores"]["wd"]) as connection:
        connection.execute(
            "UPDATE tag_stats_meta SET stats_revision=? WHERE id=1",
            ("manual-revision",),
        )
    second = tag_stats.read_stats(_policy())
    assert first["state"] == second["state"] == "ready"
    assert first["stats_revision"] != second["stats_revision"]


def test_catalog_generation_race_retries_before_caching(tag_stats_profile, monkeypatch):
    import services.tag_stats_inplace as inplace

    tag_stats = tag_stats_profile["tag_stats"]
    real_raw = inplace._read_catalog_raw
    calls = {"count": 0}

    def mutating_raw():
        rows = real_raw()
        calls["count"] += 1
        if calls["count"] == 1:
            with sqlite3.connect(tag_stats_profile["stores"]["wd"]) as connection:
                connection.execute(
                    "UPDATE tag_store_meta SET generation=generation+1 WHERE id=1"
                )
        return rows

    monkeypatch.setattr(inplace, "_read_catalog_raw", mutating_raw)
    rows, revision = tag_stats.read_catalog("zh")
    assert rows
    assert revision
    assert calls["count"] == 2


def test_catalog_route_does_not_read_stats_status(tag_stats_profile, monkeypatch):
    import routes.tags as tag_routes

    tag_stats = tag_stats_profile["tag_stats"]
    monkeypatch.setattr(
        tag_stats, "stats_summary",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("catalog must not read stats status")
        ),
    )
    endpoint = next(route.endpoint for route in tag_routes.tags_router.routes
                    if route.path == "/api/tags/catalog")
    response = asyncio.run(endpoint(lang="zh"))
    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["stats"] is None
