# PURPOSE: Lock the bounded, hierarchical tag-directory query and API contract.
# WHEN: Tag directory aggregation, filtering, caching, or sidebar tree routing changes.
# MAINTAIN: Use only isolated temporary SQLite stores; never read or write database/f.
# DO NOT: Materialize a complete tag file-id list or start a Gallery service.

import asyncio
import os
import sqlite3
from pathlib import Path

import pytest
from fastapi import HTTPException


SOURCES = ("wd", "ram", "scene", "user")


def _connect(path: Path):
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE tag_store_meta (id INTEGER PRIMARY KEY, generation INTEGER NOT NULL)"
    )
    connection.execute("INSERT INTO tag_store_meta VALUES (1, 0)")
    connection.execute(
        "CREATE TABLE file_tags ("
        "file_id INTEGER NOT NULL, tag_id INTEGER NOT NULL, confidence INTEGER NOT NULL, "
        "rank INTEGER, source TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE INDEX ix_file_tags_tag_conf "
        "ON file_tags(tag_id, file_id, confidence, rank)"
    )
    return connection


@pytest.fixture()
def tag_tree_env(tmp_path, monkeypatch):
    import config
    import services.tag_query as tag_query
    from services.tag_aggregate import close_tag_aggregate_resources

    files_path = tmp_path / "files.db"
    files = sqlite3.connect(files_path)
    files.execute(
        "CREATE TABLE files ("
        "id INTEGER PRIMARY KEY, relative_path TEXT NOT NULL, is_excluded INTEGER NOT NULL, "
        "file_type TEXT NOT NULL, extension TEXT NOT NULL, modified_time TEXT)"
    )
    sep = os.sep
    rows = [
        (1, sep.join(("A", "one", "a.jpg")), 0, "image", ".jpg", "2024-01-10 00:00:00"),
        (2, sep.join(("A", "one", "b.png")), 0, "image", ".png", "2024-02-10 00:00:00"),
        (3, sep.join(("A", "two", "c.jpg")), 0, "image", ".jpg", None),
        (4, sep.join(("AB", "wrong", "d.jpg")), 0, "image", ".jpg", "2024-01-10 00:00:00"),
        (5, sep.join(("M", "deep", "leaf", "e.jpg")), 0, "image", ".jpg", "2024-01-10 00:00:00"),
        (6, sep.join(("A", "one", "excluded.jpg")), 1, "image", ".jpg", "2024-01-10 00:00:00"),
        (7, sep.join(("A", "one", "low.jpg")), 0, "image", ".jpg", "2024-01-10 00:00:00"),
        (8, sep.join(("A", "video", "clip.mp4")), 0, "video", ".mp4", "2024-01-10 00:00:00"),
        (9, sep.join(("M", "other", "f.jpg")), 0, "image", ".jpg", "2024-03-10 00:00:00"),
    ]
    files.executemany("INSERT INTO files VALUES (?,?,?,?,?,?)", rows)
    files.commit()
    files.close()

    stores = tmp_path / "tag_stores"
    stores.mkdir()
    paths = {}
    connections = {}
    for source in SOURCES:
        path = stores / f"tags_{source}.db"
        paths[source] = path
        connections[source] = _connect(path)

    # WD tag 1: rows 1-5 and 8-9 qualify at the default threshold; row 7 is below it.
    connections["wd"].executemany(
        "INSERT INTO file_tags VALUES (?,?,?,?,?)",
        [(file_id, 1, 900, None, "wd") for file_id in (1, 2, 3, 4, 5, 8, 9)]
        + [(7, 1, 700, None, "wd")],
    )
    # User tag 1 deliberately has two source rows for file 1; the result must count it once.
    connections["user"].executemany(
        "INSERT INTO file_tags VALUES (?,?,?,?,?)",
        [(1, 1, 0, None, "user"), (1, 1, 0, None, "llm"), (2, 1, 0, None, "user")],
    )
    for connection in connections.values():
        connection.commit()
        connection.close()

    monkeypatch.setattr(config, "DATABASE_PROFILE", "tag-directory-test", raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(files_path), raising=False)
    monkeypatch.setattr(config, "TAGS_AGGREGATE_DB_PATH", str(tmp_path / "missing-all.db"), raising=False)
    for source, path in paths.items():
        monkeypatch.setattr(config, f"TAGS_{source.upper()}_DB_PATH", str(path), raising=False)
    tag_query.invalidate_tag_query_cache()
    close_tag_aggregate_resources()
    yield config, tag_query, files_path, paths
    tag_query.invalidate_tag_query_cache()
    close_tag_aggregate_resources()


def _spec(tag_query, key="wd:1", **kwargs):
    from services.tag_aggregate import TagFilterPolicy

    return tag_query.build_tag_query_spec(key, TagFilterPolicy(), **kwargs)


def test_root_and_nested_children_are_complete_and_boundary_safe(tag_tree_env):
    _config, tag_query, _files_path, _paths = tag_tree_env
    root, _token = tag_query.query_tag_directory_children(_spec(tag_query))
    assert root == [("A", 4, True), ("M", 2, True), ("AB", 1, True)]

    children, _token = tag_query.query_tag_directory_children(
        _spec(tag_query), parent_path="A"
    )
    assert children == [("one", 2, False), ("two", 1, False), ("video", 1, False)]

    leaf, _token = tag_query.query_tag_directory_children(
        _spec(tag_query), parent_path=os.path.join("A", "two")
    )
    assert leaf == []


def test_filters_and_user_distinct_semantics_are_shared(tag_tree_env):
    _config, tag_query, _files_path, _paths = tag_tree_env
    filtered = _spec(tag_query, file_type="image", extensions=".jpg", timeline="2024-01")
    rows, _token = tag_query.query_tag_directory_children(filtered)
    assert rows == [("A", 1, True), ("AB", 1, True), ("M", 1, True)]

    user_rows, _token = tag_query.query_tag_directory_children(
        _spec(tag_query, key="user:1")
    )
    assert user_rows == [("A", 2, True)]


def test_tag_page_and_total_apply_directory_boundary(tag_tree_env):
    _config, tag_query, _files_path, _paths = tag_tree_env
    spec = _spec(tag_query, folder="A")
    page, _token = tag_query.query_tag_page(
        spec, page=1, per_page=20, cursor=None
    )
    total, _token = tag_query.query_tag_total(spec)
    assert page["ids"] == [1, 2, 3, 8]
    assert total == 4

    sibling = _spec(tag_query, folder="AB")
    sibling_page, _token = tag_query.query_tag_page(
        sibling, page=1, per_page=20, cursor=None
    )
    assert sibling_page["ids"] == [4]


def test_async_directory_result_is_single_flight_and_cached(tag_tree_env, monkeypatch):
    _config, tag_query, _files_path, _paths = tag_tree_env
    original = tag_query.query_tag_directory_children
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(tag_query, "query_tag_directory_children", counted)
    spec = _spec(tag_query)

    async def run():
        return await asyncio.gather(
            tag_query.get_tag_directory_children(spec),
            tag_query.get_tag_directory_children(spec),
        )

    results = asyncio.run(run())
    assert len(calls) == 1
    assert results[0][0] == results[1][0]
    assert results[0][2] is False
    cached, _token, was_cached = asyncio.run(
        tag_query.get_tag_directory_children(spec)
    )
    assert cached == results[0][0]
    assert was_cached is True


def test_tag_file_tree_route_returns_normal_tree_node_shape(tag_tree_env, monkeypatch):
    _config, _tag_query, _files_path, _paths = tag_tree_env
    import routes.file_tree as file_tree

    monkeypatch.setattr(file_tree, "SOURCE_DIR", str(Path("C:/synthetic-source")))
    nodes = asyncio.run(file_tree.get_tag_file_tree(
        tag="wd:1",
        path="",
        timeline="",
        file_type="",
        extensions="",
        wd_min="0.75",
        ram_min="0.75",
        scene_top_k="5",
    ))
    assert [node["id"] for node in nodes] == ["A", "M", "AB"]
    assert nodes[0]["text"] == "A (4)"
    assert nodes[1]["text"] == "M (2)"
    assert nodes[0]["children"] is True
    assert nodes[0]["data"] == {"name": "A", "path": "A", "file_count": 4}
    assert nodes[0]["a_attr"]["title"] == "A"


def test_tag_file_tree_rejects_parent_traversal(tag_tree_env, monkeypatch):
    _config, _tag_query, _files_path, _paths = tag_tree_env
    import routes.file_tree as file_tree

    monkeypatch.setattr(file_tree, "SOURCE_DIR", str(Path("C:/synthetic-source")))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(file_tree.get_tag_file_tree(
            tag="wd:1",
            path="..\\outside",
            timeline="",
            file_type="",
            extensions="",
            wd_min="0.75",
            ram_min="0.75",
            scene_top_k="5",
        ))
    assert exc_info.value.status_code == 403


def test_template_bumps_only_the_changed_first_paint_assets():
    html = (Path(__file__).resolve().parents[1] / "templates" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "/static/js/app.js?v=44" in html
    assert "/static/js/sidebar.js?v=25" in html
    assert "/static/css/sidebar.css?v=6" in html
    assert "/static/js/timeline.js?v=8" in html
    assert "/static/js/filter.js?v=8" in html
    assert "/static/css/filter.css?v=5" in html
    assert 'id="filter-clear"' not in html
    assert 'id="filter-ext-apply"' not in html
    assert 'id="filter-ext-tags"' not in html
    assert "/static/js/search.js?v=7" in html
    assert "/static/js/faces.js?v=13" in html
