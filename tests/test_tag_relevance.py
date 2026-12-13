# PURPOSE: Lock tag relevance ranking (avg confidence) and hidden-state in /api/tags.
# WHEN: routes/tags.py or tag_aggregate row queries change.
# MAINTAIN: Self-contained temp sqlite fixtures; no real F-library data.
# DO NOT: Touch real profile databases or the server.

import asyncio
import json
import sqlite3

import config
import routes.tags as rt
import services.tag_aggregate as ta


def _build_tag_store(tmp_path, tag_db_name="tags.db"):
    files_db = tmp_path / "files.db"
    con = sqlite3.connect(str(files_db))
    con.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, file_type TEXT)")
    con.executemany("INSERT INTO files VALUES (?,?)", [(1, "image"), (2, "image"), (3, "image")])
    con.commit()
    con.close()

    tag_db = tmp_path / tag_db_name
    con = sqlite3.connect(str(tag_db))
    con.executescript(
        """
        CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT, created_time TEXT);
        CREATE TABLE file_tags (file_id INTEGER, tag_id INTEGER, confidence INTEGER);
        """
    )
    con.execute("INSERT INTO tags VALUES (1, 'one', NULL), (2, 'two', NULL)")
    con.executemany(
        "INSERT INTO file_tags VALUES (?,?,?)",
        [(1, 1, 900), (2, 1, 700), (3, 2, 500)],
    )
    con.commit()
    con.close()
    return files_db, tag_db


def test_source_tag_rows_includes_avg_confidence(tmp_path, monkeypatch):
    files_db, tag_db = _build_tag_store(tmp_path)

    def fake_conn(db_path):
        c = sqlite3.connect(str(tag_db))
        c.execute(f"ATTACH DATABASE '{files_db.as_posix()}' AS live_files")
        return c

    monkeypatch.setattr(ta, "_read_only_connection", fake_conn)
    monkeypatch.setattr(ta, "_attach_files", lambda connection: None)
    monkeypatch.setattr(
        "services.tag_store.tag_store_path", lambda source: str(tag_db)
    )

    policy = rt._tag_filter_policy("0.75", "0.75", "5")
    rows = ta._source_tag_rows("wd", policy)
    by_id = {r["source_tag_id"]: r for r in rows}

    # wd predicate confidence>=750: tag 1 只有 file 1(900) 过线；tag 2(500) 无达标记录
    assert by_id[1]["file_count"] == 1
    assert by_id[1]["avg_conf"] == 900.0
    # LEFT JOIN：无达标记录的标签也返回（file_count=0），全部标签可见
    assert by_id[2]["file_count"] == 0
    assert by_id[2]["avg_conf"] == 0.0


def test_get_all_tags_sorted_by_relevance(monkeypatch, tmp_path):
    fake_rows = [
        {"store_source": "wd", "source_tag_id": 20, "name": "beta",
         "created_time": None, "file_count": 5, "avg_conf": 700.0},
        {"store_source": "wd", "source_tag_id": 10, "name": "alpha",
         "created_time": None, "file_count": 9, "avg_conf": 900.0},
    ]

    class FakeToken:
        cache_identity = "t1"

    def fake_snapshot(policy):
        return fake_rows, FakeToken()

    monkeypatch.setattr(rt, "read_tag_list_snapshot", fake_snapshot)
    monkeypatch.setattr(rt, "read_tag_view_revision", FakeToken)
    rt._tags_cache.clear()

    result = asyncio.run(rt.get_all_tags())
    items = json.loads(result.body)

    # 数量降序：file_count 9 的 tag 10 排在 5 的 tag 20 前（即使名称 alpha < beta）
    assert [i["id"] for i in items] == ["wd:10", "wd:20"]
    assert items[0]["file_count"] == 9


def test_hide_tag_and_hidden_endpoints(monkeypatch, tmp_path):
    from fastapi import HTTPException
    import pytest

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))

    # GET hidden 初始为空
    result = asyncio.run(rt.get_hidden_tags())
    assert result == {"wd": [], "ram": [], "scene": [], "user": []}

    # 隐藏 → 再查 hidden 含该标签
    asyncio.run(rt.hide_tag(rt.TagHideRequest(source="wd", tag_id=42, hidden=True)))
    assert asyncio.run(rt.get_hidden_tags())["wd"] == [42]

    # 恢复显示 → 移除
    asyncio.run(rt.hide_tag(rt.TagHideRequest(source="wd", tag_id=42, hidden=False)))
    assert asyncio.run(rt.get_hidden_tags())["wd"] == []

    # 无效 source 拒绝
    with pytest.raises(HTTPException):
        asyncio.run(rt.hide_tag(rt.TagHideRequest(source="xxx", tag_id=1, hidden=True)))


def test_hide_all_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))

    fake_rows = [
        {"store_source": "wd", "source_tag_id": 10, "name": "a",
         "created_time": None, "file_count": 1, "avg_conf": 900.0},
        {"store_source": "wd", "source_tag_id": 11, "name": "b",
         "created_time": None, "file_count": 1, "avg_conf": 800.0},
    ]

    def fake_snapshot(policy):
        return fake_rows, None

    monkeypatch.setattr(rt, "read_tag_list_snapshot", fake_snapshot)

    result = asyncio.run(rt.hide_all_tags(rt.TagHideAllRequest(source="wd", hidden=True)))
    assert result["count"] == 2
    assert asyncio.run(rt.get_hidden_tags())["wd"] == [10, 11]
