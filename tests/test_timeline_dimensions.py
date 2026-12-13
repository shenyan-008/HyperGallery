# PURPOSE: Lock the four timeline dimensions (folder/tag/person/favorite) against regressions.
# WHEN: routes/timeline.py aggregation logic changes (SQL rewrite, new dimension, refactor).
# MAINTAIN: Self-contained temp sqlite fixtures; deterministic samples; no real F-library data.
# DO NOT: Touch real profile databases, require the F library, or start the server.

import asyncio
import sqlite3
from contextlib import asynccontextmanager

import config
import routes.timeline as tl
from models import database


def _build_files_db(path):
    """最小 files 表（仅查询涉及的列）+ 确定性样本数据。

    样本（id | 路径 | modified_time | is_favorite）:
      1  M\\MetArt.com\\2024\\a.jpg  2024-06-01  favorite
      2  M\\MetArt.com\\2024\\b.jpg  2024-06-02
      3  M\\MetArt.com\\2025\\c.jpg  2025-01-15
      4  M\\Other\\d.jpg             2023-03-03
      5  N\\Dir\\e.jpg               NULL        favorite
      6  N\\Dir\\f.jpg               2022-07-07  favorite
    """
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        CREATE TABLE files (
            id INTEGER PRIMARY KEY,
            relative_path TEXT NOT NULL,
            modified_time TEXT,
            is_favorite INTEGER NOT NULL DEFAULT 0,
            is_excluded INTEGER NOT NULL DEFAULT 0,
            file_type TEXT NOT NULL DEFAULT 'image',
            extension TEXT NOT NULL DEFAULT '.jpg'
        );
        """
    )
    con.executemany(
        "INSERT INTO files (id, relative_path, modified_time, is_favorite, is_excluded) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (1, r"M\MetArt.com\2024\a.jpg", "2024-06-01 10:00:00", 1, 0),
            (2, r"M\MetArt.com\2024\b.jpg", "2024-06-02 10:00:00", 0, 0),
            (3, r"M\MetArt.com\2025\c.jpg", "2025-01-15 10:00:00", 0, 0),
            (4, r"M\Other\d.jpg", "2023-03-03 10:00:00", 0, 0),
            (5, r"N\Dir\e.jpg", None, 1, 0),
            (6, r"N\Dir\f.jpg", "2022-07-07 10:00:00", 1, 1),
        ],
    )
    con.commit()
    con.close()


def _as_timeline_map(result):
    """{year: {month: count}}，便于断言（跳过 unknown 年）。"""
    return {
        item["year"]: {m["month"]: m["count"] for m in item["months"]}
        for item in result["timeline"]
        if item["year"] != 0
    }


def _null_count(result):
    for item in result["timeline"]:
        if item["year"] == 0:
            return item["months"][0]["count"]
    return 0


def test_timeline_folder_dimension(tmp_path, monkeypatch):
    """目录时间线走只读连接 + substr 分组（覆盖索引），因此以 DATABASE_PATH 为准。"""
    path = tmp_path / "files.db"
    _build_files_db(path)
    monkeypatch.setattr(config, "DATABASE_PATH", str(path))
    # 派生视图缓存也必须留在临时目录里，避免污染真实 profile 的缓存文件
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "unittest")

    async def run():
        return await tl._timeline_for_folder(r"M\MetArt.com")

    result = asyncio.run(run())
    # 目录范围 = M\MetArt.com\ 前缀（含尾部反斜杠）：1,2,3；M\Other 与 N\Dir 排除
    assert _as_timeline_map(result) == {2024: {6: 2}, 2025: {1: 1}}
    assert _null_count(result) == 0


def test_timeline_favorite_dimension(tmp_path, monkeypatch):
    path = tmp_path / "files.db"
    _build_files_db(path)
    monkeypatch.setattr(config, "DATABASE_PATH", str(path))
    # 派生视图缓存留在临时目录：不同数据库之间绝不共享条目
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "unittest")

    result = asyncio.run(tl._timeline_for_favorite())
    # favorite=1 且 is_excluded=0 → 1(2024-06), 5(NULL)；6(is_excluded=1) 必须排除
    assert _as_timeline_map(result) == {2024: {6: 1}}
    assert _null_count(result) == 1


def test_timeline_person_dimension(tmp_path, monkeypatch):
    path = tmp_path / "files.db"
    _build_files_db(path)
    monkeypatch.setattr(config, "DATABASE_PATH", str(path))
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "unittest")

    class _FakeResult:
        def all(self):
            return [(1,), (2,), (4,)]  # 人物文件：a.jpg, b.jpg, d.jpg

    class _FakeSession:
        async def execute(self, stmt):
            return _FakeResult()

    @asynccontextmanager
    async def fake_faces_db():
        yield _FakeSession()

    monkeypatch.setattr(database, "get_faces_db", fake_faces_db)

    result = asyncio.run(tl._timeline_for_person(1))
    # file_ids 1,2,4 → 2024-06×2（a/b），2023-03×1（d）
    assert _as_timeline_map(result) == {2024: {6: 2}, 2023: {3: 1}}
    assert _null_count(result) == 0


def test_timeline_tag_dimension(tmp_path, monkeypatch):
    files_path = tmp_path / "files.db"
    _build_files_db(files_path)
    tag_path = tmp_path / "tags.db"
    con = sqlite3.connect(str(tag_path))
    con.executescript(
        """
        CREATE TABLE file_tags (
            file_id INTEGER NOT NULL,
            tag_id INTEGER NOT NULL,
            confidence INTEGER NOT NULL
        );
        CREATE TABLE tag_store_meta (
            id INTEGER PRIMARY KEY,
            generation INTEGER NOT NULL
        );
        INSERT INTO tag_store_meta VALUES (1, 0);
        """
    )
    con.executemany(
        "INSERT INTO file_tags (file_id, tag_id, confidence) VALUES (?, ?, ?)",
        [
            (1, 1, 900), (2, 1, 800), (3, 1, 700),
            (4, 1, 900), (5, 1, 900), (6, 1, 900),
        ],
    )
    con.commit()
    con.close()

    seen_folders = []

    async def fake_timeline_rows(spec):
        assert spec.source == "wd"
        assert spec.policy.wd_min_milli == 750
        seen_folders.append(spec.folder)
        return [
            ("2024", "06", 2),
            ("2023", "03", 1),
            (None, None, 1),
        ], object(), False

    monkeypatch.setattr(tl, "get_tag_timeline_rows", fake_timeline_rows)

    result = asyncio.run(tl._timeline_for_tag("wd:1"))
    # wd 阈值 confidence >= 750 → file 1,2,4（3 的 700 排除）
    assert _as_timeline_map(result) == {2024: {6: 2}, 2023: {3: 1}}
    assert _null_count(result) == 1

    folder_result = asyncio.run(
        tl._timeline_for_tag("wd:1", folder=r"M\MetArt.com")
    )
    assert _as_timeline_map(folder_result) == {2024: {6: 2}, 2023: {3: 1}}
    assert _null_count(folder_result) == 1
    assert seen_folders == ["", r"M\MetArt.com"]
