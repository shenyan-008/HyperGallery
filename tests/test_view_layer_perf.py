# PURPOSE: Lock the view-layer performance fixes that keep every click-switch
# endpoint in the tens-of-milliseconds range: query-only SQL changes (no index
# or table is rebuilt), index-plan hints, month-bucket semantics and the
# persistent derived view cache with stale-while-revalidate.
# WHEN: routes/gallery.py, routes/timeline.py, services/view_cache.py or
# services/tag_query.py change.
import time
from pathlib import Path

import pytest


def test_order_hint_targets_existing_indexes():
    from routes.gallery import LARGE_FOLDER_FILE_COUNT, _gallery_order_hint

    # 全局按文件名排序：优化器会误选 is_excluded 索引再整表排序（实测 2.4s）
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="filename"
    ) == "ix_files_filename"
    # 大目录按文件名排序：文件名索引按 (filename, rowid) 有序，取前 N 张很快
    assert _gallery_order_hint(
        folder="M", folder_size=LARGE_FOLDER_FILE_COUNT, sort_by="filename"
    ) == "ix_files_filename"
    # 小目录交给优化器（覆盖索引范围内临时排序行数很少）
    assert _gallery_order_hint(folder="1", folder_size=1814, sort_by="filename") == ""
    # 大目录按时间排序：(modified_time, relative_path) 直接给出时间序
    assert _gallery_order_hint(
        folder="M", folder_size=1458484, sort_by="modified_time"
    ) == "idx_files_mtime_rp"
    assert _gallery_order_hint(folder="1", folder_size=1814, sort_by="modified_time") == ""
    # 有选择性过滤时不做提示，避免一路扫到底
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="filename", timeline="2013-05"
    ) == ""
    # 收藏现在是显式提示（详见 test_favorite_and_extension_hints）
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="filename", favorite=1
    ) == "ix_files_is_favorite"
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="filename", person_id=7
    ) == ""
    # 大目录 + 月份过滤仍然走文件名索引（目录本身已足够大）
    assert _gallery_order_hint(
        folder="M", folder_size=1458484, sort_by="filename", timeline="2013-05"
    ) == "ix_files_filename"


def test_favorite_and_extension_hints():
    """收藏与常见扩展名两条点击路径的计划提示（F 库实测 4.3s/2.7s → 毫秒）。"""
    from routes.gallery import (
        EXTENSION_COMMON_MIN_FILES,
        _gallery_count_hint,
        _gallery_order_hint,
    )

    # 收藏视图：极小的选择性集合，必须按 is_favorite 取行
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="modified_time", favorite=1
    ) == "ix_files_is_favorite"
    # 收藏计数同样要指对索引（原写法是全表 SCAN）
    assert _gallery_count_hint(favorite=1) == "ix_files_is_favorite"
    assert _gallery_count_hint() == ""
    # 常见扩展名 + 时间排序：走 (is_excluded, modified_time, id) 按序取页
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="modified_time",
        extensions=".jpg", extension_common=True,
    ) == "idx_files_gallery_default"
    # 稀有扩展名：交给优化器（ix_files_extension + 小排序本就很快）
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="modified_time",
        extensions=".gif", extension_common=False,
    ) == ""
    # 常见扩展名 + 文件名排序：等价于近似全库，可走文件名索引
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="filename",
        extensions=".jpg", extension_common=True,
    ) == "ix_files_filename"
    # 有目录/时间线等选择性条件时不做扩展名提示
    assert _gallery_order_hint(
        folder="", folder_size=None, sort_by="modified_time", timeline="2013-05",
        extensions=".jpg", extension_common=True,
    ) == ""
    assert EXTENSION_COMMON_MIN_FILES >= 10000


def test_indexed_by_count_sql_injects_plan():
    from sqlalchemy import select

    from models.database import File
    from routes.gallery import _indexed_by_count_sql

    stmt = select(File).where(File.is_excluded == 0, File.is_favorite == 1)
    planned = _indexed_by_count_sql(stmt, "ix_files_is_favorite")
    assert planned is not None
    sql, params = planned
    assert "FROM files INDEXED BY ix_files_is_favorite" in sql
    assert "ORDER BY" not in sql.upper()
    assert len(params) == 2


def test_indexed_by_sql_injects_plan_and_tail():
    """SQLite 不认 SQLAlchemy hint：注入 FROM 之后必须生成可执行的计划语句。"""
    from sqlalchemy import select

    from models.database import File
    from routes.gallery import _gallery_order_hint, _indexed_by_sql

    hint = _gallery_order_hint(folder="", folder_size=None, sort_by="filename")
    stmt = select(File).where(File.is_excluded == 0).order_by(
        File.filename.asc(), File.id.asc()
    )
    planned = _indexed_by_sql(
        stmt, hint, "files.filename ASC, files.id ASC", limit=200, offset=400
    )
    assert planned is not None
    sql, params = planned
    assert "FROM files INDEXED BY ix_files_filename" in sql
    assert "ORDER BY files.filename ASC, files.id ASC" in sql
    assert sql.endswith("LIMIT ? OFFSET ?")
    assert params[-2:] == (200, 400)
    # 展开型 IN 参数（扩展名筛选）会被展开成多个问号，仍然可以注入计划
    expanding = select(File).where(File.extension.in_([".jpg", ".png"]))
    planned_ext = _indexed_by_sql(
        expanding, "idx_files_gallery_default",
        "files.modified_time DESC, files.id DESC", limit=200, offset=0,
    )
    assert planned_ext is not None
    exp_sql, exp_params = planned_ext
    assert "FROM files INDEXED BY idx_files_gallery_default" in exp_sql
    assert "POSTCOMPILE" not in exp_sql
    assert ".jpg" in exp_params and ".png" in exp_params
    # 超长 IN 列表放弃注入，避免生成超长 SQL
    huge = select(File).where(File.extension.in_([".e%d" % i for i in range(1000)]))
    assert _indexed_by_sql(huge, hint, "files.filename ASC", limit=1, offset=0) is None


@pytest.mark.parametrize(
    "path", ["routes/gallery.py", "routes/search.py", "routes/favorites.py"]
)
def test_count_queries_drop_order_by_in_source(path):
    """COUNT 子查询必须去掉 ORDER BY（否则 SQLite 会先物化整表排序再计数）。"""
    text = (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
    assert "order_by(None).subquery()" in text
    assert "select(func.count()).select_from(stmt.subquery())" not in text


def test_month_buckets_match_strftime_semantics():
    from routes.timeline import _month_buckets

    rows = [("2013-05", 3), ("2026-01", 2), ("2030-01", 5), ("garbage", 7), (None, 1), ("", 2)]
    # 目录视图：越界年份与不可解析时间戳都按旧语义丢弃（旧 WHERE 会过滤掉）
    normalized, null_count = _month_buckets(rows, current_year=2026)
    assert normalized == [("2013", "05", 3), ("2026", "01", 2)]
    assert null_count == 0
    # 标签/收藏视图：不可解析 → 未知桶（旧 GROUP BY 会把 NULL 归到一起）
    normalized2, null_count2 = _month_buckets(rows)
    assert ("2013", "05", 3) in normalized2
    assert ("2030", "01", 5) in normalized2
    assert null_count2 == 10


def test_view_cache_round_trip_and_stale_while_revalidate(tmp_path, monkeypatch):
    import config
    from services import view_cache

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "unit")
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "unit_files.db"))
    # 每次运行都用全新的缓存文件，避免历史条目影响 entries 断言
    monkeypatch.setenv("AISMART_VIEW_CACHE_DIR", str(tmp_path))
    view_cache.reset_for_tests()
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"value": calls["n"]}

    first, state = view_cache.get_or_compute("k", "gen1", compute, ttl=600)
    assert first == {"value": 1} and state == "computed"
    second, state = view_cache.get_or_compute("k", "gen1", compute, ttl=600)
    assert second == {"value": 1} and state == "fresh" and calls["n"] == 1
    # 数据代次变化 → 立即返回旧值并在后台刷新（请求不等磁盘）
    third, state = view_cache.get_or_compute("k", "gen2", compute, ttl=600)
    assert third == {"value": 1} and state == "stale"
    deadline = time.time() + 10
    refreshed, state = third, "stale"
    while time.time() < deadline:
        refreshed, state = view_cache.get_or_compute("k", "gen2", compute, ttl=600)
        if state == "fresh":
            break
        time.sleep(0.05)
    assert calls["n"] == 2
    assert refreshed == {"value": 2} and state == "fresh"
    assert view_cache.stats()["entries"] == 1


def test_view_cache_degrades_when_unwritable(tmp_path, monkeypatch):
    """缓存不可用时必须退化成普通 miss，绝不把请求打挂。"""
    import config
    from services import view_cache

    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    # 父路径是文件 → 建不了缓存目录 → 必须安全退化（不抛异常）
    monkeypatch.setenv("AISMART_VIEW_CACHE_DIR", str(blocked / "cache"))
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "unit_files.db"))
    view_cache.reset_for_tests()

    assert view_cache.load("k") is None
    view_cache.store("k", "gen", {"a": 1})
    value, state = view_cache.get_or_compute("k", "gen", lambda: {"ok": True}, ttl=1)
    assert value == {"ok": True} and state == "computed"
    assert view_cache.stats()["available"] is False


def test_tag_month_buckets_normalize_index_rows(tmp_path, monkeypatch):
    import config
    from routes.tags import _tag_filter_policy
    from services import tag_directory_index, tag_query

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "unit")
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "unit_files.db"))
    monkeypatch.setattr(
        tag_directory_index,
        "read_tag_months",
        lambda spec: ([("2013-05", 5), ("unknown", 2), ("invalid", 1)], "rev"),
    )
    policy = _tag_filter_policy("0.75", "0.75", "5")
    spec = tag_query.build_tag_query_spec("wd:1", policy)
    rows = tag_query._index_tag_months(spec)
    assert ("2013", "05", 5) in rows
    assert rows.count((None, None, 2)) == 1
    assert rows.count((None, None, 1)) == 1


def test_tag_months_falls_back_to_live_query(tmp_path, monkeypatch):
    import config
    from routes.tags import _tag_filter_policy
    from services import tag_directory_index, tag_query

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "unit")
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "unit_files.db"))
    monkeypatch.setattr(tag_directory_index, "read_tag_months", lambda spec: None)
    monkeypatch.setattr(
        tag_query,
        "query_tag_timeline",
        lambda spec: ([("2013", "05", 9)], "token"),
    )
    policy = _tag_filter_policy("0.75", "0.75", "5")
    spec = tag_query.build_tag_query_spec("wd:545", policy)
    assert tag_query.query_tag_timeline_rows(spec) == [("2013", "05", 9)]


def test_scan_generation_degrades_to_physical_revision(tmp_path, monkeypatch):
    import config
    from services import view_cache

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "unit")
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "unit_files.db"))
    view_cache.reset_for_tests()
    # 没有 ledger 的临时库：退化为物理代次，绝不抛异常
    token = view_cache.scan_generation()
    assert token.startswith("scan:") or token.startswith("files:")


def test_logical_tag_generation_combines_scan_and_sources(monkeypatch, tmp_path):
    import config
    from services import tag_query, tag_store, view_cache

    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "unit_files.db"))
    monkeypatch.setattr(tag_store, "read_all_tag_store_generations", lambda: (1, 2, 3, 4))
    monkeypatch.setattr(view_cache, "scan_generation", lambda: "scan:unit:7")
    assert tag_query._logical_tag_generation() == "scan:unit:7|1-2-3-4"


def test_live_extensions_and_stats_read_files_db(tmp_path, monkeypatch):
    import datetime

    from sqlalchemy import create_engine, insert
    from sqlalchemy.orm import Session

    import config
    from models.database import File, FilesBase
    from routes.gallery import _extensions_live, _gallery_stats_live

    db_path = tmp_path / "files.db"
    engine = create_engine(f"sqlite:///{db_path}")
    FilesBase.metadata.create_all(engine, tables=[File.__table__])

    def row(name, extension, file_type):
        return {
            "absolute_path": f"C:\\src\\{name}",
            "relative_path": name,
            "filename": name,
            "extension": extension,
            "size": 1,
            "width": 10,
            "height": 10,
            "resolution": 100,
            "created_time": datetime.datetime(2024, 1, 1),
            "modified_time": datetime.datetime(2024, 1, 1),
            "file_type": file_type,
            "is_excluded": 0,
        }

    with Session(engine) as session:
        session.execute(insert(File.__table__), [
            row("a.jpg", ".jpg", "image"),
            row("b.jpg", ".jpg", "image"),
            row("c.mp4", ".mp4", "video"),
        ])
        session.commit()

    monkeypatch.setattr(config, "DATABASE_PATH", str(db_path))
    stats = _gallery_stats_live("")
    assert stats["total"] == 3
    assert stats["by_type"] == {"image": 2, "video": 1}
    extensions = _extensions_live("")
    assert extensions["image"][".jpg"] == 2
    assert extensions["video"][".mp4"] == 1