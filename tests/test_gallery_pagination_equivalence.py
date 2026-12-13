# PURPOSE: Lock task 6 — pagination set consistency across per_page values
# (200/500/1000 must paginate the identical ordered sequence; 1000-page1 must be a
# prefix of 200-page1; folder totals must equal filtered COUNT), plus the
# rebuild_folder_table is_excluded=0 fix (folders.file_count used to be inflated
# by excluded files -> empty last pages -> "missing images" perception).
# WHEN: routes/gallery.py get_gallery pagination/ordering/total or
# models/database.py rebuild_folder_table changes.
# MAINTAIN: Synthetic DB only (tmp_path); call the real route function with all
# params explicit (Query defaults must never leak in as truthy objects).
import asyncio
import datetime
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

N_DIRS = ["", "A", "A\\B", "A\\B\\C", "D", "D\\E"]
N_PER_DIR = 1750  # 6 目录 × 1750 = 10500 行（含同名/排除文件）
PER_PAGES = [200, 500, 1000]


def _make_rows():
    rows = []
    n = 0
    for d in N_DIRS:
        for k in range(N_PER_DIR):
            n += 1
            same_name = (k == 0)  # 每目录 1 个 same.jpg → 同名文件跨目录（6 个）
            filename = "same.jpg" if same_name else f"img_{n:05d}.jpg"
            rel = f"{d}\\{filename}" if d else filename
            rows.append({
                "absolute_path": f"C:\\src\\{rel}",
                "relative_path": rel,
                "filename": filename,
                "extension": ".jpg",
                "size": (n * 997) % 5_000_000,
                "width": 100 + (n % 4000),
                "height": 100 + (n % 3000),
                "resolution": (100 + (n % 4000)) * (100 + (n % 3000)),
                "created_time": datetime.datetime(2020 + n % 6, n % 12 + 1, n % 28 + 1),
                "modified_time": datetime.datetime(2020 + (n * 3) % 6, (n * 5) % 12 + 1, (n * 7) % 28 + 1),
                "file_type": "image",
                "is_excluded": 1 if n % 33 == 0 else 0,  # ~3% 排除文件
            })
    return rows


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from models.database import File, Folder, FilesBase

    db_path = tmp_path / "files.db"
    async_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")

    async def setup():
        async with async_engine.begin() as conn:
            await conn.run_sync(lambda sc: FilesBase.metadata.create_all(
                sc, tables=[File.__table__, Folder.__table__]))
            await conn.execute(File.__table__.insert(), _make_rows())

    asyncio.run(setup())

    factory = async_sessionmaker(async_engine, expire_on_commit=False)

    @asynccontextmanager
    async def fake_get_db():
        async with factory() as session:
            yield session

    import routes.gallery as gallery_mod
    import models.database as db_mod

    monkeypatch.setattr(gallery_mod, "get_db", fake_get_db)

    async def fake_enrich(files):
        return files

    monkeypatch.setattr(gallery_mod, "enrich_gallery_files_with_colors", fake_enrich)

    sync_engine = create_engine(f"sqlite:///{db_path}")
    monkeypatch.setattr(db_mod, "get_engine", lambda: sync_engine)

    yield gallery_mod, db_mod

    asyncio.run(async_engine.dispose())
    sync_engine.dispose()


def _fetch(gallery_mod, **kw):
    params = dict(
        folder="", tag="", person_id=None, favorite=0, page=1,
        per_page=200, sort_by="filename", sort_order="asc",
        timeline="", cursor=None, defer_total=False,
        file_type="", extensions="",
        wd_min="0.75", ram_min="0.75", scene_top_k="5",
    )
    params.update(kw)
    gallery_mod.invalidate_gallery_cache()  # 模块级缓存跨用例存活，必须清
    return asyncio.run(gallery_mod.get_gallery(**params))


def _all_pages(gallery_mod, folder, per_page):
    ids, page, total = [], 1, None
    while True:
        r = _fetch(gallery_mod, folder=folder, per_page=per_page, page=page)
        total = r["total"]
        ids.extend(f["id"] for f in r["files"])
        if page >= r["total_pages"]:
            break
        page += 1
    return ids, total


def test_pagination_sets_identical_across_per_page(env):
    gallery_mod, _ = env
    baseline = None
    for pp in PER_PAGES:
        ids, total = _all_pages(gallery_mod, "", pp)
        assert total == len(ids), f"per_page={pp}: total({total}) != 实际行数({len(ids)})，存在空页/丢行"
        if baseline is None:
            baseline = (pp, ids)
        else:
            assert ids == baseline[1], (
                f"per_page={pp} 与 {baseline[0]} 的全量 id 序列不一致——分页错乱")


def test_1000_page1_is_prefix_of_200_page1(env):
    """用户原话的包含关系：1000 张/页第 1 页以 200 张/页第 1 页为前缀。"""
    gallery_mod, _ = env
    p200 = [f["id"] for f in _fetch(gallery_mod, per_page=200, page=1)["files"]]
    p1000 = [f["id"] for f in _fetch(gallery_mod, per_page=1000, page=1)["files"]]
    assert p1000[:200] == p200


def test_desc_order_also_consistent(env):
    gallery_mod, _ = env
    asc_first = _fetch(gallery_mod, per_page=200, page=1)["files"][0]["id"]
    d200 = [f["id"] for f in _fetch(gallery_mod, per_page=200, page=1, sort_order="desc")["files"]]
    d1000 = [f["id"] for f in _fetch(gallery_mod, per_page=1000, page=1, sort_order="desc")["files"]]
    assert d1000[:200] == d200
    assert asc_first != d200[0]  # asc/desc 语义确实生效（防排序参数被忽略的假等价）


def test_same_name_files_across_dirs_not_lost(env):
    """同名文件（不同目录）在三档分页下都恰好出现一次。"""
    gallery_mod, db_mod = env
    from models.database import File
    with db_mod.get_engine().connect() as conn:
        expected = conn.execute(
            File.__table__.select().where(File.__table__.c.filename == "same.jpg")
        ).fetchall()
    non_excluded = {r.id for r in expected if r.is_excluded == 0}
    assert len(non_excluded) >= 5  # 数据集自检：同名跨目录样本足够
    all_ids = {r.id for r in expected}
    for pp in PER_PAGES:
        ids, _ = _all_pages(gallery_mod, "", pp)
        got = [i for i in ids if i in all_ids]
        assert len(got) == len(non_excluded), f"per_page={pp} 同名文件丢失/重复"


def test_rebuild_folder_table_filters_excluded(env):
    """核心修复：folders.file_count 必须与查询同口径（is_excluded=0）。

    修复前 rebuild 统计全部文件 → folder 视图 total 虚高 → 末页空页。
    """
    gallery_mod, db_mod = env
    from models.database import File, Folder

    db_mod.rebuild_folder_table()  # 使用 monkeypatch 的 get_engine（临时库）

    with db_mod.get_engine().connect() as conn:
        folders = {r.path: r.file_count for r in conn.execute(Folder.__table__.select())}
    assert folders, "folders 表为空"

    for d in N_DIRS:
        if not d:
            continue
        prefix = d + "\\"
        with db_mod.get_engine().connect() as conn:
            actual = conn.execute(
                File.__table__.select().where(
                    File.__table__.c.relative_path.startswith(prefix),
                    File.__table__.c.is_excluded == 0,
                )
            ).fetchall()
        assert folders[d] == len(actual), (
            f"folders['{d}']={folders[d]} != 过滤 COUNT={len(actual)}（is_excluded 口径不一致）")


def test_folder_view_total_matches_pages(env):
    """folder 视图：total == 预计算 == 分页实际行数；三档等价。"""
    gallery_mod, db_mod = env
    db_mod.rebuild_folder_table()
    baseline = None
    for pp in PER_PAGES:
        ids, total = _all_pages(gallery_mod, "A\\B", pp)
        assert total == len(ids), f"folder=A\\B per_page={pp}: total != 行数"
        if baseline is None:
            baseline = ids
        else:
            assert ids == baseline, f"folder=A\\B per_page={pp} 序列不一致"


# ──────── 标签视图：total 与页内容必须同口径（修复前 total 不含 files 侧过滤） ────────

TAG_KEY = "wd:7"


@pytest.fixture()
def tag_env(tmp_path, monkeypatch):
    from models.database import File, Folder, FilesBase

    db_path = tmp_path / "files.db"
    tag_db = tmp_path / "f_tags_wd.db"
    async_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")

    rows = _make_rows()

    async def setup():
        async with async_engine.begin() as conn:
            await conn.run_sync(lambda sc: FilesBase.metadata.create_all(
                sc, tables=[File.__table__, Folder.__table__]))
            await conn.execute(File.__table__.insert(), rows)

    asyncio.run(setup())

    # tag store：file_tags(file_id, tag_id, confidence[毫厘])；id 按插入序 = 下标+1
    import sqlite3
    tcon = sqlite3.connect(tag_db)
    tcon.execute(
        "CREATE TABLE file_tags (file_id INTEGER NOT NULL, tag_id INTEGER NOT NULL, "
        "confidence INTEGER NOT NULL)")
    tcon.execute("CREATE TABLE tag_store_meta (id INTEGER PRIMARY KEY, generation INTEGER NOT NULL)")
    tcon.execute("INSERT INTO tag_store_meta VALUES (1, 0)")
    tag_rows = []
    for idx, r in enumerate(rows):
        fid = idx + 1
        if fid % 2 != 0:
            continue
        conf = 100 if fid % 7 == 0 else 900  # 1/7 低置信度被 wd>=750 策略过滤
        tag_rows.append((fid, 7, conf))
    tcon.executemany("INSERT INTO file_tags VALUES (?,?,?)", tag_rows)
    tcon.commit()
    tcon.close()

    factory = async_sessionmaker(async_engine, expire_on_commit=False)

    @asynccontextmanager
    async def fake_get_db():
        async with factory() as session:
            yield session

    import routes.gallery as gallery_mod
    import models.database as db_mod
    import config as config_mod
    import services.tag_store as tag_store_mod

    monkeypatch.setattr(gallery_mod, "get_db", fake_get_db)

    async def fake_enrich(files):
        return files

    monkeypatch.setattr(gallery_mod, "enrich_gallery_files_with_colors", fake_enrich)
    # _attach_files 读 config.DATABASE_PATH；tag_store_path 决定 tag 库位置
    monkeypatch.setattr(config_mod, "DATABASE_PATH", str(db_path))
    monkeypatch.setattr(
        config_mod, "TAGS_AGGREGATE_DB_PATH", str(tmp_path / "missing_aggregate.db")
    )
    monkeypatch.setattr(tag_store_mod, "tag_store_path", lambda source: str(tag_db))

    yield gallery_mod, rows

    asyncio.run(async_engine.dispose())


def _tag_pages(gallery_mod, per_page, **kw):
    ids, page, total = [], 1, None
    while True:
        r = _fetch(gallery_mod, tag=TAG_KEY, per_page=per_page, page=page, **kw)
        total = r["total"]
        ids.extend(f["id"] for f in r["files"])
        if page >= r["total_pages"] or not r["files"]:
            break
        page += 1
    return ids, total


def _tag_total(gallery_mod, **kw):
    params = {
        "tag": TAG_KEY, "folder": "", "per_page": 200,
        "timeline": "", "file_type": "", "extensions": "",
        "wd_min": "0.75", "ram_min": "0.75", "scene_top_k": "5",
    }
    params.update(kw)
    gallery_mod.invalidate_gallery_cache()
    return asyncio.run(gallery_mod.get_gallery_tag_total(**params))


def test_tag_view_equivalence_no_filter(tag_env):
    gallery_mod, rows = tag_env
    expected = sorted(
        i + 1 for i, r in enumerate(rows)
        if (i + 1) % 2 == 0 and (i + 1) % 7 != 0 and r["is_excluded"] == 0
    )
    assert len(expected) > 500  # 数据集自检
    baseline = None
    for pp in (200, 500, 1000):
        ids, total = _tag_pages(gallery_mod, pp)
        assert total == len(ids) == len(expected), (
            f"per_page={pp}: total={total} 行数={len(ids)} 期望={len(expected)}（口径不一致）")
        assert ids == expected
        if baseline is None:
            baseline = ids
        else:
            assert ids == baseline


def test_tag_view_total_consistent_with_timeline_filter(tag_env):
    """带时间线过滤：修复前 total 是无过滤全量 → 页短/末页空；修复后 total==过滤行数。"""
    gallery_mod, rows = tag_env
    # 两个月份各自使用半开区间，合并后覆盖 2020-01 与 2020-02。
    expected = sorted(
        i + 1 for i, r in enumerate(rows)
        if (i + 1) % 2 == 0 and (i + 1) % 7 != 0 and r["is_excluded"] == 0
        and r["modified_time"].year == 2020 and r["modified_time"].month <= 2
    )
    assert 0 < len(expected) < sum(1 for r in rows if r["is_excluded"] == 0)  # 过滤确实生效
    timeline = "2020-01,2020-02"
    for pp in (200, 1000):
        ids, total = _tag_pages(gallery_mod, pp, timeline=timeline)
        assert total == len(ids) == len(expected), (
            f"timeline+per_page={pp}: total={total} 行数={len(ids)} 期望={len(expected)}")
        assert ids == expected


def test_tag_view_combines_folder_filter_with_pagination(tag_env):
    """标签目录点击后，gallery 页和精确 total 必须同时保留目录范围。"""
    gallery_mod, rows = tag_env
    for folder in ("A", r"A\B"):
        prefix = folder + "\\"
        expected = sorted(
            i + 1 for i, row in enumerate(rows)
            if (i + 1) % 2 == 0
            and (i + 1) % 7 != 0
            and row["is_excluded"] == 0
            and row["relative_path"].startswith(prefix)
        )
        ids, total = _tag_pages(gallery_mod, 200, folder=folder)
        exact = _tag_total(gallery_mod, folder=folder)
        assert ids == expected
        assert total == exact["total"] == len(expected)
