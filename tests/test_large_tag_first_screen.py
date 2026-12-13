# PURPOSE: Lock the million-tag first-paint contract without reading a real library.
# WHEN: Tag gallery pagination/count/cache/fence/executor behavior changes.
# MAINTAIN: Keep all databases synthetic and assert exact filter/pagination semantics.
# DO NOT: Start services, open a browser, or touch database/f.

import asyncio
import datetime
import sqlite3
import time
from contextlib import asynccontextmanager

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


ROW_COUNT = 2400


@pytest.fixture()
def large_tag_env(tmp_path, monkeypatch):
    import config
    import routes.gallery as gallery
    import services.tag_query as tag_query
    from models.database import File, FilesBase
    from services.tag_aggregate import close_tag_aggregate_resources

    files_path = tmp_path / "files.db"
    async_engine = create_async_engine(f"sqlite+aiosqlite:///{files_path}")
    rows = []
    for file_id in range(1, ROW_COUNT + 1):
        modified = None if file_id % 19 == 0 else datetime.datetime(
            2024, file_id % 3 + 1, file_id % 27 + 1, 12, 0, 0
        )
        extension = ".png" if file_id % 3 == 0 else ".jpg"
        file_type = "video" if file_id % 10 == 0 else "image"
        rows.append({
            "id": file_id,
            "absolute_path": f"C:\\synthetic\\{file_id}{extension}",
            "relative_path": f"synthetic\\{file_id}{extension}",
            "filename": f"{file_id}{extension}",
            "extension": extension,
            "size": file_id,
            "width": 100,
            "height": 100,
            "resolution": 10000,
            "modified_time": modified,
            "file_type": file_type,
            "is_excluded": 1 if file_id % 17 == 0 else 0,
        })

    async def setup_files():
        async with async_engine.begin() as connection:
            await connection.run_sync(
                lambda sync: FilesBase.metadata.create_all(sync, tables=[File.__table__])
            )
            await connection.execute(File.__table__.insert(), rows)

    asyncio.run(setup_files())
    stores = tmp_path / "tag_stores"
    stores.mkdir()
    paths = {}
    for source in ("wd", "ram", "scene", "user"):
        path = stores / f"tags_{source}.db"
        paths[source] = path
        connection = sqlite3.connect(path)
        connection.executescript(
            "CREATE TABLE tag_store_meta (id INTEGER PRIMARY KEY,generation INTEGER NOT NULL);"
            "INSERT INTO tag_store_meta VALUES (1,0);"
            "CREATE TABLE file_tags ("
            "file_id INTEGER NOT NULL,tag_id INTEGER NOT NULL,"
            "confidence INTEGER NOT NULL,rank INTEGER,source TEXT NOT NULL);"
            "CREATE INDEX ix_file_tags_tag_conf "
            "ON file_tags(tag_id,file_id,confidence,rank);"
        )
        associations = []
        for file_id in range(1, ROW_COUNT + 1):
            confidence = 700 if file_id % 7 == 0 else 900
            rank = file_id % 7 + 1 if source == "scene" else None
            associations.append((file_id, 1, confidence, rank, source))
        associations.append(associations[0])  # DISTINCT must suppress duplicate relations.
        connection.executemany("INSERT INTO file_tags VALUES (?,?,?,?,?)", associations)
        connection.commit()
        connection.close()

    factory = async_sessionmaker(async_engine, expire_on_commit=False)

    @asynccontextmanager
    async def fake_get_db():
        async with factory() as session:
            yield session

    async def fake_enrich(files):
        return files

    monkeypatch.setattr(config, "DATABASE_PROFILE", "large-tag-test", raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(files_path), raising=False)
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(stores), raising=False)
    monkeypatch.setattr(
        config, "TAGS_AGGREGATE_DB_PATH", str(stores / "missing_aggregate.db"), raising=False
    )
    for source, path in paths.items():
        monkeypatch.setattr(
            config, f"TAGS_{source.upper()}_DB_PATH", str(path), raising=False
        )
    monkeypatch.setattr(gallery, "get_db", fake_get_db)
    monkeypatch.setattr(gallery, "enrich_gallery_files_with_colors", fake_enrich)
    close_tag_aggregate_resources()
    gallery.invalidate_gallery_cache()

    yield gallery, tag_query, paths, rows

    gallery.invalidate_gallery_cache()
    close_tag_aggregate_resources()
    asyncio.run(async_engine.dispose())


def _gallery(gallery, **overrides):
    arguments = {
        "folder": "", "tag": "wd:1", "person_id": None, "favorite": 0,
        "page": 1, "per_page": 50, "sort_by": "filename", "sort_order": "asc",
        "timeline": "", "cursor": None, "defer_total": False,
        "file_type": "", "extensions": "",
        "wd_min": "0.75", "ram_min": "0.75", "scene_top_k": "5",
    }
    arguments.update(overrides)
    return asyncio.run(gallery.get_gallery(**arguments))


def _exact_total(gallery, **overrides):
    arguments = {
        "tag": "wd:1", "per_page": 50, "timeline": "",
        "file_type": "", "extensions": "",
        "wd_min": "0.75", "ram_min": "0.75", "scene_top_k": "5",
    }
    arguments.update(overrides)
    return asyncio.run(gallery.get_gallery_tag_total(**arguments))


def test_deferred_page_cursor_and_exact_total_share_filters(large_tag_env):
    gallery, _tag_query, _paths, rows = large_tag_env
    filters = {
        "file_type": "image",
        "extensions": ".jpg",
        "timeline": "2024-01,unknown",
    }
    expected = [
        row["id"] for row in rows
        if row["id"] % 7 != 0
        and row["is_excluded"] == 0
        and row["file_type"] == "image"
        and row["extension"] == ".jpg"
        and (row["modified_time"] is None or row["modified_time"].month == 1)
    ]

    first = _gallery(gallery, defer_total=True, **filters)
    assert first["total"] is None
    assert first["total_pages"] is None
    assert first["total_pending"] is True
    assert [item["id"] for item in first["files"]] == expected[:50]
    assert first["has_more"] is True
    assert first["next_cursor"] == expected[49]

    second_cursor = _gallery(
        gallery, page=2, cursor=first["next_cursor"], defer_total=True, **filters
    )
    second_offset = _gallery(gallery, page=2, defer_total=True, **filters)
    assert [item["id"] for item in second_cursor["files"]] == expected[50:100]
    assert [item["id"] for item in second_offset["files"]] == expected[50:100]

    exact = _exact_total(gallery, **filters)
    legacy = _gallery(gallery, defer_total=False, **filters)
    assert exact["total"] == legacy["total"] == len(expected)
    assert exact["total_pages"] == legacy["total_pages"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("wd", lambda file_id: file_id % 7 != 0),
        ("ram", lambda file_id: file_id % 7 != 0),
        ("scene", lambda file_id: file_id % 7 + 1 <= 5),
        ("user", lambda _file_id: True),
    ],
)
def test_all_source_policies_and_exclusion_are_preserved(
    large_tag_env, source, expected
):
    _gallery_mod, tag_query, _paths, rows = large_tag_env
    from services.tag_aggregate import TagFilterPolicy

    spec = tag_query.build_tag_query_spec(f"{source}:1", TagFilterPolicy())
    total, _token = tag_query.query_tag_total(spec)
    wanted = sum(
        1 for row in rows if row["is_excluded"] == 0 and expected(row["id"])
    )
    assert total == wanted


def test_total_is_single_flight_and_cached(large_tag_env, monkeypatch):
    _gallery_mod, tag_query, _paths, _rows = large_tag_env
    from services.tag_aggregate import TagFilterPolicy

    spec = tag_query.build_tag_query_spec("user:1", TagFilterPolicy(), extensions=".png")
    original = tag_query.query_tag_total
    calls = []

    def counted(query_spec):
        calls.append(query_spec.cache_key)
        time.sleep(0.05)
        return original(query_spec)

    monkeypatch.setattr(tag_query, "query_tag_total", counted)
    tag_query.invalidate_tag_query_cache()

    async def run():
        results = await asyncio.gather(*[tag_query.get_tag_total(spec) for _ in range(4)])
        cached = await tag_query.get_tag_total(spec)
        return results, cached

    results, cached = asyncio.run(run())
    assert len(calls) == 1
    assert len({result[0] for result in results}) == 1
    assert cached[2] is True


def test_tag_timeline_excludes_hidden_files_and_counts_null_once(large_tag_env):
    _gallery_mod, tag_query, _paths, rows = large_tag_env
    from services.tag_aggregate import TagFilterPolicy

    spec = tag_query.build_tag_query_spec("wd:1", TagFilterPolicy())

    async def run():
        first = await tag_query.get_tag_timeline_rows(spec)
        second = await tag_query.get_tag_timeline_rows(spec)
        return first, second

    (timeline_rows, _token, cached_first), (_rows2, _token2, cached_second) = asyncio.run(run())
    assert cached_first is False
    assert cached_second is True
    expected = [
        row for row in rows if row["is_excluded"] == 0 and row["id"] % 7 != 0
    ]
    assert sum(int(row[2]) for row in timeline_rows) == len(expected)
    assert sum(
        int(row[2]) for row in timeline_rows if row[0] is None or row[1] is None
    ) == sum(1 for row in expected if row["modified_time"] is None)


def test_heavy_sql_does_not_block_event_loop(large_tag_env, monkeypatch):
    _gallery_mod, tag_query, _paths, _rows = large_tag_env
    from services.tag_aggregate import TagFilterPolicy

    spec = tag_query.build_tag_query_spec("ram:1", TagFilterPolicy(), file_type="video")
    original = tag_query.query_tag_total

    def slow_total(query_spec):
        time.sleep(0.15)
        return original(query_spec)

    monkeypatch.setattr(tag_query, "query_tag_total", slow_total)
    tag_query.invalidate_tag_query_cache()

    async def run():
        started = time.perf_counter()
        heavy = asyncio.create_task(tag_query.get_tag_total(spec))
        await asyncio.sleep(0.02)
        tick = time.perf_counter() - started
        await heavy
        return tick

    assert asyncio.run(run()) < 0.10


def test_generation_change_invalidates_page_cache(large_tag_env, monkeypatch):
    _gallery_mod, tag_query, paths, _rows = large_tag_env
    from services.tag_aggregate import TagFilterPolicy

    spec = tag_query.build_tag_query_spec("wd:1", TagFilterPolicy())
    original = tag_query.query_tag_page
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(tag_query, "query_tag_page", counted)
    tag_query.invalidate_tag_query_cache()

    async def first_two():
        await tag_query.get_tag_page(spec, page=1, per_page=50, cursor=None)
        await tag_query.get_tag_page(spec, page=1, per_page=50, cursor=None)

    asyncio.run(first_two())
    assert len(calls) == 1
    connection = sqlite3.connect(paths["wd"])
    connection.execute("UPDATE tag_store_meta SET generation=generation+1 WHERE id=1")
    connection.commit()
    connection.close()
    asyncio.run(tag_query.get_tag_page(spec, page=1, per_page=50, cursor=None))
    assert len(calls) == 2

    import config
    connection = sqlite3.connect(config.DATABASE_PATH)
    connection.execute("UPDATE files SET size=size+1 WHERE id=1")
    connection.commit()
    connection.close()
    asyncio.run(tag_query.get_tag_page(spec, page=1, per_page=50, cursor=None))
    assert len(calls) == 3
