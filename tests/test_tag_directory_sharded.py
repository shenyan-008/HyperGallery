from __future__ import annotations

import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import pytest


def _seed_isolated_profile(tmp_path: Path, monkeypatch):
    import config
    from services import file_directory_ledger, tag_directory_index as tdi, tag_store

    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True)
    files_db = db_dir / "sharded_test_files.db"
    tag_stores_dir = db_dir / "sharded_test_tag_stores"
    tag_stores_dir.mkdir(parents=True)
    idx_dir = db_dir / "sharded_test_tag_directory_index"

    monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "sharded_test")
    monkeypatch.setattr(config, "CURRENT_PROFILE", "sharded_test")
    monkeypatch.setattr(config, "DATABASE_PATH", str(files_db))
    monkeypatch.setenv("AISMART_TAG_DIRECTORY_INDEX_DIR", str(idx_dir))
    store_map = {
        src: str(tag_stores_dir / f"sharded_test_tags_{src}.db")
        for src in tag_store.TAG_STORE_SOURCES
    }
    monkeypatch.setattr(config, "TAG_STORE_PATHS", store_map, raising=False)
    monkeypatch.setattr(tag_store, "tag_store_path", lambda s: store_map[s])

    # Create files.db
    fconn = sqlite3.connect(str(files_db))
    fconn.executescript(
        """
        CREATE TABLE files (
            id INTEGER PRIMARY KEY,
            relative_path TEXT NOT NULL,
            file_type TEXT NOT NULL,
            extension TEXT NOT NULL,
            modified_time TEXT,
            is_excluded INTEGER DEFAULT 0
        );
        INSERT INTO files VALUES (1, 'A\\sub1\\img1.jpg', 'image', '.jpg', '2026-01-10 12:00:00', 0);
        INSERT INTO files VALUES (2, 'A\\sub2\\img2.png', 'image', '.png', '2026-02-15 12:00:00', 0);
        INSERT INTO files VALUES (3, 'B\\img3.jpg', 'image', '.jpg', '2026-01-20 12:00:00', 0);
        INSERT INTO files VALUES (4, 'B\\excluded.jpg', 'image', '.jpg', '2026-01-25 12:00:00', 1);
        """
    )
    fconn.commit()
    fconn.close()
    file_directory_ledger.ensure_schema_path(str(files_db))

    # Create wd, ram, scene, user tag stores
    for src in tag_store.TAG_STORE_SOURCES:
        sp = tag_store.tag_store_path(src)
        sconn = sqlite3.connect(sp)
        sconn.executescript(
            """
            CREATE TABLE tag_store_meta (id INTEGER PRIMARY KEY, generation INTEGER);
            INSERT INTO tag_store_meta VALUES (1, 1);
            CREATE TABLE tag_store_changes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                generation INTEGER,
                part_index INTEGER,
                part_count INTEGER,
                kind TEXT,
                payload_json TEXT
            );
            CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE file_tags (
                file_id INTEGER,
                tag_id INTEGER,
                confidence INTEGER,
                rank INTEGER,
                source TEXT
            );
            CREATE INDEX ix_file_tags_tag_conf ON file_tags(tag_id, file_id, confidence, rank);
            """
        )
        if src == "wd":
            sconn.executescript(
                """
                INSERT INTO tags VALUES (1, 'solo'), (2, '1girl'), (3, 'outdoors');
                INSERT INTO file_tags VALUES (1, 1, 900, NULL, 'wd');
                INSERT INTO file_tags VALUES (2, 1, 820, NULL, 'wd');
                INSERT INTO file_tags VALUES (3, 1, 760, NULL, 'wd');
                INSERT INTO file_tags VALUES (4, 1, 950, NULL, 'wd');
                INSERT INTO file_tags VALUES (1, 2, 600, NULL, 'wd');
                INSERT INTO file_tags VALUES (2, 3, 850, NULL, 'wd');
                """
            )
        elif src == "ram":
            sconn.executescript(
                """
                INSERT INTO tags VALUES (10, 'sky'), (11, 'tree');
                INSERT INTO file_tags VALUES (1, 10, 880, NULL, 'ram');
                INSERT INTO file_tags VALUES (3, 10, 810, NULL, 'ram');
                INSERT INTO file_tags VALUES (2, 11, 910, NULL, 'ram');
                """
            )
        elif src == "scene":
            sconn.executescript(
                """
                INSERT INTO tags VALUES (5, 'park');
                INSERT INTO file_tags VALUES (1, 5, 700, 1, 'scene');
                INSERT INTO file_tags VALUES (2, 5, 400, 6, 'scene');
                INSERT INTO file_tags VALUES (3, 5, 650, 2, 'scene');
                """
            )
        sconn.commit()
        sconn.close()

    return idx_dir


def test_v3_sharded_matches_v2_bit_for_bit_across_all_read_apis(tmp_path, monkeypatch):
    from services import tag_directory_index as tdi
    from services.tag_directory_sharded import build_sharded_full_index

    _seed_isolated_profile(tmp_path, monkeypatch)

    # 1. Build v2 single-file baseline
    v2_res = tdi.build_full_index(run_id="v2base", force=True)
    assert v2_res["status"] == "ready"

    specs = [
        SimpleNamespace(source="wd", tag_id=1, policy=SimpleNamespace(wd_min_milli=750, ram_min_milli=750, scene_top_k=5), folder="", file_type="", extensions=(), timeline=""),
        SimpleNamespace(source="wd", tag_id=1, policy=SimpleNamespace(wd_min_milli=750, ram_min_milli=750, scene_top_k=5), folder="A", file_type="image", extensions=(".jpg",), timeline=""),
        SimpleNamespace(source="wd", tag_id=2, policy=SimpleNamespace(wd_min_milli=500, ram_min_milli=750, scene_top_k=5), folder="", file_type="", extensions=(), timeline=""),
        SimpleNamespace(source="ram", tag_id=10, policy=SimpleNamespace(wd_min_milli=750, ram_min_milli=750, scene_top_k=5), folder="", file_type="", extensions=(), timeline=""),
        SimpleNamespace(source="scene", tag_id=5, policy=SimpleNamespace(wd_min_milli=750, ram_min_milli=750, scene_top_k=5), folder="", file_type="", extensions=(), timeline=""),
    ]

    v2_outputs = []
    for sp in specs:
        v2_outputs.append((
            tdi.read_children(sp, parent_path="")[0],
            tdi.read_tag_total(sp),
            tdi.read_tag_page(sp, page=1, per_page=10)[0]["ids"],
            tdi.read_tag_months(sp)[0],
        ))

    # 2. Build v3 sharded (2 shards per source, parallel workers=2) and publish
    v3_res = build_sharded_full_index(run_id="v3run", override_shards=2, workers=2, publish_pointer=True)
    assert v3_res["status"] == "ready"
    assert v3_res["schema_version"] == 3

    snap = tdi._snapshot(require_current=True)
    assert snap is not None
    assert snap.schema_version == 3
    assert snap.shard_map == {"wd": 2, "ram": 2, "scene": 2, "user": 2}

    # 3. Verify bit-for-bit identical outputs across all 4 read APIs
    for idx, sp in enumerate(specs):
        got = (
            tdi.read_children(sp, parent_path="")[0],
            tdi.read_tag_total(sp),
            tdi.read_tag_page(sp, page=1, per_page=10)[0]["ids"],
            tdi.read_tag_months(sp)[0],
        )
        assert got == v2_outputs[idx], f"Mismatch on spec #{idx}: v3={got} vs v2={v2_outputs[idx]}"


def test_v3_sharded_isolated_output_does_not_touch_live_pointer(tmp_path, monkeypatch):
    from services import tag_directory_index as tdi
    from services.tag_directory_sharded import build_sharded_full_index

    _seed_isolated_profile(tmp_path, monkeypatch)
    tdi.build_full_index(run_id="livev2", force=True)
    before_ptr = tdi._pointer()

    iso_root = tmp_path / "bench_iso"
    res = build_sharded_full_index(
        run_id="benchv3",
        override_shards=2,
        workers=1,
        output_root=iso_root,
        publish_pointer=False,
    )
    assert res["status"] == "ready"
    assert Path(res["database"]).is_dir()
    assert (Path(res["database"]) / "manifest.json").is_file()
    # Live v2 pointer is completely untouched!
    assert tdi._pointer() == before_ptr


def test_v3_sharded_incremental_update_updates_members_nodes_and_tag_months(tmp_path, monkeypatch):
    import config
    from services import tag_directory_index as tdi, tag_store
    from services.tag_directory_sharded import build_sharded_full_index

    _seed_isolated_profile(tmp_path, monkeypatch)

    # 1. Build and publish v3 sharded index
    res = build_sharded_full_index(run_id="incv3", override_shards=2, workers=1, publish_pointer=True)
    assert res["status"] == "ready"

    spec_wd1 = SimpleNamespace(
        source="wd", tag_id=1,
        policy=SimpleNamespace(wd_min_milli=750, ram_min_milli=750, scene_top_k=5),
        folder="", file_type="", extensions=(), timeline="",
    )
    assert tdi.read_tag_total(spec_wd1) == 3

    # 2. Add a brand new file #5 in new folder C/newdir and tag it with wd:1 (2026-03)
    fconn = sqlite3.connect(config.DATABASE_PATH)
    fconn.execute(
        "INSERT INTO files VALUES (5, 'C\\newdir\\img5.jpg', 'image', '.jpg', '2026-03-11 10:00:00', 0)"
    )
    fconn.commit()
    fconn.close()

    wd_conn = sqlite3.connect(tag_store.tag_store_path("wd"))
    wd_conn.execute("INSERT INTO file_tags VALUES (5, 1, 910, NULL, 'wd')")
    wd_conn.execute("UPDATE tag_store_meta SET generation = generation + 1 WHERE id = 1")
    wd_conn.execute(
        "INSERT INTO tag_store_changes(generation, part_index, part_count, kind, payload_json) "
        "VALUES (2, 0, 1, 'replace_files', '{\"source\": \"wd\", \"file_ids\": [5]}')"
    )
    wd_conn.commit()
    wd_conn.close()

    # 3. Run incremental update_index() -> must incrementally update v3 shard without full rebuild
    upd = tdi.update_index(sources=("wd",), file_ids={5})
    assert upd["status"] == "updated", f"unexpected upd: {upd}"
    assert upd["schema_version"] == 3
    assert upd["touched_shards"] >= 1

    # 4. Verify total, months, children, and page all reflect file #5 immediately
    assert tdi.read_tag_total(spec_wd1) == 4
    months, _ = tdi.read_tag_months(spec_wd1)
    assert dict(months).get("2026-03") == 1
    children, _ = tdi.read_children(spec_wd1, parent_path="")
    assert ("C", 1, True) in children
    page, _ = tdi.read_tag_page(spec_wd1, page=1, per_page=10)
    assert 5 in page["ids"]


def test_auto_sharded_threshold_and_resume_detection(tmp_path, monkeypatch):
    from services import tag_directory_index as tdi

    fake_src = tmp_path / "f_tags_ram.db"
    fake_src.write_bytes(b"x" * 2048)
    monkeypatch.setattr(tdi, "_source_paths", lambda: {"ram": fake_src})
    monkeypatch.setattr(tdi, "index_root", lambda: tmp_path)
    monkeypatch.delenv("AISMART_TAG_INDEX_SHARDED", raising=False)

    # Below threshold -> v2 single file
    monkeypatch.setenv("AISMART_TAG_INDEX_SHARDED_MIN_BYTES", "10000")
    assert tdi._should_use_sharded_full_build() is False

    # Above threshold -> auto v3 sharded parallel
    monkeypatch.setenv("AISMART_TAG_INDEX_SHARDED_MIN_BYTES", "1024")
    assert tdi._should_use_sharded_full_build() is True

    # Resume detects existing v3 pending directory even if below size threshold
    monkeypatch.setenv("AISMART_TAG_INDEX_SHARDED_MIN_BYTES", "1000000")
    (tmp_path / "pending-run42").mkdir()
    assert tdi._should_use_sharded_full_build(run_id="run42", resume=True) is True

