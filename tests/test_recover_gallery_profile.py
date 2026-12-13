# PURPOSE: Prove compatible Gallery profile artifacts can be restored into a new isolated copy.
# WHEN: Recovery tooling or main Docker profile packaging changes.
# MAINTAIN: Use synthetic SQLite only and verify source profiles remain unchanged.
# DO NOT: Read media, touch repository databases, or permit destination overwrite.
import sqlite3

import pytest


def _db(path, statements):
    with sqlite3.connect(path) as connection:
        for statement, rows in statements:
            connection.execute(statement)
            if rows:
                columns = len(rows[0])
                connection.executemany(
                    f"INSERT INTO {statement.split()[2]} VALUES ({','.join('?' * columns)})",
                    rows,
                )


def _profile(root, *, profile="test", faces=(), wd=(), ram=()):
    root.mkdir()
    _db(root / f"{profile}_files.db", [(
        "CREATE TABLE files (id INTEGER PRIMARY KEY, relative_path TEXT)",
        [(1, "a.jpg"), (2, "b.jpg")],
    )])
    _db(root / f"{profile}_faces.db", [
        ("CREATE TABLE persons (id INTEGER PRIMARY KEY, face_count INTEGER)", [(1, 1)]),
        ("CREATE TABLE faces (id INTEGER PRIMARY KEY, file_id INTEGER, person_id INTEGER)", faces),
        ("CREATE TABLE face_scans (file_id INTEGER PRIMARY KEY, face_count INTEGER)", [(1, 1), (2, 0)]),
    ])
    stores = root / f"{profile}_tag_stores"
    stores.mkdir()
    source_rows = {"scene": [(1, 1, 1, 900, "scene")], "wd": list(wd), "ram": list(ram), "user": []}
    for source, rows in source_rows.items():
        _db(stores / f"{profile}_tags_{source}.db", [
            ("CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT UNIQUE, created_time TEXT)",
             [(1, "scene", None), (2, "wd", None), (3, "ram", None)]),
            ("CREATE TABLE file_tags (id INTEGER PRIMARY KEY, file_id INTEGER, tag_id INTEGER, confidence INTEGER, source TEXT, UNIQUE(file_id,tag_id,source))", rows),
            ("CREATE TABLE tag_store_meta (id INTEGER PRIMARY KEY, generation INTEGER)", [(1, 0)]),
        ])
    _db(root / f"{profile}_artifact_sig.db", [(
        "CREATE TABLE artifact_sig (file_id INTEGER, dimension TEXT, signature TEXT)",
        [(1, "tags_wd", "wd"), (2, "tags_wd", "wd"),
         (1, "tags_ram", "ram"), (2, "tags_ram", "ram")],
    )])


def test_recover_profile_merges_compatible_faces_wd_and_ram_without_overwrite(tmp_path):
    from scripts.recover_gallery_profile import recover_profile

    base = tmp_path / "base"
    face = tmp_path / "face"
    wd = tmp_path / "wd"
    ram = tmp_path / "ram"
    output = tmp_path / "output"
    _profile(base)
    _profile(face, faces=[(10, 1, 1)])
    _profile(wd, wd=[(20, 1, 2, 800, "wd"), (21, 2, 2, 700, "wd")])
    _profile(
        ram, profile="rtx",
        ram=[(30, 1, 3, 850, "ram"), (31, 2, 3, 750, "ram")],
    )

    result = recover_profile(base, face, wd, ram, output, "test", ram_profile="rtx")

    assert result["faces"] == 1
    assert result["wd_files"] == 2
    assert result["ram_files"] == 2
    counts = []
    for source in ("ram", "scene", "wd"):
        with sqlite3.connect(output / "test_tag_stores" / f"test_tags_{source}.db") as connection:
            counts.extend(connection.execute(
                "SELECT source,COUNT(*) FROM file_tags GROUP BY source"
            ).fetchall())
    assert sorted(counts) == [("ram", 2), ("scene", 1), ("wd", 2)]
    with pytest.raises(FileExistsError):
        recover_profile(base, face, wd, ram, output, "test", ram_profile="rtx")
