# PURPOSE: Prove one numeric, path-free oracle can compare CLI, Docker, and restart behavior.
# WHEN: Main App persistence, APIs, migration, or acceptance contracts change.
# MAINTAIN: Use synthetic SQLite and fake HTTP only; cover every locked persistence dimension.
# DO NOT: Start servers, inspect media, expose filenames, or write user data.
import json
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _database(path, statements):
    with sqlite3.connect(path) as connection:
        for statement, rows in statements:
            connection.execute(statement)
            if rows:
                placeholders = ",".join("?" for _ in rows[0])
                table = statement.split("CREATE TABLE ", 1)[1].split(" ", 1)[0]
                connection.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)


def _profile(tmp_path):
    library = tmp_path / "library"
    data = tmp_path / "data"
    library.mkdir()
    data.mkdir()
    (library / "one.jpg").write_bytes(b"one")
    (library / "two.jpg").write_bytes(b"two")
    _database(data / "test_files.db", [(
        "CREATE TABLE files (id INTEGER PRIMARY KEY, relative_path TEXT, file_type TEXT, is_excluded INTEGER)",
        [(1, "one.jpg", "image", 0), (2, "two.jpg", "image", 0)],
    )])
    _database(data / "test_thumbnails.db", [(
        "CREATE TABLE thumbnails (key TEXT PRIMARY KEY, data BLOB)",
        [("one", b"x"), ("two", b"y")],
    )])
    scene_rows = [
        (
            (file_id - 1) * 25 + rank + 100,
            file_id,
            rank,
            901 - rank,
            "scene",
            rank,
        )
        for file_id in (1, 2) for rank in range(1, 26)
    ]
    ai_rows = [
        (11, 1, 1, 800, "wd", None), (12, 2, 2, 800, "wd", None),
        (13, 1, 3, 800, "ram", None), (14, 2, 4, 800, "ram", None),
    ]
    stores = data / "test_tag_stores"
    stores.mkdir()
    rows_by_source = {
        "wd": [row for row in ai_rows if row[4] == "wd"],
        "ram": [row for row in ai_rows if row[4] == "ram"],
        "scene": scene_rows,
        "user": [],
    }
    for source, source_rows in rows_by_source.items():
        _database(stores / f"test_tags_{source}.db", [
            ("CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT)", [(i, f"tag-{i}") for i in range(1, 26)]),
            ("CREATE TABLE file_tags (id INTEGER PRIMARY KEY, file_id INTEGER, tag_id INTEGER, confidence INTEGER, source TEXT, rank INTEGER)", source_rows),
        ])
    _database(stores / "test_tags_all.db", [
        ("CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT)", [(i, f"tag-{i}") for i in range(1, 26)]),
        ("CREATE TABLE file_tags (id INTEGER PRIMARY KEY, file_id INTEGER, tag_id INTEGER, confidence INTEGER, source TEXT, rank INTEGER)", ai_rows + scene_rows),
    ])
    _database(data / "test_tags.db", [("CREATE TABLE legacy (id INTEGER)", [])])
    _database(data / "test_faces.db", [
        ("CREATE TABLE face_scans (file_id INTEGER PRIMARY KEY, signature TEXT, face_count INTEGER, updated_at REAL)", [(1, "s", 0, 1.0), (2, "s", 0, 1.0)]),
        ("CREATE TABLE persons (id INTEGER PRIMARY KEY, face_count INTEGER)", []),
        ("CREATE TABLE faces (id INTEGER PRIMARY KEY, file_id INTEGER, person_id INTEGER)", []),
    ])
    signatures = [
        (file_id, dimension, f"sig-{dimension}", 1.0)
        for dimension in ("face", "scene", "search", "tags_ram", "tags_wd", "thumbnail")
        for file_id in (1, 2)
    ]
    _database(data / "test_artifact_sig.db", [
        ("CREATE TABLE artifact_sig (file_id INTEGER, dimension TEXT, signature TEXT, updated_at REAL)", signatures),
        ("CREATE TABLE artifact_failure (file_id INTEGER, dimension TEXT)", []),
    ])
    for name in ("colors", "descriptions", "settings"):
        _database(data / f"test_{name}.db", [("CREATE TABLE state (id INTEGER PRIMARY KEY)", [])])
    index = data / "test_features.parquet.index"
    index.mkdir()
    vector_store = data / "test_features-run.parquet"
    vectors = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    pq.write_table(pa.table({
        "file_path": ["one.jpg", "two.jpg"],
        "feature_vector": [row.tobytes() for row in vectors],
        "model_name": ["test-model", "test-model"],
        "created_time": pa.array([0, 0], type=pa.timestamp("us")),
        "file_id": [1, 2],
        "generation_signature": ["search-sig", "search-sig"],
    }), vector_store)
    import faiss
    faiss_index = faiss.IndexIDMap2(faiss.IndexHNSWFlat(4, 8))
    faiss.normalize_L2(vectors)
    faiss_index.add_with_ids(vectors, np.asarray([1, 2], dtype=np.int64))
    faiss.write_index(faiss_index, str(index / "index.faiss"))
    (index / "current.json").write_text(
        json.dumps({"generation_signature": "search-sig", "manifest": "manifest.json"}),
        encoding="utf-8",
    )
    (index / "manifest.json").write_text(json.dumps({
        "generation_signature": "search-sig", "vector_count": 2,
        "dimension": 4, "vector_store": vector_store.name, "index": "index.faiss",
    }), encoding="utf-8")
    return library, data


class _Response:
    def __init__(self, payload):
        self.payload = payload
        self.status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def _fake_open(request, timeout=0):
    del timeout
    path = request.full_url.split("37423", 1)[-1]
    payloads = {
        "/health": {"status": "ok"},
        "/api/gallery/stats": {"total": 2, "by_type": {"image": 2}},
        "/api/gallery?page=1&per_page=50&sort_by=filename&sort_order=asc": {"total": 2, "files": [{"id": 1, "relative_path": "one.jpg", "file_type": "image"}, {"id": 2, "relative_path": "two.jpg", "file_type": "image"}]},
        "/api/impact": {"status": "ok", "dimensions": {name: {"total": 2, "current": 2, "stale": 0, "missing": 0} for name in ("face", "scene", "search", "tags_ram", "tags_wd", "thumbnail")}},
        "/api/faces/persons?page=1&page_size=100": {"items": [], "total": 0, "page": 1, "pages": 1},
        "/api/tags": [{"id": index, "name": f"private-{index}"} for index in range(1, 6)],
        "/api/file_tree": [{"path": "private-folder", "count": 2}],
    }
    return _Response(payloads[path])


def test_capture_oracle_enforces_complete_numeric_profile_and_hashes_private_api_data(tmp_path):
    from scripts.gallery_app_oracle import capture_oracle

    library, data = _profile(tmp_path)
    oracle = capture_oracle(
        data, library, "test", "http://127.0.0.1:37423",
        expected_files=2, expected_images=2, expected_databases=13,
        expected_faces=0, expected_persons=0, expected_search_dimension=4,
        opener=_fake_open,
    )

    assert oracle["schema"] == "gallery-app-oracle"
    assert oracle["schema_version"] == 3
    assert oracle["persistence"]["files"] == {"total": 2, "images": 2, "excluded": 0}
    assert oracle["persistence"]["thumbnails"] == 2
    assert oracle["persistence"]["face_scans"] == {"rows": 2, "declared_faces": 0, "persons": 0, "face_rows": 0}
    assert oracle["persistence"]["scene"] == {
        "rows": 50,
        "files": 2,
        "min_per_file": 25,
        "max_per_file": 25,
        "null_ranks": 0,
        "min_rank": 1,
        "max_rank": 25,
        "min_distinct_ranks_per_file": 25,
        "max_distinct_ranks_per_file": 25,
        "invalid_rank_range_files": 0,
        "current_image_ids_equal": True,
    }
    assert oracle["persistence"]["tags_wd"]["files"] == 2
    assert oracle["persistence"]["tags_ram"]["files"] == 2
    assert len(oracle["persistence"]["tags_wd"]["association_sha256"]) == 64
    assert len(oracle["persistence"]["tags_ram"]["association_sha256"]) == 64
    assert oracle["persistence"]["search"] == {
        "vectors": 2, "dimension": 4, "active_vector_store": True, "id_sets_equal": True,
    }
    assert oracle["persistence"]["failures"] == 0
    assert oracle["api"]["gallery_total"] == 2
    assert oracle["api"]["persons_total"] == 0
    encoded = json.dumps(oracle, sort_keys=True)
    assert "one.jpg" not in encoded
    assert "private-folder" not in encoded
    assert "private-1" not in encoded


def test_persistence_requires_scene_ranks_one_through_twenty_five(tmp_path):
    from scripts.gallery_app_oracle import _persistence

    _library, data = _profile(tmp_path)
    persistence = _persistence(
        data,
        "test",
        expected_images=2,
        expected_faces=0,
        expected_persons=0,
        expected_search_dimension=4,
    )

    assert persistence["scene"]["rows"] == 50
    assert persistence["scene"]["min_distinct_ranks_per_file"] == 25
    assert persistence["scene"]["invalid_rank_range_files"] == 0


def test_persistence_rejects_duplicate_scene_rank(tmp_path):
    from scripts.gallery_app_oracle import GalleryAppAcceptanceError, _persistence

    _library, data = _profile(tmp_path)
    scene = data / "test_tag_stores" / "test_tags_scene.db"
    with sqlite3.connect(scene) as connection:
        connection.execute(
            "UPDATE file_tags SET rank=24 WHERE file_id=1 AND rank=25"
        )

    with pytest.raises(GalleryAppAcceptanceError, match="ranks 1 through 25"):
        _persistence(
            data,
            "test",
            expected_images=2,
            expected_faces=0,
            expected_persons=0,
            expected_search_dimension=4,
        )


def test_persistence_rejects_stale_scene_id_replacing_current_image(tmp_path):
    from scripts.gallery_app_oracle import GalleryAppAcceptanceError, _persistence

    _library, data = _profile(tmp_path)
    scene = data / "test_tag_stores" / "test_tags_scene.db"
    with sqlite3.connect(scene) as connection:
        replacement = connection.execute(
            "SELECT tag_id, confidence, source, rank FROM file_tags "
            "WHERE file_id=2 ORDER BY rank"
        ).fetchall()
        connection.execute("DELETE FROM file_tags WHERE file_id=2")
        connection.executemany(
            "INSERT INTO file_tags(id,file_id,tag_id,confidence,source,rank) "
            "VALUES (?,?,?,?,?,?)",
            [
                (2000 + rank, 999, tag_id, confidence, source, rank)
                for tag_id, confidence, source, rank in replacement
            ],
        )

    with pytest.raises(GalleryAppAcceptanceError, match="current images"):
        _persistence(
            data,
            "test",
            expected_images=2,
            expected_faces=0,
            expected_persons=0,
            expected_search_dimension=4,
        )


def test_capture_oracle_does_not_ignore_corrupt_aggregate_database(tmp_path):
    from scripts.gallery_app_oracle import GalleryAppAcceptanceError, capture_oracle

    library, data = _profile(tmp_path)
    aggregate = data / "test_tag_stores" / "test_tags_all.db"
    aggregate.write_bytes(b"not-a-sqlite-database")

    with pytest.raises(
        GalleryAppAcceptanceError,
        match="SQLite validation failed: test_tags_all.db",
    ):
        capture_oracle(
            data,
            library,
            "test",
            "http://127.0.0.1:37423",
            expected_files=2,
            expected_images=2,
            expected_databases=13,
            expected_faces=0,
            expected_persons=0,
            expected_search_dimension=4,
            opener=_fake_open,
        )


def test_tag_association_digest_detects_same_count_content_drift(tmp_path):
    from scripts.gallery_app_oracle import _persistence

    _library, data = _profile(tmp_path)
    before = _persistence(
        data, "test", expected_images=2, expected_faces=0,
        expected_persons=0, expected_search_dimension=4,
    )
    with sqlite3.connect(data / "test_tag_stores" / "test_tags_wd.db") as connection:
        connection.execute(
            "UPDATE file_tags SET confidence=confidence-1 WHERE id=11"
        )
    after = _persistence(
        data, "test", expected_images=2, expected_faces=0,
        expected_persons=0, expected_search_dimension=4,
    )

    assert before["tags_wd"]["rows"] == after["tags_wd"]["rows"]
    assert before["tags_wd"]["files"] == after["tags_wd"]["files"]
    assert (
        before["tags_wd"]["association_sha256"]
        != after["tags_wd"]["association_sha256"]
    )
    assert (
        before["tags_ram"]["association_sha256"]
        == after["tags_ram"]["association_sha256"]
    )


def test_capture_oracle_rejects_search_paths_that_differ_from_files_database(tmp_path):
    from scripts.gallery_app_oracle import GalleryAppAcceptanceError, capture_oracle

    library, data = _profile(tmp_path)
    vector_store = data / "test_features-run.parquet"
    table = pq.read_table(vector_store)
    table = table.set_column(
        table.schema.get_field_index("file_path"),
        "file_path",
        pa.array(["moved/one.jpg", "two.jpg"]),
    )
    pq.write_table(table, vector_store)

    with pytest.raises(GalleryAppAcceptanceError, match="Parquet/FAISS audit failed"):
        capture_oracle(
            data, library, "test", "http://127.0.0.1:37423",
            expected_files=2, expected_images=2, expected_databases=13,
            expected_faces=0, expected_persons=0, expected_search_dimension=4,
            opener=_fake_open,
        )
def test_capture_oracle_accepts_a_live_profile_with_nonzero_wal(tmp_path):
    from scripts.gallery_app_oracle import capture_oracle

    library, data = _profile(tmp_path)
    connection = sqlite3.connect(data / "test_colors.db")
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("INSERT INTO state VALUES (1)")
        connection.commit()
        wal = data / "test_colors.db-wal"
        assert wal.stat().st_size > 0
        oracle = capture_oracle(
            data, library, "test", "http://127.0.0.1:37423",
            expected_files=2, expected_images=2, expected_databases=13,
            expected_faces=0, expected_persons=0, expected_search_dimension=4,
            opener=_fake_open,
        )
    finally:
        connection.close()
    assert oracle["database_count"] == 13


def test_compare_oracles_rejects_any_logical_drift():
    from scripts.gallery_app_oracle import GalleryAppAcceptanceError, compare_oracles

    expected = {"schema": "gallery-app-oracle", "persistence": {"files": 2}, "api": {"total": 2}}
    assert compare_oracles(expected, dict(expected))["status"] == "passed"
    actual = json.loads(json.dumps(expected))
    actual["api"]["total"] = 0
    with pytest.raises(GalleryAppAcceptanceError, match="api"):
        compare_oracles(expected, actual)


def test_persistence_rejects_declared_faces_without_face_rows(tmp_path):
    from scripts.gallery_app_oracle import GalleryAppAcceptanceError, _persistence

    _library, data = _profile(tmp_path)
    with sqlite3.connect(data / "test_faces.db") as connection:
        connection.execute("UPDATE face_scans SET face_count=1 WHERE file_id=1")
    with pytest.raises(GalleryAppAcceptanceError, match="face rows"):
        _persistence(
            data, "test", expected_images=2, expected_faces=1,
            expected_persons=0, expected_search_dimension=4,
        )


def test_persistence_rejects_signatures_without_wd_or_ram_associations(tmp_path):
    from scripts.gallery_app_oracle import GalleryAppAcceptanceError, _persistence

    _library, data = _profile(tmp_path)
    with sqlite3.connect(data / "test_tag_stores" / "test_tags_wd.db") as connection:
        connection.execute("DELETE FROM file_tags")
    with pytest.raises(GalleryAppAcceptanceError, match="WD/RAM tag associations"):
        _persistence(
            data, "test", expected_images=2, expected_faces=0,
            expected_persons=0, expected_search_dimension=4,
        )
