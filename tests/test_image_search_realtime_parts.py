# PURPOSE: Tests for real-time image-search feature persistence.
# WHEN: Run when changing services/image_search.py append/resume behavior.
# MAINTAIN: Keep these tests parquet-only; do not load real models or FAISS.
# DO NOT: Touch production image-search indexes or source photo libraries.

from datetime import datetime
import json

import numpy as np


def _write_feature_table(path, file_paths, *, file_ids=None, signature="test-search-signature"):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({
        "file_path": list(file_paths),
        "feature_vector": [np.array([1.0, 0.0], dtype=np.float32).tobytes() for _ in file_paths],
        "model_name": ["clip"] * len(file_paths),
        "created_time": [datetime.now()] * len(file_paths),
        "file_id": list(file_ids or range(1, len(file_paths) + 1)),
        "generation_signature": [signature] * len(file_paths),
    })
    pq.write_table(table, str(path))


def test_feature_file_paths_reads_main_parquet_and_realtime_parts(tmp_path):
    from services import image_search

    parquet_path = tmp_path / "features.parquet"
    parts_dir = tmp_path / "features.parquet.parts"
    parts_dir.mkdir()

    _write_feature_table(parquet_path, [r"X:\photos\main.jpg"])
    _write_feature_table(parts_dir / "part-1.parquet", [r"X:\photos\part.jpg"])

    assert image_search.feature_file_paths(str(parquet_path)) == {
        r"X:\photos\main.jpg",
        r"X:\photos\part.jpg",
    }


def test_feature_file_paths_skips_corrupt_realtime_part(tmp_path):
    from services import image_search

    parquet_path = tmp_path / "features.parquet"
    parts_dir = tmp_path / "features.parquet.parts"
    parts_dir.mkdir()

    _write_feature_table(parquet_path, [r"X:\photos\main.jpg"])
    _write_feature_table(parts_dir / "part-good.parquet", [r"X:\photos\good.jpg"])
    (parts_dir / "part-bad.parquet").write_bytes(b"not a parquet file")

    assert image_search.feature_file_paths(str(parquet_path)) == {
        r"X:\photos\main.jpg",
        r"X:\photos\good.jpg",
    }


def test_append_to_parquet_writes_atomic_realtime_part(tmp_path):
    from services.image_search import ImageSearchEngine, feature_file_paths

    parquet_path = tmp_path / "features.parquet"
    engine = ImageSearchEngine.__new__(ImageSearchEngine)
    engine.parquet_path = str(parquet_path)
    engine._model_type = "clip"

    engine.append_to_parquet(
        [r"X:\photos\live.jpg"],
        [np.array([1.0, 0.0], dtype=np.float32)],
        file_ids=[1],
        generation_signature="test-search-signature",
    )

    parts = list((tmp_path / "features.parquet.parts").iterdir())
    assert len([p for p in parts if p.suffix == ".parquet"]) == 1
    assert not [p for p in parts if p.suffix == ".tmp"]
    assert feature_file_paths(str(parquet_path)) == {r"X:\photos\live.jpg"}


def test_feature_vector_for_file_id_reads_only_matching_signature(tmp_path):
    from services import image_search

    parquet_path = tmp_path / "features.parquet"
    parts_dir = tmp_path / "features.parquet.parts"
    parts_dir.mkdir()
    _write_feature_table(
        parts_dir / "part-old.parquet", ["old.jpg"], file_ids=[7], signature="old"
    )
    _write_feature_table(
        parts_dir / "part-current.parquet", ["current.jpg"], file_ids=[7], signature="current"
    )

    vector = image_search.feature_vector_for_file_id(7, "current", str(parquet_path))

    assert np.array_equal(vector, np.array([1.0, 0.0], dtype=np.float32))


def test_existing_upload_match_requires_identical_bytes(tmp_path):
    from routes.image_search import _match_existing_upload

    same = tmp_path / "same.jpg"
    collision = tmp_path / "collision.jpg"
    same.write_bytes(b"same-size")
    collision.write_bytes(b"different")

    assert _match_existing_upload(
        b"same-size", [(3, str(collision)), (7, str(same))]
    ) == 7
    assert _match_existing_upload(b"not-found", [(7, str(same))]) is None


def test_feature_helpers_follow_manifest_selected_immutable_vector_store(tmp_path):
    from services import image_search

    anchor = tmp_path / "test_features.parquet"
    selected = tmp_path / "test_features-run-1.parquet"
    _write_feature_table(anchor, ["old.jpg"], file_ids=[1], signature="sig")
    _write_feature_table(selected, ["current.jpg"], file_ids=[2], signature="sig")
    index_dir = tmp_path / "test_features.parquet.index"
    index_dir.mkdir()
    (index_dir / "current.json").write_text(json.dumps({
        "generation_signature": "sig", "manifest": "manifest-run-1.json",
    }), encoding="utf-8")
    (index_dir / "manifest-run-1.json").write_text(json.dumps({
        "generation_signature": "sig", "vector_store": selected.name,
        "index": "index-run-1.faiss",
    }), encoding="utf-8")

    assert image_search._feature_part_paths(anchor) == [str(selected)]
    assert image_search.feature_file_paths(anchor) == {"current.jpg"}
    assert image_search.feature_file_ids_for_signature("sig", anchor) == {2}
