# PURPOSE: Lock lossless search-feature compaction into one portable Parquet file.
# WHEN: Search batches have sealed and the profile must be migrated without part-file sprawl.
# MAINTAIN: Use tiny binary vectors and verify atomic manifest/archive behavior.
# DO NOT: Load models, read media, or touch a real profile.
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def _write_part(path: Path, ids):
    table = pa.table({
        "file_path": [f"image-{file_id}.jpg" for file_id in ids],
        "feature_vector": [bytes([file_id]) * 16 for file_id in ids],
        "model_name": ["test-model"] * len(ids),
        "created_time": pa.array([0] * len(ids), type=pa.timestamp("us")),
        "file_id": ids,
        "generation_signature": ["search-v1"] * len(ids),
    })
    pq.write_table(table, path)


def _profile(tmp_path: Path):
    parquet = tmp_path / "test_features.parquet"
    parts = Path(f"{parquet}.parts")
    index = Path(f"{parquet}.index")
    parts.mkdir()
    index.mkdir()
    _write_part(parts / "part-a.parquet", [1, 2])
    _write_part(parts / "part-b.parquet", [3])
    (index / "index-current.faiss").write_bytes(b"faiss")
    manifest = {
        "format": 1,
        "generation_signature": "search-v1",
        "index": "index-current.faiss",
        "indexed_parts": ["part-a.parquet", "part-b.parquet"],
        "vector_count": 3,
        "dimension": 4,
        "index_type": "test",
        "published_at": 1,
    }
    (index / "manifest-old.json").write_text(json.dumps(manifest), encoding="utf-8")
    (index / "current.json").write_text(json.dumps({
        "format": 1,
        "generation_signature": "search-v1",
        "manifest": "manifest-old.json",
    }), encoding="utf-8")
    return parquet


def test_compaction_writes_one_verified_parquet_and_archives_parts(tmp_path):
    from scripts.compact_search_features import compact_feature_parts

    parquet = _profile(tmp_path)
    archive = tmp_path / "archive"
    result = compact_feature_parts(parquet, archive)

    assert result["rows"] == 3
    assert result["distinct_file_ids"] == 3
    assert result["duplicate_file_ids"] == 0
    assert result["vector_bytes_sha256_before"] == result["vector_bytes_sha256_after"]
    assert parquet.is_file()
    assert not Path(f"{parquet}.parts").exists()
    assert sorted(path.name for path in (archive / "parts").iterdir()) == [
        "part-a.parquet", "part-b.parquet"
    ]

    pointer = json.loads(Path(f"{parquet}.index/current.json").read_text("utf-8"))
    manifest = json.loads(
        Path(f"{parquet}.index", pointer["manifest"]).read_text("utf-8")
    )
    assert manifest["indexed_parts"] == ["test_features.parquet"]
    assert manifest["vector_store"] == "test_features.parquet"
    assert manifest["vector_count"] == 3
    assert (archive / "manifest-old.json").is_file()


def test_single_parquet_is_a_committed_rebuild_source(tmp_path):
    from scripts.compact_search_features import compact_feature_parts
    from services.image_search import _feature_part_paths, _read_feature_dataframe

    parquet = _profile(tmp_path)
    compact_feature_parts(parquet, tmp_path / "archive")

    assert _feature_part_paths(str(parquet)) == [str(parquet)]
    frame = _read_feature_dataframe(str(parquet))
    assert sorted(frame["file_id"].tolist()) == [1, 2, 3]
    assert len(frame) == 3


def test_compaction_refuses_duplicate_file_ids(tmp_path):
    from scripts.compact_search_features import SearchFeatureCompactionError, compact_feature_parts

    parquet = _profile(tmp_path)
    _write_part(Path(f"{parquet}.parts/part-b.parquet"), [2])

    try:
        compact_feature_parts(parquet, tmp_path / "archive")
    except SearchFeatureCompactionError as exc:
        assert "duplicate file_id" in str(exc)
    else:
        raise AssertionError("duplicate file_id must fail closed")
