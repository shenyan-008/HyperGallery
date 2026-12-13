# PURPOSE: Verify immutable search Parquet/FAISS publication and recoverable predecessor recycling.
# WHEN: Search generation sealing, pointer switching, strict audits, or cleanup recovery changes.
# MAINTAIN: Use tiny synthetic vectors and real temporary FAISS snapshots only.
# DO NOT: Read media, touch a real profile, or permanently delete predecessor artifacts.
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


SIGNATURE = "v2|search|test-model|sha256=" + "1" * 64 + "|fp32|src=original"


def _vector(*values):
    return np.asarray(values, dtype=np.float32).tobytes()


def _write_vectors(path, rows):
    pq.write_table(
        pa.table({
            "file_path": [row[1] for row in rows],
            "feature_vector": [row[2] for row in rows],
            "model_name": ["test-model"] * len(rows),
            "created_time": pa.array([0] * len(rows), type=pa.timestamp("us")),
            "file_id": [row[0] for row in rows],
            "generation_signature": [SIGNATURE] * len(rows),
        }),
        path,
    )


def _old_generation(anchor):
    import faiss
    from services import search_index_store

    rows = [(1, "one.jpg", _vector(1.0, 0.0)), (2, "two.jpg", _vector(0.0, 1.0))]
    _write_vectors(anchor, rows)
    index = search_index_store._new_hnsw(2)
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    faiss.normalize_L2(vectors)
    index.add_with_ids(vectors, np.asarray([1, 2], dtype=np.int64))
    manifest = search_index_store._publish_snapshot(anchor, SIGNATURE, index, [anchor.name])
    pointer = json.loads(Path(f"{anchor}.index/current.json").read_text("utf-8"))
    return pointer, manifest


def _stage(anchor):
    from services.search_feature_store import SearchFeatureStage

    stage = SearchFeatureStage.open(anchor, "run-123", SIGNATURE, 2, expected_rows=3)
    stage.upsert_vectors([
        (2, "two.jpg", _vector(0.5, 0.5)),
        (3, "three.jpg", _vector(-1.0, 0.0)),
    ])
    return stage


def _ids(path):
    return pq.read_table(path, columns=["file_id"])["file_id"].to_pylist()


def _paths(path):
    return pq.read_table(path, columns=["file_path"])["file_path"].to_pylist()


def test_publish_switches_one_verified_generation_then_recycles_predecessor(tmp_path):
    from services.search_artifact_publish import audit_current_generation, publish_search_generation
    from services.search_feature_store import stage_path
    from services.search_index_store import current_vector_store_path, load_current_manifest

    anchor = tmp_path / "test_features.parquet"
    _old_generation(anchor)
    manifest = publish_search_generation(anchor, _stage(anchor), {
        1: "folder/one.jpg", 2: "folder/two.jpg", 3: "folder/three.jpg",
    })

    pointer, loaded_manifest = load_current_manifest(anchor, SIGNATURE)
    vector_store = Path(current_vector_store_path(anchor, SIGNATURE))
    assert pointer["manifest"] == manifest["manifest_name"]
    assert loaded_manifest["vector_store"] == vector_store.name
    assert sorted(_ids(vector_store)) == [1, 2, 3]
    assert _paths(vector_store) == ["folder/one.jpg", "folder/two.jpg", "folder/three.jpg"]
    assert not anchor.exists()
    assert not stage_path(anchor).exists()
    assert audit_current_generation(anchor, SIGNATURE)["id_count"] == 3

    recycle = tmp_path / ".gallery-recycle" / "search" / "run-123"
    assert not (recycle / "artifacts" / anchor.name).exists()


def test_mixed_source_manifest_counts_only_indexed_ids_and_normalizes_windows_paths(tmp_path):
    from services.search_artifact_publish import audit_current_generation, publish_search_generation, SearchArtifactPublishError
    from services.search_feature_store import SearchFeatureStage
    from services.search_index_store import current_vector_store_path

    anchor = tmp_path / 'source-exceptions.parquet'
    stage = SearchFeatureStage.open(anchor, 'mixed-media', SIGNATURE, 2, expected_rows=2)
    stage.upsert_vectors([(1, r'album\one.jpg', _vector(1.0, 0.0))])
    with pytest.raises(SearchArtifactPublishError, match='excluded search IDs'):
        publish_search_generation(anchor,stage,{1:r'album\one.jpg'},source_exceptions={1:'search_image_decode_failed'})
    manifest = publish_search_generation(anchor,stage,{1:r'album\one.jpg'},source_exceptions={2:'search_image_decode_failed'})
    assert manifest['vector_count']==1
    assert manifest['source_excluded_count']==1 and manifest['source_exclusion_reasons']=={'search_image_decode_failed':1}
    assert _ids(current_vector_store_path(anchor,SIGNATURE))==[1]
    assert audit_current_generation(anchor,SIGNATURE,{1:r'album\one.jpg'})['id_count']==1


def test_failure_before_pointer_keeps_predecessor_active(tmp_path):
    from services.search_artifact_publish import publish_search_generation
    from services.search_index_store import current_vector_store_path

    anchor = tmp_path / "test_features.parquet"
    old_pointer, _manifest = _old_generation(anchor)

    def fail(point):
        if point == "before_pointer":
            raise RuntimeError("injected before pointer")

    with pytest.raises(RuntimeError, match="injected before pointer"):
        publish_search_generation(anchor, _stage(anchor), {1, 2, 3}, failure_hook=fail)

    current = json.loads(Path(f"{anchor}.index/current.json").read_text("utf-8"))
    assert current == old_pointer
    assert Path(current_vector_store_path(anchor, SIGNATURE)) == anchor
    assert anchor.is_file()

    manifest = publish_search_generation(anchor, _stage(anchor), {1, 2, 3})
    assert manifest["run_id"] == "run-123"
    assert sorted(_ids(current_vector_store_path(anchor, SIGNATURE))) == [1, 2, 3]


def test_prepared_candidate_refuses_changed_relative_path_contract(tmp_path):
    from services.search_artifact_publish import SearchArtifactPublishError, publish_search_generation

    anchor = tmp_path / "test_features.parquet"
    old_pointer, _manifest = _old_generation(anchor)

    def fail(point):
        if point == "before_pointer":
            raise RuntimeError("injected before pointer")

    expected = {1: "one.jpg", 2: "two.jpg", 3: "three.jpg"}
    with pytest.raises(RuntimeError, match="injected before pointer"):
        publish_search_generation(anchor, _stage(anchor), expected, failure_hook=fail)

    changed = dict(expected)
    changed[1] = "moved/one.jpg"
    with pytest.raises(SearchArtifactPublishError, match="path differs"):
        publish_search_generation(anchor, _stage(anchor), changed)
    assert json.loads(Path(f"{anchor}.index/current.json").read_text("utf-8")) == old_pointer


def test_unjournaled_candidate_is_recycled_before_same_run_rebuild(tmp_path, monkeypatch):
    from services.search_artifact_publish import publish_search_generation
    from services.search_index_store import current_vector_store_path

    monkeypatch.setenv("AISMART_KEEP_SEARCH_RECYCLE", "1")
    anchor = tmp_path / "test_features.parquet"
    old_pointer, _manifest = _old_generation(anchor)

    def fail(point):
        if point == "after_candidate":
            raise RuntimeError("injected after candidate")

    with pytest.raises(RuntimeError, match="injected after candidate"):
        publish_search_generation(anchor, _stage(anchor), {1, 2, 3}, failure_hook=fail)

    assert json.loads(Path(f"{anchor}.index/current.json").read_text("utf-8")) == old_pointer
    manifest = publish_search_generation(anchor, _stage(anchor), {1, 2, 3})
    assert sorted(_ids(current_vector_store_path(anchor, SIGNATURE))) == [1, 2, 3]
    orphans = list((tmp_path / ".gallery-recycle" / "search").glob("run-123-orphan-*"))
    assert len(orphans) == 1
    assert (orphans[0] / "orphan.json").is_file()
    assert manifest["run_id"] == "run-123"


def test_failure_after_pointer_keeps_new_generation_and_cleanup_resumes(tmp_path):
    from services.search_artifact_publish import (
        audit_current_generation,
        publish_search_generation,
        resume_pending_recycle,
    )
    from services.search_feature_store import stage_path
    from services.search_index_store import current_vector_store_path

    anchor = tmp_path / "test_features.parquet"
    _old_generation(anchor)

    def fail(point):
        if point == "after_pointer":
            raise RuntimeError("injected after pointer")

    with pytest.raises(RuntimeError, match="injected after pointer"):
        publish_search_generation(anchor, _stage(anchor), {1, 2, 3}, failure_hook=fail)

    active = Path(current_vector_store_path(anchor, SIGNATURE))
    assert active != anchor
    assert sorted(_ids(active)) == [1, 2, 3]
    assert anchor.is_file()
    assert stage_path(anchor).is_file()
    assert audit_current_generation(anchor, SIGNATURE)["id_count"] == 3

    assert resume_pending_recycle(anchor) == ["run-123"]
    assert not anchor.exists()
    assert not stage_path(anchor).exists()


def test_id_set_mismatch_refuses_pointer_switch_and_recycle(tmp_path):
    from services.search_artifact_publish import SearchArtifactPublishError, publish_search_generation

    anchor = tmp_path / "test_features.parquet"
    old_pointer, _manifest = _old_generation(anchor)
    with pytest.raises(SearchArtifactPublishError, match="ID set differs"):
        publish_search_generation(anchor, _stage(anchor), {1, 2, 3, 4})

    assert json.loads(Path(f"{anchor}.index/current.json").read_text("utf-8")) == old_pointer
    assert anchor.is_file()
    recycle = tmp_path / ".gallery-recycle" / "search" / "run-123"
    assert not recycle.exists()


def test_signature_change_replaces_all_vectors_and_recycles_old_index_metadata(tmp_path, monkeypatch):
    from services.search_artifact_publish import publish_search_generation
    from services.search_feature_store import SearchFeatureStage
    from services.search_index_store import current_vector_store_path, index_dir, load_current_manifest

    monkeypatch.setenv("AISMART_KEEP_SEARCH_RECYCLE", "1")
    anchor = tmp_path / "test_features.parquet"
    old_pointer, old_manifest = _old_generation(anchor)
    new_signature = SIGNATURE.replace("fp32", "fp16")
    stage = SearchFeatureStage.open(anchor, "run-new", new_signature, 2, expected_rows=2)
    stage.upsert_vectors([
        (1, "one.jpg", _vector(0.9, 0.1)),
        (2, "two.jpg", _vector(0.1, 0.9)),
    ])

    publish_search_generation(anchor, stage, {1, 2})

    pointer, manifest = load_current_manifest(anchor, new_signature)
    assert pointer["generation_signature"] == new_signature
    assert manifest["generation_signature"] == new_signature
    assert sorted(_ids(current_vector_store_path(anchor, new_signature))) == [1, 2]
    recycle = tmp_path / ".gallery-recycle" / "search" / "run-new" / "artifacts"
    assert (recycle / old_pointer["manifest"]).is_file() is False
    assert (recycle / f"{anchor.name}.index" / old_pointer["manifest"]).is_file()
    assert (recycle / f"{anchor.name}.index" / old_manifest["index"]).is_file()
    assert not (Path(index_dir(anchor)) / old_pointer["manifest"]).exists()


def test_incremental_hnsw_append_reuses_predecessor_without_full_rebuild(tmp_path, monkeypatch):
    import numpy as np
    from services import search_artifact_publish as sap
    from services.search_feature_store import SearchFeatureStage
    from services.search_index_store import load_current_index

    anchor = tmp_path / "test_features.parquet"
    stage1 = SearchFeatureStage.open(anchor, "run-1", SIGNATURE, 2, expected_rows=2)
    stage1.upsert_vectors([
        (1, "one.jpg", _vector(1.0, 0.0)),
        (2, "two.jpg", _vector(0.0, 1.0)),
    ])
    sap.publish_search_generation(anchor, stage1, {1: "one.jpg", 2: "two.jpg"})

    # Pure additive update: add ID 3 without deleting or modifying IDs 1, 2
    stage2 = SearchFeatureStage.open(anchor, "run-2", SIGNATURE, 2, expected_rows=3)
    stage2.upsert_vectors([
        (3, "three.jpg", _vector(0.7, 0.7)),
    ])

    def _forbid_full_rebuild(*args, **kwargs):
        raise AssertionError("full _build_faiss should NOT be called for pure additive HNSW append")

    monkeypatch.setattr(sap, "_build_faiss", _forbid_full_rebuild)
    manifest = sap.publish_search_generation(
        anchor, stage2, {1: "one.jpg", 2: "two.jpg", 3: "three.jpg"}
    )
    assert manifest["vector_count"] == 3
    index, loaded = load_current_index(anchor, SIGNATURE)
    assert index is not None and loaded is not None
    assert index.ntotal == 3
    q = np.array([[0.7, 0.7]], dtype=np.float32)
    q /= np.linalg.norm(q)
    _dists, ids = index.search(q, 1)
    assert int(ids[0][0]) == 3


def test_incremental_hnsw_falls_back_to_full_rebuild_on_delete(tmp_path, monkeypatch):
    from services import search_artifact_publish as sap
    from services.search_feature_store import SearchFeatureStage
    from services.search_index_store import load_current_index

    anchor = tmp_path / "test_features.parquet"
    stage1 = SearchFeatureStage.open(anchor, "run-1", SIGNATURE, 2, expected_rows=2)
    stage1.upsert_vectors([
        (1, "one.jpg", _vector(1.0, 0.0)),
        (2, "two.jpg", _vector(0.0, 1.0)),
    ])
    sap.publish_search_generation(anchor, stage1, {1: "one.jpg", 2: "two.jpg"})

    # Delete ID 2 and add ID 3 -> must fall back to full rebuild
    stage2 = SearchFeatureStage.open(anchor, "run-2", SIGNATURE, 2, expected_rows=2)
    stage2.upsert_vectors([(3, "three.jpg", _vector(0.6, 0.8))])
    full_calls = []
    real_build = sap._build_faiss

    def _spy_build(*args, **kwargs):
        full_calls.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(sap, "_build_faiss", _spy_build)
    manifest = sap.publish_search_generation(anchor, stage2, {1: "one.jpg", 3: "three.jpg"})
    assert full_calls == [1]
    assert manifest["vector_count"] == 2
    index, _ = load_current_index(anchor, SIGNATURE)
    assert index is not None and index.ntotal == 2


def test_incremental_hnsw_falls_back_to_full_rebuild_on_overwrite(tmp_path, monkeypatch):
    from services import search_artifact_publish as sap
    from services.search_feature_store import SearchFeatureStage

    anchor = tmp_path / "test_features.parquet"
    stage1 = SearchFeatureStage.open(anchor, "run-1", SIGNATURE, 2, expected_rows=2)
    stage1.upsert_vectors([
        (1, "one.jpg", _vector(1.0, 0.0)),
        (2, "two.jpg", _vector(0.0, 1.0)),
    ])
    sap.publish_search_generation(anchor, stage1, {1: "one.jpg", 2: "two.jpg"})

    # Overwrite existing ID 2 + add ID 3 -> must fall back to full rebuild
    stage2 = SearchFeatureStage.open(anchor, "run-2", SIGNATURE, 2, expected_rows=3)
    stage2.upsert_vectors([
        (2, "two.jpg", _vector(0.9, 0.1)),
        (3, "three.jpg", _vector(0.1, 0.9)),
    ])
    full_calls = []
    real_build = sap._build_faiss

    def _spy_build(*args, **kwargs):
        full_calls.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(sap, "_build_faiss", _spy_build)
    manifest = sap.publish_search_generation(
        anchor, stage2, {1: "one.jpg", 2: "two.jpg", 3: "three.jpg"}
    )
    assert full_calls == [1]
    assert manifest["vector_count"] == 3
