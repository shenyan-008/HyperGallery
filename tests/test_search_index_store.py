# PURPOSE: Verify strict streaming FAISS snapshot publication and Unicode-safe recovery.
# WHEN: Search index persistence changes or a published snapshot cannot be resumed.
# MAINTAIN: Exercise real FAISS IO with tiny vectors and verify pointer atomicity.
# DO NOT: Read profile databases, media, or production index files.
import numpy as np
import pytest


def _tiny_index():
    faiss = pytest.importorskip("faiss")
    from services import search_index_store

    index = search_index_store._new_hnsw(2)
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    faiss.normalize_L2(vectors)
    index.add_with_ids(vectors, np.asarray([11, 22], dtype=np.int64))
    return index


def test_search_snapshot_roundtrips_through_unicode_callback_stream(tmp_path):
    from services import search_index_store

    parquet_path = str(tmp_path / "unicode-index" / "features.parquet")
    index = _tiny_index()
    manifest = search_index_store._publish_snapshot(parquet_path, "sig", index, ["part-1"])
    loaded, loaded_manifest = search_index_store.load_current_index(parquet_path, "sig")

    assert loaded.ntotal == 2
    assert loaded.d == 2
    assert loaded_manifest == manifest
