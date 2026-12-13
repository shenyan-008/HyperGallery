# PURPOSE: Verify the single-file crash-resumable image-search staging database.
# WHEN: Search vector persistence, checkpointing, or disk preflight changes.
# MAINTAIN: Use tiny synthetic float32 vectors and temporary directories only.
# DO NOT: Read source media or touch a real profile database.
import hashlib
from pathlib import Path

import numpy as np
import pytest


def _vector(*values):
    return np.asarray(values, dtype=np.float32).tobytes()


def test_stage_uses_wal_normal_sync_and_idempotent_file_ids(tmp_path):
    from services.search_feature_store import SearchFeatureStage, stage_path

    anchor = tmp_path / "test_features.parquet"
    stage = SearchFeatureStage.open(anchor, "run-1", "search-sig", 2, expected_rows=2)
    try:
        stage.upsert_vectors([
            (7, "folder/a.jpg", _vector(1.0, 0.0)),
            (8, "folder/b.jpg", _vector(0.0, 1.0)),
        ])
        stage.upsert_vectors([(7, "folder/a.jpg", _vector(0.5, 0.5))])

        assert stage.pragmas() == {"journal_mode": "wal", "synchronous": 1}
        assert stage.file_ids() == [7, 8]
        assert stage.row_count() == 2
        assert stage.quick_check() == "ok"
        rows = list(stage.iter_records(batch_size=1))
        assert [row[0] for batch in rows for row in batch] == [7, 8]
        assert rows[0][0][2] == _vector(0.5, 0.5)
        assert rows[0][0][3] == hashlib.sha256(_vector(0.5, 0.5)).hexdigest()
        assert stage.path == stage_path(anchor)
    finally:
        stage.close()

    assert Path(stage_path(anchor)).is_file()
    assert not Path(f"{stage_path(anchor)}-wal").exists()
    assert not Path(f"{stage_path(anchor)}-shm").exists()


def test_stage_reopens_same_run_and_rejects_signature_or_dimension_drift(tmp_path):
    from services.search_feature_store import SearchFeatureStage, SearchFeatureStageConflict

    anchor = tmp_path / "test_features.parquet"
    with SearchFeatureStage.open(anchor, "run-1", "search-sig", 2) as stage:
        stage.upsert_vectors([(11, "a.jpg", _vector(1.0, 0.0))])

    with SearchFeatureStage.open(anchor, "run-1", "search-sig", 2) as reopened:
        assert reopened.file_ids() == [11]

    with pytest.raises(SearchFeatureStageConflict, match="metadata differs"):
        SearchFeatureStage.open(anchor, "run-2", "other-sig", 2)
    with pytest.raises(SearchFeatureStageConflict, match="metadata differs"):
        SearchFeatureStage.open(anchor, "run-1", "search-sig", 4)


def test_stage_rejects_invalid_rows_without_partial_commit(tmp_path):
    from services.search_feature_store import SearchFeatureStage, SearchFeatureStageError

    anchor = tmp_path / "test_features.parquet"
    with SearchFeatureStage.open(anchor, "run-1", "search-sig", 2) as stage:
        with pytest.raises(SearchFeatureStageError, match="vector byte length"):
            stage.upsert_vectors([
                (1, "valid.jpg", _vector(1.0, 0.0)),
                (2, "invalid.jpg", _vector(1.0)),
            ])
        assert stage.row_count() == 0


def test_disk_estimate_covers_stage_parquet_faiss_and_headroom(tmp_path, monkeypatch):
    from services.search_feature_store import (
        SearchFeatureStageError,
        estimate_publish_bytes,
        preflight_publish_space,
    )

    required = estimate_publish_bytes(100, 2, hnsw_m=32)
    assert required > 100 * 2 * 4 * 3

    usage = type("Usage", (), {"free": required - 1})()
    monkeypatch.setattr("services.search_feature_store.shutil.disk_usage", lambda _path: usage)
    with pytest.raises(SearchFeatureStageError, match="insufficient free space"):
        preflight_publish_space(tmp_path / "test_features.parquet", 100, 2)


def test_commit_buffer_persists_exactly_256_rows_then_flushes_tail(tmp_path):
    from services.search_feature_store import SearchFeatureCommitBuffer

    anchor = tmp_path / "test_features.parquet"
    buffer = SearchFeatureCommitBuffer(
        anchor, "search-sig", expected_rows=257, run_id="run-buffer", checkpoint_rows=256
    )
    try:
        first = [
            (file_id, f"folder/{file_id}.jpg", _vector(float(file_id), 0.0))
            for file_id in range(1, 256)
        ]
        assert buffer.accept(first) == []
        assert buffer.pending_count() == 255
        assert buffer.stage.row_count() == 0

        committed = buffer.accept([(256, "folder/256.jpg", _vector(256.0, 0.0))])
        assert [row[0] for row in committed] == list(range(1, 257))
        assert buffer.stage.row_count() == 256
        assert buffer.pending_count() == 0

        assert buffer.accept([(257, "folder/257.jpg", _vector(257.0, 0.0))]) == []
        assert buffer.flush() == [(257, "folder/257.jpg")]
        assert buffer.stage.row_count() == 257
    finally:
        buffer.close()


def test_real_sqlite_keeps_one_owner_across_producers_resume_and_publication(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from services.search_artifact_publish import publish_search_generation
    from services.search_feature_store import SearchFeatureCommitBuffer
    from services.search_index_store import load_current_index

    anchor = tmp_path / 'owned_features.parquet'
    with SearchFeatureCommitBuffer(anchor, 'search-sig', expected_rows=5, checkpoint_rows=2) as buffer, \
            ThreadPoolExecutor(max_workers=1) as first, ThreadPoolExecutor(max_workers=1) as second:
        coordinator = threading.get_ident()
        workers = [first.submit(threading.get_ident).result(), second.submit(threading.get_ident).result()]
        assert len({coordinator, *workers}) == 3
        assert first.submit(buffer.accept, [(1,'1.jpg',_vector(1,0))]).result() == []
        assert second.submit(buffer.accept, [(2,'2.jpg',_vector(0,1))]).result() == [(1,'1.jpg'), (2,'2.jpg')]
        assert buffer.stage.row_count() == 2
        assert buffer.stage.pragmas() == {'journal_mode':'wal','synchronous':1}
    # Open a real retained checkpoint on the coordinator, then run another worker.
    with SearchFeatureCommitBuffer(anchor, 'search-sig', expected_rows=5, checkpoint_rows=2) as buffer, \
            ThreadPoolExecutor(max_workers=1) as producer:
        assert buffer.stage.file_ids() == [1,2]
        assert producer.submit(buffer.accept, [(3,'3.jpg',_vector(1,1)),
                                              (4,'4.jpg',_vector(-1,1)),
                                              (5,'5.jpg',_vector(1,-1))]).result() == [(3,'3.jpg'),(4,'4.jpg')]
        assert buffer.flush() == [(5,'5.jpg')]
        manifest = publish_search_generation(anchor, buffer.stage, {i:f'{i}.jpg' for i in range(1,6)})
        assert manifest['vector_count'] == 5 and manifest['dimension'] == 2
    index, manifest = load_current_index(anchor, 'search-sig')
    assert index.ntotal == 5 and manifest['format'] == 2
    assert not any(t.name.startswith('gallery-search-sqlite') for t in threading.enumerate())


def test_failed_sqlite_checkpoint_keeps_pending_rows(tmp_path, monkeypatch):
    import sqlite3
    from services.search_feature_store import SearchFeatureCommitBuffer, SearchFeatureStage

    method = SearchFeatureStage.upsert_vectors
    anchor = tmp_path / 'features.parquet'
    with SearchFeatureCommitBuffer(anchor, 'search-sig', expected_rows=2, checkpoint_rows=2) as buffer:
        with monkeypatch.context() as m:
            def busy(*args):
                raise sqlite3.OperationalError('injected transient failure')
            m.setattr(SearchFeatureStage, 'upsert_vectors', busy)
            with pytest.raises(sqlite3.OperationalError, match='injected'):
                buffer.accept([(1,'one.jpg',_vector(1,0)), (2,'two.jpg',_vector(0,1))])
            assert buffer.pending_count() == 2 and buffer.stage.row_count() == 0
        assert SearchFeatureStage.upsert_vectors is method
        assert buffer.flush() == [(1,'one.jpg'),(2,'two.jpg')]
        assert buffer.pending_count() == 0 and buffer.stage.row_count() == 2
