# PURPOSE: Tests for production read-once source fanout in convergence.
# WHEN: Run before/after changing services.converge_run source-read behavior.
# MAINTAIN: Use fakes only; never open real photo-library content.
# DO NOT: Touch source libraries, start supervisors, or use real GPU models.

import numpy as np
import os
import pytest
import threading
import time


@pytest.fixture(autouse=True)
def _isolated_artifact_signatures(request, tmp_path, monkeypatch):
    """Keep fanout tests out of every real Gallery profile database and runtime."""
    import config
    from services import converge_run, gpu_remote_inference, search_index_store, initializer

    database_dir = tmp_path / 'database'
    monkeypatch.setattr(config, 'DATABASE_DIR', str(database_dir))
    monkeypatch.setattr(config, 'DATABASE_PATH', str(database_dir / 'files.db'))
    monkeypatch.setattr(config, 'THUMBNAIL_DB_PATH', str(database_dir / 'thumbnails.db'))
    monkeypatch.setattr(config, 'FACES_DB_PATH', str(database_dir / 'faces.db'))
    monkeypatch.setattr(config, 'ARTIFACT_SIG_DB_PATH', str(database_dir / 'artifact_sig.db'))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(database_dir / "thumb_sig.db"),
        "tags_wd": str(database_dir / "tag_sig.db"),
        "tags_ram": str(database_dir / "tag_sig.db"),
        "scene": str(database_dir / "tag_sig.db"),
        "face": str(database_dir / "face_sig.db"),
        "search": str(database_dir / "search_sig.db"),
        "color": str(database_dir / "color_sig.db"),
    })

    monkeypatch.setattr(config, 'ITOI_PARQUET_PATH', str(database_dir / 'features.parquet'))
    converge_run._state.update(
        running=False,
        fatal_error=None,
        search_index_vectors=0,
        search_stage_vectors=0,
    )
    monkeypatch.setattr(converge_run, '_nvidia_memory_used_mb', lambda: None)
    monkeypatch.setattr(converge_run, '_encoding_search_engine', object)
    monkeypatch.setattr(converge_run, '_prepare_search_tensor', lambda _engine, data: data)
    monkeypatch.setattr(
        gpu_remote_inference, 'recommended_queue_depth', lambda _workloads=None: 4
    )
    if request.node.name != 'test_persistent_search_index_streams_committed_parts_and_recovers':
        monkeypatch.setattr(search_index_store, 'load_current_index', lambda *_args: (None, None))
    monkeypatch.setattr(
        converge_run,
        '_audit_thumbnail_completion',
        lambda *_args: (
            {'healthy': True, 'persistence_healthy': True},
            str(tmp_path / 'thumbnail-audit.json'),
        ),
    )
    monkeypatch.setattr(
        converge_run,
        '_audit_face_completion',
        lambda *_args: (
            {'healthy': True, 'persistence_healthy': True},
            str(tmp_path / 'face-audit.json'),
        ),
    )
    # The focused fanout tests use synthetic universes; keep the shared
    # thumbnail persistence boundary isolated unless a test explicitly captures
    # its metadata writer below.
    monkeypatch.setattr(initializer, '_update_thumbnail_paths', lambda _results: None)


def test_ordered_file_ids_supports_mtime_and_size(monkeypatch):
    from services import converge_run

    universe = {
        1: (r"X:\photos\folder\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\photos\folder\002.jpg", "folder/002.jpg", ".jpg", "image"),
        3: (r"X:\photos\folder\003.jpg", "folder/003.jpg", ".jpg", "image"),
    }
    stats = {
        1: {"size": 300, "modified_time": 30},
        2: {"size": 100, "modified_time": 20},
        3: {"size": 200, "modified_time": 10},
    }

    monkeypatch.setattr(converge_run, "_file_sort_stats", lambda file_ids: stats)

    assert converge_run._ordered_file_ids([1, 2, 3], universe, "mtime") == [3, 2, 1]
    assert converge_run._ordered_file_ids([1, 2, 3], universe, "size") == [2, 3, 1]


def test_start_rejects_bad_source_read_controls_before_thread_start(monkeypatch):
    import pytest
    from services import converge_run

    started = {"thread": False}
    converge_run._state["running"] = False

    class FakeThread:
        def __init__(self, *args, **kwargs):
            started["thread"] = True

        def start(self):
            started["thread"] = True

    monkeypatch.setattr(converge_run.threading, "Thread", FakeThread)

    with pytest.raises(ValueError):
        converge_run.start({"thumbnail": "all"}, read_order="unknown", source_read_mode="parallel")

    assert started["thread"] is False
    assert converge_run._state["running"] is False


def test_read_once_fanout_reads_each_original_once_and_dispatches_three_dimensions(monkeypatch):
    from services import converge_run

    reads = []
    calls = []
    appended = {}
    universe = {
        10: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}

    def fake_read(path):
        reads.append(path)
        return b"jpeg-bytes"

    def fake_thumb(fid, meta, file_bytes, thumb_sig):
        calls.append(("thumbnail", fid, meta[0], file_bytes, thumb_sig))
        return True

    def fake_face(fid, meta, file_bytes, face_sig):
        calls.append(("face", fid, meta[0], file_bytes, face_sig))
        return True

    def fake_search(_engine, file_bytes):
        calls.append(("search", 10, universe[10][0], file_bytes, None))
        return np.array([1.0, 0.0], dtype=np.float32)

    def fake_append(paths, features, path_to_file_id, search_sig):
        appended["paths"] = list(paths)
        appended["features"] = list(features)
        appended["path_to_file_id"] = dict(path_to_file_id)
        appended["search_sig"] = search_sig
        return set(paths)

    def fake_publish(paths, features, path_to_file_id, search_sig):
        raise AssertionError("read-once search must append real-time batches, not wait for final publish")

    monkeypatch.setattr(converge_run, "_read_original_bytes", fake_read)
    monkeypatch.setattr(converge_run, "_fanout_thumbnail_from_bytes", fake_thumb)
    monkeypatch.setattr(converge_run, "_fanout_face_from_bytes", fake_face)
    monkeypatch.setattr(converge_run, "_forward_search_tensor", fake_search)
    monkeypatch.setattr(converge_run, "_append_search_features", fake_append)
    monkeypatch.setattr(converge_run, "_publish_search_features", fake_publish)
    monkeypatch.setattr(converge_run, "_face_service_available", lambda: True)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)

    converge_run._run_read_once_fanout(
        [10], universe, state,
        thumbnail_ids={10}, face_ids={10}, search_ids={10},
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert reads == [r"X:\photos\001.jpg"]
    assert sorted(calls) == sorted([
        ("thumbnail", 10, r"X:\photos\001.jpg", b"jpeg-bytes", "thumb-sig"),
        ("face", 10, r"X:\photos\001.jpg", b"jpeg-bytes", "face-sig"),
        ("search", 10, r"X:\photos\001.jpg", b"jpeg-bytes", None),
    ])
    assert appended["paths"] == [r"X:\photos\001.jpg"]
    assert appended["path_to_file_id"] == {r"X:\photos\001.jpg": 10}
    assert appended["search_sig"] == "search-sig"
    assert state["done"] == 3
    assert state["success"] == 3
    assert state["errors"] == 0


def test_read_once_search_commit_failure_stops_before_retry(monkeypatch):
    from services import converge_run
    from services import signature_store

    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {
        1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\photos\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }
    append_calls = {"count": 0}

    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")
    monkeypatch.setattr(converge_run, "_forward_search_tensor",
                        lambda _engine, _data: np.array([1., 0.0], dtype=np.float32))

    def failing_append(paths, features, path_to_file_id, search_sig):
        append_calls["count"] += 1
        raise OSError("transient write failure")

    monkeypatch.setattr(converge_run, "_append_search_features", failing_append)
    monkeypatch.setattr(signature_store, "record_failures_batch", lambda rows: None)
    monkeypatch.setattr(converge_run, "_face_service_available", lambda: True)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)

    converge_run._run_read_once_fanout(
        [1, 2], universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids={1, 2},
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=2,
    )

    assert append_calls["count"] == 1
    assert state["done"] == 2
    assert state["success"] == 0
    assert state["errors"] == 2
    assert state["fatal_error"]["error_code"] == "search_batch_commit_failed"


def test_read_once_fanout_processes_multiple_prefetched_files_concurrently(monkeypatch):
    from services import converge_run

    barrier = threading.Barrier(2)
    calls = []
    universe = {
        1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\photos\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}

    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "2")
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")

    def concurrent_thumb(fid, meta, file_bytes, thumb_sig):
        calls.append(fid)
        barrier.wait(timeout=2)
        return True

    monkeypatch.setattr(converge_run, "_fanout_thumbnail_from_bytes", concurrent_thumb)
    monkeypatch.setattr(converge_run, "_face_service_available", lambda: True)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)

    converge_run._run_read_once_fanout(
        [1, 2], universe, state,
        thumbnail_ids={1, 2}, face_ids=set(), search_ids=set(),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert sorted(calls) == [1, 2]
    assert state["done"] == 2
    assert state["success"] == 2
    assert state["errors"] == 0


def test_read_once_honors_two_source_readers_and_reads_each_file_once(monkeypatch):
    from services import converge_run

    universe = {
        fid: (rf"X:\\photos\\{fid:03d}.jpg", f"folder/{fid:03d}.jpg", ".jpg", "image")
        for fid in range(1, 5)
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    read_barrier = threading.Barrier(2)
    reads = []
    read_lock = threading.Lock()

    monkeypatch.setenv("AISMART_SOURCE_READ_WORKERS", "2")
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "2")
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)

    def slow_read(path):
        with read_lock:
            reads.append(path)
        read_barrier.wait(timeout=2)
        return b"jpeg-bytes"

    monkeypatch.setattr(converge_run, "_read_original_bytes", slow_read)
    monkeypatch.setattr(converge_run, "_fanout_thumbnail_from_bytes", lambda *args: True)

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(universe), face_ids=set(), search_ids=set(),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert sorted(reads) == sorted(meta[0] for meta in universe.values())
    assert len(reads) == len(set(reads)) == 4
    assert state["done"] == state["success"] == 4
    assert state["errors"] == 0
    assert "readers=2" in state["status_text"]


def test_source_readers_default_to_two_and_do_not_scale_with_fleet(monkeypatch):
    from services import converge_run

    monkeypatch.delenv("AISMART_SOURCE_READ_WORKERS", raising=False)
    monkeypatch.setenv("AISMART_GPU_PROCESS_WORKER_URLS", ",".join(
        f"https://worker-{index}" for index in range(12)
    ))
    assert converge_run._source_reader_count() == 2


def test_read_once_serializes_shared_cuda_search_inference(monkeypatch):
    from services import converge_run

    universe = {
        fid: (rf"X:\\photos\\{fid:03d}.jpg", f"folder/{fid:03d}.jpg", ".jpg", "image")
        for fid in range(1, 5)
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    active = {"now": 0, "max": 0}
    active_lock = threading.Lock()

    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "4")
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")
    monkeypatch.setattr(converge_run, "_nvidia_memory_used_mb", lambda: 500)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)

    prepare_barrier = threading.Barrier(4, timeout=3)
    prepared_threads = set()
    vram_checks = []

    def prepare(_engine, source):
        with active_lock:
            prepared_threads.add(threading.get_ident())
        prepare_barrier.wait()
        return source

    def fake_encode(_engine, _data):
        with active_lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        time.sleep(0.03)
        with active_lock:
            active["now"] -= 1
        return np.array([1., 1.0], dtype=np.float32)

    monkeypatch.setattr(converge_run, "_prepare_search_tensor", prepare)
    monkeypatch.setattr(converge_run, "_nvidia_memory_used_mb", lambda: vram_checks.append(1) or 500)
    monkeypatch.setattr(converge_run, "_forward_search_tensor", fake_encode)
    monkeypatch.setattr(
        converge_run, "_append_search_features",
        lambda paths, features, path_to_file_id, search_sig: set(paths),
    )

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids=set(universe),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=4,
    )

    assert active["max"] == 1
    assert len(prepared_threads) == 4
    assert len(vram_checks) == 1  # coalesced, not one nvidia-smi process per image
    assert state["success"] == 4
    assert state["errors"] == 0


def test_remote_search_batches_run_two_workers_concurrently_and_preserve_order(monkeypatch):
    from services import converge_run, gpu_remote_inference

    universe = {
        fid: (rf"X:\\photos\\{fid}.jpg", f"folder/{fid}.jpg", ".jpg", "image")
        for fid in range(1, 5)
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    barrier = threading.Barrier(2)
    active = {"now": 0, "max": 0}
    lock = threading.Lock()
    requested = []
    committed = []

    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "4")
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(
        converge_run, "_read_original_bytes",
        lambda path: bytes([int(os.path.splitext(os.path.basename(path))[0])]),
    )
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)

    def fake_infer(payloads, workloads):
        assert workloads == ["search"]
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            requested.append([payload[0] for payload in payloads])
        barrier.wait(timeout=2)
        time.sleep(0.02)
        with lock:
            active["now"] -= 1
        return [{"search": {"file_id": payload[0]}} for payload in payloads]

    def fake_decode(value):
        vector = np.zeros(1152, dtype=np.float32)
        vector[0] = float(value["file_id"])
        return vector

    def fake_append(paths, features, path_to_file_id, search_sig):
        assert search_sig == "search-sig"
        pairs = [
            (path_to_file_id[path], int(feature[0]))
            for path, feature in zip(paths, features)
        ]
        committed.append(pairs)
        return set(paths)

    monkeypatch.setattr(gpu_remote_inference, "infer_batch", fake_infer)
    monkeypatch.setattr(gpu_remote_inference, "decode_embedding", fake_decode)
    monkeypatch.setattr(converge_run, "_append_search_features", fake_append)

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids=set(universe),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=2,
    )

    assert active["max"] == 2
    assert sorted(len(batch) for batch in requested) == [2, 2]
    assert sorted(fid for batch in requested for fid in batch) == [1, 2, 3, 4]
    assert all(expected == actual for batch in committed for expected, actual in batch)
    assert state["done"] == state["success"] == 4
    assert state["errors"] == 0


def test_remote_search_keeps_four_batches_in_flight(monkeypatch):
    from services import converge_run, gpu_remote_inference

    universe = {
        fid: (rf"X:\\photos\\{fid}.jpg", f"folder/{fid}.jpg", ".jpg", "image")
        for fid in range(1, 9)
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    barrier = threading.Barrier(4)
    active = {"now": 0, "max": 0}
    lock = threading.Lock()
    requested = []

    monkeypatch.setenv("AISMART_SOURCE_READ_WORKERS", "2")
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "4")
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)

    def fake_infer(payloads, workloads):
        assert workloads == ["search"]
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            requested.append(len(payloads))
        barrier.wait(timeout=2)
        with lock:
            active["now"] -= 1
        return [{"search": {"file_id": payload[0]}} for payload in payloads]

    def fake_decode(value):
        vector = np.zeros(1152, dtype=np.float32)
        vector[0] = float(value["file_id"])
        return vector

    monkeypatch.setattr(gpu_remote_inference, "infer_batch", fake_infer)
    monkeypatch.setattr(gpu_remote_inference, "decode_embedding", fake_decode)
    monkeypatch.setattr(
        converge_run, "_append_search_features",
        lambda paths, features, path_to_file_id, search_sig: set(paths),
    )

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids=set(universe),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=2,
    )

    assert active["max"] == 4
    assert sorted(requested) == [2, 2, 2, 2]
    assert state["done"] == state["success"] == 8
    assert state["errors"] == 0


def test_remote_search_caps_batches_at_64_and_commits_tail(monkeypatch):
    from services import converge_run, gpu_remote_inference

    universe = {
        fid: (rf"X:\\photos\\{fid}.jpg", f"folder/{fid}.jpg", ".jpg", "image")
        for fid in range(1, 66)
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    requested = []
    committed = []
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"generated")
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)

    def fake_infer(payloads, workloads):
        requested.append(len(payloads))
        return [{"search": {"ok": True}} for _ in payloads]

    monkeypatch.setattr(gpu_remote_inference, "infer_batch", fake_infer)
    monkeypatch.setattr(
        gpu_remote_inference, "decode_embedding",
        lambda value: np.ones(1152, dtype=np.float32),
    )
    monkeypatch.setattr(
        converge_run, "_append_search_features",
        lambda paths, features, path_to_file_id, search_sig:
            committed.append(len(paths)) or set(paths),
    )

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids=set(universe),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=65,
    )

    assert sorted(requested) == [1, 64]
    assert sorted(committed) == [1, 64]
    assert state["done"] == state["success"] == 65
    assert state["errors"] == 0


def test_remote_search_batch_failure_writes_no_features_and_stops(monkeypatch):
    from services import converge_run, gpu_remote_inference, signature_store

    universe = {
        fid: (rf"X:\\photos\\{fid}.jpg", f"folder/{fid}.jpg", ".jpg", "image")
        for fid in (1, 2)
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    failures = []
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"generated")
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)
    monkeypatch.setattr(
        gpu_remote_inference, "infer_batch",
        lambda payloads, workloads: (_ for _ in ()).throw(RuntimeError("routes exhausted")),
    )
    monkeypatch.setattr(
        converge_run, "_append_search_features",
        lambda *args: pytest.fail("failed inference batch must not persist"),
    )
    monkeypatch.setattr(
        signature_store, "record_failures_batch",
        lambda rows: failures.extend(rows),
    )

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids=set(universe),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=2,
    )

    assert len(failures) == 2
    assert state["done"] == state["errors"] == 2
    assert state["success"] == 0
    assert state["fatal_error"]["error_code"] == "search_remote_batch_failed"


def test_remote_search_commit_failure_stops_without_signatures(monkeypatch):
    from services import converge_run, gpu_remote_inference, signature_store

    universe = {
        fid: (rf"X:\\photos\\{fid}.jpg", f"folder/{fid}.jpg", ".jpg", "image")
        for fid in (1, 2)
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"generated")
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)
    monkeypatch.setattr(
        gpu_remote_inference, "infer_batch",
        lambda payloads, workloads: [{"search": {"ok": True}} for _ in payloads],
    )
    monkeypatch.setattr(
        gpu_remote_inference, "decode_embedding",
        lambda value: np.ones(1152, dtype=np.float32),
    )
    monkeypatch.setattr(
        converge_run, "_append_search_features",
        lambda *args: (_ for _ in ()).throw(RuntimeError("parquet write failed")),
    )
    monkeypatch.setattr(signature_store, "record_failures_batch", lambda rows: None)

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids=set(universe),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=2,
    )

    assert state["done"] == state["errors"] == 2
    assert state["success"] == 0
    assert state["fatal_error"]["error_code"] == "search_batch_commit_failed"


def test_read_once_stops_before_cuda_forward_when_vram_limit_is_reached(monkeypatch):
    from services import converge_run

    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {1: (r"X:\\photos\\001.jpg", "folder/001.jpg", ".jpg", "image")}
    monkeypatch.setenv("AISMART_SEARCH_VRAM_LIMIT_MB", "7000")
    monkeypatch.setattr(converge_run, "_nvidia_memory_used_mb", lambda: 7000)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")
    monkeypatch.setattr(converge_run, "_forward_search_tensor", lambda *args: pytest.fail("CUDA forward"))
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)

    converge_run._run_read_once_fanout(
        [1], universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids={1},
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert state["fatal_error"]["error_code"] == "gpu_vram_limit_exceeded"


def test_missing_declared_model_never_encodes_or_persists_fallback_vectors(monkeypatch):
    from services import converge_run
    from services.image_search import SearchModelUnavailable

    def missing():
        raise SearchModelUnavailable('Configured CLIP weights are unavailable')

    state = {'running': True, 'done': 0, 'success': 0, 'errors': 0}
    universe = {1: ('fake.jpg', 'fake.jpg', '.jpg', 'image')}
    monkeypatch.setattr(converge_run, '_encoding_search_engine', missing)
    monkeypatch.setattr(converge_run, '_read_original_bytes', lambda path: b'jpeg-bytes')
    monkeypatch.setattr(converge_run, '_forward_search_tensor', lambda *args: pytest.fail('no model forward'))
    monkeypatch.setattr(converge_run, '_append_search_features', lambda *args, **kw: pytest.fail('no index write'))
    monkeypatch.setattr(converge_run.os.path, 'isfile', lambda path: True)
    monkeypatch.setattr(converge_run.os.path, 'getsize', lambda path: 1024)
    converge_run._run_read_once_fanout(
        [1], universe, state, thumbnail_ids=set(), face_ids=set(), search_ids={1},
        thumb_sig='thumb-sig', face_sig='face-sig', search_sig='search-sig',
    )
    assert state['success'] == 0
    assert state['fatal_error']['error_code'] == 'search_model_unavailable'
    assert 'weights' in state['fatal_error']['message']


def test_persistent_search_index_streams_committed_parts_and_recovers(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from services import search_index_store

    parquet_path = str(tmp_path / "索引目录" / "features.parquet")
    parts_dir = parquet_path + ".parts"
    os.makedirs(parts_dir)
    for offset in (0, 2):
        pq.write_table(pa.table({
            "file_id": [offset + 1, offset + 2],
            "generation_signature": ["sig", "sig"],
            "feature_vector": [
                np.array([1.0, 0.0], dtype=np.float32).tobytes(),
                np.array([0.0, 1.0], dtype=np.float32).tobytes(),
            ],
        }), os.path.join(parts_dir, f"part-{offset}.parquet"))

    index, manifest = search_index_store.build_or_resume(
        parquet_path, "sig", checkpoint_rows=2,
    )
    loaded, loaded_manifest = search_index_store.load_current_index(parquet_path, "sig")

    assert index.ntotal == 4
    assert manifest["vector_count"] == 4
    assert loaded.ntotal == 4
    assert loaded_manifest["indexed_parts"] == manifest["indexed_parts"]


def test_persistent_search_index_rebuilds_latest_feature_without_duplicate_ids(tmp_path):
    import faiss
    import pyarrow as pa
    import pyarrow.parquet as pq
    from services import search_index_store

    parquet_path = str(tmp_path / "latest-wins" / "features.parquet")
    parts_dir = parquet_path + ".parts"
    os.makedirs(parts_dir)

    def write_part(name, ids, vectors):
        pq.write_table(pa.table({
            "file_id": ids,
            "generation_signature": ["sig"] * len(ids),
            "feature_vector": [
                np.asarray(vector, dtype=np.float32).tobytes() for vector in vectors
            ],
        }), os.path.join(parts_dir, name))

    write_part("part-1.parquet", [1, 2], [[1.0, 0.0], [0.0, 1.0]])
    first, _manifest = search_index_store.build_or_resume(parquet_path, "sig")
    assert first.ntotal == 2

    write_part("part-2.parquet", [1], [[-1.0, 0.0]])
    index, manifest = search_index_store.build_or_resume(parquet_path, "sig")
    ids = faiss.vector_to_array(index.id_map).astype("int64", copy=False).tolist()
    _distances, neighbors = index.search(
        np.asarray([[-1.0, 0.0]], dtype=np.float32), 1
    )

    assert index.ntotal == 2
    assert sorted(ids) == [1, 2]
    assert int(neighbors[0, 0]) == 1
    assert manifest["dedupe_policy"] == "latest_part_wins_v1"


def test_read_once_reader_prefetches_ahead_of_blocked_workers_by_default(monkeypatch):
    from services import converge_run

    reads = []
    first_worker_started = threading.Event()
    release_worker = threading.Event()
    universe = {
        fid: (rf"X:\photos\{fid:03d}.jpg", f"folder/{fid:03d}.jpg", ".jpg", "image")
        for fid in range(1, 65)
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}

    monkeypatch.delenv("AISMART_SOURCE_PREFETCH_FILES", raising=False)
    monkeypatch.delenv("AISMART_SOURCE_PREFETCH_MB", raising=False)
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "1")

    def fake_read(path):
        reads.append(path)
        return b"jpeg-bytes"

    def blocked_thumb(fid, meta, file_bytes, thumb_sig):
        first_worker_started.set()
        release_worker.wait(timeout=5)
        return True

    monkeypatch.setattr(converge_run, "_read_original_bytes", fake_read)
    monkeypatch.setattr(converge_run, "_fanout_thumbnail_from_bytes", blocked_thumb)
    monkeypatch.setattr(converge_run, "_face_service_available", lambda: True)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)

    run_thread = threading.Thread(
        target=converge_run._run_read_once_fanout,
        args=(
            list(universe.keys()), universe, state,
            set(universe.keys()), set(), set(),
            "thumb-sig", "face-sig", "search-sig",
        ),
    )
    run_thread.start()
    try:
        assert first_worker_started.wait(timeout=2)
        deadline = time.time() + 2
        while len(reads) < len(universe) and time.time() < deadline:
            time.sleep(0.01)
        assert len(reads) == len(universe)
    finally:
        release_worker.set()
        run_thread.join(timeout=5)

    assert not run_thread.is_alive()


def test_read_once_defaults_bound_raw_source_memory(monkeypatch):
    from services import converge_run

    monkeypatch.delenv("AISMART_SOURCE_PREFETCH_FILES", raising=False)
    monkeypatch.delenv("AISMART_SOURCE_PREFETCH_MB", raising=False)

    assert converge_run._source_prefetch_count() == 256
    assert converge_run._source_prefetch_bytes() == 512 * 1024 * 1024


def test_read_ahead_reservation_blocks_before_reading_next_file(monkeypatch):
    from services import converge_run

    reads = []
    worker_started = threading.Event()
    release_worker = threading.Event()
    universe = {
        1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\photos\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}

    monkeypatch.setenv("AISMART_SOURCE_PREFETCH_FILES", "8")
    monkeypatch.setenv("AISMART_SOURCE_PREFETCH_MB", "1")
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "1")
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024 * 1024)

    def fake_read(path):
        reads.append(path)
        return b"x" * (1024 * 1024)

    def blocked_thumb(fid, meta, file_bytes, thumb_sig):
        worker_started.set()
        release_worker.wait(timeout=5)
        return True

    monkeypatch.setattr(converge_run, "_read_original_bytes", fake_read)
    monkeypatch.setattr(converge_run, "_fanout_thumbnail_from_bytes", blocked_thumb)
    monkeypatch.setattr(converge_run, "_face_service_available", lambda: True)

    run_thread = threading.Thread(
        target=converge_run._run_read_once_fanout,
        args=(
            [1, 2], universe, state,
            {1, 2}, set(), set(),
            "thumb-sig", "face-sig", "search-sig",
        ),
    )
    run_thread.start()
    try:
        assert worker_started.wait(timeout=2)
        time.sleep(0.1)
        assert reads == [r"X:\photos\001.jpg"]
    finally:
        release_worker.set()
        run_thread.join(timeout=5)

    assert not run_thread.is_alive()


def test_run_convergence_uses_read_once_fanout_mode(monkeypatch):
    from services import converge_run
    from services import convergence, signatures, signature_store

    captured = {}
    universe = {
        1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\photos\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }

    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: universe)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(converge_run, "_cluster_faces_for_updated_face_artifacts", lambda state: None)
    monkeypatch.setattr(converge_run, "_regen_thumbnails", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("legacy thumbnail path used")))
    monkeypatch.setattr(converge_run, "_run_face_dimension", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("legacy face path used")))
    monkeypatch.setattr(converge_run, "_run_search_dimension", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("legacy search path used")))

    def fake_current_signatures():
        return {
            "thumbnail": "thumb-sig", "tags_wd": "wd-sig", "tags_ram": "ram-sig",
            "color": "color-sig", "scene": "scene-sig", "search": "search-sig",
            "face": "face-sig", "llm": "llm-sig",
        }

    def fake_current_dependencies():
        return {}

    def fake_files_to_process(dimension, signature, universe_ids, scope, dep_stale_ids=None, ordered=True):
        assert scope == "all"
        return set(universe_ids)

    def fake_fanout(ordered_ids, fanout_universe, state, thumbnail_ids, face_ids, search_ids,
                    thumb_sig, face_sig, search_sig, **_kwargs):
        captured.update(
            ordered_ids=ordered_ids,
            thumbnail_ids=set(thumbnail_ids),
            face_ids=set(face_ids),
            search_ids=set(search_ids),
            thumb_sig=thumb_sig,
            face_sig=face_sig,
            search_sig=search_sig,
        )
        state["done"] += 6
        state["success"] += 6

    monkeypatch.setattr(signatures, "current_signatures", fake_current_signatures)
    monkeypatch.setattr(signatures, "current_dependencies", fake_current_dependencies)
    monkeypatch.setattr(convergence, "files_to_process", fake_files_to_process)
    monkeypatch.setattr(signature_store, "current_file_ids", lambda dimension, signature: set())
    monkeypatch.setattr(converge_run, "_run_read_once_fanout", fake_fanout)
    monkeypatch.setattr(
        converge_run, "_publish_search_commit_buffer",
        lambda _buffer, _universe, _signature: {"vector_count": 2},
    )
    from services import image_search
    fake_engine = type("FakeSearchEngine", (), {
        "release_model": lambda self: None,
        "build_persistent_index": lambda self, signature: {"vector_count": 2},
    })()
    monkeypatch.setattr(image_search, "get_search_engine", lambda: fake_engine)

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"thumbnail": "all", "face": "all", "search": "all"},
        read_order="path",
        source_read_mode="read-once-fanout",
    )

    assert captured["ordered_ids"] == [1, 2]
    assert captured["thumbnail_ids"] == {1, 2}
    assert captured["face_ids"] == {1, 2}
    assert captured["search_ids"] == {1, 2}
    assert captured["thumb_sig"] == "thumb-sig"
    assert captured["face_sig"] == "face-sig"
    assert captured["search_sig"] == "search-sig"


def test_run_convergence_read_once_fanout_does_not_precheck_all_search_files(monkeypatch):
    from services import converge_run
    from services import convergence, signatures, signature_store

    captured = {}
    universe = {
        1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\photos\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }

    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: universe)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: (_ for _ in ()).throw(
        AssertionError("read-once-fanout should not precheck search files with isfile() before fanout")
    ))
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(converge_run, "_cluster_faces_for_updated_face_artifacts", lambda state: None)
    monkeypatch.setattr(signatures, "current_signatures", lambda: {
        "thumbnail": "thumb-sig", "tags_wd": "wd-sig", "tags_ram": "ram-sig",
        "color": "color-sig", "scene": "scene-sig", "search": "search-sig",
        "face": "face-sig", "llm": "llm-sig",
    })
    monkeypatch.setattr(signatures, "current_dependencies", lambda: {})
    monkeypatch.setattr(convergence, "files_to_process", lambda dimension, signature, universe_ids, scope, dep_stale_ids=None, ordered=True: set(universe_ids))
    monkeypatch.setattr(signature_store, "current_file_ids", lambda dimension, signature: set())

    def fake_fanout(ordered_ids, fanout_universe, state, thumbnail_ids, face_ids, search_ids,
                    thumb_sig, face_sig, search_sig, **_kwargs):
        captured["ordered_ids"] = ordered_ids
        captured["search_ids"] = set(search_ids)
        state["done"] += 6
        state["success"] += 6

    monkeypatch.setattr(converge_run, "_run_read_once_fanout", fake_fanout)
    monkeypatch.setattr(
        converge_run, "_publish_search_commit_buffer",
        lambda _buffer, _universe, _signature: {"vector_count": 2},
    )
    from services import image_search
    fake_engine = type("FakeSearchEngine", (), {
        "release_model": lambda self: None,
        "build_persistent_index": lambda self, signature: {"vector_count": 2},
    })()
    monkeypatch.setattr(image_search, "get_search_engine", lambda: fake_engine)

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"thumbnail": "all", "face": "all", "search": "all"},
        read_order="path",
        source_read_mode="read-once-fanout",
    )

    assert captured["ordered_ids"] == [1, 2]
    assert captured["search_ids"] == {1, 2}


def test_run_convergence_migrates_legacy_search_manifest_without_reencoding(monkeypatch):
    from services import converge_run, convergence, search_index_store, signatures, signature_store

    expected_universe = {1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image")}
    universe = dict(expected_universe)
    captured = {}
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: universe)
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(
        converge_run, "_adopt_existing_artifacts_as_current_signatures", lambda *_args: None
    )
    monkeypatch.setattr(signatures, "current_signatures", lambda: {
        "thumbnail": "thumb-sig", "tags_wd": "wd-sig", "tags_ram": "ram-sig",
        "color": "color-sig", "scene": "scene-sig", "search": "search-sig",
        "face": "face-sig", "llm": "llm-sig",
    })
    monkeypatch.setattr(signatures, "current_dependencies", lambda: {})
    monkeypatch.setattr(convergence, "files_to_process", lambda *_args, **_kwargs: set())
    monkeypatch.setattr(signature_store, "current_file_ids", lambda *_args: {1})
    monkeypatch.setattr(
        search_index_store,
        "load_current_index",
        lambda *_args: (
            type('ExistingIndex', (), {'ntotal': 1})(),
            {
                "format": 1,
                "indexed_parts": ["test_features.parquet"],
                "vector_store": "test_features.parquet",
            },
        ),
    )
    monkeypatch.setattr(
        converge_run,
        "_run_read_once_fanout",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("legacy migration must not re-encode source media")
        ),
    )

    def fake_publish(buffer, publish_universe, signature):
        captured.update(
            stage=buffer.stage,
            universe=dict(publish_universe),
            signature=signature,
        )
        return {"vector_count": 1}

    monkeypatch.setattr(converge_run, "_publish_search_commit_buffer", fake_publish)
    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"search": "stale_missing"},
        read_order="path",
        source_read_mode="read-once-fanout",
    )

    assert captured == {
        "stage": None,
        "universe": expected_universe,
        "signature": "search-sig",
    }
    assert converge_run._state["search_index_vectors"] == 1


def test_run_convergence_limit_restricts_read_once_fanout_files(monkeypatch):
    from services import converge_run
    from services import convergence, signatures, signature_store

    captured = {}
    universe = {
        1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\photos\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }

    monkeypatch.setenv("AISMART_CONVERGE_LIMIT", "1")
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: universe)
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(converge_run, "_cluster_faces_for_updated_face_artifacts", lambda state: None)
    monkeypatch.setattr(signatures, "current_signatures", lambda: {
        "thumbnail": "thumb-sig", "tags_wd": "wd-sig", "tags_ram": "ram-sig",
        "color": "color-sig", "scene": "scene-sig", "search": "search-sig",
        "face": "face-sig", "llm": "llm-sig",
    })
    monkeypatch.setattr(signatures, "current_dependencies", lambda: {})
    monkeypatch.setattr(convergence, "files_to_process", lambda dimension, signature, universe_ids, scope, dep_stale_ids=None, ordered=True: set(universe_ids))
    monkeypatch.setattr(signature_store, "current_file_ids", lambda dimension, signature: set())
    monkeypatch.setattr(signature_store, "record_signatures_batch", lambda rows: None)

    def fake_fanout(ordered_ids, fanout_universe, state, thumbnail_ids, face_ids, search_ids,
                    thumb_sig, face_sig, search_sig, **_kwargs):
        captured.update(
            ordered_ids=ordered_ids,
            thumbnail_ids=set(thumbnail_ids),
            face_ids=set(face_ids),
            search_ids=set(search_ids),
        )
        _kwargs["search_commit_buffer"].accept([
            (1, "folder/001.jpg", np.array([1.0, 0.0], dtype=np.float32))
        ])
        state["done"] += 3
        state["success"] += 3

    monkeypatch.setattr(converge_run, "_run_read_once_fanout", fake_fanout)
    monkeypatch.setattr(
        converge_run, "_publish_search_commit_buffer",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("a limited search run must not publish a partial active index")
        ),
    )
    from services import image_search
    fake_engine = type("FakeSearchEngine", (), {
        "release_model": lambda self: None,
        "build_persistent_index": lambda self, signature: {"vector_count": 1},
    })()
    monkeypatch.setattr(image_search, "get_search_engine", lambda: fake_engine)

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"thumbnail": "all", "face": "all", "search": "all"},
        read_order="path",
        source_read_mode="read-once-fanout",
    )

    assert captured["ordered_ids"] == [1]
    assert captured["thumbnail_ids"] == {1}
    assert captured["face_ids"] == {1}
    assert captured["search_ids"] == {1}
    assert converge_run._state["search_stage_vectors"] == 1
    assert converge_run._state["search_index_vectors"] == 0


def test_read_once_fanout_skips_face_once_when_face_service_unavailable(monkeypatch):
    from services import converge_run

    universe = {
        10: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
    }
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}

    monkeypatch.setattr(converge_run, "_face_service_available", lambda: False)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: (_ for _ in ()).throw(AssertionError("face-only run should not read source bytes")))
    monkeypatch.setattr(converge_run, "_fanout_face_from_bytes", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("face worker should be skipped")))

    converge_run._run_read_once_fanout(
        [10], universe, state,
        thumbnail_ids=set(), face_ids={10}, search_ids=set(),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert state["done"] == 1
    assert state["success"] == 0
    assert state["errors"] == 1


def test_read_once_thumbnail_systemic_failure_stops_with_path_free_evidence(monkeypatch):
    from services import converge_run

    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {
        fid: (rf"X:\photos\{fid:03d}.jpg", f"folder/{fid:03d}.jpg", ".jpg", "image")
        for fid in range(1, 100)
    }
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "1")
    monkeypatch.setenv("AISMART_FANOUT_FAILURE_THRESHOLD", "25")
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")
    monkeypatch.setattr(
        converge_run, "_fanout_thumbnail_from_bytes",
        lambda *args: {"success": False, "error_code": "decode_or_encode_failed"},
    )

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(universe), face_ids=set(), search_ids=set(),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert state["fatal_error"] == {
        "dimension": "thumbnail", "error_code": "decode_or_encode_failed", "threshold": 25,
    }
    assert state["done"] == state["errors"] == 25
    assert state["success"] == 0
    assert state["error_summary"] == {"thumbnail": {"decode_or_encode_failed": 25}}
    assert all("path" not in sample for sample in state["error_samples"])


def test_read_once_thumbnail_terminal_decode_failure_is_persisted_without_abort(monkeypatch):
    from services import converge_run, signature_store

    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {
        fid: (rf"X:\\photos\\{fid:03d}.jpg", f"folder/{fid:03d}.jpg", ".jpg", "image")
        for fid in range(1, 31)
    }
    captured = []
    calls = []
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "1")
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"not-an-image")
    monkeypatch.setattr(
        converge_run, "_fanout_thumbnail_from_bytes",
        lambda *args: {"success": False, "error_code": "thumbnail_decode_failed"},
    )
    monkeypatch.setattr(
        signature_store, "record_failures_batch",
        lambda rows: (calls.append(list(rows)), captured.extend(rows)),
    )

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(universe), face_ids=set(), search_ids=set(),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert state.get("fatal_error") is None
    assert state["done"] == state["errors"] == len(universe)
    assert len(captured) == len(universe)
    assert {row["error_code"] for row in captured} == {"thumbnail_decode_failed"}
    assert {row["reason_key"] for row in captured} == {"image_payload_decode_failed"}
    assert len(calls) == 1


def test_read_once_thumbnail_checkpoints_terminal_failures_before_completion(monkeypatch):
    from services import converge_run, signature_store

    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {
        fid: (rf"X:\\photos\\{fid:03d}.jpg", f"folder/{fid:03d}.jpg", ".jpg", "image")
        for fid in range(1, 130)
    }
    calls = []
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "1")
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"not-an-image")
    monkeypatch.setattr(
        converge_run, "_fanout_thumbnail_from_bytes",
        lambda *args: {"success": False, "error_code": "thumbnail_decode_failed"},
    )
    monkeypatch.setattr(signature_store, "record_failures_batch", lambda rows: calls.append(list(rows)))

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(universe), face_ids=set(), search_ids=set(),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert [len(rows) for rows in calls] == [100, 29]


def test_read_once_thumbnail_success_is_counted_once_after_persistence(monkeypatch):
    from services import converge_run, signature_store

    size = 101
    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {
        fid: (rf"X:\\photos\\{fid:03d}.jpg", f"folder/{fid:03d}.jpg", ".jpg", "image")
        for fid in range(1, size + 1)
    }
    signature_batches = []
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "1")
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda _path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda _path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda _path: b"jpeg-bytes")
    monkeypatch.setattr(
        converge_run, "_fanout_thumbnail_from_bytes",
        lambda _fid, meta, _data, _sig: {
            "success": True, "relative_path": meta[1], "orig_width": 10, "orig_height": 10,
        },
    )
    monkeypatch.setattr(
        signature_store, "record_signatures_batch",
        lambda rows: signature_batches.append(list(rows)),
    )

    converge_run._run_read_once_fanout(
        list(universe), universe, state,
        thumbnail_ids=set(universe), face_ids=set(), search_ids=set(),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert [len(batch) for batch in signature_batches] == [100, 1]
    assert state["done"] == size
    assert state["success"] == size
    assert state["errors"] == 0


def test_stale_missing_thumbnail_skips_current_terminal_failures(monkeypatch):
    from services import converge_run, convergence, signature_store, signatures

    universe = {
        1: (r"X:\\photos\\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\\photos\\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }
    captured = {}
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: universe)
    monkeypatch.setattr(converge_run, "_thumbnail_present_file_ids", lambda _universe: set())
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(converge_run, "_audit_thumbnail_completion",
                        lambda _universe, _signature: ({"healthy": True}, "audit.json"))
    monkeypatch.setattr(signatures, "current_signatures", lambda: {
        "thumbnail": "thumb-sig", "tags_wd": "wd-sig", "tags_ram": "ram-sig",
        "color": "color-sig", "scene": "scene-sig", "search": "search-sig",
        "face": "face-sig", "llm": "llm-sig",
    })
    monkeypatch.setattr(signatures, "current_dependencies", lambda: {})
    monkeypatch.setattr(convergence, "files_to_process",
                        lambda *_args, **_kwargs: {1, 2})
    monkeypatch.setattr(signature_store, "current_file_ids", lambda *_args: set())
    monkeypatch.setattr(signature_store, "current_failure_file_ids", lambda *_args: {2})

    def fake_fanout(ordered_ids, _universe, state, thumbnail_ids, **_kwargs):
        captured["ordered_ids"] = ordered_ids
        captured["thumbnail_ids"] = set(thumbnail_ids)
        state["done"] += len(thumbnail_ids)
        state["success"] += len(thumbnail_ids)

    monkeypatch.setattr(converge_run, "_run_read_once_fanout", fake_fanout)
    converge_run._state["running"] = True

    converge_run.run_convergence(
        {"thumbnail": "stale_missing"}, source_read_mode="read-once-fanout"
    )

    assert captured["ordered_ids"] == [1]
    assert captured["thumbnail_ids"] == {1}


def test_stale_missing_tags_skip_current_terminal_thumbnail_dependencies(monkeypatch):
    from services import converge_run, convergence, signature_store, signatures

    universe = {
        1: (r"X:\\photos\\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\\photos\\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }
    captured = {"tags": {}}
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: universe)
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(signatures, "current_signatures", lambda: {
        "thumbnail": "thumb-sig", "tags_wd": "wd-sig", "tags_ram": "ram-sig",
        "color": "color-sig", "scene": "scene-sig", "search": "search-sig",
        "face": "face-sig", "llm": "llm-sig",
    })
    monkeypatch.setattr(signatures, "current_dependencies", lambda: {
        "tags_wd": "thumbnail", "tags_ram": "thumbnail",
    })
    monkeypatch.setattr(convergence, "files_to_process",
                        lambda *_args, **_kwargs: {1, 2})
    monkeypatch.setattr(signature_store, "current_file_ids", lambda *_args: set())
    monkeypatch.setattr(signature_store, "current_failure_file_ids", lambda *_args: {2})

    def fake_fanout(ordered_ids, _universe, state, thumbnail_ids, **_kwargs):
        captured["ordered_ids"] = ordered_ids
        captured["thumbnail_ids"] = set(thumbnail_ids)
        state["done"] += len(thumbnail_ids)
        state["success"] += len(thumbnail_ids)

    def fake_tags(dimension, file_ids, _universe, _state):
        captured["tags"][dimension] = list(file_ids)

    monkeypatch.setattr(converge_run, "_run_read_once_fanout", fake_fanout)
    monkeypatch.setattr(converge_run, "_run_tag_dimension", fake_tags)
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda _dimension: None)
    converge_run._state["running"] = True
    converge_run._state["fatal_error"] = None
    converge_run._state["known_terminal_failures"] = 0

    converge_run.run_convergence(
        {"tags_wd": "stale_missing", "tags_ram": "stale_missing"},
        source_read_mode="read-once-fanout",
    )

    assert captured["ordered_ids"] == [1]
    assert captured["thumbnail_ids"] == {1}
    assert captured["tags"] == {"tags_wd": [1], "tags_ram": [1]}
    assert converge_run._state["known_terminal_failures"] == 2


def test_read_once_thumbnail_batches_metadata_and_signatures(monkeypatch):
    from services import converge_run
    from services import initializer, signature_store

    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image")}
    captured = {}
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")
    monkeypatch.setattr(
        converge_run, "_fanout_thumbnail_from_bytes",
        lambda *args: {"relative_path": "folder/001.jpg", "success": True,
                       "orig_width": 10, "orig_height": 10, "error_code": ""},
    )
    monkeypatch.setattr(
        initializer, "_update_thumbnail_paths",
        lambda results: captured.setdefault("metadata", list(results)),
    )
    monkeypatch.setattr(
        signature_store, "record_signatures_batch",
        lambda rows: captured.setdefault("signatures", list(rows)),
    )

    converge_run._run_read_once_fanout(
        [1], universe, state,
        thumbnail_ids={1}, face_ids=set(), search_ids=set(),
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
    )

    assert state["done"] == state["success"] == 1
    assert state["errors"] == 0
    assert captured["metadata"][0]["relative_path"] == "folder/001.jpg"
    assert captured["signatures"] == [(1, "thumbnail", "thumb-sig")]


def test_read_once_search_commits_each_batch_before_reporting_success(monkeypatch):
    from services import converge_run

    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {
        fid: (rf"X:\\photos\\{fid}.jpg", f"folder/{fid}.jpg", ".jpg", "image")
        for fid in range(1, 4)
    }
    committed = []
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")
    monkeypatch.setattr(converge_run, "_forward_search_tensor", lambda *args: np.array([1.0, 0.0]))
    monkeypatch.setattr(
        converge_run, "_append_search_features",
        lambda paths, features, path_to_file_id, search_sig: committed.append(list(paths)) or set(paths),
    )

    converge_run._run_read_once_fanout(
        [1, 2, 3], universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids={1, 2, 3},
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=2,
    )

    assert [len(batch) for batch in committed] == [2, 1]
    assert state["success"] == state["done"] == 3
    assert state["errors"] == 0
    assert state["fanout_successes"]["search"] == 3


def test_read_once_search_commit_failure_stops_without_continuing(monkeypatch):
    from services import converge_run
    from services import signature_store

    state = {"running": True, "done": 0, "success": 0, "errors": 0,
             "current_dimension": "", "status_text": ""}
    universe = {
        fid: (rf"X:\\photos\\{fid}.jpg", f"folder/{fid}.jpg", ".jpg", "image")
        for fid in range(1, 4)
    }
    monkeypatch.setattr(converge_run.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(converge_run.os.path, "getsize", lambda path: 1024)
    monkeypatch.setattr(converge_run, "_read_original_bytes", lambda path: b"jpeg-bytes")
    monkeypatch.setattr(converge_run, "_forward_search_tensor", lambda *args: np.array([1.0, 0.0]))
    monkeypatch.setattr(
        converge_run, "_append_search_features",
        lambda *args: (_ for _ in ()).throw(RuntimeError("parquet write failed")),
    )
    monkeypatch.setattr(signature_store, "record_failures_batch", lambda rows: None)

    converge_run._run_read_once_fanout(
        [1, 2, 3], universe, state,
        thumbnail_ids=set(), face_ids=set(), search_ids={1, 2, 3},
        thumb_sig="thumb-sig", face_sig="face-sig", search_sig="search-sig",
        search_batch_size=2,
    )

    assert state["success"] == 0
    assert state["fatal_error"]["error_code"] == "search_batch_commit_failed"
    assert state["errors"] == 2


def test_search_recovery_accepts_only_signature_tagged_feature_parts(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from services import image_search

    parquet_path = tmp_path / "features.parquet"
    parts_dir = tmp_path / "features.parquet.parts"
    parts_dir.mkdir()
    pq.write_table(
        pa.table({
            "file_id": [7], "generation_signature": ["current"],
            "file_path": ["X:/photos/7.jpg"], "feature_vector": [b"vec"],
        }),
        parts_dir / "part-current.parquet",
    )
    pq.write_table(
        pa.table({"file_path": ["X:/photos/8.jpg"], "feature_vector": [b"vec"]}),
        parts_dir / "part-legacy.parquet",
    )

    monkeypatch.setattr(
        image_search,
        "_read_feature_dataframe",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("commit recovery must not concatenate every feature part")
        ),
    )

    assert image_search.feature_file_ids_for_signature("current", parquet_path) == {7}
    assert image_search.feature_file_ids_for_signature("other", parquet_path) == set()


def test_search_batch_commit_does_not_grow_the_builder_faiss_index(monkeypatch):
    from services import converge_run, image_search, signature_store

    captured = {}

    class FakeEngine:
        _model_type = "clip"

        def append_to_parquet(self, paths, features, file_ids=None, generation_signature=None):
            raise AssertionError("convergence must not create Parquet parts")

        def append_features(self, *args, **kwargs):
            raise AssertionError("full-library encoding must not retain every vector in FAISS")

    class FakeCommitBuffer:
        def accept(self, rows):
            captured["stage_rows"] = list(rows)
            return [(row[0], row[1]) for row in rows]

    monkeypatch.setattr(image_search, "get_search_engine", lambda: FakeEngine())
    monkeypatch.setattr(
        signature_store,
        "record_signatures_batch",
        lambda rows: captured.setdefault("rows", list(rows)),
    )

    flushed = converge_run._append_search_features(
        ["X:/photos/7.jpg"],
        [np.array([1.0, 0.0], dtype=np.float32)],
        {"X:/photos/7.jpg": 7},
        "search-sig",
        path_to_relative={"X:/photos/7.jpg": "folder/7.jpg"},
        commit_buffer=FakeCommitBuffer(),
    )

    assert flushed == {"X:/photos/7.jpg"}
    assert len(captured["stage_rows"]) == 1
    staged_id, staged_path, staged_vector = captured["stage_rows"][0]
    assert (staged_id, staged_path) == (7, "folder/7.jpg")
    assert np.array_equal(staged_vector, np.array([1.0, 0.0], dtype=np.float32))
    assert captured["rows"] == [(7, "search", "search-sig")]
