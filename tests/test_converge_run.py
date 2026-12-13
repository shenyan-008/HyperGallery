# PURPOSE: tests for services/converge_run.py — the 1d selective convergence EXECUTOR (the piece
#          whose absence made the first 1b attempt unable to clear conflicts). Generators are
#          monkeypatched (no real decode/GPU); the tests assert the orchestration: loop closes,
#          the thumbnail-before-tags dependency regenerates prerequisite thumbnails, overwrite is
#          passed, and progress accounting reaches done==total even with on-disk-missing files.
# WHEN: run when changing converge_run.py.
# MAINTAIN: keep the monkeypatched generator signatures in sync with the real ones.
# DO NOT: hit real models / real files here.
import os
import sqlite3
import pytest
import sys
from types import SimpleNamespace


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(tmp_path / "sig.db"))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(tmp_path / "thumb_sig.db"),
        "tags_wd": str(tmp_path / "tag_sig.db"),
        "tags_ram": str(tmp_path / "tag_sig.db"),
        "scene": str(tmp_path / "tag_sig.db"),
        "face": str(tmp_path / "face_sig.db"),
        "search": str(tmp_path / "search_sig.db"),
        "color": str(tmp_path / "color_sig.db"),
    })

    from services import converge_run, gpu_remote_inference, ondemand_pipeline, thumb_store
    monkeypatch.setattr(thumb_store, 'get_thumb_store', lambda: SimpleNamespace())
    monkeypatch.setattr(ondemand_pipeline, '_prepare_local_tag_input',
                        lambda *args, **kwargs: SimpleNamespace(close=lambda: None), raising=False)
    converge_run._state.update(running=False, total=0, done=0, success=0, errors=0,
                               current_dimension='', status_text='', per_dimension={},
                               already_done=0, total_work=0, total_files=0, pending_total=0,
                               dimension_done={}, dimension_pending={},
                               thumb_prereq=0, consistency_ok=None, audit_report='', consistency={})
    converge_run._state.update(
        fatal_error=None,
        known_terminal_failures=0,
        scene_telemetry_events=[],
    )
    # stub the post-run cleanup (VRAM unload + cache invalidation import torch/onnx/routes,
    # which a unit test must not load).
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(converge_run, "_cluster_faces_for_updated_face_artifacts", lambda state: None)
    monkeypatch.setattr(
        gpu_remote_inference, "recommended_queue_depth", lambda _workloads=None: 4
    )
    monkeypatch.setattr(
        converge_run,
        "_audit_face_completion",
        lambda universe_ids, current_signature: ({"healthy": True}, "audit.json"),
    )
    monkeypatch.setattr(
        converge_run,
        "_audit_thumbnail_completion",
        lambda universe, current_signature: ({"healthy": True}, "thumb-audit.json"),
    )
    monkeypatch.setattr(
        converge_run,
        "_thumbnail_present_file_ids",
        lambda universe: {int(file_id) for file_id in universe},
    )
    yield


def _universe(monkeypatch, ids):
    from services import converge_run
    uni = {i: (f"/fake/{i}.jpg", f"{i}.jpg", ".jpg", "image") for i in ids}
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: dict(uni))
    return uni


def _patch_thumb(monkeypatch, on_disk=lambda p: True, record_calls=None):
    """Fake thumbnail generation that 'succeeds' (so _regen_thumbnails records the current sig)."""
    import services.thumbnail, services.initializer
    def fake_batch(records, progress_callback=None, overwrite=False, should_cancel=None):
        assert overwrite is True, "convergence MUST overwrite to replace STALE thumbnails"
        if record_calls is not None:
            record_calls.extend(r["relative_path"] for r in records)
        return [{"relative_path": r["relative_path"], "success": True,
                 "orig_width": 1, "orig_height": 1} for r in records]
    monkeypatch.setattr(services.thumbnail, "generate_thumbnails_batch", fake_batch)
    monkeypatch.setattr(services.initializer, "_update_thumbnail_paths", lambda results: None)
    monkeypatch.setattr(os.path, "isfile", on_disk)


def test_thumbnail_loop_closes(monkeypatch):
    from services import converge_run, signatures, signature_store, impact
    cur = signatures.current_signatures()
    _universe(monkeypatch, [1, 2, 3])
    signature_store.record_signature(1, "thumbnail", "OLD")   # STALE
    signature_store.record_signature(2, "thumbnail", "OLD")   # STALE
    # file 3 has no row → MISSING
    _patch_thumb(monkeypatch)

    converge_run._state['running'] = True
    converge_run.run_convergence({"thumbnail": "stale_missing"})

    r = impact.impact_for_dimension("thumbnail", cur["thumbnail"], {1, 2, 3})
    assert r == {"total": 3, "current": 3, "stale": 0, "missing": 0}


def test_thumbnail_signature_without_entity_is_pending(monkeypatch):
    from services import converge_run, signatures, signature_store

    _universe(monkeypatch, [1])
    signature_store.record_signature(1, "thumbnail", signatures.thumbnail_signature())
    monkeypatch.setattr(converge_run, "_thumbnail_present_file_ids", lambda universe: set())
    captured = []
    monkeypatch.setattr(
        converge_run,
        "_regen_thumbnails",
        lambda ids, *args: captured.extend(ids),
    )
    converge_run._state["running"] = True
    converge_run.run_convergence({"thumbnail": "stale_missing"})
    assert captured == [1]


def test_stale_missing_uses_current_thumbnail_signature_and_face_scan(monkeypatch, tmp_path):
    import config
    import services.convergence
    from services import converge_run, signatures, signature_store
    from services.thumb_store import make_thumbnail_key

    _universe(monkeypatch, [1, 2])
    cur = signatures.current_signatures()
    signature_store.record_signature(1, "thumbnail", cur["thumbnail"])

    thumb_db = tmp_path / "thumbs.db"
    faces_db = tmp_path / "faces.db"
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", str(thumb_db))
    monkeypatch.setattr(config, "FACES_DB_PATH", str(faces_db))

    conn = sqlite3.connect(str(thumb_db))
    try:
        conn.execute("CREATE TABLE thumbnails (key TEXT PRIMARY KEY, data BLOB NOT NULL, mime_type TEXT NOT NULL, size INTEGER NOT NULL DEFAULT 0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
        conn.execute("INSERT INTO thumbnails (key, data, mime_type, size) VALUES (?,?,?,?)",
                     (make_thumbnail_key("1.jpg"), b"x", "image/avif", 1))
        conn.commit()
    finally:
        conn.close()

    conn = sqlite3.connect(str(faces_db))
    try:
        conn.execute("CREATE TABLE faces (id INTEGER PRIMARY KEY AUTOINCREMENT, file_id INTEGER NOT NULL)")
        conn.execute("INSERT INTO faces (file_id) VALUES (2)")
        conn.execute("CREATE TABLE face_scans (file_id INTEGER PRIMARY KEY, signature TEXT NOT NULL, face_count INTEGER NOT NULL, updated_at REAL NOT NULL)")
        conn.executemany(
            "INSERT INTO face_scans VALUES (?,?,?,?)",
            [(1, cur["face"], 0, 1.0), (2, cur["face"], 1, 1.0)],
        )
        conn.commit()
    finally:
        conn.close()

    seen = {}

    def fake_files_to_process(dimension, current_sig, universe_ids, scope, dep_stale_ids=None, ordered=True):
        seen[dimension] = {
            "scope": scope,
            "present": signature_store.present_file_ids(dimension) & set(universe_ids),
            "current_sig": current_sig,
        }
        return []

    monkeypatch.setattr(services.convergence, "files_to_process", fake_files_to_process)

    converge_run._state["running"] = True
    converge_run.run_convergence({"thumbnail": "stale_missing", "face": "stale_missing"})

    assert signature_store.get_signature(1, "thumbnail") == cur["thumbnail"]
    assert signature_store.get_signature(2, "face") == cur["face"]
    assert seen["thumbnail"]["present"] == {1}
    state = converge_run.get_state()
    assert state["total_files"] == 2
    assert state["total_work"] == 4
    assert state["already_done"] == 4
    assert state["dimension_done"] == {"thumbnail": 2, "face": 2}


def test_face_rows_without_scan_are_pending(monkeypatch, tmp_path):
    import config
    from services import converge_run

    _universe(monkeypatch, [1])
    faces_db = tmp_path / "faces.db"
    monkeypatch.setattr(config, "FACES_DB_PATH", str(faces_db))
    conn = sqlite3.connect(str(faces_db))
    try:
        conn.execute("CREATE TABLE faces (id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL)")
        conn.execute("CREATE TABLE face_scans (file_id INTEGER PRIMARY KEY, signature TEXT NOT NULL, face_count INTEGER NOT NULL, updated_at REAL NOT NULL)")
        conn.execute("INSERT INTO faces VALUES (1,1)")
        conn.commit()
    finally:
        conn.close()
    captured = []
    monkeypatch.setattr(converge_run, "_run_face_dimension", lambda ids, *args: captured.extend(ids))
    converge_run._state["running"] = True
    converge_run.run_convergence({"face": "stale_missing"})
    assert captured == [1]
    assert converge_run.get_state()["already_done"] == 0


def test_face_audit_marks_finished_inconsistent(monkeypatch, tmp_path):
    import config
    from services import converge_run, face_progress, signatures

    _universe(monkeypatch, [1])
    faces_db = tmp_path / "faces.db"
    monkeypatch.setattr(config, "FACES_DB_PATH", str(faces_db))
    face_progress.mark_scanned(1, signatures.face_signature(), 0)
    monkeypatch.setattr(
        converge_run,
        "_audit_face_completion",
        lambda *args: ({"healthy": False, "current_universe": {"missing_current_scans": 1}}, "bad.json"),
    )
    converge_run._state["running"] = True
    converge_run.run_convergence({"face": "stale_missing"})
    state = converge_run.get_state()
    assert state["consistency_ok"] is False
    assert "finished but inconsistent" in state["status_text"]


def test_progress_state_reports_database_completed_work(monkeypatch, tmp_path):
    import config
    import services.convergence
    from services import converge_run, signatures, signature_store

    _universe(monkeypatch, [1, 2])
    thumb_db = tmp_path / "thumbs.db"
    faces_db = tmp_path / "faces.db"
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", str(thumb_db))
    monkeypatch.setattr(config, "FACES_DB_PATH", str(faces_db))
    conn = sqlite3.connect(str(faces_db))
    try:
        conn.execute("CREATE TABLE faces (id INTEGER PRIMARY KEY AUTOINCREMENT, file_id INTEGER NOT NULL)")
        conn.commit()
    finally:
        conn.close()

    cur = signatures.current_signatures()
    signature_store.record_signature(1, "thumbnail", cur["thumbnail"])
    signature_store.record_signature(2, "face", cur["face"])

    def fake_files_to_process(dimension, current_sig, universe_ids, scope, dep_stale_ids=None, ordered=True):
        present = signature_store.present_file_ids(dimension) & set(universe_ids)
        return [fid for fid in universe_ids if fid not in present]

    monkeypatch.setattr(services.convergence, "files_to_process", fake_files_to_process)
    monkeypatch.setattr(converge_run, "_regen_thumbnails", lambda *args, **kwargs: None)
    monkeypatch.setattr(converge_run, "_run_face_dimension", lambda *args, **kwargs: None)

    converge_run._state["running"] = True
    converge_run.run_convergence({"thumbnail": "stale_missing", "face": "stale_missing"})

    state = converge_run.get_state()
    assert state["total_files"] == 2
    assert state["total_work"] == 4
    assert state["already_done"] == 1
    assert state["total"] == 3
    assert state["dimension_done"] == {"thumbnail": 1, "face": 0}
    assert state["dimension_pending"] == {"thumbnail": 1, "face": 2}


def test_stale_missing_adopts_zero_face_scan_artifacts(monkeypatch, tmp_path):
    import config
    import services.convergence
    from services import converge_run, face_progress, signatures, signature_store

    _universe(monkeypatch, [1])
    cur = signatures.current_signatures()

    faces_db = tmp_path / "faces.db"
    monkeypatch.setattr(config, "FACES_DB_PATH", str(faces_db))
    face_progress.mark_scanned(1, cur["face"], face_count=0)

    converge_run._state["running"] = True
    converge_run.run_convergence({"face": "stale_missing"})

    assert signature_store.get_signature(1, "face") == cur["face"]


def test_stale_missing_adopts_existing_search_artifacts(monkeypatch, tmp_path):
    import config
    import pyarrow as pa
    import pyarrow.parquet as pq
    import services.convergence
    from services import converge_run, signatures, signature_store

    universe = {
        1: (r"X:\photos\001.jpg", "folder/001.jpg", ".jpg", "image"),
        2: (r"X:\photos\002.jpg", "folder/002.jpg", ".jpg", "image"),
    }
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: dict(universe))
    cur = signatures.current_signatures()

    parquet_path = tmp_path / "f_features.parquet"
    monkeypatch.setattr(config, "ITOI_PARQUET_PATH", str(parquet_path))

    table = pa.table({
        "file_path": [r"X:\photos\001.jpg"],
        "feature_vector": [b"1234"],
        "model_name": ["clip"],
        "created_time": ["2026-07-09T00:00:00"],
    })
    pq.write_table(table, str(parquet_path))

    seen = {}

    def fake_files_to_process(dimension, current_sig, universe_ids, scope, dep_stale_ids=None, ordered=True):
        seen[dimension] = signature_store.present_file_ids(dimension) & set(universe_ids)
        return []

    monkeypatch.setattr(services.convergence, "files_to_process", fake_files_to_process)
    import services.search_index_store as search_index_store
    monkeypatch.setattr(search_index_store, "load_current_index", lambda *_args: (object(), {}))

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"search": "stale_missing"}, source_read_mode="read-once-fanout"
    )

    assert signature_store.get_signature(1, "search") is None
    assert seen["search"] == set()


def test_zero_work_search_rebuilds_index_with_stale_dedupe_policy(monkeypatch):
    from services import converge_run, image_search, search_index_store

    _universe(monkeypatch, [])
    monkeypatch.setattr(
        search_index_store,
        "load_current_index",
        lambda *_args: (object(), {"dedupe_policy": "legacy"}),
    )

    builds = []

    class FakeSearchEngine:
        def release_model(self):
            pass

        def build_persistent_index(self, signature):
            builds.append(signature)
            return {"vector_count": 3967}

    monkeypatch.setattr(image_search, "get_search_engine", lambda: FakeSearchEngine())

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"search": "stale_missing"}, source_read_mode="read-once-fanout"
    )

    assert len(builds) == 1
    assert converge_run._state["search_index_vectors"] == 3967


def test_run_convergence_applies_pipeline_source_overrides(monkeypatch):
    from services import converge_run, signatures, processing_settings as ps

    _universe(monkeypatch, [])
    seen = {}

    def fake_signatures():
        seen["search_source"] = ps.get_dimension_input_source("search")
        return {dim: "sig" for dim in converge_run.DIMENSIONS}

    monkeypatch.setattr(signatures, "current_signatures", fake_signatures)
    monkeypatch.setattr(signatures, "current_dependencies", lambda: {})

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"search": "stale_missing"},
        pipeline_overrides={"search": {"source": "thumbnail"}},
    )

    assert seen["search_source"] == "thumbnail"
    assert ps.get_dimension_input_source("search") == "original"


def test_tag_convergence_regenerates_prerequisite_thumbnail(monkeypatch):
    """tags=stale chosen, thumbnail NOT chosen, but the tag target's thumbnail is not current →
    the executor must regenerate that thumbnail FIRST (spec §7.0) so tags read a current thumb."""
    from services import converge_run, signatures, signature_store
    _universe(monkeypatch, [1])
    signature_store.record_signature(1, "tags_wd", "OLD")     # tag STALE
    signature_store.record_signature(1, "thumbnail", "OLD")   # thumbnail NOT current
    regen = []
    _patch_thumb(monkeypatch, record_calls=regen)

    wd_calls = []
    import services.ondemand_pipeline
    def fake_wd(fid, path, overwrite=False, **_kwargs):
        wd_calls.append((fid, overwrite))
        signature_store.record_signature(fid, "tags_wd", signatures.tags_wd_signature())
    monkeypatch.setattr(services.ondemand_pipeline, "_run_wd_tagger", fake_wd)

    converge_run._state['running'] = True
    converge_run.run_convergence({"tags_wd": "stale"})

    assert "1.jpg" in regen                      # prerequisite thumbnail regenerated
    assert wd_calls == [(1, True)]               # re-tagged with overwrite=True
    assert converge_run.get_state()["thumb_prereq"] == 1


def test_remote_tag_dimension_batches_inference_and_persistence(monkeypatch):
    from services import converge_run, gpu_remote_inference
    import services.ondemand_pipeline as pipeline

    state = {'running': True, 'done': 0, 'success': 0, 'errors': 0}
    universe = {
        index: (f"{index}.jpg", f"folder/{index}.jpg", ".jpg", "image")
        for index in range(1, 4)
    }
    loaded = []
    batches = []
    writes = []
    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: True)
    monkeypatch.setattr(
        pipeline, '_load_tagging_image',
        lambda file_id, *_args, **kwargs: loaded.append(
            (file_id, kwargs.get('relative_path'))
        ) or (f'image-{file_id}', 'thumbnail_hits'),
    )
    def fake_remote_batch(images, workload, timing_sink=None):
        batches.append((list(images), workload))
        if timing_sink is not None:
            timing_sink({
                'route_wait': 1.0,
                'http': 2.0,
                'worker_gpu': 3.0,
            })
        return [[('tag', 0.9)] for _ in images]

    monkeypatch.setattr(pipeline, '_remote_tag_pairs_batch', fake_remote_batch)
    def fake_persist(dimension, items, timing_sink=None):
        writes.append((dimension, list(items)))
        if timing_sink is not None:
            timing_sink({
                'tag_lookup_ms': 1.25,
                'unchanged_files': 2,
                'rewritten_files': 1,
            })

    monkeypatch.setattr(pipeline, '_persist_remote_tag_batch', fake_persist)

    converge_run._run_tag_dimension('tags_wd', [1, 2, 3], universe, state)

    assert loaded == [
        (1, 'folder/1.jpg'), (2, 'folder/2.jpg'), (3, 'folder/3.jpg'),
    ]
    assert len(batches) == 1
    assert batches[0][1] == 'wd'
    assert batches[0][0][:3] == ['image-1', 'image-2', 'image-3']
    assert len(batches[0][0]) == 32
    assert batches[0][0][3:] == ['image-3'] * 29
    assert writes == [('tags_wd', [
        (1, [('tag', 0.9)]),
        (2, [('tag', 0.9)]),
        (3, [('tag', 0.9)]),
    ])]
    assert state['done'] == state['success'] == 3
    assert state['errors'] == 0
    timings = state['tag_pipeline_timings']
    assert timings['prepare_batches'] == 1
    assert timings['prepare_items'] == 3
    assert timings['prepare_ms'] >= 0.0
    assert timings['inference_batches'] == 1
    assert timings['inference_items'] == 3
    assert timings['inference_ms'] >= 0.0
    assert timings['persistence_batches'] == 1
    assert timings['persistence_items'] == 3
    assert timings['persistence_ms'] >= 0.0
    assert timings['worker_timing_batches'] == 1
    assert timings['worker_route_wait_ms'] == 1.0
    assert timings['worker_http_ms'] == 2.0
    assert timings['worker_gpu_ms'] == 3.0
    assert timings['prepare_wait_batches'] >= 1
    assert timings['prepare_wait_ms'] >= 0.0
    assert timings['inference_wait_batches'] >= 1
    assert timings['inference_wait_ms'] >= 0.0
    assert timings['prepare_queue_peak'] >= 1
    assert timings['inference_queue_peak'] >= 1
    assert timings['persistence_queue_peak'] >= 1
    assert timings['persistence_backpressure_ms'] >= 0.0
    assert timings['persistence_tag_lookup_ms'] == 1.25
    assert timings['persistence_unchanged_files'] == 2
    assert timings['persistence_rewritten_files'] == 1


def test_tag_target_limit_applies_after_stale_selection(monkeypatch):
    from services import converge_run, signatures, signature_store
    import services.ondemand_pipeline as pipeline

    current = signatures.current_signatures()
    _universe(monkeypatch, [1, 2, 3, 4])
    for file_id in (1, 2, 3, 4):
        signature_store.record_signature(file_id, 'thumbnail', current['thumbnail'])
    processed = []

    def fake_wd(file_id, _path, overwrite=False, **_kwargs):
        assert overwrite is True
        processed.append(file_id)
        signature_store.record_signature(file_id, 'tags_wd', current['tags_wd'])

    monkeypatch.setenv('AISMART_TAG_TARGET_LIMIT', '2')
    monkeypatch.setattr(pipeline, '_run_wd_tagger', fake_wd)
    converge_run._state['running'] = True

    converge_run.run_convergence(
        {'tags_wd': 'stale_missing'},
        read_order='path',
        source_read_mode='parallel',
    )

    assert processed == [1, 2]
    assert converge_run.get_state()['per_dimension']['tags_wd'] == 2


def test_tag_target_limit_preserves_combined_wd_ram_planning(monkeypatch):
    from services import converge_run, signatures, signature_store

    current = signatures.current_signatures()
    _universe(monkeypatch, [1, 2, 3])
    for file_id in (1, 2, 3):
        signature_store.record_signature(
            file_id, "thumbnail", current["thumbnail"]
        )
    processed = []
    monkeypatch.setenv("AISMART_TAG_TARGET_LIMIT", "2")
    monkeypatch.setattr(
        converge_run,
        "_run_tag_dimension",
        lambda dimension, file_ids, *_args: processed.append(
            (dimension, list(file_ids))
        ),
    )
    monkeypatch.setattr(
        converge_run, "_release_dimension_resources", lambda *_args: None
    )

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"tags_wd": "stale_missing", "tags_ram": "stale_missing"},
        read_order="path",
        source_read_mode="parallel",
    )

    assert processed == [
        ("tags_wd", [1, 2]),
        ("tags_ram", [1, 2]),
    ]


def test_scene_target_limit_applies_after_current_stale_selection(monkeypatch):
    from services import converge_run, signatures, signature_store

    current = signatures.current_signatures()
    _universe(monkeypatch, [1, 2, 3])
    for file_id in (1, 2, 3):
        signature_store.record_signature(
            file_id, "thumbnail", current["thumbnail"]
        )
    signature_store.record_signature(1, "scene", current["scene"])
    signature_store.record_signature(2, "scene", "stale-scene-signature")
    selected = []
    monkeypatch.setenv("AISMART_TAG_TARGET_LIMIT", "1")
    monkeypatch.setattr(
        converge_run,
        "_run_scene_dimension",
        lambda file_ids, *_args, **_kwargs: selected.extend(file_ids),
    )
    monkeypatch.setattr(
        converge_run, "_release_dimension_resources", lambda *_args: None
    )

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"scene": "stale_missing"},
        read_order="path",
        source_read_mode="parallel",
    )

    assert selected == [2]
    assert converge_run.get_state()["dimension_pending"]["scene"] == 1


@pytest.mark.parametrize("dimension", ("tags_wd", "tags_ram"))
def test_all_tag_scope_skips_terminal_thumbnail_failures(monkeypatch, dimension):
    """Full tag reruns must not retry known-terminal thumbnail prerequisites."""
    from services import converge_run, signatures, signature_store

    current = signatures.current_signatures()
    _universe(monkeypatch, [1, 2])
    signature_store.record_signature(1, "thumbnail", current["thumbnail"])
    monkeypatch.setattr(
        signature_store,
        "current_failure_file_ids",
        lambda failed_dimension, _signature: {2} if failed_dimension == "thumbnail" else set(),
    )
    processed = []
    monkeypatch.setattr(converge_run, "_regen_thumbnails", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda *_args: None)
    monkeypatch.setattr(
        converge_run,
        "_run_tag_dimension",
        lambda selected_dimension, file_ids, *_args: processed.extend(
            (selected_dimension, file_id) for file_id in file_ids
        ),
    )

    converge_run._state["running"] = True
    converge_run.run_convergence({dimension: "all"}, source_read_mode="parallel")

    assert processed == [(dimension, 1)]
    assert converge_run.get_state()["known_terminal_failures"] == 1
    assert converge_run.get_state()["thumb_prereq"] == 0


def test_all_tag_scope_resumes_after_current_signatures_updated_this_run(monkeypatch):
    """A forced rerun skips only checkpoints committed since this run began."""
    from services import converge_run, signatures, signature_store

    current = signatures.current_signatures()
    _universe(monkeypatch, [1, 2, 3])
    for file_id in (1, 2, 3):
        signature_store.record_signature(
            file_id, "thumbnail", current["thumbnail"], _ts=100.0
        )
    signature_store.record_signature(
        1, "tags_wd", current["tags_wd"], _ts=250.0
    )
    signature_store.record_signature(
        2, "tags_wd", current["tags_wd"], _ts=150.0
    )
    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    processed = []
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda *_args: None)
    monkeypatch.setattr(
        converge_run,
        "_run_tag_dimension",
        lambda _dimension, file_ids, *_args: processed.extend(file_ids),
    )

    converge_run._state["running"] = True
    converge_run.run_convergence({"tags_wd": "all"}, source_read_mode="parallel")

    assert processed == [2, 3]
    assert converge_run.get_state()["per_dimension"]["tags_wd"] == 2


def test_all_scene_scope_resumes_after_current_signatures_updated_this_run(monkeypatch):
    from services import converge_run, signatures, signature_store

    current = signatures.current_signatures()
    universe = _universe(monkeypatch, [1, 2, 3])
    for file_id in (1, 2, 3):
        signature_store.record_signature(
            file_id, "thumbnail", current["thumbnail"], _ts=100.0
        )
    signature_store.record_signature(1, "scene", current["scene"], _ts=250.0)
    signature_store.record_signature(2, "scene", current["scene"], _ts=150.0)
    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    manifest = converge_run.build_full_rerun_manifest(
        {"scene": "all"}, universe=universe
    )
    processed = []
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda *_args: None)
    monkeypatch.setattr(
        converge_run,
        "_run_scene_dimension",
        lambda file_ids, *_args, **_kwargs: processed.extend(file_ids),
    )

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"scene": "all"},
        source_read_mode="parallel",
        full_rerun_manifest=manifest,
    )

    assert processed == [2, 3]
    assert converge_run.get_state()["per_dimension"]["scene"] == 2


def test_source_reader_count_accepts_bounded_f_pipeline_parallelism(monkeypatch):
    from services import converge_run

    monkeypatch.setenv('AISMART_SOURCE_READ_WORKERS', '8')
    assert converge_run._source_reader_count() == 8
    monkeypatch.setenv('AISMART_SOURCE_READ_WORKERS', '99')
    assert converge_run._source_reader_count() == 8


def test_cancel_and_wait_joins_the_active_convergence_thread(monkeypatch):
    import threading
    import time
    from services import converge_run

    entered = threading.Event()
    cleaned_up = threading.Event()

    def fake_run_convergence(**_kwargs):
        entered.set()
        while converge_run.get_state()['running']:
            time.sleep(0.01)
        cleaned_up.set()

    monkeypatch.setattr(converge_run, 'run_convergence', fake_run_convergence)

    assert converge_run.start({'tags_wd': 'stale_missing'}) is True
    assert entered.wait(timeout=1)
    assert converge_run.cancel_and_wait(timeout=2) is True
    assert cleaned_up.is_set()


def test_background_convergence_refreshes_tag_stats_only_after_success(monkeypatch):
    from services import converge_run, tag_stats

    calls = []

    def fake_run_convergence(**_kwargs):
        converge_run._state.update(
            running=False,
            errors=0,
            fatal_error=None,
            consistency_ok=None,
            status_text="finished: success 1, errors 0",
        )

    monkeypatch.setattr(converge_run, "run_convergence", fake_run_convergence)
    monkeypatch.setattr(tag_stats, "is_enabled", lambda: True)
    monkeypatch.setattr(
        tag_stats,
        "schedule_after_tag_change",
        lambda source, wait=False: calls.append((tuple(source), wait))
        or {"state": "ready", "published": True},
    )

    converge_run._run_owned_convergence(
        None, {"scopes": {"tags_wd": "stale_missing", "thumbnail": "stale_missing"}}
    )

    assert calls == [(("wd",), True)]


def test_background_convergence_does_not_refresh_tag_stats_after_error(monkeypatch):
    from services import converge_run, tag_stats

    calls = []

    def fake_run_convergence(**_kwargs):
        converge_run._state.update(
            running=False,
            errors=1,
            fatal_error={"error_code": "tag_failed"},
            consistency_ok=None,
            status_text="stopped",
        )

    monkeypatch.setattr(converge_run, "run_convergence", fake_run_convergence)
    monkeypatch.setattr(tag_stats, "is_enabled", lambda: True)
    monkeypatch.setattr(
        tag_stats,
        "schedule_after_tag_change",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    converge_run._run_owned_convergence(None, {"scopes": {"tags_ram": "all"}})

    assert calls == []


@pytest.mark.parametrize("strict", (False, True))
def test_start_propagates_scene_performance_telemetry(monkeypatch, strict):
    from services import converge_run

    captured = []

    class Thread:
        def __init__(self, *, target, args, daemon):
            captured.append({
                "target": target,
                "args": args,
                "daemon": daemon,
            })

        def start(self):
            return None

        @staticmethod
        def is_alive():
            return False

    monkeypatch.setattr(converge_run, "_run_thread", None)
    monkeypatch.setattr(converge_run.threading, "Thread", Thread)

    assert converge_run.start(
        {"scene": "stale_missing"},
        scene_performance_telemetry=strict,
    ) is True

    assert captured[0]["args"][1]["scene_performance_telemetry"] is strict


@pytest.mark.parametrize("entry", ("start", "run", "dimension"))
@pytest.mark.parametrize("invalid", (1, "true"))
def test_scene_performance_telemetry_rejects_non_bool_at_every_entry(
    monkeypatch, invalid, entry
):
    from services import converge_run, gpu_remote_inference

    if entry == "start":
        class Thread:
            def __init__(self, **_kwargs):
                pass

            @staticmethod
            def start():
                return None

            @staticmethod
            def is_alive():
                return False

        monkeypatch.setattr(converge_run, "_run_thread", None)
        monkeypatch.setattr(converge_run.threading, "Thread", Thread)
        invoke = lambda: converge_run.start(
            {"scene": "stale_missing"},
            scene_performance_telemetry=invalid,
        )
    elif entry == "run":
        monkeypatch.setattr(
            converge_run,
            "_image_universe",
            lambda include_video=False: (_ for _ in ()).throw(
                AssertionError("validation must precede planning")
            ),
        )
        invoke = lambda: converge_run.run_convergence(
            {"scene": "stale_missing"},
            scene_performance_telemetry=invalid,
        )
    else:
        monkeypatch.setattr(
            gpu_remote_inference,
            "enabled",
            lambda: (_ for _ in ()).throw(
                AssertionError("validation must precede remote selection")
            ),
        )
        invoke = lambda: converge_run._run_scene_dimension(
            [], {}, {"running": True},
            scene_performance_telemetry=invalid,
        )

    with pytest.raises(TypeError, match="scene_performance_telemetry"):
        invoke()


def test_task_owned_cancel_waits_for_cleanup_and_preserves_owner(monkeypatch):
    import threading
    import time
    from services import converge_run

    entered = threading.Event()
    cleaned_up = threading.Event()

    def fake_run_convergence(**_kwargs):
        entered.set()
        while converge_run.get_state()["running"]:
            time.sleep(0.01)
        cleaned_up.set()

    monkeypatch.setattr(converge_run, "run_convergence", fake_run_convergence)

    assert converge_run.start(
        {"tags_wd": "stale_missing", "tags_ram": "stale_missing"},
        owner_task_id="cli-17",
    ) is True
    assert entered.wait(timeout=1)
    assert converge_run.get_state()["owner_task_id"] == "cli-17"
    assert converge_run.cancel_and_wait(timeout=2) is True
    assert cleaned_up.is_set()
    assert converge_run.get_state()["owner_task_id"] == "cli-17"


def test_live_previous_thread_blocks_second_start_after_running_clears(monkeypatch):
    from services import converge_run

    class LiveThread:
        @staticmethod
        def is_alive():
            return True

    created = []

    class UnexpectedThread:
        def __init__(self, *args, **kwargs):
            created.append((args, kwargs))

    monkeypatch.setattr(converge_run, "_run_thread", LiveThread())
    monkeypatch.setitem(converge_run._state, "running", False)
    monkeypatch.setattr(converge_run.threading, "Thread", UnexpectedThread)

    assert converge_run.start({"tags_wd": "stale_missing"}) is False
    assert created == []


def test_wrong_owner_cancel_does_not_stop_active_convergence(monkeypatch):
    import threading
    import time
    from services import converge_run

    entered = threading.Event()

    def fake_run_convergence(**_kwargs):
        entered.set()
        while converge_run.get_state()["running"]:
            time.sleep(0.01)

    monkeypatch.setattr(converge_run, "_owner_threads", {}, raising=False)
    monkeypatch.setattr(converge_run, "_owner_states", {}, raising=False)
    monkeypatch.setattr(converge_run, "run_convergence", fake_run_convergence)

    assert converge_run.start(
        {"tags_wd": "stale_missing"}, owner_task_id="owner-b"
    ) is True
    assert entered.wait(timeout=1)
    try:
        assert converge_run.cancel_and_wait(
            timeout=0.1, owner_task_id="owner-a"
        ) is True
        assert converge_run.get_state()["running"] is True
        assert converge_run.get_state()["owner_task_id"] == "owner-b"
    finally:
        converge_run.cancel_and_wait(timeout=2, owner_task_id="owner-b")


def test_owner_final_snapshot_survives_later_owner(monkeypatch):
    from services import converge_run

    results = [
        (3, {"tags_wd": {"done": 3, "total": 3}}),
        (9, {"tags_ram": {"done": 9, "total": 9}}),
    ]

    def fake_run_convergence(**_kwargs):
        done, per_dimension = results.pop(0)
        converge_run._state.update(
            running=False,
            done=done,
            total=done,
            per_dimension=per_dimension,
            status_text="finished",
        )

    monkeypatch.setattr(converge_run, "_owner_threads", {}, raising=False)
    monkeypatch.setattr(converge_run, "_owner_states", {}, raising=False)
    monkeypatch.setattr(converge_run, "run_convergence", fake_run_convergence)

    assert converge_run.start(
        {"tags_wd": "stale_missing"}, owner_task_id="owner-a"
    ) is True
    assert converge_run.wait_for_owner_stop("owner-a", timeout=1) is True
    first = converge_run.get_owner_state("owner-a")

    assert converge_run.start(
        {"tags_ram": "stale_missing"}, owner_task_id="owner-b"
    ) is True
    assert converge_run.wait_for_owner_stop("owner-b", timeout=1) is True
    second = converge_run.get_owner_state("owner-b")
    first["per_dimension"]["tags_wd"]["done"] = 99

    assert converge_run.get_owner_state("owner-a")["done"] == 3
    assert converge_run.get_owner_state("owner-a")["per_dimension"]["tags_wd"]["done"] == 3
    assert second["done"] == 9
    assert second["per_dimension"]["tags_ram"]["done"] == 9


def test_wait_for_owner_stop_consumes_exact_finished_thread(monkeypatch):
    from services import converge_run

    class FinishedThread:
        def join(self, timeout=None):
            self.timeout = timeout

        def is_alive(self):
            return False

    thread = FinishedThread()
    monkeypatch.setattr(
        converge_run, "_owner_threads", {"owner-finished": thread}, raising=False
    )

    assert converge_run.wait_for_owner_stop("owner-finished", timeout=1) is True
    assert thread.timeout == 1
    assert "owner-finished" not in converge_run._owner_threads


def test_owner_final_state_fallback_is_bounded_to_newest_64(monkeypatch):
    from services import converge_run

    monkeypatch.setattr(converge_run, "_owner_states", {}, raising=False)
    monkeypatch.setattr(converge_run, "run_convergence", lambda **_kwargs: None)

    for index in range(66):
        owner = "owner-%02d" % index
        converge_run._state.update(
            owner_task_id=owner,
            running=False,
            done=index,
            per_dimension={"tags_wd": {"done": index, "total": index}},
        )
        converge_run._run_owned_convergence(owner, {})

    assert len(converge_run._owner_states) == 64
    assert "owner-00" not in converge_run._owner_states
    assert "owner-01" not in converge_run._owner_states
    assert converge_run._owner_states["owner-65"]["done"] == 65
    assert converge_run.get_owner_state("owner-65")["owner_task_id"] == "owner-65"


def test_get_state_copies_live_tag_pipeline_timings():
    from services import converge_run

    converge_run._state['tag_pipeline_timings'] = {'prepare_batches': 1}
    snapshot = converge_run.get_state()
    snapshot['tag_pipeline_timings']['prepare_batches'] = 99

    assert converge_run._state['tag_pipeline_timings']['prepare_batches'] == 1


def test_get_state_copies_live_scene_pipeline_timings():
    from services import converge_run

    converge_run._state['scene_pipeline_timings'] = {'completed_items': 1}
    snapshot = converge_run.get_state()
    snapshot['scene_pipeline_timings']['completed_items'] = 99

    assert converge_run._state['scene_pipeline_timings']['completed_items'] == 1


def test_get_state_copies_normalized_scene_telemetry_events():
    from services import converge_run

    converge_run._state["scene_telemetry_events"] = [{
        "event": "scene_telemetry_delivery_failed",
        "reason": "transport_count_sink_failed",
        "error_type": "RuntimeError",
        "error": "sink failed",
    }]
    snapshot = converge_run.get_state()
    snapshot["scene_telemetry_events"][0]["reason"] = "changed"

    assert converge_run._state["scene_telemetry_events"][0]["reason"] == (
        "transport_count_sink_failed"
    )


def test_remote_tag_dimension_prefetches_thumbnail_keys_once_per_batch(monkeypatch):
    from services import converge_run, gpu_remote_inference, processing_settings
    import services.ondemand_pipeline as pipeline
    import services.thumb_store as thumb_store

    state = {'running': True, 'done': 0, 'success': 0, 'errors': 0}
    universe = {
        index: (f"{index}.jpg", f"folder/{index}.jpg", ".jpg", "image")
        for index in range(1, 4)
    }
    prefetched = []

    class FakeStore:
        def load_many(self, keys):
            prefetched.append(list(keys))
            return {}

    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: True)
    monkeypatch.setattr(
        processing_settings, 'get_dimension_input_source',
        lambda _dimension: processing_settings.INPUT_THUMBNAIL,
    )
    monkeypatch.setattr(thumb_store, 'get_thumb_store', lambda: FakeStore())
    monkeypatch.setattr(
        pipeline, '_load_tagging_image',
        lambda file_id, *_args, **_kwargs: f'image-{file_id}',
    )
    monkeypatch.setattr(
        pipeline, '_remote_tag_pairs_batch',
        lambda images, _workload, **_kwargs: [[('tag', 0.9)] for _ in images],
    )
    monkeypatch.setattr(
        pipeline, '_persist_remote_tag_batch', lambda *_args, **_kwargs: None
    )

    converge_run._run_tag_dimension('tags_wd', list(universe), universe, state)

    assert prefetched == [[
        'folder/1', 'folder/2', 'folder/3',
    ]]
    assert state['done'] == state['success'] == 3
    assert state['errors'] == 0
    timings = state['tag_pipeline_timings']
    assert timings['thumbnail_prefetch_batches'] == 1
    assert timings['thumbnail_prefetch_items'] == 3
    assert timings['thumbnail_prefetch_ms'] >= 0.0
    assert timings['image_load_batches'] == 1
    assert timings['image_load_items'] == 3
    assert timings['image_load_ms'] >= 0.0


def test_remote_tag_dimension_queues_two_batches_per_gpu_before_any_finishes(monkeypatch):
    import threading
    from services import converge_run, gpu_remote_inference
    import services.ondemand_pipeline as pipeline

    state = {'running': True, 'done': 0, 'success': 0, 'errors': 0}
    universe = {index: (f"{index}.jpg",) for index in range(1, 129)}
    started = []
    started_lock = threading.Lock()
    both_started = threading.Event()
    writes = []

    def fake_batch(images, workload, **_kwargs):
        with started_lock:
            started.append((images[0], workload))
            if len(started) == 4:
                both_started.set()
        assert both_started.wait(timeout=2)
        return [[('tag', 0.9)] for _ in images]

    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: True)
    monkeypatch.setattr(
        pipeline, '_load_tagging_image',
        lambda file_id, *_args, **_kwargs: (f'image-{file_id}', 'thumbnail_hits'),
    )
    monkeypatch.setattr(pipeline, '_remote_tag_pairs_batch', fake_batch)
    monkeypatch.setattr(
        pipeline, '_persist_remote_tag_batch',
        lambda _dimension, items, **_kwargs: writes.append([file_id for file_id, _pairs in items]),
    )

    converge_run._run_tag_dimension('tags_wd', list(universe), universe, state)

    assert sorted(started) == [
        ('image-1', 'wd'), ('image-33', 'wd'),
        ('image-65', 'wd'), ('image-97', 'wd'),
    ]
    assert len(writes) == 1
    assert sorted(writes[0]) == list(range(1, 129))
    assert state['done'] == state['success'] == 128
    assert state['errors'] == 0


def test_remote_ram_persistence_keeps_native_batch_checkpoints(monkeypatch):
    from services import converge_run, gpu_remote_inference
    import services.ondemand_pipeline as pipeline

    state = {'running': True, 'done': 0, 'success': 0, 'errors': 0}
    universe = {index: (f"{index}.jpg",) for index in range(1, 129)}
    writes = []

    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: True)
    monkeypatch.setattr(
        pipeline, '_load_tagging_image',
        lambda file_id, *_args, **_kwargs: f'image-{file_id}',
    )
    monkeypatch.setattr(
        pipeline, '_remote_tag_pairs_batch',
        lambda images, _workload, **_kwargs: [[('tag', 0.9)] for _ in images],
    )
    monkeypatch.setattr(
        pipeline, '_persist_remote_tag_batch',
        lambda _dimension, items, **_kwargs: writes.append([file_id for file_id, _pairs in items]),
    )

    converge_run._run_tag_dimension('tags_ram', list(universe), universe, state)

    assert sorted(writes, key=lambda batch: batch[0]) == [
        list(range(1, 65)), list(range(65, 129)),
    ]
    assert state['done'] == state['success'] == 128
    assert state['errors'] == 0


def test_remote_tag_dimension_refills_first_available_gpu_without_group_barrier(monkeypatch):
    import threading
    from services import converge_run, gpu_remote_inference
    import services.ondemand_pipeline as pipeline

    state = {'running': True, 'done': 0, 'success': 0, 'errors': 0}
    universe = {index: (f"{index}.jpg",) for index in range(1, 97)}
    initial_started = set()
    started_lock = threading.Lock()
    both_started = threading.Event()
    third_started = threading.Event()
    writes = []

    def fake_batch(images, workload, **_kwargs):
        first = images[0]
        if first in {'image-1', 'image-33'}:
            with started_lock:
                initial_started.add(first)
                if len(initial_started) == 2:
                    both_started.set()
            assert both_started.wait(timeout=2)
        if first == 'image-1':
            return [[('tag', 0.9)] for _ in images]
        if first == 'image-33':
            assert third_started.wait(timeout=2)
        elif first == 'image-65':
            third_started.set()
        return [[('tag', 0.9)] for _ in images]

    monkeypatch.setenv('AISMART_SOURCE_READ_WORKERS', '2')
    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: True)
    monkeypatch.setattr(
        pipeline, '_load_tagging_image',
        lambda file_id, *_args, **_kwargs: (f'image-{file_id}', 'thumbnail_hits'),
    )
    monkeypatch.setattr(pipeline, '_remote_tag_pairs_batch', fake_batch)
    monkeypatch.setattr(
        pipeline, '_persist_remote_tag_batch',
        lambda _dimension, items, **_kwargs: writes.append([file_id for file_id, _pairs in items]),
    )

    converge_run._run_tag_dimension('tags_wd', list(universe), universe, state)

    assert third_started.is_set()
    assert len(writes) == 1
    assert sorted(writes[0]) == list(range(1, 97))
    assert state['done'] == state['success'] == 96
    assert state['errors'] == 0


def test_remote_tag_dimension_refills_while_persistence_is_blocked(monkeypatch):
    import threading
    from services import converge_run, gpu_remote_inference
    import services.ondemand_pipeline as pipeline

    state = {'running': True, 'done': 0, 'success': 0, 'errors': 0}
    universe = {index: (f"{index}.jpg",) for index in range(1, 161)}
    initial_started = set()
    started_lock = threading.Lock()
    four_started = threading.Event()
    fifth_started = threading.Event()
    persistence_observations = []

    def fake_batch(images, _workload, **_kwargs):
        first = images[0]
        if first == 'image-129':
            fifth_started.set()
        else:
            with started_lock:
                initial_started.add(first)
                if len(initial_started) == 4:
                    four_started.set()
            assert four_started.wait(timeout=2)
        return [[('tag', 0.9)] for _ in images]

    def persist_batch(_dimension, items, **_kwargs):
        if len(items) == 128:
            persistence_observations.append(fifth_started.wait(timeout=0.5))

    monkeypatch.setenv('AISMART_SOURCE_READ_WORKERS', '2')
    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: True)
    monkeypatch.setattr(
        pipeline, '_load_tagging_image',
        lambda file_id, *_args, **_kwargs: f'image-{file_id}',
    )
    monkeypatch.setattr(pipeline, '_remote_tag_pairs_batch', fake_batch)
    monkeypatch.setattr(pipeline, '_persist_remote_tag_batch', persist_batch)

    converge_run._run_tag_dimension('tags_wd', list(universe), universe, state)

    assert persistence_observations == [True]
    assert fifth_started.is_set()
    assert state['done'] == state['success'] == 160
    assert state['errors'] == 0


def test_remote_tag_persistence_configures_large_sqlite_cache_once(monkeypatch):
    from services import ondemand_pipeline

    class FakeSession:
        def __init__(self):
            self.statements = []

        def execute(self, statement):
            self.statements.append(str(statement))

    first = FakeSession()
    second = FakeSession()
    monkeypatch.setattr(ondemand_pipeline, '_remote_tag_sqlite_tuned', False)

    ondemand_pipeline._configure_remote_tag_sqlite(first)
    ondemand_pipeline._configure_remote_tag_sqlite(second)

    assert first.statements == [
        'PRAGMA cache_size=-524288',
        'PRAGMA mmap_size=2147483648',
    ]
    assert second.statements == []


def test_remote_tag_persistence_stops_after_two_failures(monkeypatch):
    from services import converge_run, gpu_remote_inference
    import services.ondemand_pipeline as pipeline

    state = {
        'running': True, 'done': 0, 'success': 0, 'errors': 0,
        'fatal_error': None, 'tag_persistence_retries': 0,
    }
    universe = {index: (f"{index}.jpg",) for index in range(1, 130)}
    inference_batches = []
    persistence_attempts = []

    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: True)
    monkeypatch.setattr(
        pipeline, '_load_tagging_image',
        lambda file_id, *_args, **_kwargs: (f'image-{file_id}', 'thumbnail_hits'),
    )
    monkeypatch.setattr(
        pipeline, '_remote_tag_pairs_batch',
        lambda images, workload, **_kwargs: inference_batches.append((images[0], workload))
        or [[('tag', 0.9)] for _ in images],
    )

    def fail_persistence(_dimension, _items, **_kwargs):
        persistence_attempts.append(len(_items))
        raise RuntimeError('signature database unavailable')

    monkeypatch.setattr(pipeline, '_persist_remote_tag_batch', fail_persistence)

    converge_run._run_tag_dimension('tags_wd', list(universe), universe, state)

    assert len(inference_batches) in {4, 5}
    assert len(persistence_attempts) == 2
    assert persistence_attempts[0] == persistence_attempts[1]
    assert 1 <= persistence_attempts[0] <= 128
    assert state['done'] == state['errors'] == persistence_attempts[0]
    assert state['success'] == 0
    assert state['tag_persistence_retries'] == 2
    assert state['fatal_error'] == {
        'dimension': 'tags_wd', 'error_code': 'tag_persistence_failed', 'threshold': 2,
    }


def test_no_prereq_when_thumbnail_already_current(monkeypatch):
    """If the tag target's thumbnail is already current, no prerequisite regen happens."""
    from services import converge_run, signatures, signature_store
    cur = signatures.current_signatures()
    _universe(monkeypatch, [1])
    signature_store.record_signature(1, "tags_wd", "OLD")            # tag STALE
    signature_store.record_signature(1, "thumbnail", cur["thumbnail"])  # thumbnail CURRENT
    regen = []
    _patch_thumb(monkeypatch, record_calls=regen)
    import services.ondemand_pipeline
    monkeypatch.setattr(services.ondemand_pipeline, "_run_wd_tagger",
                        lambda fid, path, overwrite=False, **_kwargs: signature_store.record_signature(
                            fid, "tags_wd", signatures.tags_wd_signature()))

    converge_run._state['running'] = True
    converge_run.run_convergence({"tags_wd": "stale"})

    assert regen == []                                   # no prerequisite thumbnail regen
    assert converge_run.get_state()["thumb_prereq"] == 0


def test_tags_with_current_sig_but_stale_thumbnail_are_reconverged(monkeypatch):
    """The reported bug: a tag's OWN signature is current but its thumbnail is STALE. Converging
    tags(scope=stale) must still pick the file up (cross-dimension dependency), regenerate its
    thumbnail first, and re-tag it — otherwise 标签=最新 stays while 缩略图=冲突."""
    from services import converge_run, signatures, signature_store
    cur = signatures.current_signatures()
    _universe(monkeypatch, [1])
    signature_store.record_signature(1, "tags_wd", cur["tags_wd"])   # tag OWN sig CURRENT
    signature_store.record_signature(1, "thumbnail", "OLD")          # but its thumbnail is STALE
    regen = []
    _patch_thumb(monkeypatch, record_calls=regen)
    wd_calls = []
    import services.ondemand_pipeline
    def fake_wd(fid, path, overwrite=False, **_kwargs):
        wd_calls.append(fid)
        signature_store.record_signature(fid, "tags_wd", signatures.tags_wd_signature())
    monkeypatch.setattr(services.ondemand_pipeline, "_run_wd_tagger", fake_wd)

    converge_run._state['running'] = True
    converge_run.run_convergence({"tags_wd": "stale"})

    assert wd_calls == [1]       # re-tagged despite its own tag sig already matching
    assert "1.jpg" in regen      # thumbnail regenerated first (the dependency)


def test_local_wd_filter_matches_worker_storage_boundaries():
    from gpu_worker_runtime import _wd_tag_payloads
    from services.ondemand_pipeline import _wd_filter

    names = ["below-storage", "at-storage", "below-web", "at-web"]
    scores = [0.499999, 0.500000, 0.749999, 0.750000]
    categories = [0, 0, 0, 0]
    worker = _wd_tag_payloads(names, categories, scores)
    local = _wd_filter(scores, names, categories, set(), 0.50)

    assert {item["name"] for item in worker} == {
        item["tag_name"] for item in local
    }


def test_accounting_counts_missing_on_disk(monkeypatch):
    """A file missing on disk is dropped from the batch but still belongs to `total`; it must be
    counted into done+errors so a clean run does not end with done<total (review HIGH fix)."""
    from services import converge_run, signature_store
    _universe(monkeypatch, [1, 2])
    signature_store.record_signature(1, "thumbnail", "OLD")
    signature_store.record_signature(2, "thumbnail", "OLD")
    _patch_thumb(monkeypatch, on_disk=lambda p: p.endswith("1.jpg"))  # file 2 missing

    converge_run._state['running'] = True
    converge_run.run_convergence({"thumbnail": "stale"})

    st = converge_run.get_state()
    assert st["total"] == 2
    assert st["done"] == st["total"]   # missing file still advances done
    assert st["errors"] == 1           # the missing file counted as an error, not silently dropped


def test_thumbnail_only_scope_does_NOT_run_taggers(monkeypatch):
    """User's concern: does generating thumbnails also compute tags? Converging ONLY the thumbnail
    dimension (tags left out / 跳过) must NOT call the taggers — dimensions are independent (spec §3.3)."""
    from services import converge_run, signature_store
    _universe(monkeypatch, [1, 2])
    signature_store.record_signature(1, "thumbnail", "OLD")
    signature_store.record_signature(2, "thumbnail", "OLD")
    _patch_thumb(monkeypatch)
    wd_calls, ram_calls = [], []
    import services.ondemand_pipeline
    monkeypatch.setattr(services.ondemand_pipeline, "_run_wd_tagger",
                        lambda *a, **k: wd_calls.append(a[0]))
    monkeypatch.setattr(services.ondemand_pipeline, "_run_ram_tagger",
                        lambda *a, **k: ram_calls.append(a[0]))

    converge_run._state['running'] = True
    converge_run.run_convergence({"thumbnail": "stale"})   # tags NOT in scopes = 跳过

    assert wd_calls == [] and ram_calls == []   # taggers never called → tags not computed


def test_run_convergence_releases_completed_gpu_dimensions(monkeypatch):
    from services import converge_run
    import services.image_search as image_search
    _universe(monkeypatch, [1])
    monkeypatch.setattr(os.path, "isfile", lambda p: True)
    calls = []

    def fake_fanout(ordered_ids, universe, state, **kwargs):
        calls.append(("fanout", list(ordered_ids)))
        state["done"] += 3
        state["success"] += 3

    def fake_tag(dimension, file_ids, universe, state):
        calls.append((dimension, list(file_ids)))
        state["done"] += len(file_ids)
        state["success"] += len(file_ids)

    def fake_scene(
        file_ids,
        universe,
        state,
        batch_size=None,
        scene_performance_telemetry=False,
    ):
        assert batch_size is None
        assert scene_performance_telemetry is False
        calls.append(("scene", list(file_ids)))
        state["done"] += len(file_ids)
        state["success"] += len(file_ids)

    release_calls = []
    class FakeSearchEngine:
        def release_model(self):
            pass

        def build_persistent_index(self, _signature):
            return {"vector_count": 1}

    monkeypatch.setattr(converge_run, "_run_read_once_fanout", fake_fanout)
    monkeypatch.setattr(converge_run, "_run_tag_dimension", fake_tag)
    monkeypatch.setattr(converge_run, "_run_scene_dimension", fake_scene)
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda dim: release_calls.append(dim), raising=False)
    monkeypatch.setattr(
        converge_run,
        "_publish_search_commit_buffer",
        lambda _buffer, _universe, _signature: {"vector_count": 1},
    )
    monkeypatch.setattr(image_search, "get_search_engine", lambda: FakeSearchEngine())

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"thumbnail": "all", "face": "all", "search": "all", "tags_wd": "all", "tags_ram": "all", "scene": "all"},
        source_read_mode="read-once-fanout",
    )

    assert calls == [
        ("fanout", [1]),
        ("tags_wd", [1]),
        ("tags_ram", [1]),
        ("scene", [1]),
    ]
    assert release_calls == ["face", "search", "tags_wd", "tags_ram", "scene"]


def test_remote_wd_release_completes_before_ram_starts(monkeypatch):
    from services import converge_run, gpu_remote_inference

    _universe(monkeypatch, [1])
    calls = []

    def fake_tag(dimension, file_ids, universe, state):
        calls.append(dimension)
        if dimension == "tags_ram":
            assert calls == ["tags_wd", "release-wd", "tags_ram"]
        state["done"] += len(file_ids)
        state["success"] += len(file_ids)

    monkeypatch.setattr(converge_run, "_run_tag_dimension", fake_tag)
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda _dim: None)
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)
    monkeypatch.setattr(
        gpu_remote_inference,
        "release_workload",
        lambda workload: calls.append(f"release-{workload}"),
        raising=False,
    )
    converge_run._state["running"] = True

    converge_run.run_convergence({"tags_wd": "all", "tags_ram": "all"})

    assert calls == ["tags_wd", "release-wd", "tags_ram"]
    assert converge_run.get_state()["fatal_error"] is None


def test_remote_wd_release_failure_blocks_ram(monkeypatch):
    from services import converge_run, gpu_remote_inference

    _universe(monkeypatch, [1])
    tag_calls = []

    def fake_tag(dimension, file_ids, universe, state):
        tag_calls.append(dimension)
        state["done"] += len(file_ids)
        state["success"] += len(file_ids)

    monkeypatch.setattr(converge_run, "_run_tag_dimension", fake_tag)
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda _dim: None)
    monkeypatch.setattr(gpu_remote_inference, "enabled", lambda: True)
    monkeypatch.setattr(
        gpu_remote_inference,
        "release_workload",
        lambda _workload: (_ for _ in ()).throw(
            gpu_remote_inference.RemoteGpuError("release unavailable")
        ),
        raising=False,
    )
    converge_run._state["running"] = True

    converge_run.run_convergence({"tags_wd": "all", "tags_ram": "all"})

    assert tag_calls == ["tags_wd"]
    assert converge_run.get_state()["fatal_error"] == {
        "dimension": "tags_wd",
        "error_code": "remote_model_release_failed",
        "threshold": 1,
    }


def test_read_once_face_run_does_not_auto_cluster(monkeypatch):
    from services import converge_run
    _universe(monkeypatch, [1])
    monkeypatch.setattr(os.path, "isfile", lambda p: True)
    cluster_calls = []

    def fake_fanout(ordered_ids, universe, state, **kwargs):
        state["done"] += len(kwargs["face_ids"])
        state["success"] += len(kwargs["face_ids"])

    monkeypatch.setattr(converge_run, "_run_read_once_fanout", fake_fanout)
    monkeypatch.setattr(converge_run, "_cluster_faces_for_updated_face_artifacts",
                        lambda state: cluster_calls.append(state["done"]), raising=False)

    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"face": "all"},
        source_read_mode="read-once-fanout",
    )

    assert cluster_calls == []


def test_legacy_face_run_does_not_auto_cluster(monkeypatch):
    from services import converge_run
    _universe(monkeypatch, [1])
    monkeypatch.setattr(os.path, "isfile", lambda p: True)
    cluster_calls = []

    def fake_face(file_ids, universe, state):
        state["done"] += len(file_ids)
        state["success"] += len(file_ids)

    monkeypatch.setattr(converge_run, "_run_face_dimension", fake_face)
    monkeypatch.setattr(converge_run, "_cluster_faces_for_updated_face_artifacts",
                        lambda state: cluster_calls.append(state["done"]), raising=False)

    converge_run._state["running"] = True
    converge_run.run_convergence({"face": "all"})

    assert cluster_calls == []


def test_release_dimension_resources_unloads_gpu_models(monkeypatch):
    from services import converge_run
    import services
    calls = []
    monkeypatch.setattr(converge_run, "_clear_cuda_cache", lambda: calls.append("cuda"), raising=False)
    monkeypatch.setitem(sys.modules, "services.wd_tagger", SimpleNamespace(unload_tagger=lambda: calls.append("wd")))
    monkeypatch.setitem(sys.modules, "services.ram_tagger", SimpleNamespace(unload_ram_tagger=lambda: calls.append("ram")))
    face_service = SimpleNamespace(_app="face-app", _loaded=True)
    face_module = SimpleNamespace(_service_instance=face_service)
    monkeypatch.setitem(sys.modules, "services.face_recognition", face_module)
    monkeypatch.setattr(services, "face_recognition", face_module, raising=False)
    search_engine = SimpleNamespace(
        index="index",
        file_mapping=["1.jpg"],
        _clip_model="clip",
        _clip_preprocess="pre",
        _clip_tokenizer="tok",
        _torch_model="torch-model",
        _transform="tf",
        _cnn_model="cnn",
    )
    image_search_module = SimpleNamespace(_engine_instance=search_engine)
    monkeypatch.setitem(sys.modules, "services.image_search", image_search_module)
    monkeypatch.setattr(services, "image_search", image_search_module, raising=False)
    converge_run._scene_cache = ("scene-model", "info", "tf", "cuda")

    converge_run._release_dimension_resources("tags_wd")
    converge_run._release_dimension_resources("tags_ram")
    converge_run._release_dimension_resources("scene")
    converge_run._release_dimension_resources("face")
    converge_run._release_dimension_resources("search")

    assert calls == ["wd", "cuda", "ram", "cuda", "cuda", "cuda", "cuda"]
    assert converge_run._scene_cache is None
    assert sys.modules["services.face_recognition"]._service_instance is None
    assert search_engine.index == "index"
    assert search_engine.file_mapping == ["1.jpg"]
    assert search_engine._clip_model is None
    assert search_engine._torch_model is None
    assert search_engine._cnn_model is None


def test_color_convergence_reextracts_and_records(monkeypatch):
    """Color is a real convergence dimension now: a stale color is re-extracted (KMeans over the
    original) and its signature recorded so the conflict clears. Original-fed → no thumbnail dep."""
    from services import converge_run, signatures, signature_store
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_dimension_input_source", lambda dim: "original" if dim == "color" else ps.DIMENSION_INPUT_DEFAULTS.get(dim, "original"))
    cur = signatures.current_signatures()
    assert "color" in cur  # color is a signed dimension
    _universe(monkeypatch, [1])
    signature_store.record_signature(1, "color", "OLD")   # color STALE

    import services.color_extract, os
    calls = []
    monkeypatch.setattr(services.color_extract, "extract_convergence_colors",
                        lambda path: (calls.append(path), '[{"hex":"#ffffff","h":0,"s":0,"l":100,"pct":100}]')[1])
    committed = []

    def commit(rows, signature):
        committed.extend(rows)
        signature_store.record_signatures_batch([(fid, 'color', signature) for fid, _ in rows])

    monkeypatch.setattr(converge_run, "_commit_color_batch", commit)
    monkeypatch.setattr(os.path, "isfile", lambda p: True)

    converge_run._state['running'] = True
    converge_run.run_convergence({"color": "stale"})

    assert len(calls) == 1                                      # re-extracted the stale color
    assert signature_store.get_signature(1, "color") == cur["color"]   # sig now current → loop closes


def test_empty_scope_does_nothing(monkeypatch):
    from services import converge_run
    _universe(monkeypatch, [1, 2])
    converge_run._state['running'] = True
    converge_run.run_convergence({})
    assert converge_run.get_state()["status_text"] == "no dimensions selected"


def test_thumbnail_batch_stops_on_cancel(monkeypatch):
    """The user's bug: 取消 left the CPU loaded because the parallel thumbnail batch ran to the
    end. generate_thumbnails_batch must stop launching new files once should_cancel() is True."""
    import time
    from services import thumbnail
    ran = []
    def fake_gen(src, rel, ext, ft, src_data=None, overwrite=False, **_kwargs):
        time.sleep(0.02)   # keep the pool from draining before the first cancel check
        ran.append(rel)
        return {"relative_path": rel, "success": True, "orig_width": 1, "orig_height": 1}
    monkeypatch.setattr(thumbnail, "generate_thumbnail", fake_gen)
    records = [{"absolute_path": f"/x/{i}.jpg", "relative_path": f"{i}.jpg",
                "extension": ".jpg", "file_type": "image"} for i in range(200)]

    thumbnail.generate_thumbnails_batch(records, should_cancel=lambda: True)

    # cancel stopped it well before processing all 200 (only the few already in-flight ran;
    # the rest were cancelled while PENDING). Without the fix, ran would reach 200.
    assert len(ran) < 200


def test_start_rejects_second_concurrent_run(monkeypatch):
    """The TOCTOU fix: while a run is marked running, start() must refuse a second launch."""
    from services import converge_run
    converge_run._state['running'] = True
    try:
        assert converge_run.start({"thumbnail": "stale"}) is False
    finally:
        converge_run._state['running'] = False



def test_search_convergence_rejects_unsafe_nonpersistent_schedule(monkeypatch):
    from services import converge_run, signatures, signature_store
    import services.image_search, os

    _universe(monkeypatch, [1, 2])
    signature_store.record_signature(1, "search", "OLD")
    signature_store.record_signature(2, "search", "OLD")
    monkeypatch.setattr(os.path, "isfile", lambda p: True)

    class FakeEngine:
        def __init__(self):
            self.file_mapping = []
            self._initialized = False
            self.batch_size = "unset"
        def initialize(self):
            self._initialized = True
        def build_index(self, paths, batch_size="default"):
            self.batch_size = batch_size
            self.file_mapping = [paths[0]]
    fake = FakeEngine()
    # The executor must reuse the app singleton via get_search_engine() and initialize it.
    # (A fresh, un-initialized ImageSearchEngine() has _model_type=None and encodes nothing —
    # the bug live verification caught that this unit test had mocked away.)
    monkeypatch.setattr(services.image_search, "get_search_engine", lambda: fake)

    converge_run._state['running'] = True
    converge_run.run_convergence({"search": "stale"})

    assert fake._initialized is False
    assert converge_run.get_state()["fatal_error"]["error_code"] == "unsafe_search_schedule"


def test_search_batch_override_does_not_bypass_persistent_schedule_guard(monkeypatch):
    from services import converge_run, signature_store
    import services.image_search, os

    _universe(monkeypatch, [1])
    signature_store.record_signature(1, "search", "OLD")
    monkeypatch.setattr(os.path, "isfile", lambda p: True)
    captured = {}

    class FakeEngine:
        def __init__(self):
            self.file_mapping = []
            self._initialized = False
        def initialize(self):
            self._initialized = True
        def build_index(self, paths, batch_size=None):
            captured["batch_size"] = batch_size
            self.file_mapping = list(paths)

    monkeypatch.setattr(services.image_search, "get_search_engine", lambda: FakeEngine())

    converge_run._state['running'] = True
    converge_run.run_convergence(
        {"search": "stale"},
        pipeline_overrides={"search": {"batch": 16}},
    )

    assert "batch_size" not in captured
    assert converge_run.get_state()["fatal_error"]["error_code"] == "unsafe_search_schedule"
