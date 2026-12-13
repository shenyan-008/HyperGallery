# PURPOSE: verify thumbnail chunked persistence (P0 fix): each N files are durably
#          committed (files.db marker + signature), interruption loses at most one chunk,
#          and the next stale_missing planning skips already-committed chunks.
# WHEN: run when changing services/converge_run.py _regen_thumbnails.
import os
import pytest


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
    from services import converge_run, gpu_remote_inference
    converge_run._state.update(running=False, total=0, done=0, success=0, errors=0,
                               current_dimension='', status_text='', per_dimension={},
                               already_done=0, total_work=0, total_files=0, pending_total=0,
                               dimension_done={}, dimension_pending={},
                               thumb_prereq=0, consistency_ok=None, audit_report='', consistency={})
    converge_run._state.update(fatal_error=None, known_terminal_failures=0, scene_telemetry_events=[])
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(converge_run, "_cluster_faces_for_updated_face_artifacts", lambda state: None)
    monkeypatch.setattr(gpu_remote_inference, "recommended_queue_depth", lambda _workloads=None: 4)
    monkeypatch.setattr(converge_run, "_audit_face_completion", lambda universe_ids, current_signature: ({"healthy": True}, "audit.json"))
    monkeypatch.setattr(converge_run, "_audit_thumbnail_completion", lambda universe, current_signature: ({"healthy": True}, "thumb-audit.json"))
    monkeypatch.setattr(converge_run, "_thumbnail_present_file_ids", lambda universe: {int(fid) for fid in universe})
    yield


def _universe(monkeypatch, ids):
    from services import converge_run
    uni = {i: (f"/fake/{i}.jpg", f"{i}.jpg", ".jpg", "image") for i in ids}
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: dict(uni))
    return uni


def _patch_thumb(monkeypatch, on_disk=lambda p: True):
    import services.thumbnail, services.initializer
    def fake_batch(records, progress_callback=None, overwrite=False, should_cancel=None):
        assert overwrite is True
        if progress_callback:
            # simulate progress stepping
            for idx in range(1, len(records) + 1):
                if should_cancel and should_cancel():
                    break
                progress_callback(idx, len(records), idx)
        return [{"relative_path": r["relative_path"], "success": True, "orig_width": 1, "orig_height": 1} for r in records]
    monkeypatch.setattr(services.thumbnail, "generate_thumbnails_batch", fake_batch)
    monkeypatch.setattr(services.initializer, "_update_thumbnail_paths", lambda results: None)
    monkeypatch.setattr(os.path, "isfile", on_disk)


def test_thumb_sig_chunk_size_parsing(monkeypatch):
    from services import converge_run
    monkeypatch.delenv("AISMART_THUMB_SIG_CHUNK", raising=False)
    assert converge_run._thumb_sig_chunk_size() == 100
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "2")
    assert converge_run._thumb_sig_chunk_size() == 2
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "0")
    assert converge_run._thumb_sig_chunk_size() == 1
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "99999")
    assert converge_run._thumb_sig_chunk_size() == 10000
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "bad")
    assert converge_run._thumb_sig_chunk_size() == 100


def test_chunk_persists_per_chunk(monkeypatch):
    from services import converge_run, signatures, signature_store
    cur = signatures.current_signatures()
    _universe(monkeypatch, list(range(1, 6)))
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "2")
    calls = []
    import services.thumbnail, services.initializer
    orig_batch = services.thumbnail.generate_thumbnails_batch

    def fake_batch(records, progress_callback=None, overwrite=False, should_cancel=None):
        assert overwrite is True
        calls.append(len(records))
        if progress_callback:
            for idx in range(1, len(records) + 1):
                progress_callback(idx, len(records), idx)
        return [{"relative_path": r["relative_path"], "success": True, "orig_width": 1, "orig_height": 1} for r in records]

    monkeypatch.setattr(services.thumbnail, "generate_thumbnails_batch", fake_batch)
    monkeypatch.setattr(services.initializer, "_update_thumbnail_paths", lambda results: None)
    monkeypatch.setattr(os.path, "isfile", lambda p: True)

    # track signature batches
    batches = []
    orig_record = signature_store.record_signatures_batch
    def capture(recs, **kw):
        batches.append(list(recs))
        return orig_record(recs, **kw)
    monkeypatch.setattr(signature_store, "record_signatures_batch", capture)

    state = {'done': 0, 'success': 0, 'errors': 0}
    converge_run._state['running'] = True
    universe = {i: (f"/fake/{i}.jpg", f"{i}.jpg", ".jpg", "image") for i in range(1, 6)}
    # call with ordered ids
    converge_run._regen_thumbnails([1, 2, 3, 4, 5], universe, cur["thumbnail"], state)

    assert calls == [2, 2, 1]
    assert len(batches) == 3
    assert [len(b) for b in batches] == [2, 2, 1]
    assert state['done'] == 5
    assert state['success'] == 5
    assert state['errors'] == 0
    # all signatures persisted
    for fid in [1, 2, 3, 4, 5]:
        assert signature_store.get_signature(fid, "thumbnail") == cur["thumbnail"]


def test_chunk_interrupt_loses_at_most_one_chunk(monkeypatch):
    from services import converge_run, signatures, signature_store
    cur = signatures.current_signatures()
    _universe(monkeypatch, list(range(1, 7)))
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "2")
    import services.thumbnail, services.initializer

    call_index = {'n': 0}
    def fake_batch(records, progress_callback=None, overwrite=False, should_cancel=None):
        call_index['n'] += 1
        # first chunk succeeds and commits
        if progress_callback:
            for idx in range(1, len(records) + 1):
                progress_callback(idx, len(records), idx)
        if call_index['n'] == 1:
            return [{"relative_path": r["relative_path"], "success": True, "orig_width": 1, "orig_height": 1} for r in records]
        if call_index['n'] == 2:
            # simulate crash mid-second-chunk: return partial then flip running to False via side effect
            # we still return full second chunk success but external interruption prevents third chunk
            result = [{"relative_path": r["relative_path"], "success": True, "orig_width": 1, "orig_height": 1} for r in records]
            # flip running off to simulate external kill after this chunk commits
            converge_run._state['running'] = False
            return result
        # third chunk should not be reached
        raise AssertionError("third chunk should not execute after interruption")

    monkeypatch.setattr(services.thumbnail, "generate_thumbnails_batch", fake_batch)
    monkeypatch.setattr(services.initializer, "_update_thumbnail_paths", lambda results: None)
    monkeypatch.setattr(os.path, "isfile", lambda p: True)

    state = {'done': 0, 'success': 0, 'errors': 0}
    converge_run._state['running'] = True
    universe = {i: (f"/fake/{i}.jpg", f"{i}.jpg", ".jpg", "image") for i in range(1, 7)}
    converge_run._regen_thumbnails([1, 2, 3, 4, 5, 6], universe, cur["thumbnail"], state)

    # first two chunks (4 files) persisted, third chunk (5,6) not processed, at most one chunk lost (here exactly one chunk lost)
    assert state['done'] == 4
    assert state['success'] == 4
    assert signature_store.get_signature(1, "thumbnail") == cur["thumbnail"]
    assert signature_store.get_signature(2, "thumbnail") == cur["thumbnail"]
    assert signature_store.get_signature(3, "thumbnail") == cur["thumbnail"]
    assert signature_store.get_signature(4, "thumbnail") == cur["thumbnail"]
    assert signature_store.get_signature(5, "thumbnail") is None
    assert signature_store.get_signature(6, "thumbnail") is None

    # Simulate resume: next stale_missing planning should skip 1-4 and only target 5,6
    # Use run_convergence to verify planning excludes persisted
    _universe(monkeypatch, list(range(1, 7)))
    # set present face to avoid fanout; reuse isolated fixture
    from services import converge_run as cr2
    cr2._state['running'] = True
    # patch _regen to capture second run ids
    captured = []
    def capture_regen(file_ids, universe, thumb_sig, state):
        captured.extend(file_ids)
        # fake success for remaining
        for fid in file_ids:
            signature_store.record_signature(fid, "thumbnail", cur["thumbnail"])
        state['done'] += len(file_ids)
        state['success'] += len(file_ids)
    monkeypatch.setattr(cr2, "_regen_thumbnails", capture_regen)
    cr2.run_convergence({"thumbnail": "stale_missing"})
    assert set(captured) == {5, 6}


def test_chunk_skipped_accounting(monkeypatch):
    from services import converge_run, signatures, signature_store
    cur = signatures.current_signatures()
    _universe(monkeypatch, [1, 2, 3])
    monkeypatch.setenv("AISMART_THUMB_SIG_CHUNK", "2")
    import services.thumbnail, services.initializer
    def fake_batch(records, progress_callback=None, overwrite=False, should_cancel=None):
        if progress_callback:
            for idx in range(1, len(records) + 1):
                progress_callback(idx, len(records), idx)
        return [{"relative_path": r["relative_path"], "success": True, "orig_width": 1, "orig_height": 1} for r in records]
    monkeypatch.setattr(services.thumbnail, "generate_thumbnails_batch", fake_batch)
    monkeypatch.setattr(services.initializer, "_update_thumbnail_paths", lambda results: None)
    # file 2 missing on disk
    monkeypatch.setattr(os.path, "isfile", lambda p: not p.endswith("2.jpg"))
    state = {'done': 0, 'success': 0, 'errors': 0}
    converge_run._state['running'] = True
    universe = {
        1: ("/fake/1.jpg", "1.jpg", ".jpg", "image"),
        2: ("/fake/2.jpg", "2.jpg", ".jpg", "image"),
        3: ("/fake/3.jpg", "3.jpg", ".jpg", "image"),
    }
    converge_run._regen_thumbnails([1, 2, 3], universe, cur["thumbnail"], state)
    assert state['done'] == 3
    assert state['success'] == 2
    assert state['errors'] == 1
    assert signature_store.get_signature(1, "thumbnail") == cur["thumbnail"]
    assert signature_store.get_signature(2, "thumbnail") is None
    assert signature_store.get_signature(3, "thumbnail") == cur["thumbnail"]
