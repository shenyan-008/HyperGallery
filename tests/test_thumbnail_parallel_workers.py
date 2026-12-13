"""Spawn/ordered-persistence regressions; only synthetic media and isolated stores."""

import os
import sqlite3
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import pytest
from PIL import Image


def _record(path, file_id, **overrides):
    return {
        'id': file_id, 'absolute_path': str(path), 'relative_path': path.name,
        'extension': path.suffix, 'file_type': 'image', **overrides,
    }


def _synchronized_compute(path, require_dimensions, settings):
    # Invoked by the real Windows-spawn pool; two images must overlap even if
    # scheduling load varies. JPEG cannot finish before the PNG has computed.
    import sys
    from services.thumbnail import _compute_pillow_thumbnail

    assert 'config' not in sys.modules and 'services.thumb_store' not in sys.modules
    path = Path(path)
    if path.name in {'a.jpg', 'b.png'}:
        path.with_suffix('.pid').write_text(str(os.getpid()), encoding='ascii')
    if path.name == 'a.jpg':
        deadline = time.monotonic() + 15
        while not (path.parent / 'b.ready').exists():
            if time.monotonic() >= deadline:
                raise RuntimeError('second worker did not overlap')
            time.sleep(0.01)
    result = _compute_pillow_thumbnail(str(path), require_dimensions, settings)
    if path.name == 'b.png':
        path.with_suffix('.ready').touch()
    return result


def _exit_worker(path, require_dimensions, settings):
    # Unexpected process loss, not an ordinary decoder/Python exception.
    os._exit(81)


@pytest.fixture
def pillow_batch(monkeypatch):
    from services import thumbnail

    monkeypatch.setattr(thumbnail, 'PYVIPS_AVAILABLE', False)
    monkeypatch.setattr(thumbnail.os, 'cpu_count', lambda: 8)
    monkeypatch.setenv('AISMART_THUMB_WORKERS', '2')
    monkeypatch.setenv('AISMART_THUMB_PROCESS_WORKERS', '2')
    return thumbnail


def test_real_spawn_output_and_sqlite_checkpoints_match_threads(tmp_path, monkeypatch, pillow_batch):
    import config
    from models import database
    from services import settings_store, signature_store, thumb_store, thumbnail_persistence
    from sqlalchemy import create_engine, text

    jpeg, png, bad = (tmp_path / name for name in ('a.jpg', 'b.png', 'c.jpeg'))
    exif = Image.Exif()
    exif[274] = 6
    Image.new('RGB', (21, 12), (5, 150, 200)).save(jpeg, exif=exif)
    Image.new('RGBA', (19, 31), (155, 25, 22, 110)).save(png)
    bad.write_bytes(b'not a valid JPEG')
    rows = [_record(path, i + 1) for i, path in enumerate((jpeg, png, bad))]
    monkeypatch.setattr(config, 'SETTINGS_DB_PATH', str(tmp_path / 'settings.db'))
    settings_store.set_setting('thumbnail_short_edge', '72')
    settings_store.set_setting('thumbnail_quality', '37')
    from services import signatures

    monkeypatch.setattr(pillow_batch, '_compute_pillow_thumbnail', _synchronized_compute)
    writer = os.getpid(), threading.get_ident()

    def run(processes):
        monkeypatch.setenv('AISMART_THUMB_PROCESS_WORKERS', str(processes))
        monkeypatch.setenv('AISMART_THUMB_WORKERS', str(processes or 1))
        thumb_path = tmp_path / f'blob-{processes}.db'
        sig_path = str(tmp_path / f'sig-{processes}.db')
        monkeypatch.setattr(config, 'SIG_DB_PATHS', {'thumbnail': sig_path})
        monkeypatch.setattr(config, 'ARTIFACT_SIG_DB_PATH', sig_path)
        engine = create_engine(f'sqlite:///{tmp_path / f"files-{processes}.db"}')
        monkeypatch.setattr(database, 'get_engine', lambda: engine)
        with engine.begin() as conn:
            conn.execute(text('CREATE TABLE files (id INTEGER PRIMARY KEY, thumbnail_path TEXT, '
                              'has_thumbnail INTEGER DEFAULT 0, width INTEGER, height INTEGER, resolution INTEGER)'))
            conn.execute(text('INSERT INTO files (id) VALUES (:id)'), [{'id': row['id']} for row in rows])
        events = []
        writes = []

        class Store(thumb_store.ThumbnailStore):
            def save(self, key, data, mime):
                writes.append((key, os.getpid(), threading.get_ident()))
                super().save(key, data, mime)
                events.append('blob')

        store = Store(str(thumb_path))
        store.initialize()
        monkeypatch.setattr(thumb_store, 'get_thumb_store', lambda: store)

        def metadata(results):
            # All successful BLOBs must already be committed before metadata.
            with sqlite3.connect(thumb_path) as conn:
                assert conn.execute('SELECT COUNT(*) FROM thumbnails').fetchone() == (2,)
            events.append('metadata')
            return thumbnail_persistence.update_thumbnail_metadata(results)

        def failure(records):
            events.append('failure')
            signature_store.record_failures_batch(records)

        def signature(records):
            events.append('signature')
            signature_store.record_signatures_batch(records)

        effective_sig = signatures.thumbnail_signature()
        stats = thumbnail_persistence.run_thumbnail_records(
            rows, signature=effective_sig, metadata_writer=metadata, failure_writer=failure,
            signature_writer=signature, progress_callback=lambda *a: events.append('progress'),
        )
        assert events == ['blob', 'blob', 'metadata', 'failure', 'signature', 'progress']
        assert [key for key, *_ in writes] == ['a', 'b']
        if processes:
            assert [(pid, tid) for _, pid, tid in writes] == [writer, writer]
        assert (stats['status'], stats['success'], stats['failed'], stats['last_committed_id']) == (
            'partial', 2, 1, 3,
        )
        try:
            with engine.connect() as conn:
                files = conn.execute(text('SELECT * FROM files ORDER BY id')).fetchall()
            with sqlite3.connect(thumb_path) as conn:
                blobs = conn.execute('SELECT key, data, mime_type FROM thumbnails ORDER BY key').fetchall()
            with sqlite3.connect(sig_path) as conn:
                sigs = conn.execute('SELECT file_id, signature FROM artifact_sig ORDER BY file_id').fetchall()
                failed = conn.execute('SELECT file_id, error_code FROM artifact_failure').fetchall()
            assert files[:2] == [(1, 'a', 1, 12, 21, 252), (2, 'b', 1, 19, 31, 589)]
            assert failed == [(3, 'image_header_unrecognized')]
            assert sigs == [(1, effective_sig), (2, effective_sig)]
            return files, blobs, sigs, failed
        finally:
            engine.dispose()

    baseline, isolated = run(0), run(2)
    assert baseline == isolated  # includes byte-for-byte BLOBs and MIME types
    pids = {int((tmp_path / f'{name}.pid').read_text(encoding='ascii')) for name in ('a', 'b')}
    assert len(pids) == 2 and os.getpid() not in pids


class _MemoryStore:
    def __init__(self):
        self.writes = []

    def exists(self, key):
        return False

    def save(self, key, data, mime):
        self.writes.append((key, data, mime))


def _install_fake_pool(monkeypatch, thumbnail, submissions, resolve):
    shutdowns = []

    class Pool:
        def __init__(self, *, max_workers, mp_context):
            assert max_workers == 2 and mp_context.get_start_method() == 'spawn'
            self.futures = []

        def submit(self, compute, path, dimensions, settings):
            assert compute is thumbnail._compute_pillow_thumbnail
            assert settings[:2] == (64, 50)
            future = Future()
            submissions.append(Path(path).name)
            self.futures.append(future)
            resolve(future, Path(path).stem)
            return future

        def shutdown(self, *, wait, cancel_futures):
            shutdowns.append((wait, cancel_futures))
            if cancel_futures:
                for future in self.futures:
                    future.cancel()

    monkeypatch.setattr(thumbnail, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(thumbnail, 'get_thumbnail_short_edge', lambda: 64)
    monkeypatch.setattr(thumbnail, 'get_thumbnail_quality', lambda: 50)
    return shutdowns


def _computed(stem):
    return (True, stem.encode('ascii'), 'image/webp', 120, 90, ''), ''


def _in_memory_checkpoint(one_batch, tmp_path):
    from services.thumbnail_persistence import run_thumbnail_batches

    receipts, events = [], []
    result = run_thumbnail_batches(
        lambda after, _: one_batch if not after else [], total=len(one_batch),
        signature='synthetic-signature', batch_started_callback=receipts.append, batch_callback=events.append,
        metadata_writer=lambda rows: {'updated_rows': len(rows)}, failure_writer=lambda rows: None,
        signature_writer=lambda rows: None,
    )
    return result, receipts, events


def test_hard_worker_exit_leaves_open_checkpoint_and_fresh_pool_recovers(tmp_path, monkeypatch, pillow_batch):
    from services import thumb_store

    paths = [tmp_path / f'{i}.jpg' for i in range(2)]
    for path in paths:
        Image.new('RGB', (16, 10)).save(path)
    rows = [_record(path, i + 1) for i, path in enumerate(paths)]
    store = _MemoryStore()
    monkeypatch.setattr(thumb_store, 'get_thumb_store', lambda: store)
    monkeypatch.setattr(pillow_batch, 'get_thumbnail_short_edge', lambda: 64)
    monkeypatch.setattr(pillow_batch, 'get_thumbnail_quality', lambda: 50)
    # Never retry a pool crash in the parent.
    monkeypatch.setattr(pillow_batch, '_generate_batch_record', lambda *a: pytest.fail('in-parent retry'))

    with monkeypatch.context() as crash:
        crash.setattr(pillow_batch, '_compute_pillow_thumbnail', _exit_worker)
        result, receipts, events = _in_memory_checkpoint(rows, tmp_path)
        assert (result['status'], result['last_committed_id'], result['processed']) == ('failed', 0, 0)
        assert 'lost a worker' in result['error_summary'][0]['error']
        assert receipts[0]['batch_ids'] == [1, 2] and not events[0]['committed']
        assert not store.writes

    result, receipts, events = _in_memory_checkpoint(rows, tmp_path)
    assert (result['status'], result['last_committed_id'], result['success']) == ('ok', 2, 2)
    assert receipts[0]['batch_ids'] == [1, 2] and events[0]['committed']
    assert [key for key, _, _ in store.writes] == ['0', '1']


def test_process_cancel_stops_at_bounded_window_and_returns_only_published_results(tmp_path, monkeypatch, pillow_batch):
    from services import thumb_store, thumbnail_persistence

    records = []
    for i in range(5):
        source = tmp_path / f'{i}.jpg'
        source.touch()
        records.append(_record(source, i + 1))
    store = _MemoryStore()
    monkeypatch.setattr(thumb_store, 'get_thumb_store', lambda: store)
    submissions, pending, persisted, events, progress = [], [], [], [], []

    def complete_one(future, stem):
        if stem == '0':
            future.set_result(_computed(stem))
        else:
            pending.append(future)

    shutdowns = _install_fake_pool(monkeypatch, pillow_batch, submissions, complete_one)
    common = dict(signature='s', metadata_writer=lambda rows: persisted.extend(rows),
                  failure_writer=lambda rows: None, signature_writer=lambda rows: None,
                  batch_callback=events.append, progress_callback=lambda *args: progress.append(args))
    cancelled = thumbnail_persistence.run_thumbnail_records(
        records, should_cancel=lambda: bool(store.writes), **common,
    )
    assert (cancelled['status'], cancelled['last_committed_id']) == ('interrupted', 0)
    assert [row['file_id'] for row in persisted] == [1]
    assert submissions == ['0.jpg', '1.jpg'] and shutdowns == [(True, True)]
    assert pending[0].cancelled() and not events[0]['committed'] and not progress

    _install_fake_pool(monkeypatch, pillow_batch, submissions, lambda future, stem: future.set_result(_computed(stem)))
    resumed = thumbnail_persistence.run_thumbnail_records(records, **common)
    assert (resumed['status'], resumed['last_committed_id'], resumed['success']) == ('ok', 5, 5)
    assert [key for key, _, _ in store.writes] == ['0', '0', '1', '2', '3', '4']
    assert events[-1]['committed'] and progress == [(5, 5, 5)]


def test_process_error_is_retryable_and_unverified_records_keep_legacy_route(tmp_path, monkeypatch, pillow_batch):
    from services import thumb_store

    store = _MemoryStore()
    monkeypatch.setattr(thumb_store, 'get_thumb_store', lambda: store)
    submissions, legacy = [], []

    def resolve(future, stem):
        if stem == 'broken':
            future.set_exception(ValueError('do not persist private details'))
        else:
            future.set_result(_computed(stem))

    _install_fake_pool(monkeypatch, pillow_batch, submissions, resolve)

    def generate_legacy(record, overwrite):
        legacy.append(record['relative_path'])
        return {'relative_path': record['relative_path'], 'success': True}

    monkeypatch.setattr(pillow_batch, '_generate_batch_record', generate_legacy)
    inputs = [
        ('movie.mp4', {'file_type': 'video'}), ('broken.jpeg', {}), ('ok.PNG', {}),
        ('raw.nef', {}), ('memory.png', {'src_data': b'raw input'}), ('metadata.jpg', {'overwrite': False}),
        ('art.psd', {}), ('animated.gif', {'file_type': 'gif'}), ('other.webp', {}),
    ]
    records = [_record(tmp_path / name, i, **overrides) for i, (name, overrides) in enumerate(inputs, 1)]
    results = pillow_batch.generate_thumbnails_batch(records, overwrite=True)
    assert [row['relative_path'] for row in results] == [name for name, _ in inputs]
    assert submissions == ['broken.jpeg', 'ok.PNG']
    assert legacy == [name for name, _ in inputs if name not in submissions]
    assert [key for key, *_ in store.writes] == ['ok']
    assert results[1]['error_code'] == 'thumbnail_internal_error'
    assert results[1]['diagnostic']['retry_disposition'] == 'retry_next_run'
    assert 'private details' not in repr(results[1])


def test_opt_in_count_respects_existing_limits_and_disables_with_pyvips(monkeypatch, pillow_batch):
    thumbnail = pillow_batch
    for value in ('0', '-2', 'bad', ''):
        monkeypatch.setenv('AISMART_THUMB_PROCESS_WORKERS', value)
        assert thumbnail._thumb_process_workers(8) == 0
    monkeypatch.setenv('AISMART_THUMB_PROCESS_WORKERS', '99')
    assert thumbnail._thumb_process_workers(8) == 4
    assert thumbnail._thumb_process_workers(1) == 1
    monkeypatch.setattr(thumbnail.os, 'cpu_count', lambda: 2)
    assert thumbnail._thumb_process_workers(8) == 2
    monkeypatch.setattr(thumbnail, 'PYVIPS_AVAILABLE', True)
    assert thumbnail._thumb_process_workers(8) == 0


@pytest.mark.parametrize('deny_at', ['init', 'submit'])
def test_pool_permission_error_preserves_checkpoint_and_cause(tmp_path, monkeypatch, pillow_batch, deny_at):
    from services import thumb_store

    store = _MemoryStore()
    monkeypatch.setattr(thumb_store, 'get_thumb_store', lambda: store)
    monkeypatch.setattr(pillow_batch, 'get_thumbnail_short_edge', lambda: 64)
    monkeypatch.setattr(pillow_batch, 'get_thumbnail_quality', lambda: 50)
    states = []

    class DeniedPool:
        def __init__(self, **kwargs):
            if deny_at == 'init':
                raise PermissionError('worker access denied')

        def submit(self, *args):
            raise PermissionError('worker access denied')

        def shutdown(self, **kwargs):
            states.append(kwargs)

    def no_fallback(*args):
        pytest.fail('must not silently fall back to the thread route')

    monkeypatch.setattr(pillow_batch, 'ProcessPoolExecutor', DeniedPool)
    monkeypatch.setattr(pillow_batch, '_threaded_thumbnails', no_fallback)
    source = tmp_path / 'a.jpg'
    Image.new('RGB', (20, 16)).save(source)
    result, receipts, events = _in_memory_checkpoint([_record(source, 1)], tmp_path)
    assert result['status'] == 'failed' and result['processed'] == result['last_committed_id'] == 0
    assert result['error_summary'][0]['error_code'] == 'thumbnail_worker_access_denied'
    assert 'worker access denied' in result['error_summary'][0]['error']
    assert len(receipts) == 1 and not events[0]['committed'] and not store.writes
    assert states == ([{'wait': True, 'cancel_futures': True}] if deny_at == 'submit' else [])

