"""Exercise real worker overlap at the local converge boundaries without models or library writes."""
import threading
from types import SimpleNamespace

import pytest


def _state():
    return {'running': True, 'done': 0, 'success': 0, 'errors': 0}


def test_ordered_window_and_cancellation_releases_unconsumed_results():
    from services.parallel_batches import ordered_parallel

    barrier = threading.Barrier(2, timeout=3)
    started = []
    discarded = []
    cancel = threading.Event()

    def prepare(item):
        started.append(item)
        barrier.wait()
        return item * 10

    with ordered_parallel(range(20), prepare, workers=2, window=2,
                          stopped=cancel.is_set, discard=discarded.append) as prepared:
        item, future = next(prepared)
        assert (item, future.result()) == (0, 0)
        cancel.set()
        assert list(prepared) == []
    assert set(started) == {0, 1}
    assert discarded == [10]


@pytest.mark.parametrize('dimension', ['tags_wd', 'tags_ram'])
def test_local_tags_prepare_on_two_threads_then_tag_in_order(monkeypatch, dimension):
    from services import converge_run, gpu_remote_inference, ondemand_pipeline, thumb_store
    monkeypatch.setattr(thumb_store, 'get_thumb_store', object)

    monkeypatch.setenv('AISMART_LOCAL_TAG_PREP_WORKERS', '2')
    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: False)
    monkeypatch.setattr(converge_run, '_dimension_source', lambda dim: 'thumbnail')
    barrier = threading.Barrier(2, timeout=3)
    owner = threading.get_ident()
    prepared_by = set()
    writes = []
    closed = []
    state = _state()

    def prepare(fid, path, *, dimension, relative_path, input_source):
        assert input_source == 'thumbnail'
        assert relative_path == path
        prepared_by.add(threading.get_ident())
        barrier.wait()
        return SimpleNamespace(id=fid, close=lambda: closed.append(fid))

    def runner(file_id, path, *, overwrite, prepared_input):
        assert threading.get_ident() == owner and overwrite
        assert prepared_input.id == file_id
        writes.append(file_id)

    monkeypatch.setattr(ondemand_pipeline, '_prepare_local_tag_input', prepare)
    monkeypatch.setattr(ondemand_pipeline, '_run_wd_tagger' if dimension == 'tags_wd' else '_run_ram_tagger', runner)
    universe = {i: (f'{i}.jpg', f'{i}.jpg', '.jpg', 'image') for i in (1, 2)}
    converge_run._run_tag_dimension(dimension, list(universe), universe, state)
    assert len(prepared_by) == 2 and owner not in prepared_by
    assert writes == closed == [1, 2]
    assert state['success'] == state['done'] == 2 and state['errors'] == 0


def test_local_scene_prepares_then_runs_single_model_and_writer(monkeypatch):
    from models import database
    from services import converge_run, gpu_remote_inference, signature_store, signatures, tag_store

    monkeypatch.setenv('AISMART_SCENE_PREP_WORKERS', '2')
    monkeypatch.setattr(gpu_remote_inference, 'enabled', lambda: False)
    monkeypatch.setattr(converge_run, '_dimension_source', lambda dim: 'original')
    monkeypatch.setattr(converge_run, '_scene_model', lambda: (None, None, 'transform', None))
    monkeypatch.setattr(signatures, 'scene_signature', lambda: 'scene-current')
    owner = threading.get_ident()
    barrier = threading.Barrier(2, timeout=3)
    prep = set()
    events = []
    state = _state()

    def prepare(meta, input_source, transform, thumb_store):
        assert (input_source, transform, thumb_store) == ('original', 'transform', None)
        prep.add(threading.get_ident())
        barrier.wait()
        return meta[1]

    def infer(model, tensor, k):
        assert threading.get_ident() == owner and k == 25
        events.append(('infer', tensor))
        return []

    class Session:
        def query(self, *args):
            assert threading.get_ident() == owner
            return self
        def filter_by(self, **kwargs):
            return self
        def delete(self):
            pass
        def commit(self):
            events.append(('commit', None))
        def close(self):
            pass
        def rollback(self):
            pytest.fail('unexpected rollback')

    monkeypatch.setattr(converge_run, '_prepare_scene_tensor', prepare)
    monkeypatch.setattr(converge_run, '_scene_topk_prepared', infer)
    monkeypatch.setattr(database, 'get_tag_session', lambda source: Session())
    monkeypatch.setattr(tag_store, 'record_tag_store_change', lambda *args, **kwargs: None)
    monkeypatch.setattr(signature_store, 'record_signature', lambda fid, dimension, sig: events.append(('signature', fid)))
    universe = {i: (f'{i}.jpg', f'{i}.jpg', '.jpg', 'image') for i in (1, 2)}
    converge_run._run_scene_dimension(list(universe), universe, state)
    assert len(prep) == 2 and owner not in prep
    assert events == [('infer', '1.jpg'), ('commit', None), ('signature', 1),
                      ('infer', '2.jpg'), ('commit', None), ('signature', 2)]
    assert state['success'] == state['done'] == 2 and state['errors'] == 0


def test_converge_llm_calls_only_io_in_workers_then_persists_before_signing(monkeypatch, tmp_path):
    from models import database
    from services import converge_run, llm_description, signatures, signature_store

    runtime = SimpleNamespace(concurrency=2)
    monkeypatch.setattr(converge_run, '_dimension_source', lambda dim: 'original')
    monkeypatch.setattr(signatures, 'llm_signature', lambda snap: 'llm-current' if snap is runtime else 'wrong')
    owner = threading.get_ident()
    barrier = threading.Barrier(2, timeout=3)
    requests = set()
    events = []
    state = _state()
    paths = [tmp_path / f'{i}.jpg' for i in (1, 2)]
    for path in paths:
        path.write_bytes(b'fake')

    def generate(path, file_type, *, runtime):
        assert file_type == 'image'
        requests.add(threading.get_ident())
        barrier.wait()
        return 'generated', {'tokens': 1}

    def persist(session, fid, name, rel, text, *, token_info, runtime, commit):
        assert threading.get_ident() == owner and commit
        assert (name, rel, text, token_info) == (f'{fid}.jpg', f'{fid}.jpg', 'generated', {'tokens': 1})
        events.append(('persist', fid))

    def session():
        assert threading.get_ident() == owner
        return SimpleNamespace(close=lambda: events.append(('close', None)), rollback=lambda: pytest.fail('rollback'))

    monkeypatch.setattr(database, 'get_desc_session', session)
    monkeypatch.setattr(llm_description, 'generate_single_description', generate)
    monkeypatch.setattr(llm_description, 'persist_description', persist)
    monkeypatch.setattr(signature_store, 'record_signature', lambda fid, dimension, sig: events.append(('signature', fid)))
    universe = {i: (str(path), path.name, '.jpg', 'image') for i, path in enumerate(paths, 1)}
    converge_run._run_llm_dimension(list(universe), universe, state, runtime=runtime)
    assert len(requests) == 2 and owner not in requests
    assert events == [('persist', 1), ('close', None), ('signature', 1),
                      ('persist', 2), ('close', None), ('signature', 2)]
    assert state['success'] == state['done'] == 2 and state['errors'] == 0
