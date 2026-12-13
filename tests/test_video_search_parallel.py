"""Isolated video-index tests; no Gallery profile, DB, model, or GPU."""
import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def video(monkeypatch):
    # Production config may probe drives and cache the result. Load only this
    # service with inert profile constants so tests cannot do either.
    config = ModuleType("config")
    config.__dict__.update(
        CLIP_MODEL_NAME="unused", CLIP_PRETRAINED="unused", DATABASE_DIR="unused",
        DATABASE_PROFILE="isolated",
        HNSW_EF_CONSTRUCTION=8, HNSW_EF_SEARCH=8, HNSW_M=4, HNSW_THRESHOLD=100,
        ITOI_MODEL="clip", MODELS_DIR="unused", SIMILARITY_THRESHOLD=0.5,
        CURRENT_PROFILE="isolated",
    )
    path = Path(__file__).resolve().parents[1] / "services" / "video_search.py"
    spec = importlib.util.spec_from_file_location("_isolated_video_search", path)
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as scoped:
        scoped.setitem(sys.modules, "config", config)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def rig(video, monkeypatch):
    engine = video.VideoSearchEngine.__new__(video.VideoSearchEngine)
    engine._device = SimpleNamespace(type="cpu")
    engine._task_state = video.VideoIndexTaskState()
    assert engine.task_state.start()
    engine._index_type = "fake"
    engine._index_lock = threading.Lock()
    engine._model_type = 'clip'
    engine._embedding_dim = 2
    engine.parquet_path = "unused"
    engine.frame_records = []
    engine.index = None
    controller = threading.get_ident()
    batches = []
    publications = []

    def infer(tensors):
        assert threading.get_ident() == controller
        batches.append(tuple(tensors))
        return [np.array([tensor, tensor + 1], dtype=np.float32) for tensor in tensors]

    def build(features):
        assert threading.get_ident() == controller
        publications.append(("build", features.copy()))
        return object()

    def save(records):
        assert threading.get_ident() == controller
        publications.append(("save", list(records)))

    monkeypatch.setattr(engine, "_frame_signature", lambda frame: np.array([1.0, 0.0]))
    monkeypatch.setattr(engine, "_preprocess_frame_for_batch", lambda frame: int(frame[0, 0, 0]))
    monkeypatch.setattr(engine, "_encode_preprocessed_batch", infer)
    monkeypatch.setattr(engine, "_build_faiss_index", build)
    monkeypatch.setattr(engine, "_save_records_to_parquet", save)
    return SimpleNamespace(
        engine=engine, controller=controller, infer=infer, batches=batches, publications=publications,
    )


@pytest.fixture
def fake_cv2(monkeypatch):
    cv2 = ModuleType("cv2")
    cv2.CAP_PROP_POS_FRAMES = 1
    cv2.CAP_PROP_FRAME_WIDTH = 3
    cv2.CAP_PROP_FRAME_HEIGHT = 4
    cv2.CAP_PROP_FPS = 5
    cv2.CAP_PROP_FRAME_COUNT = 7
    state = SimpleNamespace(count=141, handles=[], on_encode_read=lambda index: None, misses=set())

    class Capture:
        def __init__(self, path):
            self.path = path
            self.owner = threading.get_ident()
            self.cursor = 0
            self.reads = []
            self.released = False
            # The service uses metadata, candidate probe, and encode captures.
            self.encoding = len(state.handles) % 3 == 2
            state.handles.append(self)

        def _check(self):
            assert threading.get_ident() == self.owner
            assert not self.released

        def isOpened(self):
            self._check()
            return True

        def get(self, prop):
            self._check()
            return {3: 1, 4: 1, 5: 4, 7: state.count}[prop]

        def set(self, prop, value):
            self._check()
            assert prop == cv2.CAP_PROP_POS_FRAMES
            self.cursor = value

        def grab(self):
            self._check()
            self.cursor += 1
            return self.cursor <= state.count

        def read(self):
            self._check()
            index = self.cursor
            self.cursor += 1
            self.reads.append(index)
            if self.encoding:
                state.on_encode_read(index)
            if index >= state.count or self.encoding and index in state.misses:
                return False, None
            return True, np.full((1, 1, 3), index, dtype=np.uint8)

        def release(self):
            self._check()
            self.released = True

    cv2.VideoCapture = Capture
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    return state


def _allow_all(rig, monkeypatch):
    monkeypatch.setattr(rig.engine, "_should_keep_frame", lambda *args: True)


def test_opt_in_and_cuda_default(video, monkeypatch):
    monkeypatch.delenv("AISMART_VIDEO_FRAME_PIPELINE", raising=False)
    assert video._frame_pipeline_enabled("cuda")
    assert not video._frame_pipeline_enabled("cpu")
    monkeypatch.setenv("AISMART_VIDEO_FRAME_PIPELINE", "0")
    assert not video._frame_pipeline_enabled("cuda")
    monkeypatch.setenv("AISMART_VIDEO_FRAME_PIPELINE", "1")
    assert video._frame_pipeline_enabled("cpu")


def test_actual_build_overlaps_decode_preprocess_and_inference(video, rig, fake_cv2, monkeypatch):
    monkeypatch.setenv("AISMART_VIDEO_FRAME_PIPELINE", "1")
    monkeypatch.setattr(video, "_frame_preprocess_workers", lambda: 2)
    _allow_all(rig, monkeypatch)
    first_prep = threading.Event()
    second_prep = threading.Event()
    first_infer = threading.Event()
    read_33_done = threading.Event()
    prep_owners = set()
    real_prepare = rig.engine._preprocess_frame_for_batch

    def on_read(index):
        if index == 4:
            assert first_prep.wait(5), "preparation and decoding were serialized"
        if index == 128:
            assert first_infer.wait(5), "inference did not start before candidate 33 finished"
            read_33_done.set()

    def prepare(frame):
        prep_owners.add(threading.get_ident())
        value = real_prepare(frame)
        if value == 0:
            first_prep.set()
            assert second_prep.wait(5), "preparation must allow later frames to finish first"
        elif value == 4:
            second_prep.set()
        return value

    def infer(tensors):
        if not rig.batches:
            assert rig.engine.task_state.snapshot()["encoded_done"] == 0
            first_infer.set()
            assert read_33_done.wait(5), "capture did not run during inference"
            assert 33 <= len(fake_cv2.handles[2].reads) <= 34
        return rig.infer(tensors)

    fake_cv2.on_encode_read = on_read
    monkeypatch.setattr(rig.engine, "_preprocess_frame_for_batch", prepare)
    monkeypatch.setattr(rig.engine, "_encode_preprocessed_batch", infer)
    rig.engine.build_index(["synthetic.mp4"])

    assert tuple(map(len, rig.batches)) == (32, 4)
    assert [ts for batch in rig.batches for ts in batch] == list(range(0, 141, 4))
    assert [record["timestamp_sec"] for record in rig.engine.frame_records] == list(range(36))
    assert [kind for kind, _ in rig.publications] == ["build", "save"]
    assert all(handle.released for handle in fake_cv2.handles)
    probe_owners = {handle.owner for handle in fake_cv2.handles[:2]}
    decode_owner = fake_cv2.handles[2].owner
    assert probe_owners == {rig.controller}
    assert decode_owner != rig.controller
    assert len(prep_owners) == 2 and prep_owners.isdisjoint({rig.controller, decode_owner})


def test_incremental_preserves_candidate_dedup_misses_and_publication(rig, fake_cv2, monkeypatch):
    engine = rig.engine
    monkeypatch.setattr(engine, "_frame_signature", lambda frame: (
        np.array([1.0, 0.0]) if int(frame[0, 0, 0]) < 6 else np.array([0.0, 1.0])
    ))
    fake_cv2.misses.add(8)
    fake_cv2.count = 19  # 4.75s, a shot change at 1.5s; read at 2s fails only on encoding.
    faiss = ModuleType("faiss")
    faiss.normalize_L2 = lambda features: None
    faiss.clone_index = lambda original: SimpleNamespace(add=original.add)
    monkeypatch.setitem(sys.modules, "faiss", faiss)
    original = [{"video_path": "old", "timestamp_sec": 2.0, "feature_vector": b"old"}]
    paths = ["second.mp4", "first.mp4"]
    runs = []

    def add(features):
        assert threading.get_ident() == rig.controller
        rig.publications.append(("add", features.copy()))

    for setting in ("0", "1"):
        monkeypatch.setenv("AISMART_VIDEO_FRAME_PIPELINE", setting)
        engine.frame_records = original.copy()
        engine.index = SimpleNamespace(add=add)
        rig.publications.clear()
        engine.incremental_update(iter(paths))
        assert [kind for kind, _ in rig.publications] == ["add", "save"]
        runs.append((engine.frame_records.copy(), engine.task_state.snapshot()))

    assert runs[0] == runs[1]
    records, state = runs[1]
    assert records[:1] == original
    assert [(r["video_path"], r["timestamp_sec"]) for r in records[1:]] == [
        (path, ts) for path in paths for ts in (0.0, 1.5, 3.0)
    ]
    assert state["candidate_total"] == state["candidate_done"] == 20
    assert state["encoded_total"] == state["encoded_done"] == 6
    assert all(handle.released for handle in fake_cv2.handles)


@pytest.mark.parametrize("setting", ["0", "1"])
@pytest.mark.parametrize("candidate_count,later_miss", [
    (35, False), (33, True), (32, False), (10, False),
])
def test_cancellation_is_observed_even_at_the_last_inference_batch(
    video, rig, fake_cv2, monkeypatch, setting, candidate_count, later_miss,
):
    engine = rig.engine
    monkeypatch.setenv("AISMART_VIDEO_FRAME_PIPELINE", setting)
    _allow_all(rig, monkeypatch)
    fake_cv2.count = 4 * (candidate_count - 1) + 1
    if later_miss:
        fake_cv2.misses.add(128)
    old_records = [{"video_path": "old"}]
    old_index = object()
    engine.frame_records = old_records
    engine.index = old_index

    def infer(tensors):
        engine.task_state.request_cancel()
        return rig.infer(tensors)

    monkeypatch.setattr(engine, "_encode_preprocessed_batch", infer)
    with pytest.raises(video.VideoIndexCancelledError):
        engine.build_index(["local.mp4"])
    assert engine.frame_records is old_records and engine.index is old_index
    assert not rig.publications
    assert engine.task_state.snapshot()["encoded_done"] == min(32, candidate_count)
    assert len(rig.batches) == 1
    assert all(handle.released for handle in fake_cv2.handles)
    assert not any(thread.name.startswith("video-frame-") for thread in threading.enumerate())


@pytest.mark.parametrize("failure_at", ["decode", "preprocess", "inference"])
def test_pipeline_error_closes_capture_and_workers_without_publication(
    rig, fake_cv2, monkeypatch, failure_at,
):
    monkeypatch.setenv("AISMART_VIDEO_FRAME_PIPELINE", "1")
    _allow_all(rig, monkeypatch)

    def fail(*args):
        raise RuntimeError(failure_at)

    if failure_at == "decode":
        fake_cv2.on_encode_read = fail
    elif failure_at == "preprocess":
        monkeypatch.setattr(rig.engine, "_preprocess_frame_for_batch", fail)
    else:
        monkeypatch.setattr(rig.engine, "_encode_preprocessed_batch", fail)
    with pytest.raises(RuntimeError, match=failure_at):
        rig.engine.build_index(["local.mp4"])
    assert not rig.publications
    assert all(handle.released for handle in fake_cv2.handles)
    assert not any(thread.name.startswith("video-frame-") for thread in threading.enumerate())


def test_native_opencv_capture_overlaps_inference_on_synthetic_mp4(rig, monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    # A relative path also works for OpenCV builds without Windows Unicode path support.
    monkeypatch.chdir(tmp_path)
    writer = cv2.VideoWriter("synthetic.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4, (32, 32))
    try:
        if not writer.isOpened():
            pytest.skip("OpenCV has no MP4 encoder")
        for index in range(137):
            writer.write(np.full((32, 32, 3), index, dtype=np.uint8))
    finally:
        writer.release()

    _allow_all(rig, monkeypatch)
    monkeypatch.setenv("AISMART_VIDEO_FRAME_PIPELINE", "0")
    rig.engine.build_index(["synthetic.mp4"])
    expected = rig.engine.frame_records.copy()
    assert len(expected) == 35
    rig.batches.clear()

    opened = []
    infer_started = threading.Event()
    native_read_during_infer = threading.Event()
    actual_capture = cv2.VideoCapture

    class Capture:
        def __init__(self, path):
            self.owner = threading.get_ident()
            self.handle = actual_capture(path)
            self.read_count = 0
            self.released = False
            opened.append(self)

        def __getattr__(self, name):
            assert threading.get_ident() == self.owner
            return getattr(self.handle, name)

        def read(self):
            assert threading.get_ident() == self.owner
            self.read_count += 1
            if len(opened) == 3 and self.read_count == 33:
                assert infer_started.wait(5)
                result = self.handle.read()
                assert result[0]
                native_read_during_infer.set()
                return result
            return self.handle.read()

        def release(self):
            assert threading.get_ident() == self.owner
            self.handle.release()
            self.released = True

    def infer(tensors):
        if not rig.batches:
            infer_started.set()
            assert native_read_during_infer.wait(5), "native capture and inference did not overlap"
        return rig.infer(tensors)

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(rig.engine, "_encode_preprocessed_batch", infer)
    monkeypatch.setenv("AISMART_VIDEO_FRAME_PIPELINE", "1")
    rig.engine.build_index(["synthetic.mp4"])
    assert rig.engine.frame_records == expected
    assert [capture.owner == rig.controller for capture in opened] == [True, True, False]
    assert all(capture.released for capture in opened)


def test_missing_configured_clip_does_not_fallback_or_touch_old_index(video, rig, monkeypatch):
    e = rig.engine
    e.index, e.frame_records = object(), [{"video_path": "previous"}]
    original = e.index, e.frame_records
    monkeypatch.setattr(video, 'ITOI_MODEL', 'clip')
    def missing():
        raise FileNotFoundError('failed')
    monkeypatch.setattr(e, '_load_clip', missing)
    monkeypatch.setattr(e, '_load_mobilenet', lambda: pytest.fail('must not use fallback'))
    with pytest.raises(video.VideoModelUnavailable, match='未改写'):
        e._load_model()
    assert (e.index, e.frame_records) == original and not rig.publications


@pytest.mark.parametrize('signature,dimensions,load', [('exact', 2, True), ('foreign', 2, False), ('exact', 3, False), (None, 2, False)])
def test_video_parquet_requires_exact_encoder_and_width(video, rig, monkeypatch, tmp_path, signature, dimensions, load):
    import pyarrow as pa
    import pyarrow.parquet as pq

    e = rig.engine
    p = tmp_path / 'video.parquet'
    e.parquet_path = str(p)
    columns = {'video_path': ['one.mp4'], 'timestamp_sec': [1.2],
               'feature_vector': [np.ones((dimensions,), dtype=np.float32).tobytes()]}
    if signature is not None:
        columns['encoder_signature'] = [signature]
    pq.write_table(pa.table(columns), p)
    monkeypatch.setattr(e, '_encoder_signature', lambda: 'exact')
    original_bytes = p.read_bytes()
    e._load_index_from_parquet()
    assert (e.index is not None) is load
    assert bool(e.frame_records) is load
    assert p.read_bytes() == original_bytes


def test_video_publish_keeps_old_file_and_snapshot_if_replace_fails(video, rig, monkeypatch, tmp_path):
    e = rig.engine
    p = tmp_path / 'video.parquet'
    e.parquet_path = str(p)
    p.write_bytes(b'old file content')
    e.index, e.frame_records = object(), [{"video_path": "old"}]
    old_index, old_records = e.index, e.frame_records
    # Exercise the real Parquet writing method, not the usual rig no-I/O double.
    monkeypatch.setattr(e, '_save_records_to_parquet', video.VideoSearchEngine._save_records_to_parquet.__get__(e))
    def fail(*args):
        raise OSError('injected atomic replace failure')
    monkeypatch.setattr('os.replace', fail)
    records = [{'video_path':'new.mp4','timestamp_sec':1.0,'feature_vector':np.zeros(2,np.float32).tobytes()}]
    with pytest.raises(OSError,match='replace failure'):
        e._publish_index(object(), records)
    assert p.read_bytes()==b'old file content'
    assert e.index is old_index and e.frame_records is old_records
    assert sorted(x.name for x in tmp_path.iterdir()) == ['video.parquet']


@pytest.mark.parametrize('mode',['build_index','incremental_update'])
@pytest.mark.parametrize('invalid',['empty','zero','nonfinite','wrong_dim'])
def test_bad_video_is_isolated_while_valid_videos_publish(rig, monkeypatch, tmp_path, mode, invalid):
    e = rig.engine
    old = tmp_path/'old.parquet'
    old.write_bytes(b'previous snapshot')
    e.parquet_path = str(old)
    def export(path):
        vector = np.ones(2, dtype=np.float32)
        if path == 'bad.mp4':
            if invalid == 'empty':
                return []
            if invalid == 'zero':
                vector[:] = 0
            elif invalid == 'nonfinite':
                vector[0] = np.nan
            else:
                vector = np.ones(3, dtype=np.float32)
        return [{'video_path':path,'timestamp_sec':0.0,'feature_vector':vector.tobytes()}]
    monkeypatch.setattr(e,'_extract_video_records',export)
    getattr(e, mode)(['good.mp4','bad.mp4'])
    report = e.task_state.snapshot()['result']
    assert (report['attempted'],report['decoded'],report['failed'],report['frames'],report['published']) == (2,1,1,1,True)
    assert [r['video_path'] for r in e.frame_records if r.get('video_path') == 'bad.mp4'] == []

    # When EVERY video fails, publication is still blocked with RuntimeError.
    with pytest.raises(RuntimeError):
        getattr(e, mode)(['bad.mp4'])


def test_cancel_after_serializing_new_parquet_preserves_old(video, rig, monkeypatch, tmp_path):
    import pyarrow.parquet as pq
    e = rig.engine
    e.parquet_path = str(tmp_path/'old.parquet')
    old = Path(e.parquet_path)
    old.write_bytes(b'previous snapshot')
    monkeypatch.setattr(e,'_save_records_to_parquet',video.VideoSearchEngine._save_records_to_parquet.__get__(e))
    write=pq.write_table
    def cancel_after_write(*args):
        write(*args)
        e.task_state.request_cancel()
    monkeypatch.setattr(pq, 'write_table', cancel_after_write)
    with pytest.raises(video.VideoIndexCancelledError):
        e._publish_index(object(),[{'video_path':'one.mp4','timestamp_sec':0,'feature_vector':np.ones(2,np.float32).tobytes()}])
    assert e.index is None and old.read_bytes() == b'previous snapshot'

