"""运行批次并入（I-0537）：任务运行中新选择直接进当前批共享并发队列。

覆盖：append_files 守卫（阶段/在岗 worker/全库任务/未运行/空参）、
processed+pending 去重、图片/视频分流与计数、worker 循环与并入的锁互锁
（真线程）、取消排空、路由 merged 与回退 FIFO 排队。
"""
import asyncio
import threading
import time
from collections import deque


def _item(fid, kind='image'):
    return (fid, f'{fid}.{kind}', f'x/{fid}.{kind}', kind, f'x/{fid}.{kind}')


def _ready_generator(alive=2, phase='images'):
    from services.llm_description import BatchDescriptionGenerator

    gen = BatchDescriptionGenerator()
    assert gen._prepare_start([1, 2], overwrite=False) is True
    gen._phase = phase
    gen._image_workers_alive = alive
    gen._image_pending = deque([_item(1)])
    gen._video_pending = deque()
    gen._pending_ids = {1, 2}
    gen._processed_ids = set()
    gen.total = 2
    gen.total_files = 2
    return gen


def test_append_merges_and_splits_images_videos(monkeypatch):
    gen = _ready_generator()
    monkeypatch.setattr(
        gen, '_resolve_items', lambda ids: [_item(9), _item(10, 'video')], raising=False,
    )

    merged, added, reason = gen.append_files([9, 10])

    assert (merged, added, reason) == (True, 2, '')
    assert [item[0] for item in gen._image_pending] == [1, 9]
    assert [item[0] for item in gen._video_pending] == [10]
    assert gen.total == 4 and gen.total_files == 4
    assert gen._pending_ids == {1, 2, 9, 10}


def test_append_dedupes_processed_and_pending(monkeypatch):
    gen = _ready_generator()
    gen._processed_ids = {9}
    monkeypatch.setattr(
        gen, '_resolve_items', lambda ids: [_item(9), _item(10)], raising=False,
    )

    merged, added, _ = gen.append_files([9, 10])
    assert (merged, added) == (True, 1)

    merged2, added2, reason2 = gen.append_files([10])
    assert (merged2, added2, reason2) == (False, 0, 'duplicate')


def test_append_guards_phase_worker_scope_running(monkeypatch):
    def _noop_resolve(ids):
        return [_item(9)]

    gen_phase = _ready_generator(phase='videos')
    monkeypatch.setattr(gen_phase, '_resolve_items', _noop_resolve, raising=False)
    assert gen_phase.append_files([9])[0] is False

    gen_worker = _ready_generator(alive=0)
    monkeypatch.setattr(gen_worker, '_resolve_items', _noop_resolve, raising=False)
    assert gen_worker.append_files([9])[0] is False

    gen_scope = _ready_generator()
    gen_scope._selected_scope = False
    monkeypatch.setattr(gen_scope, '_resolve_items', _noop_resolve, raising=False)
    assert gen_scope.append_files([9])[0] is False

    gen_stopped = _ready_generator()
    gen_stopped.running = False
    monkeypatch.setattr(gen_stopped, '_resolve_items', _noop_resolve, raising=False)
    assert gen_stopped.append_files([9])[0] is False

    gen_empty = _ready_generator()
    assert gen_empty.append_files(None) == (False, 0, 'empty')


def test_appended_file_is_pulled_by_live_worker(monkeypatch):
    gen = _ready_generator(alive=1)
    gen.total = 1
    gen.total_files = 1
    release = threading.Event()
    seen = []

    def fake_process(item):
        seen.append(item[0])
        release.wait(timeout=5)
        return ('ok', item[0], item[1], item[4], '描述' * 15, {})

    def fake_handler(result):
        with gen._lock:
            gen.done += 1
            gen.success += 1

    worker = threading.Thread(
        target=gen._drain_image_queue, args=(fake_process, fake_handler), daemon=True,
    )
    worker.start()
    time.sleep(0.05)
    assert gen._inflight_files == 1

    monkeypatch.setattr(gen, '_resolve_items', lambda ids: [_item(9)], raising=False)
    merged, added, _ = gen.append_files([9])
    assert (merged, added) == (True, 1)

    release.set()
    worker.join(timeout=5)
    assert seen == [1, 9]
    assert gen._image_workers_alive == 0
    assert gen._inflight_files == 0
    assert gen.total == 2


def test_cancel_stops_drain_with_pending_left():
    gen = _ready_generator(alive=1)
    gen._image_pending = deque([_item(1), _item(2)])
    gen.total = 2
    started = threading.Event()

    def fake_process(item):
        started.set()
        time.sleep(0.05)
        gen.cancelled = True
        return ('cancelled', item[0], item[1], item[4], None, {})

    def fake_handler(result):
        with gen._lock:
            gen.done += 1

    worker = threading.Thread(
        target=gen._drain_image_queue, args=(fake_process, fake_handler), daemon=True,
    )
    worker.start()
    worker.join(timeout=5)

    assert started.is_set()
    assert [item[0] for item in gen._image_pending] == [2]
    assert gen._image_workers_alive == 0
    assert gen._inflight_files == 0


def test_progress_exposes_inflight_and_concurrency():
    gen = _ready_generator()
    gen._inflight_files = 5
    gen._concurrency = 8

    progress = gen.progress

    assert progress['inflight'] == 5
    assert progress['concurrency'] == 8


def test_caption_start_route_merges_into_running_batch(monkeypatch):
    from routes import cli_tasks as rt
    import services.cli_command_center as cc

    class FakeGen:
        running = True

        def append_files(self, ids):
            assert ids == [7, 8]
            return True, 2, ''

        @property
        def progress(self):
            return {'total': 4, 'done': 2}

    monkeypatch.setattr('services.llm_description.get_batch_generator', lambda: FakeGen())
    calls = []
    monkeypatch.setattr(
        cc, 'start_task', lambda key, argv: calls.append((key, argv)) or {'status': 'started'},
    )

    result = asyncio.run(rt.start_cli_task('caption', {'file_ids': [7, 8]}))

    assert result['status'] == 'merged'
    assert result['added'] == 2
    assert result['total'] == 4
    assert calls == []


def test_caption_start_route_falls_back_to_queue_when_merge_refused(monkeypatch):
    from routes import cli_tasks as rt
    import services.cli_command_center as cc

    class FakeGen:
        running = True

        def append_files(self, ids):
            return False, 0, 'phase'

        @property
        def progress(self):
            return {'total': 4, 'done': 4}

    monkeypatch.setattr('services.llm_description.get_batch_generator', lambda: FakeGen())
    calls = []
    monkeypatch.setattr(
        cc, 'start_task', lambda key, argv: calls.append((key, argv)) or {'status': 'queued', 'position': 1},
    )

    result = asyncio.run(rt.start_cli_task('caption', {'file_ids': [7], 'overwrite': True}))

    assert result['status'] == 'queued'
    assert calls == [('caption', ['task', 'caption', '--overwrite', '--file-ids', '7'])]


def test_caption_start_route_rejects_invalid_file_ids_without_touching_generator(monkeypatch):
    from routes import cli_tasks as rt

    def _boom():
        raise AssertionError('generator must not be touched for invalid input')

    monkeypatch.setattr('services.llm_description.get_batch_generator', _boom)

    result = asyncio.run(rt.start_cli_task('caption', {'file_ids': []}))

    assert result['status'] == 'error'
    assert 'file_ids' in result['message']
