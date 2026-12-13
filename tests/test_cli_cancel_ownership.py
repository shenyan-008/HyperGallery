"""Exact stop contracts with real command threads, HTTP routing and worker joins."""
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services import cli_command_center as cc
from services.task_control import CANCELLED_EXIT_CODE
from routes.cli_tasks import cli_tasks_router


@pytest.fixture
def center(monkeypatch):
    for name, value in {'_tasks': {}, '_queues': {}, '_latest_by_key': {},
                        '_execution_generation_by_key': {}, '_seq': 0}.items():
        monkeypatch.setattr(cc, name, value)
    app = FastAPI()
    app.include_router(cli_tasks_router)
    with TestClient(app) as client:
        yield client
    for task in list(cc._tasks.values()):
        thread = task.get('_thread')
        if thread is not None:
            thread.join(5)
            assert not thread.is_alive()


def start(client, key):
    return client.post(f'/api/cli/tasks/{key}/start', json={}).json()


def params(t):
    return {k:t[k] for k in ('task_id', 'execution_generation')}


def cancel(client, task, **overrides):
    args = params(task) | overrides
    return client.post(f'/api/cli/tasks/{task["key"]}/cancel', params=args).json()


def terminal(client, task):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = client.get(f'/api/cli/tasks/{task["key"]}/status', params=params(task)).json()
        if result.get('done'):
            return result
        time.sleep(0.01)
    pytest.fail(f'command owner did not finish: {task}')


@pytest.mark.parametrize('exit_code', [0, 1, CANCELLED_EXIT_CODE])
def test_cancel_ack_timeout_and_actual_terminal_http(center, monkeypatch, exit_code):
    import cli
    entered, stopping, release = (threading.Event() for _ in range(3))

    def execute(argv, task_id, cancel_event):
        entered.set()
        assert cancel_event.wait(5)
        stopping.set()
        assert release.wait(5)
        return exit_code

    monkeypatch.setattr(cli, 'main', execute)
    monkeypatch.setattr(cc, '_CANCEL_SAFE_BOUNDARY_TIMEOUT', 0)
    task = start(center, 'scan')
    try:
        assert entered.wait(3)
        assert center.post('/api/cli/tasks/scan/cancel').status_code == 422
        assert cancel(center, task, execution_generation=task['execution_generation'] + 1)['status'] == 'stale_generation'
        assert center.post('/api/cli/tasks/integrity/cancel', params=params(task)).json()['status'] == 'not_found'
        assert not stopping.is_set()
        ack = cancel(center, task)
        assert stopping.wait(3)
        assert ack['running'] and ack['status'] == 'cancelling'
        assert ack['cancel_receipt'] == {'stopped':False, 'timed_out':True}
        assert not ack['cancel_confirmed']
    finally:
        release.set()
    ended = terminal(center, task)
    assert ended['cancel_receipt'] == {'stopped':True,'timed_out':False}
    assert ended['status'] == {0:'done',1:'error',130:'cancelled'}[exit_code]
    assert ended['cancel_confirmed'] == (exit_code == CANCELLED_EXIT_CODE)


def test_backoff_owner_cannot_cancel_another_executor(center, monkeypatch):
    import cli
    from services import converge_run
    waiting, running, release = (threading.Event() for _ in range(3))

    def execute(**kwargs):
        owner = converge_run.get_state()['owner_task_id']
        key = cc._tasks[owner]['key']
        if key == 'colors':
            with converge_run._lock:
                converge_run._state.update(running=False, errors=1, status_text='retryable failure')
        else:
            running.set()
            assert release.wait(5)
            with converge_run._lock:
                converge_run._state.update(running=False, errors=0, status_text='finished')

    real_wait = cli._wait_before_retry

    def entering_backoff(seconds, event):
        waiting.set()
        return real_wait(seconds, event)

    monkeypatch.setattr(converge_run, 'run_convergence', execute)
    monkeypatch.setattr(cli, '_wait_before_retry', entering_backoff)
    first = start(center, 'colors')
    assert waiting.wait(3)
    second = start(center, 'thumbnail')
    try:
        assert running.wait(3)
        cancel(center, first)
        assert terminal(center, first)['cancel_confirmed']
        assert converge_run.get_state()['owner_task_id'] == second['task_id']
        assert converge_run.get_state()['running']
    finally:
        release.set()
    assert terminal(center, second)['status'] == 'done'
    third = start(center, 'colors')
    try:
        assert third['execution_generation'] == first['execution_generation'] + 1
        assert cancel(center, first)['status'] == 'stale_generation'
        assert not cc.get_task('colors', third['task_id'])['cancel_requested']
    finally:
        cancel(center, third)
        terminal(center, third)


def test_executor_drains_before_cancelled_status(center, monkeypatch):
    from services import converge_run
    started, unwinding, finished = (threading.Event() for _ in range(3))

    def execute(**kwargs):
        started.set()
        deadline = time.monotonic() + 5
        while converge_run.get_state()['running'] and time.monotonic() < deadline:
            time.sleep(0.005)
        assert not converge_run.get_state()['running']
        unwinding.set()
        assert finished.wait(5)  # e.g. ThreadPoolExecutor.shutdown(wait=True)
        with converge_run._lock:
            converge_run._state['status_text'] = 'cancelled'

    monkeypatch.setattr(converge_run, 'run_convergence', execute)
    t = start(center, 'thumbnail')
    try:
        assert started.wait(3)
        ack = cancel(center, t)
        assert unwinding.wait(3)
        assert ack['running'] and not ack['cancel_confirmed']
        stat = cc.get_task(t['key'], t['task_id'])
        assert stat['running'] and not stat['cancel_receipt']['stopped']
    finally:
        finished.set()
    assert terminal(center, t)['cancel_confirmed']


def test_thumbnail_permission_failure_keeps_original_error_and_never_retries(center, monkeypatch):
    import cli
    from services import convergence, converge_run, signature_store, thumbnail_persistence

    calls = []
    backoffs = []
    def denied(*args, **kwargs):
        calls.append(1)
        return {'status': 'failed', 'processed': 0, 'success': 0, 'failed': 0,
                'error_summary': [{'stage': 'generation', 'batch': 1,
                                   'error_code': 'thumbnail_worker_access_denied',
                                   'error': '[WinError 5] 拒绝访问'}]}

    monkeypatch.setattr(thumbnail_persistence, 'run_thumbnail_records', denied)
    monkeypatch.setattr(converge_run, '_image_universe', lambda **_: {1: ('a.jpg', 'a.jpg', '.jpg', 'image')})
    monkeypatch.setattr(converge_run, '_post_run_cleanup', lambda: None)
    monkeypatch.setattr(converge_run, '_adopt_existing_artifacts_as_current_signatures', lambda *_: None)
    monkeypatch.setattr(converge_run, '_thumbnail_present_file_ids', lambda _: set())
    for key in ('current_file_ids', 'current_failure_file_ids', 'failure_file_ids_requiring_diagnosis'):
        monkeypatch.setattr(signature_store, key, lambda *_: set())
    monkeypatch.setattr(convergence, 'files_to_process', lambda *_, **__: [1])
    monkeypatch.setattr(converge_run, '_audit_thumbnail_completion', lambda *_: ({'healthy':False, 'source_quality_healthy':True}, ''))
    def unexpected_backoff(*args):
        backoffs.append(args)
        raise RuntimeError('deterministic denial must not retry')
    monkeypatch.setattr(cli, '_wait_before_retry', unexpected_backoff)
    task = start(center, 'thumbnail')
    end = terminal(center, task)
    assert end['status'] == 'error' and end['return_code'] == 1 and not end['cancel_confirmed']
    assert end['error'] == '[WinError 5] 拒绝访问' and 'threshold' not in end['progress']['status_text']
    assert end['progress']['fatal_error']['recoverable'] is False
    assert calls == [1] and not backoffs
