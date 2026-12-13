"""Offline caption concurrency/commit tests: fake providers, temporary media/SQLite.

Load the real implementation under a private name with config/models/httpx stubs.
Most tests use a fake ORM; transaction tests use only temporary SQLite databases
and isolated SQLAlchemy models, never production config, DBs, or real providers.
"""
import importlib.util
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue
import sqlite3
import sys
import threading
import types

import pytest
import sqlalchemy as _sa
from sqlalchemy.orm import declarative_base, sessionmaker


@dataclass(frozen=True)
class _Runtime:
    provider_id: str = "offline"
    provider_name: str = "Offline provider"
    model: str = "fake-model"
    base_url: str = "https://offline.invalid/v1"
    api_key: str = ""
    concurrency: int = 3
    timeout: int = 17
    video_timeout: int = 59
    max_tokens: int = 128
    temperature: float = 0.3
    description_prompt: str = "offline image prompt"
    video_description_prompt: str = "offline video prompt"
    request_protocol: str = "chat_completions"
    reasoning_effort: str = "off"

    @property
    def display_model(self):
        return self.provider_id + "/" + self.model

    def request_options(self):
        return {}


class _Column:
    def __eq__(self, other):
        return self

    def __ne__(self, other):
        return self

    def __invert__(self):
        return self

    def in_(self, values):
        return self

    def isnot(self, value):
        return self

    def startswith(self, value):
        return self


class _File:
    id = filename = file_type = relative_path = _Column()


class _Description:
    id = file_id = content = _Column()

    def __init__(self, file_id):
        self.file_id = file_id


class _Query:
    def __init__(self, session, rows, by_id=False):
        self.session = session
        self.rows = rows
        self.by_id = by_id
        self.file_id = None

    def filter(self, *args):
        self.session.check("filter")
        return self

    def filter_by(self, file_id):
        self.session.check("filter_by")
        self.file_id = file_id
        return self

    def all(self):
        self.session.check("all")
        return self.rows

    def count(self):
        self.session.check("count")
        return len(self.rows)

    def first(self):
        self.session.check("first")
        return self.session.records.get(self.file_id)


class _Session:
    def __init__(self, rows=()):
        self.owner = threading.get_ident()
        self.rows = list(rows)
        self.records = {}
        self.audit = []

    def check(self, operation):
        self.audit.append((operation, threading.get_ident()))
        assert threading.get_ident() == self.owner, "ORM session escaped its coordinator"

    def query(self, *columns):
        self.check("query")
        return _Query(self, self.rows)

    def add(self, row):
        self.check("add")
        self.records[row.file_id] = row

    def commit(self):
        self.check("commit")

    def rollback(self):
        self.check("rollback")

    def close(self):
        self.check("close")


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    config = types.ModuleType("config")
    config.LLM_MODEL_NAME = "offline"
    config.LLM_API_KEY = ""
    config.LLM_DESCRIPTION_PROMPT = "default image prompt"
    config.VIDEO_DESCRIPTION_PROMPT = "default video prompt"
    config.DESCRIPTION_DIR = ""
    config.VIDEO_EXTENSIONS = {".mp4"}
    config.GIF_EXTENSION = ".gif"
    monkeypatch.setitem(sys.modules, "config", config)

    registry = types.ModuleType("services.llm_provider_registry")
    registry.LLMRuntimeConfig = _Runtime
    registry.THINKING_ADAPTER_NONE = "none"
    registry.THINKING_ADAPTER_OPENAI = "openai_reasoning_effort"
    registry.THINKING_ADAPTER_QWEN = "qwen_enable_thinking"
    registry.get_active_runtime = lambda *_: pytest.fail("real runtime lookup is forbidden")
    monkeypatch.setitem(sys.modules, registry.__name__, registry)

    # Only the module-level image-policy assignment is needed in these tests.
    pil = types.ModuleType("PIL")
    pil.Image = types.SimpleNamespace(MAX_IMAGE_PIXELS=123)
    pil.ImageDraw = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "PIL", pil)

    database = types.ModuleType("models.database")
    database.File = _File
    database.FileDescription = _Description
    models = types.ModuleType("models")
    models.database = database
    monkeypatch.setitem(sys.modules, "models", models)
    monkeypatch.setitem(sys.modules, "models.database", database)

    sqlalchemy = types.ModuleType("sqlalchemy")
    sqlalchemy.func = types.SimpleNamespace(coalesce=lambda *_: _Column())
    monkeypatch.setitem(sys.modules, "sqlalchemy", sqlalchemy)

    security = types.ModuleType("services.security")
    security.source_relative_path = lambda value: str(tmp_path / value)
    monkeypatch.setitem(sys.modules, "services.security", security)

    clients = []
    httpx = types.ModuleType("httpx")

    class _Client:
        def __init__(self, timeout):
            self.timeout = timeout
            self.closed = False
            clients.append(self)

        def post(self, *args, **kwargs):
            pytest.fail("network calls are forbidden")

        def close(self):
            self.closed = True

    httpx.Client = _Client
    httpx.ConnectError = type("ConnectError", (Exception,), {})
    httpx.TimeoutException = type("TimeoutException", (Exception,), {})
    httpx.HTTPStatusError = type("HTTPStatusError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "httpx", httpx)

    name = "_offline_llm_description_parallel"
    path = Path(__file__).resolve().parents[1] / "services" / "llm_description.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.BatchDescriptionGenerator, "_load_stats", lambda self: None)
    monkeypatch.setattr(module.BatchDescriptionGenerator, "_save_stats", lambda self: None)
    monkeypatch.setattr(module.BatchDescriptionGenerator, "_get_db_counts", lambda self: (0, 0, 0))

    runtime = _Runtime()
    runtime_calls = []
    rows = []
    file_sessions = []
    desc_sessions = []

    def active_runtime(provider_id=None):
        runtime_calls.append(provider_id)
        return runtime

    def file_session():
        session = _Session(rows)
        file_sessions.append(session)
        return session

    def desc_session():
        session = _Session()
        desc_sessions.append(session)
        return session

    database.get_session = file_session
    database.get_desc_session = desc_session
    module.get_active_runtime = active_runtime

    def add_row(fid, kind="image"):
        filename = f"{fid}.{kind}"
        (tmp_path / filename).write_bytes(b"temporary offline media")
        row = types.SimpleNamespace(
            id=fid, filename=filename, relative_path=filename, file_type=kind,
        )
        rows.append(row)
        return (fid, filename, str(tmp_path / filename), kind, filename)

    return types.SimpleNamespace(
        module=module, runtime=runtime, rows=rows, add_row=add_row,
        clients=clients, runtime_calls=runtime_calls,
        file_sessions=file_sessions, desc_sessions=desc_sessions,
        database=database, tmp_path=tmp_path,
    )


def _assert_owned_sessions(env, owner):
    assert len(env.file_sessions) == len(env.desc_sessions) == 1
    for session in env.file_sessions + env.desc_sessions:
        assert session.owner == owner
        assert {tid for _, tid in session.audit} == {owner}
        assert session.audit[-1][0] == "close"


@pytest.mark.parametrize("concurrency", [1, 2, 3])
def test_batch_image_requests_overlap_but_orm_has_one_owner(isolated, monkeypatch, concurrency):
    env = isolated
    runtime = replace(env.runtime, concurrency=concurrency)
    monkeypatch.setattr(env.module, "get_active_runtime", lambda *_: runtime)
    for fid in range(1, 13):
        env.add_row(fid)
    barrier = threading.Barrier(concurrency)
    lock = threading.Lock()
    active = peak = 0
    request_threads = set()

    def generate(path, kind, client=None, runtime=None):
        nonlocal active, peak
        assert kind == "image" and client.timeout == runtime.timeout
        with lock:
            request_threads.add(threading.get_ident())
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=5)
            return "description-" + Path(path).stem, {"total_tokens": 5}
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(env.module, "generate_single_description", generate)
    gen = env.module.BatchDescriptionGenerator()
    owner = threading.get_ident()
    assert gen.run_foreground(file_ids=list(range(1, 13)))

    assert peak == concurrency
    assert len(request_threads) == concurrency and owner not in request_threads
    assert (gen.done, gen.success, gen.failed, gen.skipped) == (12, 12, 0, 0)
    assert gen.total_tokens == 60
    assert gen._inflight_files == gen._image_workers_alive == 0
    assert not gen.running
    _assert_owned_sessions(env, owner)
    session = env.desc_sessions[0]
    assert set(session.records) == set(range(1, 13))
    assert sum(op == "commit" for op, _ in session.audit) == 2  # ten + tail
    assert all(client.closed for client in env.clients)


@pytest.mark.parametrize("concurrency,expected_peak", [(3, 3), (8, 4)])
def test_independent_video_and_gif_requests_are_bounded_and_parallel(
    isolated, monkeypatch, concurrency, expected_peak,
):
    env = isolated
    runtime = replace(env.runtime, concurrency=concurrency)
    monkeypatch.setattr(env.module, "get_active_runtime", lambda *_: runtime)
    for fid in range(1, 13):
        env.add_row(fid, "gif" if fid % 2 == 0 else "video")
    assert env.module.MAX_VIDEO_DESCRIPTION_WORKERS == 4
    barrier = threading.Barrier(expected_peak)
    requests = []
    lock = threading.Lock()
    active = peak = 0

    def generate(path, kind, client=None, runtime=None):
        nonlocal active, peak
        assert client is None  # video generation owns longer-timeout request clients
        assert runtime.concurrency == concurrency
        with lock:
            requests.append((Path(path).stem, kind))
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=5)
            return "video description", {}
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(env.module, "generate_single_description", generate)
    gen = env.module.BatchDescriptionGenerator()
    assert gen.run_foreground(file_ids=list(range(1, 13)))
    assert peak == expected_peak and len(requests) == 12
    assert {kind for _, kind in requests} == {"video", "gif"}
    assert (gen.done, gen.success, gen.failed) == (12, 12, 0)
    assert gen._inflight_files == 0
    _assert_owned_sessions(env, threading.get_ident())


def test_append_uses_live_workers_and_keeps_provider_snapshot(isolated, monkeypatch):
    env = isolated
    env.add_row(1)
    env.add_row(2)
    appended = [env.add_row(3), env.add_row(4, "gif")]
    env.rows[:] = env.rows[:2]
    ready = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    calls = []
    initial_active = 0

    def generate(path, kind, client=None, runtime=None):
        nonlocal initial_active
        assert runtime is env.runtime
        with lock:
            calls.append((int(Path(path).stem), kind, client))
            if len(calls) <= 2:
                initial_active += 1
                if initial_active == 2:
                    ready.set()
        assert release.wait(timeout=5)
        return "description", {}

    monkeypatch.setattr(env.module, "generate_single_description", generate)
    gen = env.module.BatchDescriptionGenerator()
    monkeypatch.setattr(gen, "_resolve_items", lambda ids: [
        (1, "1.image", str(env.tmp_path / "1.image"), "image", "1.image"), *appended,
    ])
    coordinator = threading.Thread(target=gen.run_foreground, kwargs={"file_ids": [1, 2]})
    coordinator.start()
    try:
        assert ready.wait(timeout=5)
        assert gen.append_files([1, 3, 4]) == (True, 2, "")
        progress = gen.progress
        assert (progress["inflight"], progress["total"], progress["concurrency"]) == (2, 4, 3)
        assert progress["scope"] == "selected"
        monkeypatch.setattr(env.module, "get_active_runtime", lambda *_: pytest.fail("snapshot reloaded"))
    finally:
        release.set()
        coordinator.join(timeout=5)
    assert not coordinator.is_alive()
    assert {fid for fid, _, _ in calls} == {1, 2, 3, 4}
    assert len(calls) == 4
    assert all(client is env.clients[0] for _, kind, client in calls if kind == "image")
    assert all(client is None for _, kind, client in calls if kind == "gif")
    assert env.runtime_calls == [None]
    assert (gen.total, gen.done, gen.success) == (4, 4, 4)
    assert gen.provider_snapshot == {
        "id": env.runtime.provider_id, "name": env.runtime.provider_name, "model": env.runtime.model,
    }
    _assert_owned_sessions(env, coordinator.ident)


def test_cancel_stops_new_requests_and_joins_inflight_before_close(isolated, monkeypatch):
    env = isolated
    for fid in range(1, 9):
        env.add_row(fid)
    ready = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    calls = []

    def generate(path, kind, client=None, runtime=None):
        with lock:
            calls.append(path)
            if len(calls) == runtime.concurrency:
                ready.set()
        assert release.wait(timeout=5)
        assert not client.closed
        return "completed inflight description", {}

    monkeypatch.setattr(env.module, "generate_single_description", generate)
    gen = env.module.BatchDescriptionGenerator()
    monkeypatch.setattr(gen, "_resolve_items", lambda ids: [env.add_row(9)])
    coordinator = threading.Thread(target=gen.run_foreground, kwargs={"file_ids": list(range(1, 9))})
    coordinator.start()
    try:
        assert ready.wait(timeout=5)
        gen.cancel()
        assert gen.append_files([9])[0] is False
    finally:
        release.set()
        coordinator.join(timeout=5)
    assert not coordinator.is_alive()
    assert len(calls) == 3
    assert (gen.done, gen.success, gen.failed, gen.cancelled) == (3, 3, 0, True)
    assert len(gen._image_pending) == 5
    assert gen._inflight_files == gen._image_workers_alive == 0
    assert all(client.closed for client in env.clients)
    _assert_owned_sessions(env, coordinator.ident)


def test_generation_and_store_errors_are_isolated_on_the_owner(isolated, monkeypatch):
    env = isolated
    monkeypatch.setattr(env.module, "get_active_runtime", lambda *_: replace(env.runtime, concurrency=1))
    for fid in range(1, 5):
        env.add_row(fid)
    original_persist = env.module.persist_description

    def generate(path, kind, client=None, runtime=None):
        fid = int(Path(path).stem)
        if fid == 1:
            raise RuntimeError("generation failed")
        if fid == 2:
            return None, {"total_tokens": 2}
        if fid == 3:
            return env.module.INVALID_FILE_PREFIX + "broken]", {}
        return "store will fail", {}

    def persist(session, fid, *args, **kwargs):
        session.check("persist")
        if fid == 4:
            raise RuntimeError("store failed")
        return original_persist(session, fid, *args, **kwargs)

    monkeypatch.setattr(env.module, "generate_single_description", generate)
    monkeypatch.setattr(env.module, "persist_description", persist)
    gen = env.module.BatchDescriptionGenerator()
    assert gen.run_foreground(file_ids=[1, 2, 3, 4])
    assert (gen.done, gen.success, gen.failed, gen.skipped) == (4, 0, 4, 0)
    assert gen.total_tokens == 2
    assert any(op == "rollback" for op, _ in env.desc_sessions[0].audit)
    assert gen._inflight_files == 0
    _assert_owned_sessions(env, threading.get_ident())


def _ready_queue(env, count):
    gen = env.module.BatchDescriptionGenerator()
    assert gen._prepare_start(list(range(count)))
    gen._phase = "images"
    gen._image_pending = deque(
        (fid, str(fid), "unused", "image", str(fid)) for fid in range(count)
    )
    return gen


def test_slow_writer_backpressures_a_bounded_result_queue(isolated, monkeypatch):
    env = isolated
    gen = _ready_queue(env, 40)
    writer_started = threading.Event()
    producer_blocked = threading.Event()
    release = threading.Event()
    computed = []
    handled = []
    queues = []
    lock = threading.Lock()

    class ObservedQueue(Queue):
        def __init__(self, maxsize):
            super().__init__(maxsize)
            self.peak = 0
            queues.append(self)

        def _put(self, value):
            super()._put(value)
            self.peak = max(self.peak, len(self.queue))

        def put(self, value, *args, **kwargs):
            if self.full():
                producer_blocked.set()
            return super().put(value, *args, **kwargs)

    def process(item):
        with lock:
            computed.append(item[0])
        return item

    def handle(item):
        handled.append((item[0], threading.get_ident()))
        writer_started.set()
        assert release.wait(timeout=5)

    monkeypatch.setattr(env.module, "Queue", ObservedQueue)
    coordinator = threading.Thread(
        target=gen._run_parallel_queue,
        args=(gen._image_pending, process, handle, 2), kwargs={"appendable": True},
    )
    coordinator.start()
    try:
        assert writer_started.wait(timeout=5)
        assert producer_blocked.wait(timeout=5)
        with lock:
            assert len(computed) <= 5  # writer + N queued + at most N blocked workers
        assert queues[0].maxsize == queues[0].peak == 2
    finally:
        release.set()
        coordinator.join(timeout=5)
    assert not coordinator.is_alive()
    assert len(handled) == len(computed) == 40
    assert {tid for _, tid in handled} == {coordinator.ident}
    assert gen._inflight_files == gen._image_workers_alive == 0


def test_unexpected_compute_exception_is_delivered_to_coordinator(isolated):
    env = isolated
    gen = _ready_queue(env, 3)
    handled = []
    owner = threading.get_ident()

    def process(item):
        if item[0] == 1:
            raise RuntimeError("unexpected worker error")
        return ("ok", item[0], item[1], item[4], "description", {})

    def handle(result):
        assert threading.get_ident() == owner
        handled.append(result)

    gen._run_parallel_queue(gen._image_pending, process, handle, 2, appendable=True)
    assert len(handled) == 3
    assert [result[0] for result in handled if result[1] == 1] == ["error"]
    assert gen._inflight_files == gen._image_workers_alive == 0


def test_legacy_drain_sink_contract_keeps_append_and_retire_atomic(isolated, monkeypatch):
    env = isolated
    gen = _ready_queue(env, 1)
    gen._image_workers_alive = 1
    gen._pending_ids = {0}
    entered = threading.Event()
    release = threading.Event()
    delivered = []

    def process(item):
        entered.set()
        assert release.wait(timeout=5)
        return item

    monkeypatch.setattr(gen, "_resolve_items", lambda ids: [
        (9, "9", "unused", "image", "9"),
    ])
    worker = threading.Thread(target=gen._drain_image_queue, args=(process, delivered.append))
    worker.start()
    try:
        assert entered.wait(timeout=5)
        assert gen.append_files([9]) == (True, 1, "")
    finally:
        release.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert [item[0] for item in delivered] == [0, 9]
    assert gen._image_workers_alive == gen._inflight_files == 0
    assert gen.append_files([10])[0] is False


def test_writer_exception_drains_and_joins_workers_before_raising(isolated):
    env = isolated
    gen = _ready_queue(env, 30)
    computed = []
    failures = []

    def process(item):
        computed.append(item[0])
        return item

    def handle(result):
        raise RuntimeError("writer failed")

    def run():
        try:
            gen._run_parallel_queue(gen._image_pending, process, handle, 2, appendable=True)
        except RuntimeError as exc:
            failures.append(str(exc))

    coordinator = threading.Thread(target=run)
    coordinator.start()
    coordinator.join(timeout=5)
    assert not coordinator.is_alive()
    assert failures == ["writer failed"]
    assert gen._phase == "finalizing"
    assert gen._inflight_files == gen._image_workers_alive == 0
    assert len(computed) <= 5


def test_partial_worker_start_failure_joins_started_workers(isolated, monkeypatch):
    env = isolated
    gen = _ready_queue(env, 30)
    created = []

    class SometimesFailingThread(threading.Thread):
        def start(self):
            created.append(self)
            if len(created) == 2:
                raise RuntimeError("cannot start worker")
            super().start()

    monkeypatch.setattr(env.module, "threading", types.SimpleNamespace(
        Thread=SometimesFailingThread, Event=threading.Event,
    ))
    with pytest.raises(RuntimeError, match="cannot start worker"):
        gen._run_parallel_queue(gen._image_pending, lambda item: item, lambda result: None, 3, appendable=True)
    assert len(created) == 2 and not any(worker.is_alive() for worker in created)
    assert gen._inflight_files == gen._image_workers_alive == 0


def test_reusable_generation_has_no_persistence_until_explicit_store(isolated, monkeypatch):
    env = isolated
    item = env.add_row(1)
    monkeypatch.setattr(env.module, "_prepare_media", lambda *args, **kwargs: ("fake-b64", "image", None))
    monkeypatch.setattr(env.module, "_call_llm_sync", lambda *args, **kwargs: ("ok", {"total_tokens": 7}))
    content, usage = env.module.generate_single_description(item[2], runtime=env.runtime)
    assert (content, usage) == ("ok", {"total_tokens": 7})
    assert env.desc_sessions == []
    session = env.database.get_desc_session()
    env.module.persist_description(
        session, item[0], item[1], item[4], content,
        token_info=usage, runtime=env.runtime, commit=True,
    )
    assert session.records[1].content == "ok"
    assert session.records[1].model == env.runtime.display_model
    assert session.records[1].tokens == 7
    assert session.audit[-1][0] == "commit"
    assert {tid for _, tid in session.audit} == {threading.get_ident()}


def test_actual_generation_chain_overlaps_offline_http_requests(isolated, monkeypatch):
    env = isolated
    for fid in range(1, 7):
        env.add_row(fid)
    barrier = threading.Barrier(3)
    lock = threading.Lock()
    active = peak = 0
    request_threads = set()
    urls = []

    def post(client, url, json, headers):
        nonlocal active, peak
        assert client.timeout == env.runtime.timeout
        assert json["model"] == env.runtime.model
        assert json["messages"][0]["content"][1]["text"] == env.runtime.description_prompt
        with lock:
            active += 1
            peak = max(peak, active)
            request_threads.add(threading.get_ident())
            urls.append(url)
        try:
            barrier.wait(timeout=5)
            return types.SimpleNamespace(
                status_code=200, raise_for_status=lambda: None,
                json=lambda: {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                },
            )
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(sys.modules["httpx"].Client, "post", post)
    monkeypatch.setattr(env.module, "_prepare_media", lambda *args, **kwargs: ("fake-b64", "image", None))
    gen = env.module.BatchDescriptionGenerator()
    owner = threading.get_ident()
    assert gen.run_foreground(file_ids=list(range(1, 7)))
    assert peak == 3 and len(request_threads) == 3 and owner not in request_threads
    assert urls == [env.runtime.base_url + "/chat/completions"] * 6
    assert (gen.done, gen.success, gen.total_tokens) == (6, 6, 24)
    assert all(row.content == "ok" for row in env.desc_sessions[0].records.values())
    _assert_owned_sessions(env, owner)


def test_image_and_video_request_timeouts_are_preserved(isolated, monkeypatch):
    env = isolated
    response = types.SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 1}},
    )
    calls = []

    def post(client, runtime, messages, **kwargs):
        calls.append((client.timeout, runtime))
        return response, {}, runtime

    monkeypatch.setattr(env.module, "_post_llm", post)
    image, _ = env.module._call_llm_sync("fake-b64", runtime=env.runtime)
    video, _ = env.module._call_llm_multi_image(
        [{"timestamp": 0, "b64": "fake-b64"}], "prompt", runtime=env.runtime,
    )
    assert image == video == "ok"
    assert calls == [(env.runtime.timeout, env.runtime), (env.runtime.video_timeout, env.runtime)]
    assert all(client.closed for client in env.clients)


class _SQLiteTransactions(_Session):
    """Real temporary SQLite transaction semantics plus deterministic faults."""
    def __init__(self, path, fail_commits=(), commit_observer=None):
        super().__init__()
        self.connection = sqlite3.connect(path)
        self.connection.execute("CREATE TABLE descriptions(file_id INTEGER PRIMARY KEY, content TEXT)")
        self.connection.commit()
        self.fail_commits = set(fail_commits)
        self.commit_calls = 0
        self.commit_observer = commit_observer
        self.persisted = []

    def persist(self, fid, content):
        self.check("persist")
        self.connection.execute("INSERT OR REPLACE INTO descriptions VALUES (?, ?)", (fid, content))

    def commit(self):
        self.check("commit")
        self.commit_calls += 1
        if self.commit_observer:
            self.commit_observer(self)
        if self.commit_calls in self.fail_commits:
            raise sqlite3.OperationalError("injected commit failure")
        self.connection.commit()
        self.persisted = list(self.connection.execute("SELECT file_id, content FROM descriptions ORDER BY file_id"))

    def rollback(self):
        self.check("rollback")
        self.connection.rollback()
        self.persisted = list(self.connection.execute("SELECT file_id, content FROM descriptions ORDER BY file_id"))

    def close(self):
        self.check("close")
        self.connection.close()


def _sqlite_batch(env, monkeypatch, count, fail_commits=(), invalid_ids=(), commit_observer=None):
    for fid in range(1, count + 1):
        env.add_row(fid)
    monkeypatch.setattr(env.module, "get_active_runtime", lambda *_: replace(env.runtime, concurrency=1))
    gen = env.module.BatchDescriptionGenerator()

    def desc_session():
        session = _SQLiteTransactions(
            env.tmp_path / "offline-desc.sqlite", fail_commits, commit_observer,
        )
        env.desc_sessions.append(session)
        return session

    def persist(session, fid, filename, rel_path, content, **kwargs):
        session.persist(fid, content)
        return ""

    def generate(path, kind, client=None, runtime=None):
        fid = int(Path(path).stem)
        content = env.module.INVALID_FILE_PREFIX + "broken]" if fid in invalid_ids else f"description-{fid}"
        return content, {"total_tokens": 2}

    monkeypatch.setattr(env.database, "get_desc_session", desc_session)
    monkeypatch.setattr(env.module, "persist_description", persist)
    monkeypatch.setattr(env.module, "generate_single_description", generate)
    return gen


@pytest.mark.parametrize(
    "count,fail_commits,expected_success,expected_failed",
    [(12, (1,), 2, 10), (12, (2,), 10, 2), (3, (1,), 0, 3)],
)
def test_commit_failure_marks_exact_rolled_back_transaction(
    isolated, monkeypatch, count, fail_commits, expected_success, expected_failed,
):
    env = isolated
    gen = _sqlite_batch(env, monkeypatch, count, fail_commits=fail_commits)
    assert gen.run_foreground(file_ids=list(range(1, count + 1)))
    session = env.desc_sessions[0]
    assert (gen.done, gen.success, gen.failed, gen.skipped) == (count, expected_success, expected_failed, 0)
    assert len(session.persisted) == expected_success
    assert gen._processed_ids == {fid for fid, _ in session.persisted}
    assert gen._pending_ids == set()
    assert gen.total_tokens == count * 2  # consumed tokens are not rolled back
    assert gen.progress["failed"] > 0  # cli.py task caption's nonzero-return criterion
    _assert_owned_sessions(env, threading.get_ident())


def test_invalid_markers_are_not_counted_skipped_when_their_commit_fails(isolated, monkeypatch):
    env = isolated
    gen = _sqlite_batch(env, monkeypatch, 3, fail_commits=(1,), invalid_ids=(2,))
    assert gen.run_foreground(file_ids=[1, 2, 3])
    assert (gen.done, gen.success, gen.failed, gen.skipped) == (3, 0, 3, 0)
    assert env.desc_sessions[0].persisted == []
    assert gen._processed_ids == set()


def test_success_and_invalid_skip_are_published_only_after_commit(isolated, monkeypatch):
    env = isolated
    observations = []
    holder = {}

    def before_commit(session):
        progress = holder["gen"].progress
        observations.append((progress["success"], progress["skipped"], progress["failed"]))
        assert len(session.persisted) == 0
        assert holder["gen"]._processed_ids == set()

    gen = _sqlite_batch(env, monkeypatch, 3, invalid_ids=(2,), commit_observer=before_commit)
    holder["gen"] = gen
    assert gen.run_foreground(file_ids=[1, 2, 3])
    assert observations == [(0, 0, 0)]
    assert (gen.success, gen.skipped, gen.failed) == (2, 1, 0)
    assert gen._processed_ids == {1, 2, 3}


def test_store_failure_rolls_back_and_fails_prior_uncommitted_results(isolated, monkeypatch):
    env = isolated
    gen = _sqlite_batch(env, monkeypatch, 4)
    original_persist = env.module.persist_description

    def persist(session, fid, *args, **kwargs):
        if fid == 3:
            raise sqlite3.OperationalError("injected flush failure")
        return original_persist(session, fid, *args, **kwargs)

    monkeypatch.setattr(env.module, "persist_description", persist)
    assert gen.run_foreground(file_ids=[1, 2, 3, 4])
    assert (gen.done, gen.success, gen.failed, gen.skipped) == (4, 1, 3, 0)
    assert env.desc_sessions[0].persisted == [(4, "description-4")]
    assert gen._processed_ids == {4}
    assert gen._pending_ids == set()


def test_cancelled_tail_commit_failure_is_not_reported_as_success(isolated, monkeypatch):
    env = isolated
    gen = _sqlite_batch(env, monkeypatch, 8, fail_commits=(1,))
    original_persist = env.module.persist_description

    def persist(session, fid, *args, **kwargs):
        result = original_persist(session, fid, *args, **kwargs)
        gen.cancel()
        return result

    monkeypatch.setattr(env.module, "persist_description", persist)
    assert gen.run_foreground(file_ids=list(range(1, 9)))
    # The already in-flight bounded results may finish, but nothing committed.
    assert gen.cancelled and not gen.running
    assert gen.done >= 1 and gen.success == 0
    persisted_attempts = sum(op == "persist" for op, _ in env.desc_sessions[0].audit)
    assert gen.failed == persisted_attempts >= 1
    assert gen.failed <= gen.done  # a popped-but-cancelled item is not a failed write
    assert env.desc_sessions[0].persisted == []
    assert gen._processed_ids == set()


def test_aborted_batch_rolls_back_uncommitted_journal_and_reports_failure(isolated, monkeypatch):
    env = isolated
    gen = _sqlite_batch(env, monkeypatch, 3)

    def abort_after_result(pending, process, handle, *args, **kwargs):
        handle(process(pending.popleft()))
        raise RuntimeError("injected coordinator failure")

    monkeypatch.setattr(gen, "_run_parallel_queue", abort_after_result)
    assert gen.run_foreground(file_ids=[1, 2, 3])
    assert gen.success == 0 and gen.failed >= 1
    assert env.desc_sessions[0].persisted == []
    assert gen._processed_ids == set()
    assert not gen.running


def test_caption_cli_returns_failure_after_tail_commit_failure(isolated, monkeypatch):
    import services

    env = isolated
    gen = _sqlite_batch(env, monkeypatch, 3, fail_commits=(1,))
    monkeypatch.setattr(env.module, "get_batch_generator", lambda: gen)
    monkeypatch.setitem(sys.modules, "services.llm_description", env.module)
    monkeypatch.setattr(services, "llm_description", env.module, raising=False)
    name = "_offline_caption_cli"
    path = Path(__file__).resolve().parents[1] / "cli.py"
    spec = importlib.util.spec_from_file_location(name, path)
    cli = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, cli)
    spec.loader.exec_module(cli)
    assert cli.main(["task", "caption", "--file-ids", "1,2,3"]) == 1
    assert gen.progress["success"] == 0 and gen.progress["failed"] == 3
    assert env.desc_sessions[0].persisted == []


@pytest.mark.parametrize(
    "count,bad_fid,expected_persisted,expected_failed",
    [(12, 10, {11, 12}, 10), (12, 12, set(range(1, 11)), 2), (4, 2, {4}, 3)],
)
def test_real_sqlalchemy_constraint_failure_respects_transaction_counts(
    isolated, monkeypatch, count, bad_fid, expected_persisted, expected_failed,
):
    env = isolated
    # The default fixture stubs SQLAlchemy for all other tests. Restore the real
    # package before its SQLite dialect/plugin loader imports its submodules.
    monkeypatch.setitem(sys.modules, "sqlalchemy", _sa)
    base = declarative_base()

    class Description(base):
        __tablename__ = "descriptions"
        __table_args__ = (_sa.CheckConstraint("content <> 'bad'"),)
        id = _sa.Column(_sa.Integer, primary_key=True)
        file_id = _sa.Column(_sa.Integer, unique=True)
        content = _sa.Column(_sa.Text)
        source_file = _sa.Column(_sa.Text)
        source_filename = _sa.Column(_sa.Text)
        model = _sa.Column(_sa.Text)
        tokens = _sa.Column(_sa.Integer)

    engine = _sa.create_engine("sqlite:///" + str(env.tmp_path / "real-sqlalchemy.sqlite"))
    base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    owner = threading.get_ident()
    commits = []
    writes = []

    def desc_session():
        session = factory()
        env.desc_sessions.append(session)
        return session

    def check_owner(*args):
        assert threading.get_ident() == owner

    _sa.event.listen(engine, "before_cursor_execute", check_owner)
    _sa.event.listen(factory, "before_commit", lambda session: commits.append(threading.get_ident()))
    original_persist = env.module.persist_description

    def persist(session, *args, **kwargs):
        writes.append(threading.get_ident())
        return original_persist(session, *args, **kwargs)

    def generate(path, kind, client=None, runtime=None):
        fid = int(Path(path).stem)
        return ("bad" if fid == bad_fid else "description"), {"total_tokens": 2}

    for fid in range(1, count + 1):
        env.add_row(fid)
    monkeypatch.setitem(sys.modules, "sqlalchemy", _sa)
    monkeypatch.setattr(env.database, "FileDescription", Description)
    monkeypatch.setattr(env.database, "get_desc_session", desc_session)
    monkeypatch.setattr(env.module, "persist_description", persist)
    monkeypatch.setattr(env.module, "generate_single_description", generate)
    monkeypatch.setattr(env.module, "get_active_runtime", lambda *_: replace(env.runtime, concurrency=1))
    gen = env.module.BatchDescriptionGenerator()
    try:
        assert gen.run_foreground(file_ids=list(range(1, count + 1)))
        with factory() as reader:
            persisted = {fid for fid, in reader.query(Description.file_id).all()}
        assert persisted == expected_persisted
        assert (gen.success, gen.failed) == (len(expected_persisted), expected_failed)
        assert gen.done == count
        assert gen._processed_ids == persisted
        assert set(writes) == set(commits) == {owner}
        assert not gen.running and gen._inflight_files == 0
    finally:
        engine.dispose()

