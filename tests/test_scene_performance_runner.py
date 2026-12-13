# PURPOSE: Verify the formal Scene campaign CLI, exact measurement boundary, and isolated call chain.
# WHEN: Change the authorized Scene performance runner, monitor completion sink, or scratch driver.
# MAINTAIN: Use dependency-injected numeric fixtures; keep P100, media, and protected databases offline.
# DO NOT: Start services, contact Workers, inspect media, or write profile databases.
from types import SimpleNamespace
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess

import pytest


def _git(cwd, *args):
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _canonical_digest(value):
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _formal_execution_config(*, scene_input_source="original"):
    from scripts.scene_scratch_authorization import (
        build_scene_formal_execution_config,
    )

    resources = {
        "source_read_workers": 2,
        "source_prefetch_files": 2,
        "source_prefetch_mb": 2,
        "remote_queue_depth": 2,
        "scene_batch_size": 1,
        "worker_max_concurrent": 1,
    }
    return build_scene_formal_execution_config(
        worker_endpoints=(
            "http://127.0.0.1:18788",
            "http://127.0.0.1:18789",
        ),
        effective_resources=resources,
        scene_input_source=scene_input_source,
    )


def test_formal_input_overrides_select_thumbnail_for_scene_only():
    from scripts import run_scene_performance_campaign as runner
    from services import processing_settings

    overrides = runner._formal_input_overrides(
        processing_settings,
        "thumbnail",
    )

    assert overrides["scene"] == processing_settings.INPUT_THUMBNAIL
    assert overrides["tags_wd"] == processing_settings.INPUT_ORIGINAL
    assert overrides["tags_ram"] == processing_settings.INPUT_ORIGINAL


def _formal_binding_fixture(tmp_path, monkeypatch):
    from scripts import run_scene_performance_campaign as runner

    repository = tmp_path / "repository"
    scripts = repository / "scripts"
    scripts.mkdir(parents=True)
    entry = scripts / "run_scene_performance_campaign.py"
    decoy = scripts / "decoy.py"
    config = repository / "config.json"
    entry.write_text("# generated formal entry\n", encoding="utf-8")
    decoy.write_text("# generated decoy\n", encoding="utf-8")
    config.write_text("{}\n", encoding="ascii")
    _git(repository, "init")
    _git(repository, "config", "user.email", "scene-test@example.invalid")
    _git(repository, "config", "user.name", "Scene Test")
    _git(repository, "add", ".")
    _git(repository, "commit", "-m", "formal fixture")
    details = repository.stat()
    resources = {
        "source_read_workers": 2,
        "source_prefetch_files": 2,
        "source_prefetch_mb": 2,
        "remote_queue_depth": 2,
        "scene_batch_size": 1,
        "worker_max_concurrent": 1,
    }
    runtime = {
        "repository": {
            "path": str(repository.resolve()),
            "device": int(details.st_dev),
            "inode": int(details.st_ino),
            "head": _git(repository, "rev-parse", "HEAD").lower(),
        },
        "artifact": {
            "path": str(entry.resolve()),
            "sha256": hashlib.sha256(entry.read_bytes()).hexdigest(),
        },
        "config": {
            "path": str(config.resolve()),
            "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "canonical_digest": _canonical_digest({}),
        },
        "effective_resources": resources,
        "baseline_resources": resources,
        "worker_endpoints": [
            "http://127.0.0.1:18788",
            "http://127.0.0.1:18789",
        ],
        "worker_deployments": [
            {
                "endpoint": f"http://127.0.0.1:{port}",
                "worker_id": f"worker-{port}",
                "release": "scene-release-v1",
                "image_digest": "sha256:" + str(port)[-1] * 64,
                "model_version": "places365-v1",
            }
            for port in (18788, 18789)
        ],
        "worker_model_digest": "5" * 64,
        "worker_scene_config_hash": "6" * 64,
        "monitor_ssh_target": "unused",
        "input_mode": "campaign-bound-original",
        "output_root": str((tmp_path / "output").resolve()),
        "selected_candidate_manifest": None,
    }
    authorization = SimpleNamespace(
        path=(tmp_path / "authorization.json").resolve(),
        authorization_type="user-approved-p100",
        runtime=runtime,
        campaign=SimpleNamespace(
            target_file_ids=(1, 2),
            target_count=2,
        ),
    )
    monkeypatch.setattr(runner, "__file__", str(entry.resolve()))
    return runner, authorization, entry, decoy, config, repository


def test_stream_monitor_calls_completion_sink_once_before_queueing_final_window():
    from scripts.p100_gpu_activity_monitor import DmonStreamMonitor

    seen = []
    monitor = DmonStreamMonitor(
        "unused",
        measurement_complete_sink=lambda event: (
            seen.append(dict(event))
            or {"scene_measurement_boundary": {"closed": True}}
        ),
    )
    monitor._process = SimpleNamespace(stdout=["first", "final", "ignored"])
    events = iter([
        {
            "event": "gpu_window",
            "window_index": 19,
            "cumulative": {"measurement_complete": False},
        },
        {
            "event": "gpu_window",
            "window_index": 20,
            "cumulative": {"measurement_complete": True},
        },
        {
            "event": "gpu_window",
            "window_index": 21,
            "cumulative": {"measurement_complete": True},
        },
    ])
    monitor.accumulator.add_line = lambda *_args, **_kwargs: next(events)

    monitor._read_stdout()
    queued = monitor.drain_events()

    assert [event["window_index"] for event in queued] == [19, 20, 21]
    assert seen == [{
        "event": "gpu_window",
        "window_index": 20,
        "cumulative": {"measurement_complete": True},
    }]
    assert queued[1]["scene_measurement_boundary"] == {"closed": True}
    assert "scene_measurement_boundary" not in queued[0]
    assert "scene_measurement_boundary" not in queued[2]


def test_stream_monitor_sink_failure_preserves_final_window_and_fails_closed():
    from scripts.p100_gpu_activity_monitor import DmonStreamMonitor

    def fail(_event):
        raise RuntimeError("boundary failed")

    monitor = DmonStreamMonitor(
        "unused",
        measurement_complete_sink=fail,
    )
    monitor._process = SimpleNamespace(
        stdout=["final"],
        poll=lambda: None,
    )
    monitor.accumulator.add_line = lambda *_args, **_kwargs: {
        "event": "gpu_window",
        "window_index": 20,
        "cumulative": {"measurement_complete": True},
    }

    monitor._read_stdout()

    assert monitor.drain_events()[0]["window_index"] == 20
    assert "boundary failed" in monitor.snapshot()["consumer_error"]
    assert monitor.unexpected_exit() is True


def test_formal_runner_rejects_synthetic_authorization_before_scratch(
    tmp_path,
    monkeypatch,
):
    from scripts import run_scene_performance_campaign as runner

    synthetic = SimpleNamespace(
        authorization_type="synthetic-local-only",
    )
    monkeypatch.setattr(
        runner,
        "load_scene_scratch_authorization",
        lambda _path: synthetic,
    )
    opened = []
    monkeypatch.setattr(
        runner,
        "open_scene_scratch_runtime",
        lambda **_kwargs: opened.append(True),
    )
    authorization = tmp_path / "authorization.json"
    authorization.write_text("{}", encoding="ascii")

    with pytest.raises(ValueError, match="user-approved-p100"):
        runner.run_scene_performance_campaign(authorization)

    assert opened == []


@pytest.mark.parametrize(
    "drift, expected",
    (
        ("dirty", "clean"),
        ("artifact", "artifact"),
        ("config", "config"),
    ),
)
def test_formal_runner_rejects_unbound_execution_before_source_or_scratch(
    tmp_path,
    monkeypatch,
    drift,
    expected,
):
    (
        runner,
        authorization,
        entry,
        decoy,
        _config,
        repository,
    ) = _formal_binding_fixture(tmp_path, monkeypatch)
    if drift == "dirty":
        (repository / "untracked.py").write_text(
            "# dirty execution\n", encoding="utf-8"
        )
    elif drift == "artifact":
        authorization.runtime["artifact"] = {
            "path": str(decoy.resolve()),
            "sha256": hashlib.sha256(decoy.read_bytes()).hexdigest(),
        }
    elif drift == "config":
        assert json.loads(
            Path(authorization.runtime["config"]["path"]).read_text(
                encoding="utf-8"
            )
        ) == {}
    else:
        raise AssertionError(drift)
    authorization.path.write_text("{}", encoding="ascii")
    monkeypatch.setattr(
        runner,
        "load_scene_scratch_authorization",
        lambda _path: authorization,
    )
    source_calls = []
    scratch_calls = []
    monkeypatch.setattr(
        runner,
        "_load_source_universe",
        lambda _value: (
            source_calls.append(True)
            or pytest.fail("source query ran before execution binding validation")
        ),
    )
    monkeypatch.setattr(
        runner,
        "open_scene_scratch_runtime",
        lambda **_kwargs: (
            scratch_calls.append(True)
            or pytest.fail("scratch opened before execution binding validation")
        ),
    )

    with pytest.raises(ValueError, match=expected):
        runner.run_scene_performance_campaign(authorization.path)

    assert source_calls == []
    assert scratch_calls == []
    assert Path(runner.__file__).resolve() == entry.resolve()


def test_measurement_boundary_stops_admission_before_entering_drain():
    from scripts import run_scene_performance_campaign as runner

    calls = []

    class Gate:
        def stop(self):
            calls.append("stop")

    class Recorder:
        def begin_phase(self, phase):
            calls.append(phase)

        @staticmethod
        def snapshot():
            return {
                "committed_file_ids": (1, 2, 3),
                "phase_file_ids": {
                    "warmup": (1,),
                    "measurement": (2, 3),
                    "drain": (),
                },
            }

    boundary = runner._close_measurement_boundary(
        event={
            "cumulative": {
                "measurement_end_monotonic": 1300.0,
            },
        },
        gate=Gate(),
        recorder=Recorder(),
    )

    assert calls == ["stop", "drain"]
    assert set(boundary) == {"scene_execution_boundary"}
    assert boundary["scene_execution_boundary"]["phase_file_ids"][
        "measurement"
    ] == (2, 3)


def test_formal_window_bounds_come_from_fixed_sampler_schedule():
    from scripts.run_scene_performance_campaign import _fixed_gpu_window_bounds

    samples = [
        {
            "fixed_rate": {
                "schema": "p100_fixed_rate_timing.v1",
                "sequence": sequence,
                "scheduled_monotonic": 1000.0 + sequence,
            },
        }
        for sequence in range(1, 16)
    ]

    assert _fixed_gpu_window_bounds({"samples": samples}) == (1000.0, 1015.0)


def test_formal_windows_assign_durable_receipts_by_fixed_gpu_time():
    from scripts.run_scene_performance_campaign import _build_receipt_windows
    from test_scene_pipeline_performance import _gpu_window

    gpu_windows = [
        {
            "window_id": index,
            "start_monotonic": 1000.0 + (index - 1) * 15.0,
            "end_monotonic": 1000.0 + index * 15.0,
            "gpu_window": _gpu_window(
                index,
                1000.0 + (index - 1) * 15.0,
            ),
        }
        for index in (1, 2)
    ]
    batches = [
        {
            "seq": sequence,
            "phase": "measurement",
            "commit_monotonic": committed_at,
            "file_ids": [file_id],
            "row_count": 25,
            "batch_digest": f"{sequence:064x}",
            "ignored_signed_field": "still projected from the durable receipt",
        }
        for sequence, committed_at, file_id in (
            (3, 1015.0, 7),
            (4, 1015.001, 8),
        )
    ]

    windows = _build_receipt_windows(gpu_windows, batches)

    assert [window["counts"]["completed_items"] for window in windows] == [1, 1]
    assert [
        window["receipts"][0]["file_ids"] for window in windows
    ] == [[7], [8]]


def test_formal_measurement_waits_for_pipeline_feed_before_monitor(
    tmp_path,
    monkeypatch,
):
    from scripts import p100_gpu_activity_monitor
    from scripts import run_scene_performance_campaign as runner
    from services import converge_run, processing_settings, signatures

    lifecycle = []
    input_overrides = []

    class Monitor:
        ready = False

        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            lifecycle.append("monitor-start")
            assert lifecycle.index("feed-ready") < lifecycle.index(
                "monitor-start"
            )

        def drain_events(self):
            if self.ready:
                return []
            type(self).ready = True
            lifecycle.append("measurement-started")
            return [{
                "event": "gpu_measurement_started",
                "measurement_start_monotonic": 1000.0,
            }]

        @staticmethod
        def snapshot():
            return {"measurement_complete": False}

        @staticmethod
        def unexpected_exit():
            return False

        @staticmethod
        def stop(timeout=None):
            assert timeout is not None
            return {"measurement_complete": False}

    class Worker:
        ident = 1

        def __init__(self, *, target, name, daemon=False):
            self.target = target
            assert daemon is True

        def start(self):
            lifecycle.append("worker-start")
            self.target()

        @staticmethod
        def is_alive():
            return not Monitor.ready

        @staticmethod
        def join(timeout=None):
            assert timeout is not None

    class Gate:
        @staticmethod
        def stop():
            return None

        @staticmethod
        def stop_and_wait(timeout):
            assert timeout is not None
            return True

    class Recorder:
        phase = None

        @staticmethod
        def set_measurement_end_monotonic(value):
            lifecycle.append(f"measurement-end:{value}")

        def begin_phase(self, phase):
            self.phase = phase
            lifecycle.append(f"phase:{phase}")

        def snapshot(self):
            return {
                "phase": self.phase,
                "committed_file_ids": (),
                "phase_file_ids": {
                    "warmup": (),
                    "measurement": (),
                    "drain": (),
                },
            }

        monkeypatch.setattr(p100_gpu_activity_monitor, "DmonStreamMonitor", Monitor)
        monkeypatch.setenv("AISMART_P100_GPU_IDS", "0,1")
        monkeypatch.setattr(runner.threading, "Thread", Worker)
    monkeypatch.setattr(
        converge_run, "create_scene_scheduling_gate", lambda: Gate()
    )
    monkeypatch.setattr(signatures, "scene_signature", lambda: "scene-signature")
    monkeypatch.setattr(
        processing_settings,
        "set_runtime_dimension_input_sources",
        lambda value: (input_overrides.append(value), object())[1],
    )
    monkeypatch.setattr(
        processing_settings,
        "reset_runtime_dimension_input_sources",
        lambda _token: None,
    )
    state = {"success": 0, "errors": 0, "fatal_error": None}

    def scene_runner(file_ids, _universe, current_state, **_kwargs):
        assert _kwargs["scene_input_source"] == "thumbnail"
        if tuple(file_ids) == (2,):
            assert _kwargs["measurement_ready_event"] is not None
            lifecycle.append("feed-ready")
            _kwargs["measurement_ready_event"].set()
        else:
            assert "measurement_ready_event" not in _kwargs
        current_state["success"] += len(file_ids)

    authorization = SimpleNamespace(
        campaign=SimpleNamespace(
            document={"gpu_warmup_items": 1},
        ),
        runtime={
            "monitor_ssh_target": "unused",
            "output_root": str(tmp_path),
            "execution_config": _formal_execution_config(
                scene_input_source="thumbnail"
            ),
        },
    )
    scratch = SimpleNamespace(
        aggregate_service=object(),
        run_root=str(tmp_path),
    )

    with pytest.raises(
        RuntimeError, match="formal Scene campaign exhausted before 300 samples"
    ):
        runner._run_formal_phases(
            (1, 2),
            {1: (), 2: ()},
            state,
            scene_runner,
            {
                "scene_input_source": "thumbnail",
                "scene_performance_telemetry": True,
            },
            Recorder(),
            authorization=authorization,
            scratch_runtime=scratch,
        )

    assert lifecycle.index("worker-start") < lifecycle.index("feed-ready")
    assert lifecycle.index("feed-ready") < lifecycle.index("monitor-start")
    assert lifecycle.index("monitor-start") < lifecycle.index(
        "measurement-started"
    )
    assert lifecycle.index("measurement-end:1300.0") < lifecycle.index(
        "phase:measurement"
    )
    assert lifecycle.index("worker-start") < lifecycle.index(
        "phase:measurement"
    )
    assert [value["scene"] for value in input_overrides] == [
        "thumbnail",
        "thumbnail",
    ]


def test_formal_drain_and_worker_join_timeouts_are_bounded_and_persist_failure(
    tmp_path,
    monkeypatch,
):
    from scripts import p100_gpu_activity_monitor
    from scripts import run_scene_performance_campaign as runner
    from services import converge_run, processing_settings, signatures

    class Monitor:
        emitted = False

        def __init__(self, *_args, **_kwargs):
            pass

        @staticmethod
        def start():
            return None

        def drain_events(self):
            if self.emitted:
                return []
            self.emitted = True
            return [{
                "event": "gpu_measurement_started",
                "measurement_start_monotonic": 1000.0,
            }]

        @staticmethod
        def snapshot():
            return {"monitor_failed": True, "measurement_complete": False}

        def unexpected_exit(self):
            return self.emitted

        @staticmethod
        def stop(timeout=None):
            assert timeout is not None
            return {"monitor_failed": True, "measurement_complete": False}

    join_timeouts = []

    class Worker:
        ident = 1

        def __init__(self, *, target, name, daemon=False):
            self.target = target
            assert daemon is True

        @staticmethod
        def start():
            return None

        @staticmethod
        def is_alive():
            return True

        @staticmethod
        def join(timeout=None):
            if timeout is None:
                pytest.fail("formal worker join became unbounded")
            join_timeouts.append(timeout)

    wait_timeouts = []

    class Gate:
        @staticmethod
        def stop():
            return None

        @staticmethod
        def stop_and_wait(timeout):
            if timeout is None:
                pytest.fail("formal gate drain became unbounded")
            wait_timeouts.append(timeout)
            return False

    class Recorder:
        phase = None

        @staticmethod
        def set_measurement_end_monotonic(_value):
            return None

        def begin_phase(self, phase):
            self.phase = phase

        def snapshot(self):
            return {
                "phase": self.phase,
                "committed_file_ids": (),
                "phase_file_ids": {
                    "warmup": (),
                    "measurement": (),
                    "drain": (),
                },
            }

        monkeypatch.setattr(p100_gpu_activity_monitor, "DmonStreamMonitor", Monitor)
        monkeypatch.setenv("AISMART_P100_GPU_IDS", "0,1")
        monkeypatch.setattr(runner.threading, "Thread", Worker)
    monkeypatch.setattr(
        converge_run, "create_scene_scheduling_gate", lambda: Gate()
    )
    monkeypatch.setattr(signatures, "scene_signature", lambda: "scene-signature")
    monkeypatch.setattr(
        processing_settings,
        "set_runtime_dimension_input_sources",
        lambda _value: object(),
    )
    monkeypatch.setattr(
        processing_settings,
        "reset_runtime_dimension_input_sources",
        lambda _token: None,
    )
    state = {"success": 0, "errors": 0, "fatal_error": None}

    def scene_runner(file_ids, _universe, current_state, **_kwargs):
        assert _kwargs["scene_input_source"] == "original"
        current_state["success"] += len(file_ids)

    authorization = SimpleNamespace(
        campaign=SimpleNamespace(
            document={"gpu_warmup_items": 1},
        ),
        runtime={
            "monitor_ssh_target": "unused",
            "output_root": str(tmp_path),
            "execution_config": _formal_execution_config(),
        },
    )

    with pytest.raises(RuntimeError, match="drain timeout|join timeout"):
        runner._run_formal_phases(
            (1, 2),
            {1: (), 2: ()},
            state,
            scene_runner,
            {
                "scene_input_source": "original",
                "scene_performance_telemetry": True,
            },
            Recorder(),
            authorization=authorization,
            scratch_runtime=SimpleNamespace(
                aggregate_service=object(),
                run_root=str(tmp_path),
            ),
        )

    cleanup = authorization.runtime["execution_config"]["cleanup"]
    assert wait_timeouts == [cleanup["safe_drain_timeout_seconds"]]
    assert join_timeouts == [cleanup["worker_join_timeout_seconds"]]
    judgments = list(tmp_path.glob("*needs*judgment*.json"))
    assert len(judgments) == 1
    document = json.loads(judgments[0].read_text(encoding="utf-8"))
    assert document["status"] == "needs_judgment"
    assert not list(tmp_path.glob("*manifest*.json"))


def test_formal_source_universe_is_query_only_and_campaign_bound(tmp_path):
    from scripts import run_scene_performance_campaign as runner

    source_root = tmp_path / "source"
    source_root.mkdir()
    database = tmp_path / "files.db"
    connection = sqlite3.connect(database)
    try:
        connection.executescript(
            "CREATE TABLE files("
            "id INTEGER PRIMARY KEY, relative_path TEXT, extension TEXT,"
            "file_type TEXT, is_excluded INTEGER);"
            "INSERT INTO files VALUES(1,'a/one.jpg','.jpg','image',0);"
            "INSERT INTO files VALUES(2,'two.jpg','.jpg','image',0);"
        )
        connection.commit()
    finally:
        connection.close()
    authorization = SimpleNamespace(
        campaign=SimpleNamespace(
            source_files_database=database,
            target_file_ids=(1, 2, 1),
            available_file_ids_digest=_canonical_digest((1, 2)),
        ),
        runtime={
            "source_root": {"path": str(source_root)},
            "input_mode": "campaign-bound-original",
        },
    )

    universe = runner._load_source_universe(authorization)

    assert universe == {
        1: (
            str(source_root / "a" / "one.jpg"),
            "a/one.jpg",
            ".jpg",
            "image",
        ),
        2: (
            str(source_root / "two.jpg"),
            "two.jpg",
            ".jpg",
            "image",
        ),
    }
    with sqlite3.connect(database) as check:
        assert check.execute("SELECT COUNT(*) FROM files").fetchone() == (2,)


def test_formal_source_universe_rejects_actual_available_id_digest_drift(
    tmp_path,
):
    from scripts import run_scene_performance_campaign as runner

    source_root = tmp_path / "source"
    source_root.mkdir()
    database = tmp_path / "files.db"
    connection = sqlite3.connect(database)
    try:
        connection.executescript(
            "CREATE TABLE files("
            "id INTEGER PRIMARY KEY, relative_path TEXT, extension TEXT,"
            "file_type TEXT, is_excluded INTEGER);"
            "INSERT INTO files VALUES(1,'one.jpg','.jpg','image',0);"
            "INSERT INTO files VALUES(2,'two.jpg','.jpg','image',0);"
        )
        connection.commit()
    finally:
        connection.close()
    authorization = SimpleNamespace(
        campaign=SimpleNamespace(
            source_files_database=database,
            target_file_ids=(1,),
            available_file_ids_digest="0" * 64,
        ),
        runtime={
            "source_root": {"path": str(source_root)},
            "input_mode": "campaign-bound-original",
        },
    )

    with pytest.raises(ValueError, match="available.*digest|files.*drift"):
        runner._load_source_universe(authorization)


def test_formal_worker_preflight_rejects_deployment_identity_drift(
    monkeypatch,
):
    from scripts import run_scene_performance_campaign as runner
    from services import gpu_remote_inference

    monkeypatch.setenv("AISMART_SOURCE_READ_WORKERS", "4")
    endpoints = (
        "http://127.0.0.1:18788",
        "http://127.0.0.1:18789",
    )
    expected = [
        {
            "endpoint": endpoint,
            "worker_id": f"worker-{index}",
            "release": "scene-release-v1",
            "image_digest": f"sha256:{index}" + "0" * 63,
            "model_version": "places365-v1",
        }
        for index, endpoint in enumerate(endpoints)
    ]
    targets = [
        {
            "endpoint": item["endpoint"],
            "request_capacity": 1,
            "worker_identity": {
                key: value
                for key, value in item.items()
                if key != "endpoint"
            },
        }
        for item in expected
    ]
    targets[1]["worker_identity"]["image_digest"] = "sha256:" + "f" * 64
    monkeypatch.setattr(
        gpu_remote_inference,
        "preflight",
        lambda _workloads: {
            "targets": targets,
            "workload_hashes": {"scene": "a" * 64},
        },
    )
    monkeypatch.setattr(
        gpu_remote_inference,
        "recommended_queue_depth",
        lambda _workloads: 2,
    )
    authorization = SimpleNamespace(
        runtime={
            "worker_endpoints": list(endpoints),
            "worker_scene_config_hash": "a" * 64,
            "worker_deployments": expected,
            "effective_resources": {
                "source_read_workers": 4,
                "source_prefetch_files": 2,
                "source_prefetch_mb": 2,
                "remote_queue_depth": 2,
                "scene_batch_size": 1,
                "worker_max_concurrent": 1,
            },
        },
    )

    with pytest.raises(RuntimeError, match="deployment identity"):
        runner._preflight_workers(authorization)


def test_formal_runner_uses_only_the_authorized_scratch_chain(
    tmp_path,
    monkeypatch,
):
    from scripts import run_scene_performance_campaign as runner
    from scripts import scene_pipeline_scratch

    authorization_path = (tmp_path / "authorization.json").resolve()
    authorization_path.write_text("{}", encoding="ascii")
    target = (1, 2, 1, 2)
    authorization = SimpleNamespace(
        path=authorization_path,
        authorization_type="user-approved-p100",
        role="baseline",
        measurement_run_id="formal",
        campaign_path=tmp_path / "campaign.json",
        campaign=SimpleNamespace(
            target_file_ids=target,
            target_count=len(target),
        ),
        runtime={
            "repository": {"head": "1" * 40},
            "artifact": {"sha256": "2" * 64},
            "config": {
                "sha256": "3" * 64,
                "canonical_digest": "4" * 64,
            },
            "worker_model_digest": "5" * 64,
            "effective_resources": {
                "source_read_workers": 1,
                "source_prefetch_files": 2,
                "source_prefetch_mb": 3,
                "remote_queue_depth": 4,
                "scene_batch_size": 1,
                "worker_max_concurrent": 1,
            },
        },
    )
    scratch = SimpleNamespace(scene_execution_recorder=object())
    calls = []
    monkeypatch.setattr(
        runner,
        "load_scene_scratch_authorization",
        lambda path: calls.append(("authorization", path)) or authorization,
    )
    monkeypatch.setattr(
        runner,
        "verify_scene_formal_runtime_binding",
        lambda runtime, *, actual_entrypoint: calls.append(
            ("binding", runtime, actual_entrypoint)
        ),
    )
    monkeypatch.setattr(
        runner,
        "_load_source_universe",
        lambda value: calls.append(("universe", value)) or {1: (), 2: ()},
    )
    monkeypatch.setattr(
        runner,
        "_worker_environment",
        lambda _value: {},
    )
    monkeypatch.setattr(
        runner,
        "_preflight_workers",
        lambda value: calls.append(("preflight", value)) or {},
    )

    @contextmanager
    def open_runtime(**kwargs):
        calls.append(("scratch", kwargs))
        yield scratch

    monkeypatch.setattr(runner, "open_scene_scratch_runtime", open_runtime)
    phase = {
        "consumed_file_ids": target[:2],
        "windows": [],
        "monitor_snapshot": {},
        "measurement_start_monotonic": 1.0,
        "measurement_end_monotonic": 301.0,
        "failure_counts": {},
        "current_scene_signature": "signature",
        "execution_boundary": {},
    }
    monkeypatch.setattr(
        runner,
        "_run_formal_phases",
        lambda *_args, **_kwargs: calls.append(
            ("phases", _args, _kwargs)
        ) or phase,
    )

    def harness(**kwargs):
        calls.append(("harness", kwargs))
        consumed = kwargs["phase_driver"](
            target,
            {1: (), 2: ()},
            kwargs["state"],
            object(),
            {},
            object(),
        )
        return {"consumed_file_ids": consumed}

    monkeypatch.setattr(
        scene_pipeline_scratch,
        "run_scene_scratch_harness",
        harness,
    )
    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(
        runner,
        "_write_measurement_and_manifest",
        lambda auth, runtime, harness_result, phase_result: (
            calls.append((
                "write",
                auth,
                runtime,
                harness_result,
                phase_result,
            ))
            or manifest
        ),
    )

    assert runner.run_scene_performance_campaign(authorization_path) == manifest
    assert [call[0] for call in calls] == [
        "authorization",
        "binding",
        "universe",
        "preflight",
        "scratch",
        "harness",
        "phases",
        "write",
    ]
    harness_call = next(call for call in calls if call[0] == "harness")[1]
    assert harness_call["declared_file_ids"] == target
    assert harness_call["consume_items"] == len(target)
    assert harness_call["scratch_runtime"] is scratch


@pytest.mark.parametrize(
    ("role", "marker"),
    [
        ("baseline", "SCENE_CAMPAIGN=baseline_measured:"),
        ("candidate", "SCENE_CAMPAIGN=passed:"),
        ("final", "SCENE_CAMPAIGN=passed:"),
    ],
)
def test_formal_scene_cli_never_calls_a_baseline_passed(
    tmp_path,
    monkeypatch,
    capsys,
    role,
    marker,
):
    from scripts import run_scene_performance_campaign as runner

    authorization = (tmp_path / f"{role}.json").resolve()
    manifest = (tmp_path / f"{role}-manifest.json").resolve()
    monkeypatch.setattr(
        runner,
        "load_scene_scratch_authorization",
        lambda path: SimpleNamespace(role=role, path=path),
    )
    monkeypatch.setattr(
        runner,
        "run_scene_performance_campaign",
        lambda path: manifest if path == authorization else None,
    )

    assert runner.main(["--authorization", str(authorization)]) == 0
    assert capsys.readouterr().out.strip() == f"{marker}{manifest}"
