# PURPOSE: Verify fail-closed dual-P100 Controller A/B evidence and worker identity capture.
# WHEN: Tag pipeline acceptance thresholds, trial evidence, or P100 process mapping changes.
# MAINTAIN: Use numeric synthetic evidence and fake SSH output only.
# DO NOT: Contact GPU hosts, read media, expose credentials, or write profile data.
import json
import sqlite3
from types import SimpleNamespace

import pytest


def _trial(capacity, throughput, *, idle=0, digest="a" * 64):
    return {
        "schema": "p100-tag-pipeline-trial",
        "schema_version": 1,
        "workload": "wd",
        "request_capacity": capacity,
        "ram_execution_batch": 32,
        "git_head": "b" * 40,
        "processed_file_ids_sha256": "c" * 64,
        "tag_association_sha256": digest,
        "steady_items": 1024,
        "steady_seconds": 1024 / throughput,
        "steady_items_per_second": throughput,
        "errors": 0,
        "retries": 0,
        "gpu_activity": {
            "aligned_samples": 20,
            "both_idle_samples": idle,
        },
        "workers": [
            {"pid": 10, "physical_gpu": 0, "gpu_uuid": "gpu-0"},
            {"pid": 11, "physical_gpu": 1, "gpu_uuid": "gpu-1"},
        ],
    }


def test_ab_evaluation_enforces_sequence_zero_bubbles_and_five_percent_gain():
    from scripts.p100_tag_pipeline_ab import evaluate_trials

    trials = [
        _trial(1, 10.0, idle=3),
        _trial(2, 10.6),
        _trial(2, 10.7),
        _trial(1, 10.1, idle=2),
        _trial(1, 9.9, idle=4),
        _trial(2, 10.5),
    ]

    result = evaluate_trials(trials)

    assert result["status"] == "passed"
    assert result["capacity_sequence"] == [1, 2, 2, 1, 1, 2]
    assert result["baseline_median_items_per_second"] == 10.0
    assert result["candidate_median_items_per_second"] == 10.6
    assert result["speedup"] == pytest.approx(1.06)


@pytest.mark.parametrize(
    ("trials", "message"),
    [
        (
            [
                _trial(1, 10.0), _trial(2, 10.4), _trial(2, 10.4),
                _trial(1, 10.0), _trial(1, 10.0), _trial(2, 10.4),
            ],
            "five percent",
        ),
        (
            [
                _trial(1, 10.0), _trial(2, 10.6, idle=1), _trial(2, 10.6),
                _trial(1, 10.0), _trial(1, 10.0), _trial(2, 10.6),
            ],
            "both-idle",
        ),
        (
            [
                _trial(1, 10.0), _trial(2, 10.6, digest="d" * 64),
                _trial(2, 10.6), _trial(1, 10.0), _trial(1, 10.0),
                _trial(2, 10.6),
            ],
            "association",
        ),
    ],
)
def test_ab_evaluation_fails_closed(trials, message):
    from scripts.p100_tag_pipeline_ab import AbAcceptanceError, evaluate_trials

    with pytest.raises(AbAcceptanceError, match=message):
        evaluate_trials(trials)


def test_worker_state_capture_exposes_only_numeric_identity_and_hashes_cwd():
    from scripts.p100_worker_state import capture_worker_state

    expected_dir = "/home/user/candidate"

    def fake_run(command, **_kwargs):
        rendered = " ".join(command)
        if "readlink" in rendered:
            return SimpleNamespace(stdout=expected_dir + "\n")
        if "grep -z" in rendered and "/proc/10/" in rendered:
            return SimpleNamespace(stdout=(
                "CUDA_VISIBLE_DEVICES=0\n"
                "AISMART_MEDIA_MAX_CONCURRENT=2\n"
                "AISMART_RAM_EXECUTION_BATCH=32\n"
            ))
        if "grep -z" in rendered and "/proc/11/" in rendered:
            return SimpleNamespace(stdout=(
                "CUDA_VISIBLE_DEVICES=1\n"
                "AISMART_MEDIA_MAX_CONCURRENT=2\n"
                "AISMART_RAM_EXECUTION_BATCH=32\n"
            ))
        if "query-gpu=index,uuid" in rendered:
            return SimpleNamespace(stdout="0, gpu-0\n1, gpu-1\n")
        if "query-compute-apps=pid,gpu_uuid" in rendered:
            return SimpleNamespace(stdout="10, gpu-0\n11, gpu-1\n")
        raise AssertionError(rendered)

    result = capture_worker_state(
        "p100", [10, 11], expected_dir,
        expected_capacity=2, expected_ram_execution_batch=32,
        run=fake_run,
    )

    assert result["schema"] == "p100-worker-state"
    assert [item["physical_gpu"] for item in result["workers"]] == [0, 1]
    assert [item["pid"] for item in result["workers"]] == [10, 11]
    assert all(len(item["cwd_sha256"]) == 64 for item in result["workers"])
    assert expected_dir not in json.dumps(result, sort_keys=True)


def test_worker_state_cli_accepts_historical_ram_batch_one(tmp_path, monkeypatch):
    import scripts.p100_worker_state as worker_state

    captured = {}

    def fake_capture(*_args, **kwargs):
        captured.update(kwargs)
        return {"schema": "p100-worker-state", "schema_version": 1, "workers": []}

    monkeypatch.setattr(worker_state, "capture_worker_state", fake_capture)
    output = tmp_path / "worker-state.json"

    assert worker_state.main([
        "--ssh", "p100", "--pid", "10", "--pid", "11",
        "--expected-dir", "/home/user/candidate",
        "--expected-capacity", "1",
        "--expected-ram-execution-batch", "1",
        "--output", str(output),
    ]) == 0
    assert captured["expected_ram_execution_batch"] == 1
    assert json.loads(output.read_text(encoding="utf-8"))["schema"] == "p100-worker-state"


def test_controller_trial_waits_for_two_warmup_batches_before_measurement():
    from scripts.p100_tag_pipeline_ab import wait_for_trial

    states = iter([
        {"running": True, "success": 0, "errors": 0},
        {"running": True, "success": 64, "errors": 0},
        {"running": True, "success": 1280, "errors": 0},
        {
            "running": False, "success": 1280, "errors": 0,
            "tag_persistence_retries": 0, "fatal_error": None,
            "tag_pipeline_timings": {"prepare_ms": 12.0},
        },
    ])
    clock = iter([100.0, 110.0])

    class Monitor:
        def __init__(self):
            self.started = 0

        def start(self):
            self.started += 1

        def stop(self):
            return {"aligned_samples": 10, "both_idle_samples": 0}

    monitor = Monitor()
    result = wait_for_trial(
        lambda: next(states), warmup_items=64, monitor=monitor,
        clock=lambda: next(clock), poll=lambda: None,
    )

    assert monitor.started == 1
    assert result["steady_items"] == 1216
    assert result["steady_seconds"] == 10.0
    assert result["steady_items_per_second"] == 121.6
    assert result["pipeline_timings"] == {"prepare_ms": 12.0}


def test_processed_file_digest_uses_only_current_trial_signature_updates(tmp_path):
    from scripts.p100_tag_pipeline_ab import processed_file_ids_digest

    database = tmp_path / "test_artifact_sig.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE artifact_sig ("
            "file_id INTEGER, dimension TEXT, signature TEXT, updated_at REAL)"
        )
        connection.executemany(
            "INSERT INTO artifact_sig VALUES (?,?,?,?)",
            [
                (1, "tags_wd", "sig", 9.0),
                (2, "tags_wd", "sig", 10.0),
                (3, "tags_wd", "sig", 11.0),
                (4, "tags_ram", "sig", 12.0),
            ],
        )

    result = processed_file_ids_digest(tmp_path, "test", "tags_wd", 10.0)

    assert result["count"] == 2
    assert len(result["sha256"]) == 64
    assert result == processed_file_ids_digest(
        tmp_path, "test", "tags_wd", 10.0
    )


def test_dmon_monitor_stops_ssh_normally_and_summarizes_partial_window():
    from scripts.p100_tag_pipeline_ab import DmonMonitor

    class Process:
        def __init__(self):
            self.terminated = 0

        def terminate(self):
            self.terminated += 1

        def communicate(self, timeout):
            assert timeout == 10
            return (
                "0 80 0 0 0 - - 900 0 0\n"
                "1 70 0 0 0 - - 910 0 0\n"
                "0 60 0 0 0 - - 920 0 0\n"
                "1 50 0 0 0 - - 930 0 0\n",
                "",
            )

    process = Process()
    commands = []

    def popen(command, **_kwargs):
        commands.append(command)
        return process

    monitor = DmonMonitor("p100", popen=popen)
    monitor.start()
    result = monitor.stop()

    assert process.terminated == 1
    assert commands == [[
        "ssh", "p100", "nvidia-smi", "dmon", "-i", "0,1",
        "-s", "um", "-d", "1",
    ]]
    assert result["aligned_samples"] == 2
    assert result["both_idle_samples"] == 0


def test_anonymous_tag_drift_reports_scope_without_names_ids_or_paths(tmp_path):
    from scripts.p100_tag_pipeline_ab import anonymous_tag_drift

    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()

    def create_tags_database(directory, rows):
        stores = directory / "test_tag_stores"
        stores.mkdir()
        with sqlite3.connect(stores / "test_tags_ram.db") as connection:
            connection.execute("CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT)")
            connection.execute(
                "CREATE TABLE file_tags ("
                "file_id INTEGER, tag_id INTEGER, confidence INTEGER, source TEXT)"
            )
            names = sorted({name for _file_id, name, _confidence in rows})
            tag_ids = {name: index for index, name in enumerate(names, 1)}
            connection.executemany(
                "INSERT INTO tags VALUES (?,?)",
                [(tag_id, name) for name, tag_id in tag_ids.items()],
            )
            connection.executemany(
                "INSERT INTO file_tags VALUES (?,?,?,?)",
                [
                    (file_id, tag_ids[name], confidence, "ram")
                    for file_id, name, confidence in rows
                ],
            )

    create_tags_database(baseline, [
        (101, "private-alpha", 500),
        (101, "private-beta", 600),
        (202, "private-gamma", 700),
        (303, "private-delta", 800),
    ])
    create_tags_database(candidate, [
        (101, "private-alpha", 501),
        (101, "private-beta", 600),
        (101, "private-epsilon", 400),
        (303, "private-delta", 790),
    ])

    result = anonymous_tag_drift(baseline, candidate, "test", "ram")
    rendered = json.dumps(result, sort_keys=True)

    assert result["schema"] == "p100-tag-association-drift"
    assert result["changed_files"] == 3
    assert len(result["changed_file_ids_sha256"]) == 64
    assert result["added_labels"] == 1
    assert result["removed_labels"] == 1
    assert result["confidence_changed"] == 2
    assert result["max_abs_confidence_delta"] == 10
    assert result["confidence_delta_buckets"] == {
        "1": 1, "2_5": 0, "6_10": 1, "gt_10": 0,
    }
    for forbidden in (
        "private-alpha", "private-beta", "private-gamma",
        "private-delta", "private-epsilon", "101", "202", "303",
        str(baseline), str(candidate),
    ):
        assert forbidden not in rendered


def test_controller_trial_rejects_nonisolated_database_target(tmp_path):
    from scripts.p100_tag_pipeline_ab import AbAcceptanceError, run_controller_trial

    worker_state = {
        "schema": "p100-worker-state",
        "schema_version": 1,
        "workers": [
            {
                "physical_gpu": gpu, "request_capacity": 1,
                "ram_execution_batch": 1, "cwd_sha256": "a" * 64,
            }
            for gpu in (0, 1)
        ],
    }
    with pytest.raises(AbAcceptanceError, match="isolated .codex-runtime"):
        run_controller_trial(
            source_dir=tmp_path / "library",
            database_dir=tmp_path / "database" / "f",
            baseline_dir=tmp_path / "baseline",
            profile="test", workload="wd", expected_capacity=1,
            ram_execution_batch=1, worker_state=worker_state,
            ssh_target="p100",
        )
