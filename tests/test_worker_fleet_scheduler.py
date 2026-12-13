# PURPOSE: Verify bounded worker fleet registration, semantic pools, fairness, and backpressure.
# WHEN: Worker registry, remote scheduling, or semantic handshake contracts change.
# MAINTAIN: Use temporary databases and mocked network calls only.
# DO NOT: Contact Workers, inspect media, or write production data.
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import pytest


def _handshake(workload_hashes, *, running_jobs=0, gpu_id=0):
    workloads = {
        name: {"gpu_ids": [gpu_id], "semantic_config_hash": digest}
        for name, digest in workload_hashes.items()
    }
    return {
        "protocol": "1.2",
        "running_jobs": running_jobs,
        "capabilities": {
            "faiss_gpu_smoke_by_id": {str(gpu_id): True},
            "face_inference": {"available": True, "gpu_ids": [gpu_id]},
            "gpu_workloads": {
                "available": True,
                "gpu_ids": [gpu_id],
                "config_hash": next(iter(workload_hashes.values())),
                "tag_output_schema": "full-threshold-v1",
                "workloads": workloads,
            },
        },
    }


def test_registry_allows_64_nodes_rejects_65th_and_updates_existing(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    monkeypatch.setenv("TOKEN_REF", "generated-test-token")
    monkeypatch.setattr(face_worker_client, "validate_endpoint", lambda value: value)
    monkeypatch.setattr(
        face_worker_client, "handshake",
        lambda *_args: _handshake({"search": "a" * 64}),
    )
    for index in range(64):
        worker_registry.register_node(
            tmp_path, f"node-{index:02d}", f"https://worker-{index:02d}", "TOKEN_REF"
        )

    worker_registry.register_node(
        tmp_path, "node-00", "https://worker-updated", "TOKEN_REF", priority=1
    )
    assert len(worker_registry.list_nodes(tmp_path)) == 64
    assert worker_registry.list_nodes(tmp_path)[0]["endpoint"] == "https://worker-updated"

    with pytest.raises(RuntimeError, match="64"):
        worker_registry.register_node(
            tmp_path, "node-64", "https://worker-64", "TOKEN_REF"
        )


def test_registry_rejects_duplicate_endpoint_and_returns_full_healthy_fleet(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    token = tmp_path / "worker.token"
    ca = tmp_path / "controller-ca.crt"
    token.write_text("generated-test-token", encoding="utf-8")
    ca.write_text("test-ca", encoding="utf-8")
    release = "gallery-app@sha256:" + "b" * 64
    image = "gallery-worker@sha256:" + "c" * 64
    expected = {
        "release": release, "image_digest": image,
        "model_version": "models-test", "scopes": ["face", "search", "faiss"],
    }
    monkeypatch.setattr(
        face_worker_client, "handshake",
        lambda endpoint, _token, workloads=None, ca_ref=None: {
            **_handshake(
                {"search": "a" * 64}, running_jobs=int(endpoint.rsplit("-", 1)[-1])
            ),
            "worker_id": "node-" + endpoint.rsplit("-", 1)[-1],
            "worker_role": "gpu-only", "ready": True, "release": release,
            "image_digest": image, "model_version": "models-test",
        },
    )
    for index in range(3):
        worker_registry.upsert_tls_node(
            tmp_path, f"node-{index}", f"https://worker-{index}",
            f"file:{token}", str(ca), expected,
        )
    with pytest.raises(RuntimeError, match="endpoint"):
        worker_registry.upsert_tls_node(
            tmp_path, "duplicate", "https://worker-0", f"file:{token}", str(ca), expected,
        )

    nodes = worker_registry.healthy_nodes(tmp_path, "all-gpu-inference")
    assert [node["node_id"] for node in nodes] == ["node-0", "node-1", "node-2"]
    assert all(node["token"] == "generated-test-token" for node in nodes)


def test_registry_skips_lost_worker_without_truncating_remaining_fleet(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    token = tmp_path / "worker.token"
    ca = tmp_path / "controller-ca.crt"
    token.write_text("generated-test-token", encoding="utf-8")
    ca.write_text("test-ca", encoding="utf-8")
    release = "gallery-app@sha256:" + "b" * 64
    image = "gallery-worker@sha256:" + "c" * 64
    expected = {
        "release": release, "image_digest": image,
        "model_version": "models-test", "scopes": ["search"],
    }
    for index in range(3):
        worker_registry.upsert_tls_node(
            tmp_path, f"node-{index}", f"https://worker-{index}",
            f"file:{token}", str(ca), expected,
        )

    def probe(endpoint, *_args, **_kwargs):
        if endpoint == "https://worker-1":
            raise TimeoutError("worker lost")
        return {
            **_handshake({"search": "a" * 64}),
            "worker_id": "node-" + endpoint.rsplit("-", 1)[-1],
            "worker_role": "gpu-only", "ready": True, "release": release,
            "image_digest": image, "model_version": "models-test",
        }

    monkeypatch.setattr(face_worker_client, "handshake", probe)
    nodes = worker_registry.healthy_nodes(
        tmp_path, "all-gpu-inference", workloads=("search",)
    )
    assert [node["endpoint"] for node in nodes] == [
        "https://worker-0", "https://worker-2"
    ]
    assert worker_registry.list_nodes(tmp_path)[1]["last_error"] == "worker_handshake_failed"


def test_worker_handshake_exposes_all_workload_semantic_hashes():
    import worker_app

    capabilities = {
        "face_inference": {
            "semantic_config_hash": "f" * 64,
        },
        "gpu_workloads": {
            "workloads": {
                name: {"semantic_config_hash": str(index) * 64}
                for index, name in enumerate(
                    ("search", "video_search", "wd", "ram", "scene"), start=1
                )
            },
        },
        "face_cluster": {"semantic_config_hash": "c" * 64},
    }
    assert set(worker_app._workload_config_hashes(capabilities)) == {
        "face", "search", "video_search", "wd", "ram", "scene", "face_cluster"
    }


def test_mixed_face_and_model_pool_hash_includes_both_semantics():
    import hashlib
    import json
    from services import gpu_remote_inference as remote

    response = _handshake({"search": "s" * 64})
    response["workload_config_hashes"] = {
        "face": "f" * 64,
        "search": "s" * 64,
    }
    hashes = remote._workload_hashes(response, ("face", "search"))
    expected = hashlib.sha256(json.dumps(
        hashes, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    assert hashes == {"face": "f" * 64, "search": "s" * 64}
    assert remote._pool_config_hash(response, hashes, "x" * 64) == expected


def test_face_semantic_hash_changes_with_model_digest(tmp_path):
    import worker_app

    model_dir = tmp_path / "models" / "buffalo_l"
    model_dir.mkdir(parents=True)
    model = model_dir / "detector.onnx"
    model.write_bytes(b"model-v1")
    first = worker_app._face_semantic_config_hash(model_dir)
    model.write_bytes(b"model-v2")
    second = worker_app._face_semantic_config_hash(model_dir)
    assert first != second


def test_face_semantic_hash_reuses_unchanged_model_digest(tmp_path, monkeypatch):
    from pathlib import Path
    import worker_app

    model_dir = tmp_path / "models" / "buffalo_l"
    model_dir.mkdir(parents=True)
    (model_dir / "detector.onnx").write_bytes(b"model-v1")
    first = worker_app._face_semantic_config_hash(model_dir)

    monkeypatch.setattr(
        Path, "open", lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("unchanged model must not be rehashed")
        )
    )
    assert worker_app._face_semantic_config_hash(model_dir) == first


def test_preflight_pools_by_requested_workload_hash_without_unrelated_search_split(monkeypatch):
    import config
    from services import gpu_remote_inference as remote, worker_registry

    monkeypatch.delenv("AISMART_GPU_PROCESS_WORKER_URL", raising=False)
    monkeypatch.delenv("AISMART_GPU_PROCESS_WORKER_URLS", raising=False)
    monkeypatch.setattr(remote, "_preflight_cache", None)
    candidates = [
        {
            "endpoint": "https://one", "token": "one", "load": 0, "priority": 100,
            "handshake": _handshake({"wd": "d" * 64, "search": "1" * 64}),
        },
        {
            "endpoint": "https://two", "token": "two", "load": 0, "priority": 100,
            "handshake": _handshake({"wd": "d" * 64, "search": "2" * 64}),
        },
        {
            "endpoint": "https://three", "token": "three", "load": 0, "priority": 100,
            "handshake": _handshake({"wd": "e" * 64, "search": "1" * 64}),
        },
    ]
    monkeypatch.setattr(config, "REMOTE_SEARCH_PRECISION", "fp32")
    monkeypatch.setattr(worker_registry, "healthy_nodes", lambda *_args, **_kwargs: candidates)

    wd_runtime = remote.preflight(["wd"])
    assert [item["endpoint"] for item in wd_runtime["targets"]] == [
        "https://one", "https://two"
    ]
    assert wd_runtime["workload_hashes"] == {"wd": "d" * 64}

    monkeypatch.setattr(remote, "_preflight_cache", None)
    search_runtime = remote.preflight(["search"])
    assert [item["endpoint"] for item in search_runtime["targets"]] == [
        "https://one", "https://three"
    ]
    assert search_runtime["workload_hashes"] == {"search": "1" * 64}


def test_three_workers_round_robin_and_retry_uses_two_distinct_endpoints(monkeypatch):
    from services import gpu_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "workload_hashes": {"search": "a" * 64},
        "targets": [
            {"endpoint": f"https://worker-{index}", "token": str(index), "gpu_ids": [0],
             "load": 0, "priority": 100}
            for index in range(3)
        ],
    }
    monkeypatch.setattr(remote, "_route_cursor", 0)
    starts = [remote._routes(runtime)[0]["endpoint"] for _ in range(6)]
    assert starts == [
        "https://worker-0", "https://worker-1", "https://worker-2",
        "https://worker-0", "https://worker-1", "https://worker-2",
    ]
    assert len({route["endpoint"] for route in remote._routes(runtime)}) == 3

    from services import face_remote_inference as face_remote

    face_runtime = {
        "config_hash": "a" * 64,
        "targets": [
            {"endpoint": f"https://face-{index}", "token": str(index), "gpu_ids": [0],
             "load": 0, "priority": 100}
            for index in range(3)
        ],
    }
    monkeypatch.setattr(face_remote, "_gpu_cursor", 0)
    assert len({route["endpoint"] for route in face_remote._routes(face_runtime)}) == 3


def test_selected_pool_is_frozen_across_bounded_attempts(monkeypatch):
    from services import gpu_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "workload_hashes": {"search": "s" * 64},
        "targets": [
            {"endpoint": "https://one", "token": "one", "gpu_ids": [0]},
            {"endpoint": "https://two", "token": "two", "gpu_ids": [0]},
        ],
    }
    monkeypatch.setattr(remote, "_route_cursor", 0)
    monkeypatch.setattr(remote, "preflight", lambda *_args: runtime)
    observed = []

    def fake_post(route, selected_runtime, *_args):
        observed.append((route["endpoint"], dict(selected_runtime["workload_hashes"])))
        if len(observed) == 1:
            remote._preflight_cache = {
                "config_hash": "b" * 64,
                "workload_hashes": {"search": "x" * 64},
                "targets": [],
            }
            raise TimeoutError("first worker lost")
        return [{"search": {}}]

    monkeypatch.setattr(remote, "_post", fake_post)
    remote.infer_batch([b"generated"], ["search"])
    assert observed == [
        ("https://one", {"search": "s" * 64}),
        ("https://two", {"search": "s" * 64}),
    ]


def test_one_endpoint_has_at_most_one_inflight_request(monkeypatch):
    from services import gpu_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "targets": [{"endpoint": "https://one", "token": "one", "gpu_ids": [0]}],
    }
    monkeypatch.setattr(remote, "preflight", lambda *_args: runtime)
    active = {"now": 0, "max": 0}
    lock = threading.Lock()

    def fake_post(*_args):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        time.sleep(0.03)
        with lock:
            active["now"] -= 1
        return [{"search": {}}]

    monkeypatch.setattr(remote, "_post", fake_post)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _value: remote.infer_batch([b"generated"], ["search"]), range(4)))
    assert active["max"] == 1


def test_tag_endpoint_admits_two_requests_while_third_waits(monkeypatch):
    from services import gpu_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "targets": [{
            "endpoint": "https://one",
            "token": "one",
            "gpu_ids": [0],
            "request_capacity": 2,
        }],
    }
    monkeypatch.setattr(remote, "preflight", lambda *_args: runtime)
    active = {"now": 0, "max": 0}
    lock = threading.Lock()
    two_started = threading.Event()
    release = threading.Event()

    def fake_post(*_args):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            if active["now"] == 2:
                two_started.set()
        release.wait(timeout=2)
        with lock:
            active["now"] -= 1
        return [{"wd": {}}]

    monkeypatch.setattr(remote, "_post", fake_post)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(remote.infer_batch, [b"generated"], ["wd"])
            for _index in range(3)
        ]
        overlapped = two_started.wait(timeout=0.5)
        with lock:
            active_before_release = active["now"]
        release.set()
        for future in futures:
            future.result()

    assert overlapped is True
    assert active_before_release == 2
    assert active["max"] == 2


def test_scene_endpoint_admits_three_requests_while_fourth_waits(monkeypatch):
    from services import gpu_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "targets": [{
            "endpoint": "https://one",
            "token": "one",
            "gpu_ids": [0],
            "request_capacity": 3,
        }],
    }
    monkeypatch.setattr(remote, "preflight", lambda *_args: runtime)
    active = {"now": 0, "max": 0}
    lock = threading.Lock()
    three_started = threading.Event()
    release = threading.Event()

    def fake_post(*_args):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            if active["now"] == 3:
                three_started.set()
        release.wait(timeout=2)
        with lock:
            active["now"] -= 1
        return [{"scene": {}}]

    monkeypatch.setattr(remote, "_post", fake_post)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(remote.infer_batch, [b"generated"], ["scene"])
            for _index in range(4)
        ]
        overlapped = three_started.wait(timeout=0.5)
        with lock:
            active_before_release = active["now"]
        release.set()
        for future in futures:
            future.result()

    assert overlapped is True
    assert active_before_release == 3
    assert active["max"] == 3


def test_gpu_concurrent_requests_reserve_two_endpoints_before_waiting(monkeypatch):
    from services import gpu_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "targets": [
            {"endpoint": "https://one", "token": "one", "gpu_ids": [0], "load": 0},
            {"endpoint": "https://two", "token": "two", "gpu_ids": [0], "load": 1},
        ],
    }
    monkeypatch.setattr(remote, "preflight", lambda *_args: runtime)
    monkeypatch.setattr(remote, "_route_cursor", 0)
    observed = []
    started = threading.Event()
    release = threading.Event()
    lock = threading.Lock()

    def fake_post(route, *_args):
        with lock:
            observed.append(route["endpoint"])
            started.set()
        release.wait(timeout=2)
        return [{"search": {}}]

    monkeypatch.setattr(remote, "_post", fake_post)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(remote.infer_batch, [b"generated"], ["search"])
        assert started.wait(timeout=1)
        second = pool.submit(remote.infer_batch, [b"generated"], ["search"])
        deadline = time.monotonic() + 1
        while len(observed) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        release.set()
        first.result()
        second.result()

    assert set(observed) == {"https://one", "https://two"}


def test_three_concurrent_gpu_requests_reserve_complete_compatible_pool(monkeypatch):
    from services import gpu_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "targets": [
            {
                "endpoint": f"https://worker-{index}", "token": str(index),
                "gpu_ids": [0], "load": index,
            }
            for index in range(3)
        ],
    }
    monkeypatch.setattr(remote, "preflight", lambda *_args: runtime)
    monkeypatch.setattr(remote, "_route_cursor", 0)
    observed = []
    started = threading.Event()
    release = threading.Event()
    lock = threading.Lock()

    def fake_post(route, *_args):
        with lock:
            observed.append(route["endpoint"])
            if len(observed) == 1:
                started.set()
        release.wait(timeout=2)
        return [{"search": {}}]

    monkeypatch.setattr(remote, "_post", fake_post)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(remote.infer_batch, [b"generated"], ["search"])]
        assert started.wait(timeout=1)
        futures.extend(
            pool.submit(remote.infer_batch, [b"generated"], ["search"])
            for _ in range(2)
        )
        deadline = time.monotonic() + 1
        while len(observed) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        release.set()
        for future in futures:
            future.result()

    assert set(observed) == {
        "https://worker-0", "https://worker-1", "https://worker-2",
    }


def test_gpu_failed_batch_uses_at_most_two_distinct_endpoints(monkeypatch):
    from services import gpu_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "targets": [
            {
                "endpoint": f"https://worker-{index}", "token": str(index),
                "gpu_ids": [0], "load": index,
            }
            for index in range(3)
        ],
    }
    monkeypatch.setattr(remote, "preflight", lambda *_args: runtime)
    monkeypatch.setattr(remote, "_route_cursor", 0)
    attempted = []

    def fail(route, *_args):
        attempted.append(route["endpoint"])
        raise TimeoutError("generated failure")

    monkeypatch.setattr(remote, "_post", fail)
    with pytest.raises(remote.RemoteGpuError):
        remote.infer_batch([b"generated"], ["search"])

    assert len(attempted) == 2
    assert len(set(attempted)) == 2


def test_face_concurrent_requests_reserve_two_endpoints_before_waiting(monkeypatch):
    from services import face_remote_inference as remote

    runtime = {
        "config_hash": "a" * 64,
        "targets": [
            {"endpoint": "https://one", "token": "one", "gpu_ids": [0], "load": 0},
            {"endpoint": "https://two", "token": "two", "gpu_ids": [0], "load": 1},
        ],
    }
    monkeypatch.setattr(remote, "preflight", lambda: runtime)
    monkeypatch.setattr(remote, "_gpu_cursor", 0)
    monkeypatch.setattr(remote, "_decode_faces", lambda _result, _image: [])
    observed = []
    started = threading.Event()
    release = threading.Event()
    lock = threading.Lock()

    def fake_post(endpoint, *_args):
        with lock:
            observed.append(endpoint)
            started.set()
        release.wait(timeout=2)
        return {"success": True}

    monkeypatch.setattr(remote, "_post_image", fake_post)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(remote.infer_source_bytes, b"generated", object())
        assert started.wait(timeout=1)
        second = pool.submit(remote.infer_source_bytes, b"generated", object())
        deadline = time.monotonic() + 1
        while len(observed) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        release.set()
        first.result()
        second.result()

    assert set(observed) == {"https://one", "https://two"}


@pytest.mark.parametrize(("workers", "expected"), ((0, 1), (1, 2), (3, 6), (64, 128), (80, 128)))
def test_recommended_queue_depth_is_two_per_compatible_worker_with_cap(workers, expected):
    from services.worker_fleet_scheduler import recommended_queue_depth

    assert recommended_queue_depth(workers) == expected


def test_semantic_hash_excludes_execution_microbatch(monkeypatch, tmp_path):
    from gpu_worker_runtime import GpuInferenceRuntime

    monkeypatch.setattr(GpuInferenceRuntime, "_model_hashes", lambda _self, _workloads: {"wd": "a" * 64})
    monkeypatch.setenv("AISMART_WD_EXECUTION_BATCH", "16")
    first = GpuInferenceRuntime(tmp_path).config_hash(["wd"])
    monkeypatch.setenv("AISMART_WD_EXECUTION_BATCH", "32")
    second = GpuInferenceRuntime(tmp_path).config_hash(["wd"])
    assert first == second
