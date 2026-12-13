# PURPOSE: Pure-sync TDD tests for Batch 5 (worker security, compute pairing, Docker/Compose, deploy scripts, galleryctl, desktop).
# WHEN: Run after modifying any Batch 5 subsystem to verify security invariants and behavioral fixes.
# MAINTAIN: Keep tests offline, isolated, pure-sync/direct-async (no TestClient), and independent of optional GUI/crypto libs.
# DO NOT: Touch production databases, real user photos, Docker daemon, or external networks.
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from fastapi import HTTPException


ROOT = Path(__file__).resolve().parents[1]


def _drive_coro(coro):
    """Execute a coroutine synchronously without creating an OS event loop."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("coroutine unexpectedly suspended")


class _SyncAsyncLock:
    """In-memory async context manager tracking lock acquire/release without an event loop."""

    def __init__(self):
        self.acquire_count = 0
        self.release_count = 0

    async def __aenter__(self):
        self.acquire_count += 1
        return self

    async def __aexit__(self, *_args):
        self.release_count += 1
        return False


class _FakeRequest:
    """Minimal ASGI-like Request double for direct async FastAPI endpoint testing."""

    def __init__(self, body: bytes = b"", headers: dict[str, str] | None = None, *, chunk_size: int = 1024):
        self._body = body
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self._chunk_size = chunk_size
        self.stream_iterated = False

    async def stream(self):
        self.stream_iterated = True
        for index in range(0, len(self._body), self._chunk_size):
            yield self._body[index:index + self._chunk_size]


# ---------------------------------------------------------------------------
# 1. face_worker_client
# ---------------------------------------------------------------------------

def test_face_worker_client_has_os_import_and_https_guard(tmp_path, monkeypatch):
    from services import face_worker_client

    assert hasattr(face_worker_client, "os")
    face_worker_client._record_assignment(tmp_path, endpoint="https://worker.example", job_id="job-1", state="running")
    saved = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert saved["worker_assignment"]["job_id"] == "job-1"

    monkeypatch.setenv("AISMART_WORKER_ALLOW_INSECURE_LAN", "1")
    with pytest.raises(ValueError, match="HTTPS"):
        face_worker_client.validate_endpoint("http://10.20.0.10:8787")
    assert face_worker_client.validate_endpoint("http://127.0.0.1:8787/") == "http://127.0.0.1:8787"
    assert face_worker_client.validate_endpoint("https://worker.example:8787/") == "https://worker.example:8787"


# ---------------------------------------------------------------------------
# 2. worker_app
# ---------------------------------------------------------------------------

def test_worker_app_validate_lease_uses_compare_digest(monkeypatch):
    import worker_app

    calls = []
    real_compare = worker_app.hmac.compare_digest

    def spy_compare(a, b):
        calls.append((a, b))
        return real_compare(a, b)

    monkeypatch.setattr(worker_app.hmac, "compare_digest", spy_compare)
    state = {"lease_token": "secret-lease-token", "generation": 2, "lease_expires_at": time.time() + 60}
    worker_app._validate_lease(state, "secret-lease-token", 2)
    assert calls == [("secret-lease-token", "secret-lease-token")]

    with pytest.raises(HTTPException) as exc:
        worker_app._validate_lease(state, "wrong-lease-token", 2)
    assert exc.value.status_code == 409


def test_worker_app_infer_media_auth_and_size_cap_before_decode(monkeypatch):
    import worker_app

    monkeypatch.setattr(worker_app, "TOKEN", "unit-worker-token")

    # Unauthenticated request must fail 401 BEFORE reading/streaming body
    unauth_req = _FakeRequest(body=b'{"not":"read"}', headers={"content-length": "9999999999"})
    with pytest.raises(HTTPException) as exc:
        _drive_coro(worker_app.infer_media(unauth_req, authorization=None))
    assert exc.value.status_code == 401
    assert unauth_req.stream_iterated is False

    # Oversized body must fail 413 BEFORE JSON/base64 decoding
    monkeypatch.setenv("AISMART_MEDIA_MAX_BODY_BYTES", "1024")
    big_req = _FakeRequest(body=b"x" * 2048, headers={"content-length": "2048"})
    with pytest.raises(HTTPException) as exc:
        _drive_coro(worker_app.infer_media(big_req, authorization="Bearer unit-worker-token"))
    assert exc.value.status_code == 413
    assert big_req.stream_iterated is False

    # Streaming oversized body without content-length also fails 413
    stream_big_req = _FakeRequest(body=b"x" * 2048, headers={}, chunk_size=512)
    with pytest.raises(HTTPException) as exc:
        _drive_coro(worker_app.infer_media(stream_big_req, authorization="Bearer unit-worker-token"))
    assert exc.value.status_code == 413

    # Unknown item field still returns 422
    monkeypatch.delenv("AISMART_MEDIA_MAX_BODY_BYTES", raising=False)
    bad_field_body = json.dumps({
        "kind": "image",
        "workloads": ["search"],
        "items": [{"content_type": "image/jpeg", "content_b64": base64.b64encode(b"img").decode(), "source_path": "/secret"}],
    }).encode("utf-8")
    with pytest.raises(HTTPException) as exc:
        _drive_coro(worker_app.infer_media(_FakeRequest(bad_field_body), authorization="Bearer unit-worker-token"))
    assert exc.value.status_code == 422


def test_worker_app_readiness_cache_and_invalidation(monkeypatch):
    import worker_app

    worker_app._clear_readiness_cache()
    monkeypatch.setenv("AISMART_WORKER_ROLE", "gpu-only")
    monkeypatch.setattr(worker_app, "READINESS_CACHE_TTL_SECONDS", 10.0)

    calls_1 = []
    def caps_unready():
        calls_1.append(1)
        return {"usable_gpu_ids": [], "faiss_gpu_smoke_by_id": {}, "face_inference": {"available": False, "gpu_ids": []}}

    monkeypatch.setattr(worker_app, "_capabilities", caps_unready)
    payload_a, status_a = worker_app._readiness_payload()
    payload_b, status_b = worker_app._readiness_payload()
    assert status_a == status_b == 503
    assert payload_a["status"] == payload_b["status"] == "not_ready"
    assert len(calls_1) == 1  # cached on second call

    # Replacing _capabilities (as tests do) automatically invalidates cache
    calls_2 = []
    def caps_ready():
        calls_2.append(1)
        return {"usable_gpu_ids": [0, 2], "faiss_gpu_smoke_by_id": {"0": True, "2": True}, "face_inference": {"available": True, "gpu_ids": [0, 2]}}

    monkeypatch.setattr(worker_app, "_capabilities", caps_ready)
    payload_c, status_c = worker_app._readiness_payload()
    assert status_c == 200
    assert payload_c["usable_gpu_ids"] == [0, 2]
    assert len(calls_2) == 1

    # /health must never touch _capabilities
    monkeypatch.setattr(worker_app, "_capabilities", lambda: pytest.fail("/health called _capabilities"))
    assert worker_app.health()["status"] == "ok"


def test_worker_app_upload_artifact_size_cap_lock_and_invalid_cleanup(tmp_path, monkeypatch):
    import worker_app

    monkeypatch.setattr(worker_app, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(worker_app, "TOKEN", "unit-worker-token")
    monkeypatch.setattr(worker_app, "ARTIFACT_MAX_BYTES", 64)

    to_thread_calls = []
    async def immediate_to_thread(fn, *args, **kwargs):
        to_thread_calls.append(getattr(fn, "__name__", str(fn)))
        return fn(*args, **kwargs)

    locks: dict[str, _SyncAsyncLock] = {}
    monkeypatch.setattr(worker_app.asyncio, "to_thread", immediate_to_thread)
    monkeypatch.setattr(worker_app, "_job_upload_lock", lambda jid: locks.setdefault(jid, _SyncAsyncLock()))

    job_id = "job-upload-test-1"
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    state = {
        "state": "uploading",
        "generation": 1,
        "lease_token": "lease-abc",
        "lease_expires_at": time.time() + 120,
        "request": {},
    }
    worker_app._write_state(job_id, state)

    # Size cap > ARTIFACT_MAX_BYTES -> 413
    with pytest.raises(HTTPException) as exc:
        _drive_coro(worker_app.upload_artifact(
            job_id, "embeddings.npy", _FakeRequest(b"x" * 100),
            authorization="Bearer unit-worker-token",
            x_lease_token="lease-abc", x_generation=1,
            x_upload_offset=0, x_total_size=100, x_sha256="a" * 64,
        ))
    assert exc.value.status_code == 413

    # Pre-create stale .invalid.* temp file and upload with bad sha256 -> 422 and zero .invalid.* left behind
    stale = job_dir / "embeddings.npy.invalid.12345"
    stale.write_bytes(b"stale")
    with pytest.raises(HTTPException) as exc:
        _drive_coro(worker_app.upload_artifact(
            job_id, "embeddings.npy", _FakeRequest(b"payload-data"),
            authorization="Bearer unit-worker-token",
            x_lease_token="lease-abc", x_generation=1,
            x_upload_offset=0, x_total_size=12, x_sha256="0" * 64,
        ))
    assert exc.value.status_code == 422
    assert not (job_dir / "embeddings.npy").exists()
    assert list(job_dir.glob("*.invalid.*")) == []

    # Valid upload succeeds, uses per-job lock, and offloads disk writes with asyncio.to_thread
    content = b"valid-embeddings"
    digest = hashlib.sha256(content).hexdigest()
    result = _drive_coro(worker_app.upload_artifact(
        job_id, "embeddings.npy", _FakeRequest(content),
        authorization="Bearer unit-worker-token",
        x_lease_token="lease-abc", x_generation=1,
        x_upload_offset=0, x_total_size=len(content), x_sha256=digest,
    ))
    assert result == {"offset": len(content), "complete": True}
    assert locks[job_id].acquire_count == locks[job_id].release_count == 2
    assert "_append_chunk_sync" in to_thread_calls
    assert "_sha256_file_sync" in to_thread_calls


# ---------------------------------------------------------------------------
# 3. worker_registry
# ---------------------------------------------------------------------------

def test_worker_registry_cli_nodes_visible_and_no_db_lock_during_handshake(tmp_path, monkeypatch):
    from services import face_worker_client, worker_registry

    monkeypatch.setenv("CLI_WORKER_TOKEN", "cli-secret-token")
    monkeypatch.setattr(face_worker_client, "validate_endpoint", lambda value: value.rstrip("/"))
    handshake_resp = {
        "protocol": "1.2",
        "running_jobs": 0,
        "capabilities": {
            "faiss_gpu_smoke": True,
            "faiss_gpu_ids": [0],
            "faiss_gpu_smoke_by_id": {"0": True},
        },
    }
    monkeypatch.setattr(face_worker_client, "handshake", lambda *_args, **_kwargs: handshake_resp)
    worker_registry.register_node(tmp_path, "cli-node-1", "https://cli-worker.example", "CLI_WORKER_TOKEN", priority=10)
    worker_registry.register_node(tmp_path, "cli-node-2", "https://cli-worker2.example", "CLI_WORKER_TOKEN", priority=20)

    # Verify concurrent SQLite writer succeeds DURING outbound handshake (DB write lock not held)
    concurrent_write_ok = []

    def handshake_with_concurrent_writer(endpoint, _token, workloads=None, ca_ref=None):
        conn = sqlite3.connect(tmp_path / "worker_registry.db", timeout=0.5)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("ROLLBACK")
            concurrent_write_ok.append(endpoint)
        finally:
            conn.close()
        return handshake_resp

    monkeypatch.setattr(face_worker_client, "handshake", handshake_with_concurrent_writer)
    nodes = worker_registry.healthy_nodes(tmp_path, "faiss-gpu", workloads=("cluster",))
    assert [n["node_id"] for n in nodes] == ["cli-node-1", "cli-node-2"]
    assert len(concurrent_write_ok) == 2


# ---------------------------------------------------------------------------
# 4. face_cluster_backends
# ---------------------------------------------------------------------------

def test_face_cluster_backends_worker_api_auto_does_not_require_faiss_cpu(tmp_path, monkeypatch):
    import config
    from services import face_cluster_backends as backends, worker_registry

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setenv("AISMART_FACE_CLUSTER_TRANSPORT", "worker-api")
    monkeypatch.setenv("AISMART_FACE_CLUSTER_BACKEND", "auto")
    monkeypatch.delenv("AISMART_FACE_CLUSTER_WORKER_URL", raising=False)
    monkeypatch.delenv("AISMART_FACE_CLUSTER_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE", raising=False)
    monkeypatch.delenv("AISMART_FACE_CLUSTER_ENGINE", raising=False)

    probed_backends = []

    def fake_healthy_nodes(_db_dir, backend, workloads=None):
        probed_backends.append((backend, workloads))
        return [{
            "node_id": "gpu-node",
            "endpoint": "https://gpu-worker.example",
            "token": "tok",
            "ca_ref": None,
            "handshake": {"workload_config_hashes": {"face_cluster": "a" * 64}},
        }]

    monkeypatch.setattr(worker_registry, "healthy_nodes", fake_healthy_nodes)
    monkeypatch.setattr(backends, "_probe_runtime", lambda *_args: {
        "faiss_cpu": False, "faiss_gpu": True, "gpu_count": 1,
        "gpu_ids": [0], "gpu_smoke_by_id": {"0": True}, "disk_free": 10**12,
    })
    monkeypatch.setattr(backends.shutil, "disk_usage", lambda _p: SimpleNamespace(free=10**12))

    plan = backends.preflight_cluster(1000, 512, tmp_path / "staging")
    assert probed_backends == [("faiss-gpu", ("cluster",))]
    assert plan.backend == "faiss-gpu"
    assert plan.transport == "worker-api"


# ---------------------------------------------------------------------------
# 5. face_remote_inference & gpu_remote_inference
# ---------------------------------------------------------------------------

def test_remote_inference_distributes_across_gpu_ids_and_expires_preflight_cache(monkeypatch):
    from services import face_remote_inference as face_remote
    from services import gpu_remote_inference as gpu_remote

    monkeypatch.setattr(face_remote, "_gpu_cursor", 0)
    face_runtime = {
        "config_hash": "a" * 64,
        "targets": [{"endpoint": "https://w1", "token": "t", "gpu_ids": [0, 1]}],
    }
    face_gpus = [face_remote._routes(face_runtime)[0]["gpu_id"] for _ in range(4)]
    assert face_gpus == [0, 1, 0, 1]

    monkeypatch.setattr(gpu_remote, "_route_cursor", 0)
    gpu_runtime = {
        "config_hash": "a" * 64,
        "targets": [{"endpoint": "https://w1", "token": "t", "gpu_ids": [0, 2]}],
    }
    media_gpus = [gpu_remote._routes(gpu_runtime)[0]["gpu_id"] for _ in range(4)]
    assert media_gpus == [0, 2, 0, 2]

    # Verify _preflight_snapshot expires stale cache entries after TTL
    monkeypatch.setattr(gpu_remote, "_endpoints", lambda: ["https://w1"])
    stale_key = (("https://w1",), ("search",))
    monkeypatch.setattr(gpu_remote, "_preflight_cache", {
        "cache_key": stale_key,
        "targets": [{"endpoint": "https://stale", "token": "t", "gpu_ids": [0]}],
        "config_hash": "0" * 64,
        "checked_at": time.monotonic() - 120.0,
    })
    refreshed = []
    monkeypatch.setattr(gpu_remote, "preflight", lambda workloads=None: refreshed.append(workloads) or {"fresh": True})
    result = gpu_remote._preflight_snapshot(["search"])
    assert result == {"fresh": True}
    assert refreshed == [["search"]]


# ---------------------------------------------------------------------------
# 6. routes/compute.py & services/compute_pairing.py
# ---------------------------------------------------------------------------

def test_compute_routes_catch_pairing_error_cleanly(monkeypatch):
    from routes import compute
    from services.compute_pairing import PairingError

    class _FailingAuthority:
        def create_pairing(self, _url):
            raise PairingError("worker image digest is not configured")

        def list_nodes(self):
            raise PairingError("CA material is incomplete")

    monkeypatch.setenv("AISMART_CONTROLLER_URL", "https://controller.example:37423")
    monkeypatch.setattr(compute, "_authority", lambda: _FailingAuthority())

    with pytest.raises(HTTPException) as exc1:
        compute.create_pairing({})
    assert exc1.value.status_code == 422

    with pytest.raises(HTTPException) as exc2:
        compute.list_nodes()
    assert exc2.value.status_code == 503


def test_compute_pairing_no_logger_and_no_redirects(tmp_path, monkeypatch):
    import httpx
    from services import compute_pairing

    source = (ROOT / "services" / "compute_pairing.py").read_text(encoding="utf-8")
    assert "logger." not in source
    assert "follow_redirects=False" in source

    ca = tmp_path / "ca.crt"
    tok = tmp_path / "node.token"
    ca.write_text("dummy-ca", encoding="utf-8")
    tok.write_text("secret-token\n", encoding="utf-8")

    authority = compute_pairing.ComputeAuthority.__new__(compute_pairing.ComputeAuthority)
    authority._ca_cert = ca

    captured = {}

    class _RedirectClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get(self, url, headers=None):
            return SimpleNamespace(status_code=302, raise_for_status=lambda: None, json=lambda: {})

    monkeypatch.setattr(compute_pairing.ssl, "create_default_context", lambda **_kw: object())
    monkeypatch.setattr(httpx, "Client", _RedirectClient)

    with pytest.raises(compute_pairing.PairingError, match="redirect"):
        authority._tls_handshake({"endpoint": "https://worker.example:8787", "token_ref": str(tok)})
    assert captured["follow_redirects"] is False


# ---------------------------------------------------------------------------
# 7. model_manifest & model_pack
# ---------------------------------------------------------------------------

def test_model_manifest_copy_verified_file_checks_source_before_mkdir(tmp_path):
    from services.model_manifest import ModelImportError, copy_verified_file

    missing_source = tmp_path / "does_not_exist.bin"
    dest_dir = tmp_path / "should_not_be_created" / "nested"
    destination = dest_dir / "model.bin"

    with pytest.raises(ModelImportError, match="unavailable"):
        copy_verified_file(missing_source, destination, "a" * 64)
    assert not (tmp_path / "should_not_be_created").exists()

    # model_pack._verify_ram_notice is also read-only when notice file is missing
    pack_source = (ROOT / "services" / "model_pack.py").read_text(encoding="utf-8")
    assert "_verify_ram_notice(pack_root, entry)" in pack_source


# ---------------------------------------------------------------------------
# 8. Docker, Compose, .dockerignore, Requirements
# ---------------------------------------------------------------------------

def test_dockerfiles_compose_dockerignore_and_requirements_contracts():
    app_df = (ROOT / "docker" / "app.Dockerfile").read_text(encoding="utf-8")
    assert "ffmpeg" in app_df
    assert '"--no-open"' in app_df
    assert "scripts/app_healthcheck.py" in app_df
    assert "container_secret_entrypoint.py" in app_df
    assert "USER gallery" in app_df
    assert app_df.index("pip install --no-cache-dir /tmp/pycparser") < app_df.index("ARG GALLERY_APP_VERSION") < app_df.index("COPY . /app")

    for name in (
        "worker.Dockerfile",
        "worker-cuda12-legacy.Dockerfile",
        "worker-cuda12-modern.Dockerfile",
        "worker-cuda12-sm60-py311.Dockerfile",
        "worker-cuda12-universal.Dockerfile",
    ):
        df = (ROOT / "docker" / name).read_text(encoding="utf-8")
        assert "COPY services/ /app/services/" in df, name

    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for pattern in ("llm_providers.json", "*_llm_providers.json", "secrets/", "*.key", "*.pem", ".env", "backup/", "database/", "logs/", "Photos_TEST/"):
        assert pattern in dockerignore, pattern

    compose_text = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "${GALLERY_APP_BIND:-127.0.0.1}:${GALLERY_APP_PORT:-37423}:37423" in compose_text
    assert "build:" not in compose_text
    assert "reservations:" not in compose_text
    yaml.safe_load(compose_text)

    dev_compose_path = ROOT / "compose.dev.yaml"
    assert dev_compose_path.is_file()
    dev_compose = yaml.safe_load(dev_compose_path.read_text(encoding="utf-8"))
    assert dev_compose["services"]["app"]["build"]["dockerfile"] == "docker/app.Dockerfile"

    req_lines = [line.strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")]
    assert sum(1 for line in req_lines if line.lower().startswith("fastapi")) == 1
    assert any(line.lower().startswith("cryptography>=") for line in req_lines)

    app_req = (ROOT / "requirements" / "app.txt").read_text(encoding="utf-8").splitlines()
    assert "faiss-cpu==1.11.0" in app_req
    assert any(line.startswith("cryptography") for line in app_req)
    assert any(line.startswith("opencv-python-headless") for line in app_req)
    assert any(line.startswith("imageio-ffmpeg") for line in app_req)


# ---------------------------------------------------------------------------
# 9. Runtime & Deploy Scripts
# ---------------------------------------------------------------------------

def test_app_healthcheck_uses_configured_port_and_disables_proxy(monkeypatch):
    from scripts import app_healthcheck

    monkeypatch.delenv("AISMART_APP_TLS_CERT_FILE", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.setenv("AISMART_LIBRARY_1_PORT", "39123")
    monkeypatch.setenv("HTTP_PROXY", "http://192.0.2.1:8080")

    observed = {}

    class _FakeOpener:
        def open(self, url, timeout=None):
            observed["url"] = url
            observed["timeout"] = timeout
            return self

        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_build_opener(*handlers):
        observed["handlers"] = handlers
        return _FakeOpener()

    monkeypatch.setattr(app_healthcheck.urllib.request, "build_opener", fake_build_opener)
    assert app_healthcheck.main() == 0
    assert observed["url"] == "http://127.0.0.1:39123/health"
    proxy_handlers = [h for h in observed["handlers"] if isinstance(h, app_healthcheck.urllib.request.ProxyHandler)]
    assert len(proxy_handlers) == 1
    assert proxy_handlers[0].proxies == {}


def test_container_secret_entrypoint_rejects_traversal_env_name_and_symlink_dest(tmp_path, monkeypatch):
    from scripts import container_secret_entrypoint as entrypoint

    monkeypatch.setattr(entrypoint.os, "geteuid", lambda: 0, raising=False)
    for bad_name in ("AISMART_../escape_FILE", "AISMART_foo/bar_FILE", "AISMART_bad-name_FILE"):
        monkeypatch.setenv("GALLERY_SECRET_ENV_NAMES", bad_name)
        with pytest.raises(RuntimeError, match="invalid"):
            entrypoint.main(["python", "app.py"])

    # Symlinked DESTINATION_ROOT rejected when source is a valid regular file
    src_root = tmp_path / "secrets"
    src_root.mkdir()
    src_file = src_root / "key"
    src_file.write_bytes(b"secret")
    dest_root = tmp_path / "dest_link"
    dest_root.mkdir()

    monkeypatch.setattr(entrypoint, "SOURCE_ROOT", src_root)
    monkeypatch.setattr(entrypoint, "DESTINATION_ROOT", dest_root)
    monkeypatch.setenv("GALLERY_SECRET_ENV_NAMES", "AISMART_APP_TLS_KEY_FILE")
    monkeypatch.setenv("AISMART_APP_TLS_KEY_FILE", str(src_file))

    real_lstat = os.lstat

    def fake_lstat(path):
        if Path(path) == dest_root:
            return SimpleNamespace(st_mode=0o120777)
        return real_lstat(path)

    monkeypatch.setattr(entrypoint.os, "lstat", fake_lstat)
    with pytest.raises(RuntimeError, match="symlink"):
        entrypoint.main(["python", "app.py"])


def test_deploy_and_build_scripts_fixes(monkeypatch):
    ubuntu = (ROOT / "scripts" / "deploy_gpu_worker_ubuntu.sh").read_text(encoding="utf-8")
    assert "${worker_image}" not in ubuntu
    assert "${worker_image_id}" in ubuntu
    assert "GALLERY_GPU_WORKER_IMAGE" in ubuntu
    assert "require_arg_value" in ubuntu

    local_ps1 = (ROOT / "scripts" / "deploy_local.ps1").read_text(encoding="utf-8")
    assert "--certificate-path" in local_ps1
    assert "--key-path" in local_ps1
    assert "--ca-path" in local_ps1
    assert "http://127.0.0.1:37423/health" in local_ps1

    build_sh_lines = (ROOT / "scripts" / "build_galleryctl_linux.sh").read_text(encoding="utf-8").splitlines()
    assert build_sh_lines[0] == "#!/bin/sh"

    from scripts import run_with_worker_token as wrapper

    captured = {}
    monkeypatch.setattr(
        wrapper.subprocess,
        "run",
        lambda cmd, **_kw: captured.setdefault("ssh", cmd) and SimpleNamespace(stdout="z" * 40),
    )
    monkeypatch.setattr(wrapper.subprocess, "call", lambda _cmd, env: captured.setdefault("env", env) and 0)
    assert wrapper.main([
        "--ssh", "ops@host",
        "--token-path", "/etc/gallery/my token;id",
        "--worker-url", "https://worker.example:8787",
        "--", "python", "check.py",
    ]) == 0
    assert captured["ssh"] == ["ssh", "ops@host", "cat", "'/etc/gallery/my token;id'"]


# ---------------------------------------------------------------------------
# 10. galleryctl/*
# ---------------------------------------------------------------------------

def test_galleryctl_posix_pending_writable_then_readonly(tmp_path, monkeypatch):
    import galleryctl.installer as installer

    chmod_events = []
    real_chmod = Path.chmod

    def spy_chmod(self, mode):
        chmod_events.append((self.name, mode))
        # On Windows avoid setting READONLY on temp dir files that pytest cleans up
        if os.name == "nt" and mode == 0o400:
            return None
        return real_chmod(self, mode)

    class _PosixOsProxy:
        name = "posix"

        def __getattr__(self, attr):
            return getattr(os, attr)

    monkeypatch.setattr(installer, "os", _PosixOsProxy())
    monkeypatch.setattr(Path, "chmod", spy_chmod)

    installer._save(tmp_path, {"schema_version": 1})
    pending_modes = [mode for name, mode in chmod_events if name.endswith(".pending")]
    # Must set 0o600 before writing and 0o400 after writing
    assert 0o600 in pending_modes
    assert pending_modes[-1] == 0o400
    assert pending_modes.index(0o600) < len(pending_modes) - 1


def test_galleryctl_compose_envs_worker_mounts_spec_and_cli_json_errors(tmp_path, monkeypatch, capsys):
    from galleryctl import installer, worker_enrollment, windows_gui
    from galleryctl import __main__ as cli

    # Controller compose has profile envs and handles default HTTPS port 443
    ctrl_compose = installer._controller_compose(
        "gallery-controller-1-0-0",
        "registry.example/app@sha256:" + "a" * 64,
        "/secrets/token",
        library_dir="/host/lib",
        data_dir="/host/data",
        controller_url="https://controller.example",
        worker_image_id="registry.example/worker@sha256:" + "b" * 64,
        model_version="v1",
        controller_tls={
            "release": "1.0.0",
            "certificate_ref": "/secrets/c.crt",
            "private_key_ref": "/secrets/c.key",
            "ca_ref": "/secrets/ca.crt",
        },
    )
    assert "AISMART_DEFAULT_PROFILE: container" in ctrl_compose
    assert "AISMART_LIBRARY_1_PROFILE: container" in ctrl_compose
    assert "AISMART_LIBRARY_1_SOURCE_DIR: /library" in ctrl_compose
    assert "AISMART_LIBRARY_1_DATABASE_DIR: /data" in ctrl_compose
    assert '"443:37423"' in ctrl_compose
    assert "None:37423" not in ctrl_compose

    # Dead _private_csr removed from installer
    assert not hasattr(installer, "_private_csr")

    # Worker compose mounts /data/models:ro and /data/jobs + healthcheck interval/start_period
    worker_compose_path = tmp_path / "worker.compose.yaml"
    worker_enrollment._write_compose({
        "project_name": "gallery-worker-test",
        "compose_path": str(worker_compose_path),
        "image_id": "registry.example/worker@sha256:" + "b" * 64,
        "pair_release": "1.0.0",
        "model_version": "v1",
        "gpu_ids": [0],
        "worker_credentials": {
            "0": {
                "node_id": "worker-gpu0",
                "port": 8787,
                "token": "/s/t",
                "certificate": "/s/c",
                "key": "/s/k",
                "ca": "/s/ca",
            }
        },
    })
    worker_compose = worker_compose_path.read_text(encoding="utf-8")
    assert ":/data/models:ro" in worker_compose
    assert "worker_gpu0_jobs:/data/jobs" in worker_compose
    assert "interval: 10s" in worker_compose
    assert "start_period: 30s" in worker_compose
    assert "volumes:" in worker_compose

    # IPv6 host handling + DNS resolution in firewall_resolver
    assert worker_enrollment._endpoint_host("[2001:db8::1]") == "2001:db8::1"
    assert worker_enrollment._url_host("2001:db8::1") == "[2001:db8::1]"
    ipv6_node = worker_enrollment._worker_node_id("2001:db8::1", 0)
    assert ":" not in ipv6_node
    assert worker_enrollment._NODE_ID.fullmatch(ipv6_node)

    monkeypatch.setattr(
        worker_enrollment.socket,
        "getaddrinfo",
        lambda host, *_a, **_kw: [(2, 1, 6, "", ("198.51.100.7", 0))] if host == "ctrl.example" else [],
    )
    assert worker_enrollment._resolve_controller_ip("https://ctrl.example:37423") == "198.51.100.7"

    # galleryctl.spec fixes SPECPATH and hiddenimports
    spec = (ROOT / "galleryctl" / "galleryctl.spec").read_text(encoding="utf-8")
    assert "ROOT = Path(SPECPATH)" in spec
    assert "Path(SPECPATH).parent" not in spec
    assert "services.profile_snapshot" in spec
    assert "galleryctl.worker_enrollment" in spec

    # release-config.example.json matches windows_gui schema
    example_cfg = windows_gui.load_release_config(ROOT / "galleryctl" / "release-config.example.json")
    assert example_cfg["version"] == "1.0.0"

    # run_cli outputs structured JSON error instead of raw traceback
    rc = cli.run_cli(["upgrade", "--root", str(tmp_path / "missing"), "--version", "../../bad", "--image-id", "x", "--confirmed"])
    assert rc == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error_type"] == "ValueError"
    assert "version" in err["error"]

    # run_upgrade confirmation plan respects platform and worker role without database
    win_root = tmp_path / "win-install"
    installer._save_host_state(win_root, {"schema_version": 1, "platform": "windows"})
    plan = installer.run_upgrade(win_root, version="2.0.0", image_id="r/a@sha256:" + "a" * 64, database=None, runner=object(), confirmed=False)
    assert "winget" in plan["confirmation_actions"]

    # retry_step uses ubuntu_apt_update
    ubuntu_root = tmp_path / "ubuntu-host"
    host = installer._ensure_docker(
        ubuntu_root,
        runner=SimpleNamespace(run=lambda _cmd: 1),
        platform="ubuntu",
        confirmed=False,
        accept_license=False,
        admin_approved=False,
        sudo_approved=False,
        pending={},
        resume_command=["galleryctl"],
    )
    assert host["retry_step"] == "ubuntu_apt_update"

    # resume_worker_install is idempotent once state file exists
    worker_root = tmp_path / "worker-done"
    installer._save(worker_root, {"schema_version": 1, "role": "worker", "active_version": "worker-1", "releases": {}})
    assert installer.resume_worker_install(worker_root, runner=object())["active_version"] == "worker-1"

    # run_upgrade supports worker role with database=None and rejects controller with database=None
    w_root = tmp_path / "worker-upgrade"
    w_compose = w_root / "releases" / "1.0.0" / "worker.compose.yaml"
    w_compose.parent.mkdir(parents=True)
    w_compose.write_text("services: {}\n", encoding="utf-8")
    installer._save(w_root, {
        "schema_version": 1,
        "role": "worker",
        "active_version": "1.0.0",
        "releases": {
            "1.0.0": {
                "version": "1.0.0",
                "role": "worker",
                "image_id": "registry.example/worker@sha256:" + "a" * 64,
                "project_name": "gallery-worker-1-0-0",
                "compose_file": "worker.compose.yaml",
                "compose_path": str(w_compose),
                "gpu_ids": [0],
                "expected_services": ["worker-gpu0"],
                "service_count": 1,
                "pair_release": "1.0.0",
                "model_version": "v1",
                "docker_sudo": True,
                "worker_credentials": {
                    "0": {"node_id": "w-gpu0", "port": 8787, "token": "/s/t", "certificate": "/s/c", "key": "/s/k", "ca": "/s/ca"}
                },
            }
        },
        "history": [],
    })
    fake_runner = SimpleNamespace(run=lambda _cmd: 0, health=lambda *_a, **_kw: True)
    upgraded_worker = installer.run_upgrade(
        w_root,
        version="1.1.0",
        image_id="registry.example/worker@sha256:" + "b" * 64,
        database=None,
        runner=fake_runner,
        confirmed=True,
    )
    assert upgraded_worker["active_version"] == "1.1.0"
    assert Path(upgraded_worker["releases"]["1.1.0"]["compose_path"]).is_file()

    # Controller run_upgrade with database=None raises clean ValueError (not TypeError)
    c_root = tmp_path / "ctrl-nodb"
    secret = tmp_path / "secret.txt"
    secret.write_text("tok", encoding="utf-8")
    installer.install_controller(c_root, version="1.0.0", image_id="registry.example/app@sha256:" + "a" * 64, secret_ref=secret)
    with pytest.raises(ValueError, match="SQLite database backup"):
        installer.run_upgrade(
            c_root,
            version="1.1.0",
            image_id="registry.example/app@sha256:" + "b" * 64,
            database=None,
            runner=fake_runner,
            confirmed=True,
        )


# ---------------------------------------------------------------------------
# 11. desktop/*
# ---------------------------------------------------------------------------

def test_desktop_api_client_ping_health_and_reuses_client(monkeypatch):
    import httpx
    from desktop.api_client import ApiClient

    created = []
    requests = []

    class _FakeHttpxClient:
        def __init__(self, base_url, timeout):
            self.base_url = base_url
            self.timeout = timeout
            self.is_closed = False
            created.append(self)

        def get(self, path, params=None):
            requests.append((path, params))
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "ok"})

        def close(self):
            self.is_closed = True

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)
    api = ApiClient("http://127.0.0.1:37423")
    assert api.ping() == {"status": "ok"}
    assert api.get_file_info(1) == {"status": "ok"}
    assert len(created) == 1  # persistent client reused
    assert requests[0] == ("/health", None)
    api.close()
    assert created[0].is_closed is True


def test_desktop_controller_url_encoding_cross_os_paths_and_state_guards(monkeypatch):
    # Provide lightweight PySide6 stub if PySide6 is not installed in headless test env
    if "PySide6" not in sys.modules:
        qt_core = ModuleType("PySide6.QtCore")

        class _FakeSignalInstance:
            def __init__(self):
                self._slots = []

            def connect(self, fn):
                self._slots.append(fn)

            def emit(self, *args):
                for fn in list(self._slots):
                    fn(*args)

        class _FakeSignal:
            def __init__(self, *_types):
                self._name = ""

            def __set_name__(self, _owner, name):
                self._name = f"_sig_{name}"

            def __get__(self, obj, _objtype=None):
                if obj is None:
                    return self
                inst = obj.__dict__.get(self._name)
                if inst is None:
                    inst = _FakeSignalInstance()
                    obj.__dict__[self._name] = inst
                return inst

        class _FakeQObject:
            def __init__(self, parent=None):
                self._parent = parent

        qt_core.QObject = _FakeQObject
        qt_core.Signal = _FakeSignal
        qt_core.Property = lambda *_a, **_kw: (lambda fn: property(fn))
        qt_core.Slot = lambda *_a, **_kw: (lambda fn: fn)
        pyside6 = ModuleType("PySide6")
        pyside6.QtCore = qt_core
        monkeypatch.setitem(sys.modules, "PySide6", pyside6)
        monkeypatch.setitem(sys.modules, "PySide6.QtCore", qt_core)

    sys.modules.pop("desktop.thumbnail_cache", None)
    sys.modules.pop("desktop.controller", None)
    from desktop.api_client import ApiClient
    from desktop.controller import DesktopController, build_media_urls, normalize_folder_path, split_folder_segments

    api = ApiClient("http://127.0.0.1:37423")
    urls = build_media_urls(api, {"relative_path": r"2026\summer #1\photo 50%?v.jpg"})
    assert urls["thumb_url_full"] == "http://127.0.0.1:37423/api/thumbnail/2026/summer%20%231/photo%2050%25%3Fv.jpg?format=jpeg"
    assert urls["file_url_full"] == "http://127.0.0.1:37423/api/file/2026/summer%20%231/photo%2050%25%3Fv.jpg"
    assert urls["video_url_full"] == "http://127.0.0.1:37423/api/video/2026/summer%20%231/photo%2050%25%3Fv.jpg"

    assert split_folder_segments("2026/vacation/day1") == ["2026", "vacation", "day1"]
    assert split_folder_segments(r"2026\vacation\day1") == ["2026", "vacation", "day1"]
    assert normalize_folder_path(r"2026\vacation") == normalize_folder_path("2026/vacation")

    ctrl = DesktopController()
    ctrl._run_in_thread = lambda *_a, **_kw: None
    ctrl._service_available = True

    # Non-health request failure must NOT unload the whole UI
    ctrl._on_request_failed("temporary error")
    assert ctrl._service_available is True
    assert ctrl._error_message == "temporary error"

    # Cross-OS folder lookup works for Linux '/' tree paths when navigated with '\'
    ctrl._folder_tree = [{
        "name": "2026", "path": "2026", "count": 10, "has_children": True,
        "expanded": False, "loading_children": False, "children_loaded": True,
        "children": [{
            "name": "trip", "path": "2026/trip", "count": 4, "has_children": False,
            "expanded": False, "loading_children": False, "children_loaded": True, "children": [],
        }],
    }]
    assert ctrl._find_node(r"2026\trip")["path"] == "2026/trip"
    ctrl._ensure_folder_path_expanded(r"2026\trip")
    assert ctrl._folder_tree[0]["expanded"] is True

    # Stale out-of-order gallery response is ignored
    ctrl._current_folder = "2026/trip"
    ctrl._current_page = 1
    ctrl._gallery_request_seq = 5
    stale_key = ctrl._gallery_cache_key("old_folder", 1)
    ctrl._on_gallery_loaded({
        "key": stale_key, "folder": "old_folder", "page": 1,
        "prefetch_only": False, "request_id": 2,
        "data": {"files": [{"id": 1, "relative_path": "old.jpg"}], "total": 1, "total_pages": 1},
    })
    assert ctrl._current_folder == "2026/trip"
    assert ctrl._gallery_items == []

    # Page cache is bounded at max 50 pages
    for idx in range(60):
        ctrl._cache_page(("f", idx, 50, "filename", "asc", ""), {"files": [], "total": 0, "total_pages": 1})
    assert len(ctrl._page_cache) == 50

    # Reloading an empty page closes an open viewer cleanly
    ctrl._viewer_visible = True
    ctrl._viewer_index = 0
    ctrl._apply_gallery_state({"files": [], "total": 0, "total_pages": 1}, "empty", 1)
    assert ctrl._viewer_visible is False
    ctrl.cleanup()


def test_desktop_qml_fixes_present():
    main_qml = (ROOT / "desktop" / "qml" / "Main.qml").read_text(encoding="utf-8")
    folder_mouse_idx = main_qml.index("id: folderMouse")
    toggle_idx = main_qml.index("desktopController.toggleFolder(modelData.path)")
    assert folder_mouse_idx < toggle_idx
    assert "z: 2" in main_qml
    assert "sourceSize: Qt.size(360, 360)" in main_qml
    assert "value: desktopController.currentPage" not in main_qml

    viewer_qml = (ROOT / "desktop" / "qml" / "components" / "ViewerOverlay.qml").read_text(encoding="utf-8")
    assert "AudioOutput" in viewer_qml
    assert "audioOutput: audioOutput" in viewer_qml
    assert 'file_type === "video"' in viewer_qml
    assert "videoPlayer.stop()" in viewer_qml
    assert "width: parent.width" in viewer_qml
    assert "height: parent.height" in viewer_qml
    assert "onCurrentViewerFileChanged" in viewer_qml
    assert "hostWindow && hostWindow.visibility" in viewer_qml


def test_worker_pid_alive_is_windows_safe_and_never_calls_os_kill_zero(monkeypatch):
    import worker_app

    called = []
    monkeypatch.setattr(worker_app.os, "kill", lambda *a, **kw: called.append(a))
    if os.name == "nt":
        assert worker_app._pid_alive(os.getpid()) is True
        assert worker_app._pid_alive(-1) is False
        assert worker_app._pid_alive(999_999_999) is False
        assert called == []
    assert worker_app._pid_alive(None) is False
    assert worker_app._pid_alive("bad") is False
