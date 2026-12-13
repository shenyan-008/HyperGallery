# PURPOSE: Resumable authenticated client for the Gallery worker API.
# WHEN: A face clustering plan explicitly selects worker-api transport.
# MAINTAIN: Preserve lease fencing, artifact hashes, bounded timeouts, and loopback HTTP exception.
# DO NOT: Send source paths, database files, credentials in URLs, or silently fall back to SSH.
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class WorkerExecutionUncertain(RuntimeError):
    pass


class WorkerNodeFailed(RuntimeError):
    pass


def tls_context(ca_ref=None):
    if not ca_ref:
        return None
    value = str(ca_ref)
    if value.startswith("file:"):
        value = value[5:]
    path = Path(value).expanduser()
    if not path.is_file():
        raise RuntimeError("worker CA file is unavailable")
    return ssl.create_default_context(cafile=str(path))


def _request(url, token, method="GET", payload=None, headers=None, timeout=60, ca_ref=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request_headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        request_headers["Content-Type"] = "application/json"
    request_headers.update(headers or {})
    request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=tls_context(ca_ref)) as response:
            data = response.read()
            return json.loads(data) if data else {}
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"worker API returned HTTP {exc.code}") from exc


_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_METADATA_HOST = "169.254.169.254"
MAX_CLUSTER_ARTIFACT_BYTES = max(
    1024 * 1024,
    int(os.environ.get("AISMART_WORKER_MAX_ARTIFACT_BYTES", str(24 * 1024 * 1024 * 1024))),
)


def _env_allow_lan_http() -> bool:
    for env_key in ("AISMART_ALLOW_LAN_HTTP", "AISMART_ALLOW_LAN_HTTP_WORKERS"):
        raw = (os.environ.get(env_key) or "").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
        if raw in {"0", "false", "no", "off"}:
            return False
    return False


def is_private_lan_host(hostname: str) -> bool:
    host = str(hostname or "").strip().strip("[]").lower()
    if not host or host == _METADATA_HOST:
        return False
    if host in {"127.0.0.1", "localhost", "::1"}:
        return True
    try:
        addr = ipaddress.ip_address(host)
        if addr.is_loopback or addr.is_private:
            return not addr.is_link_local and str(addr) != _METADATA_HOST
        if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NET:
            return True
        return False
    except ValueError:
        # Allow mDNS / LAN-only single-label or .local / .lan hostnames when opted in
        if host.endswith(".local") or host.endswith(".lan") or host.endswith(".internal"):
            return True
        if "." not in host and all(ch.isalnum() or ch in "-_" for ch in host):
            return True
        return False


def validate_endpoint(endpoint, *, allow_lan_http: bool | None = None):
    effective_allow_lan = _env_allow_lan_http() if allow_lan_http is None else bool(allow_lan_http)
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("worker endpoint must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password:
        raise ValueError("worker endpoint must not embed credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("worker endpoint must not contain query or fragment")
    if parsed.hostname.strip("[]") == _METADATA_HOST:
        raise ValueError("worker endpoint cannot target link-local metadata address")
    if parsed.scheme == "http":
        host = parsed.hostname.strip("[]").lower()
        if host not in {"127.0.0.1", "localhost", "::1"}:
            if not (effective_allow_lan and is_private_lan_host(host)):
                raise ValueError("remote worker endpoints must use HTTPS")
    return endpoint.rstrip("/")


def handshake(
    endpoint,
    token,
    workloads=None,
    ca_ref=None,
    *,
    allow_lan_http: bool | None = None,
    timeout: float = 15,
):
    endpoint = validate_endpoint(endpoint, allow_lan_http=allow_lan_http)
    requested = tuple(dict.fromkeys(workloads or ()))
    query = "" if not requested else "?" + urllib.parse.urlencode({
        "workloads": ",".join(requested),
    })
    return _request(endpoint + "/v1/handshake" + query, token, timeout=timeout, ca_ref=ca_ref)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_assignment(run_dir, **values):
    path = Path(run_dir) / "run.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    assignment = payload.get("worker_assignment", {})
    assignment.update(values)
    assignment["updated_at"] = time.time()
    payload["worker_assignment"] = assignment
    partial = Path(str(path) + ".partial")
    partial.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(partial, path)


def _upload(endpoint, token, job_id, lease_token, generation, path, name, ca_ref=None):
    path = Path(path)
    total = path.stat().st_size
    if total > MAX_CLUSTER_ARTIFACT_BYTES:
        raise ValueError("cluster artifact exceeds maximum allowed size (24 GiB)")
    digest = _sha256(path)
    offset = 0
    chunk_size = 8 * 1024 * 1024
    last_renew = time.time()
    with path.open("rb") as handle:
        while offset < total:
            if time.time() - last_renew >= 60:
                _request(f"{endpoint}/v1/jobs/{job_id}/lease/renew", token, method="POST", payload={
                    "lease_token": lease_token, "generation": generation,
                }, ca_ref=ca_ref)
                last_renew = time.time()
            handle.seek(offset)
            chunk = handle.read(chunk_size)
            headers = {
                "Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream",
                "X-Lease-Token": lease_token, "X-Generation": str(generation),
                "X-Upload-Offset": str(offset), "X-Total-Size": str(total), "X-Sha256": digest,
            }
            request = urllib.request.Request(
                f"{endpoint}/v1/jobs/{job_id}/artifacts/{name}", data=chunk, headers=headers, method="PUT"
            )
            try:
                with urllib.request.urlopen(request, timeout=600, context=tls_context(ca_ref)) as response:
                    result = json.loads(response.read())
                chunk_retries = 0
            except urllib.error.HTTPError as exc:
                if exc.code == 409:
                    detail = json.loads(exc.read())
                    offset = int(detail.get("detail", {}).get("expected_offset", offset))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError):
                chunk_retries = locals().get("chunk_retries", 0) + 1
                if chunk_retries > 5:
                    raise
                time.sleep(min(2.0 * chunk_retries, 10.0))
                continue
            offset = int(result["offset"])
    return digest


def _download(endpoint, token, job_id, name, target, ca_ref=None):
    request = urllib.request.Request(
        f"{endpoint}/v1/jobs/{job_id}/artifacts/{name}",
        headers={"Authorization": f"Bearer {token}"}, method="GET",
    )
    partial = Path(str(target) + ".partial")
    expected_hash = ""
    with urllib.request.urlopen(request, timeout=120, context=tls_context(ca_ref)) as response, partial.open("wb") as handle:
        expected_hash = response.headers.get("X-Sha256", "")
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    if not expected_hash or _sha256(partial) != expected_hash:
        raise RuntimeError("worker result download hash mismatch")
    os.replace(partial, target)


def _run_cluster_node(
    endpoint,
    token,
    run_dir,
    snapshot,
    plan,
    worker_engine,
    parameters,
    ca_ref=None,
    *,
    allow_lan_http: bool | None = None,
):
    endpoint = validate_endpoint(endpoint, allow_lan_http=allow_lan_http)
    idempotency = hashlib.sha256(json.dumps({
        "input_hash": snapshot["input_hash"], "backend": plan.backend,
        "gpu_ids": list(plan.gpu_ids), "parameters": parameters,
    }, sort_keys=True).encode("utf-8")).hexdigest()
    created = _request(endpoint + "/v1/jobs", token, method="POST", payload={
        "idempotency_key": idempotency, "input_hash": snapshot["input_hash"],
        "count": snapshot["count"], "dimension": snapshot["dimension"],
        "engine": worker_engine, "gpu_ids": list(plan.gpu_ids), "parameters": parameters,
    }, ca_ref=ca_ref)
    job_id = created["job_id"]
    lease_token = created["lease_token"]
    generation = int(created["generation"])
    _record_assignment(
        run_dir, endpoint=endpoint, job_id=job_id, generation=generation,
        state=created["state"],
    )
    if created["state"] not in {"running", "succeeded"}:
        _upload(endpoint, token, job_id, lease_token, generation, Path(run_dir) / "embeddings.npy", "embeddings.npy", ca_ref=ca_ref)
        _upload(endpoint, token, job_id, lease_token, generation, Path(run_dir) / "manifest.json", "manifest.json", ca_ref=ca_ref)
        try:
            _request(f"{endpoint}/v1/jobs/{job_id}/start", token, method="POST", payload={
                "lease_token": lease_token, "generation": generation,
            }, ca_ref=ca_ref)
        except Exception as exc:
            raise WorkerExecutionUncertain(
                "worker start acknowledgement was not received; refusing failover"
            ) from exc
    timeout_at = time.time() + int(os.environ.get("AISMART_FACE_CLUSTER_WORKER_TIMEOUT", "86400"))
    last_renew = 0.0
    poll_failures = 0
    while time.time() < timeout_at:
        try:
            state = _request(f"{endpoint}/v1/jobs/{job_id}", token, ca_ref=ca_ref)
            poll_failures = 0
        except Exception as exc:
            poll_failures += 1
            if poll_failures >= 2:
                raise WorkerExecutionUncertain(
                    "worker execution state is unknown after two poll failures; refusing failover"
                ) from exc
            time.sleep(2)
            continue
        if state["state"] == "succeeded":
            summary_path = Path(run_dir) / "summary.worker-api.json"
            labels_path = Path(run_dir) / "labels.worker-api.npy"
            _download(endpoint, token, job_id, "summary.json", summary_path, ca_ref=ca_ref)
            _download(endpoint, token, job_id, "labels.npy", labels_path, ca_ref=ca_ref)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["labels_file"] = labels_path.name
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            _record_assignment(run_dir, state="succeeded")
            return summary_path, labels_path
        if state["state"] in {"failed", "cancelled"}:
            _record_assignment(run_dir, state=state["state"])
            raise WorkerNodeFailed(f"worker job ended in state={state['state']}")
        if time.time() - last_renew >= 60:
            _request(f"{endpoint}/v1/jobs/{job_id}/lease/renew", token, method="POST", payload={
                "lease_token": lease_token, "generation": generation,
            }, ca_ref=ca_ref)
            last_renew = time.time()
        time.sleep(2)
    raise TimeoutError("worker job exceeded configured timeout")


def run_cluster(nodes, run_dir, snapshot, plan, worker_engine, parameters):
    errors = []
    for node in list(nodes)[:2]:
        endpoint, token = node[:2]
        ca_ref = node[2] if len(node) > 2 else None
        try:
            probe = handshake(endpoint, token, ca_ref=ca_ref)
            if str(probe.get("protocol", "")).split(".")[0] != "1" or probe.get("artifact_schema") != 1:
                raise RuntimeError("worker protocol or artifact schema is incompatible")
            capabilities = probe.get("capabilities", {})
            expected_hash = str(getattr(plan, "workload_hash", "") or "")
            actual_hash = str(
                probe.get("workload_config_hashes", {}).get("face_cluster", "")
            )
            if expected_hash and actual_hash != expected_hash:
                raise RuntimeError("worker face_cluster semantic hash does not match fixed pool")
            if worker_engine == "faiss_gpu":
                smoke = capabilities.get("faiss_gpu_smoke_by_id", {})
                if any(smoke.get(str(gpu_id)) is not True for gpu_id in plan.gpu_ids):
                    raise RuntimeError("worker did not pass FAISS smoke on every configured GPU")
            elif not capabilities.get("faiss_cpu_smoke"):
                raise RuntimeError("worker did not pass FAISS CPU smoke")
            required = int(snapshot["count"]) * int(snapshot["dimension"]) * 4 + 2 * 1024**3
            if int(capabilities.get("disk_free", 0)) < required:
                raise RuntimeError("worker has insufficient staging disk")
            if int(probe.get("running_jobs", 0)) >= int(probe.get("max_concurrent", 1)):
                raise RuntimeError("worker is at concurrency capacity")
            return _run_cluster_node(
                endpoint, token, run_dir, snapshot, plan, worker_engine, parameters, ca_ref=ca_ref
            )
        except WorkerExecutionUncertain:
            raise
        except Exception as exc:
            errors.append(f"{endpoint}: {type(exc).__name__}: {exc}")
    raise RuntimeError("worker fleet failed after two-node ceiling: " + " | ".join(errors))
