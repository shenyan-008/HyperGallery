# PURPOSE: Persist worker node metadata and select healthy compatible compute nodes.
# WHEN: Register, inspect, or schedule worker-api clustering nodes.
# MAINTAIN: Store only secret references, never token values; cap the fleet at 64 nodes.
# DO NOT: Store credentials, media paths, or silently downgrade HTTPS requirements.
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path


MAX_WORKER_NODES = 64


def _database_path(database_dir):
    return Path(database_dir) / "worker_registry.db"


def _connect(database_dir):
    path = _database_path(database_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS worker_nodes ("
        "node_id TEXT PRIMARY KEY, endpoint TEXT NOT NULL UNIQUE, token_env TEXT NOT NULL, "
        "priority INTEGER NOT NULL DEFAULT 100, enabled INTEGER NOT NULL DEFAULT 1, "
        "last_seen REAL, capabilities_json TEXT, last_error TEXT, updated_at REAL NOT NULL)"
    )
    columns = {row[1] for row in connection.execute("PRAGMA table_info(worker_nodes)")}
    if "token_ref" not in columns:
        connection.execute("ALTER TABLE worker_nodes ADD COLUMN token_ref TEXT NOT NULL DEFAULT ''")
    if "ca_ref" not in columns:
        connection.execute("ALTER TABLE worker_nodes ADD COLUMN ca_ref TEXT NOT NULL DEFAULT ''")
    if "expected_release" not in columns:
        connection.execute("ALTER TABLE worker_nodes ADD COLUMN expected_release TEXT NOT NULL DEFAULT ''")
    if "expected_image_digest" not in columns:
        connection.execute("ALTER TABLE worker_nodes ADD COLUMN expected_image_digest TEXT NOT NULL DEFAULT ''")
    if "expected_model_version" not in columns:
        connection.execute("ALTER TABLE worker_nodes ADD COLUMN expected_model_version TEXT NOT NULL DEFAULT ''")
    if "expected_scopes_json" not in columns:
        connection.execute("ALTER TABLE worker_nodes ADD COLUMN expected_scopes_json TEXT NOT NULL DEFAULT '[]'")
    connection.commit()
    return connection


def _token(token_env):
    if str(token_env).startswith("file:"):
        path = Path(str(token_env)[5:]).expanduser()
        if not path.is_file():
            raise RuntimeError(f"worker token file is unavailable: {path}")
        value = path.read_text(encoding="utf-8").strip()
        if not value:
            raise RuntimeError(f"worker token file is empty: {path}")
        return value
    value = os.environ.get(token_env, "")
    if not value:
        raise RuntimeError(f"worker token environment variable is unset: {token_env}")
    return value


def register_node(database_dir, node_id, endpoint, token_env, priority=100, *, allow_lan_http: bool | None = None):
    from services.face_worker_client import handshake, validate_endpoint

    if allow_lan_http is None:
        endpoint = validate_endpoint(endpoint)
        capabilities = handshake(endpoint, _token(token_env))
    else:
        endpoint = validate_endpoint(endpoint, allow_lan_http=allow_lan_http)
        capabilities = handshake(endpoint, _token(token_env), allow_lan_http=allow_lan_http)
    now = time.time()
    connection = _connect(database_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT node_id FROM worker_nodes WHERE node_id=?", (node_id,)
        ).fetchone()
        endpoint_owner = connection.execute(
            "SELECT node_id FROM worker_nodes WHERE endpoint=?", (endpoint,)
        ).fetchone()
        if endpoint_owner and endpoint_owner[0] != node_id:
            raise RuntimeError("worker endpoint is already registered")
        if existing is None:
            count = connection.execute("SELECT COUNT(*) FROM worker_nodes").fetchone()[0]
            if int(count) >= MAX_WORKER_NODES:
                raise RuntimeError("worker registry is limited to 64 nodes")
        connection.execute(
            "INSERT INTO worker_nodes "
            "(node_id,endpoint,token_env,priority,enabled,last_seen,capabilities_json,last_error,updated_at) "
            "VALUES (?,?,?,?,1,?,?,NULL,?) "
            "ON CONFLICT(node_id) DO UPDATE SET endpoint=excluded.endpoint,token_env=excluded.token_env,"
            "priority=excluded.priority,enabled=1,last_seen=excluded.last_seen,"
            "capabilities_json=excluded.capabilities_json,last_error=NULL,updated_at=excluded.updated_at",
            (node_id, endpoint, token_env, int(priority), now, json.dumps(capabilities), now),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return {"node_id": node_id, "endpoint": endpoint, "priority": int(priority), "capabilities": capabilities}


def upsert_tls_node(database_dir, node_id, endpoint, token_ref, ca_ref, capabilities, load=0, priority=100, enabled=True):
    """Publish a Controller-verified TLS node for scheduling without storing its token."""
    from services.face_worker_client import validate_endpoint

    endpoint = validate_endpoint(endpoint)
    if not str(token_ref).startswith("file:") or not str(ca_ref):
        raise RuntimeError("TLS worker credential references are required")
    expected = {
        "release": str(capabilities.get("release", "")),
        "image_digest": str(capabilities.get("image_digest", "")),
        "model_version": str(capabilities.get("model_version", "")),
        "scopes": sorted({str(value) for value in capabilities.get("scopes", ())}),
    }
    if not all((expected["release"], expected["image_digest"], expected["model_version"], expected["scopes"])):
        raise RuntimeError("TLS worker expected identity is incomplete")
    now = time.time()
    connection = _connect(database_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        owner = connection.execute("SELECT node_id FROM worker_nodes WHERE endpoint=?", (endpoint,)).fetchone()
        if owner and owner[0] != node_id:
            raise RuntimeError("worker endpoint is already registered")
        count = connection.execute("SELECT COUNT(*) FROM worker_nodes").fetchone()[0]
        exists = connection.execute("SELECT 1 FROM worker_nodes WHERE node_id=?", (node_id,)).fetchone()
        if not exists and int(count) >= MAX_WORKER_NODES:
            raise RuntimeError("worker registry is limited to 64 nodes")
        connection.execute(
            "INSERT INTO worker_nodes(node_id,endpoint,token_env,token_ref,ca_ref,expected_release,expected_image_digest,expected_model_version,expected_scopes_json,priority,enabled,last_seen,capabilities_json,last_error,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?, ?,?,NULL,?) "
            "ON CONFLICT(node_id) DO UPDATE SET endpoint=excluded.endpoint,token_ref=excluded.token_ref,ca_ref=excluded.ca_ref,"
            "expected_release=excluded.expected_release,expected_image_digest=excluded.expected_image_digest,"
            "expected_model_version=excluded.expected_model_version,expected_scopes_json=excluded.expected_scopes_json,"
            "priority=excluded.priority,enabled=excluded.enabled,last_seen=excluded.last_seen,capabilities_json=excluded.capabilities_json,last_error=NULL,updated_at=excluded.updated_at",
            (node_id, endpoint, "", str(token_ref), str(ca_ref), expected["release"], expected["image_digest"], expected["model_version"], json.dumps(expected["scopes"]), int(priority), int(bool(enabled)), now, json.dumps(capabilities, sort_keys=True), now),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return {"node_id": node_id, "endpoint": endpoint, "load": int(load), "capabilities": capabilities}


def disable_tls_node(database_dir, node_id):
    connection = _connect(database_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.execute("UPDATE worker_nodes SET enabled=0,updated_at=? WHERE node_id=?", (time.time(), node_id))
        if cursor.rowcount != 1:
            raise RuntimeError("worker node does not exist")
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def enable_tls_node(database_dir, node_id):
    connection = _connect(database_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.execute("UPDATE worker_nodes SET enabled=1,last_error=NULL,updated_at=? WHERE node_id=? AND token_ref<>'' AND ca_ref<>''", (time.time(), node_id))
        if cursor.rowcount != 1:
            raise RuntimeError("TLS worker node cannot be enabled")
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def list_nodes(database_dir):
    connection = _connect(database_dir)
    try:
        rows = connection.execute(
            "SELECT node_id,endpoint,token_env,priority,enabled,last_seen,capabilities_json,last_error,token_ref,ca_ref "
            "FROM worker_nodes ORDER BY priority,node_id"
        ).fetchall()
    finally:
        connection.close()
    return [{
        "node_id": row[0], "endpoint": row[1], "token_env": row[2], "priority": row[3],
        "enabled": bool(row[4]), "last_seen": row[5],
        "capabilities": json.loads(row[6]) if row[6] else None, "last_error": row[7],
        "auth_mode": "mtls" if (row[8] and row[9]) else "token",
    } for row in rows]


def list_node_records(database_dir, *, enabled_only: bool = False):
    """Return internal node rows including credential file/env references (never raw token values)."""
    connection = _connect(database_dir)
    try:
        sql = (
            "SELECT node_id,endpoint,token_env,token_ref,ca_ref,priority,enabled,last_seen,capabilities_json,last_error "
            "FROM worker_nodes "
            + ("WHERE enabled=1 " if enabled_only else "")
            + "ORDER BY priority,node_id"
        )
        rows = connection.execute(sql).fetchall()
    finally:
        connection.close()
    return [{
        "node_id": row[0], "endpoint": row[1], "token_env": row[2], "token_ref": row[3],
        "ca_ref": row[4], "priority": int(row[5]), "enabled": bool(row[6]),
        "last_seen": row[7], "capabilities": json.loads(row[8]) if row[8] else None,
        "last_error": row[9],
    } for row in rows]


def upsert_lan_node(
    database_dir,
    node_id,
    endpoint,
    token_file_ref,
    capabilities,
    *,
    priority=100,
    enabled=True,
    allow_lan_http: bool | None = None,
):
    """Register or update a token-authenticated LAN/HTTPS worker node using a file: token reference."""
    from services.face_worker_client import validate_endpoint

    endpoint = validate_endpoint(endpoint, allow_lan_http=allow_lan_http)
    if not str(token_file_ref).startswith("file:"):
        raise RuntimeError("managed LAN worker requires a file: token reference")
    now = time.time()
    connection = _connect(database_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        owner = connection.execute("SELECT node_id FROM worker_nodes WHERE endpoint=?", (endpoint,)).fetchone()
        if owner and owner[0] != node_id:
            raise RuntimeError("worker endpoint is already registered")
        exists = connection.execute("SELECT 1 FROM worker_nodes WHERE node_id=?", (node_id,)).fetchone()
        count = connection.execute("SELECT COUNT(*) FROM worker_nodes").fetchone()[0]
        if not exists and int(count) >= MAX_WORKER_NODES:
            raise RuntimeError("worker registry is limited to 64 nodes")
        connection.execute(
            "INSERT INTO worker_nodes "
            "(node_id,endpoint,token_env,token_ref,ca_ref,priority,enabled,last_seen,capabilities_json,last_error,updated_at) "
            "VALUES (?,?,?,'','',?,?,?,?,NULL,?) "
            "ON CONFLICT(node_id) DO UPDATE SET endpoint=excluded.endpoint,token_env=excluded.token_env,"
            "token_ref='',ca_ref='',priority=excluded.priority,enabled=excluded.enabled,"
            "last_seen=excluded.last_seen,capabilities_json=excluded.capabilities_json,"
            "last_error=NULL,updated_at=excluded.updated_at",
            (node_id, endpoint, str(token_file_ref), int(priority), int(bool(enabled)),
             now, json.dumps(capabilities, sort_keys=True), now),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return {"node_id": node_id, "endpoint": endpoint, "priority": int(priority), "enabled": bool(enabled), "capabilities": capabilities}


def set_node_enabled(database_dir, node_id, enabled: bool):
    connection = _connect(database_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.execute(
            "UPDATE worker_nodes SET enabled=?,last_error=CASE WHEN ? THEN NULL ELSE last_error END,updated_at=? WHERE node_id=?",
            (int(bool(enabled)), int(bool(enabled)), time.time(), node_id),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("worker node does not exist")
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def remove_node(database_dir, node_id):
    connection = _connect(database_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT node_id,token_env,token_ref FROM worker_nodes WHERE node_id=?", (node_id,)
        ).fetchone()
        if not row:
            raise RuntimeError("worker node does not exist")
        connection.execute("DELETE FROM worker_nodes WHERE node_id=?", (node_id,))
        connection.commit()
        return {"node_id": row[0], "token_env": row[1], "token_ref": row[2]}
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def update_node_probe(database_dir, node_id, *, capabilities=None, error=None):
    now = time.time()
    connection = _connect(database_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        if capabilities is not None and not error:
            connection.execute(
                "UPDATE worker_nodes SET last_seen=?,capabilities_json=?,last_error=NULL,updated_at=? WHERE node_id=?",
                (now, json.dumps(capabilities, sort_keys=True), now, node_id),
            )
        else:
            connection.execute(
                "UPDATE worker_nodes SET last_error=?,updated_at=? WHERE node_id=?",
                (str(error or "probe_failed")[:240], now, node_id),
            )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _contract_error():
    return RuntimeError("worker contract mismatch")


def _expected_scope(scope):
    return "faiss" if scope == "cluster" else scope


def _scope_gpu_ids(capabilities, scope):
    if scope == "face":
        face = capabilities.get("face_inference", {})
        return face.get("gpu_ids", ()) if face.get("available") else ()
    if scope in {"wd", "ram", "search", "scene"}:
        media = capabilities.get("gpu_workloads", {})
        workload = media.get("workloads", {}).get(scope, {})
        return workload.get("gpu_ids", ()) if media.get("available") else ()
    if scope == "faiss":
        ids = capabilities.get("faiss_gpu_ids", ())
        if ids:
            return ids
        return [key for key, value in capabilities.get("faiss_gpu_smoke_by_id", {}).items() if value is True]
    return ()


def _validate_tls_handshake(node_id, response, expected, workloads):
    if not isinstance(response, dict):
        raise _contract_error()
    requested = tuple(dict.fromkeys(_expected_scope(scope) for scope in (workloads or expected["scopes"])))
    if not requested or not set(requested).issubset(set(expected["scopes"])):
        raise _contract_error()
    if str(response.get("protocol", "")).split(".")[0] != "1":
        raise _contract_error()
    if response.get("ready") is not True or response.get("worker_role") != "gpu-only":
        raise _contract_error()
    if response.get("worker_id") != node_id:
        raise _contract_error()
    if response.get("release") != expected["release"]:
        raise _contract_error()
    if response.get("image_digest") != expected["image_digest"]:
        raise _contract_error()
    if response.get("model_version") != expected["model_version"]:
        raise _contract_error()
    capabilities = response.get("capabilities")
    if not isinstance(capabilities, dict) or any(not _scope_gpu_ids(capabilities, scope) for scope in requested):
        raise _contract_error()
    return capabilities


def _validate_cli_handshake(response):
    if not isinstance(response, dict):
        raise _contract_error()
    if str(response.get("protocol", "")).split(".")[0] != "1":
        raise _contract_error()
    capabilities = response.get("capabilities")
    if not isinstance(capabilities, dict):
        raise _contract_error()
    return capabilities


def healthy_nodes(database_dir, backend, limit=None, workloads=None, *, allow_lan_http: bool | None = None):
    from services.face_worker_client import handshake

    connection = _connect(database_dir)
    try:
        rows = connection.execute(
            "SELECT node_id,endpoint,token_env,token_ref,ca_ref,priority,expected_release,expected_image_digest,expected_model_version,expected_scopes_json FROM worker_nodes "
            "WHERE enabled=1 AND ((token_ref<>'' AND ca_ref<>'') OR token_env<>'') ORDER BY priority,node_id"
        ).fetchall()
    finally:
        connection.close()

    candidates = []
    success_updates = []
    error_updates = []
    for node_id, endpoint, token_env, token_ref, ca_ref, priority, release, image_digest, model_version, scopes_json in rows:
        try:
            is_tls = bool(token_ref and ca_ref)
            if bool(token_ref) != bool(ca_ref):
                raise _contract_error()
            token = _token(token_ref if is_tls else token_env)
            if is_tls:
                response = handshake(endpoint, token, workloads, ca_ref=ca_ref)
            elif allow_lan_http is None:
                response = handshake(endpoint, token, workloads)
            else:
                response = handshake(endpoint, token, workloads, allow_lan_http=allow_lan_http)
            if is_tls:
                expected = {
                    "release": release, "image_digest": image_digest,
                    "model_version": model_version, "scopes": json.loads(scopes_json),
                }
                caps = _validate_tls_handshake(node_id, response, expected, workloads)
            else:
                caps = _validate_cli_handshake(response)
            if backend == "face-inference":
                required = "face_inference"
                face = caps.get("face_inference", {})
                supported = bool(face.get("available") and face.get("gpu_ids"))
            elif backend == "all-gpu-inference":
                required = "gpu_workloads"
                media = caps.get("gpu_workloads", {})
                face = caps.get("face_inference", {})
                faiss_ids = {
                    int(key) for key, value in caps.get("faiss_gpu_smoke_by_id", {}).items()
                    if value is True
                }
                scoped_media = bool(workloads) and all(
                    name in {"search", "video_search", "wd", "ram", "scene"}
                    for name in workloads
                )
                supported = bool(media.get("available") and media.get("gpu_ids"))
                if not scoped_media:
                    supported = bool(
                        supported and face.get("available")
                        and faiss_ids.intersection(media.get("gpu_ids", []))
                    )
            else:
                required = "faiss_gpu_smoke" if backend == "faiss-gpu" else "faiss_cpu_smoke"
                supported = bool(caps.get(required)) or (
                    backend == "faiss-gpu" and bool(_scope_gpu_ids(caps, "faiss"))
                )
            if not supported:
                raise RuntimeError(f"node did not pass {required}")
            now = time.time()
            success_updates.append((now, json.dumps(response), now, node_id))
            candidates.append({
                "node_id": node_id, "endpoint": endpoint, "token": token,
                "priority": priority, "handshake": response,
                "load": int(response.get("running_jobs", 0)), "ca_ref": ca_ref or None,
            })
        except Exception as exc:
            error_updates.append((
                "worker_contract_mismatch" if str(exc) == "worker contract mismatch" else "worker_handshake_failed",
                time.time(),
                node_id,
            ))

    if success_updates or error_updates:
        connection = _connect(database_dir)
        try:
            connection.execute("BEGIN IMMEDIATE")
            if success_updates:
                connection.executemany(
                    "UPDATE worker_nodes SET last_seen=?,capabilities_json=?,last_error=NULL,updated_at=? "
                    "WHERE node_id=?",
                    success_updates,
                )
            if error_updates:
                connection.executemany(
                    "UPDATE worker_nodes SET last_error=?,updated_at=? WHERE node_id=?",
                    error_updates,
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    if not candidates:
        raise RuntimeError(f"no healthy worker node supports {backend}")
    candidates.sort(key=lambda item: (item["load"], item["priority"], item["node_id"]))
    fleet_limit = MAX_WORKER_NODES if limit is None else min(MAX_WORKER_NODES, int(limit))
    return candidates[:max(0, fleet_limit)]
