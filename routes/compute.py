# PURPOSE: Expose sanitized Controller pairing, compute execution policy, and compute-node control endpoints.
# WHEN: The local/NAS Gallery UI or galleryctl manages paired TLS or LAN compute Workers.
# MAINTAIN: Return no credentials, enforce private-LAN HTTP bounds, and keep existing mTLS contracts intact.
# DO NOT: Log pair codes, tokens, certificate keys, or bypass one-time pairing validation.
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException

import config
from services.compute_pairing import ComputeAuthority, PairingError
from services import remote_compute


compute_router = APIRouter(prefix="/api/compute", tags=["compute"])


def _authority():
    root = Path(os.environ.get("AISMART_COMPUTE_STATE_DIR", Path(config.DATABASE_DIR) / "compute"))
    release = os.environ.get("AISMART_GALLERY_RELEASE", "gallery@sha256:" + "0" * 64)
    return ComputeAuthority(
        root,
        release,
        worker_image_digest=os.environ.get("AISMART_GALLERY_WORKER_IMAGE_ID", ""),
        model_version=os.environ.get("AISMART_GALLERY_MODEL_VERSION", ""),
        registry_dir=Path(os.environ.get("AISMART_WORKER_REGISTRY_DIR", root.parent)),
    )


@compute_router.get("/policy")
def get_policy():
    """Return the active profile remote compute policy (never contains credentials)."""
    policy = remote_compute.get_compute_policy()
    return {
        **policy,
        "available_modes": list(remote_compute.VALID_MODES),
        "available_workloads": list(remote_compute.ALL_OFFLOAD_WORKLOADS),
    }


@compute_router.post("/policy")
def update_policy(payload: dict):
    """Persist profile remote compute execution policy (hot-effective, zero restart)."""
    if not isinstance(payload, dict):
        raise HTTPException(422, "policy payload must be an object")
    mode = payload.get("mode")
    if mode is not None and str(mode).strip().lower() not in remote_compute.VALID_MODES:
        raise HTTPException(422, f"invalid compute mode: {mode}")
    workloads = payload.get("workloads")
    if workloads is not None:
        if not isinstance(workloads, dict):
            raise HTTPException(422, "workloads must be an object")
        for key, value in workloads.items():
            if key not in remote_compute.ALL_OFFLOAD_WORKLOADS:
                raise HTTPException(422, f"unsupported compute workload: {key}")
            if str(value or "inherit").strip().lower() not in ("inherit", *remote_compute.VALID_MODES):
                raise HTTPException(422, f"invalid mode for workload {key}: {value}")
    for int_field, lo, hi in (
        ("remote_concurrency", 1, 64),
        ("remote_batch_size", 1, 128),
        ("remote_video_batch_size", 1, 32),
        ("avif_speed", 0, 10),
        ("worker_cpu_threads", 0, 128),
        ("request_timeout_sec", 10, 1800),
    ):
        if int_field in payload and payload[int_field] is not None:
            try:
                val = int(payload[int_field])
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, f"{int_field} must be an integer") from exc
            if val < lo or val > hi:
                raise HTTPException(422, f"{int_field} must be between {lo} and {hi}")
    workload_configs = payload.get("workload_configs")
    if workload_configs is not None:
        if not isinstance(workload_configs, dict):
            raise HTTPException(422, "workload_configs must be an object")
        for key, cfg in workload_configs.items():
            if key not in remote_compute.ALL_OFFLOAD_WORKLOADS:
                raise HTTPException(422, f"unsupported compute workload: {key}")
            if cfg is None:
                continue
            if not isinstance(cfg, dict):
                raise HTTPException(422, f"workload_configs[{key}] must be an object")
            if "device" in cfg and cfg["device"] is not None:
                try:
                    remote_compute.normalize_device_selector(cfg["device"])
                except ValueError as exc:
                    raise HTTPException(422, f"invalid device for {key}: {exc}") from exc
            if "node_id" in cfg and cfg["node_id"]:
                nid = str(cfg["node_id"]).strip()
                if not remote_compute._NODE_ID_RE.match(nid):
                    raise HTTPException(422, f"invalid node_id for {key}: {nid}")
            for sub_field, lo, hi in (("concurrency", 0, 64), ("batch_size", 0, 128)):
                if sub_field in cfg and cfg[sub_field] is not None and cfg[sub_field] != "":
                    try:
                        sub_val = int(cfg[sub_field])
                    except (TypeError, ValueError) as exc:
                        raise HTTPException(422, f"{key}.{sub_field} must be an integer") from exc
                    if sub_val < lo or sub_val > hi:
                        raise HTTPException(422, f"{key}.{sub_field} must be between {lo} and {hi}")
    node_configs = payload.get("node_configs")
    if node_configs is not None:
        if not isinstance(node_configs, dict):
            raise HTTPException(422, "node_configs must be an object")
        for nid, cfg in node_configs.items():
            clean_id = str(nid or "").strip()
            if not clean_id or not remote_compute._NODE_ID_RE.match(clean_id):
                raise HTTPException(422, f"invalid node_id in node_configs: {nid}")
            if cfg is None:
                continue
            if not isinstance(cfg, dict):
                raise HTTPException(422, f"node_configs[{clean_id}] must be an object")
            for sub_field, lo, hi in (("cpu_threads", 0, 128), ("max_concurrency", 0, 64)):
                if sub_field in cfg and cfg[sub_field] is not None and cfg[sub_field] != "":
                    try:
                        sub_val = int(cfg[sub_field])
                    except (TypeError, ValueError) as exc:
                        raise HTTPException(422, f"{clean_id}.{sub_field} must be an integer") from exc
                    if sub_val < lo or sub_val > hi:
                        raise HTTPException(422, f"{clean_id}.{sub_field} must be between {lo} and {hi}")
            if "gpu_ids" in cfg and cfg["gpu_ids"] is not None and cfg["gpu_ids"] != "auto":
                try:
                    remote_compute.parse_gpu_id_list(cfg["gpu_ids"])
                except (TypeError, ValueError) as exc:
                    raise HTTPException(422, f"invalid gpu_ids for {clean_id}: {exc}") from exc
    saved = remote_compute.save_compute_policy(payload)
    return {
        **saved,
        "available_modes": list(remote_compute.VALID_MODES),
        "available_workloads": list(remote_compute.ALL_OFFLOAD_WORKLOADS),
    }


@compute_router.post("/pairing")
def create_pairing(payload: dict):
    controller_url = os.environ.get("AISMART_CONTROLLER_URL", "").strip().rstrip("/")
    parsed = urlsplit(controller_url)
    if (
        parsed.scheme != "https" or not parsed.hostname or parsed.username
        or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
    ):
        raise HTTPException(503, "configured Controller URL is unavailable")
    requested = str(payload.get("controller_url", "")).strip().rstrip("/")
    if requested and requested != controller_url:
        raise HTTPException(422, "controller_url override is not allowed")
    try:
        return _authority().create_pairing(controller_url)
    except PairingError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(503, f"TLS compute pairing requires optional dependency: {exc.name}") from exc


@compute_router.post("/enroll")
def enroll(payload: dict):
    try:
        package = payload.get("pairing") or {}
        workers = payload.get("workers")
        if workers is None:
            workers = [{
                "node_id": payload.get("node_id", ""),
                "csr_pem": payload.get("csr_pem", ""),
                "endpoint": payload.get("endpoint", "https://worker.invalid"),
            }]
        enrolled = _authority().enroll_many(package, workers)
        return {"workers": enrolled} if "workers" in payload else enrolled[0]
    except PairingError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(503, f"TLS compute enrollment requires optional dependency: {exc.name}") from exc


@compute_router.post("/nodes/lan")
def register_lan_node(payload: dict):
    """Test handshake and register a LAN/HTTPS token-authenticated compute worker node."""
    if not isinstance(payload, dict):
        raise HTTPException(422, "node payload must be an object")
    node_id = str(payload.get("node_id") or "").strip()
    endpoint = str(payload.get("endpoint") or "").strip()
    access_key = str(payload.get("access_key") or "").strip()
    priority = payload.get("priority", 100)
    allow_lan_http = payload.get("allow_lan_http")
    try:
        priority_int = int(priority)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "priority must be an integer") from exc
    try:
        return remote_compute.add_or_update_lan_node(
            node_id,
            endpoint,
            access_key,
            priority=priority_int,
            allow_lan_http=(None if allow_lan_http is None else bool(allow_lan_http)),
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"Unable to connect to compute worker: {exc}") from exc


@compute_router.get("/nodes")
def list_nodes():
    authority_nodes = []
    try:
        authority_nodes = _authority().list_nodes()
    except PairingError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ModuleNotFoundError:
        authority_nodes = []

    enriched = remote_compute.list_enriched_nodes()
    by_id = {item["node_id"]: item for item in enriched}
    merged = []
    seen = set()
    for node in authority_nodes:
        nid = node.get("node_id")
        seen.add(nid)
        extra = by_id.get(nid)
        if extra:
            merged.append({**extra, **node, "summary": extra.get("summary")})
        else:
            summary = remote_compute.summarize_node_capabilities(node.get("capabilities"))
            merged.append({
                **node,
                "summary": summary,
                "worker_role": summary["worker_role"],
                "cpu_count": summary["cpu_count"],
                "gpu_labels": summary["gpu_labels"],
                "workloads": summary["workloads"],
            })
    for item in enriched:
        if item["node_id"] not in seen:
            merged.append(item)
    return merged


@compute_router.post("/nodes/{node_id}/probe")
def probe_node(node_id: str):
    """Actively test connectivity and refresh capability metadata for one compute node."""
    try:
        return remote_compute.probe_compute_node(node_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@compute_router.post("/nodes/{node_id}/enable")
def enable_node(node_id: str):
    # Check if this is a LAN token node first; mTLS nodes continue through ComputeAuthority.
    existing = next((n for n in remote_compute.list_enriched_nodes() if n["node_id"] == node_id), None)
    if existing and existing.get("auth_mode") != "mtls":
        try:
            return remote_compute.set_compute_node_enabled(node_id, True)
        except RuntimeError as exc:
            raise HTTPException(404, str(exc)) from exc
    try:
        return _authority().enable_node(node_id)
    except PairingError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(503, f"TLS compute node verification requires optional dependency: {exc.name}") from exc


@compute_router.post("/nodes/{node_id}/disable")
def disable_node(node_id: str):
    existing = next((n for n in remote_compute.list_enriched_nodes() if n["node_id"] == node_id), None)
    if existing and existing.get("auth_mode") != "mtls":
        try:
            return remote_compute.set_compute_node_enabled(node_id, False)
        except RuntimeError as exc:
            raise HTTPException(404, str(exc)) from exc
    try:
        _authority().disable_node(node_id)
        return {"node_id": node_id, "enabled": False}
    except PairingError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(503, f"TLS compute node management requires optional dependency: {exc.name}") from exc


@compute_router.delete("/nodes/{node_id}")
def delete_node(node_id: str):
    """Remove a compute node and clean up its managed local token file."""
    try:
        return remote_compute.remove_compute_node(node_id)
    except RuntimeError as exc:
        raise HTTPException(404, str(exc)) from exc
