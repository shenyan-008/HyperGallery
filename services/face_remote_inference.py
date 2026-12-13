# PURPOSE: Authenticated multi-node NVIDIA face-inference client and InsightFace-compatible proxy.
# WHEN: AISMART_FACE_PROCESS_TRANSPORT explicitly selects worker-api.
# MAINTAIN: Keep source paths local, validate model configuration, and cap retries at two.
# DO NOT: Persist media bytes, send database paths, log tokens, or silently fall back to local inference.
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace


class RemoteFaceError(RuntimeError):
    pass


_thread_state = threading.local()
_gpu_lock = threading.Lock()
_gpu_cursor = 0
_preflight_lock = threading.Lock()
_preflight_single_flight_lock = threading.Lock()
_preflight_cache = None
_PREFLIGHT_TTL_SECONDS = 30.0


def enabled() -> bool:
    return os.environ.get("AISMART_FACE_PROCESS_TRANSPORT", "local").strip().lower() == "worker-api"


def _token() -> str:
    direct = os.environ.get("AISMART_FACE_PROCESS_WORKER_TOKEN", "").strip()
    token_file = os.environ.get("AISMART_FACE_PROCESS_WORKER_TOKEN_FILE", "").strip()
    if direct and token_file:
        raise RemoteFaceError("configure either a face worker token or token file, not both")
    if token_file:
        path = Path(token_file)
        if not path.is_file():
            raise RemoteFaceError("face worker token file does not exist")
        direct = path.read_text(encoding="utf-8").strip()
    if not direct:
        raise RemoteFaceError("face worker token is not configured")
    return direct


def _endpoints() -> list[str]:
    from services.face_worker_client import validate_endpoint

    single = os.environ.get("AISMART_FACE_PROCESS_WORKER_URL", "").strip()
    multiple = os.environ.get("AISMART_FACE_PROCESS_WORKER_URLS", "").strip()
    if single and multiple:
        raise RemoteFaceError("configure either face worker URL or URLs, not both")
    values = [single] if single else [
        value.strip() for value in multiple.split(",") if value.strip()
    ]
    if len(values) != len(set(values)):
        raise RemoteFaceError("face worker URL list contains duplicate endpoints")
    if not values:
        raise RemoteFaceError("face worker URL is not configured")
    if len(values) > 64:
        raise RemoteFaceError("configure at most 64 face worker URLs")
    return [validate_endpoint(value) for value in values]


def _endpoint() -> str:
    return _endpoints()[0]


def _direct_endpoint() -> str:
    values = _direct_endpoints()
    return values[0] if values else ""


def _direct_endpoints() -> list[str]:
    if not (
        os.environ.get("AISMART_FACE_PROCESS_WORKER_URL", "").strip()
        or os.environ.get("AISMART_FACE_PROCESS_WORKER_URLS", "").strip()
    ):
        return []
    return _endpoints()


def _config_payload() -> dict:
    import config

    return {
        "model_name": str(config.FACE_MODEL_NAME),
        "det_size": [int(config.FACE_DET_SIZE[0]), int(config.FACE_DET_SIZE[1])],
        "det_thresh": float(config.FACE_DET_THRESH),
        "crop_size": int(config.FACE_CROP_SIZE),
        "transport_codec": "jpeg-q95-bgr-v1",
        "execution_provider": "CUDAExecutionProvider",
    }


def _config_hash(payload=None) -> str:
    value = payload or _config_payload()
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_request(url, token, timeout=30, ca_ref=None):
    from services.face_worker_client import tls_context

    request = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {token}"}, method="GET"
    )
    with urllib.request.urlopen(request, timeout=timeout, context=tls_context(ca_ref)) as response:
        return json.loads(response.read())


def _single_flight_preflight(function):
    def wrapped():
        with _preflight_single_flight_lock:
            return function()
    return wrapped


@_single_flight_preflight
def preflight() -> dict:
    global _preflight_cache
    endpoints = _direct_endpoints()
    cache_key = ",".join(endpoints) or "worker-registry"
    expected_hash = _config_hash()
    with _preflight_lock:
        cached = _preflight_cache
        if (
            cached and cached.get("cache_key") == cache_key
            and cached.get("controller_config_hash") == expected_hash
            and time.monotonic() - float(cached.get("checked_at", 0)) < _PREFLIGHT_TTL_SECONDS
        ):
            return dict(cached)
    if endpoints:
        token = _token()
        candidates = []
        direct_errors = []
        for endpoint in endpoints:
            try:
                candidates.append({
                    "endpoint": endpoint,
                    "token": token,
                    "ca_ref": None,
                    "handshake": _json_request(
                        endpoint + "/v1/handshake?workloads=face", token
                    ),
                })
            except Exception as exc:
                direct_errors.append(type(exc).__name__)
    else:
        import config
        from services.worker_registry import healthy_nodes

        candidates = healthy_nodes(
            config.DATABASE_DIR, "face-inference", workloads=("face",)
        )
    pools = {}
    errors = list(locals().get("direct_errors", ()))
    for candidate in candidates:
        result = candidate["handshake"]
        if str(result.get("protocol", "")).split(".")[0] != "1":
            errors.append("protocol")
            continue
        capability = result.get("capabilities", {}).get("face_inference", {})
        gpu_ids = [int(value) for value in capability.get("gpu_ids", [])]
        if not capability.get("available") or not gpu_ids:
            errors.append("runtime")
            continue
        if capability.get("config_hash") != expected_hash:
            errors.append("config")
            continue
        semantic_hash = str(
            capability.get("semantic_config_hash", capability.get("config_hash", ""))
        )
        if len(semantic_hash) != 64:
            errors.append("semantic_config")
            continue
        target = {
            "endpoint": candidate["endpoint"],
            "token": candidate["token"],
            "ca_ref": candidate.get("ca_ref"),
            "gpu_ids": gpu_ids,
            "load": int(candidate.get("load", 0)),
            "priority": int(candidate.get("priority", 100)),
        }
        pools.setdefault(semantic_hash, []).append(target)
    if not pools:
        raise RemoteFaceError(
            "no compatible CUDA face worker is ready: %s" % ",".join(errors or ["none"])
        )
    semantic_hash, targets = min(
        pools.items(),
        key=lambda item: (
            -len(item[1]),
            min((target["load"], target["priority"]) for target in item[1]),
            item[0],
        ),
    )
    targets.sort(key=lambda target: (target["load"], target["priority"], target["endpoint"]))
    value = {
        "cache_key": cache_key, "targets": targets,
        "endpoint": targets[0]["endpoint"], "gpu_ids": targets[0]["gpu_ids"],
        "config_hash": semantic_hash,
        "controller_config_hash": expected_hash,
        "workload_hashes": {"face": semantic_hash},
        "checked_at": time.monotonic(),
    }
    with _preflight_lock:
        _preflight_cache = dict(value)
    return value


def _routes(runtime) -> list[dict]:
    global _gpu_cursor
    targets = runtime.get("targets") or [{
        "endpoint": runtime["endpoint"],
        "token": runtime.get("token") or _token(),
        "gpu_ids": runtime["gpu_ids"],
    }]
    with _gpu_lock:
        cursor = _gpu_cursor
        _gpu_cursor += 1
    rotated = [targets[(cursor + offset) % len(targets)] for offset in range(len(targets))]
    ranked = sorted(
        enumerate(rotated),
        key=lambda item: (
            int(item[1].get("load", 0)), int(item[1].get("priority", 100)), item[0]
        ),
    )
    routes = []
    stride = max(1, len(targets))
    for _offset, target in ranked:
        gpu_ids = target["gpu_ids"]
        gpu_id = int(gpu_ids[(cursor // stride) % len(gpu_ids)])
        routes.append({
            "endpoint": target["endpoint"],
            "token": target.get("token") or _token(),
            "ca_ref": target.get("ca_ref"),
            "gpu_id": gpu_id,
        })
    return routes


def _post_image(endpoint, token, payload, gpu_id, config_hash, ca_ref=None):
    from services.face_worker_client import tls_context

    digest = hashlib.sha256(payload).hexdigest()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/octet-stream",
        "X-Content-Sha256": digest,
        "X-Face-Config-Sha256": config_hash,
        "X-Gpu-Id": str(gpu_id),
        "X-Idempotency-Key": hashlib.sha256((digest + config_hash).encode("ascii")).hexdigest(),
    }
    request = urllib.request.Request(
        endpoint + "/v2/face/infer", data=payload, headers=headers, method="POST"
    )
    with urllib.request.urlopen(request, timeout=180, context=tls_context(ca_ref)) as response:
        result = json.loads(response.read())
    if result.get("input_hash") != digest or result.get("config_hash") != config_hash:
        raise RemoteFaceError("face worker response integrity mismatch")
    return result


def _decode_faces(result, image):
    import numpy as np

    if result.get("execution_provider") != "CUDAExecutionProvider":
        raise RemoteFaceError("face worker did not prove CUDA execution")

    faces = []
    crops = {}
    for item in result.get("faces", []):
        bbox = [int(value) for value in item["bbox"]]
        if len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise RemoteFaceError("face worker returned an invalid bounding box")
        raw_embedding = base64.b64decode(item["embedding_b64"], validate=True)
        embedding = np.frombuffer(raw_embedding, dtype=np.float32).copy()
        if not 1 <= embedding.size <= 4096 or not np.isfinite(embedding).all():
            raise RemoteFaceError("face worker returned an invalid embedding")
        crop = base64.b64decode(item.get("crop_jpeg_b64", ""), validate=True)
        faces.append(SimpleNamespace(
            bbox=np.asarray(bbox, dtype=np.int32),
            det_score=float(item.get("det_score", 0.0)),
            normed_embedding=embedding,
            age=int(item.get("age", 0) or 0),
            gender=int(item["gender_code"]) if item.get("gender_code") is not None else None,
        ))
        crops[tuple(bbox)] = crop
    if int(result.get("face_count", -1)) != len(faces):
        raise RemoteFaceError("face worker face count mismatch")
    _thread_state.crops = {"image_id": id(image), "values": crops}
    return faces


def infer_source_bytes(source_data, image):
    """Infer one already-read source payload without sending its path or file identity."""
    runtime = preflight()
    last_error = None
    routes = _routes(runtime)
    attempted_endpoints = set()
    attempt_limit = min(2, len(routes))
    for attempt in range(1, attempt_limit + 1):
        try:
            from services.worker_fleet_scheduler import reserve_route

            with reserve_route(routes, attempted_endpoints) as route:
                attempted_endpoints.add(route["endpoint"])
                request_args = (
                    route["endpoint"], route["token"], bytes(source_data),
                    route["gpu_id"], runtime["config_hash"],
                )
                result = (
                    _post_image(*request_args, route["ca_ref"])
                    if route.get("ca_ref") else _post_image(*request_args)
                )
            if not result.get("success"):
                raise RemoteFaceError(
                    "face worker rejected inference: %s" % result.get("error_code", "unknown")
                )
            return _decode_faces(result, image)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if 400 <= exc.code < 500:
                raise RemoteFaceError(
                    "face worker returned HTTP %d: %s" % (exc.code, detail)
                ) from exc
            last_error = exc
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            last_error = exc
        if attempt == 2:
            break
    raise RemoteFaceError(
        f"face worker request failed after {attempt_limit} bounded attempt(s)"
    ) from last_error


def consume_crop(image, bbox):
    state = getattr(_thread_state, "crops", None)
    if not state or state.get("image_id") != id(image):
        return None
    return state.get("values", {}).pop(tuple(int(value) for value in bbox), None)


class RemoteFaceApp:
    """Small adapter that preserves the InsightFace ``app.get(image)`` contract."""

    def __init__(self):
        self._preflight = preflight()

    def _current_preflight(self):
        checked_at = self._preflight.get("checked_at") if isinstance(self._preflight, dict) else None
        if checked_at is not None and time.monotonic() - float(checked_at) >= _PREFLIGHT_TTL_SECONDS:
            self._preflight = preflight()
        return self._preflight

    def get(self, image):
        import cv2

        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RemoteFaceError("failed to encode the source image for remote inference")
        payload = encoded.tobytes()
        last_error = None
        runtime = self._current_preflight()
        routes = _routes(runtime)
        attempted_endpoints = set()
        attempt_limit = min(2, len(routes))
        for attempt in range(1, attempt_limit + 1):
            try:
                from services.worker_fleet_scheduler import reserve_route

                with reserve_route(routes, attempted_endpoints) as route:
                    attempted_endpoints.add(route["endpoint"])
                    request_args = (
                        route["endpoint"], route["token"], payload,
                        route["gpu_id"], runtime["config_hash"],
                    )
                    result = (
                        _post_image(*request_args, route["ca_ref"])
                        if route.get("ca_ref") else _post_image(*request_args)
                    )
                if not result.get("success"):
                    raise RemoteFaceError(
                        "face worker rejected inference: %s" % result.get("error_code", "unknown")
                    )
                return _decode_faces(result, image)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                if 400 <= exc.code < 500:
                    raise RemoteFaceError(
                        "face worker returned HTTP %d: %s" % (exc.code, detail)
                    ) from exc
                last_error = exc
            except (OSError, TimeoutError, urllib.error.URLError) as exc:
                last_error = exc
            if attempt == 2:
                break
        raise RemoteFaceError(
            f"face worker request failed after {attempt_limit} bounded attempt(s)"
        ) from last_error
