# PURPOSE: Send bounded in-memory image or frame batches to authenticated all-GPU Workers.
# WHEN: AISMART_GPU_PROCESS_TRANSPORT explicitly selects worker-api.
# MAINTAIN: Require every GPU workload, validate integrity, and cap network attempts at two.
# DO NOT: Send source paths, database metadata, credentials in payloads, or persist media.
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request


ALL_WORKLOADS = (
    "face", "face_cluster", "search", "video_search", "wd", "ram", "scene"
)
IMAGE_WORKLOADS = ("face", "search", "wd", "ram", "scene")
MODEL_WORKLOADS = ("search", "video_search", "wd", "ram", "scene")
TAG_OUTPUT_SCHEMA = "full-threshold-v1"
WORKER_TIMING_SCHEMA = "worker_timing.v1"
_WORKER_TIMING_KEYS = {
    "semaphore_wait", "decode", "preprocess", "gpu_lock_wait",
    "gpu", "format", "total",
}


class RemoteGpuError(RuntimeError):
    pass


class RemoteTelemetryError(RuntimeError):
    pass


def _validated_timings(values, *, require_complete=False) -> dict[str, float]:
    if not isinstance(values, dict):
        if require_complete:
            raise RemoteTelemetryError("worker timing schema is incomplete")
        return {}
    result = {}
    for name in _WORKER_TIMING_KEYS:
        value = values.get(name)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) >= 0.0
        ):
            result[name] = float(value)
    if require_complete and set(result) != _WORKER_TIMING_KEYS:
        raise RemoteTelemetryError("worker timing schema is incomplete")
    return result


def _report_telemetry_error(sink, reason, exc, *, strict=False):
    if sink is None:
        if strict:
            raise RemoteTelemetryError(
                "strict telemetry requires a telemetry error sink"
            ) from exc
        return
    try:
        event = {
            "reason": str(reason),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if strict:
            event["event"] = "scene_telemetry_delivery_failed"
        sink(event)
    except Exception as sink_exc:
        if strict:
            raise RemoteTelemetryError(
                "telemetry error sink failed"
            ) from sink_exc


def _emit_telemetry(sink, values, *, error_sink, reason, strict=False):
    if sink is None:
        return
    try:
        sink(values)
    except Exception as exc:
        _report_telemetry_error(error_sink, reason, exc, strict=strict)


_preflight_lock = threading.RLock()
_preflight_cache = None
_PREFLIGHT_TTL_SECONDS = 30.0
_route_lock = threading.Lock()
_route_cursor = 0


def enabled() -> bool:
    return os.environ.get("AISMART_GPU_PROCESS_TRANSPORT", "local").strip().lower() == "worker-api"


def _endpoints() -> list[str]:
    from services.face_worker_client import validate_endpoint

    single = os.environ.get("AISMART_GPU_PROCESS_WORKER_URL", "").strip()
    multiple = os.environ.get("AISMART_GPU_PROCESS_WORKER_URLS", "").strip()
    if single and multiple:
        raise RemoteGpuError("configure either one GPU worker URL or a GPU worker URL list")
    if multiple:
        values = [value.strip() for value in multiple.split(",")]
        if any(not value for value in values):
            raise RemoteGpuError("GPU worker URL list contains an empty endpoint")
    else:
        values = [single] if single else []
    if len(values) > 64:
        raise RemoteGpuError("GPU worker URL list is limited to 64 endpoints")
    endpoints = [validate_endpoint(value) for value in values]
    if len(set(endpoints)) != len(endpoints):
        raise RemoteGpuError("GPU worker URL list contains duplicate endpoints")
    return endpoints


def _token() -> str:
    direct = os.environ.get("AISMART_GPU_PROCESS_WORKER_TOKEN", "").strip()
    token_file = os.environ.get("AISMART_GPU_PROCESS_WORKER_TOKEN_FILE", "").strip()
    if direct and token_file:
        raise RemoteGpuError("configure either a GPU worker token or token file, not both")
    if token_file:
        path = Path(token_file)
        if not path.is_file():
            raise RemoteGpuError("GPU worker token file does not exist")
        direct = path.read_text(encoding="utf-8").strip()
    if not direct:
        raise RemoteGpuError("GPU worker token is not configured")
    return direct


def _json_get(url: str, token: str, timeout=60, ca_ref=None) -> dict:
    from services.face_worker_client import tls_context

    request = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {token}"}, method="GET"
    )
    with urllib.request.urlopen(request, timeout=timeout, context=tls_context(ca_ref)) as response:
        return json.loads(response.read())


def _validate_search_precision(media: dict) -> None:
    import config

    overrides = media.get("runtime_overrides") or {}
    if not isinstance(overrides, dict):
        raise RemoteGpuError("GPU worker runtime overrides are invalid")
    worker_precision = str(overrides.get("search_precision", "fp32")).lower()
    controller_precision = str(
        getattr(config, "REMOTE_SEARCH_PRECISION", "fp32")
    ).lower()
    if worker_precision not in {"fp16", "fp32"}:
        raise RemoteGpuError("GPU worker search precision is invalid")
    if controller_precision not in {"fp16", "fp32"}:
        raise RemoteGpuError("Controller search precision is invalid")
    if worker_precision != controller_precision:
        raise RemoteGpuError("GPU worker search precision does not match Controller")


def _validate_handshake(response: dict, workloads=None) -> tuple[list[int], str]:
    requested = tuple(dict.fromkeys(workloads or ALL_WORKLOADS))
    if str(response.get("protocol", "")).split(".")[0] != "1":
        raise RemoteGpuError("GPU worker protocol is incompatible")
    capabilities = response.get("capabilities", {})
    media = capabilities.get("gpu_workloads", {})
    face = capabilities.get("face_inference", {})
    faiss_ids = {
        int(key) for key, value in capabilities.get("faiss_gpu_smoke_by_id", {}).items()
        if value is True
    }
    media_ids = {int(value) for value in media.get("gpu_ids", [])}
    usable = media_ids
    if workloads is None:
        face_ids = {int(value) for value in face.get("gpu_ids", [])}
        usable = faiss_ids & face_ids & media_ids
    if not media.get("available") or not usable:
        raise RemoteGpuError("GPU worker did not pass requested workload capabilities")
    workloads = media.get("workloads", {})
    for name in (name for name in requested if name in MODEL_WORKLOADS):
        if any(gpu_id not in workloads.get(name, {}).get("gpu_ids", []) for gpu_id in usable):
            raise RemoteGpuError(f"GPU worker workload is incomplete: {name}")
    if {"wd", "ram"} & set(requested):
        if media.get("tag_output_schema") != TAG_OUTPUT_SCHEMA:
            raise RemoteGpuError("GPU worker tag output schema is incompatible")
    if {"search", "video_search"} & set(requested):
        _validate_search_precision(media)
    config_hash = str(media.get("config_hash", ""))
    if len(config_hash) != 64:
        raise RemoteGpuError("GPU worker media configuration hash is invalid")
    expected = os.environ.get("AISMART_GPU_PROCESS_CONFIG_SHA256", "").strip().lower()
    if expected and expected != config_hash:
        raise RemoteGpuError("GPU worker media configuration does not match the pinned hash")
    return sorted(usable), config_hash


def _workload_hashes(response: dict, requested) -> dict[str, str]:
    media = response.get("capabilities", {}).get("gpu_workloads", {})
    fallback = str(media.get("config_hash", ""))
    advertised = response.get("workload_config_hashes", {})
    values = {}
    for name in requested:
        if name in advertised:
            digest = str(advertised[name])
        elif name in MODEL_WORKLOADS:
            digest = str(
                media.get("workloads", {}).get(name, {}).get(
                    "semantic_config_hash", fallback
                )
            )
        elif name == "face":
            face = response.get("capabilities", {}).get("face_inference", {})
            digest = str(
                face.get("semantic_config_hash", face.get("config_hash", fallback))
            )
        elif name == "face_cluster":
            digest = str(
                response.get("capabilities", {}).get("face_cluster", {}).get(
                    "semantic_config_hash", fallback
                )
            )
        else:
            continue
        if len(digest) != 64:
            raise RemoteGpuError(f"GPU worker semantic configuration hash is invalid: {name}")
        values[name] = digest
    return values


def _pool_config_hash(response, workload_hashes: dict[str, str], legacy_hash: str) -> str:
    media_workloads = (
        response.get("capabilities", {}).get("gpu_workloads", {}).get("workloads", {})
    )
    advertised = response.get("workload_config_hashes", {})
    media_has_semantic_hashes = bool(workload_hashes) and all(
        advertised.get(name) or media_workloads.get(name, {}).get("semantic_config_hash")
        for name in workload_hashes
    )
    if not media_has_semantic_hashes:
        return legacy_hash
    from services.workload_semantics import combine_workload_hashes

    return combine_workload_hashes(workload_hashes)


def _request_capacity(response: dict, requested) -> int:
    requested_set = set(requested)
    if (
        not requested
        or (
            not requested_set.issubset({"wd", "ram"})
            and requested_set != {"scene"}
        )
    ):
        return 1
    value = (
        response.get("capabilities", {})
        .get("gpu_workloads", {})
        .get("request_capacity", 1)
    )
    maximum = 3 if requested_set == {"scene"} else 2
    return value if type(value) is int and 1 <= value <= maximum else 1


def preflight(workloads=None) -> dict:
    with _preflight_lock:
        return _preflight_locked(workloads)


def _preflight_locked(workloads=None) -> dict:
    global _preflight_cache
    endpoints = _endpoints()
    requested = tuple(dict.fromkeys(workloads or ALL_WORKLOADS))
    scoped_models = workloads is not None and set(requested).issubset(set(MODEL_WORKLOADS))
    cache_key = (tuple(endpoints) or "worker-registry", requested)
    with _preflight_lock:
        cached = _preflight_cache
        if (
            cached
            and cached.get("cache_key") == cache_key
            and time.monotonic() - float(cached.get("checked_at", 0)) < _PREFLIGHT_TTL_SECONDS
        ):
            return dict(cached)
    if endpoints:
        token = _token()
        suffix = "?workloads=" + ",".join(requested) if scoped_models else ""
        candidates = []
        direct_errors = []
        for endpoint in endpoints:
            try:
                candidates.append({
                    "endpoint": endpoint,
                    "token": token,
                    "ca_ref": None,
                    "handshake": _json_get(endpoint + "/v1/handshake" + suffix, token),
                })
            except Exception as exc:
                direct_errors.append(type(exc).__name__)
    else:
        import config
        from services.worker_registry import healthy_nodes

        candidates = healthy_nodes(
            config.DATABASE_DIR, "all-gpu-inference", workloads=requested
        )
    pools = {}
    errors = list(locals().get("direct_errors", ()))
    for candidate in candidates:
        try:
            gpu_ids, candidate_hash = _validate_handshake(
                candidate["handshake"], requested if scoped_models else None
            )
            semantic_hashes = _workload_hashes(candidate["handshake"], requested)
            pool_key = tuple(sorted(semantic_hashes.items()))
            target = {
                "endpoint": candidate["endpoint"],
                "token": candidate["token"],
                "ca_ref": candidate.get("ca_ref"),
                "gpu_ids": gpu_ids,
                "load": int(candidate.get("load", 0)),
                "priority": int(candidate.get("priority", 100)),
                "config_hash": _pool_config_hash(
                    candidate["handshake"], semantic_hashes, candidate_hash
                ),
                "request_capacity": _request_capacity(
                    candidate["handshake"], requested
                ),
                "worker_identity": {
                    key: str(candidate["handshake"].get(key, ""))
                    for key in (
                        "worker_id",
                        "release",
                        "image_digest",
                        "model_version",
                    )
                },
            }
            pools.setdefault(pool_key, []).append(target)
        except Exception as exc:
            errors.append(type(exc).__name__)
    if not pools:
        raise RemoteGpuError(
            "no compatible all-GPU worker is ready: " + ",".join(errors or ["none"])
        )
    pool_key, targets = min(
        pools.items(),
        key=lambda item: (
            -len(item[1]),
            min((target["load"], target["priority"]) for target in item[1]),
            item[0],
        ),
    )
    config_hashes = {target["config_hash"] for target in targets}
    if len(config_hashes) != 1:
        raise RemoteGpuError("GPU workers expose different request integrity configurations")
    config_hash = config_hashes.pop()
    targets.sort(key=lambda target: (target["load"], target["priority"], target["endpoint"]))
    value = {
        "cache_key": cache_key,
        "targets": targets,
        "config_hash": config_hash,
        "workload_hashes": dict(pool_key),
        "checked_at": time.monotonic(),
    }
    with _preflight_lock:
        _preflight_cache = dict(value)
    return value


def _preflight_snapshot(workloads=None) -> dict:
    endpoints = _endpoints()
    requested = tuple(dict.fromkeys(workloads or ALL_WORKLOADS))
    cache_key = (tuple(endpoints) or "worker-registry", requested)
    with _preflight_lock:
        cached = _preflight_cache
        if (
            cached
            and cached.get("cache_key") == cache_key
            and time.monotonic() - float(cached.get("checked_at", 0)) < _PREFLIGHT_TTL_SECONDS
        ):
            return dict(cached)
    return preflight(workloads)


def _routes(runtime: dict) -> list[dict]:
    global _route_cursor
    targets = runtime["targets"]
    with _route_lock:
        cursor = _route_cursor
        _route_cursor += 1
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
            "token": target["token"],
            "ca_ref": target.get("ca_ref"),
            "gpu_id": gpu_id,
            "request_capacity": int(target.get("request_capacity", 1)),
        })
    return routes


def input_hash(workloads: list[str], payloads: list[bytes]) -> str:
    digest = hashlib.sha256()
    for workload in workloads:
        encoded = workload.encode("ascii")
        digest.update(len(encoded).to_bytes(2, "big"))
        digest.update(encoded)
    for payload in payloads:
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _post(
    route, runtime, kind, workloads, payloads, timing_sink=None, *,
    require_complete_timings=False, telemetry_error_sink=None,
):
    from services.face_worker_client import tls_context

    digest = input_hash(workloads, payloads)
    config_hash = runtime["config_hash"]
    body_values = {
        "kind": kind,
        "workloads": workloads,
        "items": [
            {
                "content_type": "image/jpeg",
                "content_b64": base64.b64encode(payload).decode("ascii"),
            }
            for payload in payloads
        ],
        "gpu_id": route["gpu_id"],
    }
    if require_complete_timings:
        body_values["require_complete_timings"] = True
    body = json.dumps(body_values, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        route["endpoint"] + "/v2/media/infer",
        data=body,
        headers={
            "Authorization": f"Bearer {route['token']}",
            "Content-Type": "application/json",
            "X-Content-Sha256": digest,
            "X-Media-Config-Sha256": config_hash,
            "X-Idempotency-Key": hashlib.sha256(
                (digest + config_hash).encode("ascii")
            ).hexdigest(),
        },
        method="POST",
    )
    http_started = time.perf_counter()
    with urllib.request.urlopen(
        request, timeout=600, context=tls_context(route.get("ca_ref"))
    ) as response:
        result = json.loads(response.read())
    http_ms = (time.perf_counter() - http_started) * 1000.0
    if (
        result.get("input_hash") != digest
        or result.get("config_hash") != config_hash
        or result.get("execution_provider") != "CUDAExecutionProvider"
        or int(result.get("gpu_id", -1)) != route["gpu_id"]
        or len(result.get("items", [])) != len(payloads)
    ):
        raise RemoteGpuError("GPU worker response integrity mismatch")
    if timing_sink is not None:
        try:
            if (
                require_complete_timings
                and result.get("timing_schema") != WORKER_TIMING_SCHEMA
            ):
                raise RemoteTelemetryError(
                    "worker timing schema is incomplete"
                )
            timing_values = {
                f"worker_{name}": value
                for name, value in _validated_timings(
                    result.get("timings_ms"),
                    require_complete=require_complete_timings,
                ).items()
            }
            timing_values["http"] = float(http_ms)
        except RemoteTelemetryError as exc:
            _report_telemetry_error(
                telemetry_error_sink, "worker_timing_contract_failed", exc,
                strict=require_complete_timings,
            )
        else:
            timing_sink(timing_values)
    return result["items"]


def _post_release(target, workload: str, gpu_id: int) -> dict:
    from services.face_worker_client import _request

    return _request(
        target["endpoint"] + "/v1/media/release",
        target["token"],
        method="POST",
        payload={"workload": workload, "gpu_id": int(gpu_id)},
        timeout=240,
        ca_ref=target.get("ca_ref"),
    )


def release_workload(workload: str) -> dict:
    if workload != "wd":
        raise RemoteGpuError("remote model release supports only WD")
    runtime = preflight([workload])
    confirmations = []
    for target in runtime.get("targets", ()):
        gpu_ids = [int(value) for value in target.get("gpu_ids", ())]
        if not gpu_ids:
            raise RemoteGpuError("GPU worker release target has no GPU")
        for gpu_id in gpu_ids:
            result = _post_release(target, workload, gpu_id)
            if (
                not isinstance(result, dict)
                or result.get("success") is not True
                or result.get("workload") != workload
                or int(result.get("gpu_id", -1)) != gpu_id
                or int(result.get("released_instances", 0)) < 1
            ):
                raise RemoteGpuError("GPU worker did not release the WD model")
            confirmations.append(int(result["released_instances"]))
    if not confirmations:
        raise RemoteGpuError("no GPU worker confirmed WD model release")
    return {
        "workload": workload,
        "workers": len(confirmations),
        "released_instances": sum(confirmations),
    }


def _emit_transport_counts(
    count_sink, attempts: int, *, telemetry_error_sink=None,
    require_complete_timings=False,
) -> None:
    if count_sink is None or attempts < 1:
        return
    _emit_telemetry(
        count_sink,
        {
            "transport_attempts": int(attempts),
            "transport_retries": int(max(0, attempts - 1)),
        },
        error_sink=telemetry_error_sink,
        reason="transport_count_sink_failed",
        strict=require_complete_timings,
    )


def infer_batch(
    payloads, workloads, kind="image", timing_sink=None, *, count_sink=None,
    telemetry_error_sink=None, require_complete_timings=False,
) -> list[dict]:
    payloads = [bytes(payload) for payload in payloads]
    workloads = list(dict.fromkeys(workloads))
    if not 1 <= len(payloads) <= 64:
        raise RemoteGpuError("GPU media batch must contain between 1 and 64 items")
    if kind == "image" and any(name not in IMAGE_WORKLOADS for name in workloads):
        raise RemoteGpuError("image batch contains an invalid GPU workload")
    if kind == "video_frames" and workloads != ["video_search"]:
        raise RemoteGpuError("video frame batch requires only video_search")
    if require_complete_timings and (
        timing_sink is None
        or count_sink is None
        or telemetry_error_sink is None
    ):
        raise RemoteTelemetryError(
            "strict telemetry requires timing, transport-count, and error sinks"
        )
    if kind == "image":
        from services.thumbnail_diagnostics import sniff_content

        invalid = [
            index for index, payload in enumerate(payloads)
            if sniff_content(payload)[0] == "unknown"
        ]
        if invalid:
            raise RemoteGpuError(
                "GPU media batch contains an undecodable image payload"
                + f" at indices {invalid}"
            )
    runtime = _preflight_snapshot(workloads)
    last_error = None
    routes = _routes(runtime)
    attempted_endpoints = set()
    attempt_limit = min(2, len(routes))
    transport_attempts = 0
    primary_error = None
    try:
        for attempt in range(1, attempt_limit + 1):
            try:
                from services.worker_fleet_scheduler import reserve_route

                route_wait_started = time.perf_counter()
                with reserve_route(routes, attempted_endpoints) as route:
                    route_wait_ms = (
                        time.perf_counter() - route_wait_started
                    ) * 1000.0
                    attempted_endpoints.add(route["endpoint"])
                    transport_attempts += 1
                    if timing_sink is None:
                        return _post(route, runtime, kind, workloads, payloads)

                    def emit_timing(values):
                        combined = {"route_wait": float(route_wait_ms)}
                        combined.update(values)
                        _emit_telemetry(
                            timing_sink,
                            combined,
                            error_sink=telemetry_error_sink,
                            reason="timing_sink_failed",
                            strict=require_complete_timings,
                        )

                    return _post(
                        route, runtime, kind, workloads, payloads,
                        timing_sink=emit_timing,
                        require_complete_timings=require_complete_timings,
                        telemetry_error_sink=telemetry_error_sink,
                    )
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                if 400 <= exc.code < 500:
                    raise RemoteGpuError(
                        f"GPU worker returned HTTP {exc.code}: {detail}"
                    ) from exc
                last_error = exc
            except (OSError, TimeoutError, urllib.error.URLError) as exc:
                last_error = exc
            if attempt == 2:
                break
        raise RemoteGpuError(
            f"GPU worker request failed after {attempt_limit} bounded attempt(s)"
        ) from last_error
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        try:
            _emit_transport_counts(
                count_sink, transport_attempts,
                telemetry_error_sink=telemetry_error_sink,
                require_complete_timings=require_complete_timings,
            )
        except RemoteTelemetryError:
            if primary_error is None:
                raise


def recommended_queue_depth(workloads=None) -> int:
    from services.worker_fleet_scheduler import recommended_queue_depth as _depth

    targets = preflight(workloads).get("targets", ())
    if set(workloads or ()) == {"scene"}:
        capacity = sum(
            value if type(value) is int and 1 <= value <= 3 else 1
            for value in (
                target.get("request_capacity", 1) for target in targets
            )
        )
        if not targets:
            return _depth(0)
        # Keep one extra prepared slot per worker.  A slot can be waiting for
        # ordered persistence or source preparation, so matching only the
        # remote request capacity starves the next GPU request at the handoff.
        return max(
            _depth(len(targets)),
            min(128, capacity + len(targets)),
        )
    return _depth(len(targets))


def decode_embedding(value: dict):
    import numpy as np

    raw = base64.b64decode(value.get("embedding_b64", ""), validate=True)
    vector = np.frombuffer(raw, dtype=np.float32).copy()
    if (
        vector.ndim != 1
        or vector.size != int(value.get("dimension", -1))
        or not value.get("normalized")
        or not np.isfinite(vector).all()
        or abs(float(np.linalg.norm(vector)) - 1.0) > 1e-3
    ):
        raise RemoteGpuError("GPU worker returned an invalid embedding")
    return vector


def decode_scenes(value: dict, top_k=25) -> list[tuple[str, float]]:
    scenes = value.get("scenes") if isinstance(value, dict) else None
    if not isinstance(scenes, list) or len(scenes) != int(top_k):
        raise RemoteGpuError("GPU worker returned an invalid Places365 result")
    decoded = []
    seen = set()
    previous = float("inf")
    for item in scenes:
        if not isinstance(item, dict):
            raise RemoteGpuError("GPU worker returned an invalid Places365 item")
        name = str(item.get("name", "")).strip()
        try:
            score = float(item.get("score"))
        except (TypeError, ValueError) as exc:
            raise RemoteGpuError("GPU worker returned an invalid Places365 score") from exc
        if (
            not name or name in seen or not math.isfinite(score)
            or score < 0.0 or score > 1.0 or score > previous
        ):
            raise RemoteGpuError("GPU worker returned an invalid Places365 result")
        seen.add(name)
        previous = score
        decoded.append((name, score))
    return decoded


def decode_faces(value: dict, image):
    from services.face_remote_inference import _decode_faces

    return _decode_faces(value, image)
