# PURPOSE: Bind isolated local or formally authorized Scene measurement runs to scratch evidence.
# WHEN: Create or verify evidence before opening an isolated Scene scratch run.
# MAINTAIN: Keep campaign, root, run, seed, protected, target, and approval bindings fail closed.
# DO NOT: Issue P100 authority, start unapproved runtimes, inspect media, mutate databases, or overwrite evidence.
"""Fail-closed authorization artifacts for isolated Scene scratch runs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess

from scripts.audit_tag_policy import has_reparse_component, sha256_file
from scripts.scene_execution_binding import SCENE_EXECUTION_RESOURCE_KEYS
from scripts.scene_performance_campaign import (
    VerifiedSceneCampaign,
    load_scene_performance_campaign,
    load_scene_performance_campaign_held,
)


AUTHORIZATION_SCHEMA = "scene_scratch_authorization.v1"
AUTHORIZATION_TYPE = "synthetic-local-only"
FORMAL_AUTHORIZATION_TYPE = "user-approved-p100"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SSH_TARGET = re.compile(r"^[A-Za-z0-9_.@:\[\]-]{1,255}$")
_ROLES = {"baseline", "candidate", "final"}
FORMAL_EXECUTION_CONFIG_SCHEMA = "scene_formal_execution_config.v1"
FORMAL_ENTRYPOINT = "scripts/run_scene_performance_campaign.py"
FORMAL_SCENE_INPUT_SOURCES = ("original", "thumbnail")
FORMAL_SCENE_INPUT_MODES = {
    "original": "campaign-bound-original",
    "thumbnail": "campaign-bound-thumbnail",
}
FORMAL_FIXED_RESOURCE_KEYS = (
    "source_prefetch_files",
    "source_prefetch_mb",
)
FORMAL_WORKER_IDENTITY_KEYS = (
    "worker_id",
    "release",
    "image_digest",
    "model_version",
)


@dataclass(frozen=True)
class VerifiedSceneScratchAuthorization:
    path: Path
    authorization_type: str
    authorization_digest: str
    execution_binding_digest: str
    campaign: VerifiedSceneCampaign
    campaign_path: Path
    campaign_id: str
    campaign_digest: str
    role: str
    measurement_run_id: str
    approved_scratch_root: Path
    run_root: Path
    seed_databases_digest: str
    required_protected_digest: str
    target_digest: str
    approval_text_sha256: str
    issuer: str
    approved_at: str
    runtime: Mapping | None
    document: Mapping


def _duplicate_rejecting_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON value: {value}")


def _strict_json(payload: bytes, label: str):
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_duplicate_rejecting_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not strict UTF-8 JSON") from exc


def _canonical_bytes(value) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ValueError("authorization contains a non-canonical value") from exc


def _digest(value) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _digest_text(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _safe_id(value, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{label} must be one safe identifier")
    return value


def _role(value) -> str:
    if value not in _ROLES:
        raise ValueError("authorization role is invalid")
    return value


def _approval_timestamp(value) -> str:
    if not isinstance(value, str):
        raise ValueError("approved_at must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("approved_at must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("approved_at must include a timezone")
    return value


def _issuer(value) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError("issuer must be one nonempty short string")
    return value


def _existing_directory(value, label: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{label} must be a path")
    raw = Path(value)
    if not raw.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    if has_reparse_component(raw):
        raise ValueError(f"{label} contains a reparse point")
    try:
        path = raw.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"{label} does not exist: {raw}") from exc
    if not path.is_dir():
        raise FileNotFoundError(f"{label} is not a directory: {path}")
    return path


def _existing_file(value, label: str) -> Path:
    path = Path(value) if isinstance(value, (str, Path)) else None
    if path is None or not path.is_absolute():
        raise TypeError(f"{label} must be an absolute path")
    if has_reparse_component(path):
        raise ValueError(f"{label} contains a reparse point")
    try:
        path = path.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"{label} does not exist: {path}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a regular file: {path}")
    return path


def _output_path(value, label: str) -> Path:
    if not isinstance(value, Path):
        raise TypeError(f"{label} must be a Path")
    if not value.is_absolute():
        raise ValueError(f"{label} must be absolute")
    parent = _existing_directory(value.parent, f"{label} parent")
    path = parent / value.name
    if has_reparse_component(path):
        raise ValueError(f"{label} contains a reparse point")
    return path


def _outside_run_root(path: Path, run_root: Path) -> None:
    try:
        path.relative_to(run_root)
    except ValueError:
        return
    raise ValueError("authorization must be physically outside the run root")


def _directory_reference(path: Path) -> dict:
    details = path.stat()
    return {
        "path": str(path),
        "device": int(details.st_dev),
        "inode": int(details.st_ino),
    }


def _verify_directory_reference(value, label: str) -> Path:
    if not isinstance(value, Mapping) or set(value) != {
        "path", "device", "inode",
    }:
        raise ValueError(f"{label} identity fields are incomplete")
    path = _existing_directory(value["path"], label)
    details = path.stat()
    actual = (int(details.st_dev), int(details.st_ino))
    expected = (value["device"], value["inode"])
    if (
        any(isinstance(item, bool) or not isinstance(item, int) for item in expected)
        or actual != expected
    ):
        raise ValueError(f"{label} physical identity mismatch")
    return path


def _campaign_reference(path: Path, campaign) -> dict:
    payload = path.read_bytes()
    document = _strict_json(payload, "campaign manifest")
    return {
        "path": str(path),
        "sha256": _sha256_bytes(payload),
        "canonical_digest": _digest(document),
        "campaign_digest": campaign.campaign_digest,
        "campaign_id": campaign.campaign_id,
    }


def _binary_reference(path: Path, label: str) -> dict:
    path = _existing_file(path, label)
    return {"path": str(path), "sha256": sha256_file(path)}


def _json_reference(path: Path, label: str) -> dict:
    path = _existing_file(path, label)
    payload = path.read_bytes()
    document = _strict_json(payload, label)
    return {
        "path": str(path),
        "sha256": _sha256_bytes(payload),
        "canonical_digest": _digest(document),
    }


def _repository_reference(path: Path) -> dict:
    repository = _existing_directory(path, "repository root")
    head_result = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "--verify", "HEAD^{commit}"],
        check=False,
        capture_output=True,
        text=True,
    )
    head = head_result.stdout.strip().lower()
    if head_result.returncode != 0 or len(head) not in {40, 64} or any(
        character not in "0123456789abcdef" for character in head
    ):
        raise ValueError("repository HEAD is unavailable")
    status_result = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if status_result.returncode != 0:
        raise ValueError("repository clean state is unavailable")
    if status_result.stdout:
        raise ValueError("formal authorization requires a clean repository")
    return {**_directory_reference(repository), "head": head}


def _resource_map(value, label: str) -> dict[str, int]:
    if not isinstance(value, Mapping) or set(value) != set(
        SCENE_EXECUTION_RESOURCE_KEYS
    ):
        raise ValueError(f"{label} fields are incomplete")
    result = {}
    for key in SCENE_EXECUTION_RESOURCE_KEYS:
        item = value[key]
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(f"{label} {key} must be a positive integer")
        result[key] = item
    return result


def _monitor_ssh_target(value) -> str:
    if not isinstance(value, str) or not _SSH_TARGET.fullmatch(value):
        raise ValueError("monitor SSH target is invalid")
    return value


def _worker_endpoints(values) -> list[str]:
    from services.face_worker_client import validate_endpoint

    if not isinstance(values, (list, tuple)) or len(values) < 1 or len(values) > 16:
        raise ValueError("formal authorization requires between one and sixteen worker endpoints")
    endpoints = [validate_endpoint(value) for value in values]
    if len(set(endpoints)) != len(endpoints):
        raise ValueError("worker endpoints must be distinct")
    return endpoints


def _worker_deployments(values, endpoints) -> list[dict[str, str]]:
    from services.face_worker_client import validate_endpoint

    if not isinstance(values, (list, tuple)) or len(values) != len(endpoints):
        raise ValueError("formal authorization Worker deployments are incomplete")
    deployments = []
    for index, value in enumerate(values):
        expected_keys = {"endpoint", *FORMAL_WORKER_IDENTITY_KEYS}
        if not isinstance(value, Mapping) or set(value) != expected_keys:
            raise ValueError(
                "formal authorization Worker deployment fields are incomplete"
            )
        endpoint = validate_endpoint(value["endpoint"])
        if endpoint != endpoints[index]:
            raise ValueError(
                "formal authorization Worker deployment order differs from endpoints"
            )
        deployment = {"endpoint": endpoint}
        for key in FORMAL_WORKER_IDENTITY_KEYS:
            item = value[key]
            if (
                not isinstance(item, str)
                or not item.strip()
                or len(item) > 512
            ):
                raise ValueError(
                    f"formal authorization Worker {key} is invalid"
                )
            deployment[key] = item
        deployments.append(deployment)
    if len({item["endpoint"] for item in deployments}) != len(deployments):
        raise ValueError("formal authorization Worker deployments are duplicated")
    return deployments


def _validate_formal_resource_effects(effective, baseline) -> None:
    if effective["source_read_workers"] > 8:
        raise ValueError(
            "formal Scene source readers exceed the canonical effective limit"
        )
    if effective["scene_batch_size"] > 64:
        raise ValueError(
            "formal Scene batch exceeds the canonical effective limit"
        )
    for key in FORMAL_FIXED_RESOURCE_KEYS:
        if effective[key] != baseline[key]:
            raise ValueError(
                f"formal Scene {key} is fixed because Scene does not consume it"
            )


def _validate_formal_scene_input_source(value: str) -> str:
    if value not in FORMAL_SCENE_INPUT_SOURCES:
        raise ValueError(
            "formal Scene input source must be original or thumbnail"
        )
    return value


def _formal_scene_input_source_from_mode(value: str) -> str:
    for source, mode in FORMAL_SCENE_INPUT_MODES.items():
        if value == mode:
            return source
    raise ValueError("formal input mode is not campaign-bound")


def _formal_config_matches(
    config_document: Mapping,
    *,
    worker_endpoints,
    effective_resources,
) -> tuple[dict, str]:
    if not isinstance(config_document, Mapping):
        raise ValueError("formal config is not an object")
    source = _validate_formal_scene_input_source(
        config_document.get("scene_input_source", "original")
    )
    expected = build_scene_formal_execution_config(
        worker_endpoints=worker_endpoints,
        effective_resources=effective_resources,
        scene_input_source=source,
    )
    if config_document == expected:
        return expected, source
    legacy = dict(expected)
    legacy.pop("scene_input_source")
    if source == "original" and "scene_input_source" not in config_document:
        if config_document == legacy:
            return expected, source
    raise ValueError("formal config differs from the canonical execution config")


def build_scene_formal_execution_config(
    *,
    worker_endpoints,
    effective_resources,
    scene_input_source: str = "original",
) -> dict:
    """Return the only execution config accepted by the formal Scene runner."""
    endpoints = _worker_endpoints(worker_endpoints)
    resources = _resource_map(effective_resources, "effective resources")
    scene_input_source = _validate_formal_scene_input_source(scene_input_source)
    return {
        "schema": FORMAL_EXECUTION_CONFIG_SCHEMA,
        "input_mode": FORMAL_SCENE_INPUT_MODES[scene_input_source],
        "scene_input_source": scene_input_source,
        "transport": "worker-api",
        "source_read_mode": "parallel",
        "worker_endpoints": endpoints,
        "measurement": {
            "paired_samples": 300,
            "window_samples": 15,
            "sample_interval_seconds": 1.0,
            "synchronize": True,
            "start_timeout_seconds": 30.0,
        },
        "cleanup": {
            "safe_drain_timeout_seconds": 120.0,
            "worker_join_timeout_seconds": 10.0,
            "monitor_stop_timeout_seconds": 10.0,
        },
        "scene_top_k": 25,
        "require_complete_timings": True,
        "resources": resources,
        "fixed_resource_keys": list(FORMAL_FIXED_RESOURCE_KEYS),
    }


def _formal_artifact_reference(repository, artifact: Path) -> dict:
    expected = (
        Path(repository["path"]) / Path(FORMAL_ENTRYPOINT)
    ).resolve(strict=True)
    actual = _existing_file(artifact, "artifact")
    if actual != expected:
        raise ValueError(
            "formal artifact must be the executed Scene campaign entrypoint"
        )
    return _binary_reference(actual, "artifact")


def _verify_binary_reference(value, label: str) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{label} reference fields are incomplete")
    path = _existing_file(value["path"], label)
    expected = _digest_text(value["sha256"], f"{label} sha256")
    if sha256_file(path) != expected:
        raise ValueError(f"{label} sha256 mismatch")
    return path


def _verify_json_reference(value, label: str):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "sha256", "canonical_digest",
    }:
        raise ValueError(f"{label} reference fields are incomplete")
    path = _existing_file(value["path"], label)
    payload = path.read_bytes()
    document = _strict_json(payload, label)
    if _sha256_bytes(payload) != _digest_text(
        value["sha256"], f"{label} sha256"
    ):
        raise ValueError(f"{label} sha256 mismatch")
    if _digest(document) != _digest_text(
        value["canonical_digest"], f"{label} canonical digest"
    ):
        raise ValueError(f"{label} canonical digest mismatch")
    return path, document


def _load_bound_campaign(value, *, held_campaign=None):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "sha256", "canonical_digest", "campaign_digest", "campaign_id",
    }:
        raise ValueError("authorization campaign reference fields are incomplete")
    campaign_path = _existing_file(value["path"], "campaign manifest")
    if held_campaign is None:
        payload = campaign_path.read_bytes()
        document = _strict_json(payload, "campaign manifest")
        campaign = load_scene_performance_campaign(campaign_path)
    else:
        if held_campaign.path != campaign_path:
            raise ValueError("held campaign path mismatch")
        payload = held_campaign.payload
        document = held_campaign.document
        campaign = load_scene_performance_campaign_held(held_campaign)
    if _sha256_bytes(payload) != _digest_text(
        value["sha256"], "campaign raw sha256"
    ):
        raise ValueError("authorization campaign raw sha256 mismatch")
    if _digest(document) != _digest_text(
        value["canonical_digest"], "campaign canonical digest"
    ):
        raise ValueError("authorization campaign canonical digest mismatch")
    if (
        value["campaign_digest"] != campaign.campaign_digest
        or value["campaign_id"] != campaign.campaign_id
    ):
        raise ValueError("authorization campaign identity mismatch")
    return campaign


def build_scene_scratch_authorization(
    *,
    authorization_path: Path,
    campaign_manifest: Path,
    role,
    measurement_run_id,
    approval_text_sha256,
    issuer,
    approved_at,
) -> dict:
    """Build one synthetic-only authorization; never issue external authority."""
    path = _output_path(authorization_path, "authorization path")
    if not isinstance(campaign_manifest, Path):
        raise TypeError("campaign manifest must be a Path")
    campaign = load_scene_performance_campaign(campaign_manifest)
    role = _role(role)
    run_id = _safe_id(measurement_run_id, "measurement_run_id")
    run_root = campaign.approved_scratch_root / run_id
    _outside_run_root(path, run_root)
    document = {
        "schema": AUTHORIZATION_SCHEMA,
        "authorization_type": AUTHORIZATION_TYPE,
        "campaign": _campaign_reference(campaign.path, campaign),
        "role": role,
        "measurement_run_id": run_id,
        "approved_scratch_root": _directory_reference(
            campaign.approved_scratch_root
        ),
        "run_root": str(run_root),
        "seed_databases_digest": campaign.seed_databases_digest,
        "required_protected_digest": campaign.required_protected_digest,
        "target_digest": campaign.target_digest,
        "approval_text_sha256": _digest_text(
            approval_text_sha256, "approval text sha256"
        ),
        "issuer": _issuer(issuer),
        "approved_at": _approval_timestamp(approved_at),
    }
    authorization_digest = _digest(document)
    document["authorization_digest"] = authorization_digest
    document["execution_binding_digest"] = _digest({
        "authorization_digest": authorization_digest,
        "campaign_digest": campaign.campaign_digest,
        "measurement_run_id": run_id,
        "role": role,
        "target_digest": campaign.target_digest,
    })
    return document


def build_scene_formal_authorization(
    *,
    authorization_path: Path,
    campaign_manifest: Path,
    role,
    measurement_run_id,
    approval_text_sha256,
    issuer,
    approved_at,
    monitor_ssh_target,
    repository_root: Path,
    artifact: Path,
    config: Path,
    input_file: Path,
    resources: Path,
    baseline_resources: Mapping,
    source_root: Path,
    worker_endpoints,
    worker_deployments,
    worker_scene_config_hash,
    selected_candidate_manifest: Path | None = None,
) -> dict:
    """Build, but never issue, one complete user-approved P100 authority."""
    path = _output_path(authorization_path, "authorization path")
    campaign = load_scene_performance_campaign(campaign_manifest)
    role = _role(role)
    run_id = _safe_id(measurement_run_id, "measurement_run_id")
    run_root = campaign.approved_scratch_root / run_id
    _outside_run_root(path, run_root)
    repository = _repository_reference(repository_root)
    if {
        key: repository[key] for key in ("path", "device", "inode")
    } != dict(campaign.document["repository_root"]):
        raise ValueError("formal authorization repository does not match campaign")
    resource_reference = _json_reference(resources, "resources")
    _resources_path, resource_document = _verify_json_reference(
        resource_reference, "resources"
    )
    effective = _resource_map(resource_document, "resources")
    baseline = _resource_map(baseline_resources, "baseline resources")
    _validate_formal_resource_effects(effective, baseline)
    endpoints = _worker_endpoints(worker_endpoints)
    deployments = _worker_deployments(worker_deployments, endpoints)
    config_reference = _json_reference(config, "config")
    _config_path, config_document = _verify_json_reference(
        config_reference,
        "config",
    )
    expected_config, scene_input_source = _formal_config_matches(
        config_document,
        worker_endpoints=endpoints,
        effective_resources=effective,
    )
    if config_document != expected_config:
        # The helper accepts only the legacy original config without the new
        # source field; the new authorization still binds the normalized form.
        if scene_input_source != "original":
            raise ValueError("formal config differs from the canonical execution config")
    if role == "final":
        if not isinstance(selected_candidate_manifest, Path):
            raise TypeError(
                "final formal authorization requires a selected candidate manifest"
            )
        selected = _json_reference(
            selected_candidate_manifest,
            "selected candidate manifest",
        )
    else:
        if selected_candidate_manifest is not None:
            raise ValueError(
                "only final formal authorization binds a selected candidate"
            )
        selected = None
    input_reference = _json_reference(input_file, "input")
    _input_path, input_document = _verify_json_reference(
        input_reference, "input"
    )
    if input_document != {"source": "campaign-bound"}:
        raise ValueError(
            "formal input must select the campaign-bound source root"
        )
    runtime = {
        "monitor_ssh_target": _monitor_ssh_target(monitor_ssh_target),
        "repository": repository,
        "artifact": _formal_artifact_reference(repository, artifact),
        "config": config_reference,
        "input": input_reference,
        "input_mode": FORMAL_SCENE_INPUT_MODES[scene_input_source],
        "scene_input_source": scene_input_source,
        "resources": resource_reference,
        "effective_resources": effective,
        "baseline_resources": baseline,
        "source_root": _directory_reference(
            _existing_directory(source_root, "source root")
        ),
        "source_files_database": dict(
            campaign.document["source_files_database"]
        ),
        "worker_endpoints": endpoints,
        "worker_deployments": deployments,
        "worker_model_digest": campaign.worker_model_digest,
        "worker_scene_config_hash": _digest_text(
            worker_scene_config_hash, "worker Scene config hash"
        ),
        "output_root": str(run_root),
        "selected_candidate_manifest": selected,
    }
    document = {
        "schema": AUTHORIZATION_SCHEMA,
        "authorization_type": FORMAL_AUTHORIZATION_TYPE,
        "campaign": _campaign_reference(campaign.path, campaign),
        "role": role,
        "measurement_run_id": run_id,
        "approved_scratch_root": _directory_reference(
            campaign.approved_scratch_root
        ),
        "run_root": str(run_root),
        "seed_databases_digest": campaign.seed_databases_digest,
        "required_protected_digest": campaign.required_protected_digest,
        "target_digest": campaign.target_digest,
        "approval_text_sha256": _digest_text(
            approval_text_sha256, "approval text sha256"
        ),
        "issuer": _issuer(issuer),
        "approved_at": _approval_timestamp(approved_at),
        "runtime": runtime,
    }
    authorization_digest = _digest(document)
    document["authorization_digest"] = authorization_digest
    document["execution_binding_digest"] = _digest({
        "authorization_digest": authorization_digest,
        "campaign_digest": campaign.campaign_digest,
        "measurement_run_id": run_id,
        "role": role,
        "target_digest": campaign.target_digest,
        "runtime_digest": _digest(runtime),
    })
    return document


def _verify_document_shape(document: Mapping) -> str:
    common_keys = {
        "schema", "authorization_type", "campaign", "role",
        "measurement_run_id", "approved_scratch_root", "run_root",
        "seed_databases_digest", "required_protected_digest", "target_digest",
        "approval_text_sha256", "issuer", "approved_at",
        "authorization_digest", "execution_binding_digest",
    }
    if (
        not isinstance(document, Mapping)
        or "schema" not in document
        or "authorization_type" not in document
    ):
        raise ValueError("authorization fields are incomplete")
    if document["schema"] != AUTHORIZATION_SCHEMA:
        raise ValueError("authorization schema is unsupported")
    authorization_type = document["authorization_type"]
    expected_keys = (
        common_keys
        if authorization_type == AUTHORIZATION_TYPE
        else common_keys | {"runtime"}
        if authorization_type == FORMAL_AUTHORIZATION_TYPE
        else set()
    )
    if not expected_keys or set(document) != expected_keys:
        raise ValueError("authorization fields are incomplete")
    authorization_digest = _digest_text(
        document["authorization_digest"], "authorization digest"
    )
    authorization_payload = dict(document)
    authorization_payload.pop("authorization_digest")
    authorization_payload.pop("execution_binding_digest")
    if _digest(authorization_payload) != authorization_digest:
        raise ValueError("authorization digest mismatch")
    execution_binding_digest = _digest_text(
        document["execution_binding_digest"], "execution binding digest"
    )
    campaign = document["campaign"]
    if not isinstance(campaign, Mapping):
        raise ValueError("authorization campaign reference fields are incomplete")
    expected_execution_binding = _digest({
        "authorization_digest": authorization_digest,
        "campaign_digest": campaign.get("campaign_digest"),
        "measurement_run_id": document["measurement_run_id"],
        "role": document["role"],
        "target_digest": document["target_digest"],
        **(
            {"runtime_digest": _digest(document["runtime"])}
            if authorization_type == FORMAL_AUTHORIZATION_TYPE
            else {}
        ),
    })
    if execution_binding_digest != expected_execution_binding:
        raise ValueError("execution binding digest mismatch")
    return authorization_digest, execution_binding_digest


def write_scene_scratch_authorization_exclusive(
    path: Path,
    document: Mapping,
) -> None:
    """Write one canonical authorization without permitting overwrite or reuse."""
    target = _output_path(path, "authorization path")
    _verify_document_shape(document)
    run_root = Path(document["run_root"])
    if not run_root.is_absolute():
        raise ValueError("authorization run root must be absolute")
    _outside_run_root(target, run_root)
    with target.open("xb") as handle:
        handle.write(_canonical_bytes(document) + b"\n")


def _validate_formal_runtime(value, *, campaign, run_root, role) -> dict:
    expected_keys = {
        "monitor_ssh_target", "repository", "artifact", "config", "input",
        "input_mode", "scene_input_source",
        "resources", "effective_resources", "baseline_resources",
        "source_root", "source_files_database", "worker_endpoints",
        "worker_deployments",
        "worker_model_digest", "worker_scene_config_hash", "output_root",
        "selected_candidate_manifest",
    }
    legacy_keys = expected_keys - {"scene_input_source"}
    if not isinstance(value, Mapping) or set(value) not in (
        expected_keys,
        legacy_keys,
    ):
        raise ValueError("formal runtime fields are incomplete")
    runtime = dict(value)
    if "scene_input_source" not in runtime:
        scene_input_source = _formal_scene_input_source_from_mode(
            runtime["input_mode"]
        )
        runtime["scene_input_source"] = scene_input_source
    else:
        scene_input_source = _validate_formal_scene_input_source(
            runtime["scene_input_source"]
        )
    if runtime["input_mode"] != FORMAL_SCENE_INPUT_MODES[scene_input_source]:
        raise ValueError("formal input mode does not match Scene input source")
    if not isinstance(value["repository"], Mapping) or set(
        value["repository"]
    ) != {"path", "device", "inode", "head"}:
        raise ValueError("formal repository fields are incomplete")
    repository = _repository_reference(Path(value["repository"]["path"]))
    if (
        repository != value["repository"]
        or {
            key: repository[key] for key in ("path", "device", "inode")
        } != dict(campaign.document["repository_root"])
    ):
        raise ValueError("formal authorization repository drifted")
    artifact = _verify_binary_reference(value["artifact"], "artifact")
    expected_artifact = (
        Path(repository["path"]) / Path(FORMAL_ENTRYPOINT)
    ).resolve(strict=True)
    if artifact != expected_artifact:
        raise ValueError(
            "formal artifact is not the executed Scene campaign entrypoint"
        )
    _config_path, config_document = _verify_json_reference(
        value["config"],
        "config",
    )
    _input_path, input_document = _verify_json_reference(
        value["input"], "input"
    )
    if input_document != {"source": "campaign-bound"}:
        raise ValueError(
            "formal input must select the campaign-bound source root"
        )
    _resources_path, resources_document = _verify_json_reference(
        value["resources"], "resources"
    )
    effective = _resource_map(resources_document, "resources")
    if effective != value["effective_resources"]:
        raise ValueError("formal effective resources differ from resources file")
    baseline = _resource_map(
        value["baseline_resources"], "baseline resources"
    )
    _validate_formal_resource_effects(effective, baseline)
    source_root = _verify_directory_reference(
        value["source_root"], "source root"
    )
    endpoints = _worker_endpoints(value["worker_endpoints"])
    deployments = _worker_deployments(
        value["worker_deployments"],
        endpoints,
    )
    expected_config, config_source = _formal_config_matches(
        config_document,
        worker_endpoints=endpoints,
        effective_resources=effective,
    )
    if config_source != scene_input_source:
        raise ValueError("formal config Scene input source differs from runtime")
    model_digest = _digest_text(
        value["worker_model_digest"], "worker model digest"
    )
    if model_digest != campaign.worker_model_digest:
        raise ValueError("formal authorization worker model mismatch")
    worker_hash = _digest_text(
        value["worker_scene_config_hash"], "worker Scene config hash"
    )
    if value["source_files_database"] != campaign.document[
        "source_files_database"
    ]:
        raise ValueError("formal authorization source-files database mismatch")
    if value["output_root"] != str(run_root):
        raise ValueError("formal authorization output root mismatch")
    selected = value["selected_candidate_manifest"]
    if role == "final":
        _verify_json_reference(selected, "selected candidate manifest")
    elif selected is not None:
        raise ValueError("non-final formal authorization binds a candidate")
    return {
        **runtime,
        "repository": repository,
        "effective_resources": effective,
        "baseline_resources": baseline,
        "source_root": _directory_reference(source_root),
        "worker_endpoints": endpoints,
        "worker_deployments": deployments,
        "worker_model_digest": model_digest,
        "worker_scene_config_hash": worker_hash,
        "execution_config": expected_config,
    }


def verify_scene_formal_runtime_binding(
    runtime: Mapping,
    *,
    actual_entrypoint: Path,
) -> None:
    """Recheck the code/config binding immediately before formal side effects."""
    if not isinstance(runtime, Mapping):
        raise TypeError("formal runtime must be a mapping")
    repository = _repository_reference(Path(runtime["repository"]["path"]))
    if repository != runtime["repository"]:
        raise ValueError("formal authorization repository drifted")
    actual = _existing_file(actual_entrypoint, "actual entrypoint")
    artifact = _verify_binary_reference(runtime["artifact"], "artifact")
    expected = (
        Path(repository["path"]) / Path(FORMAL_ENTRYPOINT)
    ).resolve(strict=True)
    if actual != expected or artifact != actual:
        raise ValueError("formal artifact does not bind the executed entrypoint")
    _config_path, config_document = _verify_json_reference(
        runtime["config"],
        "config",
    )
    expected_config, config_source = _formal_config_matches(
        config_document,
        worker_endpoints=runtime["worker_endpoints"],
        effective_resources=runtime["effective_resources"],
    )
    if (
        config_source != runtime.get("scene_input_source", "original")
        or runtime.get("execution_config") != expected_config
    ):
        raise ValueError("formal execution config drifted")


def _validate_scene_scratch_authorization(
    path: Path,
    *,
    document,
    held_campaign=None,
    expected_campaign=None,
    expected_role: str | None = None,
    expected_measurement_run_id: str | None = None,
) -> VerifiedSceneScratchAuthorization:
    if not isinstance(path, Path):
        raise TypeError("authorization manifest must be a Path")
    authorization_digest, execution_binding_digest = _verify_document_shape(
        document
    )
    campaign = _load_bound_campaign(
        document["campaign"],
        held_campaign=held_campaign,
    )
    if expected_campaign is not None:
        if not isinstance(expected_campaign, VerifiedSceneCampaign):
            raise TypeError("expected campaign must be a verified campaign")
        if (
            campaign.path != expected_campaign.path
            or campaign.campaign_digest != expected_campaign.campaign_digest
            or campaign.campaign_id != expected_campaign.campaign_id
        ):
            raise ValueError("authorization binds the wrong campaign")
    role = _role(document["role"])
    run_id = _safe_id(document["measurement_run_id"], "measurement_run_id")
    if expected_role is not None and role != _role(expected_role):
        raise ValueError("authorization role mismatch")
    if (
        expected_measurement_run_id is not None
        and run_id
        != _safe_id(expected_measurement_run_id, "expected measurement_run_id")
    ):
        raise ValueError("authorization run ID mismatch")
    approved_root = _verify_directory_reference(
        document["approved_scratch_root"], "approved scratch root"
    )
    if (
        dict(document["approved_scratch_root"])
        != dict(campaign.document["approved_scratch_root"])
        or approved_root != campaign.approved_scratch_root
    ):
        raise ValueError("authorization approved scratch root mismatch")
    run_root = Path(document["run_root"])
    if not run_root.is_absolute() or run_root != approved_root / run_id:
        raise ValueError("authorization exact run root mismatch")
    _outside_run_root(path, run_root)
    bindings = (
        ("seed_databases_digest", campaign.seed_databases_digest),
        ("required_protected_digest", campaign.required_protected_digest),
        ("target_digest", campaign.target_digest),
    )
    for field, expected in bindings:
        if _digest_text(document[field], field.replace("_", " ")) != expected:
            raise ValueError(f"authorization {field} mismatch")
    approval_sha = _digest_text(
        document["approval_text_sha256"], "approval text sha256"
    )
    issuer = _issuer(document["issuer"])
    approved_at = _approval_timestamp(document["approved_at"])
    authorization_type = document["authorization_type"]
    runtime = (
        _validate_formal_runtime(
            document["runtime"],
            campaign=campaign,
            run_root=run_root,
            role=role,
        )
        if authorization_type == FORMAL_AUTHORIZATION_TYPE
        else None
    )
    return VerifiedSceneScratchAuthorization(
        path=path,
        authorization_type=authorization_type,
        authorization_digest=authorization_digest,
        execution_binding_digest=execution_binding_digest,
        campaign=campaign,
        campaign_path=campaign.path,
        campaign_id=campaign.campaign_id,
        campaign_digest=campaign.campaign_digest,
        role=role,
        measurement_run_id=run_id,
        approved_scratch_root=approved_root,
        run_root=run_root,
        seed_databases_digest=campaign.seed_databases_digest,
        required_protected_digest=campaign.required_protected_digest,
        target_digest=campaign.target_digest,
        approval_text_sha256=approval_sha,
        issuer=issuer,
        approved_at=approved_at,
        runtime=runtime,
        document=document,
    )


def load_scene_scratch_authorization(
    path: Path,
    *,
    expected_campaign=None,
    expected_role: str | None = None,
    expected_measurement_run_id: str | None = None,
) -> VerifiedSceneScratchAuthorization:
    """Reload one external authorization and verify every bound campaign field."""
    if not isinstance(path, Path):
        raise TypeError("authorization manifest must be a Path")
    path = _existing_file(path, "authorization manifest")
    return _validate_scene_scratch_authorization(
        path,
        document=_strict_json(path.read_bytes(), "authorization manifest"),
        expected_campaign=expected_campaign,
        expected_role=expected_role,
        expected_measurement_run_id=expected_measurement_run_id,
    )


def load_scene_scratch_authorization_held(
    held_authorization,
    held_campaign,
    *,
    expected_campaign=None,
    expected_role: str | None = None,
    expected_measurement_run_id: str | None = None,
) -> VerifiedSceneScratchAuthorization:
    """Validate authorization and campaign only from already-held JSON."""
    path = getattr(held_authorization, "path", None)
    payload = getattr(held_authorization, "payload", None)
    document = getattr(held_authorization, "document", None)
    if (
        not isinstance(path, Path)
        or not isinstance(payload, bytes)
        or not isinstance(document, Mapping)
    ):
        raise TypeError("held authorization evidence is malformed")
    if _strict_json(payload, "authorization manifest") != document:
        raise ValueError(
            "held authorization document does not match held bytes"
        )
    return _validate_scene_scratch_authorization(
        path,
        document=document,
        held_campaign=held_campaign,
        expected_campaign=expected_campaign,
        expected_role=expected_role,
        expected_measurement_run_id=expected_measurement_run_id,
    )
