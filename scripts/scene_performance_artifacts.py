# PURPOSE: Rebuild Scene performance campaign and run decisions from real immutable files and SQLite.
# WHEN: Seal or compare an isolated Scene baseline, candidate, or final performance run.
# MAINTAIN: Reload every reference, recompute every digest, and keep all database access read-only.
# DO NOT: Trust caller summaries, start runtimes, inspect media, mutate databases, or contact P100.
"""Fail-closed Scene performance campaign and run artifact verification."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from scripts.audit_tag_policy import has_reparse_component, sha256_file
from scripts.scene_pipeline_performance import (
    FAILURE_COUNT_KEYS,
    RESOURCE_KEYS,
    finalize_scene_measurement,
    scene_resource_rank,
)
from scripts.scene_performance_campaign import (
    VerifiedSceneCampaign,
    build_scene_performance_campaign,
    load_scene_performance_campaign,
)
from scripts.scene_scratch_receipt import (
    audit_scene_scratch_databases,
    load_scene_scratch_receipt,
)
from scripts.scene_scratch_authorization import (
    VerifiedSceneScratchAuthorization,
    load_scene_scratch_authorization,
)
from scripts.stable_evidence_image import acquire_stable_evidence_image


RUN_SCHEMA = "scene_performance_run_manifest.v2"
MEASUREMENT_EVIDENCE_SCHEMA = "scene_performance_measurement_evidence.v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

@dataclass(frozen=True)
class VerifiedSceneRun:
    path: Path
    role: str
    measurement_run_id: str
    manifest_digest: str
    campaign: VerifiedSceneCampaign
    repository_head: str
    artifact_digest: str
    config_sha256: str
    config_digest: str
    input_sha256: str
    input_digest: str
    resources_sha256: str
    resources_digest: str
    effective_resources: tuple[tuple[str, int], ...]
    baseline_resources: tuple[tuple[str, int], ...]
    resource_rank: tuple[int, ...]
    run_root: Path
    run_root_identity: tuple[int, int]
    measurement_status: str
    median_items_per_second: float
    both_idle_samples: int
    current_scene_signature: str
    selected_candidate_manifest_digest: str | None

    def effective_resource_map(self) -> dict[str, int]:
        return dict(self.effective_resources)

def _duplicate_rejecting_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result

def _reject_constant(value):
    raise ValueError(f"non-finite JSON value: {value}")

def _strict_json_bytes(payload: bytes, label: str):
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
        raise ValueError("manifest contains a non-canonical JSON value") from exc

def _digest(value) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()

def _digest_without(document: Mapping, field: str) -> str:
    payload = dict(document)
    payload.pop(field, None)
    return _digest(payload)

def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()

def _safe_id(value, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{label} must be one safe identifier")
    return value

def _positive_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value

def _digest_text(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value

def _absolute_path(value, label: str) -> Path:
    raw = value if isinstance(value, Path) else Path(str(value))
    if not raw.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    if has_reparse_component(raw):
        raise ValueError(f"{label} contains a reparse point")
    try:
        return raw.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"{label} does not exist: {raw}") from exc

def _regular_file(value, label: str) -> Path:
    path = _absolute_path(value, label)
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a regular file: {path}")
    return path

def _real_directory(value, label: str) -> Path:
    path = _absolute_path(value, label)
    if not path.is_dir():
        raise FileNotFoundError(f"{label} is not a directory: {path}")
    return path

def _inside(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes the run root") from exc

def _load_json_file(value, label: str):
    path = _regular_file(value, label)
    payload = path.read_bytes()
    document = _strict_json_bytes(payload, label)
    return path, payload, document

def _json_reference(value, label: str) -> dict:
    path, payload, document = _load_json_file(value, label)
    return {
        "path": str(path),
        "sha256": _sha256_bytes(payload),
        "canonical_digest": _digest(document),
    }

def _binary_reference(value, label: str) -> dict:
    path = _regular_file(value, label)
    return {"path": str(path), "sha256": sha256_file(path)}

def _verify_json_reference(value, label: str):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "sha256", "canonical_digest",
    }:
        raise ValueError(f"{label} reference fields are incomplete")
    path, payload, document = _load_json_file(value["path"], label)
    expected_raw = _digest_text(value["sha256"], f"{label} sha256")
    if _sha256_bytes(payload) != expected_raw:
        raise ValueError(f"{label} sha256 mismatch")
    expected_canonical = _digest_text(
        value["canonical_digest"], f"{label} canonical digest"
    )
    if _digest(document) != expected_canonical:
        raise ValueError(f"{label} canonical digest mismatch")
    return path, document, expected_raw, expected_canonical

def _verify_binary_reference(value, label: str):
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{label} reference fields are incomplete")
    path = _regular_file(value["path"], label)
    expected = _digest_text(value["sha256"], f"{label} sha256")
    if sha256_file(path) != expected:
        raise ValueError(f"{label} sha256 mismatch")
    return path, expected

def _directory_identity(value, label: str) -> dict:
    path = _real_directory(value, label)
    details = path.stat()
    return {
        "path": str(path),
        "device": int(details.st_dev),
        "inode": int(details.st_ino),
    }

def _verify_directory_identity(value, label: str):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "device", "inode",
    }:
        raise ValueError(f"{label} identity fields are incomplete")
    path = _real_directory(value["path"], label)
    details = path.stat()
    actual = (int(details.st_dev), int(details.st_ino))
    expected = (value["device"], value["inode"])
    if (
        any(isinstance(item, bool) or not isinstance(item, int) for item in expected)
        or actual != expected
    ):
        raise ValueError(f"{label} physical identity mismatch")
    return path, actual

def _directory_identity_with_nlink(value, label: str) -> dict:
    path = _real_directory(value, label)
    details = path.stat()
    return {
        "path": str(path),
        "device": int(details.st_dev),
        "inode": int(details.st_ino),
        "nlink": int(details.st_nlink),
    }

def _verify_directory_identity_with_nlink(value, label: str):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "device", "inode", "nlink",
    }:
        raise ValueError(f"{label} identity fields are incomplete")
    path = _real_directory(value["path"], label)
    details = path.stat()
    actual = (int(details.st_dev), int(details.st_ino), int(details.st_nlink))
    expected = (value["device"], value["inode"], value["nlink"])
    if (
        any(isinstance(item, bool) or not isinstance(item, int) for item in expected)
        or actual != expected
    ):
        raise ValueError(f"{label} physical identity mismatch")
    return path, actual

def _resource_map(value, label: str) -> dict[str, int]:
    if not isinstance(value, Mapping) or set(value) != set(RESOURCE_KEYS):
        raise ValueError(f"{label} must contain exactly the six resource keys")
    return {
        key: _positive_int(value[key], f"{label} {key}")
        for key in RESOURCE_KEYS
    }

def _git_head(repository_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "--verify", "HEAD^{commit}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError("repository HEAD is unavailable")
    head = result.stdout.strip().lower()
    if len(head) not in {40, 64} or any(
        character not in "0123456789abcdef" for character in head
    ):
        raise ValueError("repository HEAD is invalid")
    return head

def write_scene_manifest_exclusive(path: Path, document: Mapping) -> None:
    """Write one canonical manifest without overwriting any existing evidence."""
    if not isinstance(path, Path) or not path.is_absolute():
        raise TypeError("manifest path must be an absolute Path")
    parent = _real_directory(path.parent, "manifest parent")
    if has_reparse_component(path):
        raise ValueError("manifest path contains a reparse point")
    target = parent / path.name
    payload = _canonical_bytes(document) + b"\n"
    with target.open("xb") as handle:
        handle.write(payload)

def _authorization_reference(
    authorization: VerifiedSceneScratchAuthorization,
) -> dict:
    return {
        **_json_reference(authorization.path, "scratch authorization"),
        "authorization_digest": authorization.authorization_digest,
        "execution_binding_digest": authorization.execution_binding_digest,
    }

def _root_binding(value, label: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} is incomplete")
    required = {"path", "device", "inode"}
    if not required <= set(value):
        raise ValueError(f"{label} is incomplete")
    return {key: value[key] for key in ("path", "device", "inode")}

def _crosscheck_receipt_bindings(
    *,
    receipt,
    campaign: VerifiedSceneCampaign,
    authorization: VerifiedSceneScratchAuthorization,
    authorization_reference: Mapping,
) -> None:
    document = receipt.document
    if _root_binding(
        document.get("approved_scratch_root"), "receipt approved scratch root"
    ) != dict(campaign.document["approved_scratch_root"]):
        raise ValueError("scratch receipt approved root mismatch")
    if receipt.run_root != authorization.run_root:
        raise ValueError("scratch receipt authorization run root mismatch")
    if document.get("seed_databases") != campaign.document["seed_databases"]:
        raise ValueError("scratch receipt seed databases mismatch")
    if (
        document.get("protected_identities")
        != campaign.document["required_protected_references"]
    ):
        raise ValueError("scratch receipt protected references mismatch")
    if document.get("authorization") != dict(authorization_reference):
        raise ValueError("scratch receipt authorization mismatch")
    if (
        receipt.evidence_directory
        != Path(document["layout"]["evidence_directory"])
    ):
        raise ValueError("scratch receipt evidence directory mismatch")

def _measurement_scheduled_ids(measurement) -> tuple[int, ...]:
    if not isinstance(measurement, Mapping):
        raise ValueError("measurement evidence must be an object")
    execution = measurement.get("execution")
    expected_fields = {
        "scheduled_file_ids", "consumed_items", "completed_items",
        "committed_file_ids", "warmup_file_ids", "measurement_file_ids",
        "drain_file_ids", "execution_contract_digest",
        "execution_seal_digest",
    }
    if not isinstance(execution, Mapping) or set(execution) != expected_fields:
        raise ValueError("measurement execution fields are incomplete")
    consumed = _positive_int(execution["consumed_items"], "consumed_items")
    completed = _positive_int(execution["completed_items"], "completed_items")
    scheduled = tuple(
        _positive_int(value, "scheduled file id")
        for value in execution["scheduled_file_ids"]
    )
    if consumed != completed or len(scheduled) != consumed:
        raise ValueError("scheduled, consumed, and completed item counts differ")
    return scheduled

def _require_exact_execution_sequence(receipt, scheduled, measurement) -> None:
    execution_receipt = receipt.execution_receipt
    if execution_receipt is None:
        raise ValueError("scratch execution receipt is not loaded")
    measured = tuple(execution_receipt.measurement_file_ids)
    if measured != tuple(scheduled):
        raise ValueError(
            "scratch execution receipt committed file IDs for measurement "
            "do not exactly "
            "match measurement scheduled file IDs"
        )
    document = execution_receipt.document
    execution = measurement["execution"]
    committed = tuple(
        _positive_int(value, "committed file id")
        for value in execution["committed_file_ids"]
    )
    warmup = tuple(
        _positive_int(value, "warmup file id")
        for value in execution["warmup_file_ids"]
    )
    measured_evidence = tuple(
        _positive_int(value, "measurement file id")
        for value in execution["measurement_file_ids"]
    )
    drain = tuple(
        _positive_int(value, "drain file id")
        for value in execution["drain_file_ids"]
    )
    phases = dict(execution_receipt.phase_file_ids)
    if (
        not committed
        or not warmup
        or not measured_evidence
        or committed != tuple(execution_receipt.committed_file_ids)
        or warmup != phases["warmup"]
        or measured_evidence != phases["measurement"]
        or drain != phases["drain"]
        or committed != warmup + measured_evidence + drain
        or measured_evidence != tuple(scheduled)
        or _digest_text(
            execution["execution_contract_digest"],
            "measurement execution contract digest",
        ) != document["execution_contract_digest"]
        or _digest_text(
            execution["execution_seal_digest"],
            "measurement execution seal digest",
        ) != document["seal_digest"]
    ):
        raise ValueError(
            "measurement execution chain does not match the sealed receipt"
        )
    windows = measurement.get("windows")
    if (
        isinstance(windows, Sequence)
        and windows
        and all(
            isinstance(window, Mapping)
            and window.get("schema") == "scene_pipeline_receipt_window.v1"
            for window in windows
        )
    ):
        fields = (
            "seq", "phase", "commit_monotonic", "file_ids", "row_count",
            "batch_digest",
        )
        sealed = [
            {key: batch[key] for key in fields}
            for batch in execution_receipt.batches
            if batch.get("phase") == "measurement"
        ]
        window_receipts = [
            dict(batch)
            for window in windows
            for batch in window.get("receipts", ())
        ]
        if window_receipts != sealed:
            raise ValueError(
                "measurement window receipts do not match sealed batches"
            )


def _require_campaign_execution_prefix(receipt, campaign) -> tuple[int, ...]:
    execution_receipt = receipt.execution_receipt
    if execution_receipt is None:
        raise ValueError("scratch execution receipt is not loaded")
    committed = tuple(execution_receipt.committed_file_ids)
    if committed != campaign.target_file_ids[:len(committed)]:
        raise ValueError(
            "scratch execution committed file IDs are not the campaign prefix"
        )
    return committed


def _require_execution_contract(
    receipt,
    *,
    campaign,
    repository_head,
    artifact_digest,
    config_sha256,
    config_digest,
    effective_resources,
) -> None:
    execution_receipt = receipt.execution_receipt
    if execution_receipt is None:
        raise ValueError("scratch execution receipt is not loaded")
    expected = {
        "repository_head": repository_head,
        "artifact_digest": artifact_digest,
        "config_sha256": config_sha256,
        "config_digest": config_digest,
        "worker_model_digest": campaign.worker_model_digest,
        "effective_resources": dict(effective_resources),
    }
    if dict(execution_receipt.execution_contract) != expected:
        raise ValueError(
            "scratch execution arm does not match run implementation contract"
        )

def build_scene_performance_run_manifest(
    *,
    role,
    measurement_run_id,
    campaign_manifest: Path,
    repository_root: Path,
    artifact: Path,
    config: Path,
    input_file: Path,
    resources: Path,
    baseline_resources: Mapping[str, int],
    scratch_authorization: Path,
    scratch_receipt: Path,
    measurement_evidence: Path,
    selected_candidate_manifest: Path | None = None,
) -> dict:
    """Build, but do not write or trust, one run manifest."""
    if role not in {"baseline", "candidate", "final"}:
        raise ValueError("run role must be baseline, candidate, or final")
    measurement_run_id = _safe_id(measurement_run_id, "measurement_run_id")
    campaign = load_scene_performance_campaign(campaign_manifest)
    repository = _directory_identity(repository_root, "repository root")
    if repository != dict(campaign.document["repository_root"]):
        raise ValueError("run repository does not match the campaign repository")
    repository["head"] = _git_head(Path(repository["path"]))
    resources_ref = _json_reference(resources, "resources")
    _, resource_document, _, _ = _verify_json_reference(
        resources_ref, "resources"
    )
    effective = _resource_map(resource_document, "resources")
    baseline = _resource_map(baseline_resources, "baseline resources")
    artifact_ref = _binary_reference(artifact, "artifact")
    config_ref = _json_reference(config, "config")
    authorization = load_scene_scratch_authorization(
        scratch_authorization,
        expected_campaign=campaign,
        expected_role=role,
        expected_measurement_run_id=measurement_run_id,
    )
    authorization_ref = _authorization_reference(authorization)
    receipt_ref = _json_reference(scratch_receipt, "scratch receipt")
    receipt = load_scene_scratch_receipt(
        Path(receipt_ref["path"]),
        expected_sha256=receipt_ref["sha256"],
    )
    if receipt.measurement_run_id != measurement_run_id:
        raise ValueError("scratch receipt run ID mismatch")
    _crosscheck_receipt_bindings(
        receipt=receipt,
        campaign=campaign,
        authorization=authorization,
        authorization_reference=authorization_ref,
    )
    evidence_identity = _directory_identity_with_nlink(
        receipt.evidence_directory, "scratch evidence directory"
    )
    if document_identity := receipt.document.get("evidence_directory_identity"):
        if evidence_identity != document_identity:
            raise ValueError("scratch receipt evidence identity mismatch")
    else:
        raise ValueError("scratch receipt evidence identity is missing")
    measurement_reference = _json_reference(
        measurement_evidence, "measurement evidence"
    )
    _inside(
        Path(measurement_reference["path"]),
        receipt.evidence_directory,
        "measurement evidence",
    )
    with acquire_stable_evidence_image(
        receipt.evidence_directory,
        {"measurement": Path(measurement_reference["path"])},
    ) as measurement_image:
        held_measurement = measurement_image.json("measurement")
        if (
            held_measurement.sha256 != measurement_reference["sha256"]
            or held_measurement.canonical_digest
            != measurement_reference["canonical_digest"]
        ):
            raise ValueError("measurement evidence changed during manifest build")
        scheduled = _measurement_scheduled_ids(held_measurement.document)
        _require_exact_execution_sequence(
            receipt, scheduled, held_measurement.document
        )
        _require_campaign_execution_prefix(receipt, campaign)
        _require_execution_contract(
            receipt,
            campaign=campaign,
            repository_head=repository["head"],
            artifact_digest=artifact_ref["sha256"],
            config_sha256=config_ref["sha256"],
            config_digest=config_ref["canonical_digest"],
            effective_resources=effective,
        )
    scratch = {
        "authorization": authorization_ref,
        "receipt": receipt_ref,
        "evidence_directory": evidence_identity,
        "measurement_evidence": measurement_reference,
    }
    if role == "final":
        if not isinstance(selected_candidate_manifest, Path):
            raise TypeError("final run requires a selected candidate manifest Path")
        selected = load_scene_performance_run(selected_candidate_manifest)
        if selected.role != "candidate":
            raise ValueError("selected manifest is not a candidate")
        selected_digest = selected.manifest_digest
    else:
        if selected_candidate_manifest is not None:
            raise ValueError("only a final run may bind a selected candidate")
        selected_digest = None
    document = {
        "schema": RUN_SCHEMA,
        "role": role,
        "measurement_run_id": measurement_run_id,
        "campaign": {
            **_json_reference(campaign_manifest, "campaign manifest"),
            "campaign_digest": campaign.campaign_digest,
        },
        "repository": repository,
        "artifact": artifact_ref,
        "config": config_ref,
        "input": _json_reference(input_file, "input"),
        "resources": resources_ref,
        "effective_resources": effective,
        "baseline_resources": baseline,
        "resource_rank": list(scene_resource_rank(effective, baseline)),
        "scratch": scratch,
        "selected_candidate_manifest_digest": selected_digest,
    }
    document["manifest_digest"] = _digest(document)
    return document

def _verify_campaign_run_reference(value):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "sha256", "canonical_digest", "campaign_digest",
    }:
        raise ValueError("campaign run reference fields are incomplete")
    path, _document, _raw, _canonical = _verify_json_reference(
        {key: value[key] for key in ("path", "sha256", "canonical_digest")},
        "campaign manifest",
    )
    campaign = load_scene_performance_campaign(path)
    if value["campaign_digest"] != campaign.campaign_digest:
        raise ValueError("run campaign digest mismatch")
    return campaign

def _verify_authorization_run_reference(
    value,
    *,
    campaign: VerifiedSceneCampaign,
    role: str,
    measurement_run_id: str,
):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "sha256", "canonical_digest", "authorization_digest",
        "execution_binding_digest",
    }:
        raise ValueError("authorization run reference fields are incomplete")
    path, _document, _raw, _canonical = _verify_json_reference(
        {key: value[key] for key in ("path", "sha256", "canonical_digest")},
        "scratch authorization",
    )
    authorization = load_scene_scratch_authorization(
        path,
        expected_campaign=campaign,
        expected_role=role,
        expected_measurement_run_id=measurement_run_id,
    )
    if (
        value["authorization_digest"] != authorization.authorization_digest
        or value["execution_binding_digest"]
        != authorization.execution_binding_digest
    ):
        raise ValueError("run authorization digest mismatch")
    return authorization

def _audit_scene_databases(
    *,
    campaign: VerifiedSceneCampaign,
    scratch_receipt: Path,
    expected_receipt_sha256: str,
    expected_file_ids: set[int],
    current_signature: str,
) -> dict:
    return audit_scene_scratch_databases(
        scratch_receipt=scratch_receipt,
        expected_receipt_sha256=expected_receipt_sha256,
        source_paths=campaign.source_store_map(),
        expected_file_ids=expected_file_ids,
        current_signature=current_signature,
    )

def load_scene_performance_run(path: Path) -> VerifiedSceneRun:
    """Reload one run and recompute HEAD, files, measurement, and three databases."""
    if not isinstance(path, Path):
        raise TypeError("run manifest must be a Path")
    path, _payload, document = _load_json_file(path, "run manifest")
    expected_keys = {
        "schema", "role", "measurement_run_id", "campaign", "repository",
        "artifact", "config", "input", "resources", "effective_resources",
        "baseline_resources", "resource_rank", "scratch",
        "selected_candidate_manifest_digest", "manifest_digest",
    }
    if not isinstance(document, Mapping) or set(document) != expected_keys:
        raise ValueError("run manifest fields are incomplete")
    if document["schema"] != RUN_SCHEMA:
        raise ValueError("run manifest schema is unsupported")
    manifest_digest = _digest_text(
        document["manifest_digest"], "run manifest digest"
    )
    if _digest_without(document, "manifest_digest") != manifest_digest:
        raise ValueError("run manifest digest mismatch")
    role = document["role"]
    if role not in {"baseline", "candidate", "final"}:
        raise ValueError("run role is invalid")
    run_id = _safe_id(document["measurement_run_id"], "measurement_run_id")
    campaign = _verify_campaign_run_reference(document["campaign"])

    repository = document["repository"]
    if not isinstance(repository, Mapping) or set(repository) != {
        "path", "device", "inode", "head",
    }:
        raise ValueError("repository identity fields are incomplete")
    repository_root, _ = _verify_directory_identity(
        {key: repository[key] for key in ("path", "device", "inode")},
        "repository root",
    )
    if (
        {key: repository[key] for key in ("path", "device", "inode")}
        != dict(campaign.document["repository_root"])
        or repository_root != campaign.repository_root
    ):
        raise ValueError("run repository does not match the campaign repository")
    actual_head = _git_head(repository_root)
    if repository["head"] != actual_head:
        raise ValueError("repository head drifted")
    _artifact_path, artifact_digest = _verify_binary_reference(
        document["artifact"], "artifact"
    )
    _config_path, _config_doc, config_sha256, config_digest = (
        _verify_json_reference(document["config"], "config")
    )
    _input_path, _input_doc, input_sha256, input_digest = (
        _verify_json_reference(document["input"], "input")
    )
    _resources_path, resources_document, resources_sha256, resources_digest = (
        _verify_json_reference(document["resources"], "resources")
    )
    effective = _resource_map(resources_document, "resources")
    if document["effective_resources"] != effective:
        raise ValueError("effective resources do not match the resources file")
    baseline = _resource_map(document["baseline_resources"], "baseline resources")
    rank = tuple(scene_resource_rank(effective, baseline))
    if tuple(document["resource_rank"]) != rank:
        raise ValueError("resource rank was not derived by formula")

    scratch = document["scratch"]
    if not isinstance(scratch, Mapping) or set(scratch) != {
        "authorization", "receipt", "evidence_directory",
        "measurement_evidence",
    }:
        raise ValueError("run scratch references are incomplete")
    authorization = _verify_authorization_run_reference(
        scratch["authorization"],
        campaign=campaign,
        role=role,
        measurement_run_id=run_id,
    )
    receipt_path, _receipt_document, receipt_sha256, _receipt_digest = (
        _verify_json_reference(scratch["receipt"], "scratch receipt")
    )
    receipt = load_scene_scratch_receipt(
        receipt_path,
        expected_sha256=receipt_sha256,
    )
    if receipt.measurement_run_id != run_id:
        raise ValueError("scratch receipt run ID mismatch")
    _crosscheck_receipt_bindings(
        receipt=receipt,
        campaign=campaign,
        authorization=authorization,
        authorization_reference=scratch["authorization"],
    )
    if (
        scratch["evidence_directory"]
        != receipt.document.get("evidence_directory_identity")
    ):
        raise ValueError("run and receipt evidence identities differ")
    run_root = receipt.run_root
    run_identity = (
        int(receipt.document["run_root"]["device"]),
        int(receipt.document["run_root"]["inode"]),
    )
    if path != receipt.manifest_path:
        raise ValueError("run manifest is not at the scratch receipt path")
    _inside(path, run_root, "run manifest")
    evidence_directory, _evidence_identity = (
        _verify_directory_identity_with_nlink(
            scratch["evidence_directory"], "scratch evidence directory"
        )
    )
    if evidence_directory != receipt.evidence_directory:
        raise ValueError("run evidence directory identity mismatch")
    measurement_reference = scratch["measurement_evidence"]
    if not isinstance(measurement_reference, Mapping) or set(
        measurement_reference
    ) != {"path", "sha256", "canonical_digest"}:
        raise ValueError("measurement evidence reference fields are incomplete")
    measurement_declared_path = Path(measurement_reference["path"])
    with acquire_stable_evidence_image(
        evidence_directory,
        {"measurement": measurement_declared_path},
    ) as evidence_image:
        held_measurement = evidence_image.json("measurement")
        expected_measurement_sha = _digest_text(
            measurement_reference["sha256"], "measurement evidence sha256"
        )
        expected_measurement_digest = _digest_text(
            measurement_reference["canonical_digest"],
            "measurement evidence canonical digest",
        )
        if held_measurement.sha256 != expected_measurement_sha:
            raise ValueError("measurement evidence sha256 mismatch")
        if held_measurement.canonical_digest != expected_measurement_digest:
            raise ValueError("measurement evidence canonical digest mismatch")
        measurement_path = held_measurement.path
        measurement = held_measurement.document
        _inside(measurement_path, evidence_directory, "scratch evidence")
        if os.path.samefile(receipt_path, measurement_path):
            raise ValueError("scratch evidence files must be physically distinct")

        if not isinstance(measurement, Mapping) or set(measurement) != {
            "schema", "measurement_start_monotonic", "measurement_end_monotonic",
            "windows", "monitor_snapshot", "failure_counts", "execution",
            "current_scene_signature",
        }:
            raise ValueError("measurement evidence fields are incomplete")
        if measurement["schema"] != MEASUREMENT_EVIDENCE_SCHEMA:
            raise ValueError("measurement evidence schema is unsupported")
        failures = measurement["failure_counts"]
        if not isinstance(failures, Mapping) or set(failures) != set(
            FAILURE_COUNT_KEYS
        ):
            raise ValueError("measurement failure counts are incomplete")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value != 0
            for value in failures.values()
        ):
            raise ValueError("measurement failure counts must all be zero")
        scheduled = _measurement_scheduled_ids(measurement)
        consumed = len(scheduled)
        completed = len(scheduled)
        _require_exact_execution_sequence(receipt, scheduled, measurement)
        committed = _require_campaign_execution_prefix(receipt, campaign)
        _require_execution_contract(
            receipt,
            campaign=campaign,
            repository_head=actual_head,
            artifact_digest=artifact_digest,
            config_sha256=config_sha256,
            config_digest=config_digest,
            effective_resources=effective,
        )
        current_signature = measurement["current_scene_signature"]
        if not isinstance(current_signature, str) or not current_signature:
            raise ValueError("current Scene signature is required")
        aggregate_audit = _audit_scene_databases(
            campaign=campaign,
            scratch_receipt=receipt_path,
            expected_receipt_sha256=receipt_sha256,
            expected_file_ids=set(committed),
            current_signature=current_signature,
        )
        summary = finalize_scene_measurement(
            windows=measurement["windows"],
            measurement_start_monotonic=measurement["measurement_start_monotonic"],
            measurement_end_monotonic=measurement["measurement_end_monotonic"],
            monitor_snapshot=measurement["monitor_snapshot"],
            aggregate_audit=aggregate_audit,
            role=role,
        )
        measured_completed = sum(
            int(window["counts"]["completed_items"])
            for window in measurement["windows"]
        )
        if measured_completed != completed:
            raise ValueError("measurement windows and completed item count differ")
        selected_digest = document["selected_candidate_manifest_digest"]
        if role == "final":
            selected_digest = _digest_text(
                selected_digest, "selected candidate manifest digest"
            )
        elif selected_digest is not None:
            raise ValueError("non-final run binds a selected candidate")
        return VerifiedSceneRun(
            path=path,
            role=role,
            measurement_run_id=run_id,
            manifest_digest=manifest_digest,
            campaign=campaign,
            repository_head=actual_head,
            artifact_digest=artifact_digest,
            config_sha256=config_sha256,
            config_digest=config_digest,
            input_sha256=input_sha256,
            input_digest=input_digest,
            resources_sha256=resources_sha256,
            resources_digest=resources_digest,
            effective_resources=tuple(
                (key, effective[key]) for key in RESOURCE_KEYS
            ),
            baseline_resources=tuple(
                (key, baseline[key]) for key in RESOURCE_KEYS
            ),
            resource_rank=rank,
            run_root=run_root,
            run_root_identity=run_identity,
            measurement_status=str(summary["status"]),
            median_items_per_second=float(summary["median_items_per_second"]),
            both_idle_samples=int(summary["both_idle_samples"]),
            current_scene_signature=current_signature,
            selected_candidate_manifest_digest=selected_digest,
        )

def compare_scene_performance_manifests(
    *,
    baseline_manifest: Path,
    candidate_manifests: Sequence[Path],
    final_manifest: Path,
) -> dict:
    """Reload all manifests, choose one candidate, and verify its final rerun."""
    if not isinstance(baseline_manifest, Path) or not isinstance(
        final_manifest, Path
    ):
        raise TypeError("baseline and final manifests must be Path objects")
    if not isinstance(candidate_manifests, Sequence) or isinstance(
        candidate_manifests, (str, bytes)
    ):
        raise TypeError("candidate manifests must be a sequence of Path objects")
    if not 1 <= len(candidate_manifests) <= 2:
        raise ValueError("one or two candidate manifests are required")
    if any(not isinstance(value, Path) for value in candidate_manifests):
        raise TypeError("candidate manifests must be Path objects")
    baseline = load_scene_performance_run(baseline_manifest)
    candidates = [
        load_scene_performance_run(value) for value in candidate_manifests
    ]
    final = load_scene_performance_run(final_manifest)
    if baseline.role != "baseline" or final.role != "final" or any(
        candidate.role != "candidate" for candidate in candidates
    ):
        raise ValueError("performance manifest roles are invalid")
    runs = [baseline, *candidates, final]
    for field, values in (
        ("run IDs", [run.measurement_run_id for run in runs]),
        ("manifest digests", [run.manifest_digest for run in runs]),
    ):
        if len(values) != len(set(values)):
            raise ValueError(f"performance {field} must be unique")
    for index, left in enumerate(runs):
        for right in runs[index + 1:]:
            if (
                left.run_root_identity == right.run_root_identity
                or os.path.samefile(left.run_root, right.run_root)
            ):
                raise ValueError("performance physical run roots must be unique")
    if any(
        run.campaign.campaign_digest != baseline.campaign.campaign_digest
        or run.input_sha256 != baseline.input_sha256
        or run.input_digest != baseline.input_digest
        or run.current_scene_signature != baseline.current_scene_signature
        or run.baseline_resources != baseline.baseline_resources
        for run in runs[1:]
    ):
        raise ValueError("performance shared campaign or input binding drifted")
    if baseline.effective_resources != baseline.baseline_resources:
        raise ValueError("baseline effective resources are not the fixed baseline")
    seen_material = set()
    qualifying = []
    for candidate in candidates:
        material = (
            candidate.repository_head,
            candidate.artifact_digest,
            candidate.config_digest,
            candidate.effective_resources,
        )
        if material in seen_material:
            raise ValueError("candidate manifests must be materially different")
        seen_material.add(material)
        if candidate.median_items_per_second > baseline.median_items_per_second:
            qualifying.append(candidate)
    if not qualifying:
        raise RuntimeError("needs_judgment: no candidate is faster than baseline")
    selected = min(
        qualifying,
        key=lambda run: (
            run.resource_rank,
            -run.median_items_per_second,
            run.artifact_digest,
        ),
    )
    if final.selected_candidate_manifest_digest != selected.manifest_digest:
        raise ValueError("final run did not bind the selected candidate")
    for label, actual, expected in (
        ("head", final.repository_head, selected.repository_head),
        ("artifact", final.artifact_digest, selected.artifact_digest),
        ("config", final.config_sha256, selected.config_sha256),
        ("config", final.config_digest, selected.config_digest),
        ("input", final.input_sha256, selected.input_sha256),
        ("input", final.input_digest, selected.input_digest),
        ("resources", final.resources_sha256, selected.resources_sha256),
        ("resources", final.resources_digest, selected.resources_digest),
        ("effective resources", final.effective_resources, selected.effective_resources),
        ("resource rank", final.resource_rank, selected.resource_rank),
    ):
        if actual != expected:
            raise ValueError(f"final run {label} differs from selected candidate")
    if final.median_items_per_second <= baseline.median_items_per_second:
        raise RuntimeError("needs_judgment: final run regressed to baseline")
    return {
        "schema": "scene_performance_comparison.v1",
        "status": "passed",
        "baseline_run_id": baseline.measurement_run_id,
        "selected_candidate_run_id": selected.measurement_run_id,
        "final_run_id": final.measurement_run_id,
        "baseline_measurement_status": baseline.measurement_status,
        "baseline_both_idle_samples": baseline.both_idle_samples,
        "baseline_median_items_per_second": baseline.median_items_per_second,
        "candidate_median_items_per_second": selected.median_items_per_second,
        "final_median_items_per_second": final.median_items_per_second,
        "selected_resource_rank": list(selected.resource_rank),
        "selected_candidate_manifest_digest": selected.manifest_digest,
    }
