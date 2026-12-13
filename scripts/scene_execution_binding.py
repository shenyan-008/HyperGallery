# PURPOSE: Bind one held Scene execution chain to a scratch receipt and its held signature database.
# WHEN: Validate a sealed Scene scratch receipt before accepting database or performance evidence.
# MAINTAIN: Keep arm, batches, seal, authorization, aggregate fence, and signature identity exact.
# DO NOT: Open databases by path, mutate evidence, accept empty execution, or weaken held-handle leases.
"""Held-evidence Scene execution binding for scratch receipts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from scripts.stable_evidence_image import acquire_stable_evidence_image


SCENE_EXECUTION_RESOURCE_KEYS = (
    "source_read_workers",
    "source_prefetch_files",
    "source_prefetch_mb",
    "remote_queue_depth",
    "scene_batch_size",
    "worker_max_concurrent",
)
_AGGREGATE_SOURCES = ("wd", "ram", "scene", "user")


def _digest_text(value, label):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def normalize_scene_execution_contract(value):
    """Return the exact immutable code/artifact/config/model/resource arm."""
    expected = {
        "repository_head",
        "artifact_digest",
        "config_sha256",
        "config_digest",
        "worker_model_digest",
        "effective_resources",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("Scene execution contract fields are incomplete")
    head = value["repository_head"]
    if (
        not isinstance(head, str)
        or len(head) not in {40, 64}
        or any(character not in "0123456789abcdef" for character in head)
    ):
        raise ValueError("Scene execution repository HEAD is invalid")
    resources = value["effective_resources"]
    if (
        not isinstance(resources, Mapping)
        or set(resources) != set(SCENE_EXECUTION_RESOURCE_KEYS)
    ):
        raise ValueError("Scene execution resources are incomplete")
    normalized_resources = {}
    for key in SCENE_EXECUTION_RESOURCE_KEYS:
        item = resources[key]
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(
                f"Scene execution resource {key} must be a positive integer"
            )
        normalized_resources[key] = item
    return {
        "repository_head": head,
        "artifact_digest": _digest_text(
            value["artifact_digest"], "Scene execution artifact digest"
        ),
        "config_sha256": _digest_text(
            value["config_sha256"], "Scene execution config sha256"
        ),
        "config_digest": _digest_text(
            value["config_digest"], "Scene execution config digest"
        ),
        "worker_model_digest": _digest_text(
            value["worker_model_digest"], "Scene execution model digest"
        ),
        "effective_resources": normalized_resources,
    }


def _nonnegative_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class SceneAggregateFence:
    initial: tuple[tuple[str, int, int, int], ...]
    final: tuple[tuple[str, int, int, int], ...]

    @classmethod
    def from_value(cls, value):
        if isinstance(value, cls):
            value = value.to_document()
        if not isinstance(value, Mapping) or set(value) != {"initial", "final"}:
            raise ValueError("aggregate fence fields are incomplete")

        def stage(document, label):
            if (
                not isinstance(document, Mapping)
                or set(document) != set(_AGGREGATE_SOURCES)
            ):
                raise ValueError(
                    f"aggregate fence {label} sources are incomplete"
                )
            result = []
            for source in _AGGREGATE_SOURCES:
                entry = document[source]
                if not isinstance(entry, Mapping) or set(entry) != {
                    "source_generation",
                    "applied_generation",
                    "pending_generations",
                }:
                    raise ValueError(
                        f"aggregate fence {label} {source} fields are incomplete"
                    )
                source_generation = _nonnegative_int(
                    entry["source_generation"],
                    f"aggregate fence {label} {source} source_generation",
                )
                applied_generation = _nonnegative_int(
                    entry["applied_generation"],
                    f"aggregate fence {label} {source} applied_generation",
                )
                pending = _nonnegative_int(
                    entry["pending_generations"],
                    f"aggregate fence {label} {source} pending_generations",
                )
                if pending != 0 or source_generation != applied_generation:
                    raise ValueError(
                        "aggregate fence must be fully drained at both boundaries"
                    )
                result.append(
                    (source, source_generation, applied_generation, pending)
                )
            return tuple(result)

        initial = stage(value["initial"], "initial")
        final = stage(value["final"], "final")
        initial_map = {entry[0]: entry[1:] for entry in initial}
        final_map = {entry[0]: entry[1:] for entry in final}
        for source in ("wd", "ram", "user"):
            if initial_map[source] != final_map[source]:
                raise ValueError(
                    f"aggregate fence {source} changed during Scene execution"
                )
        if final_map["scene"][0] < initial_map["scene"][0]:
            raise ValueError("aggregate fence Scene generation moved backwards")
        return cls(initial=initial, final=final)

    def to_document(self):
        def stage(values):
            return {
                source: {
                    "source_generation": source_generation,
                    "applied_generation": applied_generation,
                    "pending_generations": pending,
                }
                for source, source_generation, applied_generation, pending in values
            }

        return {"initial": stage(self.initial), "final": stage(self.final)}

    @property
    def initial_scene_generation(self):
        return dict(
            (source, source_generation)
            for source, source_generation, _applied, _pending in self.initial
        )["scene"]

    @property
    def final_scene_generation(self):
        return dict(
            (source, source_generation)
            for source, source_generation, _applied, _pending in self.final
        )["scene"]


def validate_scene_execution_batch_document(
    document,
    *,
    sequence,
    previous_digest,
    bindings,
    verify_signature_path=True,
):
    from scripts import scene_execution_receipt as receipt

    expected_keys = {
        "schema", "seq", "prev_digest", "phase", "commit_monotonic",
        "file_ids", "file_ids_digest", "row_count", "signature",
        "generation", "change_payload_digest", "signature_checkpoint",
        "authorization_digest", "campaign_digest",
        "execution_binding_digest", "execution_contract_digest",
        "batch_digest",
    }
    if (
        not isinstance(document, Mapping)
        or set(document) != expected_keys
        or document["schema"] != receipt.BATCH_SCHEMA
    ):
        raise ValueError("Scene execution batch fields are incomplete")
    batch_digest = receipt._digest_text(
        document["batch_digest"], "batch_digest"
    )
    unsigned = dict(document)
    unsigned.pop("batch_digest")
    if receipt._digest(unsigned) != batch_digest:
        raise ValueError("Scene execution batch digest mismatch")
    file_ids = receipt._file_ids(document["file_ids"], "batch file_ids")
    file_ids_digest = receipt._digest_text(
        document["file_ids_digest"], "batch file_ids_digest"
    )
    row_count = receipt._positive_int(document["row_count"], "row_count")
    generation = receipt._positive_int(document["generation"], "generation")
    change_digest = receipt._digest_text(
        document["change_payload_digest"], "change_payload_digest"
    )
    if change_digest != receipt.scene_change_payload_digest(file_ids):
        raise ValueError("Scene execution batch change payload digest mismatch")
    if not isinstance(document["signature"], str) or not document["signature"]:
        raise ValueError("Scene execution batch signature is invalid")
    checkpoint = receipt._signature_checkpoint(
        document["signature_checkpoint"],
        verify_path=verify_signature_path,
    )
    phase = document["phase"]
    if phase not in receipt._PHASES:
        raise ValueError("Scene execution batch phase is invalid")
    commit_monotonic = receipt._finite_monotonic(
        document["commit_monotonic"], "commit_monotonic"
    )
    if (
        receipt._positive_int(document["seq"], "seq") != sequence
        or document["prev_digest"] != previous_digest
        or file_ids_digest != receipt._digest(file_ids)
        or row_count != 25 * len(file_ids)
    ):
        raise ValueError("Scene execution batch chain mismatch")
    for key, expected_value in bindings.items():
        if document[key] != expected_value:
            raise ValueError(f"Scene execution batch {key} mismatch")
    return (
        file_ids,
        batch_digest,
        generation,
        checkpoint,
        phase,
        commit_monotonic,
    )


def validate_scene_execution_seal_document(document, bindings):
    from scripts import scene_execution_receipt as receipt

    expected_keys = {
        "schema", "batch_count", "first_batch_digest",
        "last_batch_digest", "committed_file_ids",
        "committed_file_ids_digest", "expected_file_ids_digest",
        "phase_order", "phase_batch_sequences", "phase_file_ids",
        "phase_file_ids_digest", "aggregate_fence",
        "authorization_digest", "campaign_digest",
        "execution_binding_digest", "execution_contract_digest",
        "seal_digest",
    }
    if (
        not isinstance(document, Mapping)
        or set(document) != expected_keys
        or document["schema"] != receipt.SEAL_SCHEMA
    ):
        raise ValueError("Scene execution seal fields are incomplete")
    seal_digest = receipt._digest_text(document["seal_digest"], "seal_digest")
    unsigned = dict(document)
    unsigned.pop("seal_digest")
    if receipt._digest(unsigned) != seal_digest:
        raise ValueError("Scene execution seal digest mismatch")
    batch_count = receipt._positive_int(document["batch_count"], "batch_count")
    receipt._digest_text(
        document["first_batch_digest"], "first_batch_digest"
    )
    receipt._digest_text(document["last_batch_digest"], "last_batch_digest")
    committed = receipt._file_ids(
        document["committed_file_ids"], "committed_file_ids"
    )
    committed_digest = receipt._digest_text(
        document["committed_file_ids_digest"],
        "committed_file_ids_digest",
    )
    receipt._digest_text(
        document["expected_file_ids_digest"], "expected_file_ids_digest"
    )
    if committed_digest != receipt._digest(committed):
        raise ValueError("Scene execution seal file ID digest mismatch")
    if tuple(document["phase_order"]) != receipt._PHASES:
        raise ValueError("Scene execution phase order mismatch")
    sequences = document["phase_batch_sequences"]
    file_ids = document["phase_file_ids"]
    digests = document["phase_file_ids_digest"]
    if any(
        not isinstance(value, Mapping)
        or set(value) != set(receipt._PHASES)
        for value in (sequences, file_ids, digests)
    ):
        raise ValueError("Scene execution phase subsequences are incomplete")
    normalized_sequences = {}
    normalized_file_ids = {}
    for phase in receipt._PHASES:
        normalized_sequences[phase] = tuple(
            receipt._positive_int(value, f"{phase} batch sequence")
            for value in sequences[phase]
        )
        phase_values = file_ids[phase]
        normalized_file_ids[phase] = (
            ()
            if phase == "drain" and phase_values == []
            else receipt._file_ids(phase_values, f"{phase} file_ids")
        )
        if phase != "drain" and not normalized_sequences[phase]:
            raise ValueError(
                f"Scene execution {phase} requires a committed batch"
            )
        if bool(normalized_sequences[phase]) != bool(
            normalized_file_ids[phase]
        ):
            raise ValueError(
                f"Scene execution {phase} batch and file sequences differ"
            )
        phase_digest = receipt._digest_text(
            digests[phase], f"{phase} file_ids digest"
        )
        if phase_digest != receipt._digest(normalized_file_ids[phase]):
            raise ValueError(
                f"Scene execution {phase} file ID digest mismatch"
            )
    flattened_sequences = tuple(
        sequence
        for phase in receipt._PHASES
        for sequence in normalized_sequences[phase]
    )
    if flattened_sequences != tuple(range(1, batch_count + 1)):
        raise ValueError("Scene execution phase batch sequence mismatch")
    flattened_file_ids = tuple(
        file_id
        for phase in receipt._PHASES
        for file_id in normalized_file_ids[phase]
    )
    if flattened_file_ids != committed:
        raise ValueError("Scene execution phase file ID sequence mismatch")
    for key, expected_value in bindings.items():
        if document[key] != expected_value:
            raise ValueError(f"Scene execution seal {key} mismatch")
    return (
        batch_count,
        committed,
        SceneAggregateFence.from_value(document["aggregate_fence"]),
        normalized_sequences,
        normalized_file_ids,
    )


def load_bound_scene_execution_receipt(receipt, audit_set):
    """Validate execution evidence while the caller holds every database."""
    from scripts.scene_execution_receipt import (
        load_scene_execution_receipt,
    )

    image = audit_set.image("signatures")
    reference = receipt.output_references["scene_signature_database"]
    actual = (
        image.path,
        image.device,
        image.inode,
        image.size_bytes,
        image.nlink,
        image.sha256,
    )
    expected = (
        Path(reference["path"]),
        int(reference["device"]),
        int(reference["inode"]),
        int(reference["size_bytes"]),
        int(reference["nlink"]),
        reference["sha256"],
    )
    if actual != expected:
        raise RuntimeError(
            "SQLite audit image is not receipt-bound: signatures"
        )

    execution_reference = receipt.execution_reference
    authorization = receipt.authorization
    if (
        execution_reference["execution_binding_digest"]
        != authorization.execution_binding_digest
    ):
        raise ValueError("scratch execution binding digest mismatch")
    evidence = receipt.evidence_directory
    seal_path = Path(execution_reference["path"])
    with acquire_stable_evidence_image(
        evidence,
        {"execution_seal_probe": seal_path},
    ) as execution_probe:
        held_seal = execution_probe.json("execution_seal_probe")
        if (
            held_seal.sha256 != execution_reference["sha256"]
            or held_seal.canonical_digest
            != execution_reference["canonical_digest"]
        ):
            raise ValueError("scratch execution seal content mismatch")
        seal_document = held_seal.document
        if not isinstance(seal_document, dict):
            raise ValueError("scratch execution seal is not an object")
        batch_count = seal_document.get("batch_count")
        if (
            isinstance(batch_count, bool)
            or not isinstance(batch_count, int)
            or batch_count <= 0
        ):
            raise ValueError("scratch execution batch count is invalid")

    arm_label = "execution_arm"
    seal_label = "execution_seal"
    batch_labels = tuple(
        f"execution_batch_{sequence:06d}"
        for sequence in range(1, batch_count + 1)
    )
    execution_files = {
        arm_label: evidence / "scene-execution-arm.json",
        seal_label: seal_path,
        **{
            label: evidence / f"scene-execution-batch-{sequence:06d}.json"
            for sequence, label in enumerate(batch_labels, start=1)
        },
    }
    with acquire_stable_evidence_image(
        evidence,
        execution_files,
    ) as execution_image:
        held_seal = execution_image.json(seal_label)
        if (
            held_seal.sha256 != execution_reference["sha256"]
            or held_seal.canonical_digest
            != execution_reference["canonical_digest"]
        ):
            raise ValueError("scratch execution seal changed")
        execution = load_scene_execution_receipt(
            execution_image,
            arm_label=arm_label,
            seal_label=seal_label,
            batch_labels=batch_labels,
            signature_audit_set=audit_set,
            signature_label="signatures",
            expected_authorization_digest=(
                authorization.authorization_digest
            ),
            expected_campaign_digest=authorization.campaign_digest,
            expected_execution_binding_digest=(
                authorization.execution_binding_digest
            ),
        )
    if (
        execution.document["seal_digest"]
        != execution_reference["seal_digest"]
        or execution.execution_binding_digest
        != execution_reference["execution_binding_digest"]
    ):
        raise ValueError("scratch execution receipt digest mismatch")
    if (
        execution.document["expected_file_ids_digest"]
        != authorization.target_digest
    ):
        raise ValueError(
            "scratch execution arm does not bind the complete campaign target"
        )
    if execution.signature_database != receipt.scene_signature_database:
        raise ValueError(
            "scratch execution receipt binds another signature database"
        )
    execution_final = execution.aggregate_fence.to_document()["final"]
    final_sources = receipt.document["final_drain"]["sources"]
    final_fence = {
        source: {
            "source_generation": value.get("source_generation"),
            "applied_generation": value.get("applied_generation"),
            "pending_generations": value.get("pending_generations"),
        }
        for source, value in final_sources.items()
        if isinstance(value, dict)
    }
    if final_fence != execution_final:
        raise ValueError(
            "scratch receipt final drain differs from execution fence"
        )
    return replace(receipt, execution_receipt=execution)
