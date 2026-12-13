# PURPOSE: Record canonical hash-chained receipts for committed Scene scratch batches.
# WHEN: Bind explicit Scene tag and signature commits to one authorized campaign run.
# MAINTAIN: Write every arm, batch, and seal document exclusively with canonical JSON and fsync.
# DO NOT: Open databases, infer media, overwrite evidence, or accept an empty/noncontiguous prefix.
"""Fail-closed Scene execution receipt recorder."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scripts.scene_execution_binding import (
    SceneAggregateFence,
    normalize_scene_execution_contract,
    validate_scene_execution_batch_document,
    validate_scene_execution_seal_document,
)


ARM_SCHEMA = "scene_execution_arm.v2"
BATCH_SCHEMA = "scene_execution_batch.v2"
SEAL_SCHEMA = "scene_execution_seal.v2"
_ARM_NAME = "scene-execution-arm.json"
_BATCH_PREFIX = "scene-execution-batch-"
_SEAL_NAME = "scene-execution-seal.json"
_CHANGE_PART_MAX_IDS = 4096
_PHASES = ("warmup", "measurement", "drain")


def canonical_bytes(value) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ValueError("Scene execution receipt is not canonical JSON") from exc


def _digest(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _digest_text(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _positive_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _positive_float(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{label} must be a finite positive number")
    return result


def _finite_monotonic(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite nonnegative number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return result


def _file_ids(values, label: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{label} must be a sequence")
    result = tuple(_positive_int(value, label) for value in values)
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result


def scene_change_payload_digest(file_ids) -> str:
    """Return the v1 digest of the persisted Scene replace-files payload."""
    normalized = _file_ids(file_ids, "change payload file_ids")
    if len(set(normalized)) != len(normalized):
        raise ValueError("change payload file_ids must not contain duplicates")
    normalized = tuple(sorted(normalized))
    parts = [
        {
            "source": "scene",
            "file_ids": list(
                normalized[offset:offset + _CHANGE_PART_MAX_IDS]
            ),
            "tag_ids": [],
        }
        for offset in range(0, len(normalized), _CHANGE_PART_MAX_IDS)
    ]
    return _digest({"kind": "replace_files", "parts": parts})


def _has_link_component(path: Path) -> bool:
    probe = path
    while probe != probe.parent:
        if probe.exists() and (
            probe.is_symlink()
            or bool(getattr(probe, "is_junction", lambda: False)())
        ):
            return True
        probe = probe.parent
    return False


def _evidence_directory(value) -> Path:
    raw = Path(os.fspath(value))
    if not raw.is_absolute():
        raise ValueError("evidence_directory must be absolute")
    raw = Path(os.path.abspath(raw))
    if _has_link_component(raw):
        raise ValueError("evidence_directory contains a symlink or junction")
    if not raw.is_dir():
        raise FileNotFoundError(f"evidence_directory does not exist: {raw}")
    return Path(os.path.realpath(raw))


def _regular_file(value, label: str) -> tuple[Path, int, int]:
    raw = Path(os.fspath(value))
    if not raw.is_absolute():
        raise ValueError(f"{label} must be absolute")
    raw = Path(os.path.abspath(raw))
    if _has_link_component(raw):
        raise ValueError(f"{label} contains a symlink or junction")
    if not raw.is_file():
        raise FileNotFoundError(f"{label} does not exist: {raw}")
    path = Path(os.path.realpath(raw))
    details = path.stat()
    return path, int(details.st_dev), int(details.st_ino)


def _signature_checkpoint(value, *, verify_path=True) -> dict:
    expected = {"database_path", "device", "inode", "updated_at"}
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("signature checkpoint fields are incomplete")
    raw_path = Path(os.fspath(value["database_path"]))
    if not raw_path.is_absolute():
        raise ValueError("signature checkpoint database must be absolute")
    path = Path(os.path.abspath(raw_path))
    if (
        isinstance(value["device"], bool)
        or not isinstance(value["device"], int)
        or isinstance(value["inode"], bool)
        or not isinstance(value["inode"], int)
    ):
        raise ValueError("signature checkpoint database identity mismatch")
    device, inode = value["device"], value["inode"]
    if verify_path:
        path, current_device, current_inode = _regular_file(
            path, "signature checkpoint database"
        )
        if (device, inode) != (current_device, current_inode):
            raise ValueError("signature checkpoint database identity mismatch")
    return {
        "database_path": str(path),
        "device": device,
        "inode": inode,
        "updated_at": _positive_float(
            value["updated_at"], "signature checkpoint updated_at"
        ),
    }


@dataclass(frozen=True)
class VerifiedSceneExecutionReceipt:
    seal_path: Path
    evidence_directory: Path
    batch_paths: tuple[Path, ...]
    batches: tuple[Mapping, ...]
    committed_file_ids: tuple[int, ...]
    phase_file_ids: tuple[tuple[str, tuple[int, ...]], ...]
    execution_contract: Mapping
    signature_database: Path
    authorization_digest: str
    campaign_digest: str
    execution_binding_digest: str
    aggregate_fence: SceneAggregateFence
    document: dict

    @property
    def measurement_file_ids(self) -> tuple[int, ...]:
        return dict(self.phase_file_ids)["measurement"]


def _exclusive_document(path: Path, document: Mapping) -> None:
    payload = canonical_bytes(document) + b"\n"
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _duplicate_rejecting_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate Scene execution receipt key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite Scene execution receipt value: {value}")


def _load_canonical_document(path: Path, label: str) -> dict:
    payload = path.read_bytes()
    try:
        document = json.loads(
            payload.decode("ascii"),
            object_pairs_hook=_duplicate_rejecting_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not strict JSON") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be a JSON object")
    if payload != canonical_bytes(document) + b"\n":
        raise ValueError(f"{label} is not canonical JSON")
    return document


def _validate_arm_document(document, bindings):
    expected_keys = {
        "schema",
        "expected_file_ids",
        "expected_file_ids_digest",
        "execution_contract",
        "execution_contract_digest",
        "authorization_digest",
        "campaign_digest",
        "execution_binding_digest",
        "arm_digest",
    }
    if set(document) != expected_keys or document["schema"] != ARM_SCHEMA:
        raise ValueError("Scene execution arm fields are incomplete")
    arm_digest = _digest_text(document["arm_digest"], "arm_digest")
    unsigned = dict(document)
    unsigned.pop("arm_digest")
    if _digest(unsigned) != arm_digest:
        raise ValueError("Scene execution arm digest mismatch")
    expected_file_ids = _file_ids(
        document["expected_file_ids"], "expected_file_ids"
    )
    expected_digest = _digest_text(
        document["expected_file_ids_digest"], "expected_file_ids_digest"
    )
    if expected_digest != _digest(expected_file_ids):
        raise ValueError("Scene execution arm file ID digest mismatch")
    contract = normalize_scene_execution_contract(
        document["execution_contract"]
    )
    contract_digest = _digest_text(
        document["execution_contract_digest"],
        "execution_contract_digest",
    )
    if contract_digest != _digest(contract):
        raise ValueError("Scene execution contract digest mismatch")
    for key, expected_value in bindings.items():
        if document[key] != expected_value:
            raise ValueError(f"Scene execution arm {key} mismatch")
    return expected_file_ids, contract, contract_digest


def _batch_signature_expectations(
    batches,
    *,
    verify_signature_paths=True,
) -> tuple[Path, int, int, dict[int, tuple[str, float]]]:
    database_identity = None
    expected = {}
    for batch in batches:
        checkpoint = _signature_checkpoint(
            batch["signature_checkpoint"],
            verify_path=verify_signature_paths,
        )
        identity = (
            Path(checkpoint["database_path"]),
            checkpoint["device"],
            checkpoint["inode"],
        )
        if database_identity is None:
            database_identity = identity
        elif identity != database_identity:
            raise ValueError(
                "Scene execution batches use different signature databases"
            )
        for file_id in batch["file_ids"]:
            expected[int(file_id)] = (
                batch["signature"],
                checkpoint["updated_at"],
            )
    if database_identity is None or not expected:
        raise ValueError("Scene execution has no signature checkpoint")
    path, device, inode = database_identity
    return path, device, inode, expected


def _verify_signature_database(
    batches,
    signature_audit_set,
    signature_label,
) -> Path:
    if not isinstance(signature_label, str) or not signature_label:
        raise ValueError("signature audit label must be nonempty")
    path, device, inode, expected = _batch_signature_expectations(
        batches,
        verify_signature_paths=False,
    )
    image = signature_audit_set.image(signature_label)
    if (
        not isinstance(image.path, Path)
        or image.path != path
        or image.device != device
        or image.inode != inode
    ):
        raise ValueError("signature checkpoint database identity mismatch")
    observed = {}
    connection = signature_audit_set.connect(signature_label)
    try:
        file_ids = sorted(expected)
        for offset in range(0, len(file_ids), 400):
            chunk = file_ids[offset:offset + 400]
            placeholders = ",".join("?" for _file_id in chunk)
            rows = connection.execute(
                "SELECT file_id,signature,updated_at FROM artifact_sig "
                f"WHERE dimension='scene' AND file_id IN ({placeholders})",
                chunk,
            ).fetchall()
            for file_id, signature, updated_at in rows:
                file_id = _positive_int(
                    file_id, "signature checkpoint file_id"
                )
                if file_id in observed:
                    raise ValueError(
                        "signature checkpoint contains duplicate Scene rows"
                    )
                observed[file_id] = (
                    signature,
                    _positive_float(
                        updated_at, "signature checkpoint updated_at"
                    ),
                )
    finally:
        connection.close()
    if observed != expected:
        raise ValueError(
            "signature checkpoint does not match the last committed Scene batch"
        )
    return image.path


class SceneExecutionRecorder:
    """Write and seal one immutable chain of committed Scene batches."""

    def __init__(
        self,
        *,
        evidence_directory,
        authorization_digest,
        campaign_digest,
        execution_binding_digest,
    ):
        self.evidence_directory = _evidence_directory(evidence_directory)
        self.authorization_digest = _digest_text(
            authorization_digest, "authorization_digest"
        )
        self.campaign_digest = _digest_text(campaign_digest, "campaign_digest")
        self.execution_binding_digest = _digest_text(
            execution_binding_digest, "execution_binding_digest"
        )
        self._lock = threading.Lock()
        self._expected_file_ids: tuple[int, ...] | None = None
        self._batch_paths: list[Path] = []
        self._batch_documents: list[dict] = []
        self._last_batch_digest: str | None = None
        self._last_generation: int | None = None
        self._last_commit_monotonic: float | None = None
        self._measurement_end_monotonic: float | None = None
        self._execution_contract: dict | None = None
        self._phase: str | None = None
        self._phase_batch_sequences = {phase: [] for phase in _PHASES}
        self._phase_file_ids = {phase: [] for phase in _PHASES}
        self._sealed = False

    def _bindings(self) -> dict:
        return {
            "authorization_digest": self.authorization_digest,
            "campaign_digest": self.campaign_digest,
            "execution_binding_digest": self.execution_binding_digest,
        }

    def arm(self, expected_file_ids, *, execution_contract) -> dict:
        expected = _file_ids(expected_file_ids, "expected_file_ids")
        contract = normalize_scene_execution_contract(execution_contract)
        with self._lock:
            if self._expected_file_ids is not None:
                raise RuntimeError("Scene execution recorder is already armed")
            document = {
                "schema": ARM_SCHEMA,
                "expected_file_ids": list(expected),
                "expected_file_ids_digest": _digest(expected),
                "execution_contract": contract,
                "execution_contract_digest": _digest(contract),
                **self._bindings(),
            }
            document["arm_digest"] = _digest(document)
            _exclusive_document(
                self.evidence_directory / _ARM_NAME,
                document,
            )
            self._expected_file_ids = expected
            self._execution_contract = contract
            return dict(document)

    def begin_phase(self, phase) -> dict:
        if phase not in _PHASES:
            raise ValueError("Scene execution phase is invalid")
        with self._lock:
            if self._expected_file_ids is None:
                raise RuntimeError("Scene execution recorder is not armed")
            if self._sealed:
                raise RuntimeError("Scene execution recorder is already sealed")
            expected_index = 0 if self._phase is None else (
                _PHASES.index(self._phase) + 1
            )
            if expected_index >= len(_PHASES) or phase != _PHASES[expected_index]:
                raise ValueError(
                    "Scene execution phases must be warmup, measurement, drain"
                )
            if (
                self._phase is not None
                and not self._phase_batch_sequences[self._phase]
            ):
                raise ValueError(
                    "Scene execution phase transition requires a committed batch"
                )
            self._phase = phase
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict:
        if self._expected_file_ids is None:
            raise RuntimeError("Scene execution recorder is not armed")
        return {
            "phase": self._phase,
            "committed_file_ids": tuple(
                file_id
                for phase in _PHASES
                for file_id in self._phase_file_ids[phase]
            ),
            "phase_file_ids": {
                phase: tuple(self._phase_file_ids[phase])
                for phase in _PHASES
            },
            "expected_file_ids_digest": _digest(
                self._expected_file_ids
            ),
            "execution_contract_digest": _digest(
                self._execution_contract
            ),
        }

    def snapshot(self) -> dict:
        """Return the current ordered execution boundary without sealing it."""
        with self._lock:
            return self._snapshot_locked()

    def batch_snapshot(self) -> tuple[dict, ...]:
        """Return detached copies of batches whose receipt files were fsynced."""
        with self._lock:
            return tuple(copy.deepcopy(self._batch_documents))

    def set_measurement_end_monotonic(self, value) -> float:
        """Bind the exact fixed-rate end before entering measurement."""
        boundary = _finite_monotonic(value, "measurement_end_monotonic")
        with self._lock:
            if self._sealed:
                raise RuntimeError("Scene execution recorder is already sealed")
            if self._phase != "warmup" or not self._phase_batch_sequences["warmup"]:
                raise RuntimeError(
                    "Scene measurement end requires a committed warmup phase"
                )
            if self._measurement_end_monotonic is not None:
                raise RuntimeError("Scene measurement end is already bound")
            if (
                self._last_commit_monotonic is not None
                and boundary <= self._last_commit_monotonic
            ):
                raise ValueError(
                    "Scene measurement end must follow the warmup commit"
                )
            self._measurement_end_monotonic = boundary
            return boundary

    def record_committed_batch(
        self,
        *,
        file_ids,
        row_count,
        signature,
        generation,
        change_payload_digest,
        signature_checkpoint,
    ) -> dict:
        committed = _file_ids(file_ids, "committed file_ids")
        rows = _positive_int(row_count, "row_count")
        if rows != 25 * len(committed):
            raise ValueError("row_count must equal 25 times the committed item count")
        if not isinstance(signature, str) or not signature:
            raise ValueError("signature must be a nonempty string")
        generation = _positive_int(generation, "generation")
        change_payload_digest = _digest_text(
            change_payload_digest, "change_payload_digest"
        )
        if change_payload_digest != scene_change_payload_digest(committed):
            raise ValueError(
                "Scene execution batch change payload digest mismatch"
            )
        signature_checkpoint = _signature_checkpoint(signature_checkpoint)
        with self._lock:
            if self._expected_file_ids is None:
                raise RuntimeError("Scene execution recorder is not armed")
            if self._sealed:
                raise RuntimeError("Scene execution recorder is already sealed")
            if self._phase is None:
                raise RuntimeError("Scene execution phase is not active")
            committed_count = sum(
                len(values) for values in self._phase_file_ids.values()
            )
            if committed != self._expected_file_ids[
                committed_count:committed_count + len(committed)
            ]:
                raise ValueError(
                    "committed Scene file IDs do not match the armed expected prefix"
                )
            if (
                self._last_generation is not None
                and generation != self._last_generation + 1
            ):
                raise ValueError(
                    "Scene execution batch generations must be consecutive"
                )
            sequence = len(self._batch_paths) + 1
            committed_monotonic = _finite_monotonic(
                time.monotonic(), "commit_monotonic"
            )
            if (
                self._last_commit_monotonic is not None
                and committed_monotonic <= self._last_commit_monotonic
            ):
                raise RuntimeError(
                    "Scene execution commit monotonic time did not advance"
                )
            batch_phase = self._phase
            if (
                batch_phase == "measurement"
                and self._measurement_end_monotonic is not None
                and committed_monotonic > self._measurement_end_monotonic
            ):
                batch_phase = "drain"
            document = {
                "schema": BATCH_SCHEMA,
                "seq": sequence,
                "prev_digest": self._last_batch_digest,
                "phase": batch_phase,
                "commit_monotonic": committed_monotonic,
                "file_ids": list(committed),
                "file_ids_digest": _digest(committed),
                "row_count": rows,
                "signature": signature,
                "generation": generation,
                "change_payload_digest": change_payload_digest,
                "signature_checkpoint": signature_checkpoint,
                "execution_contract_digest": _digest(
                    self._execution_contract
                ),
                **self._bindings(),
            }
            document["batch_digest"] = _digest(document)
            path = self.evidence_directory / (
                f"{_BATCH_PREFIX}{sequence:06d}.json"
            )
            _exclusive_document(path, document)
            self._batch_paths.append(path)
            self._last_batch_digest = document["batch_digest"]
            self._last_generation = generation
            self._last_commit_monotonic = committed_monotonic
            self._phase_batch_sequences[batch_phase].append(sequence)
            self._phase_file_ids[batch_phase].extend(committed)
            self._batch_documents.append(copy.deepcopy(document))
            return dict(document)

    def _verified_batches(self) -> tuple[list[dict], tuple[int, ...]]:
        expected_paths = [
            self.evidence_directory / f"{_BATCH_PREFIX}{index:06d}.json"
            for index in range(1, len(self._batch_paths) + 1)
        ]
        actual_paths = sorted(
            self.evidence_directory.glob(f"{_BATCH_PREFIX}*.json")
        )
        if actual_paths != expected_paths or self._batch_paths != expected_paths:
            raise RuntimeError("Scene execution batch file set drifted")
        documents = []
        concatenated = []
        previous = None
        previous_generation = None
        previous_commit_monotonic = None
        phase_index = 0
        phase_sequences = {phase: [] for phase in _PHASES}
        phase_file_ids = {phase: [] for phase in _PHASES}
        database_identity = None
        for sequence, path in enumerate(expected_paths, start=1):
            document = _load_canonical_document(path, "Scene execution batch")
            (
                file_ids,
                batch_digest,
                generation,
                checkpoint,
                phase,
                commit_monotonic,
            ) = (
                validate_scene_execution_batch_document(
                    document,
                    sequence=sequence,
                    previous_digest=previous,
                    bindings={
                        **self._bindings(),
                        "execution_contract_digest": _digest(
                            self._execution_contract
                        ),
                    },
                )
            )
            current_index = _PHASES.index(phase)
            if current_index < phase_index or current_index > phase_index + 1:
                raise ValueError("Scene execution batch phase order has a gap")
            if current_index == phase_index + 1:
                if not phase_sequences[_PHASES[phase_index]]:
                    raise ValueError(
                        "Scene execution phase transition has no committed batch"
                    )
                phase_index = current_index
            if (
                previous_commit_monotonic is not None
                and commit_monotonic <= previous_commit_monotonic
            ):
                raise ValueError(
                    "Scene execution commit monotonic time did not advance"
                )
            if (
                previous_generation is not None
                and generation != previous_generation + 1
            ):
                raise ValueError(
                    "Scene execution batch generations are not consecutive"
                )
            identity = (
                checkpoint["database_path"],
                checkpoint["device"],
                checkpoint["inode"],
            )
            if database_identity is None:
                database_identity = identity
            elif identity != database_identity:
                raise ValueError(
                    "Scene execution batches use different signature databases"
                )
            documents.append(document)
            concatenated.extend(file_ids)
            phase_sequences[phase].append(sequence)
            phase_file_ids[phase].extend(file_ids)
            previous = batch_digest
            previous_generation = generation
            previous_commit_monotonic = commit_monotonic
        return (
            documents,
            tuple(concatenated),
            phase_sequences,
            phase_file_ids,
        )

    def seal(self, *, aggregate_fence) -> dict:
        aggregate_fence = SceneAggregateFence.from_value(aggregate_fence)
        with self._lock:
            if self._expected_file_ids is None:
                raise RuntimeError("Scene execution recorder is not armed")
            if self._sealed:
                raise RuntimeError("Scene execution recorder is already sealed")
            if not self._batch_paths:
                raise ValueError(
                    "Scene execution seal requires at least one committed batch"
                )
            if (
                self._phase != "drain"
                or any(
                    not self._phase_batch_sequences[phase]
                    for phase in ("warmup", "measurement")
                )
            ):
                raise ValueError(
                    "Scene execution seal requires warmup, measurement, and "
                    "drain; the drain phase must be entered"
                )
            arm = _load_canonical_document(
                self.evidence_directory / _ARM_NAME,
                "Scene execution arm",
            )
            expected_arm = {
                "schema": ARM_SCHEMA,
                "expected_file_ids": list(self._expected_file_ids),
                "expected_file_ids_digest": _digest(self._expected_file_ids),
                "execution_contract": self._execution_contract,
                "execution_contract_digest": _digest(
                    self._execution_contract
                ),
                **self._bindings(),
            }
            expected_arm["arm_digest"] = _digest(expected_arm)
            if arm != expected_arm:
                raise ValueError("Scene execution arm drifted")
            (
                batches,
                committed,
                phase_sequences,
                phase_file_ids,
            ) = self._verified_batches()
            if committed != self._expected_file_ids[:len(committed)]:
                raise ValueError(
                    "committed Scene file IDs do not match the armed expected prefix"
                )
            expected_generations = list(range(
                aggregate_fence.initial_scene_generation + 1,
                aggregate_fence.final_scene_generation + 1,
            ))
            actual_generations = [
                batch["generation"] for batch in batches
            ]
            if (
                actual_generations != expected_generations
                or len(batches) != (
                    aggregate_fence.final_scene_generation
                    - aggregate_fence.initial_scene_generation
                )
            ):
                raise ValueError(
                    "aggregate fence does not exactly bind Scene batch generations"
                )
            document = {
                "schema": SEAL_SCHEMA,
                "batch_count": len(batches),
                "first_batch_digest": batches[0]["batch_digest"],
                "last_batch_digest": batches[-1]["batch_digest"],
                "committed_file_ids": list(committed),
                "committed_file_ids_digest": _digest(committed),
                "expected_file_ids_digest": _digest(self._expected_file_ids),
                "phase_order": list(_PHASES),
                "phase_batch_sequences": phase_sequences,
                "phase_file_ids": phase_file_ids,
                "phase_file_ids_digest": {
                    phase: _digest(tuple(phase_file_ids[phase]))
                    for phase in _PHASES
                },
                "aggregate_fence": aggregate_fence.to_document(),
                "execution_contract_digest": _digest(
                    self._execution_contract
                ),
                **self._bindings(),
            }
            document["seal_digest"] = _digest(document)
            _exclusive_document(
                self.evidence_directory / _SEAL_NAME,
                document,
            )
            self._sealed = True
            return dict(document)


def load_scene_execution_receipt(
    evidence_image,
    *,
    arm_label,
    seal_label,
    batch_labels,
    signature_audit_set,
    signature_label,
    expected_authorization_digest,
    expected_campaign_digest,
    expected_execution_binding_digest,
) -> VerifiedSceneExecutionReceipt:
    """Verify a sealed Scene execution from one active held-evidence lease."""
    if not isinstance(arm_label, str) or not arm_label:
        raise ValueError("Scene execution arm label must be nonempty")
    if not isinstance(seal_label, str) or not seal_label:
        raise ValueError("Scene execution seal label must be nonempty")
    if (
        not isinstance(batch_labels, Sequence)
        or isinstance(batch_labels, (str, bytes))
    ):
        raise TypeError("Scene execution batch labels must be a sequence")
    batch_labels = tuple(batch_labels)
    all_labels = (arm_label, seal_label, *batch_labels)
    if (
        not batch_labels
        or any(not isinstance(label, str) or not label for label in all_labels)
        or len(set(all_labels)) != len(all_labels)
    ):
        raise ValueError("Scene execution evidence labels must be distinct")

    def held_document(label, expected_name):
        held = evidence_image.json(label)
        if (
            not isinstance(held.path, Path)
            or not isinstance(held.payload, bytes)
            or not isinstance(held.document, dict)
        ):
            raise TypeError("held Scene execution evidence is malformed")
        if held.path.name != expected_name:
            raise ValueError(
                f"held Scene execution evidence must be named {expected_name}"
            )
        if held.payload != canonical_bytes(held.document) + b"\n":
            raise ValueError(
                f"held {label} Scene execution evidence is not canonical JSON"
            )
        return held.path, held.document

    bindings = {
        "authorization_digest": _digest_text(
            expected_authorization_digest, "expected authorization_digest"
        ),
        "campaign_digest": _digest_text(
            expected_campaign_digest, "expected campaign_digest"
        ),
        "execution_binding_digest": _digest_text(
            expected_execution_binding_digest,
            "expected execution_binding_digest",
        ),
    }
    arm_path, arm_document = held_document(
        arm_label, _ARM_NAME
    )
    (
        expected_file_ids,
        _execution_contract,
        execution_contract_digest,
    ) = _validate_arm_document(arm_document, bindings)
    bindings = {
        **bindings,
        "execution_contract_digest": execution_contract_digest,
    }
    seal_path, seal_document = held_document(
        seal_label, _SEAL_NAME
    )
    evidence_directory = seal_path.parent
    if arm_path.parent != evidence_directory:
        raise ValueError("Scene execution evidence directories do not match")
    (
        batch_count,
        sealed_committed,
        aggregate_fence,
        sealed_phase_sequences,
        sealed_phase_file_ids,
    ) = validate_scene_execution_seal_document(seal_document, bindings)
    if len(batch_labels) != batch_count:
        raise ValueError("Scene execution batch evidence set is incomplete")
    if (
        seal_document["expected_file_ids_digest"]
        != arm_document["expected_file_ids_digest"]
    ):
        raise ValueError("Scene execution seal does not bind its arm")

    expected_batch_paths = tuple(
        evidence_directory / f"{_BATCH_PREFIX}{sequence:06d}.json"
        for sequence in range(1, batch_count + 1)
    )
    batch_paths = []
    batches = []
    committed = []
    generations = []
    phase_sequences = {phase: [] for phase in _PHASES}
    phase_file_ids = {phase: [] for phase in _PHASES}
    phase_index = 0
    previous_commit_monotonic = None
    previous_digest = None
    database_identity = None
    for sequence, (label, expected_path) in enumerate(
        zip(batch_labels, expected_batch_paths),
        start=1,
    ):
        batch_path, document = held_document(
            label, expected_path.name
        )
        if batch_path != expected_path:
            raise ValueError("Scene execution batch evidence path mismatch")
        (
            file_ids,
            batch_digest,
            generation,
            checkpoint,
            phase,
            commit_monotonic,
        ) = (
            validate_scene_execution_batch_document(
                document,
                sequence=sequence,
                previous_digest=previous_digest,
                bindings=bindings,
                verify_signature_path=False,
            )
        )
        current_phase_index = _PHASES.index(phase)
        if (
            current_phase_index < phase_index
            or current_phase_index > phase_index + 1
        ):
            raise ValueError("Scene execution batch phase order has a gap")
        if current_phase_index == phase_index + 1:
            if not phase_sequences[_PHASES[phase_index]]:
                raise ValueError(
                    "Scene execution phase transition has no committed batch"
                )
            phase_index = current_phase_index
        if (
            previous_commit_monotonic is not None
            and commit_monotonic <= previous_commit_monotonic
        ):
            raise ValueError(
                "Scene execution commit monotonic time did not advance"
            )
        identity = (
            checkpoint["database_path"],
            checkpoint["device"],
            checkpoint["inode"],
        )
        if database_identity is None:
            database_identity = identity
        elif identity != database_identity:
            raise ValueError(
                "Scene execution batches use different signature databases"
            )
        batch_paths.append(batch_path)
        batches.append(document)
        committed.extend(file_ids)
        generations.append(generation)
        phase_sequences[phase].append(sequence)
        phase_file_ids[phase].extend(file_ids)
        previous_digest = batch_digest
        previous_commit_monotonic = commit_monotonic

    committed = tuple(committed)
    normalized_phase_sequences = {
        phase: tuple(phase_sequences[phase]) for phase in _PHASES
    }
    normalized_phase_file_ids = {
        phase: tuple(phase_file_ids[phase]) for phase in _PHASES
    }
    if (
        normalized_phase_sequences != sealed_phase_sequences
        or normalized_phase_file_ids != sealed_phase_file_ids
    ):
        raise ValueError("Scene execution phase subsequence mismatch")
    expected_generations = list(range(
        aggregate_fence.initial_scene_generation + 1,
        aggregate_fence.final_scene_generation + 1,
    ))
    if (
        committed != expected_file_ids[:len(committed)]
        or committed != sealed_committed
        or seal_document["committed_file_ids_digest"] != _digest(committed)
    ):
        raise ValueError(
            "committed Scene file IDs do not match the armed expected prefix"
        )
    if (
        generations != expected_generations
        or batch_count != (
            aggregate_fence.final_scene_generation
            - aggregate_fence.initial_scene_generation
        )
    ):
        raise ValueError(
            "aggregate fence does not exactly bind Scene batch generations"
        )
    if (
        seal_document["first_batch_digest"] != batches[0]["batch_digest"]
        or seal_document["last_batch_digest"] != batches[-1]["batch_digest"]
    ):
        raise ValueError("Scene execution seal batch chain mismatch")
    signature_database = _verify_signature_database(
        batches,
        signature_audit_set,
        signature_label,
    )
    evidence_image.verify_stable()
    return VerifiedSceneExecutionReceipt(
        seal_path=seal_path,
        evidence_directory=evidence_directory,
        batch_paths=tuple(batch_paths),
        batches=tuple(copy.deepcopy(batches)),
        committed_file_ids=committed,
        phase_file_ids=tuple(
            (phase, normalized_phase_file_ids[phase])
            for phase in _PHASES
        ),
        execution_contract=_execution_contract,
        signature_database=signature_database,
        authorization_digest=bindings["authorization_digest"],
        campaign_digest=bindings["campaign_digest"],
        execution_binding_digest=bindings["execution_binding_digest"],
        aggregate_fence=aggregate_fence,
        document=dict(seal_document),
    )
