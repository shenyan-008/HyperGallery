# PURPOSE: Bind one Scene performance run to independent scratch tag, signature, and aggregate ledgers. WHEN: Prepare or execute a local/P100 Scene performance campaign run. MAINTAIN: Fail closed on path identity drift and reuse canonical persistence plus aggregate synchronization. DO NOT: Patch config/environment, copy files/WD/RAM/user stores, inspect media, or write protected seeds.
"""Fail-closed Scene performance scratch persistence."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re

from sqlalchemy.orm import sessionmaker

from models.database import _create_sync_engine
from scripts.audit_tag_policy import (
    aggregate_source_summary,
    has_reparse_component,
    sha256_file,
    source_store_summary,
)
from scripts.scene_scratch_receipt import (
    RECEIPT_SCHEMA,
    canonical_bytes as _canonical_bytes,
    document_digest as _digest,
    load_scene_scratch_receipt,
    path_reference as _path_reference,
    require_empty_wal as _require_empty_wal,
)
from scripts.sqlite_online_backup import backup_database
from scripts.stable_evidence_image import acquire_stable_evidence_image
from services.tag_aggregate import AggregateRuntimeState
from services.tag_aggregate_sync import TagAggregateSyncService
from services.tag_store import TAG_STORE_SOURCES


_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_OUTPUT_NAMES = {
    "scene_tag_database": "scene-tags.db",
    "scene_signature_database": "scene-signatures.db",
    "aggregate_database": "tags-aggregate.db",
    "evidence_directory": "evidence",
    "manifest_path": "run-manifest.json",
    "receipt_path": "scene-scratch-receipt.json",
}


def _strip_windows_extended_prefix(value: str) -> str:
    if os.name != "nt":
        return value
    if value.startswith("\\\\?\\UNC\\"):
        return "\\\\" + value[8:]
    if value.startswith("\\\\?\\"):
        return value[4:]
    return value


def _raw_absolute(path, label: str) -> Path:
    value = os.fspath(path)
    if not os.path.isabs(value):
        raise ValueError(f"{label} must be absolute")
    raw = Path(os.path.abspath(_strip_windows_extended_prefix(value)))
    if has_reparse_component(raw):
        raise ValueError(f"{label} contains a symlink or junction: {raw}")
    return raw


def _canonical(path) -> Path:
    value = _strip_windows_extended_prefix(os.fspath(path))
    return Path(os.path.realpath(os.path.abspath(value)))


def _identity(path, label: str):
    raw = _raw_absolute(path, label)
    if not raw.is_file():
        raise FileNotFoundError(f"{label} is not a regular file: {raw}")
    details = raw.stat()
    return (
        _canonical(raw),
        int(details.st_dev),
        int(details.st_ino),
    )


def _overlaps(left: Path, right: Path) -> bool:
    try:
        common = Path(os.path.commonpath((str(left), str(right))))
    except ValueError:
        return False
    return common == left or common == right


def _file_group_state(path):
    result = {}
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.exists() or candidate.is_symlink():
            if has_reparse_component(candidate) or not candidate.is_file():
                raise ValueError(
                    f"seed SQLite member is not a regular file: {candidate}"
                )
            details = candidate.stat()
            result[suffix or "main"] = {
                "canonical_path": str(_canonical(candidate)),
                "device": int(details.st_dev),
                "inode": int(details.st_ino),
                "sha256": sha256_file(candidate),
                "size_bytes": int(details.st_size),
            }
        else:
            result[suffix or "main"] = None
    return result


def _require_frozen_backup_source(path, label):
    wal = Path(str(path) + "-wal")
    if wal.exists() or wal.is_symlink():
        if has_reparse_component(wal) or not wal.is_file():
            raise ValueError(f"{label} WAL is not a regular file: {wal}")
        if wal.stat().st_size:
            raise RuntimeError(f"{label} has a nonempty WAL")


def _normalize_source_paths(source_paths, label):
    if not isinstance(source_paths, dict) or set(source_paths) != set(
        TAG_STORE_SOURCES
    ):
        raise ValueError(
            f"{label} must contain exactly wd, ram, scene, user"
        )
    return {
        source: str(
            _identity(source_paths[source], f"{label} {source}")[0]
        )
        for source in TAG_STORE_SOURCES
    }


def _validate_distinct_file_identities(paths):
    seen = {}
    for label, path in paths.items():
        canonical, device, inode = _identity(path, label)
        key = (device, inode)
        if key in seen:
            raise ValueError(
                f"seed file identity collision: {seen[key]} and {label}"
            )
        seen[key] = label
    return seen


def resolve_scene_scratch_layout(
    scratch_root,
    measurement_run_id,
    *,
    protected_paths=(),
):
    """Resolve one disjoint writable layout without creating it."""
    run_id = str(measurement_run_id)
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError(
            "measurement_run_id must be one safe ASCII path component"
        )
    root = _raw_absolute(scratch_root, "scratch_root")
    root = _canonical(root)
    if root.name != "scratch" or ".codex-runtime" not in root.parts:
        raise ValueError("scratch_root must be a .codex-runtime scratch root")
    run_root = root / run_id
    protected = tuple(
        _canonical(_raw_absolute(value, "protected path"))
        for value in protected_paths
    )
    if any(_overlaps(run_root, value) for value in protected):
        raise ValueError("scratch run overlaps a protected or seed path")
    layout = {
        "measurement_run_id": run_id,
        "run_root": str(run_root),
        **{
            key: str(run_root / name)
            for key, name in _OUTPUT_NAMES.items()
        },
    }
    writable = [
        _canonical(layout[key])
        for key in _OUTPUT_NAMES
    ]
    if len(writable) != len(set(writable)):
        raise ValueError("scratch writable outputs must be independent")
    if any(
        path != run_root and run_root not in path.parents
        for path in writable
    ):
        raise ValueError("scratch writable output escapes run root")
    return layout


def _runtime_state(aggregate_path, connection_guard):
    import sqlite3

    connection = sqlite3.connect(aggregate_path, timeout=30)
    try:
        connection_guard(connection, aggregate_path)
        rows = connection.execute(
            "SELECT store_source,applied_generation,applied_change_id "
            "FROM aggregate_source_state"
        ).fetchall()
    finally:
        connection.close()
    values = {
        str(source): (int(generation), int(change_id))
        for source, generation, change_id in rows
    }
    if set(values) != set(TAG_STORE_SOURCES):
        raise RuntimeError("scratch aggregate source state is incomplete")
    return AggregateRuntimeState(
        enabled=True,
        reason="scene_performance_scratch",
        aggregate_path=str(_canonical(aggregate_path)),
        receipt_path="",
        applied_generations=tuple(
            values[source][0] for source in TAG_STORE_SOURCES
        ),
        applied_change_ids=tuple(
            values[source][1] for source in TAG_STORE_SOURCES
        ),
        source_schema_sha256={},
    )


def _aggregate_audit(source_paths, aggregate_path):
    sources = {}
    for source in TAG_STORE_SOURCES:
        authoritative = source_store_summary(
            source_paths[source],
            source,
            immutable=source in {"wd", "ram", "user"},
        )
        derived = aggregate_source_summary(aggregate_path, source)
        comparable_authoritative = dict(authoritative)
        comparable_authoritative.pop("quick_check", None)
        comparable_derived = dict(derived)
        comparable_derived.pop("quick_check", None)
        sources[source] = {
            "authoritative": authoritative,
            "derived": derived,
            "equivalent": comparable_authoritative == comparable_derived,
        }
    result = {
        "aggregate_database": str(_canonical(aggregate_path)),
        "sources": sources,
        "status": (
            "equivalent"
            if all(value["equivalent"] for value in sources.values())
            else "mismatch"
        ),
    }
    if result["status"] != "equivalent":
        raise RuntimeError("scratch tag aggregate equivalence mismatch")
    return result


def _seal_sqlite_output(path, connection_guard):
    """Checkpoint one scratch output and leave no WAL/SHM audit input."""
    import sqlite3

    connection = sqlite3.connect(path, timeout=30)
    try:
        connection_guard(connection, path)
        checkpoint = connection.execute(
            "PRAGMA wal_checkpoint(TRUNCATE)"
        ).fetchone()
        if (
            checkpoint is None
            or len(checkpoint) != 3
            or int(checkpoint[0]) != 0
        ):
            raise RuntimeError(
                f"scratch SQLite checkpoint did not complete: {path}"
            )
        mode = connection.execute("PRAGMA journal_mode=DELETE").fetchone()
        if mode != ("delete",):
            raise RuntimeError(
                f"scratch SQLite journal mode did not seal: {path}"
            )
        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError(
                f"scratch SQLite quick_check failed after seal: {path}"
            )
    finally:
        connection.close()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise RuntimeError(
                f"scratch SQLite sidecar remains after seal: {sidecar}"
            )


def _load_scene_authorization(path):
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization_held,
    )

    if not isinstance(path, Path):
        raise TypeError("scratch_authorization must be a Path")
    if not path.is_absolute():
        raise ValueError("scratch_authorization must be absolute")
    authorization_path = path.resolve(strict=True)
    with acquire_stable_evidence_image(
        authorization_path.parent,
        {"scratch_authorization": authorization_path},
    ) as authorization_image:
        held = authorization_image.json("scratch_authorization")
        campaign_reference = held.document.get("campaign")
        if not isinstance(campaign_reference, dict):
            raise ValueError(
                "scratch authorization campaign reference is incomplete"
            )
        campaign_path = Path(campaign_reference.get("path", ""))
        if not campaign_path.is_absolute():
            raise ValueError(
                "scratch authorization campaign path must be absolute"
            )
        with acquire_stable_evidence_image(
            campaign_path.parent,
            {"campaign": campaign_path},
        ) as campaign_image:
            held_campaign = campaign_image.json("campaign")
            authorization = load_scene_scratch_authorization_held(
                held,
                held_campaign,
            )
            authorization_reference = {
                "path": str(held.path),
                "sha256": held.sha256,
                "canonical_digest": held.canonical_digest,
                "authorization_digest": authorization.authorization_digest,
                "execution_binding_digest": (
                    authorization.execution_binding_digest
                ),
            }
    campaign = authorization.campaign
    if (
        authorization.campaign_digest != campaign.campaign_digest
        or authorization.campaign_id != campaign.campaign_id
    ):
        raise ValueError("scratch authorization campaign binding drifted")
    return authorization, campaign, authorization_reference


def _authorized_runtime_inputs(authorization_manifest):
    (
        authorization,
        campaign,
        authorization_reference,
    ) = _load_scene_authorization(
        authorization_manifest
    )
    databases = campaign.seed_database_map()
    protected = tuple(
        Path(reference["path"])
        for reference in campaign.document[
            "required_protected_references"
        ]
    )
    return {
        "authorization": authorization,
        "campaign": campaign,
        "authorization_reference": authorization_reference,
        "scratch_root": authorization.approved_scratch_root,
        "measurement_run_id": authorization.measurement_run_id,
        "seed_source_paths": {
            source: databases[source] for source in TAG_STORE_SOURCES
        },
        "seed_signature_database": databases["signatures"],
        "seed_aggregate_database": databases["aggregate"],
        "protected_paths": protected,
    }


@dataclass
class SceneScratchRuntime:
    approved_scratch_root: str
    measurement_run_id: str
    run_root: str
    scene_tag_database: str
    scene_signature_database: str
    aggregate_database: str
    evidence_directory: str
    evidence_directory_identity: dict
    manifest_path: str
    receipt_path: str
    source_paths: dict[str, str]
    scene_tag_session_factory: object
    connection_guard: object
    aggregate_service: TagAggregateSyncService
    backup_evidence: dict
    authorization: object | None = None
    campaign: object | None = None
    authorization_reference: dict | None = None
    scene_execution_recorder: object | None = None
    initial_snapshot: dict | None = None
    execution_seal: dict | None = None
    execution_receipt_reference: dict | None = None
    final_snapshot: dict | None = None
    aggregate_audit: dict | None = None

    @property
    def layout(self):
        return {
            "measurement_run_id": self.measurement_run_id,
            "run_root": self.run_root,
            "scene_tag_database": self.scene_tag_database,
            "scene_signature_database": self.scene_signature_database,
            "aggregate_database": self.aggregate_database,
            "evidence_directory": self.evidence_directory,
            "manifest_path": self.manifest_path,
            "receipt_path": self.receipt_path,
        }


def _build_connection_guard(expected, protected_identities, writable_paths):
    expected = dict(expected)
    protected_identities = set(protected_identities)
    writable_paths = set(writable_paths)

    def guard(connection, declared_path):
        row = connection.execute("PRAGMA database_list").fetchone()
        if row is None or not row[2]:
            raise RuntimeError("scratch database identity is unavailable")
        actual_path = _canonical(row[2])
        declared = _canonical(declared_path)
        if actual_path != declared:
            raise RuntimeError("scratch database declared identity mismatch")
        try:
            details = actual_path.stat()
        except OSError as exc:
            raise RuntimeError("scratch database identity disappeared") from exc
        actual = (int(details.st_dev), int(details.st_ino))
        if expected.get(actual_path) != actual:
            raise RuntimeError("scratch database identity changed after preflight")
        if actual_path in writable_paths and actual in protected_identities:
            raise RuntimeError("scratch writable database has protected identity")

    return guard


@contextmanager
def open_scene_scratch_runtime(
    *,
    scratch_authorization: Path,
):
    """Create, bind, and finally audit one independent Scene run."""
    authorized = _authorized_runtime_inputs(scratch_authorization)
    authorization = authorized["authorization"]
    campaign = authorized["campaign"]
    scratch_root = authorized["scratch_root"]
    measurement_run_id = authorized["measurement_run_id"]
    seed_source_paths = authorized["seed_source_paths"]
    seed_signature_database = authorized["seed_signature_database"]
    seed_aggregate_database = authorized["seed_aggregate_database"]
    protected_paths = authorized["protected_paths"]
    authorization_reference = authorized["authorization_reference"]
    seed_sources = _normalize_source_paths(
        seed_source_paths,
        "seed_source_paths",
    )
    signature = str(
        _identity(seed_signature_database, "seed signature database")[0]
    )
    aggregate = str(
        _identity(seed_aggregate_database, "seed aggregate database")[0]
    )
    seed_files = {
        **{f"seed source {key}": value for key, value in seed_sources.items()},
        "seed signature database": signature,
        "seed aggregate database": aggregate,
    }
    seed_identity_labels = _validate_distinct_file_identities(seed_files)
    protected_references = [
        dict(reference)
        for reference in campaign.document[
            "required_protected_references"
        ]
    ]
    protected_identities = set(seed_identity_labels) | {
        (int(reference["device"]), int(reference["inode"]))
        for reference in protected_references
    }
    seed_references = {
        "wd": _path_reference(
            seed_sources["wd"], "seed wd database", regular_file=True
        ),
        "ram": _path_reference(
            seed_sources["ram"], "seed ram database", regular_file=True
        ),
        "scene": _path_reference(
            seed_sources["scene"], "seed scene database", regular_file=True
        ),
        "user": _path_reference(
            seed_sources["user"], "seed user database", regular_file=True
        ),
        "signatures": _path_reference(
            signature, "seed signature database", regular_file=True
        ),
        "aggregate": _path_reference(
            aggregate, "seed aggregate database", regular_file=True
        ),
    }

    def backup_destination_guard(connection, _declared_path):
        row = connection.execute("PRAGMA database_list").fetchone()
        if row is None or not row[2]:
            raise RuntimeError("scratch backup destination identity is unavailable")
        details = _canonical(row[2]).stat()
        if (int(details.st_dev), int(details.st_ino)) in protected_identities:
            raise RuntimeError(
                "scratch backup destination has protected seed identity"
            )

    for label, path in (
        *((f"seed {source} database", seed_sources[source])
          for source in TAG_STORE_SOURCES),
        ("seed signature database", signature),
        ("seed aggregate database", aggregate),
    ):
        _require_frozen_backup_source(path, label)
    automatic_protected = tuple(seed_files.values())
    layout = resolve_scene_scratch_layout(
        scratch_root,
        measurement_run_id,
        protected_paths=(*protected_paths, *automatic_protected),
    )
    run_root = Path(layout["run_root"])
    if not run_root.parent.is_dir():
        raise FileNotFoundError(
            f"scratch_root does not exist: {run_root.parent}"
        )
    approved_scratch_root_reference = _path_reference(
        run_root.parent,
        "approved scratch root",
        regular_file=False,
    )
    if seed_references != campaign.document["seed_databases"]:
        raise ValueError(
            "authorized scratch seed database binding drifted"
        )
    run_root.mkdir(exist_ok=False)
    Path(layout["evidence_directory"]).mkdir()
    evidence_directory_identity = _path_reference(
        layout["evidence_directory"],
        "scratch evidence directory",
        regular_file=False,
    )
    from scripts.scene_execution_receipt import SceneExecutionRecorder

    scene_execution_recorder = SceneExecutionRecorder(
        evidence_directory=layout["evidence_directory"],
        authorization_digest=authorization.authorization_digest,
        campaign_digest=authorization.campaign_digest,
        execution_binding_digest=(
            authorization.execution_binding_digest
        ),
    )

    seed_state = {
        label: _file_group_state(path)
        for label, path in seed_files.items()
    }
    backup_evidence = {
        "scene_tag_database": backup_database(
            seed_sources["scene"],
            layout["scene_tag_database"],
            immutable_source=True,
            exclusive_destination=True,
            destination_guard=backup_destination_guard,
        ),
        "scene_signature_database": backup_database(
            signature,
            layout["scene_signature_database"],
            immutable_source=True,
            exclusive_destination=True,
            destination_guard=backup_destination_guard,
        ),
        "aggregate_database": backup_database(
            aggregate,
            layout["aggregate_database"],
            immutable_source=True,
            exclusive_destination=True,
            destination_guard=backup_destination_guard,
        ),
    }
    output_paths = {
        _canonical(layout[key])
        for key in (
            "scene_tag_database",
            "scene_signature_database",
            "aggregate_database",
        )
    }
    expected = {}
    allowed_paths = {
        **seed_sources,
        "scratch scene": layout["scene_tag_database"],
        "scratch signature": layout["scene_signature_database"],
        "scratch aggregate": layout["aggregate_database"],
    }
    for path in allowed_paths.values():
        canonical, device, inode = _identity(path, "allowed database")
        identity = (device, inode)
        if canonical in output_paths and identity in protected_identities:
            raise ValueError("scratch output file identity collides with a seed")
        if canonical in expected and expected[canonical] != identity:
            raise ValueError("database canonical identity collision")
        expected[canonical] = identity

    connection_guard = _build_connection_guard(
        expected,
        protected_identities,
        output_paths,
    )
    body_error = None
    cleanup_error = None
    engine = None
    service = None
    runtime = None
    try:
        engine = _create_sync_engine(
            layout["scene_tag_database"],
            connection_guard=connection_guard,
        )
        factory = sessionmaker(bind=engine)
        runtime_source_paths = {
            **seed_sources,
            "scene": str(_canonical(layout["scene_tag_database"])),
        }
        aggregate_runtime = _runtime_state(
            layout["aggregate_database"],
            connection_guard,
        )
        service = TagAggregateSyncService(
            f"scene-scratch:{measurement_run_id}",
            runtime=aggregate_runtime,
            source_paths=runtime_source_paths,
            lease_root=layout["run_root"],
            connection_guard=connection_guard,
            immutable_sources={"wd", "ram", "user"},
        )
        service.start()
        initial_snapshot = service.snapshot(fresh=True)
        if initial_snapshot["pending_generations"] != 0:
            raise RuntimeError(
                "scratch aggregate is not drained at the execution boundary"
            )
        runtime = SceneScratchRuntime(
            approved_scratch_root=str(run_root.parent),
            measurement_run_id=str(measurement_run_id),
            run_root=layout["run_root"],
            scene_tag_database=str(_canonical(layout["scene_tag_database"])),
            scene_signature_database=str(
                _canonical(layout["scene_signature_database"])
            ),
            aggregate_database=str(_canonical(layout["aggregate_database"])),
            evidence_directory=layout["evidence_directory"],
            evidence_directory_identity=evidence_directory_identity,
            manifest_path=layout["manifest_path"],
            receipt_path=layout["receipt_path"],
            source_paths=runtime_source_paths,
            scene_tag_session_factory=factory,
            connection_guard=connection_guard,
            aggregate_service=service,
            backup_evidence=backup_evidence,
            authorization=authorization,
            campaign=campaign,
            authorization_reference=authorization_reference,
            scene_execution_recorder=scene_execution_recorder,
            initial_snapshot=initial_snapshot,
        )
        yield runtime
    except BaseException as exc:
        body_error = exc
        raise
    finally:
        try:
            resource_errors = []
            if service is not None:
                try:
                    fatal = service.stop(drain=True)
                    if fatal is not None:
                        raise RuntimeError(
                            f"scratch aggregate synchronizer failed: {fatal}"
                        )
                except BaseException as exc:
                    resource_errors.append(exc)
            if engine is not None:
                try:
                    engine.dispose()
                except BaseException as exc:
                    resource_errors.append(exc)
            if resource_errors:
                resource_error = resource_errors[0]
                for secondary in resource_errors[1:]:
                    resource_error.add_note(
                        f"scratch resource cleanup also failed: {secondary}"
                    )
                raise resource_error
            if body_error is None and runtime is not None:
                runtime.final_snapshot = service.snapshot()
                if runtime.final_snapshot["pending_generations"] != 0:
                    raise RuntimeError(
                        "scratch aggregate has pending generations after drain"
                    )
                for key in (
                    "scene_tag_database",
                    "scene_signature_database",
                    "aggregate_database",
                ):
                    _seal_sqlite_output(
                        layout[key],
                        connection_guard,
                    )
                for path, expected_identity in expected.items():
                    details = path.stat()
                    actual = (int(details.st_dev), int(details.st_ino))
                    if actual != expected_identity:
                        raise RuntimeError(
                            "scratch database identity changed before audit"
                        )
                for key in (
                    "scene_tag_database",
                    "scene_signature_database",
                    "aggregate_database",
                ):
                    _require_empty_wal(layout[key], f"scratch output {key}")
                runtime.execution_seal = (
                    runtime.scene_execution_recorder.seal(
                        aggregate_fence={
                            "initial": {
                                source: {
                                    "source_generation": int(
                                        value["source_generation"]
                                    ),
                                    "applied_generation": int(
                                        value["applied_generation"]
                                    ),
                                    "pending_generations": int(
                                        value["pending_generations"]
                                    ),
                                }
                                for source, value in runtime.initial_snapshot[
                                    "sources"
                                ].items()
                            },
                            "final": {
                                source: {
                                    "source_generation": int(
                                        value["source_generation"]
                                    ),
                                    "applied_generation": int(
                                        value["applied_generation"]
                                    ),
                                    "pending_generations": int(
                                        value["pending_generations"]
                                    ),
                                }
                                for source, value in runtime.final_snapshot[
                                    "sources"
                                ].items()
                            },
                        }
                    )
                )
                execution_seal_path = (
                    Path(runtime.evidence_directory)
                    / "scene-execution-seal.json"
                )
                runtime.execution_receipt_reference = {
                    "path": str(execution_seal_path.resolve(strict=True)),
                    "sha256": sha256_file(execution_seal_path),
                    "canonical_digest": _digest(runtime.execution_seal),
                    "seal_digest": runtime.execution_seal["seal_digest"],
                    "execution_binding_digest": (
                        authorization.execution_binding_digest
                    ),
                }
                runtime.aggregate_audit = _aggregate_audit(
                    runtime.source_paths,
                    runtime.aggregate_database,
                )
            actual_seed_state = {
                label: _file_group_state(path)
                for label, path in seed_files.items()
            }
            if actual_seed_state != seed_state:
                raise RuntimeError("scratch run changed a seed database identity")
            if body_error is None:
                output_references = {
                    key: _path_reference(
                        layout[key],
                        f"scratch output {key}",
                        regular_file=True,
                    )
                    for key in (
                        "scene_tag_database",
                        "scene_signature_database",
                        "aggregate_database",
                    )
                }
                output_identities = {
                    (value["device"], value["inode"])
                    for value in output_references.values()
                }
                if (
                    len(output_identities) != 3
                    or output_identities & protected_identities
                    or any(value["nlink"] != 1
                           for value in output_references.values())
                ):
                    raise RuntimeError(
                        "scratch outputs are not independent single-link files"
                    )
                receipt = {
                    "schema": RECEIPT_SCHEMA,
                    "measurement_run_id": str(measurement_run_id),
                    "authorization": authorization_reference,
                    "execution_receipt": (
                        runtime.execution_receipt_reference
                    ),
                    "approved_scratch_root": approved_scratch_root_reference,
                    "run_root": _path_reference(
                        run_root,
                        "scratch run root",
                        regular_file=False,
                    ),
                    "layout": {
                        key: str(_canonical(layout[key]))
                        for key in _OUTPUT_NAMES
                    },
                    "evidence_directory_identity": (
                        evidence_directory_identity
                    ),
                    "seed_databases": seed_references,
                    "protected_identities": protected_references,
                    "outputs": output_references,
                    "backup_evidence": backup_evidence,
                    "seed_unchanged": True,
                    "final_drain": runtime.final_snapshot,
                    "aggregate_audit": runtime.aggregate_audit,
                }
                receipt["receipt_digest"] = _digest(receipt)
                receipt_path = Path(layout["receipt_path"])
                with receipt_path.open("xb") as handle:
                    handle.write(_canonical_bytes(receipt) + b"\n")
                load_scene_scratch_receipt(receipt_path)
        except BaseException as exc:
            cleanup_error = exc
        if cleanup_error is not None:
            if body_error is not None:
                body_error.add_note(
                    f"scratch cleanup also failed: {cleanup_error}"
                )
            else:
                raise cleanup_error


def run_scene_scratch_harness(
    *,
    declared_file_ids,
    consume_items,
    universe,
    state,
    scratch_runtime=None,
    scratch_layout=None,
    scene_runner=None,
    batch_size=None,
    execution_contract=None,
    phase_item_counts=None,
    phase_driver=None,
):
    """Invoke canonical Scene for exactly one declared target prefix."""
    declared = tuple(declared_file_ids)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in declared
    ):
        raise ValueError("declared file IDs must be positive integers")
    if (
        isinstance(consume_items, bool)
        or not isinstance(consume_items, int)
        or consume_items <= 0
    ):
        raise ValueError("consume_items must be a positive integer")
    if consume_items > len(declared):
        raise ValueError("declared Scene target sequence exhausted")
    layout = (
        scratch_runtime.layout
        if scratch_runtime is not None
        else scratch_layout
    )
    if not isinstance(layout, dict):
        raise ValueError("scratch runtime or layout is required")
    run_root = _canonical(layout["run_root"])
    for key, value in layout.items():
        if key in {"measurement_run_id", "run_root"}:
            continue
        path = _canonical(value)
        if path != run_root and run_root not in path.parents:
            raise ValueError("scratch harness writable path escapes run root")
        if "files" in path.name.lower() and path.suffix == ".db":
            raise ValueError("files database output is forbidden")
    prefix = declared[:consume_items]
    missing = sorted(set(prefix) - set(universe))
    if missing:
        raise ValueError("declared Scene target contains unknown file IDs")
    canonical_runner = scene_runner is None
    if canonical_runner:
        if scratch_runtime is None:
            raise ValueError(
                "canonical Scene scratch run requires scratch_runtime"
            )
        from services.converge_run import _run_scene_dimension
        scene_runner = _run_scene_dimension
    before = int(state.get("success", 0))
    kwargs = {
        "batch_size": batch_size,
        "scene_performance_telemetry": True,
    }
    if canonical_runner:
        kwargs.update({
            "scene_tag_session_factory": (
                scratch_runtime.scene_tag_session_factory
            ),
            "scene_signature_database": (
                scratch_runtime.scene_signature_database
            ),
            "connection_guard": scratch_runtime.connection_guard,
            "scene_execution_recorder": (
                scratch_runtime.scene_execution_recorder
            ),
        })
        authorized_targets = tuple(
            scratch_runtime.campaign.document["target_file_ids"]
        )
        recorder = scratch_runtime.scene_execution_recorder
        recorder.arm(authorized_targets, execution_contract=execution_contract)
        if phase_driver is not None:
            if not callable(phase_driver):
                raise TypeError("phase_driver must be callable")
            if phase_item_counts is not None:
                raise ValueError(
                    "formal phase driver cannot use fixed phase counts"
                )
            if declared != authorized_targets:
                raise ValueError(
                    "formal Scene declared targets must equal the authorized "
                    "campaign target sequence"
                )
            actual_prefix = tuple(
                phase_driver(
                    prefix,
                    universe,
                    state,
                    scene_runner,
                    kwargs,
                    recorder,
                )
            )
            if (
                not actual_prefix
                or actual_prefix != authorized_targets[:len(actual_prefix)]
                or len(actual_prefix) > consume_items
            ):
                raise RuntimeError(
                    "formal Scene result is not a nonempty authorized prefix"
                )
        else:
            if declared != authorized_targets[:len(declared)]:
                raise ValueError(
                    "canonical Scene declared targets must equal an authorized "
                    "campaign target prefix"
                )
            valid_phase_mapping = (
                isinstance(phase_item_counts, dict)
                and tuple(phase_item_counts) == (
                    "warmup",
                    "measurement",
                    "drain",
                )
            )
            if not valid_phase_mapping:
                raise ValueError(
                    "canonical Scene phases must partition the consumed prefix"
                )
            warmup = phase_item_counts["warmup"]
            measurement = phase_item_counts["measurement"]
            drain = phase_item_counts["drain"]
            if (
                any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (warmup, measurement, drain)
                )
                or warmup <= 0
                or measurement <= 0
                or drain < 0
                or warmup + measurement + drain != consume_items
            ):
                raise ValueError(
                    "canonical Scene phases must partition the consumed prefix"
                )
            offset = 0
            for phase, count in phase_item_counts.items():
                recorder.begin_phase(phase)
                if count:
                    scene_runner(
                        prefix[offset:offset + count],
                        universe,
                        state,
                        **kwargs,
                    )
                offset += count
            actual_prefix = prefix
    else:
        if phase_driver is not None:
            raise ValueError(
                "phase_driver requires the canonical Scene scratch runtime"
            )
        scene_runner(prefix, universe, state, **kwargs)
        actual_prefix = prefix
    completed = int(state.get("success", 0)) - before
    if completed != len(actual_prefix):
        raise RuntimeError("completed_items does not match consumed prefix")
    return {
        "schema": "scene_scratch_run.v1",
        "measurement_run_id": layout["measurement_run_id"],
        "consumed_items": len(actual_prefix),
        "completed_items": completed,
        "consumed_file_ids": actual_prefix,
    }
