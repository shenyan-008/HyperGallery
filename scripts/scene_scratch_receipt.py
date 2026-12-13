# PURPOSE: Seal and revalidate one Scene scratch runtime plus its prefix-scoped database result.
# WHEN: Finish or audit a Scene performance run before accepting its measurement manifest.
# MAINTAIN: Bind exact paths, identities, hashes, empty WALs, unchanged seeds, and aggregate equivalence.
# DO NOT: Create runtimes, mutate databases, inspect media, or accept caller-selected scratch ledgers.
"""Fail-closed Scene scratch receipt and result audit."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

from scripts.audit_tag_policy import (
    aggregate_source_summary_connection,
    has_reparse_component,
    sha256_file,
    source_store_summary_connection,
)
from scripts.sqlite_audit_image import acquire_sqlite_audit_set
from scripts.scene_execution_binding import (
    load_bound_scene_execution_receipt,
)
from scripts.stable_evidence_image import acquire_stable_evidence_image
from services.tag_store import TAG_STORE_SOURCES


RECEIPT_SCHEMA = "scene_scratch_receipt.v2"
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
    return _canonical(raw), int(details.st_dev), int(details.st_ino)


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
        raise ValueError("scratch receipt is not canonical JSON") from exc


def document_digest(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _duplicate_rejecting_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate scratch receipt key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite scratch receipt value: {value}")


def path_reference(path, label: str, *, regular_file: bool) -> dict:
    raw = _raw_absolute(path, label)
    if regular_file:
        canonical, device, inode = _identity(raw, label)
    else:
        if not raw.is_dir():
            raise FileNotFoundError(f"{label} is not a directory: {raw}")
        canonical = _canonical(raw)
        details = canonical.stat()
        device, inode = int(details.st_dev), int(details.st_ino)
    details = canonical.stat()
    result = {
        "path": str(canonical),
        "device": device,
        "inode": inode,
        "nlink": int(details.st_nlink),
    }
    if regular_file:
        result.update({
            "sha256": sha256_file(canonical),
            "size_bytes": int(details.st_size),
        })
    return result


def _verify_reference(
    value,
    label: str,
    *,
    regular_file: bool,
    require_single_link: bool = False,
) -> Path:
    expected = {"path", "device", "inode", "nlink"}
    if regular_file:
        expected |= {"sha256", "size_bytes"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} reference fields are incomplete")
    reference = path_reference(
        value["path"],
        label,
        regular_file=regular_file,
    )
    if reference != value:
        raise RuntimeError(f"{label} identity or sha256 changed")
    if require_single_link and reference["nlink"] != 1:
        raise RuntimeError(f"{label} must have exactly one hard link")
    return Path(reference["path"])


def require_empty_wal(path, label):
    wal = Path(str(path) + "-wal")
    if wal.exists() or wal.is_symlink():
        if has_reparse_component(wal) or not wal.is_file():
            raise ValueError(f"{label} WAL is not a regular file: {wal}")
        if wal.stat().st_size:
            raise RuntimeError(f"{label} has a nonempty WAL")


def require_no_sidecars(path, label):
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise RuntimeError(
                f"{label} has a remaining {suffix[1:].upper()} sidecar"
            )


@dataclass(frozen=True)
class VerifiedSceneScratchReceipt:
    receipt_path: Path
    measurement_run_id: str
    approved_scratch_root: Path
    run_root: Path
    scene_tag_database: Path
    scene_signature_database: Path
    aggregate_database: Path
    evidence_directory: Path
    evidence_directory_identity: dict
    authorization_reference: dict
    authorization: object
    campaign: object
    execution_reference: dict
    execution_receipt: object | None
    manifest_path: Path
    seed_scene_database: Path
    seed_signature_database: Path
    seed_aggregate_database: Path
    seed_databases: dict
    output_references: dict
    document: dict


def _load_scene_scratch_receipt_payload(
    path,
    payload,
    *,
    expected_sha256: str | None = None,
) -> VerifiedSceneScratchReceipt:
    """Validate one scratch receipt from bytes held by the caller."""
    receipt_path = _raw_absolute(path, "scratch receipt")
    if not receipt_path.is_file():
        raise FileNotFoundError(f"scratch receipt is not a file: {receipt_path}")
    if receipt_path.stat().st_nlink != 1:
        raise RuntimeError("scratch receipt must have exactly one hard link")
    if not isinstance(payload, bytes):
        raise TypeError("held scratch receipt payload must be bytes")
    if expected_sha256 is not None:
        actual_sha256 = hashlib.sha256(payload).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError("scratch receipt sha256 mismatch")
    try:
        document = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_duplicate_rejecting_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("scratch receipt is not strict UTF-8 JSON") from exc
    expected_keys = {
        "schema",
        "measurement_run_id",
        "authorization",
        "execution_receipt",
        "approved_scratch_root",
        "run_root",
        "layout",
        "evidence_directory_identity",
        "seed_databases",
        "protected_identities",
        "outputs",
        "backup_evidence",
        "seed_unchanged",
        "final_drain",
        "aggregate_audit",
        "receipt_digest",
    }
    if not isinstance(document, dict) or set(document) != expected_keys:
        raise ValueError("scratch receipt fields are incomplete")
    if document["schema"] != RECEIPT_SCHEMA:
        raise ValueError("scratch receipt schema is unsupported")
    digest_document = dict(document)
    digest = digest_document.pop("receipt_digest", None)
    if not isinstance(digest, str) or document_digest(digest_document) != digest:
        raise ValueError("scratch receipt digest mismatch")
    run_id = str(document["measurement_run_id"])
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("scratch receipt run ID is invalid")
    authorization_reference = document["authorization"]
    if (
        not isinstance(authorization_reference, dict)
        or set(authorization_reference) != {
            "path",
            "sha256",
            "canonical_digest",
            "authorization_digest",
            "execution_binding_digest",
        }
    ):
        raise ValueError(
            "scratch receipt authorization reference fields are incomplete"
        )
    authorization_path = _raw_absolute(
        authorization_reference["path"],
        "scratch authorization",
    )
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization,
    )

    with acquire_stable_evidence_image(
        authorization_path.parent,
        {"authorization": authorization_path},
    ) as authorization_image:
        held_authorization = authorization_image.json("authorization")
        if (
            held_authorization.sha256 != authorization_reference["sha256"]
            or held_authorization.canonical_digest
            != authorization_reference["canonical_digest"]
        ):
            raise ValueError(
                "scratch receipt authorization content mismatch"
            )
        authorization = load_scene_scratch_authorization(
            authorization_path,
            expected_measurement_run_id=run_id,
        )
        if (
            authorization.authorization_digest
            != authorization_reference["authorization_digest"]
            or authorization.execution_binding_digest
            != authorization_reference["execution_binding_digest"]
        ):
            raise ValueError(
                "scratch receipt authorization digest mismatch"
            )
    campaign = authorization.campaign
    approved_root = _verify_reference(
        document["approved_scratch_root"],
        "approved scratch root",
        regular_file=False,
    )
    run_root = _verify_reference(
        document["run_root"],
        "scratch run root",
        regular_file=False,
    )
    if run_root != approved_root / run_id:
        raise ValueError("scratch receipt run root is not approved")
    if (
        authorization.approved_scratch_root != approved_root
        or authorization.run_root != run_root
    ):
        raise ValueError(
            "scratch receipt authorization root binding mismatch"
        )
    layout = document["layout"]
    if not isinstance(layout, dict) or set(layout) != set(_OUTPUT_NAMES):
        raise ValueError("scratch receipt layout is incomplete")
    expected_layout = {
        key: str(run_root / name) for key, name in _OUTPUT_NAMES.items()
    }
    if layout != expected_layout:
        raise ValueError("scratch receipt layout is not exact")
    if receipt_path.resolve() != Path(layout["receipt_path"]):
        raise ValueError("scratch receipt path does not match its layout")
    evidence = Path(layout["evidence_directory"])
    evidence = _verify_reference(
        document["evidence_directory_identity"],
        "scratch evidence directory",
        regular_file=False,
    )
    if evidence != Path(layout["evidence_directory"]):
        raise ValueError("scratch evidence directory has an unexpected path")
    execution_reference = document["execution_receipt"]
    if (
        not isinstance(execution_reference, dict)
        or set(execution_reference) != {
            "path",
            "sha256",
            "canonical_digest",
            "seal_digest",
            "execution_binding_digest",
        }
    ):
        raise ValueError(
            "scratch execution receipt reference fields are incomplete"
        )
    execution_seal_path = _raw_absolute(
        execution_reference["path"],
        "scratch execution seal",
    )
    if execution_seal_path != evidence / "scene-execution-seal.json":
        raise ValueError("scratch execution seal path is not exact")
    seeds = document["seed_databases"]
    if not isinstance(seeds, dict) or set(seeds) != {
        "wd", "ram", "scene", "user", "signatures", "aggregate"
    }:
        raise ValueError("scratch receipt seed databases are incomplete")
    if seeds != campaign.document["seed_databases"]:
        raise ValueError(
            "scratch receipt seed databases differ from the campaign"
        )
    seed_paths = {
        key: _verify_reference(
            value,
            f"scratch seed {key}",
            regular_file=True,
        )
        for key, value in seeds.items()
    }
    outputs = document["outputs"]
    if not isinstance(outputs, dict) or set(outputs) != {
        "scene_tag_database",
        "scene_signature_database",
        "aggregate_database",
    }:
        raise ValueError("scratch receipt outputs are incomplete")
    output_paths = {}
    for key, value in outputs.items():
        output = _verify_reference(
            value,
            f"scratch output {key}",
            regular_file=True,
            require_single_link=True,
        )
        if output != Path(layout[key]):
            raise ValueError(f"scratch output {key} has an unexpected path")
        require_no_sidecars(output, f"scratch output {key}")
        output_paths[key] = output
    output_identities = {
        (value["device"], value["inode"]) for value in outputs.values()
    }
    seed_identities = {
        (value["device"], value["inode"]) for value in seeds.values()
    }
    if len(output_identities) != 3 or output_identities & seed_identities:
        raise RuntimeError("scratch output collides with a seed identity")
    protected = document["protected_identities"]
    if not isinstance(protected, list):
        raise ValueError("scratch protected identities are invalid")
    if protected != campaign.document["required_protected_references"]:
        raise ValueError(
            "scratch protected identities differ from the campaign"
        )
    protected_identities = set()
    for item in protected:
        if not isinstance(item, dict) or set(item) != {
            "path", "device", "inode", "nlink"
        }:
            raise ValueError("scratch protected identity fields are incomplete")
        try:
            protected_path = _raw_absolute(
                item["path"],
                "scratch protected identity",
            )
            details = protected_path.stat()
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                "scratch protected identity is unavailable"
            ) from exc
        actual_reference = {
            "path": str(_canonical(protected_path)),
            "device": int(details.st_dev),
            "inode": int(details.st_ino),
            "nlink": int(details.st_nlink),
        }
        if actual_reference != item:
            raise RuntimeError("scratch protected identity changed")
        protected_identities.add((item["device"], item["inode"]))
    required_seed_protection = {
        (
            value["path"],
            value["device"],
            value["inode"],
            value["nlink"],
        )
        for value in seeds.values()
    }
    actual_protection = {
        (
            value["path"],
            value["device"],
            value["inode"],
            value["nlink"],
        )
        for value in protected
    }
    if not required_seed_protection <= actual_protection:
        raise ValueError(
            "scratch protected identities omit a seed database"
        )
    if output_identities & protected_identities:
        raise RuntimeError("scratch output has a protected identity")
    backups = document["backup_evidence"]
    if not isinstance(backups, dict) or set(backups) != set(outputs):
        raise ValueError("scratch backup evidence is incomplete")
    expected_backup_pairs = {
        "scene_tag_database": (
            seed_paths["scene"],
            output_paths["scene_tag_database"],
        ),
        "scene_signature_database": (
            seed_paths["signatures"],
            output_paths["scene_signature_database"],
        ),
        "aggregate_database": (
            seed_paths["aggregate"],
            output_paths["aggregate_database"],
        ),
    }
    for key, (source, destination) in expected_backup_pairs.items():
        value = backups[key]
        if (
            not isinstance(value, dict)
            or value.get("source") != str(source)
            or value.get("destination") != str(destination)
            or value.get("quick_check") != "ok"
        ):
            raise ValueError(f"scratch backup evidence mismatch: {key}")
    if document["seed_unchanged"] is not True:
        raise ValueError("scratch receipt does not prove unchanged seeds")
    final_drain = document["final_drain"]
    if (
        not isinstance(final_drain, dict)
        or final_drain.get("pending_generations") != 0
    ):
        raise ValueError("scratch receipt drain is incomplete")
    final_sources = final_drain.get("sources")
    if not isinstance(final_sources, dict):
        raise ValueError("scratch receipt final source drain is incomplete")
    aggregate_audit = document["aggregate_audit"]
    if (
        not isinstance(aggregate_audit, dict)
        or aggregate_audit.get("status") != "equivalent"
    ):
        raise ValueError("scratch receipt aggregate audit is incomplete")
    return VerifiedSceneScratchReceipt(
        receipt_path=receipt_path.resolve(),
        measurement_run_id=run_id,
        approved_scratch_root=approved_root,
        run_root=run_root,
        scene_tag_database=output_paths["scene_tag_database"],
        scene_signature_database=output_paths[
            "scene_signature_database"
        ],
        aggregate_database=output_paths["aggregate_database"],
        evidence_directory=evidence,
        evidence_directory_identity=document[
            "evidence_directory_identity"
        ],
        authorization_reference=authorization_reference,
        authorization=authorization,
        campaign=campaign,
        execution_reference=execution_reference,
        execution_receipt=None,
        manifest_path=Path(layout["manifest_path"]),
        seed_scene_database=seed_paths["scene"],
        seed_signature_database=seed_paths["signatures"],
        seed_aggregate_database=seed_paths["aggregate"],
        seed_databases=seeds,
        output_references=outputs,
        document=document,
    )


def load_scene_scratch_receipt(
    path,
    *,
    expected_sha256: str | None = None,
) -> VerifiedSceneScratchReceipt:
    """Reload one receipt only from bytes held under a stable file lease."""
    receipt_path = _raw_absolute(path, "scratch receipt")
    with acquire_stable_evidence_image(
        receipt_path.parent,
        {"scratch_receipt": receipt_path},
    ) as receipt_image:
        held = receipt_image.json("scratch_receipt")
        receipt = _load_scene_scratch_receipt_payload(
            held.path,
            held.payload,
            expected_sha256=expected_sha256,
        )
        with acquire_sqlite_audit_set({
            "signatures": receipt.scene_signature_database,
        }) as audit_set:
            return load_bound_scene_execution_receipt(
                receipt,
                audit_set,
            )


def _query_rows(audit_set, label, sql, parameters=()):
    connection = audit_set.connect(label)
    try:
        return connection.execute(sql, parameters).fetchall()
    finally:
        connection.close()


def _query_digest(audit_set, label, sql, parameters=()):
    connection = audit_set.connect(label)
    digest = hashlib.sha256()
    count = 0
    try:
        for row in connection.execute(sql, parameters):
            payload = canonical_bytes(list(row))
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
            count += 1
    finally:
        connection.close()
    return count, digest.hexdigest()


def _without_target_clause(target_ids):
    values = ",".join(str(value) for value in sorted(target_ids))
    return f"file_id NOT IN ({values})"


def _source_summary(audit_set, label, source):
    connection = audit_set.connect(label)
    try:
        return source_store_summary_connection(connection, source)
    finally:
        connection.close()


def _aggregate_summary(audit_set, label, source):
    connection = audit_set.connect(label)
    try:
        return aggregate_source_summary_connection(connection, source)
    finally:
        connection.close()


def _require_bound_image(audit_set, label, reference):
    image = audit_set.image(label)
    expected = (
        Path(reference["path"]),
        int(reference["device"]),
        int(reference["inode"]),
        int(reference["size_bytes"]),
        int(reference["nlink"]),
        reference["sha256"],
    )
    actual = (
        image.path,
        image.device,
        image.inode,
        image.size_bytes,
        image.nlink,
        image.sha256,
    )
    if actual != expected:
        raise RuntimeError(f"SQLite audit image is not receipt-bound: {label}")


def audit_scene_scratch_databases(
    *,
    scratch_receipt,
    expected_receipt_sha256,
    source_paths,
    expected_file_ids,
    current_signature,
):
    """Audit only held, deserialized images from one physical DB lease."""
    receipt_path = _raw_absolute(scratch_receipt, "scratch receipt")
    with acquire_stable_evidence_image(
        receipt_path.parent,
        {"scratch_receipt": receipt_path},
    ) as receipt_image:
        held = receipt_image.json("scratch_receipt")
        receipt = _load_scene_scratch_receipt_payload(
            held.path,
            held.payload,
            expected_sha256=expected_receipt_sha256,
        )
        return _audit_loaded_scene_scratch_databases(
            receipt=receipt,
            source_paths=source_paths,
            expected_file_ids=expected_file_ids,
            current_signature=current_signature,
        )


def _audit_loaded_scene_scratch_databases(
    *,
    receipt,
    source_paths,
    expected_file_ids,
    current_signature,
):
    if not isinstance(source_paths, dict) or set(source_paths) != {
        "wd", "ram", "user"
    }:
        raise ValueError("campaign source paths must be wd, ram, and user")
    declared = tuple(expected_file_ids)
    if (
        not declared
        or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            for value in declared
        )
    ):
        raise ValueError("Scene audit target file IDs are invalid")
    target_ids = set(declared)
    if len(target_ids) != len(declared):
        raise ValueError("Scene audit target file IDs must be unique")
    if not isinstance(current_signature, str) or not current_signature:
        raise ValueError("current Scene signature is required")
    paths = {
        "source_wd": Path(source_paths["wd"]),
        "source_ram": Path(source_paths["ram"]),
        "source_user": Path(source_paths["user"]),
        "scene": receipt.scene_tag_database,
        "seed_scene": receipt.seed_scene_database,
        "signatures": receipt.scene_signature_database,
        "seed_signatures": receipt.seed_signature_database,
        "aggregate": receipt.aggregate_database,
        "seed_aggregate": receipt.seed_aggregate_database,
    }
    with acquire_sqlite_audit_set(paths) as audit_set:
        _require_bound_image(
            audit_set,
            "scene",
            receipt.output_references["scene_tag_database"],
        )
        _require_bound_image(
            audit_set,
            "signatures",
            receipt.output_references["scene_signature_database"],
        )
        _require_bound_image(
            audit_set,
            "aggregate",
            receipt.output_references["aggregate_database"],
        )
        _require_bound_image(
            audit_set,
            "seed_scene",
            receipt.seed_databases["scene"],
        )
        _require_bound_image(
            audit_set,
            "seed_signatures",
            receipt.seed_databases["signatures"],
        )
        _require_bound_image(
            audit_set,
            "seed_aggregate",
            receipt.seed_databases["aggregate"],
        )
        for source in ("wd", "ram", "user"):
            _require_bound_image(
                audit_set,
                f"source_{source}",
                receipt.seed_databases[source],
            )
        receipt = load_bound_scene_execution_receipt(
            receipt,
            audit_set,
        )
        return _audit_held_scene_images(
            audit_set,
            target_ids=target_ids,
            current_signature=current_signature,
        )


def _audit_held_scene_images(
    audit_set,
    *,
    target_ids,
    current_signature,
):
    values = ",".join(str(value) for value in sorted(target_ids))
    grouped = _query_rows(
        audit_set,
        "scene",
        "SELECT file_id,COUNT(*),COUNT(DISTINCT rank),MIN(rank),MAX(rank),"
        "SUM(confidence IS NULL) FROM file_tags WHERE file_id IN ("
        + values
        + ") GROUP BY file_id ORDER BY file_id",
    )
    if {int(row[0]) for row in grouped} != target_ids:
        raise ValueError("scene prefix rows contain missing file IDs")
    if any(
        tuple(int(value) for value in row[1:]) != (25, 25, 1, 25, 0)
        for row in grouped
    ):
        raise ValueError("scene prefix rows must contain ranks 1 through 25")
    nonprefix = _without_target_clause(target_ids)
    association_sql = (
        "SELECT file_id,tag_id,source,confidence,rank FROM file_tags WHERE "
        + nonprefix
        + " ORDER BY file_id,tag_id,source,id"
    )
    if _query_digest(
        audit_set,
        "scene",
        association_sql,
    ) != _query_digest(audit_set, "seed_scene", association_sql):
        raise RuntimeError("scene nonprefix associations changed from seed")

    seed_tags = _query_rows(
        audit_set,
        "seed_scene",
        "SELECT id,name,created_time FROM tags ORDER BY id",
    )
    output_tags = _query_rows(
        audit_set,
        "scene",
        "SELECT id,name,created_time FROM tags ORDER BY id",
    )
    output_tag_map = {int(row[0]): tuple(row[1:]) for row in output_tags}
    if any(
        output_tag_map.get(int(row[0])) != tuple(row[1:])
        for row in seed_tags
    ):
        raise RuntimeError("scene seed tags changed")
    seed_tag_ids = {int(row[0]) for row in seed_tags}
    target_tag_ids = {
        int(row[0]) for row in _query_rows(
            audit_set,
            "scene",
            "SELECT DISTINCT tag_id FROM file_tags WHERE file_id IN ("
            + values
            + ")",
        )
    }
    if set(output_tag_map) - seed_tag_ids - target_tag_ids:
        raise RuntimeError("scene added tags are not prefix-referenced")

    signatures = _query_rows(
        audit_set,
        "signatures",
        "SELECT file_id,dimension,signature FROM artifact_sig "
        "WHERE file_id IN (" + values + ") AND dimension='scene' "
        "ORDER BY file_id",
    )
    expected_signatures = [
        (file_id, "scene", current_signature)
        for file_id in sorted(target_ids)
    ]
    if signatures != expected_signatures:
        raise ValueError("Scene prefix signatures are not current")
    failure_count = int(_query_rows(
        audit_set,
        "signatures",
        "SELECT COUNT(*) FROM artifact_failure WHERE file_id IN ("
        + values
        + ") AND dimension='scene'",
    )[0][0])
    if failure_count:
        raise ValueError("Scene prefix contains failure rows")
    complement = (
        "NOT (file_id IN (" + values + ") AND dimension='scene')"
    )
    for table, columns in (
        ("artifact_sig", "file_id,dimension,signature,updated_at"),
        (
            "artifact_failure",
            "file_id,dimension,signature,error_code,updated_at",
        ),
    ):
        sql = (
            f"SELECT {columns} FROM {table} WHERE {complement} "
            "ORDER BY file_id,dimension"
        )
        if _query_digest(
            audit_set,
            "signatures",
            sql,
        ) != _query_digest(audit_set, "seed_signatures", sql):
            raise RuntimeError(
                f"non-target signature ledger changed: {table}"
            )

    audit_sources = {}
    labels = {
        "wd": "source_wd",
        "ram": "source_ram",
        "scene": "scene",
        "user": "source_user",
    }
    for source in TAG_STORE_SOURCES:
        authoritative = _source_summary(
            audit_set,
            labels[source],
            source,
        )
        derived = _aggregate_summary(audit_set, "aggregate", source)
        left = dict(authoritative)
        right = dict(derived)
        left.pop("quick_check", None)
        right.pop("quick_check", None)
        equivalent = left == right
        audit_sources[source] = {"equivalent": equivalent}
        if not equivalent:
            raise RuntimeError(f"aggregate {source} mismatch")
        if source != "scene":
            seed_summary = _aggregate_summary(
                audit_set,
                "seed_aggregate",
                source,
            )
            if seed_summary != derived:
                raise RuntimeError(
                    f"aggregate non-Scene source changed: {source}"
                )

    aggregate_nonprefix_sql = (
        "SELECT file_id,source_tag_id,row_source,confidence,rank "
        "FROM aggregate_file_tags WHERE store_source='scene' AND "
        + nonprefix
        + " ORDER BY file_id,source_tag_id,row_source"
    )
    if _query_digest(
        audit_set,
        "aggregate",
        aggregate_nonprefix_sql,
    ) != _query_digest(
        audit_set,
        "seed_aggregate",
        aggregate_nonprefix_sql,
    ):
        raise RuntimeError("aggregate Scene nonprefix associations changed")
    seed_aggregate_tags = _query_rows(
        audit_set,
        "seed_aggregate",
        "SELECT source_tag_id,name,created_time FROM aggregate_tags "
        "WHERE store_source='scene' ORDER BY source_tag_id",
    )
    aggregate_tags = _query_rows(
        audit_set,
        "aggregate",
        "SELECT source_tag_id,name,created_time FROM aggregate_tags "
        "WHERE store_source='scene' ORDER BY source_tag_id",
    )
    aggregate_tag_map = {
        int(row[0]): tuple(row[1:]) for row in aggregate_tags
    }
    if any(
        aggregate_tag_map.get(int(row[0])) != tuple(row[1:])
        for row in seed_aggregate_tags
    ):
        raise RuntimeError("aggregate Scene seed tags changed")
    seed_aggregate_tag_ids = {
        int(row[0]) for row in seed_aggregate_tags
    }
    if set(aggregate_tag_map) - seed_aggregate_tag_ids - target_tag_ids:
        raise RuntimeError(
            "aggregate added Scene tags are not prefix-referenced"
        )
    return {"status": "equivalent", "sources": audit_sources}
