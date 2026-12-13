# PURPOSE: Apply an explicit, resumable tag-schema migration and publish a verified derived aggregate. WHEN: Preflight or migrate one approved profile with a unique run ID. MAINTAIN: Keep backups non-overwriting, stages receipt-driven, and protected applies fail-closed. DO NOT: Run on service startup, restore backups, alter unrelated databases, or follow links.
"""Explicit preflight and resumable apply for the tag aggregate migration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from models.database import (
    SCENE_RANK_INDEX_DDL,
    TAG_QUERY_INDEX_NAME,
    TAG_STORE_CHANGE_TABLE_DDL,
    _validate_final_tag_store_schema,
)
from scripts.audit_tag_policy import (
    audit_tag_policy,
    connect_read_only as _connect_read_only,
    database_inventory as _inventory,
    has_reparse_component as _has_reparse_component,
    sha256_file as _sha256,
    source_store_summary,
)
from scripts.sqlite_online_backup import backup_database
from scripts.tag_aggregate_migration_support import (
    RANK_ALTER_DDL,
    RANK_ALTER_APPLY_DDL,
    _ancillary_database_hashes,
    _apply_source_schema as _apply_source_schema_support,
    _backup_recovery_group,
    _complete_stage,
    _discover_profile,
    _is_within,
    _load_completed_stage,
    _load_protected_receipt,
    _protected_apply_required,
    _read_json,
    _record_failure,
    _resolve_input,
    _utc_now,
    _validate_apply_boundary,
    _validate_common_paths,
    _validate_protected_receipt_fingerprints,
    _write_json_exclusive,
)
from services.tag_aggregate import (
    AGGREGATE_RECEIPT_VERSION,
    TAG_AGGREGATE_SCHEMA_DDL,
    create_aggregate_schema,
    database_schema_sha256,
)
from services.tag_store import TAG_STORE_SOURCES


APPROVED_SCHEMA_OPERATION = "tag_store_rank_changes_and_aggregate_v1"


def _apply_source_schema(path: Path, source: str) -> None:
    _apply_source_schema_support(
        path,
        source,
        rank_alter_apply_ddl=RANK_ALTER_APPLY_DDL,
    )


def _writer_state(repository_root, profile, database_dir):
    from services.local_process_control import _powershell_processes, find_local_processes

    scoped = find_local_processes(repo_dir=str(repository_root), profile=profile)
    processes = {
        int(item["pid"]): {"pid": int(item["pid"]), "role": item["role"]}
        for item in scoped.get("processes", [])
    }
    rows, raw_error = _powershell_processes()
    repository_text = str(Path(repository_root).resolve()).replace("/", "\\").lower()
    database_text = str(Path(database_dir).resolve()).replace("/", "\\").lower()
    profile_text = str(profile).lower()
    for row in rows:
        command = str(row.get("CommandLine") or "")
        normalized = command.replace("/", "\\").lower()
        controller = any(marker in normalized for marker in (
            "services.local_supervisor",
            "services.local_runner",
        ))
        gallery = any(marker in normalized for marker in (
            " app.py",
            "\\app.py",
            "run_named_profile.py",
            "uvicorn",
        ))
        cli_writer = any(marker in normalized for marker in (
            "\\cli.py task",
            " cli.py task",
            "\\cli.py process",
            " cli.py process",
            "\\cli.py scan",
            " cli.py scan",
        ))
        if not (controller or gallery or cli_writer):
            continue
        profile_matches = (
            f"--profile {profile_text}" in normalized
            or f"--profile={profile_text}" in normalized
        )
        if (
            not controller
            and repository_text not in normalized
            and database_text not in normalized
            and not ((gallery or cli_writer) and profile_matches)
        ):
            continue
        pid = int(row.get("ProcessId") or 0)
        role = "controller" if controller else ("gallery" if gallery else "cli")
        processes[pid] = {"pid": pid, "role": role}
    error = scoped.get("error") or raw_error
    return {
        "count": len(processes),
        "error": error,
        "processes": [processes[pid] for pid in sorted(processes)],
    }

def _write_evidence(path, result):
    _write_json_exclusive(Path(path), result)

def _git_identity(repository_root: Path) -> dict:
    repository_root = Path(repository_root).resolve()

    def git(*arguments):
        completed = subprocess.run(
            ["git", "-C", str(repository_root), *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return completed.stdout.strip()

    return {
        "head": git("rev-parse", "HEAD"),
        "master": git("rev-parse", "master"),
        "implementation_tree_hash": git("rev-parse", "HEAD^{tree}"),
    }

def _migrate_source_stage(
    *,
    path: Path,
    source: str,
    expected_content: dict,
    stage_dir: Path,
    run_id: str,
    fault_hook=None,
) -> dict:
    stage = f"source:{source}"
    completed = _load_completed_stage(stage_dir, stage, run_id)
    if completed is not None:
        current = source_store_summary(path, source)
        if current != completed.get("after"):
            raise RuntimeError(f"completed source stage drift: {source}")
        if database_schema_sha256(path) != completed.get("schema_sha256"):
            raise RuntimeError(f"completed source schema drift: {source}")
        error = _validate_final_tag_store_schema(source, str(path))
        if error:
            raise RuntimeError(error)
        return completed
    before = source_store_summary(path, source)
    if before != expected_content:
        raise RuntimeError(f"source content changed before DDL: {source}")
    _apply_source_schema(path, source)
    after = source_store_summary(path, source)
    if after != expected_content:
        raise RuntimeError(f"source content changed during DDL: {source}")
    return _complete_stage(
        stage_dir,
        stage,
        run_id,
        {
            "after": after,
            "before": before,
            "database": str(path),
            "schema_sha256": database_schema_sha256(path),
        },
        fault_hook,
    )

def _copy_source_to_aggregate(
    source_connection: sqlite3.Connection,
    aggregate_connection: sqlite3.Connection,
    source: str,
) -> None:
    tag_columns = {
        str(row[1]) for row in source_connection.execute("PRAGMA table_info('tags')")
    }
    created = "created_time" if "created_time" in tag_columns else "NULL"
    cursor = source_connection.execute(
        f"SELECT id,name,{created} FROM tags ORDER BY id"
    )
    while True:
        rows = cursor.fetchmany(4096)
        if not rows:
            break
        aggregate_connection.executemany(
            "INSERT INTO aggregate_tags"
            "(store_source,source_tag_id,name,created_time) VALUES (?,?,?,?)",
            [(source, int(row[0]), row[1], row[2]) for row in rows],
        )
    cursor = source_connection.execute(
        "SELECT file_id,tag_id,source,confidence,rank "
        "FROM file_tags ORDER BY file_id,tag_id,source,id"
    )
    while True:
        rows = cursor.fetchmany(4096)
        if not rows:
            break
        aggregate_connection.executemany(
            "INSERT INTO aggregate_file_tags"
            "(store_source,file_id,source_tag_id,row_source,confidence,rank) "
            "VALUES (?,?,?,?,?,?)",
            [
                (
                    source,
                    int(row[0]),
                    int(row[1]),
                    str(row[2]),
                    int(row[3] or 0),
                    None if row[4] is None else int(row[4]),
                )
                for row in rows
            ],
        )

def _build_pending_database(
    *,
    database: Path,
    profile: str,
    sources: dict,
    pending: Path,
) -> dict:
    states = {}
    for source, path in sources.items():
        summary = source_store_summary(path, source)
        states[source] = (summary["generation"], summary["maximum_change_id"])
    if pending.exists() or pending.is_symlink():
        audit = audit_tag_policy(
            database,
            profile=profile,
            aggregate_database=pending,
        )
        return {
            "aggregate_schema_sha256": database_schema_sha256(pending),
            "audit": audit,
            "database": str(pending),
            "quick_check": "ok",
            "reused_existing_pending": True,
            "source_states": {
                source: list(states[source]) for source in TAG_STORE_SOURCES
            },
        }
    pending.parent.mkdir(parents=False, exist_ok=True)
    descriptor = os.open(pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    aggregate_connection = sqlite3.connect(pending, timeout=60)
    try:
        aggregate_connection.execute("PRAGMA foreign_keys=ON")
        aggregate_connection.execute("BEGIN IMMEDIATE")
        create_aggregate_schema(aggregate_connection, source_states=states)
        for source, path in sources.items():
            source_connection = _connect_read_only(path)
            try:
                _copy_source_to_aggregate(
                    source_connection, aggregate_connection, source
                )
            finally:
                source_connection.close()
        aggregate_connection.commit()
        if aggregate_connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError("pending aggregate quick_check failed")
    except Exception:
        aggregate_connection.rollback()
        raise
    finally:
        aggregate_connection.close()
    audit = audit_tag_policy(
        database,
        profile=profile,
        aggregate_database=pending,
    )
    return {
        "aggregate_schema_sha256": database_schema_sha256(pending),
        "audit": audit,
        "database": str(pending),
        "quick_check": "ok",
        "reused_existing_pending": False,
        "source_states": {
            source: list(states[source]) for source in TAG_STORE_SOURCES
        },
    }

def _aggregate_build_stage(
    *,
    database: Path,
    profile: str,
    sources: dict,
    aggregate: Path,
    pending: Path,
    stage_dir: Path,
    run_id: str,
    fault_hook=None,
) -> dict:
    completed = _load_completed_stage(stage_dir, "aggregate_build", run_id)
    if completed is not None:
        candidate = aggregate if aggregate.is_file() else pending
        audit_tag_policy(database, profile=profile, aggregate_database=candidate)
        if database_schema_sha256(candidate) != completed["aggregate_schema_sha256"]:
            raise RuntimeError("completed aggregate build stage drift")
        return completed
    details = _build_pending_database(
        database=database,
        profile=profile,
        sources=sources,
        pending=pending,
    )
    return _complete_stage(
        stage_dir,
        "aggregate_build",
        run_id,
        details,
        fault_hook,
    )

def _equivalence_stage(
    *,
    database: Path,
    profile: str,
    aggregate: Path,
    pending: Path,
    stage_dir: Path,
    run_id: str,
    fault_hook=None,
) -> dict:
    completed = _load_completed_stage(stage_dir, "equivalence_audit", run_id)
    candidate = aggregate if aggregate.is_file() else pending
    if completed is not None:
        current = audit_tag_policy(
            database, profile=profile, aggregate_database=candidate
        )
        if current != completed.get("audit"):
            raise RuntimeError("completed equivalence audit drift")
        return completed
    audit = audit_tag_policy(
        database, profile=profile, aggregate_database=candidate
    )
    return _complete_stage(
        stage_dir,
        "equivalence_audit",
        run_id,
        {"audit": audit},
        fault_hook,
    )

def _profile_binding_sha256(
    *, database: Path, profile: str, aggregate: Path, sources: dict
) -> str:
    payload = {
        "profile": profile,
        "database_dir": str(database),
        "aggregate_database": str(aggregate),
        "source_databases": {
            source: str(sources[source]) for source in TAG_STORE_SOURCES
        },
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

def _runtime_receipt_payload(
    *, database: Path, profile: str, aggregate: Path, sources: dict
) -> dict:
    return {
        "receipt_version": AGGREGATE_RECEIPT_VERSION,
        "status": "published",
        "publication": "atomic_rename",
        "profile": profile,
        "aggregate_database": str(aggregate),
        "source_databases": {
            source: str(sources[source]) for source in TAG_STORE_SOURCES
        },
        "profile_binding_sha256": _profile_binding_sha256(
            database=database,
            profile=profile,
            aggregate=aggregate,
            sources=sources,
        ),
        "aggregate_schema_sha256": database_schema_sha256(aggregate),
        "source_schema_sha256": {
            source: database_schema_sha256(sources[source])
            for source in TAG_STORE_SOURCES
        },
    }

def _atomic_rename_no_replace(source: Path, destination: Path) -> None:
    if os.name != "nt":
        raise RuntimeError("atomic no-replace publication requires Windows")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"publication destination already exists: {destination}")
    os.rename(source, destination)

def _publication_stage(
    *,
    database: Path,
    profile: str,
    sources: dict,
    aggregate: Path,
    pending: Path,
    receipt_path: Path,
    pending_receipt: Path,
    stage_dir: Path,
    run_id: str,
    fault_hook=None,
) -> dict:
    completed = _load_completed_stage(stage_dir, "publication", run_id)
    if completed is not None:
        if not aggregate.is_file() or not receipt_path.is_file():
            raise RuntimeError("published aggregate or receipt is missing")
        expected = _runtime_receipt_payload(
            database=database,
            profile=profile,
            aggregate=aggregate,
            sources=sources,
        )
        if _read_json(receipt_path) != expected:
            raise RuntimeError("published runtime receipt drift")
        audit_tag_policy(database, profile=profile, aggregate_database=aggregate)
        return completed
    if not aggregate.exists():
        if not pending.is_file():
            raise FileNotFoundError(f"pending aggregate does not exist: {pending}")
        _atomic_rename_no_replace(pending, aggregate)
    elif not aggregate.is_file() or pending.exists():
        raise RuntimeError("aggregate publication path is ambiguous")
    audit_tag_policy(database, profile=profile, aggregate_database=aggregate)
    payload = _runtime_receipt_payload(
        database=database,
        profile=profile,
        aggregate=aggregate,
        sources=sources,
    )
    if receipt_path.exists():
        if not receipt_path.is_file() or _read_json(receipt_path) != payload:
            raise RuntimeError("existing runtime receipt does not match publication")
    else:
        if pending_receipt.exists():
            if not pending_receipt.is_file() or _read_json(pending_receipt) != payload:
                raise RuntimeError("pending runtime receipt mismatch")
        else:
            _write_json_exclusive(pending_receipt, payload)
        _atomic_rename_no_replace(pending_receipt, receipt_path)
    return _complete_stage(
        stage_dir,
        "publication",
        run_id,
        {
            "aggregate_database": str(aggregate),
            "aggregate_sha256": _sha256(aggregate),
            "runtime_receipt": str(receipt_path),
            "runtime_receipt_sha256": _sha256(receipt_path),
        },
        fault_hook,
    )

def preflight_tag_aggregate(
    database_dir,
    backup_dir,
    evidence_json,
    *,
    apply=False,
    run_id=None,
    resume=False,
    protected_approval_receipt=None,
    repository_root=REPOSITORY_ROOT,
    fault_hook=None,
):
    database, backup, evidence, stage_dir = _validate_common_paths(
        database_dir,
        backup_dir,
        evidence_json,
        apply=apply,
        resume=resume,
        run_id=run_id,
    )
    if apply:
        _validate_apply_boundary(database, backup, evidence, repository_root)
    profile, sources, signature, aggregate = _discover_profile(database)
    receipt_path = Path(str(aggregate) + ".receipt.json")
    pending = aggregate.with_name(f".{aggregate.name}.pending-{run_id}") if apply else None
    pending_receipt = (
        receipt_path.with_name(f".{receipt_path.name}.pending-{run_id}")
        if apply else None
    )
    protected_receipt_path = None
    protected_receipt = None
    protected = bool(apply and _protected_apply_required(
        database, profile, Path(repository_root)
    ))
    if protected:
        protected_receipt_path, protected_receipt = _load_protected_receipt(
            protected_approval_receipt,
            database=database,
            profile=profile,
            run_id=run_id,
            repository_root=repository_root,
            approved_schema_operation=APPROVED_SCHEMA_OPERATION,
        )
    if apply and not resume:
        for label, path in (
            ("aggregate database", aggregate),
            ("runtime receipt", receipt_path),
            ("pending aggregate", pending),
            ("pending runtime receipt", pending_receipt),
        ):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"{label} already exists: {path}")
    if not apply and (
        aggregate.exists() or aggregate.is_symlink()
        or receipt_path.exists() or receipt_path.is_symlink()
    ):
        raise FileExistsError("aggregate or runtime receipt already exists")

    writers = _writer_state(repository_root, profile, database)
    if writers.get("error"):
        raise RuntimeError(f"writer state unavailable: {writers['error']}")
    if writers.get("count"):
        raise RuntimeError(
            f"tag aggregate migration requires zero writers: {writers['count']}"
        )

    started_at = _utc_now()
    if resume:
        manifest = _read_json(evidence)
        expected_manifest = {
            "apply": True,
            "backup_directory": str(backup),
            "database_directory": str(database),
            "profile": profile,
            "run_id": run_id,
            "stage_directory": str(stage_dir),
        }
        for key, value in expected_manifest.items():
            if manifest.get(key) != value:
                raise ValueError(f"resume manifest mismatch: {key}")
        source_inventory = manifest.get("source_stores")
        signature_inventory = manifest.get("artifact_signatures")
        authoritative_content = manifest.get("authoritative_content")
        ancillary_before = manifest.get("unchanged_database_sha256")
        if (
            not isinstance(source_inventory, dict)
            or set(source_inventory) != set(TAG_STORE_SOURCES)
            or not isinstance(signature_inventory, dict)
            or not isinstance(authoritative_content, dict)
            or set(authoritative_content) != set(TAG_STORE_SOURCES)
            or not isinstance(ancillary_before, dict)
        ):
            raise RuntimeError("resume manifest inventory is incomplete")
        if protected_receipt_path is not None and (
            manifest.get("protected_approval_receipt") != str(protected_receipt_path)
            or manifest.get("protected_approval_receipt_sha256")
            != _sha256(protected_receipt_path)
        ):
            raise ValueError("protected approval receipt drift before resume")
        if _sha256(signature) != signature_inventory["sha256"]:
            raise RuntimeError("artifact signature database drift before resume")
        if _ancillary_database_hashes(database, signature) != ancillary_before:
            raise RuntimeError("non-tag database drift before resume")
    else:
        source_inventory = {
            source: _inventory(path) for source, path in sources.items()
        }
        signature_inventory = _inventory(signature)
        authoritative_content = (
            {
                source: source_store_summary(path, source)
                for source, path in sources.items()
            }
            if apply else None
        )
        ancillary_before = _ancillary_database_hashes(database, signature)
        manifest = None
    input_size = sum(
        item["size_bytes"]
        for item in (*source_inventory.values(), signature_inventory)
    )
    free = shutil.disk_usage(database).free
    required = input_size * 2
    if free < required:
        raise RuntimeError(
            f"insufficient free space: required={required} available={free}"
        )
    result = {
        "aggregate_database": str(aggregate),
        "apply": bool(apply),
        "artifact_signatures": signature_inventory,
        "backup_directory": str(backup),
        "database_directory": str(database),
        "ended_at": _utc_now(),
        "evidence": str(evidence),
        "free_space": {
            "available_bytes": free,
            "formula": "2 * input_size_bytes",
            "input_size_bytes": input_size,
            "required_bytes": required,
        },
        "planned_ddl": {
            "aggregate": list(TAG_AGGREGATE_SCHEMA_DDL),
            "source_common": [RANK_ALTER_DDL, TAG_STORE_CHANGE_TABLE_DDL],
            "source_scene": list(SCENE_RANK_INDEX_DDL),
        },
        "profile": profile,
        "run_id": run_id,
        "source_stores": source_inventory,
        "started_at": started_at,
        "status": "planned",
        "unchanged_database_sha256": ancillary_before,
        "writers": writers,
    }
    if not apply:
        _write_evidence(evidence, result)
        return result

    if protected_receipt is not None:
        _validate_protected_receipt_fingerprints(
            protected_receipt,
            source_inventory=source_inventory,
            signature_inventory=signature_inventory,
            repository_root=Path(repository_root),
            git_identity=_git_identity,
        )
    if not resume:
        stage_dir.mkdir()
        manifest = {
            **result,
            "authoritative_content": authoritative_content,
            "pending_aggregate": str(pending),
            "pending_runtime_receipt": str(pending_receipt),
            "protected": protected,
            "protected_approval_receipt": (
                str(protected_receipt_path) if protected_receipt_path else None
            ),
            "protected_approval_receipt_sha256": (
                _sha256(protected_receipt_path) if protected_receipt_path else None
            ),
            "stage_directory": str(stage_dir),
            "status": "running",
        }
        _write_evidence(evidence, manifest)

    try:
        _backup_recovery_group(
            sources=sources,
            signature=signature,
            source_inventory=source_inventory,
            signature_inventory=signature_inventory,
            backup=backup,
            stage_dir=stage_dir,
            run_id=run_id,
            backup_database_func=backup_database,
            fault_hook=fault_hook,
        )
        for source in TAG_STORE_SOURCES:
            _migrate_source_stage(
                path=sources[source],
                source=source,
                expected_content=authoritative_content[source],
                stage_dir=stage_dir,
                run_id=run_id,
                fault_hook=fault_hook,
            )
        if _sha256(signature) != signature_inventory["sha256"]:
            raise RuntimeError("artifact signature database changed during source DDL")
        if _ancillary_database_hashes(database, signature) != ancillary_before:
            raise RuntimeError("non-tag database changed during source DDL")
        _aggregate_build_stage(
            database=database,
            profile=profile,
            sources=sources,
            aggregate=aggregate,
            pending=pending,
            stage_dir=stage_dir,
            run_id=run_id,
            fault_hook=fault_hook,
        )
        equivalence = _equivalence_stage(
            database=database,
            profile=profile,
            aggregate=aggregate,
            pending=pending,
            stage_dir=stage_dir,
            run_id=run_id,
            fault_hook=fault_hook,
        )
        if _sha256(signature) != signature_inventory["sha256"]:
            raise RuntimeError("artifact signature database changed before publication")
        if _ancillary_database_hashes(database, signature) != ancillary_before:
            raise RuntimeError("non-tag database changed before publication")
        publication = _publication_stage(
            database=database,
            profile=profile,
            sources=sources,
            aggregate=aggregate,
            pending=pending,
            receipt_path=receipt_path,
            pending_receipt=pending_receipt,
            stage_dir=stage_dir,
            run_id=run_id,
            fault_hook=fault_hook,
        )
        if _sha256(signature) != signature_inventory["sha256"]:
            raise RuntimeError("artifact signature database changed after publication")
        if _ancillary_database_hashes(database, signature) != ancillary_before:
            raise RuntimeError("non-tag database changed after publication")
        return {
            **manifest,
            "ended_at": _utc_now(),
            "equivalence_audit": equivalence["audit"],
            "publication": publication,
            "status": "published",
        }
    except Exception as exc:
        try:
            _record_failure(stage_dir, run_id, exc)
        except Exception:
            pass
        raise

def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Preflight or explicitly apply the tag aggregate migration."
    )
    parser.add_argument("--database-dir", required=True, type=Path)
    parser.add_argument("--backup-dir", required=True, type=Path)
    parser.add_argument("--evidence-json", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--protected-approval-receipt", type=Path)
    return parser.parse_args(argv)

def main(argv=None):
    args = _parse_args(argv)
    try:
        result = preflight_tag_aggregate(
            args.database_dir,
            args.backup_dir,
            args.evidence_json,
            apply=args.apply,
            run_id=args.run_id,
            resume=args.resume,
            protected_approval_receipt=args.protected_approval_receipt,
        )
    except Exception as exc:
        print(f"tag aggregate migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
