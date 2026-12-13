# PURPOSE: Provide path, receipt, backup, and source-schema helpers for the tag aggregate migration. WHEN: Called by the migration entry-point orchestration. MAINTAIN: Preserve receipt formats and SQLite DDL behavior exactly. DO NOT: Add CLI behavior, access protected profiles independently, or start services.
"""Support helpers for the resumable tag aggregate migration."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3

from models.database import (
    SCENE_RANK_INDEX_DDL,
    TAG_QUERY_INDEX_NAME,
    TAG_STORE_CHANGE_TABLE_DDL,
    _validate_final_tag_store_schema,
)
from scripts.audit_tag_policy import (
    connect_read_only as _connect_read_only,
    database_inventory as _inventory,
    has_reparse_component as _has_reparse_component,
    sha256_file as _sha256,
)
from services.tag_store import TAG_STORE_SOURCES


RANK_ALTER_DDL = "ALTER TABLE file_tags ADD COLUMN rank INTEGER"
RANK_ALTER_APPLY_DDL = (
    "ALTER TABLE file_tags ADD COLUMN rank INTEGER "
    "CHECK (rank IS NULL OR (rank >= 1 AND rank <= 25))"
)
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
STAGE_FILES = {
    "backup": "10-backup.json",
    "source:wd": "20-source-wd.json",
    "source:ram": "21-source-ram.json",
    "source:scene": "22-source-scene.json",
    "source:user": "23-source-user.json",
    "aggregate_build": "30-aggregate-build.json",
    "equivalence_audit": "40-equivalence-audit.json",
    "publication": "50-publication.json",
}


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _is_within(path, root):
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_input(path, label):
    raw = Path(os.path.abspath(path))
    if _has_reparse_component(raw):
        raise ValueError(f"{label} contains a symlink or junction: {raw}")
    return raw.resolve()


def _validate_run_id(run_id):
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "run_id must be 1-128 ASCII letters, digits, dot, underscore, or hyphen"
        )
    return run_id


def _stage_directory(evidence: Path, run_id: str) -> Path:
    return evidence.parent / f"{evidence.name}.{run_id}.stages"


def _write_json_exclusive(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid JSON receipt: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON receipt must contain an object: {path}")
    return value


def _validate_common_paths(
    database_dir,
    backup_dir,
    evidence_json,
    *,
    apply=False,
    resume=False,
    run_id=None,
):
    if apply:
        run_id = _validate_run_id(run_id)
    elif resume:
        raise ValueError("resume requires apply")
    raw_database = Path(os.path.abspath(database_dir))
    if raw_database.is_file() and raw_database.name.endswith("_tags.db"):
        raise ValueError("legacy *_tags.db is not an aggregate migration directory")
    database = _resolve_input(raw_database, "database directory")
    backup = _resolve_input(backup_dir, "backup directory")
    evidence = _resolve_input(evidence_json, "evidence path")
    if not database.is_dir():
        raise FileNotFoundError(f"database directory does not exist: {database}")
    if not evidence.parent.is_dir():
        raise FileNotFoundError(f"evidence directory does not exist: {evidence.parent}")
    stage_dir = _stage_directory(evidence, run_id) if apply else None
    if not resume:
        if evidence.exists():
            raise FileExistsError(f"evidence already exists: {evidence}")
        if backup.exists():
            raise FileExistsError(f"backup already exists: {backup}")
        if stage_dir is not None and stage_dir.exists():
            raise FileExistsError(f"stage directory already exists: {stage_dir}")
    else:
        if not evidence.is_file():
            raise FileNotFoundError(f"resume evidence does not exist: {evidence}")
        if stage_dir is None or not stage_dir.is_dir():
            raise FileNotFoundError(f"resume stage directory does not exist: {stage_dir}")
    return database, backup, evidence, stage_dir


def _validate_apply_boundary(database, backup, evidence, repository_root):
    repository = Path(repository_root).resolve()
    runtime = (repository / ".codex-runtime").resolve()
    for label, path in (("backup directory", backup), ("evidence path", evidence)):
        if path == runtime or not _is_within(path, runtime):
            raise ValueError(f"{label} must be below repository .codex-runtime")
    database_root = (repository / "database").resolve()
    if not _is_within(database, runtime) and not _is_within(database, database_root):
        raise ValueError(
            "database directory must be below repository .codex-runtime or database"
        )
    if _is_within(backup, database) or _is_within(database, backup):
        raise ValueError("backup and database directories must be separate")


def _discover_profile(database):
    signatures = sorted(database.glob("*_artifact_sig.db"))
    if len(signatures) != 1:
        # After the per-dimension signature split the legacy db may be renamed
        # *.legacy; fall back to a split signature db for profile inference.
        signatures = sorted(database.glob("*_tag_sig.db"))
    if len(signatures) != 1:
        raise RuntimeError("database directory must contain exactly one artifact signature database")
    name = signatures[0].name
    suffix = "_artifact_sig.db" if name.endswith("_artifact_sig.db") else "_tag_sig.db"
    profile = name[: -len(suffix)]
    if not profile:
        raise RuntimeError("artifact signature database has no profile prefix")
    if _has_reparse_component(signatures[0]) or not signatures[0].is_file():
        raise ValueError("artifact signature database must be a regular file")
    stores = database / f"{profile}_tag_stores"
    paths = {
        source: stores / f"{profile}_tags_{source}.db"
        for source in TAG_STORE_SOURCES
    }
    for source, path in paths.items():
        if _has_reparse_component(path) or not path.is_file():
            raise FileNotFoundError(
                f"{source} source store does not exist as a regular file: {path}"
            )
    aggregate = stores / f"{profile}_tags_all.db"
    return profile, paths, signatures[0], aggregate


def _protected_apply_required(database: Path, profile: str, repository_root: Path) -> bool:
    protected_root = (Path(repository_root).resolve() / "database").resolve()
    return profile.lower() == "f" or _is_within(database, protected_root)


def _load_protected_receipt(
    path, *, database, profile, run_id, repository_root, approved_schema_operation
):
    if path is None:
        raise ValueError("protected approval receipt is required")
    receipt_path = _resolve_input(path, "protected approval receipt")
    if not receipt_path.is_file():
        raise FileNotFoundError(
            f"protected approval receipt does not exist: {receipt_path}"
        )
    runtime = (Path(repository_root).resolve() / ".codex-runtime").resolve()
    if not _is_within(receipt_path, runtime):
        raise ValueError(
            "protected approval receipt must be below repository .codex-runtime"
        )
    receipt = _read_json(receipt_path)
    expected = {
        "approval_version": 1,
        "approved_schema_operation": approved_schema_operation,
        "database_directory": str(database),
        "issuer": "main_agent",
        "profile": "f",
        "run_id": run_id,
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"protected approval receipt mismatch: {key}")
    for key in (
        "approval_text_sha256",
        "integrated_master_head",
        "implementation_tree_hash",
    ):
        value = receipt.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40,64}", value):
            raise ValueError(f"protected approval receipt invalid: {key}")
    if len(receipt["approval_text_sha256"]) != 64:
        raise ValueError("protected approval receipt invalid: approval_text_sha256")
    approved_at = receipt.get("approved_at")
    if not isinstance(approved_at, str) or not approved_at.strip():
        raise ValueError("protected approval receipt invalid: approved_at")
    try:
        approved_time = datetime.fromisoformat(approved_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("protected approval receipt invalid: approved_at") from exc
    if approved_time.tzinfo is None:
        raise ValueError("protected approval receipt invalid: approved_at")
    sources = receipt.get("source_sha256")
    if not isinstance(sources, dict) or set(sources) != set(TAG_STORE_SOURCES):
        raise ValueError("protected approval receipt invalid: source_sha256")
    if any(not re.fullmatch(r"[0-9a-f]{64}", str(value)) for value in sources.values()):
        raise ValueError("protected approval receipt invalid: source_sha256")
    if not re.fullmatch(
        r"[0-9a-f]{64}", str(receipt.get("artifact_signature_sha256", ""))
    ):
        raise ValueError(
            "protected approval receipt invalid: artifact_signature_sha256"
        )
    return receipt_path, receipt


def _validate_protected_receipt_fingerprints(
    receipt: dict,
    *,
    source_inventory: dict,
    signature_inventory: dict,
    repository_root: Path,
    git_identity,
) -> None:
    identity = git_identity(repository_root)
    if identity["head"] != identity["master"]:
        raise ValueError("protected apply requires integrated master HEAD")
    if receipt["integrated_master_head"] != identity["head"]:
        raise ValueError("protected approval receipt mismatch: integrated_master_head")
    if receipt["implementation_tree_hash"] != identity["implementation_tree_hash"]:
        raise ValueError("protected approval receipt mismatch: implementation_tree_hash")
    actual_sources = {
        source: source_inventory[source]["sha256"] for source in TAG_STORE_SOURCES
    }
    if receipt["source_sha256"] != actual_sources:
        raise ValueError("protected approval receipt mismatch: source_sha256")
    if receipt["artifact_signature_sha256"] != signature_inventory["sha256"]:
        raise ValueError(
            "protected approval receipt mismatch: artifact_signature_sha256"
        )


def _ancillary_database_hashes(database: Path, signature: Path) -> dict:
    excluded = {signature.resolve()}
    hashes = {}
    for path in sorted(database.glob("*.db")):
        if _has_reparse_component(path):
            raise ValueError(f"non-tag database contains a link: {path}")
        if path.resolve() in excluded or not path.is_file():
            continue
        for candidate in (path, Path(str(path) + "-wal"), Path(str(path) + "-shm")):
            if candidate.exists():
                if _has_reparse_component(candidate) or not candidate.is_file():
                    raise ValueError(f"non-tag database sidecar is not regular: {candidate}")
                hashes[str(candidate.resolve())] = _sha256(candidate)
    return hashes


def _stage_path(stage_dir: Path, stage: str) -> Path:
    return stage_dir / STAGE_FILES[stage]


def _load_completed_stage(stage_dir: Path, stage: str, run_id: str) -> dict | None:
    path = _stage_path(stage_dir, stage)
    if not path.exists():
        return None
    receipt = _read_json(path)
    if receipt.get("run_id") != run_id or receipt.get("stage") != stage:
        raise RuntimeError(f"stage receipt identity mismatch: {path}")
    if receipt.get("status") != "completed":
        raise RuntimeError(f"stage receipt is not completed: {path}")
    return receipt


def _complete_stage(
    stage_dir: Path,
    stage: str,
    run_id: str,
    details: dict,
    fault_hook=None,
) -> dict:
    receipt = {
        "completed_at": _utc_now(),
        "run_id": run_id,
        "stage": stage,
        "status": "completed",
        **details,
    }
    _write_json_exclusive(_stage_path(stage_dir, stage), receipt)
    if fault_hook is not None:
        fault_hook("after_stage", stage=stage, receipt=receipt)
    return receipt


def _record_failure(stage_dir: Path, run_id: str, exc: Exception) -> None:
    path = stage_dir / (
        f"failure-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')}.json"
    )
    _write_json_exclusive(path, {
        "error": str(exc),
        "error_type": type(exc).__name__,
        "failed_at": _utc_now(),
        "needs_judgment": True,
        "run_id": run_id,
        "status": "failed",
    })


def _verify_backup_receipt(receipt: dict) -> None:
    backups = receipt.get("databases")
    if not isinstance(backups, dict) or set(backups) != {
        *TAG_STORE_SOURCES, "artifact_signature"
    }:
        raise RuntimeError("backup stage receipt is incomplete")
    for label, item in backups.items():
        destination = Path(item["destination"])
        if not destination.is_file() or _sha256(destination) != item["sha256"]:
            raise RuntimeError(f"backup drift detected: {label}")
        connection = _connect_read_only(destination)
        try:
            if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise RuntimeError(f"backup quick_check failed: {label}")
        finally:
            connection.close()


def _backup_matches_source_inventory(destination: Path, expected: dict) -> dict:
    actual = _inventory(destination)
    for key in ("counts", "generation", "indexes", "quick_check", "tables"):
        if actual[key] != expected[key]:
            raise RuntimeError(
                f"backup logical mismatch for {destination.name}: {key}"
            )
    return actual


def _backup_recovery_group(
    *,
    sources: dict,
    signature: Path,
    source_inventory: dict,
    signature_inventory: dict,
    backup: Path,
    stage_dir: Path,
    run_id: str,
    backup_database_func,
    fault_hook=None,
) -> dict:
    completed = _load_completed_stage(stage_dir, "backup", run_id)
    if completed is not None:
        _verify_backup_receipt(completed)
        return completed
    if not backup.exists():
        backup.mkdir()
    elif not backup.is_dir() or _has_reparse_component(backup):
        raise RuntimeError(f"backup path is not a regular directory: {backup}")
    items = {**sources, "artifact_signature": signature}
    inventories = {**source_inventory, "artifact_signature": signature_inventory}
    results = {}
    for label, source in items.items():
        destination = backup / source.name
        expected = inventories[label]
        if destination.exists():
            if not destination.is_file():
                raise RuntimeError(f"partial backup mismatch: {label}")
            actual = _backup_matches_source_inventory(destination, expected)
            result = {
                "destination": str(destination),
                "page_count": actual["page_count"],
                "quick_check": "ok",
                "size_bytes": destination.stat().st_size,
                "source": str(source),
            }
        else:
            result = backup_database_func(source, destination)
            _backup_matches_source_inventory(destination, expected)
        result["sha256"] = _sha256(destination)
        result["source_sha256"] = expected["sha256"]
        results[label] = result
    return _complete_stage(
        stage_dir,
        "backup",
        run_id,
        {"databases": results, "recovery_path": "verified_source_and_signature_group"},
        fault_hook,
    )


def _source_schema_sql(connection: sqlite3.Connection) -> str:
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='file_tags'"
    ).fetchone()
    return " ".join(str(row[0] if row else "").split())


def _validate_source_index_definitions(
    connection: sqlite3.Connection, source: str
) -> None:
    expected = {
        "ix_file_tags_file_id": (("file_id",), False),
        "ix_file_tags_tag_id": (("tag_id",), False),
        "ix_file_tags_source": (("source",), False),
        TAG_QUERY_INDEX_NAME: (("tag_id", "file_id"), False),
    }
    if source == "scene":
        expected.update({
            "ix_file_tags_scene_rank": (("rank", "tag_id", "file_id"), False),
            "uq_file_tags_scene_file_rank": (("file_id", "rank"), True),
        })
    index_rows = {
        str(row[1]): bool(row[2])
        for row in connection.execute("PRAGMA index_list('file_tags')")
    }
    for name, (columns, unique) in expected.items():
        if name not in index_rows or index_rows[name] != unique:
            raise RuntimeError(f"source index definition mismatch: {source}:{name}")
        actual_columns = tuple(
            str(row[2]) for row in connection.execute(f"PRAGMA index_info('{name}')")
        )
        if actual_columns != columns:
            raise RuntimeError(f"source index columns mismatch: {source}:{name}")
        if name.startswith(("ix_file_tags_scene_", "uq_file_tags_scene_")):
            sql = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND name=?", (name,)
            ).fetchone()
            if "WHERE source = 'scene' AND rank IS NOT NULL" not in " ".join(
                str(sql[0] if sql else "").split()
            ):
                raise RuntimeError(f"source partial index mismatch: {source}:{name}")


def _apply_source_schema(
    path: Path,
    source: str,
    *,
    rank_alter_apply_ddl=RANK_ALTER_APPLY_DDL,
) -> None:
    connection = sqlite3.connect(path, timeout=60)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("BEGIN IMMEDIATE")
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info('file_tags')")
        }
        if "rank" not in columns:
            connection.execute(rank_alter_apply_ddl)
        elif "rank IS NULL OR (rank >= 1 AND rank <= 25)" not in _source_schema_sql(connection):
            raise RuntimeError(f"existing rank constraint is not final: {source}")
        tables = {
            str(row[0]) for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "tag_store_changes" not in tables:
            connection.execute(TAG_STORE_CHANGE_TABLE_DDL)
        for statement in (
            "CREATE INDEX IF NOT EXISTS ix_file_tags_file_id ON file_tags(file_id)",
            "CREATE INDEX IF NOT EXISTS ix_file_tags_tag_id ON file_tags(tag_id)",
            "CREATE INDEX IF NOT EXISTS ix_file_tags_source ON file_tags(source)",
            f"CREATE INDEX IF NOT EXISTS {TAG_QUERY_INDEX_NAME} ON file_tags(tag_id,file_id)",
        ):
            connection.execute(statement)
        if source == "scene":
            existing = {
                str(row[0]) for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                )
            }
            for statement in SCENE_RANK_INDEX_DDL:
                match = re.match(r"CREATE(?: UNIQUE)? INDEX\s+([^\s]+)", statement)
                if match is None:
                    raise RuntimeError("invalid scene rank index DDL")
                name = match.group(1)
                if name not in existing:
                    connection.execute(statement)
        _validate_source_index_definitions(connection, source)
        connection.commit()
        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError(f"source quick_check failed after DDL: {source}")
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    error = _validate_final_tag_store_schema(source, str(path))
    if error:
        raise RuntimeError(error)
