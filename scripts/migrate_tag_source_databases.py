# PURPOSE: Split one legacy shared tag database into four source-authoritative stores.
# WHEN: Run as an explicit dry-run or approved one-time migration with writers stopped.
# MAINTAIN: Keep the legacy database read-only and publish only a fully validated pending directory.
# DO NOT: Overwrite a target, modify the legacy database, delete failed output, or migrate on service startup.
"""Explicit, fail-closed migration for physically separated tag stores."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import uuid


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from models.database import initialize_tag_store
from services.tag_store import TAG_STORE_SOURCES


MODEL_SOURCES = ("wd", "ram", "scene")
COPY_BATCH_SIZE = 10_000


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _connect_read_only(path):
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=60.0)


def _write_evidence(path, result):
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_legacy(connection):
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    missing = {"tags", "file_tags"} - tables
    if missing:
        raise RuntimeError(f"legacy tag tables are missing: {sorted(missing)}")
    quick_check = connection.execute("PRAGMA quick_check").fetchone()
    if quick_check != ("ok",):
        raise RuntimeError(f"legacy quick_check failed: {quick_check}")


def _legacy_summary(connection):
    return {
        "quick_check": connection.execute("PRAGMA quick_check").fetchone()[0],
        "tags": int(connection.execute("SELECT COUNT(*) FROM tags").fetchone()[0]),
        "file_tags": int(
            connection.execute("SELECT COUNT(*) FROM file_tags").fetchone()[0]
        ),
        "sources": {
            ("user" if row[0] in (None, "") else str(row[0])): int(row[1])
            for row in connection.execute(
                "SELECT source, COUNT(*) FROM file_tags GROUP BY source"
            )
        },
    }


def _digest_rows(rows):
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        encoded = json.dumps(
            list(row), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        count += 1
    return count, digest.hexdigest()


def _source_where(source, alias="f"):
    if source in MODEL_SOURCES:
        return f"{alias}.source=?", (source,)
    return f"({alias}.source NOT IN ('wd','ram','scene'))", ()


def _source_summary(connection, source, *, legacy):
    where, parameters = _source_where(source)
    association_rows = connection.execute(
        "SELECT f.id,f.source,f.file_id,f.tag_id,t.name,f.confidence "
        "FROM file_tags f JOIN tags t ON t.id=f.tag_id WHERE "
        f"{where} ORDER BY f.id",
        parameters,
    )
    association_count, association_sha256 = _digest_rows(association_rows)
    tag_rows = _tag_rows_for_source(connection, source) if legacy else connection.execute(
        "SELECT id,name,created_time FROM tags ORDER BY id"
    ).fetchall()
    catalog_count, catalog_sha256 = _digest_rows(tag_rows)
    counts = connection.execute(
        "SELECT COUNT(DISTINCT f.file_id),MIN(f.confidence),MAX(f.confidence) "
        f"FROM file_tags f WHERE {where}",
        parameters,
    ).fetchone()
    orphans = connection.execute(
        "SELECT COUNT(*) FROM file_tags f LEFT JOIN tags t ON t.id=f.tag_id "
        f"WHERE {where} AND t.id IS NULL",
        parameters,
    ).fetchone()[0]
    return {
        "association_sha256": association_sha256,
        "catalog_sha256": catalog_sha256,
        "file_tags": association_count,
        "files": int(counts[0] or 0),
        "max_confidence": None if counts[2] is None else int(counts[2]),
        "min_confidence": None if counts[1] is None else int(counts[1]),
        "orphan_count": int(orphans),
        "tags": catalog_count,
    }


def _tag_rows_for_source(connection, source):
    if source in MODEL_SOURCES:
        return connection.execute(
            "SELECT DISTINCT t.id, t.name, t.created_time "
            "FROM tags t JOIN file_tags f ON f.tag_id=t.id "
            "WHERE f.source=? ORDER BY t.id",
            (source,),
        ).fetchall()
    return connection.execute(
        "SELECT DISTINCT t.id, t.name, t.created_time FROM tags t "
        "LEFT JOIN file_tags f ON f.tag_id=t.id "
        "WHERE f.source IS NULL OR f.source='' "
        "OR f.source NOT IN ('wd','ram','scene') "
        "OR NOT EXISTS (SELECT 1 FROM file_tags x WHERE x.tag_id=t.id) "
        "ORDER BY t.id"
    ).fetchall()


def _association_cursor(connection, source):
    if source in MODEL_SOURCES:
        return connection.execute(
            "SELECT id, file_id, tag_id, confidence, source "
            "FROM file_tags WHERE source=? ORDER BY id",
            (source,),
        )
    return connection.execute(
        "SELECT id, file_id, tag_id, confidence, source "
        "FROM file_tags WHERE source IS NULL OR source='' "
        "OR source NOT IN ('wd','ram','scene') ORDER BY id"
    )


def _copy_store(legacy, destination_path, source):
    initialize_tag_store(source, str(destination_path))
    destination = sqlite3.connect(destination_path, timeout=60.0)
    copied = 0
    try:
        destination.execute("PRAGMA foreign_keys=ON")
        destination.execute("BEGIN IMMEDIATE")
        tag_rows = _tag_rows_for_source(legacy, source)
        destination.executemany(
            "INSERT INTO tags(id,name,created_time) VALUES (?,?,?)", tag_rows
        )
        cursor = _association_cursor(legacy, source)
        while True:
            rows = cursor.fetchmany(COPY_BATCH_SIZE)
            if not rows:
                break
            destination.executemany(
                "INSERT INTO file_tags(id,file_id,tag_id,confidence,source) "
                "VALUES (?,?,?,?,?)",
                rows,
            )
            copied += len(rows)
        destination.execute(
            "UPDATE tag_store_meta SET generation=1 WHERE id=1"
        )
        destination.commit()
        quick_check = destination.execute("PRAGMA quick_check").fetchone()
        if quick_check != ("ok",):
            raise RuntimeError(f"{source} quick_check failed: {quick_check}")
        wrong_source = int(
            destination.execute(
                "SELECT COUNT(*) FROM file_tags "
                "WHERE source IN ('wd','ram','scene') AND source<>?",
                (source,),
            ).fetchone()[0]
        )
        if wrong_source:
            raise RuntimeError(f"{source} contains {wrong_source} wrong-source rows")
        result = {
            "database": str(destination_path),
            "generation": 1,
            "quick_check": "ok",
            "wrong_source_rows": 0,
        }
        result.update(_source_summary(destination, source, legacy=False))
        if result["file_tags"] != copied or result["tags"] != len(tag_rows):
            raise RuntimeError(f"{source} post-copy counts changed")
        return result
    except Exception:
        destination.rollback()
        raise
    finally:
        destination.close()


def migrate_tag_source_databases(
    legacy_database,
    database_dir,
    profile,
    evidence_json,
    *,
    apply=False,
):
    legacy = Path(legacy_database).resolve()
    parent = Path(database_dir).resolve()
    evidence = Path(evidence_json).resolve()
    if not legacy.is_file():
        raise FileNotFoundError(f"legacy database does not exist: {legacy}")
    if not parent.is_dir():
        raise FileNotFoundError(f"database directory does not exist: {parent}")
    if not evidence.parent.is_dir():
        raise FileNotFoundError(f"evidence directory does not exist: {evidence.parent}")
    if evidence.exists():
        raise FileExistsError(f"evidence already exists: {evidence}")
    if not profile or any(character in profile for character in "\\/:"):
        raise ValueError("profile must be a non-empty filename component")
    if legacy.parent != parent:
        raise ValueError("legacy database must be inside the approved database directory")
    wal_path = Path(str(legacy) + "-wal")
    if wal_path.is_file() and wal_path.stat().st_size:
        raise RuntimeError(f"legacy WAL is not empty: {wal_path.name}")
    required_free = (legacy.stat().st_size * 5 + 3) // 4
    available_free = shutil.disk_usage(parent).free
    if available_free < required_free:
        raise RuntimeError(
            f"insufficient free space: required={required_free} available={available_free}"
        )

    final_dir = parent / f"{profile}_tag_stores"
    pending_dir = parent / f".{profile}_tag_stores.pending-{uuid.uuid4().hex}"
    result = {
        "apply": bool(apply),
        "evidence": str(evidence),
        "final_directory": str(final_dir),
        "legacy_database": str(legacy),
        "legacy_sha256_before": _sha256(legacy),
        "pending_directory": None,
        "profile": profile,
        "free_space_available": available_free,
        "free_space_required": required_free,
        "started_at": _utc_now(),
        "status": "running",
    }
    legacy_connection = None
    try:
        legacy_connection = _connect_read_only(legacy)
        _validate_legacy(legacy_connection)
        result["legacy"] = _legacy_summary(legacy_connection)
        result["expected_stores"] = {
            source: _source_summary(legacy_connection, source, legacy=True)
            for source in TAG_STORE_SOURCES
        }
        if final_dir.exists():
            raise FileExistsError(f"target tag-store directory already exists: {final_dir}")
        if not apply:
            result["status"] = "planned"
        else:
            result["pending_directory"] = str(pending_dir)
            pending_dir.mkdir()
            stores = {}
            for source in TAG_STORE_SOURCES:
                destination = pending_dir / f"{profile}_tags_{source}.db"
                stores[source] = _copy_store(
                    legacy_connection, destination, source
                )
                comparable = {
                    key: value for key, value in stores[source].items()
                    if key not in {"database", "generation", "quick_check", "wrong_source_rows"}
                }
                if comparable != result["expected_stores"][source]:
                    raise RuntimeError(f"{source} migration digest mismatch")
            copied_total = sum(item["file_tags"] for item in stores.values())
            if copied_total != result["legacy"]["file_tags"]:
                raise RuntimeError(
                    "association count mismatch: "
                    f"legacy={result['legacy']['file_tags']} copied={copied_total}"
                )
            result["stores"] = stores
            result["legacy_sha256_after_copy"] = _sha256(legacy)
            if result["legacy_sha256_after_copy"] != result["legacy_sha256_before"]:
                raise RuntimeError("legacy database changed during migration")
            os.replace(pending_dir, final_dir)
            result["pending_directory"] = None
            result["status"] = "published"
        result["legacy_sha256_after"] = _sha256(legacy)
        if result["legacy_sha256_after"] != result["legacy_sha256_before"]:
            raise RuntimeError("legacy database changed")
        result["ended_at"] = _utc_now()
        _write_evidence(evidence, result)
        return result
    except Exception as exc:
        result["status"] = "failed"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["ended_at"] = _utc_now()
        _write_evidence(evidence, result)
        raise
    finally:
        if legacy_connection is not None:
            legacy_connection.close()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Dry-run or apply the physical tag-source database split."
    )
    parser.add_argument("--legacy-database", required=True, type=Path)
    parser.add_argument("--database-dir", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--evidence-json", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    try:
        result = migrate_tag_source_databases(
            args.legacy_database,
            args.database_dir,
            args.profile,
            args.evidence_json,
            apply=args.apply,
        )
    except Exception as exc:
        print(f"tag source migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
