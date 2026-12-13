# PURPOSE: Audit a four-database tag-source split using read-only numeric evidence.
# WHEN: Run after migration, restart, or recovery before accepting the split stores.
# MAINTAIN: Validate exact filenames, schemas, source boundaries, generations, counts, and integrity.
# DO NOT: Create, modify, migrate, repair, vacuum, or delete any database.
"""Read-only audit for physically separated tag stores."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from services.tag_store import TAG_STORE_SOURCES, source_check_sql
from scripts.migrate_tag_source_databases import _source_summary


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _connect_read_only(path):
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=60.0)


def _wrong_source_count(connection, source):
    if source == "user":
        row = connection.execute(
            "SELECT COUNT(*) FROM file_tags WHERE source IN ('wd','ram','scene')"
        ).fetchone()
    else:
        row = connection.execute(
            "SELECT COUNT(*) FROM file_tags WHERE source<>?",
            (source,),
        ).fetchone()
    return int(row[0])


def audit_tag_source_split(store_directory, profile, *, legacy_database=None,
                           artifact_signatures=None):
    directory = Path(store_directory).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"tag-store directory does not exist: {directory}")
    result = {
        "directory": str(directory),
        "profile": profile,
        "started_at": _utc_now(),
        "status": "running",
        "stores": {},
    }
    for source in TAG_STORE_SOURCES:
        database = directory / f"{profile}_tags_{source}.db"
        if not database.is_file():
            raise FileNotFoundError(f"tag store is missing: {database}")
        connection = _connect_read_only(database)
        try:
            quick_check = connection.execute("PRAGMA quick_check").fetchone()
            if quick_check != ("ok",):
                raise RuntimeError(f"{source} quick_check failed: {quick_check}")
            schema = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='file_tags'"
            ).fetchone()
            if schema is None or source_check_sql(source) not in " ".join(schema[0].split()):
                raise RuntimeError(f"{source} source CHECK is missing")
            wrong_source = _wrong_source_count(connection, source)
            if wrong_source:
                raise RuntimeError(f"{source} contains {wrong_source} wrong-source rows")
            generation = connection.execute(
                "SELECT generation FROM tag_store_meta WHERE id=1"
            ).fetchone()
            if generation is None or int(generation[0]) < 0:
                raise RuntimeError(f"{source} generation is invalid")
            result["stores"][source] = {
                "database": str(database),
                "file_tags": int(
                    connection.execute("SELECT COUNT(*) FROM file_tags").fetchone()[0]
                ),
                "generation": int(generation[0]),
                "quick_check": "ok",
                "tags": int(connection.execute("SELECT COUNT(*) FROM tags").fetchone()[0]),
                "wrong_source_rows": 0,
            }
            result["stores"][source].update(
                _source_summary(connection, source, legacy=False)
            )
        finally:
            connection.close()
    if legacy_database is not None:
        legacy_path = Path(legacy_database).resolve()
        legacy = _connect_read_only(legacy_path)
        try:
            expected = {
                source: _source_summary(legacy, source, legacy=True)
                for source in TAG_STORE_SOURCES
            }
        finally:
            legacy.close()
        for source in TAG_STORE_SOURCES:
            actual = {
                key: result["stores"][source][key]
                for key in expected[source]
            }
            if actual != expected[source]:
                raise RuntimeError(f"{source} legacy equivalence failed")
        result["legacy_equivalence"] = "ok"
    if artifact_signatures is not None:
        signature_path = Path(artifact_signatures).resolve()
        signatures = _connect_read_only(signature_path)
        try:
            result["signature_files"] = {
                dimension: int(signatures.execute(
                    "SELECT COUNT(DISTINCT file_id) FROM artifact_sig WHERE dimension=?",
                    (dimension,),
                ).fetchone()[0])
                for dimension in ("tags_wd", "tags_ram", "scene")
            }
            result["signature_quick_check"] = signatures.execute(
                "PRAGMA quick_check"
            ).fetchone()[0]
        finally:
            signatures.close()
    result["ended_at"] = _utc_now()
    result["status"] = "ok"
    return result


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Audit split tag databases read-only.")
    parser.add_argument("--database-dir", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--legacy-database", required=True, type=Path)
    parser.add_argument("--artifact-signatures", required=True, type=Path)
    parser.add_argument("--evidence-json", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    evidence = args.evidence_json.resolve()
    if not evidence.parent.is_dir():
        print(f"evidence directory does not exist: {evidence.parent}", file=sys.stderr)
        return 1
    if evidence.exists():
        print(f"evidence already exists: {evidence}", file=sys.stderr)
        return 1
    try:
        result = audit_tag_source_split(
            args.database_dir / f"{args.profile}_tag_stores",
            args.profile,
            legacy_database=args.legacy_database,
            artifact_signatures=args.artifact_signatures,
        )
    except Exception as exc:
        print(f"tag source audit failed: {exc}", file=sys.stderr)
        return 1
    evidence.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
