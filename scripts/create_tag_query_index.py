# PURPOSE: Explicitly create the file_tags covering index without changing tag rows.
# WHEN: Run only after a profile-specific backup and writer-stop preflight.
# MAINTAIN: Keep dry-run default, idempotent index verification, and non-overwriting evidence.
# DO NOT: Run DML, VACUUM, ANALYZE, DROP, restore, delete, or silently create a database.
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from models.database import TAG_QUERY_INDEX_COLUMNS, TAG_QUERY_INDEX_NAME


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _connect(database, *, writable):
    mode = "rw" if writable else "ro"
    return sqlite3.connect(f"{database.as_uri()}?mode={mode}", uri=True, timeout=60.0)


def _index_columns(connection):
    return [
        row[2]
        for row in connection.execute(f"PRAGMA index_info('{TAG_QUERY_INDEX_NAME}')")
    ]


def _preflight(connection):
    table = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_tags'"
    ).fetchone()
    if table is None:
        raise RuntimeError("file_tags table is missing")

    columns = {row[1] for row in connection.execute("PRAGMA table_info('file_tags')")}
    missing = set(TAG_QUERY_INDEX_COLUMNS) - columns
    if missing:
        raise RuntimeError(f"file_tags columns are missing: {sorted(missing)}")

    current = _index_columns(connection)
    if current and tuple(current) != TAG_QUERY_INDEX_COLUMNS:
        raise RuntimeError(
            f"{TAG_QUERY_INDEX_NAME} has unexpected columns: {current}"
        )
    return current


def _write_evidence(path, result):
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def ensure_tag_query_index(database_path, evidence_path, *, apply=False):
    database = Path(database_path).resolve()
    evidence = Path(evidence_path).resolve()
    if not database.is_file():
        raise FileNotFoundError(f"database does not exist: {database}")
    if not evidence.parent.is_dir():
        raise FileNotFoundError(f"evidence directory does not exist: {evidence.parent}")
    if evidence.exists():
        raise FileExistsError(f"evidence already exists: {evidence}")

    result = {
        "apply": bool(apply),
        "database": str(database),
        "database_size_before": database.stat().st_size,
        "evidence": str(evidence),
        "index_columns": list(TAG_QUERY_INDEX_COLUMNS),
        "index_name": TAG_QUERY_INDEX_NAME,
        "started_at": _utc_now(),
        "status": "running",
    }

    connection = None
    try:
        connection = _connect(database, writable=apply)
        existing = _preflight(connection)
        result["page_count_before"] = connection.execute("PRAGMA page_count").fetchone()[0]

        if existing:
            result["status"] = "already_present"
        elif not apply:
            result["status"] = "planned"
        else:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS {TAG_QUERY_INDEX_NAME} "
                "ON file_tags(tag_id, file_id)"
            )
            connection.commit()
            if tuple(_index_columns(connection)) != TAG_QUERY_INDEX_COLUMNS:
                raise RuntimeError("created index definition did not verify")
            result["status"] = "created"

        result["page_count_after"] = connection.execute("PRAGMA page_count").fetchone()[0]
        result["database_size_after"] = database.stat().st_size
        result["ended_at"] = _utc_now()
        _write_evidence(evidence, result)
        return result
    except Exception as exc:
        if connection is not None:
            connection.rollback()
        result["status"] = "failed"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["ended_at"] = _utc_now()
        _write_evidence(evidence, result)
        raise
    finally:
        if connection is not None:
            connection.close()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Preflight or explicitly create the file_tags tag/file covering index."
    )
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--evidence-json", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    try:
        result = ensure_tag_query_index(
            args.database,
            args.evidence_json,
            apply=args.apply,
        )
    except Exception as exc:
        print(f"tag query index failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
