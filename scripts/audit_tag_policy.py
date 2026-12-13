# PURPOSE: Prove source tag stores and a derived aggregate contain equivalent numeric rows. WHEN: Validate an explicit tag-schema migration or inspect its published artifact. MAINTAIN: Keep every database connection read-only and every digest deterministic. DO NOT: Create, migrate, repair, or modify databases or inspect media.
"""Read-only equivalence audit for source tag stores and their aggregate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from services.tag_store import TAG_STORE_SOURCES


def has_reparse_component(path: str | Path) -> bool:
    candidate = Path(os.path.abspath(path))
    for component in (candidate, *candidate.parents):
        if not component.exists() and not component.is_symlink():
            continue
        try:
            details = component.lstat()
        except OSError:
            continue
        attributes = getattr(details, "st_file_attributes", 0)
        if component.is_symlink() or attributes & getattr(
            stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
        ):
            return True
    return False


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def connect_read_only(
    path: str | Path,
    *,
    require_empty_wal: bool = False,
    immutable: bool = False,
) -> sqlite3.Connection:
    if type(immutable) is not bool:
        raise TypeError("immutable must be bool")
    raw = Path(os.path.abspath(path))
    if has_reparse_component(raw) or not raw.is_file():
        raise FileNotFoundError(f"database is not a regular file: {raw}")
    path = raw.resolve()
    wal = Path(str(path) + "-wal")
    if require_empty_wal and wal.is_file() and wal.stat().st_size:
        raise RuntimeError(f"read-only inventory requires an empty WAL: {wal}")
    uri = path.as_uri() + "?mode=ro"
    if immutable:
        uri += "&immutable=1"
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    connection.execute("PRAGMA query_only=ON")
    return connection


def database_inventory(path: str | Path) -> dict:
    raw = Path(os.path.abspath(path))
    if has_reparse_component(raw) or not raw.is_file():
        raise FileNotFoundError(f"database is not a regular file: {raw}")
    path = raw.resolve()
    before = sha256_file(path)
    connection = connect_read_only(path, require_empty_wal=True)
    try:
        quick_check = connection.execute("PRAGMA quick_check").fetchone()
        if quick_check != ("ok",):
            raise RuntimeError(f"quick_check failed for {path.name}: {quick_check}")
        tables = [
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        indexes = [
            {"name": row[0], "sql": row[1]}
            for row in connection.execute(
                "SELECT name,sql FROM sqlite_master "
                "WHERE type='index' AND sql IS NOT NULL ORDER BY name"
            )
        ]
        counts = {
            table: int(connection.execute(
                f'SELECT COUNT(*) FROM "{table.replace(chr(34), chr(34) * 2)}"'
            ).fetchone()[0])
            for table in tables
        }
        generation = None
        if "tag_store_meta" in tables:
            row = connection.execute(
                "SELECT generation FROM tag_store_meta WHERE id=1"
            ).fetchone()
            generation = None if row is None else int(row[0])
        page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
    finally:
        connection.close()
    after = sha256_file(path)
    if after != before:
        raise RuntimeError(f"read-only inventory changed database: {path}")
    return {
        "counts": counts,
        "generation": generation,
        "indexes": indexes,
        "page_count": page_count,
        "path": str(path),
        "quick_check": "ok",
        "sha256": before,
        "size_bytes": path.stat().st_size,
        "tables": tables,
    }


def _digest_rows(rows) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        payload = json.dumps(
            list(row), ensure_ascii=True, separators=(",", ":")
        ).encode("ascii")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
        count += 1
    return count, digest.hexdigest()


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {
        str(row[1]) for row in connection.execute(
            f"PRAGMA table_info('{table.replace(chr(39), chr(39) * 2)}')"
        )
    }


def source_store_summary(
    path: str | Path | sqlite3.Connection,
    source: str,
    *,
    immutable: bool = False,
    require_empty_wal: bool = False,
) -> dict:
    if source not in TAG_STORE_SOURCES:
        raise ValueError(f"invalid source: {source}")
    supplied_connection = isinstance(path, sqlite3.Connection)
    connection = path if supplied_connection else connect_read_only(
        path, immutable=immutable, require_empty_wal=require_empty_wal
    )
    try:
        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError(f"source quick_check failed: {source}")
        tables = {
            str(row[0]) for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        required = {"tags", "file_tags", "tag_store_meta"}
        if not required <= tables:
            raise RuntimeError(f"source tables incomplete: {source}")
        if source in {"wd", "ram", "scene"}:
            wrong_source_rows = int(connection.execute(
                "SELECT COUNT(*) FROM file_tags WHERE source<>?", (source,)
            ).fetchone()[0])
        else:
            wrong_source_rows = int(connection.execute(
                "SELECT COUNT(*) FROM file_tags "
                "WHERE source IN ('wd','ram','scene')"
            ).fetchone()[0])
        if wrong_source_rows:
            raise RuntimeError(
                f"source store contains wrong-source rows: {source}={wrong_source_rows}"
            )
        null_confidence_rows = int(connection.execute(
            "SELECT COUNT(*) FROM file_tags WHERE confidence IS NULL"
        ).fetchone()[0])
        if null_confidence_rows:
            raise RuntimeError(
                f"source store contains NULL confidence: {source}={null_confidence_rows}"
            )
        tag_columns = _table_columns(connection, "tags")
        created = "created_time" if "created_time" in tag_columns else "NULL"
        tag_count, tag_sha = _digest_rows(connection.execute(
            f"SELECT id,name,{created} FROM tags ORDER BY id"
        ))
        file_columns = _table_columns(connection, "file_tags")
        rank = "rank" if "rank" in file_columns else "NULL"
        association_count, association_sha = _digest_rows(connection.execute(
            "SELECT file_id,tag_id,source,confidence," + rank + " "
            "FROM file_tags ORDER BY file_id,tag_id,source,id"
        ))
        rank_count, rank_sha = _digest_rows(connection.execute(
            "SELECT file_id,tag_id," + rank + " FROM file_tags "
            "WHERE " + rank + " IS NOT NULL ORDER BY file_id," + rank + ",tag_id"
        ))
        if source != "scene" and rank_count:
            raise RuntimeError(
                f"non-scene source contains ranked rows: {source}={rank_count}"
            )
        generation_row = connection.execute(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        ).fetchone()
        if generation_row is None or int(generation_row[0]) < 0:
            raise RuntimeError(f"source generation invalid: {source}")
        maximum_change_id = 0
        if "tag_store_changes" in tables:
            maximum_change_id = int(connection.execute(
                "SELECT COALESCE(MAX(id),0) FROM tag_store_changes"
            ).fetchone()[0])
            change_rows = connection.execute(
                "SELECT generation,COUNT(*),MIN(part_count),MAX(part_count),"
                "MIN(part_index),MAX(part_index),COUNT(DISTINCT part_index),"
                "COUNT(DISTINCT kind) FROM tag_store_changes GROUP BY generation"
            ).fetchall()
            for row in change_rows:
                part_count = int(row[2])
                if (
                    int(row[1]) != part_count
                    or int(row[3]) != part_count
                    or int(row[4]) != 0
                    or int(row[5]) != part_count - 1
                    or int(row[6]) != part_count
                    or int(row[7]) != 1
                ):
                    raise RuntimeError(
                        f"source change generation is incomplete: {source}:{row[0]}"
                    )
            if change_rows and int(change_rows[-1][0]) != int(generation_row[0]):
                raise RuntimeError(
                    f"source change ledger trails generation: {source}"
                )
        return {
            "association_count": association_count,
            "association_sha256": association_sha,
            "generation": int(generation_row[0]),
            "maximum_change_id": maximum_change_id,
            "quick_check": "ok",
            "rank_count": rank_count,
            "rank_sha256": rank_sha,
            "tag_count": tag_count,
            "tag_sha256": tag_sha,
        }
    finally:
        if not supplied_connection:
            connection.close()


def source_store_summary_connection(
    connection: sqlite3.Connection,
    source: str,
) -> dict:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("source summary connection must be sqlite3.Connection")
    return source_store_summary(connection, source)


def aggregate_source_summary(
    path: str | Path | sqlite3.Connection,
    source: str,
    *,
    require_empty_wal: bool = False,
) -> dict:
    if source not in TAG_STORE_SOURCES:
        raise ValueError(f"invalid source: {source}")
    supplied_connection = isinstance(path, sqlite3.Connection)
    connection = path if supplied_connection else connect_read_only(
        path, require_empty_wal=require_empty_wal
    )
    try:
        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError("aggregate quick_check failed")
        tag_count, tag_sha = _digest_rows(connection.execute(
            "SELECT source_tag_id,name,created_time FROM aggregate_tags "
            "WHERE store_source=? ORDER BY source_tag_id",
            (source,),
        ))
        association_count, association_sha = _digest_rows(connection.execute(
            "SELECT file_id,source_tag_id,row_source,confidence,rank "
            "FROM aggregate_file_tags WHERE store_source=? "
            "ORDER BY file_id,source_tag_id,row_source",
            (source,),
        ))
        rank_count, rank_sha = _digest_rows(connection.execute(
            "SELECT file_id,source_tag_id,rank FROM aggregate_file_tags "
            "WHERE store_source=? AND rank IS NOT NULL "
            "ORDER BY file_id,rank,source_tag_id",
            (source,),
        ))
        state = connection.execute(
            "SELECT applied_generation,applied_change_id "
            "FROM aggregate_source_state WHERE store_source=?",
            (source,),
        ).fetchone()
        if state is None:
            raise RuntimeError(f"aggregate source state missing: {source}")
        return {
            "association_count": association_count,
            "association_sha256": association_sha,
            "generation": int(state[0]),
            "maximum_change_id": int(state[1]),
            "quick_check": "ok",
            "rank_count": rank_count,
            "rank_sha256": rank_sha,
            "tag_count": tag_count,
            "tag_sha256": tag_sha,
        }
    finally:
        if not supplied_connection:
            connection.close()


def aggregate_source_summary_connection(
    connection: sqlite3.Connection,
    source: str,
) -> dict:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("aggregate summary connection must be sqlite3.Connection")
    return aggregate_source_summary(connection, source)


def audit_tag_policy(
    database_dir: str | Path,
    *,
    profile: str,
    aggregate_database: str | Path | None = None,
) -> dict:
    raw_database = Path(os.path.abspath(database_dir))
    if has_reparse_component(raw_database):
        raise ValueError(f"database directory contains a link: {raw_database}")
    database = raw_database.resolve()
    if not database.is_dir():
        raise FileNotFoundError(f"database directory does not exist: {database}")
    if not profile or any(character in profile for character in "\\/:"):
        raise ValueError("profile must be a filename component")
    stores = database / f"{profile}_tag_stores"
    aggregate = Path(os.path.abspath(aggregate_database)) if aggregate_database else (
        stores / f"{profile}_tags_all.db"
    )
    sources = {}
    for source in TAG_STORE_SOURCES:
        path = stores / f"{profile}_tags_{source}.db"
        authoritative = source_store_summary(path, source)
        derived = aggregate_source_summary(aggregate, source)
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
        "aggregate_database": str(aggregate),
        "database_directory": str(database),
        "profile": profile,
        "sources": sources,
        "status": "equivalent" if all(
            item["equivalent"] for item in sources.values()
        ) else "mismatch",
    }
    if result["status"] != "equivalent":
        raise RuntimeError("tag aggregate equivalence mismatch")
    return result


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only source/aggregate tag-policy equivalence audit."
    )
    parser.add_argument("--database-dir", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--aggregate-database", type=Path)
    parser.add_argument("--evidence-json", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    evidence = args.evidence_json.resolve()
    if evidence.exists():
        print(f"tag policy audit failed: evidence already exists: {evidence}", file=sys.stderr)
        return 1
    if not evidence.parent.is_dir():
        print(
            f"tag policy audit failed: evidence directory does not exist: {evidence.parent}",
            file=sys.stderr,
        )
        return 1
    try:
        result = audit_tag_policy(
            args.database_dir,
            profile=args.profile,
            aggregate_database=args.aggregate_database,
        )
        with evidence.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except Exception as exc:
        print(f"tag policy audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
