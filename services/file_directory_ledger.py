"""Logical change ledger for file fields used by the tag-directory index.

Only Gallery-supported writes call this module.  Physical SQLite file/WAL
timestamps are diagnostics, not logical content versions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from typing import Iterable

from sqlalchemy import text


CHANGE_KINDS = frozenset((
    "upsert_files",
    "delete_files",
    "exclude_files",
    "unexclude_files",
))
CHANGE_PART_MAX_IDS = 4096

_EXPECTED_COLUMNS = {
    "file_directory_meta": ("id", "generation"),
    "file_directory_changes": (
        "id",
        "generation",
        "part_index",
        "part_count",
        "kind",
        "payload_json",
        "created_time",
    ),
}
_EXPECTED_SQL_FRAGMENTS = {
    "file_directory_meta": (
        "idintegerprimarykeycheck(id=1)",
        "generationintegernotnull",
    ),
    "file_directory_changes": (
        "idintegerprimarykeyautoincrement",
        "generationintegernotnull",
        "part_indexintegernotnull",
        "part_countintegernotnull",
        "kindtextnotnullcheck(kindin('upsert_files','delete_files','exclude_files','unexclude_files'))",
        "payload_jsontextnotnull",
        "unique(generation,part_index)",
        "check(part_index>=0andpart_index<part_count)",
    ),
}

META_DDL = (
    "CREATE TABLE IF NOT EXISTS file_directory_meta ("
    "id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL)"
)
CHANGES_DDL = (
    "CREATE TABLE IF NOT EXISTS file_directory_changes ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "generation INTEGER NOT NULL, part_index INTEGER NOT NULL, "
    "part_count INTEGER NOT NULL, "
    "kind TEXT NOT NULL CHECK(kind IN "
    "('upsert_files','delete_files','exclude_files','unexclude_files')), "
    "payload_json TEXT NOT NULL, "
    "created_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, "
    "UNIQUE(generation,part_index), "
    "CHECK(part_index>=0 AND part_index<part_count))"
)


class FileDirectoryLedgerError(RuntimeError):
    pass


class FileDirectoryLedgerGap(FileDirectoryLedgerError):
    pass


def _execute(connection, statement: str, parameters=()):
    driver_execute = getattr(connection, "exec_driver_sql", None)
    if driver_execute is not None:
        return driver_execute(statement, parameters)
    return connection.execute(statement, parameters)


def _validate_schema(connection, *, require_all: bool) -> bool:
    """Reject incompatible approved-table names instead of trying to repair them."""
    tables = {
        str(row[0])
        for row in _execute(
            connection, "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    for table, expected in _EXPECTED_COLUMNS.items():
        if table not in tables:
            continue
        columns = tuple(
            str(row[1])
            for row in _execute(connection, f"PRAGMA table_info('{table}')").fetchall()
        )
        if columns != expected:
            raise FileDirectoryLedgerError(
                f"file_directory_schema_incompatible:{table}"
            )
        sql_row = _execute(
            connection,
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone()
        normalized_sql = "".join(str(sql_row[0] if sql_row else "").lower().split())
        if any(
            fragment not in normalized_sql
            for fragment in _EXPECTED_SQL_FRAGMENTS[table]
        ):
            raise FileDirectoryLedgerError(
                f"file_directory_schema_incompatible:{table}"
            )
    complete = set(_EXPECTED_COLUMNS) <= tables
    if require_all and not complete:
        raise FileDirectoryLedgerError("file_directory_schema_missing")
    if complete and require_all:
        row = _execute(
            connection,
            "SELECT generation,typeof(generation) FROM file_directory_meta WHERE id=1",
        ).fetchone()
        count = _execute(
            connection, "SELECT COUNT(*) FROM file_directory_meta"
        ).fetchone()
        if (
            row is None
            or str(row[1]) != "integer"
            or int(row[0]) < 0
            or count is None
            or int(count[0]) != 1
        ):
            raise FileDirectoryLedgerError("file_directory_meta_invalid")
    return complete


def ensure_schema(connection) -> None:
    """Idempotently add only the two approved system tables."""
    _validate_schema(connection, require_all=False)
    _execute(connection, META_DDL)
    _execute(connection, CHANGES_DDL)
    _execute(connection,
        "INSERT OR IGNORE INTO file_directory_meta(id,generation) VALUES(1,0)"
    )
    _validate_schema(connection, require_all=True)


def ensure_schema_path(path: str | os.PathLike[str]) -> None:
    resolved = Path(path).resolve()
    if resolved.is_file():
        try:
            readonly = sqlite3.connect(
                resolved.as_uri() + "?mode=ro", uri=True, timeout=5
            )
            try:
                if _validate_schema(readonly, require_all=False):
                    _validate_schema(readonly, require_all=True)
                    return
            finally:
                readonly.close()
        except FileDirectoryLedgerError:
            raise
        except (OSError, sqlite3.Error) as exc:
            raise FileDirectoryLedgerError(
                "file_directory_schema_unreadable"
            ) from exc
    connection = sqlite3.connect(str(resolved), timeout=60)
    try:
        _validate_schema(connection, require_all=False)
        connection.execute(META_DDL)
        connection.execute(CHANGES_DDL)
        connection.execute(
            "INSERT OR IGNORE INTO file_directory_meta(id,generation) VALUES(1,0)"
        )
        _validate_schema(connection, require_all=True)
        connection.commit()
    except FileDirectoryLedgerError:
        connection.rollback()
        raise
    except (OSError, sqlite3.Error) as exc:
        connection.rollback()
        raise FileDirectoryLedgerError("file_directory_schema_create_failed") from exc
    finally:
        connection.close()


def _normalize(kind: str, file_ids: Iterable[int]) -> tuple[str, list[int]]:
    kind = str(kind)
    if kind not in CHANGE_KINDS:
        raise ValueError(f"invalid file directory change kind: {kind!r}")
    values = []
    for value in file_ids:
        if isinstance(value, bool):
            raise ValueError("file ids must be positive integers")
        number = int(value)
        if number <= 0:
            raise ValueError("file ids must be positive integers")
        values.append(number)
    normalized = sorted(set(values))
    if not normalized:
        raise ValueError("file directory change requires file ids")
    return kind, normalized


def _parts(file_ids: list[int]) -> list[str]:
    return [
        json.dumps(
            {"file_ids": file_ids[offset:offset + CHANGE_PART_MAX_IDS]},
            sort_keys=True,
            separators=(",", ":"),
        )
        for offset in range(0, len(file_ids), CHANGE_PART_MAX_IDS)
    ]


def record_file_directory_change(connection, *, kind: str, file_ids: Iterable[int]) -> int:
    """Record one logical generation in the caller's existing transaction."""
    kind, values = _normalize(kind, file_ids)
    updated = connection.execute(text(
        "UPDATE file_directory_meta SET generation=generation+1 WHERE id=1"
    ))
    if updated.rowcount != 1:
        raise FileDirectoryLedgerError("file_directory_meta_invalid")
    generation = int(connection.execute(text(
        "SELECT generation FROM file_directory_meta WHERE id=1"
    )).scalar_one())
    payloads = _parts(values)
    for part_index, payload in enumerate(payloads):
        connection.execute(text(
            "INSERT INTO file_directory_changes "
            "(generation,part_index,part_count,kind,payload_json) "
            "VALUES (:generation,:part_index,:part_count,:kind,:payload)"
        ), {
            "generation": generation,
            "part_index": part_index,
            "part_count": len(payloads),
            "kind": kind,
            "payload": payload,
        })
    return generation


async def record_file_directory_change_async(
    session, *, kind: str, file_ids: Iterable[int],
) -> int:
    """AsyncSession variant; commit remains owned by the caller."""
    kind, values = _normalize(kind, file_ids)
    updated = await session.execute(text(
        "UPDATE file_directory_meta SET generation=generation+1 WHERE id=1"
    ))
    if updated.rowcount != 1:
        raise FileDirectoryLedgerError("file_directory_meta_invalid")
    generation = int((await session.execute(text(
        "SELECT generation FROM file_directory_meta WHERE id=1"
    ))).scalar_one())
    payloads = _parts(values)
    for part_index, payload in enumerate(payloads):
        await session.execute(text(
            "INSERT INTO file_directory_changes "
            "(generation,part_index,part_count,kind,payload_json) "
            "VALUES (:generation,:part_index,:part_count,:kind,:payload)"
        ), {
            "generation": generation,
            "part_index": part_index,
            "part_count": len(payloads),
            "kind": kind,
            "payload": payload,
        })
    return generation


def _readonly(path: str | os.PathLike[str]) -> sqlite3.Connection:
    resolved = Path(path).resolve()
    try:
        connection = sqlite3.connect(
            resolved.as_uri() + "?mode=ro", uri=True, timeout=60
        )
        connection.execute("PRAGMA query_only=ON")
        return connection
    except (OSError, sqlite3.Error) as exc:
        raise FileDirectoryLedgerError("file_directory_ledger_unreadable") from exc


def read_generation(path: str | os.PathLike[str]) -> int:
    connection = _readonly(path)
    try:
        _validate_schema(connection, require_all=True)
        row = connection.execute(
            "SELECT generation FROM file_directory_meta WHERE id=1"
        ).fetchone()
    except FileDirectoryLedgerError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise FileDirectoryLedgerError("file_directory_ledger_unreadable") from exc
    finally:
        connection.close()
    if row is None:
        raise FileDirectoryLedgerError("file_directory_meta_missing")
    return int(row[0])


def read_changes(
    path: str | os.PathLike[str], after_generation: int,
) -> tuple[set[int], int, int, dict[int, int]]:
    """Validate and return every complete generation after the cursor."""
    after_generation = int(after_generation)
    if after_generation < 0:
        raise FileDirectoryLedgerGap("file directory generation cursor is invalid")
    connection = _readonly(path)
    try:
        _validate_schema(connection, require_all=True)
        current_row = connection.execute(
            "SELECT generation FROM file_directory_meta WHERE id=1"
        ).fetchone()
        rows = connection.execute(
            "SELECT generation,part_index,part_count,id,kind,payload_json "
            "FROM file_directory_changes WHERE generation>? "
            "ORDER BY generation,part_index",
            (after_generation,),
        ).fetchall()
        max_row = connection.execute(
            "SELECT MAX(id) FROM file_directory_changes WHERE generation<=?",
            (int(current_row[0]) if current_row is not None else 0,),
        ).fetchone()
    except FileDirectoryLedgerError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise FileDirectoryLedgerError("file_directory_ledger_unreadable") from exc
    finally:
        connection.close()
    if current_row is None:
        raise FileDirectoryLedgerError("file_directory_meta_missing")
    current = int(current_row[0])
    if current < after_generation:
        raise FileDirectoryLedgerGap("file directory generation moved backwards")
    grouped: dict[int, list[tuple]] = {}
    for row in rows:
        grouped.setdefault(int(row[0]), []).append(row)
    if grouped and max(grouped) > current:
        raise FileDirectoryLedgerGap(
            "file directory ledger generation is ahead of metadata"
        )
    expected = after_generation + 1
    file_ids: set[int] = set()
    cursors: dict[int, int] = {}
    max_change_id = int((max_row[0] if max_row else 0) or 0)
    for generation in sorted(grouped):
        if generation != expected:
            raise FileDirectoryLedgerGap(
                f"file directory ledger gap: expected {expected}, got {generation}"
            )
        generation_rows = grouped[generation]
        part_counts = {int(row[2]) for row in generation_rows}
        kinds = {str(row[4]) for row in generation_rows}
        if len(part_counts) != 1 or len(kinds) != 1:
            raise FileDirectoryLedgerGap(
                f"incomplete file directory generation: {generation}"
            )
        part_count = next(iter(part_counts))
        indexes = sorted(int(row[1]) for row in generation_rows)
        if part_count <= 0 or indexes != list(range(part_count)):
            raise FileDirectoryLedgerGap(
                f"incomplete file directory generation: {generation}"
            )
        if next(iter(kinds)) not in CHANGE_KINDS:
            raise FileDirectoryLedgerGap(
                f"invalid file directory change kind: {generation}"
            )
        generation_ids: set[int] = set()
        for row in generation_rows:
            try:
                payload = json.loads(row[5])
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise FileDirectoryLedgerGap("invalid file directory payload") from exc
            values = payload.get("file_ids") if isinstance(payload, dict) else None
            if not isinstance(values, list) or not values:
                raise FileDirectoryLedgerGap("invalid file directory file_ids")
            normalized = []
            for value in values:
                if type(value) is not int or int(value) <= 0:
                    raise FileDirectoryLedgerGap("invalid file directory file id")
                normalized.append(int(value))
            if len(normalized) != len(set(normalized)):
                raise FileDirectoryLedgerGap("duplicate file directory file id")
            if generation_ids.intersection(normalized):
                raise FileDirectoryLedgerGap("duplicate file directory file id")
            generation_ids.update(normalized)
            file_ids.update(normalized)
        cursors[generation] = max(int(row[3]) for row in generation_rows)
        expected += 1
    if current >= expected:
        raise FileDirectoryLedgerGap(
            f"file directory ledger gap: expected {expected}, current {current}"
        )
    return file_ids, current, max_change_id, cursors
