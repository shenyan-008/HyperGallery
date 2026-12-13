# PURPOSE: Validate and read the derived tag aggregate behind source/files freshness fences.
# WHEN: Start tag consumers, synchronize the aggregate, or serve tag counts and file IDs.
# MAINTAIN: Keep four source stores authoritative and never create or repair runtime databases here.
# DO NOT: Publish migrations, write source stores, inspect media, or trust an unfenced aggregate read.
"""Fail-closed runtime contract for the derived tag aggregate."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Callable

from services.tag_store import (
    TAG_STORE_SOURCES,
    read_all_tag_store_generations,
    tag_aggregate_path,
    tag_store_path,
    validate_tag_store_source,
)


AGGREGATE_RECEIPT_VERSION = 1
TAG_AGGREGATE_SCHEMA_DDL = (
    "CREATE TABLE aggregate_tags ("
    "store_source TEXT NOT NULL, source_tag_id INTEGER NOT NULL, "
    "name TEXT NOT NULL, created_time DATETIME, "
    "PRIMARY KEY (store_source, source_tag_id))",
    "CREATE TABLE aggregate_file_tags ("
    "store_source TEXT NOT NULL, file_id INTEGER NOT NULL, "
    "source_tag_id INTEGER NOT NULL, row_source TEXT NOT NULL, "
    "confidence INTEGER NOT NULL, rank INTEGER, "
    "PRIMARY KEY (store_source, file_id, source_tag_id, row_source), "
    "CHECK (rank IS NULL OR (rank >= 1 AND rank <= 25)))",
    "CREATE TABLE aggregate_source_state ("
    "store_source TEXT PRIMARY KEY, applied_generation INTEGER NOT NULL, "
    "applied_change_id INTEGER NOT NULL, "
    "CHECK (applied_generation >= 0), CHECK (applied_change_id >= 0))",
    "CREATE INDEX ix_aggregate_file_tags_source_file "
    "ON aggregate_file_tags(store_source, file_id)",
    "CREATE INDEX ix_aggregate_file_tags_source_tag_confidence_file "
    "ON aggregate_file_tags(store_source, source_tag_id, confidence, file_id)",
    "CREATE INDEX ix_aggregate_file_tags_source_rank_tag_file "
    "ON aggregate_file_tags(store_source, rank, source_tag_id, file_id)",
)


class TagAggregateConfigurationError(RuntimeError):
    """The aggregate/receipt pair exists but is not safe to consume."""


class TagViewChanging(RuntimeError):
    """A stable tag/files snapshot was not available within the retry budget."""


@dataclass(frozen=True)
class TagFilterPolicy:
    wd_min_milli: int = 750
    ram_min_milli: int = 750
    scene_top_k: int = 5

    def __post_init__(self) -> None:
        for value, label in (
            (self.wd_min_milli, "wd_min_milli"),
            (self.ram_min_milli, "ram_min_milli"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 500 <= value <= 1000:
                raise ValueError(f"invalid {label}")
        if (
            isinstance(self.scene_top_k, bool)
            or not isinstance(self.scene_top_k, int)
            or not 1 <= self.scene_top_k <= 25
        ):
            raise ValueError("invalid scene_top_k")


DEFAULT_TAG_FILTER_POLICY = TagFilterPolicy()


@dataclass(frozen=True)
class AggregateRuntimeState:
    enabled: bool
    reason: str
    aggregate_path: str
    receipt_path: str
    applied_generations: tuple[int, int, int, int]
    applied_change_ids: tuple[int, int, int, int]
    source_schema_sha256: dict[str, str]


@dataclass(frozen=True)
class FilesRevision:
    data_version: int
    main_size: int
    main_mtime_ns: int
    wal_size: int
    wal_mtime_ns: int


@dataclass(frozen=True)
class TagViewToken:
    source_generations_before: tuple[int, int, int, int]
    source_generations_after: tuple[int, int, int, int]
    files_before: FilesRevision
    files_after: FilesRevision
    aggregate_generations_before: tuple[int, int, int, int] | None
    aggregate_generations_after: tuple[int, int, int, int] | None
    used_aggregate: bool
    attempt: int

    @property
    def cache_identity(self):
        return (
            self.source_generations_before,
            self.source_generations_after,
            self.files_before,
            self.files_after,
        )


def tag_aggregate_receipt_path() -> str:
    return tag_aggregate_path() + ".receipt.json"


def create_aggregate_schema(
    connection: sqlite3.Connection,
    *,
    source_states: dict[str, tuple[int, int]],
) -> None:
    """Create schema on an explicitly opened pending database.

    Runtime startup never calls this function. The explicit migration owns the
    path, transaction, backup, audit, and atomic publication around it.
    """
    if set(source_states) != set(TAG_STORE_SOURCES):
        raise ValueError("aggregate source states must contain exactly four sources")
    normalized = {}
    for source in TAG_STORE_SOURCES:
        state = source_states[source]
        if (
            not isinstance(state, tuple)
            or len(state) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                   for value in state)
        ):
            raise ValueError(f"invalid aggregate source state: {source}")
        normalized[source] = state
    for statement in TAG_AGGREGATE_SCHEMA_DDL:
        connection.execute(statement)
    connection.executemany(
        "INSERT INTO aggregate_source_state"
        "(store_source,applied_generation,applied_change_id) VALUES (?,?,?)",
        [
            (source, normalized[source][0], normalized[source][1])
            for source in TAG_STORE_SOURCES
        ],
    )


def _regular_file(path: Path, error_code: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise TagAggregateConfigurationError(error_code)
    return path.resolve()


def _sqlite_readonly_uri(path: str | Path) -> str:
    return Path(os.path.abspath(os.fspath(path))).as_uri() + "?mode=ro"


def _read_only_connection(path: str | Path) -> sqlite3.Connection:
    resolved = _regular_file(Path(path), f"database_missing: {path}")
    connection = sqlite3.connect(
        _sqlite_readonly_uri(resolved), uri=True, timeout=30
    )
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute("PRAGMA query_only=ON")
    return connection


def database_schema_sha256(path: str | Path) -> str:
    connection = _read_only_connection(path)
    try:
        rows = connection.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master "
            "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
            "ORDER BY type,name"
        ).fetchall()
    finally:
        connection.close()
    normalized = [
        [str(value) if value is not None else None for value in row]
        for row in rows
    ]
    payload = json.dumps(
        normalized, ensure_ascii=True, sort_keys=False, separators=(",", ":")
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _profile_binding_payload() -> dict:
    import config

    return {
        "profile": str(config.DATABASE_PROFILE),
        "database_dir": os.path.abspath(config.DATABASE_DIR),
        "aggregate_database": tag_aggregate_path(),
        "source_databases": {
            source: tag_store_path(source) for source in TAG_STORE_SOURCES
        },
    }


def profile_binding_sha256() -> str:
    payload = json.dumps(
        _profile_binding_payload(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_aggregate_receipt_payload() -> dict:
    """Build the exact receipt payload for an already published test/pending DB."""
    import config

    aggregate = tag_aggregate_path()
    sources = {source: tag_store_path(source) for source in TAG_STORE_SOURCES}
    return {
        "receipt_version": AGGREGATE_RECEIPT_VERSION,
        "status": "published",
        "publication": "atomic_rename",
        "profile": str(config.DATABASE_PROFILE),
        "aggregate_database": aggregate,
        "source_databases": sources,
        "profile_binding_sha256": profile_binding_sha256(),
        "aggregate_schema_sha256": database_schema_sha256(aggregate),
        "source_schema_sha256": {
            source: database_schema_sha256(path)
            for source, path in sources.items()
        },
    }


def _read_aggregate_source_states(path: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    connection = _read_only_connection(path)
    try:
        rows = connection.execute(
            "SELECT store_source,applied_generation,applied_change_id "
            "FROM aggregate_source_state ORDER BY store_source"
        ).fetchall()
    except sqlite3.Error as exc:
        raise TagAggregateConfigurationError("aggregate_schema_invalid") from exc
    finally:
        connection.close()
    mapping = {str(row[0]): (int(row[1]), int(row[2])) for row in rows}
    if set(mapping) != set(TAG_STORE_SOURCES) or len(rows) != len(TAG_STORE_SOURCES):
        raise TagAggregateConfigurationError("source_state_incomplete")
    if any(generation < 0 or change_id < 0 for generation, change_id in mapping.values()):
        raise TagAggregateConfigurationError("source_state_invalid")
    return (
        tuple(mapping[source][0] for source in TAG_STORE_SOURCES),
        tuple(mapping[source][1] for source in TAG_STORE_SOURCES),
    )


def inspect_tag_aggregate_runtime() -> AggregateRuntimeState:
    import config

    aggregate = Path(tag_aggregate_path())
    receipt_path = Path(tag_aggregate_receipt_path())
    aggregate_exists = aggregate.exists() or aggregate.is_symlink()
    receipt_exists = receipt_path.exists() or receipt_path.is_symlink()
    if not aggregate_exists and not receipt_exists:
        return AggregateRuntimeState(
            enabled=False,
            reason="not_migrated",
            aggregate_path=str(aggregate.resolve()),
            receipt_path=str(receipt_path.resolve()),
            applied_generations=(0, 0, 0, 0),
            applied_change_ids=(0, 0, 0, 0),
            source_schema_sha256={},
        )
    if not aggregate_exists:
        raise TagAggregateConfigurationError("aggregate_missing")
    if not receipt_exists:
        raise TagAggregateConfigurationError("receipt_missing")
    aggregate = _regular_file(aggregate, "aggregate_not_regular")
    receipt_path = _regular_file(receipt_path, "receipt_not_regular")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TagAggregateConfigurationError("receipt_invalid") from exc
    if not isinstance(receipt, dict):
        raise TagAggregateConfigurationError("receipt_invalid")
    expected_scalars = {
        "receipt_version": AGGREGATE_RECEIPT_VERSION,
        "status": "published",
        "publication": "atomic_rename",
        "profile": str(config.DATABASE_PROFILE),
        "aggregate_database": str(aggregate),
        "profile_binding_sha256": profile_binding_sha256(),
    }
    for key, expected in expected_scalars.items():
        if receipt.get(key) != expected:
            raise TagAggregateConfigurationError(f"receipt_mismatch: {key}")
    expected_paths = {
        source: tag_store_path(source) for source in TAG_STORE_SOURCES
    }
    if receipt.get("source_databases") != expected_paths:
        raise TagAggregateConfigurationError("receipt_mismatch: source_databases")
    source_hashes = receipt.get("source_schema_sha256")
    if not isinstance(source_hashes, dict) or set(source_hashes) != set(TAG_STORE_SOURCES):
        raise TagAggregateConfigurationError("receipt_mismatch: source_schema_sha256")
    for source in TAG_STORE_SOURCES:
        actual = database_schema_sha256(expected_paths[source])
        if source_hashes.get(source) != actual:
            raise TagAggregateConfigurationError(
                f"source_schema_mismatch: {source}"
            )
    if receipt.get("aggregate_schema_sha256") != database_schema_sha256(aggregate):
        raise TagAggregateConfigurationError("aggregate_schema_mismatch")
    generations, change_ids = _read_aggregate_source_states(str(aggregate))
    return AggregateRuntimeState(
        enabled=True,
        reason="published",
        aggregate_path=str(aggregate),
        receipt_path=str(receipt_path),
        applied_generations=generations,
        applied_change_ids=change_ids,
        source_schema_sha256=dict(source_hashes),
    )


def read_aggregate_source_generations(path: str | None = None) -> tuple[int, int, int, int]:
    generations, _change_ids = _read_aggregate_source_states(
        path or tag_aggregate_path()
    )
    return (
        generations[0], generations[1], generations[2], generations[3]
    )


def _path_revision(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return 0, 0
    return int(stat.st_size), int(stat.st_mtime_ns)


class _FilesRevisionReader:
    def __init__(self, path: str):
        self.path = str(Path(path).resolve())
        self._local = threading.local()

    def _connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = self._local.connection = _read_only_connection(self.path)
        return connection

    def read(self) -> FilesRevision:
        connection = self._connection()
        version = int(
            connection.execute("PRAGMA data_version").fetchone()[0]
        )
        main_size, main_mtime = _path_revision(Path(self.path))
        wal_size, wal_mtime = _path_revision(Path(self.path + "-wal"))
        return FilesRevision(
            data_version=version,
            main_size=main_size,
            main_mtime_ns=main_mtime,
            wal_size=wal_size,
            wal_mtime_ns=wal_mtime,
        )

    def close(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
            self._local.connection = None


_revision_readers: dict[str, _FilesRevisionReader] = {}
_revision_readers_lock = threading.Lock()


def _files_revision_reader() -> _FilesRevisionReader:
    import config

    path = str(Path(config.DATABASE_PATH).resolve())
    with _revision_readers_lock:
        reader = _revision_readers.get(path)
        if reader is None:
            reader = _FilesRevisionReader(path)
            _revision_readers[path] = reader
        return reader


def read_files_revision() -> FilesRevision:
    return _files_revision_reader().read()


def close_tag_aggregate_resources() -> None:
    with _revision_readers_lock:
        readers = list(_revision_readers.values())
        _revision_readers.clear()
    for reader in readers:
        reader.close()


def _attach_files(connection: sqlite3.Connection) -> None:
    import config

    files_path = _regular_file(Path(config.DATABASE_PATH), "files_database_missing")
    connection.execute(
        "ATTACH DATABASE ? AS live_files",
        (_sqlite_readonly_uri(files_path),),
    )


def _live_files_excluded_clause(connection: sqlite3.Connection) -> str:
    columns = {
        str(row[1])
        for row in connection.execute("PRAGMA live_files.table_info('files')").fetchall()
    }
    return " AND f.is_excluded=0" if "is_excluded" in columns else ""


def _source_filter_sql(
    source: str, alias: str, policy: TagFilterPolicy
) -> tuple[str, tuple[int, ...]]:
    source = validate_tag_store_source(source)
    if source == "wd":
        return f"{alias}.confidence>=?", (policy.wd_min_milli,)
    if source == "ram":
        return f"{alias}.confidence>=?", (policy.ram_min_milli,)
    if source == "scene":
        return f"{alias}.rank IS NOT NULL AND {alias}.rank<=?", (policy.scene_top_k,)
    return "1=1", ()


def _source_tag_rows(source: str, policy: TagFilterPolicy) -> list[dict]:
    connection = _read_only_connection(tag_store_path(source))
    try:
        _attach_files(connection)
        excluded_sql = _live_files_excluded_clause(connection)
        predicate, parameters = _source_filter_sql(source, "ft", policy)
        rows = connection.execute(
            "WITH tag_counts AS ("
            " SELECT ft.tag_id,COUNT(DISTINCT ft.file_id) AS file_count,"
            " AVG(ft.confidence) AS avg_conf"
            " FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id"
            f" WHERE f.file_type='image'{excluded_sql} AND ({predicate}) GROUP BY ft.tag_id)"
            " SELECT t.id,t.name,t.created_time,c.file_count,c.avg_conf"
            " FROM tags t LEFT JOIN tag_counts c ON c.tag_id=t.id"
            " ORDER BY t.name,t.id",
            parameters,
        ).fetchall()
    finally:
        connection.close()
    return [
        {
            "store_source": source,
            "source_tag_id": int(row[0]),
            "name": str(row[1]),
            "created_time": row[2],
            "file_count": int(row[3] or 0),
            "avg_conf": float(row[4] or 0),
        }
        for row in rows
    ]


def _aggregate_tag_rows(policy: TagFilterPolicy) -> list[dict]:
    connection = _read_only_connection(tag_aggregate_path())
    rows = []
    try:
        _attach_files(connection)
        excluded_sql = _live_files_excluded_clause(connection)
        for source in TAG_STORE_SOURCES:
            predicate, policy_parameters = _source_filter_sql(source, "aft", policy)
            rows.extend(connection.execute(
                "SELECT t.store_source,t.source_tag_id,t.name,t.created_time,"
                " COUNT(DISTINCT aft.file_id),"
                " AVG(aft.confidence)"
                " FROM aggregate_tags t JOIN aggregate_file_tags aft"
                " ON aft.store_source=t.store_source"
                " AND aft.source_tag_id=t.source_tag_id"
                " JOIN live_files.files f ON f.id=aft.file_id"
                f" WHERE t.store_source=? AND f.file_type='image'{excluded_sql}"
                f" AND ({predicate})"
                " GROUP BY t.store_source,t.source_tag_id,t.name,t.created_time"
                " ORDER BY t.name,t.source_tag_id",
                (source, *policy_parameters),
            ).fetchall())
    finally:
        connection.close()
    return [
        {
            "store_source": str(row[0]),
            "source_tag_id": int(row[1]),
            "name": str(row[2]),
            "created_time": row[3],
            "file_count": int(row[4]),
            "avg_conf": float(row[5] or 0),
        }
        for row in rows
    ]


def _query_tag_rows(
    use_aggregate: bool, policy: TagFilterPolicy = DEFAULT_TAG_FILTER_POLICY
) -> list[dict]:
    if use_aggregate:
        return _aggregate_tag_rows(policy)
    rows = []
    for source in TAG_STORE_SOURCES:
        rows.extend(_source_tag_rows(source, policy))
    return rows


def _source_tag_and_file_ids(
    source: str, tag_id: int, policy: TagFilterPolicy
):
    connection = _read_only_connection(tag_store_path(source))
    try:
        _attach_files(connection)
        excluded_sql = _live_files_excluded_clause(connection)
        tag = connection.execute(
            "SELECT id,name,created_time FROM tags WHERE id=?", (tag_id,)
        ).fetchone()
        predicate, policy_parameters = _source_filter_sql(source, "ft", policy)
        ids = connection.execute(
            "SELECT DISTINCT ft.file_id FROM file_tags ft"
            " JOIN live_files.files f ON f.id=ft.file_id"
            f" WHERE ft.tag_id=? AND f.file_type='image'{excluded_sql}"
            f" AND ({predicate}) ORDER BY ft.file_id",
            (tag_id, *policy_parameters),
        ).fetchall()
    finally:
        connection.close()
    return (
        None if tag is None else {
            "store_source": source,
            "source_tag_id": int(tag[0]),
            "name": str(tag[1]),
            "created_time": tag[2],
        },
        [int(row[0]) for row in ids],
    )


def _aggregate_tag_and_file_ids(
    source: str, tag_id: int, policy: TagFilterPolicy
):
    connection = _read_only_connection(tag_aggregate_path())
    try:
        _attach_files(connection)
        excluded_sql = _live_files_excluded_clause(connection)
        tag = connection.execute(
            "SELECT source_tag_id,name,created_time FROM aggregate_tags"
            " WHERE store_source=? AND source_tag_id=?",
            (source, tag_id),
        ).fetchone()
        predicate, policy_parameters = _source_filter_sql(source, "aft", policy)
        ids = connection.execute(
            "SELECT DISTINCT aft.file_id FROM aggregate_file_tags aft"
            " JOIN live_files.files f ON f.id=aft.file_id"
            " WHERE aft.store_source=? AND aft.source_tag_id=?"
            f" AND f.file_type='image'{excluded_sql}"
            f" AND ({predicate}) ORDER BY aft.file_id",
            (source, tag_id, *policy_parameters),
        ).fetchall()
    finally:
        connection.close()
    return (
        None if tag is None else {
            "store_source": source,
            "source_tag_id": int(tag[0]),
            "name": str(tag[1]),
            "created_time": tag[2],
        },
        [int(row[0]) for row in ids],
    )


def _query_tag_and_file_ids(
    use_aggregate: bool,
    source: str,
    tag_id: int,
    policy: TagFilterPolicy,
):
    if use_aggregate:
        return _aggregate_tag_and_file_ids(source, tag_id, policy)
    return _source_tag_and_file_ids(source, tag_id, policy)


def _fenced_read(
    query: Callable[[bool], object], *, max_attempts: int = 2,
):
    if max_attempts not in (1, 2):
        raise ValueError("tag view max_attempts must be 1 or 2")
    for attempt in range(1, max_attempts + 1):
        source_before = tuple(read_all_tag_store_generations())
        files_before = read_files_revision()
        runtime = inspect_tag_aggregate_runtime()
        aggregate_before = (
            read_aggregate_source_generations(runtime.aggregate_path)
            if runtime.enabled else None
        )
        use_aggregate = aggregate_before == source_before and runtime.enabled
        value = query(bool(use_aggregate))
        aggregate_after = (
            read_aggregate_source_generations(runtime.aggregate_path)
            if runtime.enabled else None
        )
        files_after = read_files_revision()
        source_after = tuple(read_all_tag_store_generations())
        aggregate_stable = (
            not use_aggregate
            or aggregate_before == aggregate_after == source_before == source_after
        )
        # 允许 source generation 单调递增（打标进程正常写入前进）；
        # SQLite WAL 快照隔离保证本次查询读到的是完整一致版本（可能旧几秒）。
        # 只拒绝回退/删除（任何一源 generation 减小 = 异常），files 库变化仍重试。
        source_forward = all(
            before <= after
            for before, after in zip(source_before, source_after)
        )
        if (
            source_forward
            and files_before == files_after
            and aggregate_stable
        ):
            return value, TagViewToken(
                source_generations_before=source_before,  # type: ignore[arg-type]
                source_generations_after=source_after,  # type: ignore[arg-type]
                files_before=files_before,
                files_after=files_after,
                aggregate_generations_before=aggregate_before,
                aggregate_generations_after=aggregate_after,
                used_aggregate=bool(use_aggregate),
                attempt=attempt,
            )
    raise TagViewChanging("tag_view_changing")


def read_bounded_view_snapshot(
    query: Callable[[bool], object], *, max_attempts: int = 2,
):
    """Run a bounded tag-view query behind the standard freshness fence.

    Paged gallery/timeline consumers must not call ``read_tag_files_snapshot``:
    that API intentionally materializes the complete ID set and is unsafe for
    million-file tags.  This helper keeps the same generation/files revision
    contract while allowing a query to return only one page or one aggregate.
    The callback receives whether the validated derived aggregate may be used.
    """
    return _fenced_read(query, max_attempts=max_attempts)


def read_tag_list_snapshot(
    policy: TagFilterPolicy = DEFAULT_TAG_FILTER_POLICY,
) -> tuple[list[dict], TagViewToken]:
    if not isinstance(policy, TagFilterPolicy):
        raise TypeError("policy must be TagFilterPolicy")
    query = _query_tag_rows if policy == DEFAULT_TAG_FILTER_POLICY else (
        lambda use_aggregate: _query_tag_rows(use_aggregate, policy)
    )
    value, token = _fenced_read(query)
    return list(value), token  # type: ignore[arg-type]


def read_tag_files_snapshot(
    source: str,
    tag_id: int,
    *,
    policy: TagFilterPolicy = DEFAULT_TAG_FILTER_POLICY,
    max_attempts: int = 2,
):
    source = validate_tag_store_source(source)
    tag_id = int(tag_id)
    if tag_id <= 0:
        raise ValueError("tag id must be positive")
    if not isinstance(policy, TagFilterPolicy):
        raise TypeError("policy must be TagFilterPolicy")
    return _fenced_read(
        lambda use_aggregate: _query_tag_and_file_ids(
            use_aggregate, source, tag_id, policy
        ),
        max_attempts=max_attempts,
    )


def read_tag_file_ids_snapshot(
    source: str,
    tag_id: int,
    *,
    policy: TagFilterPolicy = DEFAULT_TAG_FILTER_POLICY,
):
    value, token = read_tag_files_snapshot(source, tag_id, policy=policy)
    _tag, file_ids = value
    return file_ids, token


def read_tag_view_revision() -> TagViewToken:
    _value, token = _fenced_read(lambda _use_aggregate: None)
    return token


def tag_view_token_is_current(token: TagViewToken) -> bool:
    """Token 是否仍代表当前标签视图。

    严格模式（默认语义）：token 与当前 revision 完全一致才算 current。
    宽松模式（网页读场景）：token 快照之后数据只前进未回退（打标进程正常
    写入）且 files 库未变，则 token 对应的快照仍是完整一致版本（只是旧几
    秒）—— 返回 True，避免打标期间点标签看文件永远 503。
    """
    try:
        current = read_tag_view_revision()
    except (OSError, sqlite3.Error, TagViewChanging):
        return False
    if current.cache_identity == token.cache_identity:
        return True
    if token.files_before != current.files_before:
        return False
    # 当前读取起点不早于 token 快照版本 = 数据自 token 之后只前进未回退
    return all(
        before >= after
        for before, after in zip(
            current.source_generations_before,
            token.source_generations_after,
        )
    )
