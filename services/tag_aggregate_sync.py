# PURPOSE: Replay complete source-store generations into the derived aggregate ledger.
# WHEN: A validated aggregate receipt enables synchronization for App or Controller.
# MAINTAIN: Hold one profile lease and commit data plus applied generation atomically.
# DO NOT: Retry semantic failures, delete change records, create/migrate stores, or bypass receipts.
"""Single-writer, generation-ordered synchronization for the tag aggregate."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Callable

from services.profile_lease import ProfileLease, ProfileLeaseBusy
from services.tag_aggregate import (
    AggregateRuntimeState,
    inspect_tag_aggregate_runtime,
)
from services.tag_store import TAG_STORE_SOURCES, tag_store_path


logger = logging.getLogger(__name__)
_SQLITE_ID_BATCH = 500


class IncompleteTagStoreChange(RuntimeError):
    """The next source generation is missing or has incomplete parts."""


class TagAggregateSyncError(RuntimeError):
    """The aggregate cannot safely advance to the next generation."""


def _normalized_source_paths(source_paths):
    if source_paths is None:
        return None
    if not isinstance(source_paths, dict) or set(source_paths) != set(
        TAG_STORE_SOURCES
    ):
        raise ValueError(
            "explicit aggregate source_paths must contain exactly "
            "wd, ram, scene, user"
        )
    normalized = {}
    for source in TAG_STORE_SOURCES:
        path = Path(source_paths[source])
        if not path.is_absolute():
            raise ValueError("explicit aggregate source paths must be absolute")
        normalized[source] = str(path.resolve())
    return normalized


def _source_path(source, source_paths):
    return (
        tag_store_path(source)
        if source_paths is None
        else source_paths[source]
    )


def _normalized_immutable_sources(immutable_sources):
    if immutable_sources is None:
        return frozenset()
    try:
        normalized = frozenset(immutable_sources)
    except TypeError as exc:
        raise ValueError("immutable_sources must be a source collection") from exc
    if not normalized <= set(TAG_STORE_SOURCES) or "scene" in normalized:
        raise ValueError(
            "immutable aggregate sources may contain only wd, ram, user"
        )
    return normalized


def _read_only_connection(
    path: str,
    *,
    connection_guard=None,
    immutable=False,
) -> sqlite3.Connection:
    resolved = Path(path).resolve()
    if resolved.is_symlink() or not resolved.is_file():
        raise TagAggregateSyncError(f"source_store_missing: {path}")
    uri = resolved.as_uri() + "?mode=ro"
    if immutable:
        uri += "&immutable=1"
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        if connection_guard is not None:
            connection_guard(connection, str(resolved))
        connection.execute("PRAGMA query_only=ON")
        return connection
    except BaseException:
        connection.close()
        raise


def _id_batches(values):
    values = list(values)
    for offset in range(0, len(values), _SQLITE_ID_BATCH):
        yield values[offset:offset + _SQLITE_ID_BATCH]


def _placeholders(values):
    return ",".join("?" for _value in values)


def _normalize_payload_ids(payload, label, generation):
    values = payload.get(label)
    if not isinstance(values, list):
        raise IncompleteTagStoreChange(
            f"generation {generation} has invalid {label}"
        )
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in values):
        raise IncompleteTagStoreChange(
            f"generation {generation} has invalid {label}"
        )
    if len(values) != len(set(values)):
        raise IncompleteTagStoreChange(
            f"generation {generation} has duplicate {label}"
        )
    return values


def _read_complete_generation(
    source_connection: sqlite3.Connection,
    *,
    source: str,
    generation: int,
    applied_change_id: int,
):
    rows = source_connection.execute(
        "SELECT id,part_index,part_count,kind,payload_json "
        "FROM tag_store_changes WHERE generation=? ORDER BY part_index",
        (generation,),
    ).fetchall()
    if not rows:
        raise IncompleteTagStoreChange(
            f"generation {generation} is missing for {source}"
        )
    part_counts = {int(row[2]) for row in rows}
    kinds = {str(row[3]) for row in rows}
    if len(part_counts) != 1 or len(kinds) != 1:
        raise IncompleteTagStoreChange(
            f"generation {generation} has inconsistent parts"
        )
    part_count = part_counts.pop()
    if part_count <= 0 or len(rows) != part_count:
        raise IncompleteTagStoreChange(
            f"generation {generation} is incomplete"
        )
    if [int(row[1]) for row in rows] != list(range(part_count)):
        raise IncompleteTagStoreChange(
            f"generation {generation} has noncontiguous parts"
        )
    change_ids = [int(row[0]) for row in rows]
    if any(change_id <= applied_change_id for change_id in change_ids):
        raise IncompleteTagStoreChange(
            f"generation {generation} has stale change ids"
        )
    file_ids = []
    tag_ids = []
    for row in rows:
        try:
            payload = json.loads(row[4])
        except (TypeError, json.JSONDecodeError) as exc:
            raise IncompleteTagStoreChange(
                f"generation {generation} has invalid payload"
            ) from exc
        if not isinstance(payload, dict) or set(payload) != {
            "source", "file_ids", "tag_ids"
        }:
            raise IncompleteTagStoreChange(
                f"generation {generation} has invalid payload"
            )
        if payload.get("source") != source:
            raise IncompleteTagStoreChange(
                f"generation {generation} has wrong source"
            )
        file_ids.extend(_normalize_payload_ids(payload, "file_ids", generation))
        tag_ids.extend(_normalize_payload_ids(payload, "tag_ids", generation))
    if len(file_ids) != len(set(file_ids)) or len(tag_ids) != len(set(tag_ids)):
        raise IncompleteTagStoreChange(
            f"generation {generation} repeats ids across parts"
        )
    kind = kinds.pop()
    if kind in {"replace_files", "delete_files"} and not file_ids:
        raise IncompleteTagStoreChange(
            f"generation {generation} lacks file ids"
        )
    if kind == "sync_tags" and not tag_ids:
        raise IncompleteTagStoreChange(
            f"generation {generation} lacks tag ids"
        )
    if kind not in {"replace_files", "delete_files", "sync_tags"}:
        raise IncompleteTagStoreChange(
            f"generation {generation} has unknown kind"
        )
    return {
        "generation": generation,
        "change_id": max(change_ids),
        "kind": kind,
        "file_ids": tuple(file_ids),
        "tag_ids": tuple(tag_ids),
    }


def _upsert_tags(
    aggregate: sqlite3.Connection,
    source_connection: sqlite3.Connection,
    source: str,
    tag_ids,
):
    tag_ids = sorted(set(int(value) for value in tag_ids))
    if not tag_ids:
        return
    found = {}
    for batch in _id_batches(tag_ids):
        rows = source_connection.execute(
            "SELECT id,name,created_time FROM tags WHERE id IN ("
            + _placeholders(batch) + ")",
            batch,
        ).fetchall()
        found.update({int(row[0]): row for row in rows})
    missing = sorted(set(tag_ids) - set(found))
    for batch in _id_batches(missing):
        aggregate.execute(
            "DELETE FROM aggregate_file_tags WHERE store_source=? "
            "AND source_tag_id IN (" + _placeholders(batch) + ")",
            [source, *batch],
        )
        aggregate.execute(
            "DELETE FROM aggregate_tags WHERE store_source=? "
            "AND source_tag_id IN (" + _placeholders(batch) + ")",
            [source, *batch],
        )
    aggregate.executemany(
        "INSERT INTO aggregate_tags"
        "(store_source,source_tag_id,name,created_time) VALUES (?,?,?,?) "
        "ON CONFLICT(store_source,source_tag_id) DO UPDATE SET "
        "name=excluded.name,created_time=excluded.created_time",
        [
            (source, tag_id, row[1], row[2])
            for tag_id, row in sorted(found.items())
        ],
    )


def _replace_files(
    aggregate: sqlite3.Connection,
    source_connection: sqlite3.Connection,
    source: str,
    file_ids,
):
    referenced_tags = set()
    insert_rows = []
    for batch in _id_batches(file_ids):
        aggregate.execute(
            "DELETE FROM aggregate_file_tags WHERE store_source=? "
            "AND file_id IN (" + _placeholders(batch) + ")",
            [source, *batch],
        )
        rows = source_connection.execute(
            "SELECT file_id,tag_id,source,confidence,rank FROM file_tags "
            "WHERE file_id IN (" + _placeholders(batch) + ") "
            "ORDER BY file_id,tag_id,source",
            batch,
        ).fetchall()
        for row in rows:
            referenced_tags.add(int(row[1]))
            insert_rows.append((
                source, int(row[0]), int(row[1]), str(row[2]),
                int(row[3] or 0), None if row[4] is None else int(row[4]),
            ))
    _upsert_tags(aggregate, source_connection, source, referenced_tags)
    aggregate.executemany(
        "INSERT INTO aggregate_file_tags"
        "(store_source,file_id,source_tag_id,row_source,confidence,rank) "
        "VALUES (?,?,?,?,?,?) "
        "ON CONFLICT(store_source,file_id,source_tag_id,row_source) "
        "DO UPDATE SET confidence=excluded.confidence,rank=excluded.rank",
        insert_rows,
    )


def _delete_files(aggregate, source, file_ids):
    for batch in _id_batches(file_ids):
        aggregate.execute(
            "DELETE FROM aggregate_file_tags WHERE store_source=? "
            "AND file_id IN (" + _placeholders(batch) + ")",
            [source, *batch],
        )


def _apply_generation(
    aggregate_path: str,
    source: str,
    source_connection: sqlite3.Connection,
    change,
    *,
    expected_applied_generation: int,
    fault_hook: Callable | None,
    connection_guard=None,
) -> bool:
    aggregate = sqlite3.connect(aggregate_path, timeout=30, isolation_level=None)
    try:
        if connection_guard is not None:
            connection_guard(aggregate, aggregate_path)
        aggregate.execute("PRAGMA foreign_keys=ON")
        aggregate.execute("BEGIN IMMEDIATE")
        state = aggregate.execute(
            "SELECT applied_generation,applied_change_id "
            "FROM aggregate_source_state WHERE store_source=?",
            (source,),
        ).fetchone()
        if state is None:
            raise TagAggregateSyncError(f"aggregate source state missing: {source}")
        applied_generation = int(state[0])
        if applied_generation >= int(change["generation"]):
            aggregate.rollback()
            return False
        if applied_generation != expected_applied_generation:
            raise TagAggregateSyncError(
                f"aggregate generation changed concurrently: {source}"
            )
        kind = change["kind"]
        if kind == "replace_files":
            _replace_files(
                aggregate, source_connection, source, change["file_ids"]
            )
            _upsert_tags(
                aggregate, source_connection, source, change["tag_ids"]
            )
        elif kind == "delete_files":
            _delete_files(aggregate, source, change["file_ids"])
            _upsert_tags(
                aggregate, source_connection, source, change["tag_ids"]
            )
        else:
            _upsert_tags(
                aggregate, source_connection, source, change["tag_ids"]
            )
        updated = aggregate.execute(
            "UPDATE aggregate_source_state SET applied_generation=?,"
            "applied_change_id=? WHERE store_source=? AND applied_generation=?",
            (
                int(change["generation"]), int(change["change_id"]), source,
                expected_applied_generation,
            ),
        )
        if updated.rowcount != 1:
            raise TagAggregateSyncError(
                f"aggregate state update lost race: {source}"
            )
        if fault_hook is not None:
            fault_hook(
                "before_commit", source=source,
                generation=int(change["generation"]),
            )
        aggregate.commit()
        if fault_hook is not None:
            fault_hook(
                "after_commit", source=source,
                generation=int(change["generation"]),
            )
        return True
    except BaseException:
        if aggregate.in_transaction:
            aggregate.rollback()
        raise
    finally:
        aggregate.close()


def _sync_with_runtime(
    runtime: AggregateRuntimeState,
    *,
    source_paths=None,
    connection_guard=None,
    immutable_sources=None,
    fault_hook: Callable | None = None,
) -> int:
    source_paths = _normalized_source_paths(source_paths)
    immutable_sources = _normalized_immutable_sources(immutable_sources)
    applied = 0
    made_progress = True
    while made_progress:
        made_progress = False
        for source in TAG_STORE_SOURCES:
            aggregate = sqlite3.connect(runtime.aggregate_path, timeout=30)
            try:
                if connection_guard is not None:
                    connection_guard(aggregate, runtime.aggregate_path)
                state = aggregate.execute(
                    "SELECT applied_generation,applied_change_id "
                    "FROM aggregate_source_state WHERE store_source=?",
                    (source,),
                ).fetchone()
            finally:
                aggregate.close()
            if state is None:
                raise TagAggregateSyncError(
                    f"aggregate source state missing: {source}"
                )
            applied_generation, applied_change_id = int(state[0]), int(state[1])
            source_connection = _read_only_connection(
                _source_path(source, source_paths),
                connection_guard=connection_guard,
                immutable=source in immutable_sources,
            )
            try:
                row = source_connection.execute(
                    "SELECT generation FROM tag_store_meta WHERE id=1"
                ).fetchone()
                if row is None:
                    raise TagAggregateSyncError(
                        f"source generation missing: {source}"
                    )
                source_generation = int(row[0])
                if source_generation < applied_generation:
                    raise TagAggregateSyncError(
                        f"source generation regressed: {source}"
                    )
                if source_generation == applied_generation:
                    continue
                next_generation = applied_generation + 1
                change = _read_complete_generation(
                    source_connection,
                    source=source,
                    generation=next_generation,
                    applied_change_id=applied_change_id,
                )
                changed = _apply_generation(
                    runtime.aggregate_path,
                    source,
                    source_connection,
                    change,
                    expected_applied_generation=applied_generation,
                    fault_hook=fault_hook,
                    connection_guard=connection_guard,
                )
            finally:
                source_connection.close()
            if changed:
                applied += 1
                made_progress = True
    return applied


def _acquire_aggregate_lease(operation: str, *, lease_root=None):
    if lease_root is None:
        import config
        lease_root = config.DATABASE_DIR
    return ProfileLease(
        lease_root,
        operation,
        lock_name=".tag_aggregate_writer.lock",
        label="tag aggregate synchronizer",
    ).acquire()


def sync_pending_tag_changes(
    *,
    operation: str,
    fault_hook: Callable | None = None,
    runtime: AggregateRuntimeState | None = None,
    source_paths=None,
    lease_root=None,
    connection_guard=None,
    immutable_sources=None,
) -> int:
    explicit = (runtime, source_paths, lease_root, connection_guard)
    if any(value is not None for value in explicit) and not all(
        value is not None for value in explicit
    ):
        raise ValueError(
            "explicit aggregate sync requires runtime, source_paths, "
            "lease_root, and connection_guard"
        )
    if immutable_sources is not None and source_paths is None:
        raise ValueError("immutable_sources require explicit source_paths")
    runtime = runtime or inspect_tag_aggregate_runtime()
    if not runtime.enabled:
        return 0
    if source_paths is None:
        lease = _acquire_aggregate_lease(operation)
        try:
            return _sync_with_runtime(runtime, fault_hook=fault_hook)
        finally:
            lease.release()
    source_paths = _normalized_source_paths(source_paths)
    immutable_sources = _normalized_immutable_sources(immutable_sources)
    lease = _acquire_aggregate_lease(operation, lease_root=lease_root)
    try:
        return _sync_with_runtime(
            runtime,
            source_paths=source_paths,
            connection_guard=connection_guard,
            immutable_sources=immutable_sources,
            fault_hook=fault_hook,
        )
    finally:
        lease.release()


def read_tag_aggregate_source_snapshot(
    source: str,
    runtime: AggregateRuntimeState | None = None,
    *,
    source_paths=None,
    connection_guard=None,
    immutable_sources=None,
) -> dict:
    """Read one source's aggregate lag without changing service cache or state."""
    if source not in TAG_STORE_SOURCES:
        raise ValueError(f"unknown aggregate source: {source}")
    source_paths = _normalized_source_paths(source_paths)
    immutable_sources = _normalized_immutable_sources(immutable_sources)
    runtime = runtime or inspect_tag_aggregate_runtime()
    if not runtime.enabled:
        return {
            "enabled": False,
            "observed_monotonic_seconds": time.monotonic(),
            "applied_generations": {},
            "pending_generations": 0,
            "oldest_pending_age_seconds": 0.0,
            "sources": {},
        }
    aggregate = _read_only_connection(
        runtime.aggregate_path,
        connection_guard=connection_guard,
    )
    try:
        state = aggregate.execute(
            "SELECT applied_generation FROM aggregate_source_state "
            "WHERE store_source=?",
            (source,),
        ).fetchone()
    finally:
        aggregate.close()
    if state is None:
        raise TagAggregateSyncError(f"aggregate source state missing: {source}")
    applied_generation = int(state[0])
    connection = _read_only_connection(
        _source_path(source, source_paths),
        connection_guard=connection_guard,
        immutable=source in immutable_sources,
    )
    try:
        observed_monotonic = time.monotonic()
        row = connection.execute(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        ).fetchone()
        if row is None:
            raise TagAggregateSyncError(f"source generation missing: {source}")
        source_generation = int(row[0])
        if source_generation < applied_generation:
            raise TagAggregateSyncError(f"source generation regressed: {source}")
        pending = source_generation - applied_generation
        oldest_age = 0.0
        if pending:
            age_row = connection.execute(
                "SELECT MAX(0.0,(julianday('now')-"
                "julianday(MIN(created_time)))*86400.0) "
                "FROM tag_store_changes WHERE generation>?",
                (applied_generation,),
            ).fetchone()
            if age_row is None or age_row[0] is None:
                raise TagAggregateSyncError(
                    f"pending change timestamp missing: {source}"
                )
            oldest_age = float(age_row[0])
    finally:
        connection.close()
    source_snapshot = {
        "source_generation": source_generation,
        "applied_generation": applied_generation,
        "pending_generations": pending,
        "oldest_pending_age_seconds": oldest_age,
    }
    return {
        "enabled": True,
        "observed_monotonic_seconds": observed_monotonic,
        "applied_generations": {source: applied_generation},
        "pending_generations": pending,
        "oldest_pending_age_seconds": oldest_age,
        "sources": {source: source_snapshot},
    }


def read_tag_aggregate_sync_snapshot(
    runtime: AggregateRuntimeState | None = None,
    *,
    source_paths=None,
    connection_guard=None,
    immutable_sources=None,
) -> dict:
    """Read aggregate lag without acquiring a writer lease or changing state."""
    source_paths = _normalized_source_paths(source_paths)
    immutable_sources = _normalized_immutable_sources(immutable_sources)
    runtime = runtime or inspect_tag_aggregate_runtime()
    if not runtime.enabled:
        return {
            "enabled": False,
            "observed_monotonic_seconds": time.monotonic(),
            "applied_generations": {},
            "pending_generations": 0,
            "oldest_pending_age_seconds": 0.0,
            "sources": {},
        }
    aggregate = _read_only_connection(
        runtime.aggregate_path,
        connection_guard=connection_guard,
    )
    try:
        applied = {
            str(row[0]): int(row[1])
            for row in aggregate.execute(
                "SELECT store_source,applied_generation "
                "FROM aggregate_source_state"
            ).fetchall()
        }
    finally:
        aggregate.close()
    if set(applied) != set(TAG_STORE_SOURCES):
        raise TagAggregateSyncError("aggregate source state set is incomplete")

    sources = {}
    for source in TAG_STORE_SOURCES:
        connection = _read_only_connection(
            _source_path(source, source_paths),
            connection_guard=connection_guard,
            immutable=source in immutable_sources,
        )
        try:
            row = connection.execute(
                "SELECT generation FROM tag_store_meta WHERE id=1"
            ).fetchone()
            if row is None:
                raise TagAggregateSyncError(
                    f"source generation missing: {source}"
                )
            source_generation = int(row[0])
            applied_generation = int(applied[source])
            if source_generation < applied_generation:
                raise TagAggregateSyncError(
                    f"source generation regressed: {source}"
                )
            pending = source_generation - applied_generation
            oldest_age = 0.0
            if pending:
                age_row = connection.execute(
                    "SELECT MAX(0.0,(julianday('now')-"
                    "julianday(MIN(created_time)))*86400.0) "
                    "FROM tag_store_changes WHERE generation>?",
                    (applied_generation,),
                ).fetchone()
                if age_row is None or age_row[0] is None:
                    raise TagAggregateSyncError(
                        f"pending change timestamp missing: {source}"
                    )
                oldest_age = float(age_row[0])
        finally:
            connection.close()
        sources[source] = {
            "source_generation": source_generation,
            "applied_generation": applied_generation,
            "pending_generations": pending,
            "oldest_pending_age_seconds": oldest_age,
        }

    return {
        "enabled": True,
        "observed_monotonic_seconds": time.monotonic(),
        "applied_generations": {
            source: value["applied_generation"]
            for source, value in sources.items()
        },
        "pending_generations": sum(
            value["pending_generations"] for value in sources.values()
        ),
        "oldest_pending_age_seconds": max(
            (value["oldest_pending_age_seconds"] for value in sources.values()),
            default=0.0,
        ),
        "sources": sources,
    }


class TagAggregateSyncService:
    """One unattended synchronizer; any semantic failure stops the loop."""

    def __init__(
        self,
        operation: str,
        poll_seconds: float = 0.25,
        *,
        runtime: AggregateRuntimeState | None = None,
        source_paths=None,
        lease_root=None,
        connection_guard=None,
        immutable_sources=None,
    ):
        explicit = (runtime, source_paths, lease_root, connection_guard)
        if any(value is not None for value in explicit) and not all(
            value is not None for value in explicit
        ):
            raise ValueError(
                "explicit aggregate service requires runtime, source_paths, "
                "lease_root, and connection_guard"
            )
        if immutable_sources is not None and source_paths is None:
            raise ValueError("immutable_sources require explicit source_paths")
        self.operation = str(operation)
        self.poll_seconds = float(poll_seconds)
        self.fatal_error: dict | None = None
        self.external_owner = False
        self._configured_runtime = runtime
        self._explicit_dependencies = runtime is not None
        self._runtime: AggregateRuntimeState | None = None
        self._source_paths = _normalized_source_paths(source_paths)
        self._lease_root = lease_root
        self._connection_guard = connection_guard
        self._immutable_sources = _normalized_immutable_sources(
            immutable_sources
        )
        self._lease = None
        self._stop = threading.Event()
        self._thread = None
        self._snapshot_lock = threading.Lock()
        self._last_snapshot: dict | None = None

    def _refresh_snapshot(self):
        if self._explicit_dependencies:
            snapshot = read_tag_aggregate_sync_snapshot(
                self._runtime,
                source_paths=self._source_paths,
                connection_guard=self._connection_guard,
                immutable_sources=self._immutable_sources,
            )
        else:
            snapshot = read_tag_aggregate_sync_snapshot(self._runtime)
        with self._snapshot_lock:
            self._last_snapshot = copy.deepcopy(snapshot)
        return snapshot

    def start(self):
        self._runtime = self._configured_runtime or inspect_tag_aggregate_runtime()
        if not self._runtime.enabled:
            return self
        self._refresh_snapshot()
        try:
            if self._explicit_dependencies:
                self._lease = _acquire_aggregate_lease(
                    self.operation,
                    lease_root=self._lease_root,
                )
            else:
                self._lease = _acquire_aggregate_lease(self.operation)
        except ProfileLeaseBusy:
            self.external_owner = True
            return self
        self._thread = threading.Thread(
            target=self._run,
            name="tag-aggregate-sync",
            daemon=True,
        )
        self._thread.start()
        return self

    @property
    def enabled(self):
        return bool(self._runtime and self._runtime.enabled)

    @property
    def owns_lease(self):
        return self._lease is not None

    def snapshot(self, *, fresh: bool = False):
        if fresh:
            return self._refresh_snapshot()
        with self._snapshot_lock:
            cached = copy.deepcopy(self._last_snapshot)
        if cached is not None:
            return cached
        raise RuntimeError(
            "tag aggregate snapshot cache is unavailable; "
            "start the service or use snapshot(fresh=True)"
        )

    def source_snapshot(self, source: str):
        if self._explicit_dependencies:
            return read_tag_aggregate_source_snapshot(
                source,
                self._runtime,
                source_paths=self._source_paths,
                connection_guard=self._connection_guard,
                immutable_sources=self._immutable_sources,
            )
        return read_tag_aggregate_source_snapshot(source, self._runtime)

    def _run(self):
        try:
            while not self._stop.is_set():
                if self._explicit_dependencies:
                    _sync_with_runtime(
                        self._runtime,
                        source_paths=self._source_paths,
                        connection_guard=self._connection_guard,
                        immutable_sources=self._immutable_sources,
                    )
                else:
                    _sync_with_runtime(self._runtime)
                self._stop.wait(self.poll_seconds)
        except BaseException as exc:
            self._record_fatal(exc)

    def _record_fatal(self, exc):
        if self.fatal_error is None:
            self.fatal_error = {
                "event": "needs_judgment",
                "reason": "tag_aggregate_sync_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            logger.error(
                "TAG_AGGREGATE_SYNC=%s",
                json.dumps(self.fatal_error, sort_keys=True),
            )
        self._stop.set()

    def stop(self, timeout: float = 30.0, *, drain: bool = True):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                raise RuntimeError("tag aggregate synchronizer did not stop")
            self._thread = None
        if (
            drain
            and self._lease is not None
            and self._runtime is not None
            and self.fatal_error is None
        ):
            try:
                if self._explicit_dependencies:
                    _sync_with_runtime(
                        self._runtime,
                        source_paths=self._source_paths,
                        connection_guard=self._connection_guard,
                        immutable_sources=self._immutable_sources,
                    )
                else:
                    _sync_with_runtime(self._runtime)
                self._refresh_snapshot()
            except BaseException as exc:
                self._record_fatal(exc)
        if self._lease is not None:
            self._lease.release()
            self._lease = None
        return self.fatal_error


def start_tag_aggregate_sync_if_enabled(operation: str):
    service = TagAggregateSyncService(operation).start()
    return service if service.enabled else None
