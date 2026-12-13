# PURPOSE: Coordinate thumbnail persistence checkpoints across the independent stores.
# WHEN: Called by reconcile, initializer, update, converge, and read-once thumbnail paths.
# MAINTAIN: Keep the order BLOB -> files metadata -> failures -> signatures -> progress.
# DO NOT: Change scanner behavior, database schema, source files, or delete any artifact.
"""Bounded, resumable thumbnail persistence helpers.

The thumbnail BLOB store, ``files`` database, and signature store are separate
SQLite databases, so this module deliberately does not pretend to provide a
cross-database transaction.  Instead it makes the inconsistency window one
bounded checkpoint and only publishes progress after all three persistence
steps have completed.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from sqlalchemy import text

logger = logging.getLogger(__name__)

DEFAULT_THUMBNAIL_BATCH_SIZE = 100
MAX_THUMBNAIL_BATCH_SIZE = 10000

# Keep this predicate in one place so reconcile and the web update path cannot
# silently drift apart.  Signature-only stale work is planned by converge; this
# predicate is for conservative metadata/BLOB repair.
THUMBNAIL_CANDIDATE_WHERE = """
    has_thumbnail = 0
    OR has_thumbnail IS NULL
    OR thumbnail_path IS NULL
    OR thumbnail_path = ''
    OR width IS NULL OR width <= 0
    OR height IS NULL OR height <= 0
    OR resolution IS NULL OR resolution <= 0
"""


class ThumbnailPersistenceError(RuntimeError):
    """A checkpoint could not be closed in the required order."""

    def __init__(self, stage: str, message: str, *, cause: BaseException | None = None):
        self.stage = str(stage)
        self.cause = cause
        super().__init__(f"thumbnail {self.stage} persistence failed: {message}")


def thumbnail_batch_size(value: Any = None) -> int:
    """Return the one supported persistence checkpoint size.

    ``None`` reads ``AISMART_THUMB_SIG_CHUNK``.  Invalid values fall back to
    100; valid values are clamped to 1..10000.  The environment variable is a
    compatibility tuning knob, not a second persistence implementation.
    """

    raw = value
    if raw is None:
        raw = os.environ.get("AISMART_THUMB_SIG_CHUNK")
    if raw is None or str(raw).strip() == "":
        return DEFAULT_THUMBNAIL_BATCH_SIZE
    try:
        parsed = int(str(raw).strip())
    except (TypeError, ValueError):
        return DEFAULT_THUMBNAIL_BATCH_SIZE
    return max(1, min(MAX_THUMBNAIL_BATCH_SIZE, parsed))


def _get(row: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return getattr(row, key, default)


def _row_id(row: Mapping[str, Any] | Any) -> int | None:
    value = _get(row, "file_id", None)
    if value is None:
        value = _get(row, "id", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _row_dict(row: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(row, Mapping):
        return dict(row)
    mapping = getattr(row, "_mapping", None)
    if mapping is not None:
        return dict(mapping)
    return {
        key: getattr(row, key)
        for key in (
            "id", "file_id", "absolute_path", "relative_path", "extension",
            "file_type", "size", "modified_time", "has_thumbnail", "thumbnail_path",
        )
        if hasattr(row, key)
    }


def _source_path(row: Mapping[str, Any]) -> str:
    path = row.get("absolute_path") or ""
    if path:
        return str(path)
    relative = row.get("relative_path") or ""
    if not relative:
        return ""
    from services.security import source_relative_path

    return source_relative_path(str(relative))


def default_thumbnail_task(row: Mapping[str, Any], *, overwrite: bool | None = None) -> dict[str, Any]:
    """Build the common generator task for one authoritative files row."""

    row_id = _row_id(row)
    if row_id is None:
        raise ThumbnailPersistenceError("planning", "thumbnail row has no stable file_id")
    if overwrite is None:
        # A physical BLOB behind an unmarked row is deliberately not adopted.
        # ``generate_thumbnail`` will therefore regenerate it.  A marked row
        # takes the metadata-only path only when its marker/path is complete;
        # an incomplete marker is regenerated even if stale bytes remain.
        healthy_marker = bool(row.get("has_thumbnail")) and bool(row.get("thumbnail_path"))
        overwrite = not healthy_marker
    return {
        "file_id": row_id,
        "absolute_path": _source_path(row),
        "relative_path": row.get("relative_path") or "",
        "extension": row.get("extension") or "",
        "file_type": row.get("file_type") or "",
        "overwrite": bool(overwrite),
        "require_dimensions": True,
    }


def _normalise_result(raw: Any, rows_by_id: dict[int, dict[str, Any]],
                      rows_by_rel: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        result = dict(raw)
    else:
        result = {"success": bool(raw)}
    row = None
    result_id = _row_id(result)
    if result_id is not None:
        row = rows_by_id.get(result_id)
    if row is None:
        relative = result.get("relative_path")
        if relative:
            row = rows_by_rel.get(str(relative))
    if row is None:
        return None
    row_id = _row_id(row)
    result.setdefault("file_id", row_id)
    result.setdefault("id", row_id)
    result.setdefault("relative_path", row.get("relative_path") or "")
    result.setdefault("extension", row.get("extension") or "")
    result.setdefault("file_type", row.get("file_type") or "")
    result["success"] = bool(result.get("success"))
    result.setdefault("orig_width", 0)
    result.setdefault("orig_height", 0)
    return result


def _missing_result(row: Mapping[str, Any], code: str = "source_missing") -> dict[str, Any]:
    row_id = _row_id(row)
    return {
        "file_id": row_id,
        "id": row_id,
        "relative_path": row.get("relative_path") or "",
        "extension": row.get("extension") or "",
        "file_type": row.get("file_type") or "",
        "success": False,
        "orig_width": 0,
        "orig_height": 0,
        "error_code": code,
        "diagnostic": {},
        "metadata_error": "",
    }


def _target_key(result: Mapping[str, Any]) -> tuple[str, int | str]:
    row_id = _row_id(result)
    if row_id is not None:
        return "id", row_id
    relative = result.get("relative_path")
    if relative:
        return "relative_path", str(relative)
    raise ThumbnailPersistenceError("metadata", "thumbnail result has no file_id or relative_path")


def update_thumbnail_metadata(results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Commit thumbnail marker/dimensions and verify every target row exists.

    The function intentionally uses the existing ``files`` schema and one
    transaction.  It accepts the old relative-path-only result shape for
    compatibility, while all new batch paths provide ``file_id``.
    """

    rows = [dict(result) for result in (results or [])]
    if not rows:
        return {"success_count": 0, "dimensions_count": 0, "updated_rows": 0}

    from models.database import get_engine
    from services.thumb_store import make_thumbnail_key

    success_by_target: dict[tuple[str, int | str], dict[str, Any]] = {}
    dims_by_target: dict[tuple[str, int | str], dict[str, Any]] = {}
    for result in rows:
        target = _target_key(result)
        if result.get("success"):
            success_by_target[target] = result
        try:
            width = int(result.get("orig_width") or 0)
            height = int(result.get("orig_height") or 0)
        except (TypeError, ValueError):
            width, height = 0, 0
        if width > 0 and height > 0:
            result = dict(result)
            result["_width"] = width
            result["_height"] = height
            dims_by_target[target] = result

    engine = get_engine()
    updated_targets = set(success_by_target) | set(dims_by_target)
    with engine.connect() as conn:
        try:
            # New code always uses ids, so these executemany calls remain
            # bounded by the 100-row coordinator checkpoint.
            id_success = [
                {"file_id": int(key[1]), "thumb_key": make_thumbnail_key(result["relative_path"])}
                for key, result in success_by_target.items() if key[0] == "id"
            ]
            rel_success = [
                {"relative_path": str(key[1]), "thumb_key": make_thumbnail_key(result["relative_path"])}
                for key, result in success_by_target.items() if key[0] == "relative_path"
            ]
            id_dims = [
                {"file_id": int(key[1]), "width": result["_width"], "height": result["_height"],
                 "resolution": result["_width"] * result["_height"]}
                for key, result in dims_by_target.items() if key[0] == "id"
            ]
            rel_dims = [
                {"relative_path": str(key[1]), "width": result["_width"], "height": result["_height"],
                 "resolution": result["_width"] * result["_height"]}
                for key, result in dims_by_target.items() if key[0] == "relative_path"
            ]

            statements = (
                (
                    "UPDATE files SET thumbnail_path = :thumb_key, has_thumbnail = 1 "
                    "WHERE id = :file_id",
                    id_success,
                ),
                (
                    "UPDATE files SET thumbnail_path = :thumb_key, has_thumbnail = 1 "
                    "WHERE relative_path = :relative_path",
                    rel_success,
                ),
                (
                    "UPDATE files SET width = :width, height = :height, resolution = :resolution "
                    "WHERE id = :file_id",
                    id_dims,
                ),
                (
                    "UPDATE files SET width = :width, height = :height, resolution = :resolution "
                    "WHERE relative_path = :relative_path",
                    rel_dims,
                ),
            )
            for sql, params in statements:
                if not params:
                    continue
                outcome = conn.execute(text(sql), params)
                rowcount = getattr(outcome, "rowcount", -1)
                if rowcount >= 0 and rowcount != len(params):
                    raise ThumbnailPersistenceError(
                        "metadata",
                        f"files rowcount {rowcount} != expected {len(params)}",
                    )

            # SQLite rowcount can be driver-dependent.  Verify the authoritative
            # rows inside the same transaction before committing, chunking IN
            # queries below SQLite's bound-variable limit.
            id_values = sorted(int(value) for kind, value in updated_targets if kind == "id")
            relative_values = sorted(str(value) for kind, value in updated_targets
                                     if kind == "relative_path")
            for column, values in (("id", id_values), ("relative_path", relative_values)):
                if not values:
                    continue
                found = set()
                for start in range(0, len(values), 900):
                    chunk = values[start:start + 900]
                    placeholders = ",".join(f":v{index}" for index in range(len(chunk)))
                    found.update(
                        row[0] for row in conn.execute(
                            text(f"SELECT {column} FROM files WHERE {column} IN ({placeholders})"),
                            {f"v{index}": value for index, value in enumerate(chunk)},
                        ).fetchall()
                    )
                expected = set(values)
                if found != expected:
                    missing = sorted(expected - found)
                    raise ThumbnailPersistenceError(
                        "metadata", f"files rows missing for {column}: {missing[:5]}"
                    )
            conn.commit()
        except ThumbnailPersistenceError:
            conn.rollback()
            raise
        except Exception as exc:
            conn.rollback()
            raise ThumbnailPersistenceError("metadata", str(exc), cause=exc) from exc

    return {
        "success_count": len(success_by_target),
        "dimensions_count": len(dims_by_target),
        "updated_rows": len(updated_targets),
    }


def _default_signature() -> str:
    from services.signatures import thumbnail_signature

    return thumbnail_signature()


def persist_thumbnail_batch(
    rows: Iterable[Mapping[str, Any]],
    results: Iterable[Mapping[str, Any]],
    signature: str | None = None,
    *,
    metadata_writer: Callable[[list[dict[str, Any]]], Any] | None = None,
    failure_writer: Callable[[list[dict[str, Any]]], Any] | None = None,
    signature_writer: Callable[[list[tuple[int, str, str]]], Any] | None = None,
) -> dict[str, int]:
    """Close one bounded checkpoint in the required persistence order."""

    source_rows = [_row_dict(row) for row in (rows or [])]
    rows_by_id = {row_id: row for row in source_rows if (row_id := _row_id(row)) is not None}
    rows_by_rel = {
        str(row.get("relative_path")): row
        for row in source_rows if row.get("relative_path")
    }
    normalised: list[dict[str, Any]] = []
    seen = set()
    for raw in results or []:
        result = _normalise_result(raw, rows_by_id, rows_by_rel)
        if result is None:
            continue
        target = _target_key(result)
        if target in seen:
            continue
        seen.add(target)
        normalised.append(result)

    if not normalised:
        return {"success_count": 0, "dimensions_count": 0, "failed_count": 0, "unresolved_count": 0}

    current_signature = signature or _default_signature()
    if metadata_writer is None:
        # Resolve through the long-standing initializer wrapper so existing
        # embedders/tests can replace the metadata writer without bypassing the
        # shared ordering.  The wrapper delegates back to this module in normal
        # production code.
        from services.initializer import _update_thumbnail_paths

        metadata_writer = _update_thumbnail_paths
    try:
        metadata_stats = metadata_writer(normalised) or {}
        if not isinstance(metadata_stats, Mapping):
            metadata_stats = {}
    except ThumbnailPersistenceError:
        raise
    except Exception as exc:
        raise ThumbnailPersistenceError("metadata", str(exc), cause=exc) from exc

    # Failure construction intentionally lives with the existing diagnostic
    # classifier so path-free evidence and retry policy remain unchanged.
    from services import thumbnail

    try:
        failures = thumbnail._build_thumbnail_failure_rows(
            source_rows, normalised, current_signature=current_signature,
        )
    except AttributeError:
        # This fallback is only for an older import in an external embedding;
        # the repository implementation always provides the helper.
        failures = []
    if failures:
        if failure_writer is None:
            from services import signature_store

            failure_writer = signature_store.record_failures_batch
        try:
            failure_writer(failures)
        except Exception as exc:
            raise ThumbnailPersistenceError("failure", str(exc), cause=exc) from exc

    signature_rows = []
    for result in normalised:
        row_id = _row_id(result)
        # A result with a metadata error is not a closed current artifact even
        # when a pre-existing BLOB was readable; leave it eligible for repair.
        if result.get("success") and not result.get("metadata_error") and row_id is not None:
            signature_rows.append((int(row_id), "thumbnail", current_signature))
    if signature_rows:
        if signature_writer is None:
            from services import signature_store

            signature_writer = signature_store.record_signatures_batch
        try:
            signature_writer(signature_rows)
        except Exception as exc:
            raise ThumbnailPersistenceError("signature", str(exc), cause=exc) from exc

    success_count = sum(1 for result in normalised if result.get("success") and not result.get("metadata_error"))
    dimensions_count = sum(
        1 for result in normalised
        if int(result.get("orig_width") or 0) > 0 and int(result.get("orig_height") or 0) > 0
    )
    failed_count = len(normalised) - success_count
    unresolved_count = sum(
        1 for result in normalised
        if result.get("metadata_error")
        or int(result.get("orig_width") or 0) <= 0
        or int(result.get("orig_height") or 0) <= 0
    )
    return {
        "success_count": success_count,
        "dimensions_count": dimensions_count,
        "failed_count": failed_count,
        "unresolved_count": unresolved_count,
        "failure_records": len(failures),
        "signature_records": len(signature_rows),
        "metadata_rows": int(metadata_stats.get("updated_rows", 0) or 0),
    }


def _invoke_progress(callback: Callable[..., Any] | None, done: int, total: int, success: int) -> None:
    if callback is not None:
        callback(int(done), int(total), int(success))


def _batch_event(batch_index: int, rows: list[dict[str, Any]], result_stats: dict[str, Any],
                 *, processed_total: int, success_total: int, dimensions_total: int,
                 failed_total: int, unresolved_total: int = 0, total: int = 0,
                 last_id: int, elapsed: float, committed: bool,
                 phase: str = "completed",
                 error: str = "") -> dict[str, Any]:
    ids = [value for value in (_row_id(row) for row in rows) if value is not None]
    ids = sorted(set(ids))
    return {
        "batch_index": int(batch_index),
        "batch_first_id": min(ids) if ids else None,
        "batch_last_id": max(ids) if ids else None,
        "batch_ids": ids,
        "batch_total": len(rows),
        "batch_processed": int(result_stats.get("processed", 0)),
        "batch_success": int(result_stats.get("success_count", 0)),
        "batch_dimensions": int(result_stats.get("dimensions_count", 0)),
        "batch_failed": int(result_stats.get("failed_count", 0)),
        "batch_unresolved": int(result_stats.get("unresolved_count", 0)),
        "total": int(total or result_stats.get("total", 0)),
        "processed_total": int(processed_total),
        "success_total": int(success_total),
        "dimensions_total": int(dimensions_total),
        "failed_total": int(failed_total),
        "unresolved_total": int(unresolved_total or result_stats.get("unresolved_total", 0)),
        "last_committed_id": int(last_id),
        "elapsed_seconds": round(float(elapsed), 6),
        "committed": bool(committed),
        "phase": str(phase),
        "error": str(error or ""),
    }


def run_thumbnail_batches(
    fetch_batch: Callable[[int, int], Iterable[Mapping[str, Any]]],
    *,
    signature: str | None = None,
    total: int | None = None,
    batch_size: int | None = None,
    make_tasks: Callable[[list[dict[str, Any]]], Iterable[Mapping[str, Any]]] | None = None,
    generate_batch: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    overwrite: bool = False,
    should_cancel: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int, int], Any] | None = None,
    batch_callback: Callable[[dict[str, Any]], Any] | None = None,
    batch_started_callback: Callable[[dict[str, Any]], Any] | None = None,
    metadata_writer: Callable[[list[dict[str, Any]]], Any] | None = None,
    failure_writer: Callable[[list[dict[str, Any]]], Any] | None = None,
    signature_writer: Callable[[list[tuple[int, str, str]]], Any] | None = None,
    start_id: int = 0,
    replay_rows: Iterable[Mapping[str, Any]] | None = None,
    replay_last_id: int | None = None,
) -> dict[str, Any]:
    """Run bounded thumbnail work using an id cursor, never OFFSET."""

    limit = thumbnail_batch_size(batch_size)
    if total is None:
        total = 0
    total = max(0, int(total))
    if generate_batch is None:
        from services.thumbnail import generate_thumbnails_batch

        generate_batch = generate_thumbnails_batch
    if make_tasks is None:
        make_tasks = lambda batch: [default_thumbnail_task(row, overwrite=overwrite if overwrite else None)
                                    for row in batch]

    processed = success = dimensions = failed = unresolved = 0
    pending_replay = [_row_dict(row) for row in (replay_rows or [])]
    if pending_replay:
        replay_ids = [_row_id(row) for row in pending_replay]
        if any(value is None for value in replay_ids):
            return {
                "status": "failed", "total": total, "processed": 0,
                "success": 0, "dimensions": 0, "failed": 0, "unresolved": 0,
                "cancelled": False, "last_committed_id": int(start_id or 0),
                "batches": 0, "batch_size": limit,
                "error_summary": [{"stage": "replay", "error": "replay row has no file_id"}],
            }
        pending_replay.sort(key=lambda row: _row_id(row) or 0)
    last_id = int(replay_last_id if pending_replay and replay_last_id is not None else start_id or 0)
    batch_index = 0
    started_at = time.monotonic()
    status = "ok"
    error_summary: list[dict[str, Any]] = []
    interrupted = False

    while True:
        if should_cancel is not None and should_cancel():
            interrupted = True
            status = "interrupted"
            break
        replaying = bool(pending_replay)
        if replaying:
            rows = pending_replay
            pending_replay = []
            if any((_row_id(row) or 0) <= last_id for row in rows):
                status = "failed"
                error_summary.append({
                    "stage": "replay",
                    "error": "replay row is not after the recorded last_committed_id",
                })
                break
        else:
            try:
                fetched = list(fetch_batch(last_id, limit) or [])
            except Exception as exc:
                status = "failed"
                error_summary.append({"stage": "planning", "error": str(exc)})
                break
            rows = [_row_dict(row) for row in fetched]
            rows = [row for row in rows if (row_id := _row_id(row)) is not None and row_id > last_id]
            rows.sort(key=lambda row: _row_id(row) or 0)
            if len(rows) > limit:
                rows = rows[:limit]
        if not rows:
            break

        batch_index += 1
        batch_started = time.monotonic()
        if batch_started_callback is not None:
            started_event = _batch_event(
                batch_index, rows, {"processed": 0}, processed_total=processed,
                success_total=success, dimensions_total=dimensions, failed_total=failed,
                unresolved_total=unresolved, total=total, last_id=last_id,
                elapsed=0.0, committed=False, phase="started",
            )
            try:
                batch_started_callback(started_event)
            except Exception as exc:
                status = "failed"
                error_summary.append({
                    "stage": "checkpoint", "batch": batch_index, "error": str(exc),
                })
                break
        rows_by_id = {row_id: row for row in rows if (row_id := _row_id(row)) is not None}
        rows_by_rel = {
            str(row.get("relative_path")): row
            for row in rows if row.get("relative_path")
        }
        try:
            raw_tasks = [dict(task) for task in (make_tasks(rows) or [])]
        except Exception as exc:
            status = "failed"
            error_summary.append({"stage": "planning", "batch": batch_index, "error": str(exc)})
            break

        tasks: list[dict[str, Any]] = []
        ready_results: list[dict[str, Any]] = []
        task_ids = set()
        for task in raw_tasks:
            task_id = _row_id(task)
            if task_id is None and task.get("relative_path"):
                row = rows_by_rel.get(str(task["relative_path"]))
                task_id = _row_id(row) if row else None
            if task_id is None:
                continue
            row = rows_by_id.get(task_id)
            if row is None:
                continue
            task["file_id"] = task_id
            task.setdefault("relative_path", row.get("relative_path") or "")
            task.setdefault("extension", row.get("extension") or "")
            task.setdefault("file_type", row.get("file_type") or "")
            task.setdefault("absolute_path", _source_path(row))
            task.setdefault("require_dimensions", True)
            task_ids.add(task_id)
            path = task.get("absolute_path") or ""
            if not path or not os.path.isfile(path):
                ready_results.append(_missing_result(row))
            else:
                tasks.append(task)

        # A task factory must account for every id in the fetched checkpoint.
        # Convert an accidental omission into an explicit retryable failure so
        # the cursor can still advance without silently skipping that file.
        for row in rows:
            row_id = _row_id(row)
            if row_id not in task_ids:
                ready_results.append(_missing_result(row, "thumbnail_task_not_created"))
                task_ids.add(row_id)
        # Keep the historical near-sequential source I/O within each bounded
        # checkpoint; the checkpoint boundaries themselves remain id-keyset.
        tasks.sort(key=lambda task: str(task.get("absolute_path") or ""))

        generated: list[Any] = []
        generation_cancelled = False
        try:
            if tasks:
                generated = list(generate_batch(
                    tasks,
                    overwrite=overwrite,
                    should_cancel=should_cancel,
                ) or [])
                generation_cancelled = bool(should_cancel and should_cancel())
        except Exception as exc:
            from services.thumbnail import ThumbnailWorkerAccessDenied
            from services.remote_compute import RemoteComputeUnavailable

            status = "failed"
            detail = {"stage": "generation", "batch": batch_index, "error": str(exc)}
            if isinstance(exc, ThumbnailWorkerAccessDenied):
                detail["error_code"] = "thumbnail_worker_access_denied"
            elif isinstance(exc, RemoteComputeUnavailable):
                detail["error_code"] = "remote_compute_unavailable"
            error_summary.append(detail)
            logger.exception("thumbnail generation failed in batch %s", batch_index)
            event = _batch_event(
                batch_index, rows, {"processed": 0}, processed_total=processed,
                success_total=success, dimensions_total=dimensions, failed_total=failed,
                unresolved_total=unresolved, total=total,
                last_id=last_id, elapsed=time.monotonic() - batch_started,
                committed=False, phase="failed", error=str(exc),
            )
            if batch_callback:
                batch_callback(event)
            break

        normalised = list(ready_results)
        seen_ids = {_row_id(result) for result in normalised if _row_id(result) is not None}
        for raw in generated:
            result = _normalise_result(raw, rows_by_id, rows_by_rel)
            if result is None:
                continue
            result_id = _row_id(result)
            if result_id in seen_ids:
                continue
            seen_ids.add(result_id)
            normalised.append(result)

        # A non-cancelled generator must return one result per dispatched task;
        # turn a silent omission into an explicit retryable failure rather than
        # accidentally advancing the cursor over it.
        if not generation_cancelled:
            for task in tasks:
                task_id = _row_id(task)
                if task_id not in seen_ids:
                    row = rows_by_id.get(task_id)
                    if row is not None:
                        normalised.append(_missing_result(row, "thumbnail_worker_missing_result"))
                        seen_ids.add(task_id)

        full_batch = len(seen_ids) == len(rows)
        persistence_stats: dict[str, Any] = {"processed": len(normalised)}
        try:
            if normalised:
                persistence_stats.update(persist_thumbnail_batch(
                    rows, normalised, signature,
                    metadata_writer=metadata_writer,
                    failure_writer=failure_writer,
                    signature_writer=signature_writer,
                ))
        except ThumbnailPersistenceError as exc:
            status = "failed"
            error_summary.append({
                "stage": exc.stage, "batch": batch_index, "error": str(exc),
            })
            event = _batch_event(
                batch_index, rows, persistence_stats, processed_total=processed,
                success_total=success, dimensions_total=dimensions, failed_total=failed,
                unresolved_total=unresolved, total=total,
                last_id=last_id, elapsed=time.monotonic() - batch_started,
                committed=False, phase="failed", error=str(exc),
            )
            if batch_callback:
                batch_callback(event)
            break

        batch_processed = len(normalised)
        batch_success = int(persistence_stats.get("success_count", 0) or 0)
        batch_dimensions = int(persistence_stats.get("dimensions_count", 0) or 0)
        batch_failed = int(persistence_stats.get("failed_count", 0) or 0)
        batch_unresolved = int(persistence_stats.get("unresolved_count", 0) or 0)
        processed += batch_processed
        success += batch_success
        dimensions += batch_dimensions
        failed += batch_failed
        unresolved += batch_unresolved

        if full_batch and not generation_cancelled:
            proposed_last_id = max(_row_id(row) or last_id for row in rows)
            event = _batch_event(
                batch_index, rows, {**persistence_stats, "processed": batch_processed},
                processed_total=processed, success_total=success,
                dimensions_total=dimensions, failed_total=failed,
                unresolved_total=unresolved, total=total, last_id=proposed_last_id,
                elapsed=time.monotonic() - batch_started, committed=True,
            )
            try:
                if batch_callback:
                    batch_callback(event)
            except Exception as exc:
                status = "failed"
                error_summary.append({
                    "stage": "checkpoint", "batch": batch_index, "error": str(exc),
                })
                break
            last_id = proposed_last_id
            try:
                _invoke_progress(progress_callback, processed, total, success)
            except Exception as exc:
                status = "failed"
                error_summary.append({
                    "stage": "progress", "batch": batch_index, "error": str(exc),
                })
                break
            if batch_failed:
                status = "partial"
            if should_cancel is not None and should_cancel():
                interrupted = True
                status = "interrupted"
                break
            continue

        # Results already completed before cancellation are durable, but the
        # cursor deliberately does not move because some lower id may be absent.
        interrupted = True
        status = "interrupted"
        event = _batch_event(
            batch_index, rows, {**persistence_stats, "processed": batch_processed},
            processed_total=processed, success_total=success,
            dimensions_total=dimensions, failed_total=failed,
            unresolved_total=unresolved, total=total, last_id=last_id,
            elapsed=time.monotonic() - batch_started, committed=False, phase="interrupted",
            error="cancelled before the complete checkpoint was returned",
        )
        if batch_callback:
            batch_callback(event)
        break

    if status == "ok" and failed:
        status = "partial"
    if interrupted:
        status = "interrupted"
    return {
        "status": status,
        "total": total,
        "processed": processed,
        "success": success,
        "dimensions": dimensions,
        "failed": failed,
        "unresolved": unresolved,
        "cancelled": interrupted,
        "last_committed_id": last_id,
        "batches": batch_index,
        "batch_size": limit,
        "error_summary": error_summary,
        "elapsed_seconds": round(time.monotonic() - started_at, 6),
    }


def run_thumbnail_records(records: Iterable[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
    """Run a fixed candidate list with an id cursor (no positional OFFSET)."""

    ordered = [_row_dict(row) for row in (records or [])]
    invalid = [row for row in ordered if _row_id(row) is None]
    if invalid:
        return {
            "status": "failed", "total": len(ordered), "processed": 0,
            "success": 0, "dimensions": 0, "failed": 0, "unresolved": 0,
            "cancelled": False, "last_committed_id": 0, "batches": 0,
            "batch_size": thumbnail_batch_size(kwargs.get("batch_size")),
            "error_summary": [{"stage": "planning", "error": "thumbnail row has no file_id"}],
        }
    ordered.sort(key=lambda row: _row_id(row) or 0)
    total = kwargs.pop("total", len(ordered))

    def fetch(after_id: int, limit: int) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        for row in ordered:
            row_id = _row_id(row)
            if row_id is None or row_id <= after_id:
                continue
            selected.append(row)
            if len(selected) >= limit:
                break
        return selected

    return run_thumbnail_batches(fetch, total=total, **kwargs)


def fetch_thumbnail_rows_after_id(after_id: int, limit: int, *, where_sql: str = THUMBNAIL_CANDIDATE_WHERE,
                                  engine=None) -> list[dict[str, Any]]:
    """Fetch one candidate batch using the authoritative id keyset."""

    if engine is None:
        from models.database import get_engine

        engine = get_engine()
    query = text(f"""
        SELECT id, absolute_path, relative_path, extension, file_type,
               size, modified_time, has_thumbnail, thumbnail_path,
               width, height, resolution
        FROM files
        WHERE id > :after_id AND ({where_sql})
        ORDER BY id
        LIMIT :limit
    """)
    with engine.connect() as conn:
        return [dict(row._mapping) for row in conn.execute(
            query, {"after_id": int(after_id), "limit": int(limit)}
        ).fetchall()]


def fetch_thumbnail_rows_by_ids(file_ids: Iterable[int], *, engine=None) -> list[dict[str, Any]]:
    """Read exactly the IDs in an uncommitted receipt, ignoring candidate state."""

    ordered_ids: list[int] = []
    seen: set[int] = set()
    for value in file_ids or []:
        try:
            file_id = int(value)
        except (TypeError, ValueError) as exc:
            raise ThumbnailPersistenceError("replay", f"invalid replay file_id: {value}", cause=exc) from exc
        if file_id <= 0 or file_id in seen:
            continue
        seen.add(file_id)
        ordered_ids.append(file_id)
    if not ordered_ids:
        return []
    if engine is None:
        from models.database import get_engine

        engine = get_engine()
    found: dict[int, dict[str, Any]] = {}
    # Keep the lookup below SQLite's common bound-variable limit.  The order
    # of the receipt, not SQL's IN result order, is authoritative.
    for start in range(0, len(ordered_ids), 900):
        chunk = ordered_ids[start:start + 900]
        names = [f"p{index}" for index in range(len(chunk))]
        with engine.connect() as conn:
            rows = conn.execute(text(
                "SELECT id, absolute_path, relative_path, extension, file_type, size, "
                "modified_time, has_thumbnail, thumbnail_path, width, height, resolution "
                "FROM files WHERE id IN (%s)" % ",".join(f":{name}" for name in names)
            ), {name: value for name, value in zip(names, chunk)}).fetchall()
        for row in rows:
            item = dict(row._mapping)
            found[int(item["id"])] = item
    missing = [file_id for file_id in ordered_ids if file_id not in found]
    if missing:
        raise ThumbnailPersistenceError(
            "replay", f"replay file IDs absent from files.db: {missing[:5]}"
        )
    return [found[file_id] for file_id in ordered_ids]


def count_thumbnail_candidates(*, where_sql: str = THUMBNAIL_CANDIDATE_WHERE, engine=None) -> int:
    if engine is None:
        from models.database import get_engine

        engine = get_engine()
    with engine.connect() as conn:
        return int(conn.execute(text(f"SELECT COUNT(*) FROM files WHERE ({where_sql})")).scalar() or 0)


def run_thumbnail_db_batches(**kwargs: Any) -> dict[str, Any]:
    """Run keyset candidates, optionally replaying an exact uncommitted batch first."""

    engine = kwargs.pop("engine", None)
    where_sql = kwargs.pop("where_sql", THUMBNAIL_CANDIDATE_WHERE)
    if engine is None:
        from models.database import get_engine

        engine = get_engine()
    total = kwargs.pop("total", None)
    replay_ids = kwargs.pop("replay_ids", None)
    replay_last_id = kwargs.pop("replay_last_id", None)
    replay_rows = kwargs.pop("replay_rows", None)
    if replay_ids is not None and replay_rows is not None:
        raise ValueError("provide replay_ids or replay_rows, not both")
    if replay_ids:
        replay_rows = fetch_thumbnail_rows_by_ids(replay_ids, engine=engine)
        if replay_last_id is None:
            replay_last_id = kwargs.get("start_id", 0)
    if total is None:
        total = count_thumbnail_candidates(where_sql=where_sql, engine=engine)
    if replay_rows:
        total = max(int(total or 0), len(replay_rows))

    def fetch(after_id: int, limit: int) -> list[dict[str, Any]]:
        return fetch_thumbnail_rows_after_id(after_id, limit, where_sql=where_sql, engine=engine)

    return run_thumbnail_batches(
        fetch, total=total, replay_rows=replay_rows, replay_last_id=replay_last_id, **kwargs
    )


def resolve_thumbnail_records(records: Iterable[Mapping[str, Any]], *, engine=None,
                             strict: bool = True) -> list[dict[str, Any]]:
    """Attach stable files.db ids to metadata records without OFFSET queries."""

    source_records = [_row_dict(record) for record in (records or [])]
    relatives = []
    seen = set()
    for record in source_records:
        relative = str(record.get("relative_path") or "")
        if relative and relative not in seen:
            seen.add(relative)
            relatives.append(relative)
    if not relatives:
        return []
    if engine is None:
        from models.database import get_engine

        engine = get_engine()
    by_relative: dict[str, dict[str, Any]] = {}
    # SQLite installations commonly cap bound variables at 999.  This is a
    # bounded IN lookup, not an OFFSET cursor; subsequent work is id-keyset.
    for start in range(0, len(relatives), 900):
        chunk = relatives[start:start + 900]
        names = [f"p{index}" for index in range(len(chunk))]
        params = {name: value for name, value in zip(names, chunk)}
        with engine.connect() as conn:
            rows = conn.execute(text(
                "SELECT id, absolute_path, relative_path, extension, file_type, size, "
                "modified_time, has_thumbnail, thumbnail_path, width, height, resolution "
                "FROM files WHERE relative_path IN (%s)" % ",".join(f":{name}" for name in names)
            ), params).fetchall()
        for row in rows:
            item = dict(row._mapping)
            by_relative[str(item.get("relative_path") or "")] = item

    resolved = []
    missing = []
    for record in source_records:
        relative = str(record.get("relative_path") or "")
        db_row = by_relative.get(relative)
        if db_row is None:
            missing.append(relative)
            continue
        merged = dict(db_row)
        # The freshly extracted metadata has the authoritative current source
        # path; keep the database id and status fields from the lookup.
        for key in ("absolute_path", "relative_path", "extension", "file_type", "size", "modified_time"):
            if record.get(key) is not None:
                merged[key] = record[key]
        resolved.append(merged)
    resolved.sort(key=lambda row: _row_id(row) or 0)
    if missing and strict:
        raise ThumbnailPersistenceError(
            "planning", "metadata records absent from files.db: %d" % len(missing)
        )
    if missing:
        logger.warning("thumbnail metadata records absent from files.db: %d", len(missing))
    return resolved
