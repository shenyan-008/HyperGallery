# PURPOSE: Serve a fast tag catalog and a persistent, profile-local tag-count snapshot.
# WHEN: Initial tag sidebar paint and background tag-statistics refresh.
# MAINTAIN: Source stores and files are read-only; only the derived snapshot is written.
# DO NOT: Create/read the legacy aggregate database or scan file_tags from a request path.
"""Fast tag catalog plus persistent background statistics.

The four source tag stores are authoritative.  ``read_catalog`` only reads their
``tags`` tables, while ``read_stats`` only reads the private derived snapshot.
The expensive source/files join is performed by the single background worker and
published through an atomic ``current.json`` pointer.  A partially built SQLite
file is never visible to readers.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid
from typing import Any

from services.tag_store import (
    TAG_STORE_SOURCES,
    format_tag_key,
    read_all_tag_store_generations,
    tag_store_path,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_DEFAULT_CHUNK_SIZE = 128
_MAX_CHUNK_SIZE = 10_000
try:
    _configured_chunk = int(os.environ.get("AISMART_TAG_STATS_CHUNK", "128"))
except (TypeError, ValueError):
    _configured_chunk = _DEFAULT_CHUNK_SIZE
CHUNK_SIZE = max(1, min(_MAX_CHUNK_SIZE, _configured_chunk))


class TagStatsError(RuntimeError):
    """A derived statistics snapshot cannot be read or built safely."""


class _IdentityChanged(TagStatsError):
    """The read-only inputs changed while a snapshot was being built."""


_executor: ThreadPoolExecutor | None = None
_state_lock = threading.RLock()
_build_future: Future | None = None
_build_target_key: str | None = None
_last_failure_key: str | None = None
_last_failure_at = 0.0
_failure_cooldown = 15.0
_build_state: dict[str, Any] = {
    "state": "idle",
    "source": None,
    "source_index": 0,
    "completed_tags": 0,
    "total_tags": 0,
    "percent": 0.0,
    "error": None,
    "started_at": None,
}


def _config():
    import config

    return config


def is_enabled(profile: str | None = None) -> bool:
    """Return whether the catalog/stats split is enabled for this profile.

    The first rollout is intentionally limited to F.  An explicit environment
    list (comma/space separated) can opt additional profiles in without
    changing the source databases or the default behavior of photos/test.
    """
    selected = str(profile if profile is not None else _config().DATABASE_PROFILE)
    raw = os.environ.get("AISMART_TAG_STATS_PROFILES")
    if raw is None or not raw.strip():
        return selected == "f"
    enabled_profiles = {
        token for token in re.split(r"[,;\s]+", raw.strip()) if token
    }
    return selected in enabled_profiles or "*" in enabled_profiles or "all" in enabled_profiles


def _stats_dir() -> Path:
    config = _config()
    override = os.environ.get("AISMART_TAG_STATS_DIR", "").strip()
    if override:
        return Path(override).resolve()
    # Keep the derived store private to the selected profile/database directory.
    return Path(config.DATABASE_DIR).resolve() / (
        f"{config.DATABASE_PROFILE}_tag_stats"
    )


def _current_path() -> Path:
    return _stats_dir() / "current.json"


def _pending_path() -> Path:
    return _stats_dir() / "pending.db"


def tag_stats_path() -> str:
    """Return the profile-private derived statistics directory."""
    return str(_stats_dir())


def current_path() -> str:
    """Return the atomic last-known-good pointer path."""
    return str(_current_path())


def pending_path() -> str:
    """Return the resumable pending database path."""
    return str(_pending_path())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _regular_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise TagStatsError(f"not_a_regular_file:{path}")
    return path.resolve()


def _read_only_connection(path: str | Path) -> sqlite3.Connection:
    resolved = _regular_file(Path(path))
    connection = sqlite3.connect(
        resolved.as_uri() + "?mode=ro", uri=True, timeout=30,
    )
    connection.execute("PRAGMA query_only=ON")
    return connection


def _path_revision(path: str | Path) -> tuple[int, int]:
    try:
        stat = Path(path).stat()
    except OSError:
        return (0, 0)
    return (int(stat.st_size), int(stat.st_mtime_ns))


def _files_identity() -> dict[str, Any]:
    config = _config()
    main = str(Path(config.DATABASE_PATH).resolve())
    return {
        "main": list(_path_revision(main)),
        "wal": list(_path_revision(main + "-wal")),
    }


def _source_file_revisions() -> dict[str, list[int]]:
    return {
        source: list(_path_revision(tag_store_path(source)))
        for source in TAG_STORE_SOURCES
    }


def _source_generations() -> tuple[int, ...]:
    values = tuple(int(value) for value in read_all_tag_store_generations())
    if len(values) != len(TAG_STORE_SOURCES):
        raise TagStatsError("source_generation_incomplete")
    return values


def _input_identity() -> dict[str, Any]:
    generations = _source_generations()
    return {
        "profile": str(_config().DATABASE_PROFILE),
        "schema_version": SCHEMA_VERSION,
        "source_generations": list(generations),
        "source_revisions": _source_file_revisions(),
        "files": _files_identity(),
    }


def _identity_key(identity: dict[str, Any]) -> str:
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def _json_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalize_created(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value).replace(" ", "T")


def _read_catalog_raw() -> list[dict[str, Any]]:
    """Read only metadata from all four ``tags`` tables.

    This function intentionally contains no ``file_tags`` reference and does
    not attach the files database.  It is safe for the request path.
    """
    rows: list[dict[str, Any]] = []
    for source in TAG_STORE_SOURCES:
        connection = _read_only_connection(tag_store_path(source))
        try:
            result = connection.execute(
                "SELECT id,name,created_time FROM tags ORDER BY id"
            )
            for tag_id, name, created_time in result.fetchall():
                rows.append({
                    "source": source,
                    "source_tag_id": int(tag_id),
                    "name": str(name),
                    "created_time": _normalize_created(created_time),
                })
        finally:
            connection.close()
    return rows


def _catalog_revision(raw_rows: list[dict[str, Any]]) -> str:
    # Include source generations/revisions so a rename or catalog migration
    # invalidates a client ETag even when the row count is unchanged.
    payload = {
        "rows": raw_rows,
        "sources": _source_file_revisions(),
    }
    try:
        payload["generations"] = list(_source_generations())
    except Exception:
        # Metadata remains useful during a store migration; the route will
        # surface a normal catalog error if a source cannot be opened.
        payload["generations"] = []
    return _json_hash(payload)


def _localized_item(row: dict[str, Any], lang: str) -> dict[str, Any]:
    from services.tag_localization import localized_tag_fields

    source = row["source"]
    name = row["name"]
    return {
        "id": format_tag_key(source, row["source_tag_id"]),
        "source": source,
        "name": name,
        **localized_tag_fields(source, name, lang),
        "created_time": row.get("created_time"),
        # Catalog and stats are deliberately separate.  Null means “not yet
        # available”, while zero in a ready stats snapshot is a real zero.
        "file_count": None,
        "avg_conf": None,
    }


def read_catalog(lang: str = "zh") -> tuple[list[dict[str, Any]], str]:
    """Return localized catalog metadata and a deterministic revision."""
    if lang not in {"zh", "en"}:
        raise ValueError("invalid_language")
    raw_rows = _read_catalog_raw()
    revision = _catalog_revision(raw_rows)
    items = [_localized_item(row, lang) for row in raw_rows]
    return items, revision


def read_catalog_raw() -> tuple[list[dict[str, Any]], str]:
    """Public raw form used by the builder and route compatibility code."""
    rows = _read_catalog_raw()
    return rows, _catalog_revision(rows)


def _empty_metrics(source: str) -> dict[str, Any]:
    if source in {"wd", "ram"}:
        return {
            "confidence_count": [0] * 1001,
            "confidence_sum": [0] * 1001,
            "confidence_relations": [0] * 1001,
        }
    if source == "scene":
        return {
            "scene_count": [0] * 26,
            "scene_sum": [0] * 26,
            "scene_relations": [0] * 26,
        }
    return {"user_count": 0, "user_sum": 0.0, "user_relations": 0}


def _metrics_from_grouped_rows(
    source: str, grouped: list[tuple[Any, ...]],
) -> dict[int, dict[str, Any]]:
    """Turn compact SQL histograms into per-tag cumulative metrics."""
    by_tag: dict[int, dict[str, Any]] = {}
    for row in grouped:
        tag_id = int(row[0])
        metrics = by_tag.setdefault(tag_id, _empty_metrics(source))
        if source in {"wd", "ram"}:
            confidence = max(0, min(1000, int(row[1] or 0)))
            relation_count = int(row[2] or 0)
            confidence_sum = float(row[3] or 0)
            # The optional fifth column is a deduplicated file count.  Older
            #/synthetic stores may not provide it, in which case relation count
            # is the correct count for the source's unique constraint.
            distinct_count = int(row[4] if len(row) > 4 and row[4] is not None else relation_count)
            metrics["confidence_count"][confidence] += distinct_count
            metrics["confidence_sum"][confidence] += confidence_sum
            metrics["confidence_relations"][confidence] += relation_count
        elif source == "scene":
            rank = int(row[1]) if row[1] is not None else 0
            if not 1 <= rank <= 25:
                continue
            relation_count = int(row[2] or 0)
            confidence_sum = float(row[3] or 0)
            distinct_count = int(row[4] if len(row) > 4 and row[4] is not None else relation_count)
            metrics["scene_count"][rank] += distinct_count
            metrics["scene_sum"][rank] += confidence_sum
            metrics["scene_relations"][rank] += relation_count
        else:
            metrics = by_tag.setdefault(tag_id, _empty_metrics(source))
            metrics["user_count"] = int(row[1] or 0)
            metrics["user_sum"] = float(row[2] or 0)
            metrics["user_relations"] = int(row[3] or 0)

    for metrics in by_tag.values():
        if source in {"wd", "ram"}:
            # Convert histograms to suffix cumulative arrays: lookup(threshold)
            # is O(1), and the SQL source remains scanned only once.
            running_count = running_sum = running_relations = 0
            for index in range(1000, -1, -1):
                running_count += int(metrics["confidence_count"][index])
                running_sum += float(metrics["confidence_sum"][index])
                running_relations += int(metrics["confidence_relations"][index])
                metrics["confidence_count"][index] = running_count
                metrics["confidence_sum"][index] = running_sum
                metrics["confidence_relations"][index] = running_relations
        elif source == "scene":
            running_count = running_sum = running_relations = 0
            for index in range(1, 26):
                running_count += int(metrics["scene_count"][index])
                running_sum += float(metrics["scene_sum"][index])
                running_relations += int(metrics["scene_relations"][index])
                metrics["scene_count"][index] = running_count
                metrics["scene_sum"][index] = running_sum
                metrics["scene_relations"][index] = running_relations
    return by_tag


def _stats_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        "CREATE TABLE IF NOT EXISTS stats_meta ("
        "key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE IF NOT EXISTS tag_stats ("
        "source TEXT NOT NULL, tag_id INTEGER NOT NULL, "
        "metrics_json TEXT NOT NULL, "
        "PRIMARY KEY(source,tag_id));"
        "CREATE TABLE IF NOT EXISTS build_progress ("
        "id INTEGER PRIMARY KEY CHECK(id=1), source_index INTEGER NOT NULL, "
        "last_tag_id INTEGER NOT NULL, completed_tags INTEGER NOT NULL, "
        "total_tags INTEGER NOT NULL, state TEXT NOT NULL, error TEXT);"
    )


def _meta_get(connection: sqlite3.Connection, key: str, default=None):
    row = connection.execute(
        "SELECT value FROM stats_meta WHERE key=?", (key,)
    ).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row[0])
    except (TypeError, ValueError, json.JSONDecodeError):
        return row[0]


def _meta_set(connection: sqlite3.Connection, key: str, value: Any) -> None:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    connection.execute(
        "INSERT INTO stats_meta(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, encoded),
    )


def _safe_current_pointer() -> dict[str, Any] | None:
    path = _current_path()
    try:
        if path.is_symlink() or not path.is_file():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(value, dict):
        return None
    if value.get("schema_version") != SCHEMA_VERSION:
        return None
    if value.get("profile") != str(_config().DATABASE_PROFILE):
        return None
    filename = value.get("database")
    if not isinstance(filename, str) or Path(filename).name != filename:
        return None
    db_path = _stats_dir() / filename
    if not db_path.is_file() or db_path.is_symlink():
        return None
    value["database_path"] = str(db_path)
    return value


def _read_snapshot(
    pointer: dict[str, Any],
    policy_values: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Read a published snapshot.

    ``policy_values`` selects the fast path used by the web endpoint: SQLite's
    JSON1 extension extracts only the three scalar values needed for the
    current policy.  The old full-metrics path remains available for recovery
    and compatibility callers, but is no longer used for a normal request.
    """
    connection = _read_only_connection(pointer["database_path"])
    try:
        _validate_snapshot_schema(connection)
        identity = _meta_get(connection, "identity")
        stats_revision = _meta_get(connection, "stats_revision")
        if policy_values is None:
            rows = connection.execute(
                "SELECT source,tag_id,metrics_json FROM tag_stats "
                "ORDER BY source,tag_id"
            ).fetchall()
        else:
            wd_min, ram_min, scene_top_k = policy_values
            paths = {
                "wd": (
                    f"$.confidence_count[{wd_min}]",
                    f"$.confidence_sum[{wd_min}]",
                    f"$.confidence_relations[{wd_min}]",
                ),
                "ram": (
                    f"$.confidence_count[{ram_min}]",
                    f"$.confidence_sum[{ram_min}]",
                    f"$.confidence_relations[{ram_min}]",
                ),
                "scene": (
                    f"$.scene_count[{scene_top_k}]",
                    f"$.scene_sum[{scene_top_k}]",
                    f"$.scene_relations[{scene_top_k}]",
                ),
                "user": (
                    "$.user_count",
                    "$.user_sum",
                    "$.user_relations",
                ),
            }
            rows = []
            for source in ("wd", "ram", "scene", "user"):
                count_path, sum_path, relation_path = paths[source]
                rows.extend(connection.execute(
                    "SELECT source,tag_id,NULL,"
                    "json_extract(metrics_json,?),"
                    "json_extract(metrics_json,?),"
                    "json_extract(metrics_json,?) "
                    "FROM tag_stats WHERE source=? ORDER BY tag_id",
                    (count_path, sum_path, relation_path, source),
                ).fetchall())
    except sqlite3.Error as exc:
        raise TagStatsError("stats_snapshot_unreadable") from exc
    finally:
        connection.close()
    if not isinstance(identity, dict):
        raise TagStatsError("stats_identity_missing")
    items: dict[str, dict[str, Any]] = {}
    for source, tag_id, raw_metrics, *selected_values in rows:
        source = str(source)
        if policy_values is not None:
            if any(value is None for value in selected_values):
                raise TagStatsError("stats_metrics_invalid")
            count_value, sum_value, relation_value = selected_values
            count = int(count_value or 0)
            total = int(relation_value or 0)
            value_sum = float(sum_value or 0.0)
            items[format_tag_key(source, int(tag_id))] = {
                "file_count": count,
                "avg_conf": value_sum / total if total else 0.0,
            }
            continue
        try:
            metrics = json.loads(raw_metrics)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise TagStatsError("stats_metrics_invalid") from exc
        _validate_metrics_shape(source, metrics)
        items[format_tag_key(source, int(tag_id))] = metrics
    return {
        "identity": identity,
        "stats_revision": str(stats_revision or pointer.get("stats_revision") or ""),
        "items": items,
    }


def _validate_snapshot_schema(connection: sqlite3.Connection) -> None:
    schema = {
        row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    if not {"stats_meta", "tag_stats", "build_progress"} <= schema:
        raise TagStatsError("stats_schema_invalid")


def _validate_metrics_shape(source: str, metrics: Any) -> None:
    if not isinstance(metrics, dict):
        raise TagStatsError("stats_metrics_invalid")
    if source in {"wd", "ram"}:
        required = ("confidence_count", "confidence_sum", "confidence_relations")
        minimum = 1001
    elif source == "scene":
        required = ("scene_count", "scene_sum", "scene_relations")
        minimum = 26
    elif source == "user":
        required = ("user_count", "user_sum", "user_relations")
        minimum = 0
    else:
        raise TagStatsError("stats_source_invalid")
    for key in required:
        value = metrics.get(key)
        if minimum:
            if not isinstance(value, list) or len(value) < minimum:
                raise TagStatsError("stats_metrics_invalid")
        elif key not in metrics:
            raise TagStatsError("stats_metrics_invalid")


def _read_snapshot_header(pointer: dict[str, Any]) -> dict[str, Any]:
    """Read only metadata from a published snapshot.

    The catalog endpoint uses this path so a ready snapshot with thousands of
    histogram rows is never materialized just to report its state.  Full
    metrics are loaded only by ``read_stats`` after the catalog has painted.
    """
    connection = _read_only_connection(pointer["database_path"])
    try:
        _validate_snapshot_schema(connection)
        identity = _meta_get(connection, "identity")
        stats_revision = _meta_get(connection, "stats_revision")
        complete = _meta_get(connection, "complete", False)
    except sqlite3.Error as exc:
        raise TagStatsError("stats_snapshot_unreadable") from exc
    finally:
        connection.close()
    if not isinstance(identity, dict) or complete is not True:
        raise TagStatsError("stats_identity_missing")
    return {
        "identity": identity,
        "stats_revision": str(stats_revision or pointer.get("stats_revision") or ""),
    }


def _progress_snapshot() -> dict[str, Any]:
    with _state_lock:
        value = dict(_build_state)
    # Normalize internal names into the stable public progress shape.
    completed = int(value.get("completed_tags") or 0)
    total = int(value.get("total_tags") or 0)
    percent = float(value.get("percent") or (100.0 * completed / total if total else 0.0))
    return {
        "source": value.get("source"),
        "source_index": int(value.get("source_index") or 0),
        "completed_tags": completed,
        "total_tags": total,
        "percent": round(max(0.0, min(100.0, percent)), 3),
        "error": value.get("error"),
        "started_at": value.get("started_at"),
    }


def _pending_progress(identity_key: str) -> dict[str, Any] | None:
    path = _pending_path()
    if not path.is_file() or path.is_symlink():
        return None
    try:
        connection = _read_only_connection(path)
        try:
            target = _meta_get(connection, "identity_key")
            if target != identity_key:
                return None
            row = connection.execute(
                "SELECT source_index,last_tag_id,completed_tags,total_tags,state,error "
                "FROM build_progress WHERE id=1"
            ).fetchone()
        finally:
            connection.close()
    except (OSError, sqlite3.Error, TagStatsError):
        return None
    if row is None:
        return None
    source_index, last_tag_id, completed, total, state, error = row
    return {
        "source_index": int(source_index),
        "last_tag_id": int(last_tag_id),
        "completed_tags": int(completed),
        "total_tags": int(total),
        "state": str(state),
        "error": error,
    }


def _set_build_state(**changes: Any) -> None:
    with _state_lock:
        _build_state.update(changes)
        total = int(_build_state.get("total_tags") or 0)
        completed = int(_build_state.get("completed_tags") or 0)
        _build_state["percent"] = 100.0 * completed / total if total else 0.0


def _policy_values(policy) -> tuple[int, int, int]:
    return (
        int(getattr(policy, "wd_min_milli", 750)),
        int(getattr(policy, "ram_min_milli", 750)),
        int(getattr(policy, "scene_top_k", 5)),
    )


def _metrics_value(source: str, metrics: dict[str, Any], policy_values: tuple[int, int, int]):
    wd_min, ram_min, scene_top_k = policy_values
    if source == "wd":
        index = max(500, min(1000, wd_min))
        count = int(metrics.get("confidence_count", [0] * 1001)[index])
        total = int(metrics.get("confidence_relations", [0] * 1001)[index])
        value_sum = float(metrics.get("confidence_sum", [0] * 1001)[index])
    elif source == "ram":
        index = max(500, min(1000, ram_min))
        count = int(metrics.get("confidence_count", [0] * 1001)[index])
        total = int(metrics.get("confidence_relations", [0] * 1001)[index])
        value_sum = float(metrics.get("confidence_sum", [0] * 1001)[index])
    elif source == "scene":
        index = max(1, min(25, scene_top_k))
        count = int(metrics.get("scene_count", [0] * 26)[index])
        total = int(metrics.get("scene_relations", [0] * 26)[index])
        value_sum = float(metrics.get("scene_sum", [0] * 26)[index])
    else:
        count = int(metrics.get("user_count", 0))
        total = int(metrics.get("user_relations", 0))
        value_sum = float(metrics.get("user_sum", 0.0))
    return count, (value_sum / total if total else 0.0)


def _progress_for_identity(identity: dict[str, Any]) -> dict[str, Any]:
    progress = _progress_snapshot()
    pending = _pending_progress(_identity_key(identity))
    if pending is not None and progress["total_tags"] == 0:
        total = int(pending["total_tags"])
        completed = int(pending["completed_tags"])
        progress.update({
            "source_index": int(pending["source_index"]),
            "completed_tags": completed,
            "total_tags": total,
            "percent": round(100.0 * completed / total if total else 0.0, 3),
            "error": pending.get("error"),
        })
    return progress


def _status_and_snapshot(policy) -> tuple[str, dict[str, Any] | None, dict[str, Any], dict[str, Any] | None]:
    """Return state, snapshot, observed identity, and pointer without scanning sources."""
    try:
        identity = _input_identity()
    except Exception as exc:
        identity = {
            "profile": str(_config().DATABASE_PROFILE),
            "schema_version": SCHEMA_VERSION,
            "source_generations": [],
            "source_revisions": {},
            "files": {},
        }
        return "failed", None, identity, {"error": str(exc)}
    pointer = _safe_current_pointer()
    if pointer is None:
        return "missing", None, identity, None
    try:
        snapshot = _read_snapshot(pointer, _policy_values(policy))
    except TagStatsError as exc:
        return "failed", None, identity, {"error": str(exc)}
    state = "ready" if snapshot["identity"] == identity else "stale"
    return state, snapshot, identity, pointer


def read_stats(policy) -> dict[str, Any]:
    """Read a ready/stale snapshot and return the stable stats contract."""
    policy_values = _policy_values(policy)
    state, snapshot, identity, pointer = _status_and_snapshot(policy)
    target_key = _identity_key(identity)
    if state in {"missing", "building", "stale", "failed"}:
        request_build(policy)
    if snapshot is None:
        items: list[dict[str, Any]] = []
        revision = None
    else:
        items = []
        for key, metrics in snapshot["items"].items():
            if policy_values is not None and "file_count" in metrics:
                count = int(metrics["file_count"])
                avg = float(metrics.get("avg_conf") or 0.0)
            else:
                source, raw_id = key.split(":", 1)
                count, avg = _metrics_value(source, metrics, policy_values)
            items.append({
                "id": key,
                "file_count": count,
                "avg_conf": avg,
            })
        revision = snapshot.get("stats_revision") or pointer.get("stats_revision")
    progress = _progress_for_identity(identity)
    return {
        "state": state,
        "stats_revision": revision,
        "source_generations": list(identity.get("source_generations") or []),
        "items": items,
        "progress": progress,
    }


def _status_only(policy=None, *, schedule_build: bool = True) -> dict[str, Any]:
    """Return snapshot state without reading the per-tag metrics table."""
    try:
        identity = _input_identity()
    except Exception as exc:
        identity = {
            "profile": str(_config().DATABASE_PROFILE),
            "schema_version": SCHEMA_VERSION,
            "source_generations": [],
            "source_revisions": {},
            "files": {},
        }
        return {
            "state": "failed",
            "stats_revision": None,
            "source_generations": [],
            "progress": _progress_snapshot(),
            "error": str(exc),
        }

    pointer = _safe_current_pointer()
    state = "missing"
    revision = None
    if pointer is not None:
        try:
            header = _read_snapshot_header(pointer)
        except TagStatsError as exc:
            state = "failed"
            error = str(exc)
        else:
            revision = header["stats_revision"] or None
            state = "ready" if header["identity"] == identity else "stale"
            error = None
    else:
        error = None

    if schedule_build and state in {"missing", "building", "stale", "failed"}:
        request_build(policy)
    result = {
        "state": state,
        "stats_revision": revision,
        "source_generations": list(identity.get("source_generations") or []),
        "progress": _progress_for_identity(identity),
    }
    if error:
        result["error"] = error
    return result


def read_stats_status(policy=None, *, schedule_build: bool = True) -> dict[str, Any]:
    """Public lightweight status read used by the metadata-first catalog route."""
    return _status_only(policy, schedule_build=schedule_build)


def stats_summary(policy, *, schedule_build: bool = True) -> dict[str, Any]:
    return read_stats_status(policy, schedule_build=schedule_build)


def _remove_pending() -> None:
    path = _pending_path()
    for candidate in (
        path,
        Path(str(path) + "-wal"),
        Path(str(path) + "-shm"),
    ):
        try:
            candidate.unlink()
        except FileNotFoundError:
            pass


def _open_or_create_pending(identity: dict[str, Any], catalog_rows: list[dict[str, Any]]):
    directory = _stats_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = _pending_path()
    identity_key = _identity_key(identity)
    resume = False
    if path.is_file() and not path.is_symlink():
        try:
            probe = _read_only_connection(path)
            try:
                resume = _meta_get(probe, "identity_key") == identity_key
            finally:
                probe.close()
        except (OSError, sqlite3.Error, TagStatsError):
            resume = False
        if not resume:
            _remove_pending()
    connection = sqlite3.connect(path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    _stats_schema(connection)
    if not resume:
        connection.execute("DELETE FROM stats_meta")
        connection.execute("DELETE FROM tag_stats")
        connection.execute("DELETE FROM build_progress")
        _meta_set(connection, "schema_version", SCHEMA_VERSION)
        _meta_set(connection, "profile", str(_config().DATABASE_PROFILE))
        _meta_set(connection, "identity", identity)
        _meta_set(connection, "identity_key", identity_key)
        _meta_set(connection, "catalog_revision", _json_hash(catalog_rows))
        total = len(catalog_rows)
        connection.execute(
            "INSERT INTO build_progress"
            "(id,source_index,last_tag_id,completed_tags,total_tags,state,error) "
            "VALUES(1,0,0,0,?, 'building', NULL)",
            (total,),
        )
        connection.commit()
    return connection, resume


def _source_tag_ids(source: str, catalog_rows: list[dict[str, Any]]) -> list[int]:
    return [
        int(row["source_tag_id"])
        for row in catalog_rows
        if row["source"] == source
    ]


def _query_source_chunk(
    source: str, low_tag_id: int, high_tag_id: int,
) -> list[tuple[Any, ...]]:
    connection = _read_only_connection(tag_store_path(source))
    try:
        config = _config()
        files_path = _regular_file(Path(config.DATABASE_PATH))
        connection.execute(
            "ATTACH DATABASE ? AS live_files",
            (files_path.as_uri() + "?mode=ro",),
        )
        if source in {"wd", "ram"}:
            sql = (
                # Model stores enforce UNIQUE(file_id,tag_id,source) and a
                # source CHECK fixed to this store.  Therefore COUNT(*) is
                # exactly COUNT(DISTINCT file_id); a second 103M-row DISTINCT
                # pass is provably redundant.
                "SELECT ft.tag_id,ft.confidence,COUNT(*) relation_count,"
                "SUM(ft.confidence) confidence_sum,COUNT(*) distinct_count "
                "FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id "
                "WHERE ft.tag_id>? AND ft.tag_id<=? AND f.file_type='image' "
                "GROUP BY ft.tag_id,ft.confidence"
            )
        elif source == "scene":
            sql = (
                "SELECT ft.tag_id,ft.rank,COUNT(*) relation_count,"
                "SUM(ft.confidence) confidence_sum,COUNT(*) distinct_count "
                "FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id "
                "WHERE ft.tag_id>? AND ft.tag_id<=? AND f.file_type='image' "
                "AND ft.rank IS NOT NULL AND ft.rank BETWEEN 1 AND 25 "
                "GROUP BY ft.tag_id,ft.rank"
            )
        else:
            sql = (
                "SELECT ft.tag_id,COUNT(DISTINCT ft.file_id),SUM(ft.confidence),COUNT(*) "
                "FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id "
                "WHERE ft.tag_id>? AND ft.tag_id<=? AND f.file_type='image' "
                "GROUP BY ft.tag_id"
            )
        return connection.execute(sql, (low_tag_id, high_tag_id)).fetchall()
    finally:
        connection.close()


def _write_chunk(
    connection: sqlite3.Connection,
    source: str,
    tag_ids: list[int],
    grouped: list[tuple[Any, ...]],
) -> None:
    metrics_by_tag = _metrics_from_grouped_rows(source, grouped)
    payload = []
    for tag_id in tag_ids:
        metrics = metrics_by_tag.get(tag_id, _empty_metrics(source))
        payload.append((source, tag_id, json.dumps(
            metrics, ensure_ascii=False, separators=(",", ":")
        )))
    connection.executemany(
        "INSERT INTO tag_stats(source,tag_id,metrics_json) VALUES(?,?,?) "
        "ON CONFLICT(source,tag_id) DO UPDATE SET metrics_json=excluded.metrics_json",
        payload,
    )


def _build_once() -> dict[str, Any]:
    """Build/resume a pending snapshot and atomically publish on success."""
    global _last_failure_key, _last_failure_at
    identity_before = _input_identity()
    catalog_rows, _catalog_rev = read_catalog_raw()
    # The catalog and its relation snapshot must describe the same source
    # generation.  A tag create/rename/delete between these reads would
    # otherwise publish a falsely "ready" snapshot missing that tag.
    if _input_identity() != identity_before:
        raise _IdentityChanged("tag_stats_inputs_changed_before_build")
    identity_key = _identity_key(identity_before)
    total_tags = len(catalog_rows)
    connection, resumed = _open_or_create_pending(identity_before, catalog_rows)
    try:
        row = connection.execute(
            "SELECT source_index,last_tag_id,completed_tags,total_tags "
            "FROM build_progress WHERE id=1"
        ).fetchone()
        source_index = int(row[0]) if row else 0
        last_tag_id = int(row[1]) if row else 0
        completed_tags = int(row[2]) if row else 0
        total_tags = int(row[3]) if row else total_tags
        _set_build_state(
            state="building", source=None, source_index=source_index,
            completed_tags=completed_tags, total_tags=total_tags,
            error=None, started_at=_now_iso(),
        )
        for index, source in enumerate(TAG_STORE_SOURCES):
            tag_ids = _source_tag_ids(source, catalog_rows)
            if index < source_index:
                continue
            if index > source_index:
                last_tag_id = 0
            _set_build_state(source=source, source_index=index)
            for offset in range(0, len(tag_ids), CHUNK_SIZE):
                chunk = tag_ids[offset:offset + CHUNK_SIZE]
                if not chunk:
                    continue
                if last_tag_id:
                    chunk = [tag_id for tag_id in chunk if tag_id > last_tag_id]
                if not chunk:
                    continue
                low = min(chunk) - 1
                high = max(chunk)
                grouped = _query_source_chunk(source, low, high)
                _write_chunk(connection, source, chunk, grouped)
                last_tag_id = max(chunk)
                completed_tags += len(chunk)
                connection.execute(
                    "UPDATE build_progress SET source_index=?,last_tag_id=?,"
                    "completed_tags=?,total_tags=?,state='building',error=NULL WHERE id=1",
                    (index, last_tag_id, completed_tags, total_tags),
                )
                connection.commit()
                _set_build_state(
                    source=source, source_index=index,
                    completed_tags=completed_tags, total_tags=total_tags,
                )
            source_index = index + 1
            last_tag_id = 0
            connection.execute(
                "UPDATE build_progress SET source_index=?,last_tag_id=0,"
                "completed_tags=?,total_tags=?,state='building',error=NULL WHERE id=1",
                (source_index, completed_tags, total_tags),
            )
            connection.commit()

        # A source/files change during the scan invalidates the pending result.
        identity_after = _input_identity()
        if identity_after != identity_before:
            raise _IdentityChanged("tag_stats_inputs_changed")
        connection.execute(
            "UPDATE build_progress SET source_index=?,last_tag_id=0,"
            "completed_tags=?,total_tags=?,state='complete',error=NULL WHERE id=1",
            (len(TAG_STORE_SOURCES), completed_tags, total_tags),
        )
        revision = _json_hash({"identity": identity_before, "built_at": _now_iso()})
        _meta_set(connection, "stats_revision", revision)
        _meta_set(connection, "complete", True)
        connection.commit()
        quick = connection.execute("PRAGMA quick_check").fetchone()
        if quick != ("ok",):
            raise TagStatsError("stats_quick_check_failed")
        # Checkpoint before closing so the renamed database is self-contained.
        try:
            checkpoint = connection.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
        except sqlite3.Error as exc:
            raise TagStatsError("stats_checkpoint_failed") from exc
        if checkpoint and int(checkpoint[0] or 0) != 0:
            raise TagStatsError("stats_checkpoint_busy")
    finally:
        connection.close()

    directory = _stats_dir()
    version_name = f"stats-v{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}.db"
    version_path = directory / version_name
    os.replace(_pending_path(), version_path)
    pointer = {
        "schema_version": SCHEMA_VERSION,
        "profile": str(_config().DATABASE_PROFILE),
        "database": version_name,
        "stats_revision": revision,
        "source_generations": list(identity_before["source_generations"]),
        "identity": identity_before,
        "published_at": _now_iso(),
    }
    pointer_tmp = directory / f"current.json.tmp-{uuid.uuid4().hex}"
    pointer_tmp.write_text(
        json.dumps(pointer, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    # Windows rejects fsync on a read-only descriptor (Errno 9).  Reopen the
    # fully-written temp file read/write so the atomic pointer durability fence
    # works on both Windows and POSIX.
    with pointer_tmp.open("r+b") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pointer_tmp, _current_path())
    _set_build_state(
        state="ready", source=None, source_index=len(TAG_STORE_SOURCES),
        completed_tags=total_tags, total_tags=total_tags, error=None,
    )
    _last_failure_key = None
    _last_failure_at = 0.0
    return {
        "published": True,
        "state": "ready",
        "stats_revision": revision,
        "source_generations": list(identity_before["source_generations"]),
        "progress": _progress_snapshot(),
    }


def _build_done(future: Future) -> None:
    global _build_future, _build_target_key, _last_failure_key, _last_failure_at
    try:
        result = future.result()
        if isinstance(result, dict) and result.get("published") is False:
            # The source changed during the read.  Keep the previous published
            # snapshot (if any) and let the next request resume for the new
            # identity; this is not a hard build failure.
            _set_build_state(
                state="stale", error=str(result.get("error") or "tag_stats_inputs_changed")
            )
            with _state_lock:
                _last_failure_key = None
                _last_failure_at = 0.0
    except _IdentityChanged as exc:
        logger.warning("tag stats build discarded: %s", exc)
        _set_build_state(state="stale", error=str(exc))
        with _state_lock:
            _last_failure_key = None
            _last_failure_at = 0.0
    except BaseException as exc:
        logger.exception("tag stats build failed")
        _set_build_state(state="failed", error=str(exc))
        with _state_lock:
            _last_failure_key = _build_target_key
            _last_failure_at = time.monotonic()
    finally:
        with _state_lock:
            if _build_future is future:
                _build_future = None
                _build_target_key = None


def _ensure_executor_locked() -> ThreadPoolExecutor:
    global _executor
    if _executor is None or getattr(_executor, "_shutdown", False):
        _executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="tag-stats"
        )
    return _executor


def request_build(policy=None) -> Future | None:
    """Schedule at most one background build for the current input identity.

    The returned Future is shared by all callers that observe the same active
    build.  Returning the handle makes single-flight behavior testable and lets
    controlled maintenance wait for completion without adding a second worker.
    """
    del policy  # all policy thresholds are materialized in one snapshot
    global _build_future, _build_target_key, _last_failure_key, _last_failure_at
    try:
        identity = _input_identity()
    except Exception as exc:
        _set_build_state(state="failed", error=str(exc))
        return None
    target_key = _identity_key(identity)
    with _state_lock:
        if _build_future is not None and not _build_future.done():
            return _build_future
        if (
            _last_failure_key == target_key
            and time.monotonic() - _last_failure_at < _failure_cooldown
        ):
            return None
        _build_target_key = target_key
        _set_build_state(
            state="building", error=None,
            total_tags=int(_build_state.get("total_tags") or 0),
        )
        executor = _ensure_executor_locked()
        _build_future = executor.submit(build_tag_stats)
        _build_future.add_done_callback(_build_done)
        return _build_future


def build_tag_stats() -> dict[str, Any]:
    """Synchronous builder entry point (primarily for controlled maintenance/tests)."""
    try:
        return _build_once()
    except _IdentityChanged as exc:
        logger.warning("tag stats build discarded: %s", exc)
        _set_build_state(state="stale", error=str(exc))
        return {
            "published": False,
            "state": "stale",
            "error": str(exc),
            "progress": _progress_snapshot(),
        }


def invalidate() -> None:
    """Forget only in-process build failure/state; never delete a good snapshot."""
    global _last_failure_key, _last_failure_at
    with _state_lock:
        _last_failure_key = None
        _last_failure_at = 0.0


def shutdown_tag_stats(timeout: float = 30.0) -> None:
    """Best-effort executor shutdown hook for controlled process teardown."""
    global _executor, _build_future, _build_target_key
    with _state_lock:
        executor = _executor
        future = _build_future
        _executor = None
        _build_future = None
        _build_target_key = None
    if executor is None:
        _set_build_state(
            state="idle", source=None, source_index=0, completed_tags=0,
            total_tags=0, error=None, started_at=None,
        )
        return
    if future is not None and not future.done() and timeout > 0:
        try:
            future.result(timeout=float(timeout))
        except Exception:
            # Teardown must not turn a best-effort cleanup into an application
            # failure; the executor is still asked to cancel queued work below.
            pass
    executor.shutdown(wait=False, cancel_futures=True)
    _set_build_state(
        state="idle", source=None, source_index=0, completed_tags=0,
        total_tags=0, error=None, started_at=None,
    )


# Stable name used by the route/tests and by older integrations.
stats_response = read_stats

# The old snapshot implementation above is retained in the baseline commit so
# it can be inspected or reverted, but it is no longer reachable in production.
# All public entry points now delegate to the in-place implementation.  This
# append-only shim avoids overwriting the user's pre-existing file while
# ensuring HTTP reads cannot start the old external-database builder.
from services.tag_stats_inplace import (  # noqa: E402,F401
    TagStatsError,
    build_tag_stats,
    current_path,
    invalidate,
    is_enabled,
    pending_path,
    progress_snapshot,
    read_catalog,
    read_catalog_raw,
    read_stats,
    read_stats_status,
    request_build,
    schedule_after_tag_change,
    shutdown_tag_stats,
    stats_response,
    stats_summary,
    tag_stats_path,
)
