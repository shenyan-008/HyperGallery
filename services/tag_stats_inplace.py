# PURPOSE: Build and read exact tag statistics in the existing source tag stores.
# WHEN: Explicit ``task tag-stats`` maintenance or a post-tag command-center task.
# MAINTAIN: Raw tags/file_tags stay authoritative; only derived tables are written.
# DO NOT: Create a separate statistics database or start a build from HTTP GET.
"""In-place, generation-fenced tag statistics implementation."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Iterable

from services.profile_lease import ProfileLease, ProfileLeaseBusy
from services.tag_store import (
    TAG_STORE_SOURCES,
    format_tag_key,
    read_all_tag_store_generations,
    tag_store_path,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
_MODEL_SOURCES = frozenset(("wd", "ram"))
_WRITE_BATCH = 128

_state_lock = threading.RLock()
_build_lock = threading.Lock()
_catalog_cache_lock = threading.RLock()
_catalog_read_lock = threading.Lock()
_stats_cache_lock = threading.RLock()
_stats_read_lock = threading.Lock()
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

_CATALOG_CACHE_LIMIT = 2
_STATS_CACHE_LIMIT = 8
_catalog_raw_cache: OrderedDict[
    tuple[int, ...], tuple[tuple[dict[str, Any], ...], str]
] = OrderedDict()
_catalog_localized_cache: OrderedDict[
    tuple[str, tuple[int, ...]], tuple[tuple[dict[str, Any], ...], str]
] = OrderedDict()
_stats_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


class TagStatsError(RuntimeError):
    """A derived statistics table cannot be read or published safely."""


class _IdentityChanged(TagStatsError):
    """A tag generation or the files database changed during a build."""


class _BuildCancelled(TagStatsError):
    """The caller cancelled the build before publication."""


def _config():
    import config

    return config


def is_enabled(profile: str | None = None) -> bool:
    selected = str(profile if profile is not None else _config().DATABASE_PROFILE).strip()
    raw = os.environ.get("AISMART_TAG_STATS_PROFILES")
    if raw is None or not raw.strip():
        return bool(selected)
    tokens = [token for token in re.split(r"[,;\s]+", raw.strip()) if token]
    lowered = {token.lower() for token in tokens}
    if lowered <= {"off", "none", "false", "0"}:
        return False
    return selected in tokens or "*" in lowered or "all" in lowered


def _regular_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise TagStatsError(f"not_a_regular_file:{path}")
    return path.resolve()


def _sqlite_readonly_uri(path: str | Path) -> str:
    return Path(os.path.abspath(os.fspath(path))).as_uri() + "?mode=ro"


def _ensure_sqlite_temp_dir() -> Path:
    tmp_dir = Path(__file__).resolve().parents[1] / "logs" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_str = str(tmp_dir)
    os.environ["SQLITE_TMPDIR"] = tmp_str
    os.environ.setdefault("TEMP", tmp_str)
    os.environ.setdefault("TMP", tmp_str)
    return tmp_dir


def _configure_temp_store_file(connection: sqlite3.Connection) -> None:
    tmp_dir = _ensure_sqlite_temp_dir()
    connection.execute("PRAGMA temp_store = FILE")
    try:
        escaped = str(tmp_dir).replace("'", "''")
        connection.execute(f"PRAGMA temp_store_directory = '{escaped}'")
    except sqlite3.Error:
        pass


def _read_only_connection(path: str | Path) -> sqlite3.Connection:
    resolved = _regular_file(Path(path))
    _ensure_sqlite_temp_dir()
    connection = sqlite3.connect(
        _sqlite_readonly_uri(resolved), uri=True, timeout=60,
    )
    connection.execute("PRAGMA busy_timeout=60000")
    _configure_temp_store_file(connection)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _write_connection(path: str | Path) -> sqlite3.Connection:
    resolved = Path(path).resolve()
    if resolved.is_symlink() or not resolved.is_file():
        raise TagStatsError(f"not_a_regular_file:{resolved}")
    _ensure_sqlite_temp_dir()
    connection = sqlite3.connect(str(resolved), timeout=60)
    connection.execute("PRAGMA busy_timeout=60000")
    _configure_temp_store_file(connection)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    return connection


def _files_revision() -> dict[str, int]:
    try:
        from services.tag_aggregate import read_files_revision

        value = read_files_revision()
        return {
            "data_version": int(value.data_version),
            "main_size": int(value.main_size),
            "main_mtime_ns": int(value.main_mtime_ns),
            "wal_size": int(value.wal_size),
            "wal_mtime_ns": int(value.wal_mtime_ns),
        }
    except Exception as exc:
        raise TagStatsError("files_revision_unavailable") from exc


def _files_revision_json(value: dict[str, int]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _source_generations() -> dict[str, int]:
    values = tuple(int(value) for value in read_all_tag_store_generations())
    if len(values) != len(TAG_STORE_SOURCES):
        raise TagStatsError("source_generation_incomplete")
    return dict(zip(TAG_STORE_SOURCES, values))


def _source_identity(source: str) -> tuple[int, str]:
    return _source_generations()[source], _files_revision_json(_files_revision())


def _generation_key(generations: dict[str, int]) -> tuple[int, ...]:
    return tuple(int(generations[source]) for source in TAG_STORE_SOURCES)


def _clone_catalog_rows(rows: tuple[dict[str, Any], ...] | list[dict[str, Any]]):
    # Catalog rows contain scalar values only; a shallow copy protects the
    # process cache without paying for a recursive copy of every row.
    return [dict(row) for row in rows]


def _catalog_raw_cache_get(key: tuple[int, ...]):
    with _catalog_cache_lock:
        value = _catalog_raw_cache.get(key)
        if value is None:
            return None
        _catalog_raw_cache.move_to_end(key)
        return _clone_catalog_rows(value[0]), value[1]


def _catalog_raw_cache_put(
    key: tuple[int, ...], rows: list[dict[str, Any]], revision: str
) -> None:
    with _catalog_cache_lock:
        _catalog_raw_cache[key] = (tuple(dict(row) for row in rows), revision)
        _catalog_raw_cache.move_to_end(key)
        while len(_catalog_raw_cache) > _CATALOG_CACHE_LIMIT:
            _catalog_raw_cache.popitem(last=False)


def _catalog_localized_cache_get(key: tuple[str, tuple[int, ...]]):
    with _catalog_cache_lock:
        value = _catalog_localized_cache.get(key)
        if value is None:
            return None
        _catalog_localized_cache.move_to_end(key)
        return _clone_catalog_rows(value[0]), value[1]


def _catalog_localized_cache_put(
    key: tuple[str, tuple[int, ...]], rows: list[dict[str, Any]], revision: str
) -> None:
    with _catalog_cache_lock:
        _catalog_localized_cache[key] = (
            tuple(dict(row) for row in rows), revision
        )
        _catalog_localized_cache.move_to_end(key)
        while len(_catalog_localized_cache) > _CATALOG_CACHE_LIMIT:
            _catalog_localized_cache.popitem(last=False)


def _stats_identity_key(
    policy_values: tuple[int, int, int],
    states: dict[str, dict[str, Any]],
    generations: dict[str, int],
    files_revision: str,
) -> tuple[Any, ...]:
    state_key = tuple(
        (
            source,
            str(states[source].get("state") or ""),
            int(states[source].get("tag_generation") or 0),
            str(states[source].get("stats_revision") or ""),
            int(states[source].get("row_count") or 0),
        )
        for source in TAG_STORE_SOURCES
    )
    return (tuple(int(value) for value in policy_values),
            _generation_key(generations), str(files_revision), state_key)


def _stats_cacheable(states: dict[str, dict[str, Any]]) -> bool:
    return all(str(state.get("state") or "") == "ready" for state in states.values())


def _clone_stats_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cloned = dict(payload)
    cloned["source_generations"] = list(payload.get("source_generations") or [])
    cloned["source_states"] = {
        str(source): dict(state or {})
        for source, state in (payload.get("source_states") or {}).items()
    }
    cloned["items"] = [dict(item) for item in (payload.get("items") or [])]
    cloned["progress"] = dict(payload.get("progress") or {})
    return cloned


def _stats_cache_get(key: tuple[Any, ...]):
    with _stats_cache_lock:
        value = _stats_cache.get(key)
        if value is None:
            return None
        _stats_cache.move_to_end(key)
        return _clone_stats_payload(value)


def _stats_cache_put(key: tuple[Any, ...], payload: dict[str, Any]) -> None:
    if str(payload.get("state") or "") != "ready":
        return
    with _stats_cache_lock:
        _stats_cache[key] = _clone_stats_payload(payload)
        _stats_cache.move_to_end(key)
        while len(_stats_cache) > _STATS_CACHE_LIMIT:
            _stats_cache.popitem(last=False)


def _clear_read_caches() -> None:
    with _catalog_cache_lock:
        _catalog_raw_cache.clear()
        _catalog_localized_cache.clear()
    _clear_stats_cache()


def _clear_stats_cache() -> None:
    with _stats_cache_lock:
        _stats_cache.clear()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_progress(**changes: Any) -> None:
    with _state_lock:
        _build_state.update(changes)
        total = int(_build_state.get("total_tags") or 0)
        completed = int(_build_state.get("completed_tags") or 0)
        _build_state["percent"] = round(
            100.0 * completed / total if total else 0.0, 3
        )


def progress_snapshot() -> dict[str, Any]:
    with _state_lock:
        value = dict(_build_state)
    return {
        "state": str(value.get("state") or "idle"),
        "source": value.get("source"),
        "source_index": int(value.get("source_index") or 0),
        "completed_tags": int(value.get("completed_tags") or 0),
        "total_tags": int(value.get("total_tags") or 0),
        "percent": float(value.get("percent") or 0.0),
        "error": value.get("error"),
        "started_at": value.get("started_at"),
    }


def _read_catalog_raw() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source in TAG_STORE_SOURCES:
        connection = _read_only_connection(tag_store_path(source))
        try:
            result = connection.execute(
                "SELECT id,name,created_time FROM tags ORDER BY id"
            )
            for tag_id, name, created_time in result:
                if hasattr(created_time, "isoformat"):
                    created = created_time.isoformat()
                elif created_time is None:
                    created = None
                else:
                    created = str(created_time).replace(" ", "T")
                rows.append({
                    "source": source,
                    "source_tag_id": int(tag_id),
                    "name": str(name),
                    "created_time": created,
                })
        finally:
            connection.close()
    return rows


def _catalog_revision(
    rows: list[dict[str, Any]], generations: dict[str, int] | None = None
) -> str:
    if generations is None:
        try:
            generations = _source_generations()
        except Exception:
            generations = {}
    return _hash({"rows": rows, "generations": list(generations.values())})


def _read_catalog_snapshot() -> tuple[list[dict[str, Any]], str, tuple[int, ...]]:
    """Read raw catalog rows once, rejecting a concurrent generation change."""
    for attempt in range(2):
        generations_before = _source_generations()
        generation_key = _generation_key(generations_before)
        cached = _catalog_raw_cache_get(generation_key)
        if cached is not None:
            logger.debug("tag catalog raw cache hit generations=%s", generation_key)
            return cached[0], cached[1], generation_key
        with _catalog_read_lock:
            generations_before = _source_generations()
            generation_key = _generation_key(generations_before)
            cached = _catalog_raw_cache_get(generation_key)
            if cached is not None:
                logger.debug("tag catalog raw cache hit after lock generations=%s", generation_key)
                return cached[0], cached[1], generation_key
            rows = _read_catalog_raw()
            generations_after = _source_generations()
            if _generation_key(generations_after) != generation_key:
                if attempt == 0:
                    continue
                raise _IdentityChanged("tag_catalog_inputs_changed")
            revision = _catalog_revision(rows, generations_after)
            _catalog_raw_cache_put(generation_key, rows, revision)
            return _clone_catalog_rows(rows), revision, generation_key
    raise _IdentityChanged("tag_catalog_inputs_changed")


def _localize_catalog_rows(
    rows: list[dict[str, Any]], lang: str
) -> list[dict[str, Any]]:
    from services.tag_catalog import MODEL_TAG_SOURCES, load_catalog
    from services.tag_localization import _localized_tag_fields_from_loaded_catalog

    loaded_catalogs = {
        source: load_catalog(source)
        for source in MODEL_TAG_SOURCES
        if any(row["source"] == source for row in rows)
    }
    localized = []
    for row in rows:
        source = row["source"]
        name = row["name"]
        localized.append({
            "id": format_tag_key(source, row["source_tag_id"]),
            "source": source,
            "name": name,
            **_localized_tag_fields_from_loaded_catalog(
                source, name, lang, loaded_catalogs.get(source)
            ),
            "created_time": row.get("created_time"),
            "file_count": None,
            "avg_conf": None,
        })
    return localized


def read_catalog(lang: str = "zh") -> tuple[list[dict[str, Any]], str]:
    if lang not in {"zh", "en"}:
        raise ValueError("invalid_language")
    for attempt in range(2):
        rows, revision, generation_key = _read_catalog_snapshot()
        cache_key = (lang, generation_key)
        cached = _catalog_localized_cache_get(cache_key)
        if cached is not None:
            logger.debug("tag catalog localized cache hit lang=%s", lang)
            return cached[0], cached[1]
        with _catalog_read_lock:
            cached = _catalog_localized_cache_get(cache_key)
            if cached is not None:
                logger.debug("tag catalog localized cache hit after lock lang=%s", lang)
                return cached[0], cached[1]
            localized = _localize_catalog_rows(rows, lang)
            generations_after = _source_generations()
            if _generation_key(generations_after) != generation_key:
                if attempt == 0:
                    continue
                raise _IdentityChanged("tag_catalog_inputs_changed")
            _catalog_localized_cache_put(cache_key, localized, revision)
            return _clone_catalog_rows(localized), revision
    raise _IdentityChanged("tag_catalog_inputs_changed")


def read_catalog_raw() -> tuple[list[dict[str, Any]], str]:
    rows, revision, _generation_key_value = _read_catalog_snapshot()
    return rows, revision


def _empty_metrics(source: str) -> dict[str, Any]:
    if source in _MODEL_SOURCES:
        return {
            "confidence_count": [0] * 1001,
            "confidence_sum": [0.0] * 1001,
            "confidence_relations": [0] * 1001,
        }
    if source == "scene":
        return {
            "scene_count": [0] * 26,
            "scene_sum": [0.0] * 26,
            "scene_relations": [0] * 26,
        }
    return {"user_count": 0, "user_sum": 0.0, "user_relations": 0}


def _finalize_model(metrics: dict[str, Any]) -> dict[str, Any]:
    count = sum_value = relations = 0
    for index in range(1000, -1, -1):
        count += int(metrics["confidence_count"][index])
        sum_value += float(metrics["confidence_sum"][index])
        relations += int(metrics["confidence_relations"][index])
        metrics["confidence_count"][index] = count
        metrics["confidence_sum"][index] = sum_value
        metrics["confidence_relations"][index] = relations
    return metrics


def _finalize_scene(
    relation_counts: list[int], relation_sums: list[float],
    first_rank_counts: list[int],
) -> dict[str, Any]:
    metrics = _empty_metrics("scene")
    count = sum_value = relations = 0
    for rank in range(1, 26):
        count += int(first_rank_counts[rank])
        sum_value += float(relation_sums[rank])
        relations += int(relation_counts[rank])
        metrics["scene_count"][rank] = count
        metrics["scene_sum"][rank] = sum_value
        metrics["scene_relations"][rank] = relations
    return metrics


def _tag_ids(connection: sqlite3.Connection) -> list[int]:
    return [int(row[0]) for row in connection.execute("SELECT id FROM tags ORDER BY id")]


def _attach_files(connection: sqlite3.Connection) -> None:
    files_path = _regular_file(Path(_config().DATABASE_PATH))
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


def _iter_model_metrics(
    source: str,
    connection: sqlite3.Connection,
    tag_ids: list[int],
    cancel_event=None,
) -> Iterable[tuple[int, dict[str, Any]]]:
    excluded_sql = _live_files_excluded_clause(connection)
    cursor = connection.execute(
        "SELECT ft.tag_id,ft.confidence,COUNT(*),SUM(ft.confidence) "
        "FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id "
        f"WHERE f.file_type='image'{excluded_sql} "
        "GROUP BY ft.tag_id,ft.confidence ORDER BY ft.tag_id,ft.confidence"
    )
    index = 0
    current_id = tag_ids[0] if tag_ids else None
    metrics = _empty_metrics(source)
    for row in cursor:
        if cancel_event is not None and cancel_event.is_set():
            raise _BuildCancelled("tag_stats_cancelled")
        row_id = int(row[0])
        while current_id is not None and current_id < row_id:
            yield current_id, _finalize_model(metrics)
            index += 1
            current_id = tag_ids[index] if index < len(tag_ids) else None
            metrics = _empty_metrics(source)
        if current_id is None:
            break
        if row_id != current_id:
            continue
        confidence = max(0, min(1000, int(row[1] or 0)))
        amount = int(row[2] or 0)
        metrics["confidence_count"][confidence] += amount
        metrics["confidence_sum"][confidence] += float(row[3] or 0.0)
        metrics["confidence_relations"][confidence] += amount
    while current_id is not None:
        yield current_id, _finalize_model(metrics)
        index += 1
        current_id = tag_ids[index] if index < len(tag_ids) else None
        metrics = _empty_metrics(source)


def _iter_user_metrics(
    connection: sqlite3.Connection,
    tag_ids: list[int],
    cancel_event=None,
) -> Iterable[tuple[int, dict[str, Any]]]:
    excluded_sql = _live_files_excluded_clause(connection)
    cursor = connection.execute(
        "SELECT ft.tag_id,COUNT(DISTINCT ft.file_id),SUM(ft.confidence),COUNT(*) "
        "FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id "
        f"WHERE f.file_type='image'{excluded_sql} AND ft.source NOT IN ('wd','ram','scene') "
        "GROUP BY ft.tag_id ORDER BY ft.tag_id"
    )
    index = 0
    current_id = tag_ids[0] if tag_ids else None
    for row in cursor:
        if cancel_event is not None and cancel_event.is_set():
            raise _BuildCancelled("tag_stats_cancelled")
        row_id = int(row[0])
        while current_id is not None and current_id < row_id:
            yield current_id, _empty_metrics("user")
            index += 1
            current_id = tag_ids[index] if index < len(tag_ids) else None
        if current_id is None:
            break
        if row_id != current_id:
            continue
        yield current_id, {
            "user_count": int(row[1] or 0),
            "user_sum": float(row[2] or 0.0),
            "user_relations": int(row[3] or 0),
        }
        index += 1
        current_id = tag_ids[index] if index < len(tag_ids) else None
    while current_id is not None:
        yield current_id, _empty_metrics("user")
        index += 1
        current_id = tag_ids[index] if index < len(tag_ids) else None


def _scene_can_skip_files_join(connection: sqlite3.Connection) -> tuple[bool, int, list[int]]:
    """Detect contiguous non-excluded files table so 113M-row scene aggregation can skip cross-DB join."""
    columns = {
        str(row[1])
        for row in connection.execute("PRAGMA live_files.table_info('files')").fetchall()
    }
    if "is_excluded" in columns:
        excluded_cnt = int(
            connection.execute(
                "SELECT COUNT(*) FROM live_files.files WHERE is_excluded != 0 OR is_excluded IS NULL"
            ).fetchone()[0]
        )
        if excluded_cnt != 0:
            return (False, 0, [])
    row = connection.execute(
        "SELECT COUNT(*), COALESCE(MAX(id), 0), COALESCE(MIN(id), 0) FROM live_files.files"
    ).fetchone()
    total_cnt, max_id, min_id = int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)
    if total_cnt <= 0 or min_id != 1 or max_id != total_cnt:
        return (False, 0, [])

    non_img_cnt = int(
        connection.execute(
            "SELECT COUNT(*) FROM live_files.files WHERE file_type != 'image' OR file_type IS NULL"
        ).fetchone()[0]
    )
    if non_img_cnt == 0:
        return (True, max_id, [])
    if non_img_cnt > 10000:
        return (False, 0, [])

    non_img_ids = [
        int(r[0])
        for r in connection.execute(
            "SELECT id FROM live_files.files WHERE file_type != 'image' OR file_type IS NULL"
        ).fetchall()
    ]
    present_non_img: list[int] = []
    for offset in range(0, len(non_img_ids), 900):
        chunk = non_img_ids[offset:offset + 900]
        placeholders = ",".join("?" for _ in chunk)
        found = connection.execute(
            f"SELECT DISTINCT file_id FROM file_tags WHERE file_id IN ({placeholders})",
            tuple(chunk),
        ).fetchall()
        present_non_img.extend(int(r[0]) for r in found)
    if len(present_non_img) > 850:
        return (False, 0, [])
    return (True, max_id, sorted(set(present_non_img)))


def _iter_scene_metrics(
    connection: sqlite3.Connection,
    tag_ids: list[int],
    cancel_event=None,
) -> Iterable[tuple[int, dict[str, Any]]]:
    skip_join, max_id, omit_ids = _scene_can_skip_files_join(connection)
    if skip_join:
        if omit_ids:
            placeholders = ",".join("?" for _ in omit_ids)
            cursor = connection.execute(
                "SELECT ft.tag_id, ft.rank, COUNT(*), SUM(ft.confidence) "
                "FROM file_tags ft "
                f"WHERE ft.file_id BETWEEN 1 AND ? AND ft.file_id NOT IN ({placeholders}) "
                "AND ft.rank IS NOT NULL AND ft.rank BETWEEN 1 AND 25 "
                "GROUP BY ft.tag_id, ft.rank ORDER BY ft.tag_id, ft.rank",
                (max_id, *omit_ids),
            )
        else:
            cursor = connection.execute(
                "SELECT ft.tag_id, ft.rank, COUNT(*), SUM(ft.confidence) "
                "FROM file_tags ft "
                "WHERE ft.file_id BETWEEN 1 AND ? "
                "AND ft.rank IS NOT NULL AND ft.rank BETWEEN 1 AND 25 "
                "GROUP BY ft.tag_id, ft.rank ORDER BY ft.tag_id, ft.rank",
                (max_id,),
            )
    else:
        excluded_sql = _live_files_excluded_clause(connection)
        cursor = connection.execute(
            "SELECT ft.tag_id, ft.rank, COUNT(*), SUM(ft.confidence) "
            "FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id "
            f"WHERE f.file_type='image'{excluded_sql} AND ft.rank IS NOT NULL "
            "AND ft.rank BETWEEN 1 AND 25 "
            "GROUP BY ft.tag_id, ft.rank ORDER BY ft.tag_id, ft.rank"
        )

    index = 0
    current_id = tag_ids[0] if tag_ids else None
    relation_counts = [0] * 26
    relation_sums = [0.0] * 26
    first_rank_counts = [0] * 26

    def finish() -> dict[str, Any]:
        return _finalize_scene(relation_counts, relation_sums, first_rank_counts)

    for row in cursor:
        if cancel_event is not None and cancel_event.is_set():
            raise _BuildCancelled("tag_stats_cancelled")
        row_id = int(row[0])
        while current_id is not None and current_id < row_id:
            yield current_id, finish()
            index += 1
            current_id = tag_ids[index] if index < len(tag_ids) else None
            relation_counts = [0] * 26
            relation_sums = [0.0] * 26
            first_rank_counts = [0] * 26
        if current_id is None:
            break
        if row_id != current_id:
            continue
        rank = int(row[1])
        amount = int(row[2] or 0)
        conf_sum = float(row[3] or 0.0)
        relation_counts[rank] += amount
        relation_sums[rank] += conf_sum
        first_rank_counts[rank] += amount
    while current_id is not None:
        yield current_id, finish()
        index += 1
        current_id = tag_ids[index] if index < len(tag_ids) else None
        relation_counts = [0] * 26
        relation_sums = [0.0] * 26
        first_rank_counts = [0] * 26


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}


def _ensure_schema(connection: sqlite3.Connection) -> None:
    tables = {
        str(row[0]) for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    required_stats = {"tag_id", "metrics_json"}
    if "tag_stats" not in tables:
        connection.execute(
            "CREATE TABLE tag_stats (tag_id INTEGER PRIMARY KEY, metrics_json TEXT NOT NULL)"
        )
    elif _table_columns(connection, "tag_stats") != required_stats:
        raise TagStatsError("incompatible_tag_stats_schema")
    if "tag_stats_build" not in tables:
        connection.execute(
            "CREATE TABLE tag_stats_build (tag_id INTEGER PRIMARY KEY, metrics_json TEXT NOT NULL)"
        )
    elif _table_columns(connection, "tag_stats_build") != required_stats:
        raise TagStatsError("incompatible_tag_stats_build_schema")
    required_meta = {
        "id", "schema_version", "tag_generation", "files_revision",
        "stats_revision", "state", "row_count", "built_at", "last_error",
    }
    if "tag_stats_meta" not in tables:
        connection.execute(
            "CREATE TABLE tag_stats_meta ("
            "id INTEGER PRIMARY KEY CHECK(id=1), schema_version INTEGER NOT NULL, "
            "tag_generation INTEGER NOT NULL DEFAULT 0, files_revision TEXT NOT NULL DEFAULT '{}', "
            "stats_revision TEXT NOT NULL DEFAULT '', state TEXT NOT NULL, "
            "row_count INTEGER NOT NULL DEFAULT 0, built_at TEXT, last_error TEXT)"
        )
    elif _table_columns(connection, "tag_stats_meta") != required_meta:
        raise TagStatsError("incompatible_tag_stats_meta_schema")


def _meta_row(connection: sqlite3.Connection) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT id,schema_version,tag_generation,files_revision,stats_revision,"
        "state,row_count,built_at,last_error FROM tag_stats_meta WHERE id=1"
    ).fetchone()
    if row is None:
        return None
    return {
        "id": int(row[0]), "schema_version": int(row[1]),
        "tag_generation": int(row[2]), "files_revision": str(row[3] or "{}"),
        "stats_revision": str(row[4] or ""), "state": str(row[5] or "failed"),
        "row_count": int(row[6] or 0), "built_at": row[7], "last_error": row[8],
    }


def _write_meta(
    connection: sqlite3.Connection,
    *,
    state: str,
    tag_generation: int | None = None,
    files_revision: str | None = None,
    stats_revision: str | None = None,
    row_count: int | None = None,
    built_at: str | None = None,
    last_error: str | None = None,
) -> None:
    old = _meta_row(connection) or {
        "tag_generation": 0, "files_revision": "{}", "stats_revision": "",
        "row_count": 0, "built_at": None,
    }
    values = (
        SCHEMA_VERSION,
        int(old["tag_generation"] if tag_generation is None else tag_generation),
        str(old["files_revision"] if files_revision is None else files_revision),
        str(old["stats_revision"] if stats_revision is None else stats_revision),
        state,
        int(old["row_count"] if row_count is None else row_count),
        built_at if built_at is not None else old.get("built_at"),
        last_error,
    )
    connection.execute(
        "INSERT INTO tag_stats_meta"
        "(id,schema_version,tag_generation,files_revision,stats_revision,state,"
        "row_count,built_at,last_error) VALUES (1,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET schema_version=excluded.schema_version,"
        "tag_generation=excluded.tag_generation,files_revision=excluded.files_revision,"
        "stats_revision=excluded.stats_revision,state=excluded.state,"
        "row_count=excluded.row_count,built_at=excluded.built_at,"
        "last_error=excluded.last_error",
        values,
    )


def _source_iterator(source: str, connection: sqlite3.Connection, tag_ids: list[int], cancel_event=None):
    if source in _MODEL_SOURCES:
        return _iter_model_metrics(source, connection, tag_ids, cancel_event)
    if source == "scene":
        return _iter_scene_metrics(connection, tag_ids, cancel_event)
    return _iter_user_metrics(connection, tag_ids, cancel_event)


def _build_source(source: str, *, force: bool, cancel_event=None) -> dict[str, Any]:
    path = tag_store_path(source)
    writer = _write_connection(path)
    reader = None
    try:
        _ensure_schema(writer)
        writer.commit()
        generation, files_revision = _source_identity(source)
        meta = _meta_row(writer)
        tag_count = int(writer.execute("SELECT COUNT(*) FROM tags").fetchone()[0])
        if (
            not force and meta and meta["state"] == "ready"
            and meta["schema_version"] == SCHEMA_VERSION
            and meta["tag_generation"] == generation
            and meta["files_revision"] == files_revision
            and meta["row_count"] == tag_count
        ):
            return {
                "state": "ready", "published": True, "skipped": True,
                "tag_generation": generation, "row_count": tag_count,
            }
        _write_meta(writer, state="building", last_error=None)
        writer.execute("DELETE FROM tag_stats_build")
        writer.commit()
        _clear_stats_cache()
        _set_progress(
            state="building", source=source, completed_tags=0,
            total_tags=tag_count, error=None,
        )
        reader = _read_only_connection(path)
        _attach_files(reader)
        tag_ids = _tag_ids(reader)
        payload: list[tuple[int, str]] = []
        completed = 0
        for tag_id, metrics in _source_iterator(source, reader, tag_ids, cancel_event):
            payload.append((
                int(tag_id),
                json.dumps(metrics, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            ))
            if len(payload) >= _WRITE_BATCH:
                writer.executemany(
                    "INSERT INTO tag_stats_build(tag_id,metrics_json) VALUES (?,?) "
                    "ON CONFLICT(tag_id) DO UPDATE SET metrics_json=excluded.metrics_json",
                    payload,
                )
                writer.commit()
                completed += len(payload)
                payload.clear()
                _set_progress(completed_tags=completed)
        if payload:
            writer.executemany(
                "INSERT INTO tag_stats_build(tag_id,metrics_json) VALUES (?,?) "
                "ON CONFLICT(tag_id) DO UPDATE SET metrics_json=excluded.metrics_json",
                payload,
            )
            writer.commit()
            completed += len(payload)
            _set_progress(completed_tags=completed)
        reader.close()
        reader = None
        if _source_identity(source) != (generation, files_revision):
            raise _IdentityChanged("tag_stats_inputs_changed")
        stats_revision = _hash({
            "profile": str(_config().DATABASE_PROFILE),
            "source": source,
            "tag_generation": generation,
            "files_revision": files_revision,
        })
        writer.execute("BEGIN IMMEDIATE")
        current_generation = int(writer.execute(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        ).fetchone()[0])
        current_files_revision = _files_revision_json(_files_revision())
        if (current_generation, current_files_revision) != (generation, files_revision):
            writer.rollback()
            raise _IdentityChanged("tag_stats_inputs_changed_before_publish")
        writer.execute("DELETE FROM tag_stats")
        writer.execute(
            "INSERT INTO tag_stats(tag_id,metrics_json) "
            "SELECT tag_id,metrics_json FROM tag_stats_build"
        )
        writer.execute("DELETE FROM tag_stats_build")
        _write_meta(
            writer, state="ready", tag_generation=generation,
            files_revision=files_revision, stats_revision=stats_revision,
            row_count=completed, built_at=_now_iso(), last_error=None,
        )
        writer.commit()
        _clear_stats_cache()
        _set_progress(state="ready", completed_tags=completed, total_tags=tag_count, error=None)
        return {
            "state": "ready", "published": True, "skipped": False,
            "tag_generation": generation, "row_count": completed,
            "stats_revision": stats_revision,
        }
    except _BuildCancelled as exc:
        try:
            writer.rollback()
            _write_meta(writer, state="cancelled", last_error=str(exc))
            writer.commit()
        except sqlite3.Error:
            writer.rollback()
        _set_progress(state="cancelled", error=str(exc))
        return {"state": "cancelled", "published": False, "error": str(exc)}
    except _IdentityChanged as exc:
        try:
            writer.rollback()
            _write_meta(writer, state="stale", last_error=str(exc))
            writer.commit()
        except sqlite3.Error:
            writer.rollback()
        _set_progress(state="stale", error=str(exc))
        return {"state": "stale", "published": False, "error": str(exc)}
    except Exception as exc:
        logger.exception("tag stats build failed for %s", source)
        try:
            writer.rollback()
            _write_meta(writer, state="failed", last_error=str(exc))
            writer.commit()
        except sqlite3.Error:
            writer.rollback()
        _set_progress(state="failed", error=str(exc))
        return {"state": "failed", "published": False, "error": str(exc)}
    finally:
        if reader is not None:
            reader.close()
        writer.close()


def _normalize_sources(source: str | Iterable[str] | None) -> tuple[str, ...]:
    if source is None:
        return TAG_STORE_SOURCES
    if isinstance(source, str):
        values = [part.strip() for part in source.split(",") if part.strip()]
    else:
        values = [str(part).strip() for part in source if str(part).strip()]
    if not values or values == ["all"]:
        return TAG_STORE_SOURCES
    unknown = [value for value in values if value not in TAG_STORE_SOURCES]
    if unknown:
        raise ValueError("invalid tag stats source: " + ",".join(unknown))
    return tuple(dict.fromkeys(values))


def build_tag_stats(
    source: str | Iterable[str] | None = None,
    *, force: bool = False,
    cancel_event=None,
) -> dict[str, Any]:
    sources = _normalize_sources(source)
    if not _build_lock.acquire(blocking=False):
        return {"state": "already_running", "published": False, "sources": {}}
    lease = None
    try:
        try:
            lease = ProfileLease(
                _config().DATABASE_DIR, "tag-stats",
                lock_name=".tag_stats.lock", label="tag statistics",
            ).acquire()
        except ProfileLeaseBusy as exc:
            return {
                "state": "already_running", "published": False,
                "sources": {}, "error": str(exc),
            }
        _set_progress(
            state="building", source=None, source_index=0,
            completed_tags=0, total_tags=0, error=None, started_at=_now_iso(),
        )
        results: dict[str, dict[str, Any]] = {}
        for index, item in enumerate(sources):
            if cancel_event is not None and cancel_event.is_set():
                _set_progress(state="cancelled", error="tag_stats_cancelled")
                return {"state": "cancelled", "published": False, "sources": results}
            _set_progress(source=item, source_index=index)
            results[item] = _build_source(item, force=force, cancel_event=cancel_event)
        published = all(bool(result.get("published")) for result in results.values())
        state = "ready" if published else next(
            (str(result.get("state")) for result in results.values()
             if result.get("state") != "ready"),
            "failed",
        )
        generations = _source_generations()
        _set_progress(
            state=state, source=None, source_index=len(sources),
            completed_tags=sum(int(result.get("row_count") or 0) for result in results.values()),
            total_tags=sum(int(result.get("row_count") or 0) for result in results.values()),
            error=None if published else state,
        )
        return {
            "state": state, "published": published, "sources": results,
            "source_generations": [generations[name] for name in TAG_STORE_SOURCES],
        }
    finally:
        if lease is not None:
            lease.release()
        _build_lock.release()


def _policy_values(policy) -> tuple[int, int, int]:
    return (
        max(500, min(1000, int(getattr(policy, "wd_min_milli", 750)))),
        max(500, min(1000, int(getattr(policy, "ram_min_milli", 750)))),
        max(1, min(25, int(getattr(policy, "scene_top_k", 5)))),
    )


def _read_source_snapshot(
    source: str,
    policy_values: tuple[int, int, int],
    current_generations: dict[str, int],
    files_revision: str,
    *,
    include_items: bool,
) -> dict[str, Any]:
    connection = _read_only_connection(tag_store_path(source))
    try:
        tables = {
            str(row[0]) for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if not {"tag_stats", "tag_stats_meta"} <= tables:
            return {"state": "missing", "stats_revision": None, "items": {}, "row_count": 0}
        meta = _meta_row(connection)
        if not meta or meta["schema_version"] != SCHEMA_VERSION:
            return {"state": "failed", "stats_revision": None, "items": {}, "row_count": 0}
        state = meta["state"]
        if state == "ready" and (
            meta["tag_generation"] != current_generations[source]
            or meta["files_revision"] != files_revision
        ):
            state = "stale"
        result = {
            "state": state,
            "stats_revision": meta["stats_revision"] or None,
            "items": {}, "row_count": meta["row_count"],
            "tag_generation": meta["tag_generation"],
        }
        if not include_items:
            return result
        if source == "wd":
            value_path = f"$.confidence_count[{policy_values[0]}]"
            sum_path = f"$.confidence_sum[{policy_values[0]}]"
            relation_path = f"$.confidence_relations[{policy_values[0]}]"
        elif source == "ram":
            value_path = f"$.confidence_count[{policy_values[1]}]"
            sum_path = f"$.confidence_sum[{policy_values[1]}]"
            relation_path = f"$.confidence_relations[{policy_values[1]}]"
        elif source == "scene":
            value_path = f"$.scene_count[{policy_values[2]}]"
            sum_path = f"$.scene_sum[{policy_values[2]}]"
            relation_path = f"$.scene_relations[{policy_values[2]}]"
        else:
            value_path, sum_path, relation_path = "$.user_count", "$.user_sum", "$.user_relations"
        rows = connection.execute(
            "SELECT tag_id,json_extract(metrics_json,?),"
            "json_extract(metrics_json,?),json_extract(metrics_json,?) "
            "FROM tag_stats ORDER BY tag_id",
            (value_path, sum_path, relation_path),
        ).fetchall()
        for tag_id, count, value_sum, relations in rows:
            if count is None or value_sum is None or relations is None:
                raise TagStatsError("stats_metrics_invalid")
            total = int(relations or 0)
            result["items"][format_tag_key(source, int(tag_id))] = {
                "file_count": int(count or 0),
                "avg_conf": float(value_sum or 0.0) / total if total else 0.0,
            }
        return result
    except sqlite3.Error as exc:
        raise TagStatsError("stats_store_unreadable") from exc
    finally:
        connection.close()


def _state_priority(states: Iterable[str]) -> str:
    values = set(states)
    for state in ("failed", "building", "cancelled", "stale", "missing", "ready"):
        if state in values:
            return state
    return "missing"


def _read_all_source_states(policy_values, *, include_items: bool):
    generations = _source_generations()
    files_revision = _files_revision_json(_files_revision())
    states = {
        source: _read_source_snapshot(
            source, policy_values, generations, files_revision,
            include_items=include_items,
        )
        for source in TAG_STORE_SOURCES
    }
    return states, generations, files_revision


def _stats_payload_from_states(
    states: dict[str, dict[str, Any]],
    generations: dict[str, int],
    files_revision: str,
) -> dict[str, Any]:
    catalog_rows, _revision = read_catalog_raw()
    items: list[dict[str, Any]] = []
    for row in catalog_rows:
        source = row["source"]
        key = format_tag_key(source, row["source_tag_id"])
        state = states[source]
        stat = state.get("items", {}).get(key)
        if stat is None and state.get("state") == "ready":
            stat = {"file_count": 0, "avg_conf": 0.0}
        if stat is not None:
            items.append({"id": key, **stat})
    revisions = {
        source: state.get("stats_revision")
        for source, state in states.items() if state.get("stats_revision")
    }
    return {
        "state": _state_priority(state.get("state") for state in states.values()),
        "stats_revision": _hash({"revisions": revisions, "files_revision": files_revision})
        if revisions else None,
        "source_generations": [generations[source] for source in TAG_STORE_SOURCES],
        "source_states": {
            source: {
                "state": state.get("state"),
                "tag_generation": state.get("tag_generation"),
                "row_count": state.get("row_count", 0),
            }
            for source, state in states.items()
        },
        "items": items,
        "progress": progress_snapshot(),
    }


def read_stats(policy) -> dict[str, Any]:
    policy_values = _policy_values(policy)
    try:
        with _stats_read_lock:
            probe_states, probe_generations, probe_files_revision = (
                _read_all_source_states(policy_values, include_items=False)
            )
            probe_key = _stats_identity_key(
                policy_values, probe_states, probe_generations, probe_files_revision
            )
            if (_stats_cacheable(probe_states)
                    and progress_snapshot().get("state") != "building"):
                cached = _stats_cache_get(probe_key)
                if cached is not None:
                    logger.debug("tag stats cache hit policy=%s", policy_values)
                    return cached
            states, generations, files_revision = _read_all_source_states(
                policy_values, include_items=True
            )
            payload = _stats_payload_from_states(states, generations, files_revision)
            if _stats_cacheable(states):
                end_states, end_generations, end_files_revision = (
                    _read_all_source_states(policy_values, include_items=False)
                )
                end_key = _stats_identity_key(
                    policy_values, end_states, end_generations, end_files_revision
                )
                if end_key == _stats_identity_key(
                    policy_values, states, generations, files_revision
                ):
                    _stats_cache_put(end_key, payload)
            logger.debug("tag stats cache miss policy=%s", policy_values)
            return payload
    except Exception as exc:
        logger.warning("tag stats read failed: %s", exc)
        return {
            "state": "failed", "stats_revision": None,
            "source_generations": [], "source_states": {}, "items": [],
            "progress": progress_snapshot(), "error": str(exc),
        }


def read_stats_status(policy=None, *, schedule_build=False) -> dict[str, Any]:
    """Read metadata only; the compatibility flag never starts a build."""
    del policy, schedule_build
    try:
        states, generations, files_revision = _read_all_source_states(
            (750, 750, 5), include_items=False
        )
        revisions = {
            source: state.get("stats_revision")
            for source, state in states.items() if state.get("stats_revision")
        }
        return {
            "state": _state_priority(state.get("state") for state in states.values()),
            "stats_revision": _hash(revisions) if revisions else None,
            "source_generations": [generations[source] for source in TAG_STORE_SOURCES],
            "source_states": {
                source: {
                    "state": state.get("state"),
                    "tag_generation": state.get("tag_generation"),
                    "row_count": state.get("row_count", 0),
                }
                for source, state in states.items()
            },
            "files_revision": files_revision,
            "progress": progress_snapshot(),
        }
    except Exception as exc:
        return {
            "state": "failed", "stats_revision": None,
            "source_generations": [], "source_states": {},
            "progress": progress_snapshot(), "error": str(exc),
        }


def stats_summary(policy=None, *, schedule_build=False) -> dict[str, Any]:
    return read_stats_status(policy, schedule_build=schedule_build)


def request_build(policy=None):
    """Compatibility seam: HTTP reads never start a statistics build."""
    del policy
    logger.debug("ignored web tag-stats build request; use task tag-stats")
    return None


def schedule_after_tag_change(source: str | Iterable[str], *, wait: bool = False):
    sources = _normalize_sources(source)
    if wait:
        # A standalone CLI process must finish the derived build before it
        # exits; daemon command-center threads cannot outlive that process.
        return build_tag_stats(source=sources)
    from services import cli_command_center

    return cli_command_center.start_task(
        "tag-stats", ["task", "tag-stats", "--source", ",".join(sources)]
    )


def invalidate() -> None:
    _clear_read_caches()
    _set_progress(
        state="idle", source=None, source_index=0,
        completed_tags=0, total_tags=0, error=None, started_at=None,
    )


def shutdown_tag_stats(timeout: float = 30.0) -> None:
    del timeout
    invalidate()


def tag_stats_path() -> str:
    return str(Path(_config().TAG_STORES_DIR).resolve())


def current_path() -> str:
    return ""


def pending_path() -> str:
    return ""


stats_response = read_stats
