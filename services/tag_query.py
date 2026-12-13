"""Read-only, fenced SQL primitives for large tag gallery views.

The source tag stores remain authoritative.  Every operation returns a bounded
page or an aggregate; no operation materializes a tag's complete file-ID set.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from pathlib import Path
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from functools import partial
import logging
import os
import threading
import time
from typing import Callable, TypeVar

from services.tag_aggregate import (
    TagFilterPolicy,
    TagViewToken,
    _attach_files,
    _read_only_connection,
    _source_filter_sql,
    read_bounded_view_snapshot,
    read_tag_view_revision,
)
from services import tag_store
from services import view_cache
from services.security import folder_range_pattern


_T = TypeVar("_T")
logger = logging.getLogger(__name__)

# Page reads stay independent from full COUNT/GROUP BY scans.  Heavy reads are
# deliberately serialized so rapid tag clicks cannot fan out into disk thrash.
_PAGE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="tag-page"
)
# 派生缓存的后台刷新走独立线程池：它绝不能占用交互读的重型线程池。
_REFRESH_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="tag-view-refresh",
)
_HEAVY_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="tag-heavy"
)
_DIRECTORY_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="tag-directory"
)
_CACHE_TTL = 600
_CACHE_LIMIT = 96
_cache_lock = threading.RLock()
_page_cache: OrderedDict[tuple, tuple[object, float]] = OrderedDict()
_total_cache: OrderedDict[tuple, tuple[object, float]] = OrderedDict()
_timeline_cache: OrderedDict[tuple, tuple[object, float]] = OrderedDict()
_directory_cache: OrderedDict[tuple, tuple[object, float]] = OrderedDict()
_page_inflight: dict[tuple, asyncio.Future] = {}
_total_inflight: dict[tuple, asyncio.Future] = {}
_timeline_inflight: dict[tuple, asyncio.Future] = {}
_directory_inflight: dict[tuple, asyncio.Future] = {}


async def run_page_read(function: Callable[[], _T]) -> _T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_PAGE_EXECUTOR, function)


async def run_heavy_read(function: Callable[[], _T]) -> _T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_HEAVY_EXECUTOR, function)


def invalidate_tag_query_cache() -> None:
    with _cache_lock:
        _page_cache.clear()
        _total_cache.clear()
        _timeline_cache.clear()
        _directory_cache.clear()


def invalidate_tag_directory_cache() -> None:
    """Drop only directory results after a derived index publication.

    Gallery pages/totals/timeline have their own source-generation fences and
    should not be needlessly evicted when the directory read model changes.
    """
    with _cache_lock:
        _directory_cache.clear()


def _cache_get(cache: OrderedDict, key: tuple):
    with _cache_lock:
        cached = cache.get(key)
        if cached is None:
            return None
        value, saved_at = cached
        if time.monotonic() - saved_at >= _CACHE_TTL:
            cache.pop(key, None)
            return None
        cache.move_to_end(key)
        return value


def _cache_put(cache: OrderedDict, key: tuple, value) -> None:
    with _cache_lock:
        cache[key] = (value, time.monotonic())
        cache.move_to_end(key)
        while len(cache) > _CACHE_LIMIT:
            cache.popitem(last=False)


async def _singleflight(
    inflight: dict[tuple, asyncio.Future],
    key: tuple,
    executor: concurrent.futures.ThreadPoolExecutor,
    function: Callable[[], _T],
    on_result: Callable[[_T], None] | None = None,
) -> _T:
    loop = asyncio.get_running_loop()
    loop_key = (id(loop), *key)
    future = inflight.get(loop_key)
    if future is None:
        future = loop.run_in_executor(executor, function)
        inflight[loop_key] = future

        def cleanup(done):
            if on_result is not None and not done.cancelled():
                try:
                    on_result(done.result())
                except Exception:
                    pass
            if inflight.get(loop_key) is done:
                inflight.pop(loop_key, None)

        future.add_done_callback(cleanup)
    return await asyncio.shield(future)


@dataclass(frozen=True)
class TagQuerySpec:
    source: str
    tag_id: int
    policy: TagFilterPolicy
    timeline: str = ""
    file_type: str = ""
    extensions: tuple[str, ...] = ()
    folder: str = ""
    allowed_folders_restricted: bool = False
    allowed_folders: tuple[str, ...] = ()

    @property
    def cache_key(self) -> tuple[object, ...]:
        import config

        base = (
            str(config.DATABASE_PROFILE),
            str(config.DATABASE_PATH),
            self.source,
            self.tag_id,
            self.policy.wd_min_milli,
            self.policy.ram_min_milli,
            self.policy.scene_top_k,
            self.timeline,
            self.file_type,
            self.extensions,
            self.folder,
        )
        if self.allowed_folders_restricted:
            return (*base, "guest_folders", self.allowed_folders)
        return base


def timeline_conditions(timeline: str) -> tuple[str, tuple[object, ...]]:
    """Build exact month/unknown predicates with Julian-day comparisons."""
    conditions: list[str] = []
    params: list[object] = []
    for part in (timeline or "").split(","):
        part = part.strip()
        if part == "unknown":
            conditions.append("f.modified_time IS NULL")
            continue
        if "-" not in part:
            continue
        try:
            year, month = (int(value) for value in part.split("-")[:2])
        except (TypeError, ValueError):
            continue
        if not (1970 <= year <= 2100 and 1 <= month <= 12):
            continue
        start = datetime(year, month, 1)
        end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
        conditions.append(
            "(f.modified_time IS NOT NULL AND "
            "julianday(f.modified_time)>=julianday(?) AND "
            "julianday(f.modified_time)<julianday(?))"
        )
        params.extend((start.isoformat(), end.isoformat()))
    if not conditions:
        return "", ()
    return "(" + " OR ".join(conditions) + ")", tuple(params)


def timeline_range(timeline: str) -> tuple[str | None, str | None]:
    """Compatibility helper returning the enclosing valid month range."""
    starts = []
    ends = []
    for part in (timeline or "").split(","):
        part = part.strip()
        if part == "unknown" or "-" not in part:
            continue
        try:
            year, month = (int(value) for value in part.split("-")[:2])
        except (TypeError, ValueError):
            continue
        if not (1970 <= year <= 2100 and 1 <= month <= 12):
            continue
        start = datetime(year, month, 1)
        end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
        starts.append(start)
        ends.append(end)
    if not starts:
        return None, None
    return min(starts).isoformat(), max(ends).isoformat()


def build_tag_query_spec(
    tag_key: str,
    policy: TagFilterPolicy,
    *,
    timeline: str = "",
    file_type: str = "",
    extensions: str = "",
    folder: str | None = "",
    allowed_folders_restricted: bool = False,
    allowed_folders: tuple[str, ...] = (),
) -> TagQuerySpec:
    source, tag_id = tag_store.parse_tag_key(tag_key)
    normalized_type = file_type if file_type in {"image", "video"} else ""
    normalized_extensions = tuple(dict.fromkeys(
        value.strip().lower()
        for value in (extensions or "").split(",")
        if value.strip()
    ))
    norm_allowed = tuple(
        _normalize_directory_path(item)
        for item in (allowed_folders or ())
        if item
    )
    return TagQuerySpec(
        source=source,
        tag_id=tag_id,
        policy=policy,
        timeline=timeline or "",
        file_type=normalized_type,
        extensions=normalized_extensions,
        folder=_normalize_directory_path(folder),
        allowed_folders_restricted=bool(allowed_folders_restricted),
        allowed_folders=norm_allowed,
    )


def _escape_like(value: str) -> str:
    """Escape SQLite LIKE wildcard characters (\\, %, _) for ESCAPE '\\'."""
    return (value or "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _normalized_relpath_sql(column: str = "f.relative_path") -> str:
    alt_sep = "/" if os.sep == "\\" else "\\"
    return f"replace({column}, char({ord(alt_sep)}), char({ord(os.sep)}))"


def _match_sql(
    spec: TagQuerySpec, *, include_excluded: bool = True,
) -> tuple[str, tuple[object, ...]]:
    predicate, policy_params = _source_filter_sql(spec.source, "ft", spec.policy)
    clauses = [f"({predicate})"]
    if include_excluded:
        clauses.append("f.is_excluded=0")
    params: list[object] = list(policy_params)
    if spec.file_type:
        clauses.append("f.file_type=?")
        params.append(spec.file_type)
    if spec.extensions:
        clauses.append("f.extension IN (%s)" % ",".join("?" * len(spec.extensions)))
        params.extend(spec.extensions)
    if spec.folder:
        lower, upper = folder_range_pattern(spec.folder, sep=os.sep)
        norm_rel = _normalized_relpath_sql("f.relative_path")
        clauses.append(f"{norm_rel}>=? AND {norm_rel}<?")
        params.extend((lower, upper))
    if spec.allowed_folders_restricted:
        if not spec.allowed_folders:
            clauses.append("1=0")
        else:
            norm_rel = _normalized_relpath_sql("f.relative_path")
            or_parts = []
            for af in spec.allowed_folders:
                lo, hi = folder_range_pattern(af, sep=os.sep)
                or_parts.append(f"({norm_rel}>=? AND {norm_rel}<?)")
                params.extend((lo, hi))
            clauses.append("(" + " OR ".join(or_parts) + ")")
    timeline_sql, timeline_params = timeline_conditions(spec.timeline)
    if timeline_sql:
        clauses.append(timeline_sql)
        params.extend(timeline_params)
    return " AND ".join(clauses), tuple(params)


def _normalize_directory_path(parent_path: str | None) -> str:
    """Normalize a relative directory path without resolving it on disk."""
    if parent_path is None:
        return ""
    if not isinstance(parent_path, str):
        raise ValueError("directory path must be a string")
    normalized = parent_path.replace("/", os.sep).replace("\\", os.sep)
    if normalized.startswith(os.sep):
        raise ValueError("directory path must stay relative")
    raw_parts = normalized.split(os.sep)
    if any(part == ".." for part in raw_parts):
        raise ValueError("directory path must stay relative")
    parts = [part for part in raw_parts if part and part != "."]
    if not parts:
        return ""
    return os.sep.join(parts)


def _with_fenced_connection(
    spec: TagQuerySpec, query: Callable[[object, str, str, tuple[object, ...]], _T]
):
    def execute(use_aggregate: bool):
        if use_aggregate:
            path = tag_store.tag_aggregate_path()
            table = "aggregate_file_tags"
            tag_clause = "ft.store_source=? AND ft.source_tag_id=?"
            tag_params: tuple[object, ...] = (spec.source, spec.tag_id)
        else:
            path = tag_store.tag_store_path(spec.source)
            table = "file_tags"
            tag_clause = "ft.tag_id=?"
            tag_params = (spec.tag_id,)
        connection = _read_only_connection(path)
        try:
            _attach_files(connection)
            file_columns = {
                row[1] for row in connection.execute(
                    "PRAGMA live_files.table_info('files')"
                ).fetchall()
            }
            where_sql, filter_params = _match_sql(
                spec, include_excluded="is_excluded" in file_columns
            )
            where_sql = f"{tag_clause} AND {where_sql}"
            return query(connection, table, where_sql, (*tag_params, *filter_params))
        finally:
            connection.close()

    return read_bounded_view_snapshot(execute)


def _index_tag_page(
    spec: TagQuerySpec, *, page: int, per_page: int, cursor: int | None,
) -> dict | None:
    """Serve a tag page from the derived directory index when it is usable."""
    if spec.allowed_folders_restricted:
        return None
    try:
        from services import tag_directory_index
    except Exception:
        return None
    if Path(tag_store.tag_aggregate_path()).is_file():
        return None
    try:
        result = tag_directory_index.read_tag_page(
            spec, page=page, per_page=per_page, cursor=cursor,
        )
    except Exception:
        logger.debug("derived index tag page unavailable", exc_info=True)
        return None
    if result is None:
        return None
    payload, _revision = result
    return payload


def query_tag_page(
    spec: TagQuerySpec, *, page: int, per_page: int, cursor: int | None,
) -> tuple[dict, TagViewToken]:
    indexed = _index_tag_page(spec, page=page, per_page=per_page, cursor=cursor)
    if indexed is not None:
        return indexed, read_tag_view_revision()

    def query(connection, table, where_sql, params):
        page_where = where_sql
        page_params = list(params)
        if cursor is not None:
            page_where += " AND ft.file_id>?"
            page_params.append(int(cursor))
        sql = (
            f"SELECT DISTINCT ft.file_id FROM {table} ft "
            "JOIN live_files.files f ON f.id=ft.file_id "
            f"WHERE {page_where} ORDER BY ft.file_id LIMIT ?"
        )
        page_params.append(per_page + 1)
        if cursor is None:
            sql += " OFFSET ?"
            page_params.append((page - 1) * per_page)
        rows = connection.execute(sql, tuple(page_params)).fetchall()
        has_more = len(rows) > per_page
        ids = [int(row[0]) for row in rows[:per_page]]
        return {
            "ids": ids,
            "has_more": has_more,
            "next_cursor": ids[-1] if has_more and ids else None,
        }

    return _with_fenced_connection(spec, query)


def _index_tag_total(spec: TagQuerySpec) -> int | None:
    """Serve the exact total from the derived directory index when usable."""
    if spec.allowed_folders_restricted:
        return None
    try:
        from services import tag_directory_index
    except Exception:
        return None
    if Path(tag_store.tag_aggregate_path()).is_file():
        return None
    try:
        return tag_directory_index.read_tag_total(spec)
    except Exception:
        logger.debug("derived index tag total unavailable", exc_info=True)
        return None


def query_tag_total(spec: TagQuerySpec) -> tuple[int, TagViewToken]:
    indexed = _index_tag_total(spec)
    if indexed is not None:
        return int(indexed), read_tag_view_revision()

    def query(connection, table, where_sql, params):
        row = connection.execute(
            "SELECT COUNT(*) FROM ("
            f"SELECT DISTINCT ft.file_id FROM {table} ft "
            "JOIN live_files.files f ON f.id=ft.file_id "
            f"WHERE {where_sql})",
            params,
        ).fetchone()
        return int(row[0] if row else 0)

    return _with_fenced_connection(spec, query)


def _index_tag_months(spec: TagQuerySpec) -> list[tuple] | None:
    """Month buckets from the persisted directory index when it is usable.

    The published index carries month_key inside its covering filter index, so
    one grouped read answers the tag timeline without touching the multi-
    gigabyte tag store or joining files.db per member row.
    """
    if spec.allowed_folders_restricted:
        return None
    try:
        from services import tag_directory_index
    except Exception:
        return None
    if Path(tag_store.tag_aggregate_path()).is_file():
        return None
    try:
        result = tag_directory_index.read_tag_months(spec)
    except Exception:
        logger.debug("derived index tag months unavailable", exc_info=True)
        return None
    if result is None:
        return None
    rows, _revision = result
    # month_key is 'YYYY-MM' / 'unknown' / 'invalid'; the live strftime path
    # groups NULL together with unparsable timestamps, so both map to the
    # unknown bucket to keep the two paths equivalent.
    normalized: list[tuple] = []
    for month_key, count in rows:
        text = str(month_key)
        if len(text) == 7 and text[4] == "-":
            normalized.append((text[:4], text[5:], int(count)))
        else:
            normalized.append((None, None, int(count)))
    return normalized


def query_tag_timeline_rows(spec: TagQuerySpec) -> list[tuple]:
    """Return the tag month buckets (derived index first, live join fallback)."""
    indexed = _index_tag_months(spec)
    if indexed is not None:
        return indexed
    rows, _token = query_tag_timeline(spec)
    return rows


def query_tag_timeline(spec: TagQuerySpec) -> tuple[list[tuple], TagViewToken]:
    def query(connection, table, where_sql, params):
        return connection.execute(
            "WITH matched AS ("
            f"SELECT DISTINCT ft.file_id,f.modified_time FROM {table} ft "
            "JOIN live_files.files f ON f.id=ft.file_id "
            f"WHERE {where_sql}) "
            "SELECT strftime('%Y',modified_time),strftime('%m',modified_time),COUNT(*) "
            "FROM matched GROUP BY 1,2",
            params,
        ).fetchall()

    return _with_fenced_connection(spec, query)


def query_tag_directory_children(
    spec: TagQuerySpec, *, parent_path: str = "",
) -> tuple[list[tuple[str, int, bool]], TagViewToken]:
    """Return exact matching direct child directories for one tag subtree.

    The query aggregates only the requested parent level.  It never materializes
    the tag's complete file-id set, so very large tags remain bounded at the API
    and browser layers.
    """
    normalized = _normalize_directory_path(parent_path)
    lower, upper = folder_range_pattern(normalized, sep=os.sep)
    # The root query covers every relative path; nested queries use the
    # existing half-open directory range and never match a sibling prefix.
    prefix_len = len(normalized) + (1 if normalized else 0)
    separator = f"char({ord(os.sep)})"
    norm_rel = _normalized_relpath_sql("f.relative_path")
    suffix = f"substr({norm_rel}, {prefix_len + 1})"
    child_name = (
        f"CASE WHEN instr({suffix}, {separator}) > 0 "
        f"THEN substr({suffix}, 1, instr({suffix}, {separator}) - 1) "
        "ELSE '' END"
    )
    first_separator = f"instr({suffix}, {separator})"
    remaining = f"substr({suffix}, {first_separator} + 1)"
    has_children = (
        f"CASE WHEN instr({remaining}, {separator}) > 0 THEN 1 ELSE 0 END"
    )
    # Model source stores enforce UNIQUE(file_id, tag_id, source); user tags
    # may contain both user and llm rows for one file and must stay DISTINCT.
    count_expr = (
        "COUNT(*)"
        if spec.source in {"wd", "ram", "scene"}
        else "COUNT(DISTINCT ft.file_id)"
    )

    def query(connection, table, where_sql, params):
        query_params = list(params)
        range_sql = ""
        if normalized:
            range_sql = f" AND {norm_rel}>=? AND {norm_rel}<?"
            query_params.extend((lower, upper))
        sql = (
            f"SELECT {child_name} AS child_name, {count_expr} AS file_count, "
            f"MAX({has_children}) AS has_children "
            f"FROM {table} ft JOIN live_files.files f ON f.id=ft.file_id "
            f"WHERE {where_sql}{range_sql} "
            "GROUP BY child_name HAVING child_name<>'' "
            "ORDER BY file_count DESC, child_name ASC"
        )
        rows = connection.execute(sql, tuple(query_params)).fetchall()
        return [
            (str(row[0]), int(row[1] or 0), bool(row[2]))
            for row in rows
        ]

    return _with_fenced_connection(spec, query)


async def get_tag_page(
    spec: TagQuerySpec, *, page: int, per_page: int, cursor: int | None,
):
    current = await run_page_read(read_tag_view_revision)
    key = (
        *spec.cache_key,
        int(page),
        int(per_page),
        None if cursor is None else int(cursor),
        current.cache_identity,
    )
    cached = _cache_get(_page_cache, key)
    if cached is not None:
        payload, token = cached
        return payload, token, True

    payload, token = await _singleflight(
        _page_inflight,
        key,
        _PAGE_EXECUTOR,
        partial(query_tag_page, spec, page=page, per_page=per_page, cursor=cursor),
        lambda result: _cache_put(
            _page_cache, (*key[:-1], result[1].cache_identity), result
        ),
    )
    stored_key = (*key[:-1], token.cache_identity)
    _cache_put(_page_cache, stored_key, (payload, token))
    return payload, token, False


# Exact totals are expensive (tens of seconds on very large tags), so the
# last computed value is persisted per profile and reused across restarts.
# Entries are keyed by the tag-view identity, so a data change simply misses.
_TOTAL_STORE_LIMIT = 500
_total_store_lock = threading.RLock()
_total_store_state: dict[str, object] = {"path": None, "data": None}


def _total_store_path() -> Path:
    import config

    return Path(config.DATABASE_DIR) / ("%s_tag_totals.json" % config.DATABASE_PROFILE)


def _total_store_key(key: tuple) -> str:
    return "|".join(str(part) for part in key)


def _total_store_locked() -> dict:
    path = _total_store_path()
    if _total_store_state.get("path") != str(path) or _total_store_state.get("data") is None:
        data: dict = {}
        try:
            if path.is_file():
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = {str(k): v for k, v in loaded.items()}
        except Exception:
            data = {}
        _total_store_state["path"] = str(path)
        _total_store_state["data"] = data
    return _total_store_state["data"]  # type: ignore[return-value]


def _total_store() -> dict:
    with _total_store_lock:
        return dict(_total_store_locked())


def _total_store_get(key: tuple) -> int | None:
    with _total_store_lock:
        entry = _total_store_locked().get(_total_store_key(key))
    if not isinstance(entry, list) or not entry:
        return None
    try:
        return int(entry[0])
    except (TypeError, ValueError):
        return None


def _total_store_put(key: tuple, total: int) -> None:
    with _total_store_lock:
        data = _total_store_locked()
        data[_total_store_key(key)] = [int(total)]
        while len(data) > _TOTAL_STORE_LIMIT:
            data.pop(next(iter(data)))
        serialized = json.dumps(data, ensure_ascii=False)
        path = _total_store_path()
        tmp = path.with_name(
            f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(serialized, encoding="utf-8")
            os.replace(tmp, path)
        except Exception:
            logger.debug("tag total store write failed", exc_info=True)
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass


def cached_tag_total(spec: TagQuerySpec, token: TagViewToken):
    cached = _cache_get(_total_cache, (*spec.cache_key, token.cache_identity))
    if cached is None:
        return None
    return int(cached[0])


def _logical_tag_generation() -> str:
    """Generation for tag totals that survives unrelated files.db writes.

    Tag membership is covered by the four source generations and the file set by
    the scan generation, so a saved search history or a thumbnail write no longer
    forces a fresh multi-million-row count.
    """
    from services import tag_store, view_cache

    try:
        generations = tag_store.read_all_tag_store_generations()
    except Exception:
        return ""
    return "%s|%s" % (
        view_cache.scan_generation(),
        "-".join(str(value) for value in generations),
    )


async def get_tag_total(spec: TagQuerySpec):
    current = await run_page_read(read_tag_view_revision)
    key = (*spec.cache_key, current.cache_identity)
    cached = _cache_get(_total_cache, key)
    if cached is not None:
        total, token = cached
        return int(total), token, True

    logical_generation = await run_page_read(_logical_tag_generation)
    logical_key = "tag-total|" + "|".join(str(part) for part in spec.cache_key)
    if logical_generation:
        entry = await run_page_read(lambda: view_cache.load(logical_key))
        if entry is not None and entry[2] == logical_generation:
            value = (entry[0] or {}).get("total")
            if value is not None:
                total = int(value)
                _cache_put(_total_cache, key, (total, current))
                return total, current, True

    stored = _total_store_get(key)
    if stored is not None:
        _cache_put(_total_cache, key, (stored, current))
        return int(stored), current, True

    total, token = await _singleflight(
        _total_inflight,
        key,
        _HEAVY_EXECUTOR,
        partial(query_tag_total, spec),
        lambda result: _cache_put(
            _total_cache,
            (*spec.cache_key, result[1].cache_identity),
            (int(result[0]), result[1]),
        ),
    )
    _total_store_put((*spec.cache_key, token.cache_identity), int(total))
    _cache_put(_total_cache, (*spec.cache_key, token.cache_identity), (int(total), token))
    if logical_generation:
        await run_page_read(
            lambda: view_cache.store(logical_key, logical_generation, {"total": int(total)})
        )
    return int(total), token, False


def _timeline_store_key(spec: TagQuerySpec) -> str:
    return "tag-months|" + "|".join(str(part) for part in spec.cache_key)


async def get_tag_timeline_rows(spec: TagQuerySpec):
    current = await run_page_read(read_tag_view_revision)
    key = (*spec.cache_key, current.cache_identity)
    cached = _cache_get(_timeline_cache, key)
    if cached is not None:
        rows, token = cached
        return rows, token, True

    # Month buckets are tiny and stable, so the last result is persisted per
    # profile: a tag view opened once stays instant across restarts while a
    # changed generation simply recomputes in the background.
    stored_key = _timeline_store_key(spec)
    payload, state = await run_page_read(
        lambda: view_cache.get_or_compute(
            stored_key,
            current.cache_identity,
            partial(query_tag_timeline_rows, spec),
            ttl=_CACHE_TTL,
            schedule=lambda function: _REFRESH_EXECUTOR.submit(function),
        )
    )
    rows = [tuple(row) for row in payload]
    _cache_put(_timeline_cache, key, (rows, current))
    return rows, current, state == "fresh"


async def get_tag_directory_children(
    spec: TagQuerySpec, *, parent_path: str = "",
):
    normalized = _normalize_directory_path(parent_path)
    # A published persistent index is the primary path.  Its revision check
    # reads only compact logical generation rows, never the multi-gigabyte
    # source tag rows.  If no current index exists, retain the exact fenced
    # live-query fallback while the automatic builder catches up.
    if not spec.allowed_folders_restricted:
        try:
            from services import tag_directory_index

            index_revision = await run_page_read(tag_directory_index.current_revision)
        except Exception as exc:
            logger.debug("tag directory index revision unavailable: %s", exc)
            index_revision = None
    else:
        index_revision = None
    if index_revision:
        index_key = (*spec.cache_key, "directory-index", normalized, index_revision)
        cached = _cache_get(_directory_cache, index_key)
        if cached is not None:
            rows, token = cached
            return rows, token, True
        try:
            indexed = await tag_directory_index.read_children_async(
                spec, parent_path=normalized,
            )
        except Exception as exc:
            logger.warning("tag directory index read failed; using live fallback: %s", exc)
            indexed = None
        if indexed is not None:
            rows, token = indexed
            _cache_put(_directory_cache, index_key, (rows, token))
            return rows, token, False

    current = await run_page_read(read_tag_view_revision)
    key = (*spec.cache_key, "directory", normalized, current.cache_identity)
    cached = _cache_get(_directory_cache, key)
    if cached is not None:
        rows, token = cached
        return rows, token, True

    rows, token = await _singleflight(
        _directory_inflight,
        key,
        _DIRECTORY_EXECUTOR,
        partial(query_tag_directory_children, spec, parent_path=normalized),
        lambda result: _cache_put(
            _directory_cache,
            (*key[:-1], result[1].cache_identity),
            result,
        ),
    )
    _cache_put(
        _directory_cache,
        (*key[:-1], token.cache_identity),
        (rows, token),
    )
    return rows, token, False


def heavy_call(function: Callable, /, *args, **kwargs):
    return run_heavy_read(partial(function, *args, **kwargs))
