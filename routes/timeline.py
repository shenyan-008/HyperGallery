"""时间线路由（异步 + 目录边界修复 + 异常日期过滤 + 内存缓存）

支持维度：folder（目录）/ tag（标签）/ person_id（人物）/ favorite（收藏）。
标签与人物跨库统计：SQLite ATTACH + JOIN（复用 tag_aggregate 的 attach 基建）。
"""
import asyncio
from collections import OrderedDict
import concurrent.futures
import logging
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import extract, func, select, text

from models.database import get_db, File, sqlite_readonly_uri
from services import view_cache
from services.security import folder_like_pattern, folder_range_pattern
from services.guest_access import (
    filter_file_ids_by_guest_scope_sync,
    get_allowed_tag_file_ids,
    get_current_guest_policy,
    guest_cache_scope_prefix,
    is_tag_key_allowed_for_guest,
    raw_sql_folder_condition,
)
from services.tag_aggregate import TagAggregateConfigurationError, TagViewChanging
from services.tag_query import (
    build_tag_query_spec,
    get_tag_timeline_rows,
    heavy_call,
)

logger = logging.getLogger(__name__)

timeline_router = APIRouter(prefix="/api", tags=["timeline"])

# ──────── 内存缓存（与 gallery_cache 同策略，LRU 上限防无限增长）────────
_timeline_cache: OrderedDict[str, tuple[dict, float]] = OrderedDict()
_TIMELINE_CACHE_LIMIT = 256
TIMELINE_CACHE_TTL = 600  # 10 分钟
_CHUNK_SIZE = 500


def _timeline_cache_get(key: str):
    cached = _timeline_cache.get(key)
    if cached is None:
        return None
    data, ts = cached
    if time.time() - ts < TIMELINE_CACHE_TTL:
        _timeline_cache.move_to_end(key)
        return data
    _timeline_cache.pop(key, None)
    return None


def _timeline_cache_put(key: str, data: dict) -> None:
    _timeline_cache[key] = (data, time.time())
    _timeline_cache.move_to_end(key)
    while len(_timeline_cache) > _TIMELINE_CACHE_LIMIT:
        _timeline_cache.popitem(last=False)


def invalidate_timeline_cache():
    """清除时间线缓存（扫描/更新后调用）"""
    _timeline_cache.clear()
    from services.tag_query import invalidate_tag_query_cache
    invalidate_tag_query_cache()
    logger.info("时间线缓存已清除")


def _build_timeline(rows, null_count):
    """rows: [(year_str|None, month_str|None, count)] → 标准 timeline 响应。"""
    timeline = {}
    for year, month, count in rows:
        if year is None or month is None or (int(year) == 0 and int(month) == 0):
            null_count += int(count)
            continue
        timeline.setdefault(int(year), []).append({
            'month': int(month),
            'count': count,
        })
    result_list = [
        {'year': y, 'months': sorted(timeline[y], key=lambda x: x['month'], reverse=True)}
        for y in sorted(timeline.keys(), reverse=True)
    ]
    if null_count > 0:
        result_list.append({'year': 0, 'months': [{'month': 0, 'count': null_count}]})
    return {'timeline': result_list}


# Background refreshes for stale view entries stay off the request path and are
# bounded, so a burst of view switches cannot pile up disk reads.
_timeline_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="timeline-refresh",
)


def _schedule_timeline_refresh(function) -> None:
    _timeline_executor.submit(function)


def _files_connection() -> sqlite3.Connection:
    import config

    connection = sqlite3.connect(
        sqlite_readonly_uri(config.DATABASE_PATH),
        uri=True,
        timeout=60,
    )
    connection.execute("PRAGMA busy_timeout=60000")
    connection.execute("PRAGMA query_only=ON")
    return connection


def _normalize_extensions(extensions: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        e.strip().lower() for e in (extensions or "").split(",") if e.strip()
    ))


def _media_filter_sql(file_type: str = "", extensions: str = "") -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    if file_type in ("image", "video"):
        clauses.append("file_type=?")
        params.append(file_type)
    ext_list = _normalize_extensions(extensions)
    if ext_list:
        ph = ",".join("?" * len(ext_list))
        clauses.append(f"extension IN ({ph})")
        params.extend(ext_list)
    if not clauses:
        return "", []
    return " AND " + " AND ".join(clauses), params


def _month_buckets(rows, *, current_year: int | None = None, null_count: int = 0):
    """Normalize substr(modified_time,1,7) buckets into _build_timeline rows.

    Mirrors the previous strftime semantics: unparsable timestamps collapse into
    the unknown bucket, and (folder views only) years outside 1970..current are
    dropped exactly like the old WHERE clause did.
    """
    normalized = []
    for month_key, count in rows:
        text = str(month_key or "")
        parsed = (
            len(text) >= 7
            and text[4] == "-"
            and text[:4].isdigit()
            and text[5:7].isdigit()
        )
        if parsed:
            year = int(text[:4])
            month = int(text[5:7])
            if 1 <= month <= 12 and 1970 <= year <= (current_year or 9999):
                normalized.append((str(year), text[5:7], int(count)))
                continue
            if current_year is not None:
                # Folder views previously filtered these rows out entirely.
                continue
        elif current_year is not None:
            # strftime() returned NULL for these, so the old WHERE clause
            # dropped them instead of bucketing them as unknown.
            continue
        null_count += int(count)
    return normalized, null_count


@timeline_router.get("/timeline")
async def get_timeline(
    folder: str = Query(''),
    tag: str = Query(''),
    person_id: int = Query(None),
    favorite: int = Query(0),
    file_type: str = Query(''),
    extensions: str = Query(''),
    wd_min: str = Query('0.75'),
    ram_min: str = Query('0.75'),
    scene_top_k: str = Query('5'),
):
    """时间线数据 API，按年/月分组（内存缓存 → 命中时 <1ms）"""
    if person_id is not None and person_id <= 0:
        raise HTTPException(status_code=400, detail="invalid person_id")
    if file_type and file_type not in ('image', 'video'):
        raise HTTPException(status_code=400, detail="invalid file_type")

    guest_policy = get_current_guest_policy()
    if guest_policy is not None:
        if not guest_policy.can_area("timeline"):
            raise HTTPException(status_code=403, detail="管理员未开放时间线区域")
        if folder and not guest_policy.can_area("folders"):
            raise HTTPException(status_code=403, detail="管理员未开放文件目录区域")
        if tag and not is_tag_key_allowed_for_guest(guest_policy, tag):
            raise HTTPException(status_code=403, detail="访客无权访问该标签")
        if person_id and not guest_policy.can_area("persons"):
            raise HTTPException(status_code=403, detail="管理员未开放人物区域")
        if favorite and not guest_policy.can_area("favorites"):
            raise HTTPException(status_code=403, detail="管理员未开放收藏夹区域")
        if (
            not tag
            and not person_id
            and not favorite
            and not guest_policy.can_area("folders")
            and not guest_policy.is_favorites_only_file_scope
        ):
            raise HTTPException(status_code=403, detail="管理员未开放全部图库目录浏览")

    scope_prefix = guest_cache_scope_prefix(guest_policy)
    cache_key = f"{scope_prefix}{folder}|{tag}|{person_id}|{favorite}|{file_type}|{extensions}"
    if not tag:
        cached = _timeline_cache_get(cache_key)
        if cached is not None:
            return cached

    try:
        if tag:
            response = await _timeline_for_tag(
                tag, file_type, extensions, wd_min, ram_min, scene_top_k,
                folder=folder,
                guest_policy=guest_policy,
            )
        elif person_id:
            response = await _timeline_for_person(
                person_id, file_type=file_type, extensions=extensions,
                guest_policy=guest_policy,
            )
        elif favorite:
            response = await _timeline_for_favorite(
                file_type=file_type, extensions=extensions,
                guest_policy=guest_policy,
            )
        else:
            response = await _timeline_for_folder(
                folder, file_type=file_type, extensions=extensions,
                guest_policy=guest_policy,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not tag:
        _timeline_cache_put(cache_key, response)
    return response


async def _timeline_for_folder(
    folder: str, file_type: str = "", extensions: str = "",
    *, guest_policy=None,
):
    """目录视图时间线（全局无筛选走 timeline_stats 预计算表，其余走覆盖索引 + 派生缓存）"""
    ext_list = _normalize_extensions(extensions)
    if (
        (guest_policy is None or not guest_policy.has_any_file_restriction)
        and not folder
        and not file_type
        and not ext_list
    ):
        async with get_db() as session:
            has_files = (
                await session.execute(
                    select(File.id).where(File.is_excluded == 0).limit(1)
                )
            ).scalar()
            if has_files:
                stats_rows = (await session.execute(text("""
                    SELECT year, month, file_count
                    FROM timeline_stats
                    ORDER BY year DESC, month DESC
                """))).all()
                if stats_rows:
                    return _build_timeline(
                        [(y, m, c) for y, m, c in stats_rows],
                        0,
                    )
    return await heavy_call(_folder_timeline_cached, folder, file_type, extensions, guest_policy=guest_policy)


def _folder_scope(
    folder: str, file_type: str = "", extensions: str = "",
    *, guest_policy=None,
) -> tuple[bool, str, list]:
    """目录子树的 SQL 约束；始终过滤 is_excluded=0 并支持 file_type/extensions/访客范围。"""
    always_empty, folder_sql, folder_params = raw_sql_folder_condition(guest_policy, folder)
    if always_empty:
        return True, "", []
    sql = " AND is_excluded=0"
    params: list = []
    if guest_policy is not None and guest_policy.is_favorites_only_file_scope:
        sql += " AND is_favorite=1"
    if folder_sql:
        sql += f" AND {folder_sql}"
        params.extend(folder_params)
    media_sql, media_params = _media_filter_sql(file_type, extensions)
    sql += media_sql
    params.extend(media_params)
    return False, sql, params


def _folder_timeline_live(
    folder: str, file_type: str = "", extensions: str = "",
    *, guest_policy=None,
) -> dict:
    """一个目录子树的月度计数。"""
    current_year = datetime.now().year
    always_empty, scope_sql, params = _folder_scope(folder, file_type, extensions, guest_policy=guest_policy)
    if always_empty:
        return {'timeline': []}
    tag_ids = get_allowed_tag_file_ids(guest_policy) if guest_policy and guest_policy.has_tag_restriction else None
    if tag_ids is not None and not tag_ids:
        return {'timeline': []}

    connection = _files_connection()
    try:
        if tag_ids is None:
            rows = connection.execute(
                "SELECT substr(modified_time,1,7), COUNT(*) FROM files "
                "WHERE modified_time IS NOT NULL" + scope_sql + " GROUP BY 1",
                tuple(params),
            ).fetchall()
            null_count = int(connection.execute(
                "SELECT COUNT(*) FROM files WHERE modified_time IS NULL" + scope_sql,
                tuple(params),
            ).fetchone()[0])
        else:
            bucket_counts: dict[str, int] = {}
            null_count = 0
            id_list = sorted(tag_ids)
            for start in range(0, len(id_list), _CHUNK_SIZE):
                chunk = id_list[start:start + _CHUNK_SIZE]
                ph = ",".join("?" * len(chunk))
                chunk_rows = connection.execute(
                    f"SELECT substr(modified_time,1,7), COUNT(*) FROM files "
                    f"WHERE modified_time IS NOT NULL{scope_sql} AND id IN ({ph}) GROUP BY 1",
                    (*params, *chunk),
                ).fetchall()
                for mkey, cnt in chunk_rows:
                    bucket_counts[str(mkey)] = bucket_counts.get(str(mkey), 0) + int(cnt)
                null_count += int(connection.execute(
                    f"SELECT COUNT(*) FROM files WHERE modified_time IS NULL{scope_sql} AND id IN ({ph})",
                    (*params, *chunk),
                ).fetchone()[0])
            rows = list(bucket_counts.items())
    finally:
        connection.close()
    normalized, null_count = _month_buckets(
        rows, current_year=current_year, null_count=null_count,
    )
    return _build_timeline(normalized, null_count)


def _folder_timeline_cached(
    folder: str, file_type: str = "", extensions: str = "",
    *, guest_policy=None,
) -> dict:
    ext_list = _normalize_extensions(extensions)
    scope_prefix = guest_cache_scope_prefix(guest_policy)
    if not file_type and not ext_list:
        cache_key = "%sfolder-months|%s" % (scope_prefix, folder)
    else:
        cache_key = "%sfolder-months|%s|%s|%s" % (scope_prefix, folder, file_type, ",".join(ext_list))
    payload, _state = view_cache.get_or_compute(
        cache_key,
        view_cache.scan_generation(),
        lambda: _folder_timeline_live(folder, file_type, extensions, guest_policy=guest_policy),
        ttl=TIMELINE_CACHE_TTL,
        schedule=_schedule_timeline_refresh,
    )
    return payload


def _attached_connection(db_path: str):
    """Compatibility helper for callers that inject a cross-database reader."""
    from services.tag_aggregate import _attach_files, _read_only_connection

    connection = _read_only_connection(db_path)
    _attach_files(connection)
    return connection


async def _timeline_for_tag(
    tag_key: str, file_type: str = "", extensions: str = "",
    wd_min: str = "0.75", ram_min: str = "0.75", scene_top_k: str = "5",
    *, folder: str = "", guest_policy=None,
):
    """标签视图时间线：在受限线程中执行只读跨库聚合。"""
    from routes.tags import parse_tag_key, _tag_filter_policy

    # 保留统一的 canonical-key 校验；具体 SQL 由 tag_query 构造，避免
    # gallery 与 timeline 的过滤条件逐渐分叉。
    try:
        parse_tag_key(tag_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    policy = _tag_filter_policy(wd_min, ram_min, scene_top_k)
    try:
        spec = build_tag_query_spec(
            tag_key, policy, file_type=file_type, extensions=extensions,
            folder=folder,
            allowed_folders_restricted=bool(guest_policy and guest_policy.has_folder_restriction),
            allowed_folders=(guest_policy.allowed_folders if guest_policy and guest_policy.has_folder_restriction else ()),
        )
        rows, _token, _cached = await get_tag_timeline_rows(spec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (TagViewChanging, TagAggregateConfigurationError) as exc:
        if isinstance(exc, TagViewChanging):
            raise HTTPException(status_code=503, detail="tag_view_changing") from exc
        raise HTTPException(status_code=503, detail="tag_aggregate_unavailable") from exc
    # NULL is present as one grouped row and _build_timeline turns it into one
    # unknown bucket.  There is deliberately no second NULL COUNT query.
    return _build_timeline(rows, 0)


async def _timeline_for_person(
    person_id: int, file_type: str = "", extensions: str = "",
    *, guest_policy=None,
):
    """人物视图时间线：faces.db 查人物文件 → files.db 按月聚合"""
    from models.database import get_faces_db, Face, Person

    async with get_faces_db() as face_session:
        if guest_policy is not None:
            person = await face_session.get(Person, person_id)
            if not person or person.is_hidden:
                return {'timeline': []}
        result = await face_session.execute(
            select(Face.file_id).where(Face.person_id == person_id).distinct()
        )
        file_ids = [row[0] for row in result.all()]
    if guest_policy is not None and file_ids and guest_policy.has_any_file_restriction:
        file_ids = await asyncio.to_thread(filter_file_ids_by_guest_scope_sync, guest_policy, file_ids)
    if not file_ids:
        return {'timeline': []}

    ext_list = _normalize_extensions(extensions)
    scope_prefix = guest_cache_scope_prefix(guest_policy)
    if not file_type and not ext_list:
        cache_key = "%sperson-months|%d" % (scope_prefix, int(person_id))
    else:
        cache_key = "%sperson-months|%d|%s|%s" % (scope_prefix, int(person_id), file_type, ",".join(ext_list))

    payload, _state = await heavy_call(
        view_cache.get_or_compute,
        cache_key,
        view_cache.scan_generation(),
        lambda: _timeline_for_person_ids(file_ids, file_type=file_type, extensions=extensions),
        ttl=TIMELINE_CACHE_TTL,
        schedule=_schedule_timeline_refresh,
    )
    return payload


def _timeline_for_person_ids(file_ids, file_type: str = "", extensions: str = ""):
    media_sql, media_params = _media_filter_sql(file_type, extensions)
    con = _files_connection()
    try:
        rows = []
        null = 0
        for i in range(0, len(file_ids), _CHUNK_SIZE):
            chunk = file_ids[i:i + _CHUNK_SIZE]
            ph = ",".join("?" * len(chunk))
            params = tuple(chunk) + tuple(media_params)
            rows.extend(con.execute(
                "SELECT strftime('%Y', modified_time), strftime('%m', modified_time) "
                f"FROM files WHERE is_excluded=0 AND id IN ({ph}) "
                f"AND modified_time IS NOT NULL{media_sql}",
                params,
            ).fetchall())
            null += con.execute(
                f"SELECT COUNT(*) FROM files WHERE is_excluded=0 AND id IN ({ph}) "
                f"AND modified_time IS NULL{media_sql}",
                params,
            ).fetchone()[0]
    finally:
        con.close()
    counted = {}
    for y, m in rows:
        counted[(y, m)] = counted.get((y, m), 0) + 1
    return _build_timeline(
        [(y, m, c) for (y, m), c in counted.items()],
        int(null),
    )


def _fetch_hinted(connection, hinted_sql: str, plain_sql: str, params: tuple = ()):
    """Prefer the hinted plan; fall back if the index is unavailable."""
    try:
        return connection.execute(hinted_sql, params).fetchall()
    except sqlite3.OperationalError:
        return connection.execute(plain_sql, params).fetchall()


def _favorite_timeline_live(file_type: str = "", extensions: str = "", *, guest_policy=None) -> dict:
    """收藏视图时间线。"""
    always_empty, folder_sql, folder_params = raw_sql_folder_condition(guest_policy, "")
    if always_empty:
        return {'timeline': []}
    tag_ids = get_allowed_tag_file_ids(guest_policy) if guest_policy and guest_policy.has_tag_restriction else None
    if tag_ids is not None and not tag_ids:
        return {'timeline': []}

    media_sql, media_params = _media_filter_sql(file_type, extensions)
    extra_sql = media_sql + (f" AND {folder_sql}" if folder_sql else "")
    params = tuple(media_params) + tuple(folder_params)
    connection = _files_connection()
    try:
        if tag_ids is None:
            rows = _fetch_hinted(
                connection,
                "SELECT substr(modified_time,1,7), COUNT(*) FROM files "
                "INDEXED BY ix_files_is_favorite "
                f"WHERE is_favorite=1 AND is_excluded=0 AND modified_time IS NOT NULL{extra_sql} GROUP BY 1",
                "SELECT substr(modified_time,1,7), COUNT(*) FROM files "
                f"WHERE is_favorite=1 AND is_excluded=0 AND modified_time IS NOT NULL{extra_sql} GROUP BY 1",
                params,
            )
            null = _fetch_hinted(
                connection,
                "SELECT COUNT(*) FROM files INDEXED BY ix_files_is_favorite "
                f"WHERE is_favorite=1 AND is_excluded=0 AND modified_time IS NULL{extra_sql}",
                "SELECT COUNT(*) FROM files "
                f"WHERE is_favorite=1 AND is_excluded=0 AND modified_time IS NULL{extra_sql}",
                params,
            )[0][0]
        else:
            bucket_counts: dict[str, int] = {}
            null = 0
            id_list = sorted(tag_ids)
            for start in range(0, len(id_list), _CHUNK_SIZE):
                chunk = id_list[start:start + _CHUNK_SIZE]
                ph = ",".join("?" * len(chunk))
                chunk_rows = connection.execute(
                    f"SELECT substr(modified_time,1,7), COUNT(*) FROM files "
                    f"WHERE is_favorite=1 AND is_excluded=0 AND modified_time IS NOT NULL{extra_sql} AND id IN ({ph}) GROUP BY 1",
                    (*params, *chunk),
                ).fetchall()
                for mkey, cnt in chunk_rows:
                    bucket_counts[str(mkey)] = bucket_counts.get(str(mkey), 0) + int(cnt)
                null += int(connection.execute(
                    f"SELECT COUNT(*) FROM files "
                    f"WHERE is_favorite=1 AND is_excluded=0 AND modified_time IS NULL{extra_sql} AND id IN ({ph})",
                    (*params, *chunk),
                ).fetchone()[0])
            rows = list(bucket_counts.items())
    finally:
        connection.close()
    normalized, null_count = _month_buckets(rows, null_count=int(null))
    return _build_timeline(normalized, null_count)


def _favorite_timeline_cached(file_type: str = "", extensions: str = "", *, guest_policy=None) -> dict:
    ext_list = _normalize_extensions(extensions)
    scope_prefix = guest_cache_scope_prefix(guest_policy)
    if not file_type and not ext_list:
        cache_key = "%sfavorite-months" % scope_prefix
    else:
        cache_key = "%sfavorite-months|%s|%s" % (scope_prefix, file_type, ",".join(ext_list))
    payload, _state = view_cache.get_or_compute(
        cache_key,
        view_cache.scan_generation(),
        lambda: _favorite_timeline_live(file_type, extensions, guest_policy=guest_policy),
        ttl=TIMELINE_CACHE_TTL,
        schedule=_schedule_timeline_refresh,
    )
    return payload


async def _timeline_for_favorite(file_type: str = "", extensions: str = "", *, guest_policy=None):
    return await heavy_call(_favorite_timeline_cached, file_type, extensions, guest_policy=guest_policy)
