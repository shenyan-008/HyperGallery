"""图库路由 — 全异步 + 路径安全 + 游标分页 + 类型/格式筛选"""
import asyncio
from collections import OrderedDict
import os
import hashlib
import json
import logging
import sqlite3
import threading
import concurrent.futures
import urllib.parse
import time as _time
from typing import Optional, List
from fastapi import APIRouter, Query, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from datetime import datetime

from sqlalchemy import or_, and_, func, select, text

from config import DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from models.database import get_db, File, sqlite_readonly_uri
from services import view_cache
from services.gallery_metadata import enrich_gallery_files_with_colors
from services.security import (
    safe_join,
    folder_like_pattern,
    folder_range_pattern,
    normalize_db_relpath,
    source_relative_path,
)
from services.guest_access import (
    assert_guest_can_access_file_record_sync,
    assert_guest_can_access_path_sync,
    filter_thumb_batch_paths_sync,
    folder_node_visibility,
    get_allowed_tag_file_ids,
    get_current_guest_policy,
    guest_cache_scope_prefix,
    is_tag_key_allowed_for_guest,
    raw_sql_folder_condition,
    sqlalchemy_folder_condition,
)
from services.tag_aggregate import TagAggregateConfigurationError, TagViewChanging
from services.tag_query import (
    build_tag_query_spec,
    cached_tag_total,
    get_tag_page,
    get_tag_total,
    invalidate_tag_query_cache,
)

logger = logging.getLogger(__name__)


def _timeline_filters(timeline: str):
    """把时间线选择编译成**可用索引**的半开区间过滤条件。

    旧写法 extract('year'/'month', modified_time) 是函数调用，SQLite 无法把条件下推到
    索引：EXPLAIN 只剩 (is_excluded=?)，要扫全部 452 万行做后置过滤 —— 实测同一 COUNT
    2027.7ms，接口冷态 3.2~4.5 秒（用户反馈「点时间线没有立刻切换」）。
    改成 modified_time 的半开区间后 EXPLAIN 变成 (is_excluded=? AND modified_time>? AND
    modified_time<?)，同一 COUNT 0.3ms。

    存储格式为 'YYYY-MM-DD HH:MM:SS'（空格分隔的文本），与 datetime 绑定值的字典序一致，
    因此可以直接比较；'unknown' 仍然按 IS NULL 处理。
    """
    filters = []
    for part in (timeline or "").split(","):
        part = part.strip()
        if part == "unknown":
            filters.append(File.modified_time.is_(None))
            continue
        pieces = part.split("-")
        if len(pieces) != 2:
            continue
        try:
            year = int(pieces[0])
            month = int(pieces[1])
        except (TypeError, ValueError):
            continue
        if not (1970 <= year <= 2100 and 1 <= month <= 12):
            continue
        start = datetime(year, month, 1)
        end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
        filters.append(and_(File.modified_time >= start, File.modified_time < end))
    return filters

gallery_router = APIRouter(prefix="/api", tags=["gallery"])


# ──────── 内存缓存：文件夹浏览即点即有（LRU 上限防内存无限增长） ────────
_gallery_cache: OrderedDict[str, tuple[dict, float]] = OrderedDict()
_tag_response_cache: OrderedDict[tuple, tuple[dict, float]] = OrderedDict()
_GALLERY_CACHE_LIMIT = 256
_TAG_RESPONSE_CACHE_LIMIT = 24
GALLERY_CACHE_TTL = 600  # 10 分钟
_CHUNK_SIZE = 500


def _chunked(values, size: int = _CHUNK_SIZE):
    items = list(values)
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _lru_cache_get(cache: OrderedDict, key, ttl: float):
    cached = cache.get(key)
    if cached is None:
        return None
    data, ts = cached
    if _time.time() - ts < ttl:
        cache.move_to_end(key)
        return data
    cache.pop(key, None)
    return None


def _lru_cache_put(cache: OrderedDict, key, data, limit: int) -> None:
    cache[key] = (data, _time.time())
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


async def _fetch_files_by_ids_chunked(session, ids: list[int], *, only_active: bool = True) -> list:
    if not ids:
        return []
    by_id = {}
    for chunk in _chunked(ids, _CHUNK_SIZE):
        stmt = select(File).where(File.id.in_(chunk))
        if only_active:
            stmt = stmt.where(File.is_excluded == 0)
        result = await session.execute(stmt)
        for item in result.scalars().all():
            by_id[item.id] = item
    return [by_id[fid] for fid in ids if fid in by_id]


def _sort_key_rows_sqlite_order(rows: list[tuple[int, object]], sort_by: str, sort_order: str) -> list[int]:
    """Order (id, sort_val) tuples identically to SQLite ORDER BY col ASC/DESC, id ASC/DESC."""
    if sort_by == 'id':
        rows.sort(key=lambda pair: pair[0], reverse=(sort_order == 'desc'))
        return [pair[0] for pair in rows]
    non_null = [pair for pair in rows if pair[1] is not None]
    nulls = [pair for pair in rows if pair[1] is None]
    if sort_order == 'desc':
        non_null.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
        nulls.sort(key=lambda pair: pair[0], reverse=True)
        ordered = non_null + nulls
    else:
        nulls.sort(key=lambda pair: pair[0])
        non_null.sort(key=lambda pair: (pair[1], pair[0]))
        ordered = nulls + non_null
    return [pair[0] for pair in ordered]


def _verify_single_thumbnail_update(conn, outcome, relative_path: str, label: str) -> None:
    """Fail closed when a single-file metadata UPDATE did not hit its row.

    Some SQLite drivers expose ``rowcount`` as ``-1`` for an UPDATE.  In that
    case, verify the authoritative row exists inside the same transaction
    before the caller can record a thumbnail signature or return success.
    """
    try:
        rowcount = int(getattr(outcome, "rowcount", -1))
    except (TypeError, ValueError):
        rowcount = -1
    if rowcount >= 0:
        if rowcount != 1:
            raise RuntimeError(
                f"{label} affected {rowcount} files; expected exactly one"
            )
        return

    found = conn.execute(
        text("SELECT COUNT(*) FROM files WHERE relative_path = :relative_path"),
        {"relative_path": relative_path},
    ).scalar_one()
    if int(found or 0) != 1:
        raise RuntimeError(f"{label} target row is missing: {relative_path}")


def invalidate_gallery_cache():
    """清除画廊缓存（扫描/更新后调用）"""
    _gallery_cache.clear()
    _tag_response_cache.clear()
    invalidate_tag_query_cache()


def _timeline_range(timeline: str):
    """Backward-compatible wrapper for the historical range helper."""
    from services.tag_query import timeline_range
    return timeline_range(timeline)


async def _person_file_ids(person_id: int):
    """faces.db 查人物关联的文件 id 列表。"""
    from models.database import get_faces_db, Face
    from sqlalchemy import select
    async with get_faces_db() as face_session:
        result = await face_session.execute(
            select(Face.file_id).where(Face.person_id == person_id).distinct()
        )
        return [row[0] for row in result.all()]


def _sanitize_gallery_files_for_guest(files_list: list[dict], policy) -> list[dict]:
    if policy is None or policy.can_area("favorites"):
        return files_list
    out = []
    for item in files_list:
        cloned = dict(item)
        cloned["is_favorite"] = 0
        out.append(cloned)
    return out


def _tag_query_spec(
    tag_key, timeline, file_type, extensions,
    wd_min="0.75", ram_min="0.75", scene_top_k="5", folder="",
    *, guest_policy=None,
):
    from routes.tags import _tag_filter_policy

    return build_tag_query_spec(
        tag_key,
        _tag_filter_policy(wd_min, ram_min, scene_top_k),
        timeline=timeline,
        file_type=file_type,
        extensions=extensions,
        folder=folder,
        allowed_folders_restricted=bool(guest_policy and guest_policy.has_folder_restriction),
        allowed_folders=(guest_policy.allowed_folders if guest_policy and guest_policy.has_folder_restriction else ()),
    )


def _tag_query_http_error(exc):
    if isinstance(exc, TagViewChanging):
        return HTTPException(status_code=503, detail="tag_view_changing")
    if isinstance(exc, TagAggregateConfigurationError):
        return HTTPException(status_code=503, detail="tag_aggregate_unavailable")
    return exc


async def _gallery_for_tag(
    tag_key, page, per_page, timeline, file_type, extensions,
    *, cursor=None, defer_total=False,
    wd_min="0.75", ram_min="0.75", scene_top_k="5", folder="",
    guest_policy=None,
):
    """Fetch one bounded tag page; an exact count is optional for first paint."""
    if guest_policy is not None and not is_tag_key_allowed_for_guest(guest_policy, tag_key):
        raise HTTPException(status_code=403, detail="访客无权访问该标签")
    try:
        spec = _tag_query_spec(
            tag_key, timeline, file_type, extensions,
            wd_min, ram_min, scene_top_k, folder,
            guest_policy=guest_policy,
        )
        page_data, token, _page_cached = await get_tag_page(
            spec, page=page, per_page=per_page, cursor=cursor,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (TagViewChanging, TagAggregateConfigurationError) as exc:
        raise _tag_query_http_error(exc) from exc

    total = cached_tag_total(spec, token)
    if not defer_total and total is None:
        try:
            total, _total_token, _total_cached = await get_tag_total(spec)
        except (TagViewChanging, TagAggregateConfigurationError) as exc:
            raise _tag_query_http_error(exc) from exc

    total_pages = (
        max(1, (int(total) + per_page - 1) // per_page)
        if total is not None else None
    )
    response_key = (
        guest_cache_scope_prefix(guest_policy),
        *spec.cache_key, int(page), int(per_page),
        None if cursor is None else int(cursor),
        token.cache_identity,
        None if total is None else int(total),
    )
    cached_response = _lru_cache_get(_tag_response_cache, response_key, GALLERY_CACHE_TTL)
    if cached_response is not None:
        return cached_response

    ids = page_data["ids"]
    rendered = []
    if ids:
        async with get_db() as session:
            files = await _fetch_files_by_ids_chunked(session, ids, only_active=True)
            rendered = await enrich_gallery_files_with_colors(
                [f.to_gallery_dict() for f in files]
            )
            rendered = _sanitize_gallery_files_for_guest(rendered, guest_policy)

    response = {
        'files': rendered,
        'total': int(total) if total is not None else None,
        'page': page,
        'per_page': per_page,
        'total_pages': total_pages,
        'total_pending': total is None,
        'has_more': bool(page_data["has_more"]),
        'next_cursor': page_data["next_cursor"],
    }
    _lru_cache_put(_tag_response_cache, response_key, response, _TAG_RESPONSE_CACHE_LIMIT)
    return response


# 派生缓存（统计/扩展名）刷新用的小线程池：后台刷新不占请求线程，
# 也不会因为连续切换视图而堆起大量磁盘读。
_gallery_refresh_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="gallery-refresh",
)

# 超过这个文件数的目录，SQLite 默认计划会退化成整表临时排序。
LARGE_FOLDER_FILE_COUNT = 20000


def _schedule_gallery_refresh(function) -> None:
    _gallery_refresh_executor.submit(function)


def _read_only_files_connection() -> sqlite3.Connection:
    import config

    connection = sqlite3.connect(
        sqlite_readonly_uri(config.DATABASE_PATH),
        uri=True,
        timeout=60,
    )
    connection.execute("PRAGMA busy_timeout=60000")
    connection.execute("PRAGMA query_only=ON")
    return connection


async def _folder_file_count(session, folder: str) -> int | None:
    """folders 表已有的递归文件数（微秒级），仅用于挑选排序计划。"""
    folder_norm = normalize_db_relpath(folder)
    if not folder_norm:
        return None
    try:
        result = await session.execute(
            text("SELECT file_count FROM folders WHERE path = :p"),
            {'p': folder_norm},
        )
        value = result.scalar()
    except Exception:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _indexed_by_sql(stmt, order_hint: str, order_sql: str, *, limit: int, offset: int):
    """Compile the id-only projection with an explicit INDEXED BY plan.

    SQLite does not honour SQLAlchemy hints, and INDEXED BY is only legal right
    after the table name, so the compiled statement gets the index injected into
    its FROM clause while ORDER BY/LIMIT/OFFSET are appended by hand.  The
    statement is executed through the driver (qmark style), so it is only used
    for single-table queries whose parameters are all scalars.  Returns None
    whenever the caller must keep the normal ORM path.
    """
    from sqlalchemy.dialects import sqlite as sqlite_dialect

    id_stmt = stmt.with_only_columns(File.id, maintain_column_froms=True).order_by(None)
    compiled = id_stmt.compile(dialect=sqlite_dialect.dialect())
    sql = str(compiled)
    positiontup = getattr(compiled, "positiontup", None)
    if sql.count("FROM files") != 1 or not positiontup:
        return None
    values = []
    for name in positiontup:
        value = compiled.params.get(name)
        if isinstance(value, (list, tuple, set)):
            # 展开型 IN 参数：把单个占位符展开成 N 个问号（扩展名筛选就是这种）。
            # 列表过长时放弃注入，避免生成超长 SQL。
            items = list(value)
            if not items or len(items) > MAX_EXPANDED_IN_PARAMS:
                return None
            token = "__[POSTCOMPILE_%s]" % name
            if token not in sql:
                return None
            sql = sql.replace(token, ", ".join("?" * len(items)))
            values.extend(items)
        else:
            if "__[POSTCOMPILE_%s]" % name in sql:
                return None
            values.append(value)
    sql = sql.replace("FROM files", "FROM files INDEXED BY %s" % order_hint, 1)
    sql = "%s ORDER BY %s LIMIT ? OFFSET ?" % (sql, order_sql)
    values.extend((int(limit), int(offset)))
    return sql, tuple(values)


EXTENSION_COMMON_MIN_FILES = 50000
MAX_EXPANDED_IN_PARAMS = 900


def _extension_counts_live() -> dict:
    """每个扩展名在 is_excluded=0 下的精确文件数（一次聚合，约 2.5s）。"""
    connection = _read_only_files_connection()
    try:
        rows = connection.execute(
            "SELECT extension, COUNT(*) FROM files WHERE is_excluded=0 GROUP BY extension"
        ).fetchall()
    finally:
        connection.close()
    return {str(row[0]).lower(): int(row[1]) for row in rows}


async def _extension_counts() -> dict:
    """派生缓存里的扩展名计数快照（启动预热会建好，扫描后首次请求重建）。"""
    loop = asyncio.get_running_loop()
    entry = await loop.run_in_executor(None, view_cache.load, "extension-counts|")
    if entry is not None and isinstance(entry[0], dict):
        return entry[0]
    payload = await loop.run_in_executor(None, _extension_counts_live)
    await loop.run_in_executor(
        None, view_cache.store, "extension-counts|", view_cache.scan_generation(), payload
    )
    return payload


async def _extensions_are_common(extensions: str) -> bool:
    """只要有一个常见扩展名（如 .jpg 占 99%），过滤结果的规模就足够大，
    可以安全地"按时间索引顺序取前 N 张"（多个扩展名取并集只会更大）。"""
    wanted = [value.strip().lower() for value in (extensions or "").split(",") if value.strip()]
    if not wanted:
        return False
    counts = await _extension_counts()
    return any(int(counts.get(ext, 0)) >= EXTENSION_COMMON_MIN_FILES for ext in wanted)


def _gallery_order_hint(
    *, folder: str, folder_size: int | None, sort_by: str, favorite=0,
    person_id=None, timeline: str = '', file_type: str = '', extensions: str = '',
    extension_common: bool = False,
) -> str:
    """默认计划会把整表排序进临时 B 树时，指回本来就能满足 ORDER BY 的索引。"""
    if favorite:
        # 收藏是极小的选择性集合：按 is_favorite 取行再排序，远快于"按时间顺序
        # 扫全库找收藏行"（F 库实测取页 4,270ms → 0.2ms）。
        return 'ix_files_is_favorite'
    large_folder = bool(folder) and int(folder_size or 0) >= LARGE_FOLDER_FILE_COUNT
    selective = bool(person_id or timeline or file_type or (extensions and not extension_common))
    if sort_by == 'filename':
        # ix_files_filename 按 (filename, rowid) 有序 = 请求的 ORDER BY。
        if large_folder:
            return 'ix_files_filename'
        if folder or selective:
            # 有选择性过滤时，扫文件名索引可能一路到底，交给优化器决定。
            return ''
        return 'ix_files_filename'
    if sort_by == 'modified_time':
        if large_folder:
            # (modified_time, relative_path) 直接给出时间序，免掉百万行临时排序。
            return 'idx_files_mtime_rp'
        if extensions and not folder and not selective:
            # 常见扩展名筛选时 (is_excluded, modified_time, id) 按序取前 N 张即可：
            # 实测 .jpg 取页 2,707ms → 0.5ms。
            return 'idx_files_gallery_default'
    if sort_by == 'resolution':
        if large_folder or (not folder and not selective):
            return 'idx_files_excl_res_id_rp'
    if sort_by == 'created_time':
        if large_folder or (not folder and not selective):
            return 'idx_files_excl_ctime_id_rp'
    return ''


def _gallery_count_hint(*, favorite=0) -> str:
    """计数同样要指对索引：收藏计数原写法是全表 SCAN（2,013ms → 0.1ms）。"""
    if favorite:
        return 'ix_files_is_favorite'
    return ''


def _indexed_by_count_sql(stmt, order_hint: str):
    """与取页同样的 INDEXED BY 注入，但用于 COUNT 子查询。"""
    from sqlalchemy.dialects import sqlite as sqlite_dialect

    count_stmt = select(func.count()).select_from(stmt.order_by(None).subquery())
    compiled = count_stmt.compile(dialect=sqlite_dialect.dialect())
    sql = str(compiled)
    positiontup = getattr(compiled, "positiontup", None)
    if sql.count("FROM files") != 1 or "POSTCOMPILE" in sql or not positiontup:
        return None
    values = []
    for name in positiontup:
        value = compiled.params.get(name)
        if isinstance(value, (list, tuple, set)):
            return None
        values.append(value)
    sql = sql.replace("FROM files", "FROM files INDEXED BY %s" % order_hint, 1)
    return sql, tuple(values)


@gallery_router.get("/gallery/tag-total")
async def get_gallery_tag_total(
    tag: str = Query(...),
    per_page: int = Query(DEFAULT_PAGE_SIZE),
    timeline: str = Query(''),
    file_type: str = Query(''),
    extensions: str = Query(''),
    wd_min: str = Query('0.75'),
    ram_min: str = Query('0.75'),
    scene_top_k: str = Query('5'),
    folder: str = '',
):
    guest_policy = get_current_guest_policy()
    if guest_policy is not None and not is_tag_key_allowed_for_guest(guest_policy, tag):
        raise HTTPException(status_code=403, detail="访客无权访问该标签")
    if per_page not in PAGE_SIZE_OPTIONS:
        per_page = DEFAULT_PAGE_SIZE
    try:
        spec = _tag_query_spec(
            tag, timeline, file_type, extensions,
            wd_min, ram_min, scene_top_k, folder,
            guest_policy=guest_policy,
        )
        total, _token, cached = await get_tag_total(spec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (TagViewChanging, TagAggregateConfigurationError) as exc:
        raise _tag_query_http_error(exc) from exc
    return {
        'total': int(total),
        'per_page': per_page,
        'total_pages': max(1, (int(total) + per_page - 1) // per_page),
        'cached': bool(cached),
    }


@gallery_router.get("/gallery")
async def get_gallery(
    folder: str = Query(''),
    tag: str = Query(''),
    person_id: int = Query(None),
    favorite: int = Query(0),
    page: int = Query(1, ge=1),
    per_page: int = Query(DEFAULT_PAGE_SIZE),
    sort_by: str = Query('filename'),
    sort_order: str = Query('asc'),
    timeline: str = Query(''),
    cursor: Optional[int] = Query(None, description="游标分页: 上一页最后一条的ID"),
    defer_total: bool = Query(False, description="标签页先返回卡片，精确总数异步加载"),
    file_type: str = Query('', description="类型筛选: image / video / 空=全部"),
    extensions: str = Query('', description="格式筛选: 逗号分隔，如 .jpg,.png"),
    wd_min: str = Query('0.75'),
    ram_min: str = Query('0.75'),
    scene_top_k: str = Query('5'),
):
    """缩略图列表 API（分页、排序、过滤 + 内存缓存）

    视图维度：folder（目录）/ tag（标签）/ person_id（人物）/ favorite（收藏）。
    标签视图按 file_id 序分页（OFFSET）；其余维度走统一分页/排序。
    """
    import time as _time

    if per_page not in PAGE_SIZE_OPTIONS:
        per_page = DEFAULT_PAGE_SIZE

    guest_policy = get_current_guest_policy()
    scope_prefix = guest_cache_scope_prefix(guest_policy)

    # 缓存检查 → 命中直返 <1ms
    cache_key = f"{scope_prefix}{folder}|{tag}|{person_id}|{favorite}|{page}|{per_page}|{sort_by}|{sort_order}|{timeline}|{file_type}|{extensions}|{cursor}"
    if not tag:
        cached = _lru_cache_get(_gallery_cache, cache_key, GALLERY_CACHE_TTL)
        if cached is not None:
            return cached

    # 标签视图：跨库游标分页（tag store → files.db），按 file_id 序
    if tag:
        return await _gallery_for_tag(
            tag, page, per_page, timeline, file_type, extensions,
            cursor=cursor, defer_total=defer_total,
            wd_min=wd_min, ram_min=ram_min, scene_top_k=scene_top_k,
            folder=folder,
            guest_policy=guest_policy,
        )

    # 白名单校验排序字段（包含 'id' 以支持游标分页）
    allowed_sort = {'id', 'filename', 'modified_time', 'created_time', 'size', 'resolution'}
    if sort_by not in allowed_sort:
        sort_by = 'filename'

    async with get_db() as session:
        stmt = select(File).where(File.is_excluded == 0)

        # 文件夹过滤（管理员目录 / 访客文件夹白名单自动求交）
        folder_norm = normalize_db_relpath(folder)
        folder_empty, folder_clause = sqlalchemy_folder_condition(File, guest_policy, folder)
        if folder_empty:
            return {
                'files': [], 'total': 0, 'page': page,
                'per_page': per_page, 'total_pages': 0,
            }
        if folder_clause is not None:
            stmt = stmt.where(folder_clause)

        # 收藏视图（files.db 内；若访客仅开放收藏区域则强制仅看收藏）
        if favorite or (guest_policy is not None and guest_policy.is_favorites_only_file_scope):
            stmt = stmt.where(File.is_favorite == 1)

        # 人物视图 / 访客标签白名单 ID 约束
        person_file_ids = None
        if person_id:
            if guest_policy is not None:
                from models.database import get_faces_db, Person
                async with get_faces_db() as _fs:
                    _p = await _fs.get(Person, person_id)
                    if not _p or _p.is_hidden:
                        return {
                            'files': [], 'total': 0, 'page': page,
                            'per_page': per_page, 'total_pages': 0,
                        }
            person_file_ids = await _person_file_ids(person_id)
            if not person_file_ids:
                return {
                    'files': [], 'total': 0, 'page': page,
                    'per_page': per_page, 'total_pages': 0,
                }

        if guest_policy is not None and guest_policy.has_tag_restriction:
            tag_allowed_ids = await asyncio.to_thread(get_allowed_tag_file_ids, guest_policy)
            if not tag_allowed_ids:
                return {
                    'files': [], 'total': 0, 'page': page,
                    'per_page': per_page, 'total_pages': 0,
                }
            if person_file_ids is not None:
                person_file_ids = [fid for fid in person_file_ids if fid in tag_allowed_ids]
                if not person_file_ids:
                    return {
                        'files': [], 'total': 0, 'page': page,
                        'per_page': per_page, 'total_pages': 0,
                    }
            else:
                person_file_ids = sorted(tag_allowed_ids)

        if person_file_ids is not None and len(person_file_ids) <= _CHUNK_SIZE:
            stmt = stmt.where(File.id.in_(person_file_ids))

        # 类型筛选
        if file_type in ('image', 'video'):
            stmt = stmt.where(File.file_type == file_type)

        # 格式筛选（支持逗号分隔多个扩展名）
        if extensions:
            ext_list = [e.strip().lower() for e in extensions.split(',') if e.strip()]
            if ext_list:
                stmt = stmt.where(File.extension.in_(ext_list))

        # 时间线过滤（半开区间 → 可用 ix_files_modified_time / gallery_default 索引）
        if timeline:
            time_filters = _timeline_filters(timeline)
            if time_filters:
                stmt = stmt.where(or_(*time_filters))

        # 大人物 ID 集合（> 500）走分块 IN 查询，避免超 SQLite 999/32766 参数限制
        if person_file_ids is not None and len(person_file_ids) > _CHUNK_SIZE:
            sort_column = getattr(File, sort_by, File.filename)
            key_rows: list[tuple[int, object]] = []
            for chunk in _chunked(person_file_ids, _CHUNK_SIZE):
                chunk_stmt = stmt.where(File.id.in_(chunk))
                if cursor is not None and sort_by == 'id':
                    if sort_order == 'desc':
                        chunk_stmt = chunk_stmt.where(File.id < cursor)
                    else:
                        chunk_stmt = chunk_stmt.where(File.id > cursor)
                if sort_by == 'id':
                    res = await session.execute(
                        chunk_stmt.with_only_columns(File.id, maintain_column_froms=True)
                    )
                    key_rows.extend((int(r[0]), int(r[0])) for r in res.all())
                else:
                    res = await session.execute(
                        chunk_stmt.with_only_columns(File.id, sort_column, maintain_column_froms=True)
                    )
                    key_rows.extend((int(r[0]), r[1]) for r in res.all())
            ordered_ids = _sort_key_rows_sqlite_order(key_rows, sort_by, sort_order)
            if cursor is not None and sort_by == 'id':
                has_more = len(ordered_ids) > per_page
                page_ids = ordered_ids[:per_page]
                files = await _fetch_files_by_ids_chunked(session, page_ids, only_active=True)
                next_cursor = files[-1].id if has_more and files else None
                return {
                    'files': _sanitize_gallery_files_for_guest(
                        await enrich_gallery_files_with_colors([f.to_gallery_dict() for f in files]),
                        guest_policy,
                    ),
                    'next_cursor': next_cursor,
                    'per_page': per_page,
                    'has_more': has_more,
                }
            total = len(ordered_ids)
            start = (page - 1) * per_page
            page_ids = ordered_ids[start:start + per_page]
            files = await _fetch_files_by_ids_chunked(session, page_ids, only_active=True)
            response = {
                'files': _sanitize_gallery_files_for_guest(
                    await enrich_gallery_files_with_colors([f.to_gallery_dict() for f in files]),
                    guest_policy,
                ),
                'total': total, 'page': page, 'per_page': per_page,
                'total_pages': (total + per_page - 1) // per_page,
            }
            _lru_cache_put(_gallery_cache, cache_key, response, _GALLERY_CACHE_LIMIT)
            return response

        # 排序（始终加 id 作为稳定二级键）
        sort_column = getattr(File, sort_by, File.filename)
        if sort_by == 'id':
            stmt = stmt.order_by(File.id.desc() if sort_order == 'desc' else File.id.asc())
        elif sort_order == 'desc':
            stmt = stmt.order_by(sort_column.desc(), File.id.desc())
        else:
            stmt = stmt.order_by(sort_column.asc(), File.id.asc())

        # 计划提示：文件名排序、以及大目录按时间排序时，SQLite 会误选
        # is_excluded 索引再对整表做临时 B 树排序（F 库实测 2.4s / 0.32s）。
        # 既有索引本身就能满足 ORDER BY，这里只是把计划指回去。
        folder_size = None
        if folder_norm:
            folder_size = await _folder_file_count(session, folder_norm)
        extension_common = False
        if extensions:
            extension_common = await _extensions_are_common(extensions)
        count_hint = _gallery_count_hint(favorite=favorite)
        order_hint = ''
        if guest_policy is None or not guest_policy.has_any_file_restriction:
            order_hint = _gallery_order_hint(
                folder=folder_norm, folder_size=folder_size, sort_by=sort_by,
                favorite=favorite, person_id=person_id, timeline=timeline,
                file_type=file_type, extensions=extensions,
                extension_common=extension_common,
            )

        # 游标分页（按 id 排序时启用）
        if cursor is not None and sort_by == 'id':
            if sort_order == 'desc':
                stmt = stmt.where(File.id < cursor)
            else:
                stmt = stmt.where(File.id > cursor)
            result = await session.execute(stmt.limit(per_page + 1))
            rows_plus_one = result.scalars().all()
            has_more = len(rows_plus_one) > per_page
            files = rows_plus_one[:per_page]
            next_cursor = files[-1].id if has_more and files else None
            return {
                'files': _sanitize_gallery_files_for_guest(
                    await enrich_gallery_files_with_colors([f.to_gallery_dict() for f in files]),
                    guest_policy,
                ),
                'next_cursor': next_cursor,
                'per_page': per_page,
                'has_more': has_more,
            }

        # 传统分页
        # 优化：纯文件夹浏览（无收藏/人物/时间线/类型/扩展名筛选）时用 folders 表预计算 count
        _guest_folder_fully_allowed = (
            guest_policy is None
            or (
                not guest_policy.has_tag_restriction
                and not guest_policy.is_favorites_only_file_scope
                and folder_node_visibility(guest_policy, folder_norm)[1]
            )
        )
        use_precomputed = (
            bool(folder_norm)
            and _guest_folder_fully_allowed
            and not timeline
            and not file_type
            and not extensions
            and not favorite
            and not person_id
        )
        total = None
        if use_precomputed:
            # folders 表中有预计算的递归文件数 → 微秒级
            count_result = await session.execute(
                text("SELECT file_count FROM folders WHERE path = :p"),
                {'p': folder_norm}
            )
            precomputed_total = count_result.scalar()
            if precomputed_total is not None:
                total = int(precomputed_total)
        if total is None:
            # COUNT 不需要排序。原写法把 ORDER BY 一起塞进子查询，SQLite 只能
            # 先物化整表排序再计数（F 库全局文件名排序实测 7.9s → 0.22s）。
            # 精确总数仍要扫 4.5M 行覆盖索引（~0.2s），所以按文件代次缓存结果，
            # 切换排序/格式时不再重复付费；数据代次变了自然重算。
            cacheable = not favorite and not person_id and not (guest_policy and guest_policy.has_tag_restriction)
            count_key = "%sgallery-count|%s|%s|%s|%s" % (scope_prefix, folder_norm, timeline, file_type, extensions)
            generation = view_cache.scan_generation() if cacheable else ""
            if cacheable:
                entry = await asyncio.get_running_loop().run_in_executor(
                    None, view_cache.load, count_key
                )
                if entry is not None and entry[2] == generation:
                    cached_value = (entry[0] or {}).get("total")
                    if cached_value is not None:
                        total = int(cached_value)
            if total is None and extensions and not folder_norm and not timeline and not file_type \
                    and not favorite and not person_id \
                    and (guest_policy is None or not guest_policy.has_any_file_restriction):
                # 扩展名互斥，而扩展名快照本身就是 is_excluded=0 口径 → 直接相加，
                # 免掉一次 4.5M 行的精确计数（组合筛选首次也要 2.7s）。
                wanted = [v.strip().lower() for v in extensions.split(',') if v.strip()]
                counts = await _extension_counts()
                if wanted and all(ext in counts for ext in wanted):
                    total = sum(int(counts[ext]) for ext in wanted)
            if total is None:
                planned_count = _indexed_by_count_sql(stmt, count_hint) if count_hint else None
                if planned_count is not None:
                    connection = await session.connection()
                    row = (await connection.exec_driver_sql(*planned_count)).fetchone()
                    total = int(row[0]) if row else 0
                else:
                    count_stmt = select(func.count()).select_from(stmt.order_by(None).subquery())
                    total = int((await session.execute(count_stmt)).scalar() or 0)
                if cacheable:
                    await asyncio.get_running_loop().run_in_executor(
                        None, view_cache.store, count_key, generation, {"total": total}
                    )

        files = None
        if order_hint:
            direction = 'DESC' if sort_order == 'desc' else 'ASC'
            planned = _indexed_by_sql(
                stmt,
                order_hint,
                "files.%s %s, files.id %s" % (sort_by, direction, direction),
                limit=per_page,
                offset=(page - 1) * per_page,
            )
            if planned is not None:
                sql, params = planned
                connection = await session.connection()
                try:
                    rows = (await connection.exec_driver_sql(sql, params)).all()
                    ids = [int(row[0]) for row in rows]
                    files = await _fetch_files_by_ids_chunked(session, ids, only_active=True)
                except Exception as exc:
                    if 'no such index' in str(exc).lower():
                        files = None
                    else:
                        raise
        if files is None:
            result = await session.execute(stmt.offset((page - 1) * per_page).limit(per_page))
            files = result.scalars().all()

        response = {
            'files': _sanitize_gallery_files_for_guest(
                await enrich_gallery_files_with_colors([f.to_gallery_dict() for f in files]),
                guest_policy,
            ),
            'total': total, 'page': page, 'per_page': per_page,
            'total_pages': (total + per_page - 1) // per_page,
        }

        # 写入缓存（LRU 上限控制）
        _lru_cache_put(_gallery_cache, cache_key, response, _GALLERY_CACHE_LIMIT)
        return response


@gallery_router.get("/gallery/locate/{file_id}")
async def locate_file(
    file_id: int,
    folder: str = Query(''),
    sort_by: str = Query('filename'),
    sort_order: str = Query('asc'),
    per_page: int = Query(DEFAULT_PAGE_SIZE),
    timeline: str = Query(''),
    file_type: str = Query('', description="类型筛选: image / video / 空=全部"),
    extensions: str = Query('', description="格式筛选: 逗号分隔，如 .jpg,.png"),
):
    """定位文件：计算指定文件在当前排序/筛选条件下所在的页码和页内索引"""
    guest_policy = get_current_guest_policy()
    if per_page not in PAGE_SIZE_OPTIONS:
        per_page = DEFAULT_PAGE_SIZE

    allowed_sort = {'id', 'filename', 'modified_time', 'created_time', 'size', 'resolution'}
    if sort_by not in allowed_sort:
        sort_by = 'filename'

    async with get_db() as session:
        # 确认未排除的文件存在
        target = (
            await session.execute(
                select(File).where(File.id == file_id, File.is_excluded == 0)
            )
        ).scalar_one_or_none()
        if not target:
            raise HTTPException(status_code=404, detail="文件不存在")
        if guest_policy is not None:
            await asyncio.to_thread(assert_guest_can_access_file_record_sync, guest_policy, target)

        # 构建与 gallery 列表相同的基础查询条件
        base_filters = [File.is_excluded == 0]
        folder_empty, folder_clause = sqlalchemy_folder_condition(File, guest_policy, folder)
        if folder_empty:
            raise HTTPException(status_code=403, detail="访客无权访问该资源")
        if folder_clause is not None:
            base_filters.append(folder_clause)
        if guest_policy is not None and guest_policy.is_favorites_only_file_scope:
            base_filters.append(File.is_favorite == 1)
        if file_type in ('image', 'video'):
            base_filters.append(File.file_type == file_type)
        if extensions:
            ext_list = [e.strip().lower() for e in extensions.split(',') if e.strip()]
            if ext_list:
                base_filters.append(File.extension.in_(ext_list))
        if timeline:
            time_filters = _timeline_filters(timeline)
            if time_filters:
                base_filters.append(or_(*time_filters))

        # 计算目标文件前面有多少条记录（与 SQLite NULL 排序语义完全一致：ASC 时 NULL 最小排最前，DESC 时排最后）
        sort_column = getattr(File, sort_by, File.filename)
        target_sort_val = getattr(target, sort_by)

        if sort_by == 'id':
            position_filter = File.id > target.id if sort_order == 'desc' else File.id < target.id
        elif sort_order == 'desc':
            if target_sort_val is None:
                position_filter = or_(
                    sort_column.isnot(None),
                    and_(sort_column.is_(None), File.id > target.id),
                )
            else:
                position_filter = or_(
                    sort_column > target_sort_val,
                    and_(sort_column == target_sort_val, File.id > target.id),
                )
        else:
            if target_sort_val is None:
                position_filter = and_(sort_column.is_(None), File.id < target.id)
            else:
                position_filter = or_(
                    sort_column.is_(None),
                    sort_column < target_sort_val,
                    and_(sort_column == target_sort_val, File.id < target.id),
                )

        if guest_policy is not None and guest_policy.has_tag_restriction:
            tag_allowed_ids = await asyncio.to_thread(get_allowed_tag_file_ids, guest_policy)
            position = 0
            for chunk in _chunked(sorted(tag_allowed_ids or ()), _CHUNK_SIZE):
                c_stmt = select(func.count(File.id)).where(*base_filters, position_filter, File.id.in_(chunk))
                position += int((await session.execute(c_stmt)).scalar() or 0)
        else:
            count_stmt = select(func.count(File.id)).where(*base_filters, position_filter)
            position = int((await session.execute(count_stmt)).scalar() or 0)

        page = position // per_page + 1
        index_in_page = position % per_page

        return {
            'file_id': file_id,
            'page': page,
            'index_in_page': index_in_page,
            'per_page': per_page,
        }


def _extensions_live(folder: str, *, guest_policy=None) -> dict:
    """某范围内扩展名分布（同步聚合；只在派生缓存未命中时执行）。"""
    always_empty, folder_sql, folder_params = raw_sql_folder_condition(guest_policy, folder)
    if always_empty:
        return {'image': {}, 'video': {}, 'other': {}}
    tag_ids = get_allowed_tag_file_ids(guest_policy) if guest_policy and guest_policy.has_tag_restriction else None
    if tag_ids is not None and not tag_ids:
        return {'image': {}, 'video': {}, 'other': {}}

    where_clauses = ["is_excluded=0"]
    params: list = []
    if guest_policy is not None and guest_policy.is_favorites_only_file_scope:
        where_clauses.append("is_favorite=1")
    if folder_sql:
        where_clauses.append(folder_sql)
        params.extend(folder_params)
    scope_sql = " WHERE " + " AND ".join(where_clauses)

    counts_map: dict[str, int] = {}
    connection = _read_only_files_connection()
    try:
        if tag_ids is None:
            rows = connection.execute(
                "SELECT extension, COUNT(*) FROM files" + scope_sql + " GROUP BY extension",
                tuple(params),
            ).fetchall()
            for ext, cnt in rows:
                counts_map[ext] = counts_map.get(ext, 0) + int(cnt)
        else:
            id_list = sorted(tag_ids)
            for start in range(0, len(id_list), _CHUNK_SIZE):
                chunk = id_list[start:start + _CHUNK_SIZE]
                ph = ",".join("?" * len(chunk))
                rows = connection.execute(
                    f"SELECT extension, COUNT(*) FROM files{scope_sql} AND id IN ({ph}) GROUP BY extension",
                    (*params, *chunk),
                ).fetchall()
                for ext, cnt in rows:
                    counts_map[ext] = counts_map.get(ext, 0) + int(cnt)
    finally:
        connection.close()

    image_exts = {}
    video_exts = {}
    other_exts = {}
    for ext, count in sorted(counts_map.items(), key=lambda x: -x[1]):
        if ext in IMAGE_EXTENSIONS:
            image_exts[ext] = count
        elif ext in VIDEO_EXTENSIONS:
            video_exts[ext] = count
        else:
            other_exts[ext] = count
    return {
        'image': image_exts,
        'video': video_exts,
        'other': other_exts,
    }


@gallery_router.get("/gallery/extensions")
async def get_gallery_extensions(folder: str = Query('')):
    """获取数据库中所有已有的文件扩展名，按类型分组（派生缓存，命中 <1ms）"""
    guest_policy = get_current_guest_policy()
    if guest_policy is not None and folder and not guest_policy.can_area("folders"):
        raise HTTPException(status_code=403, detail="管理员未开放文件目录区域")
    scope_prefix = guest_cache_scope_prefix(guest_policy)
    payload, _state = await asyncio.get_running_loop().run_in_executor(
        None,
        lambda: view_cache.get_or_compute(
            "%sextensions|%s" % (scope_prefix, folder),
            view_cache.scan_generation(),
            lambda: _extensions_live(folder, guest_policy=guest_policy),
            ttl=STATS_CACHE_TTL,
            schedule=_schedule_gallery_refresh,
        ),
    )
    return payload


# ──────── Stats 缓存（LRU 上限控制） ────────
_stats_cache: OrderedDict[str, tuple[dict, float]] = OrderedDict()
_STATS_CACHE_LIMIT = 256
STATS_CACHE_TTL = 600


def invalidate_stats_cache():
    """清除统计缓存"""
    _stats_cache.clear()


def _gallery_stats_live(folder: str, *, guest_policy=None) -> dict:
    """总数 + 按类型计数（同步聚合；只在派生缓存未命中时执行）。"""
    always_empty, folder_sql, folder_params = raw_sql_folder_condition(guest_policy, folder)
    if always_empty:
        return {'total': 0, 'by_type': {}}
    tag_ids = get_allowed_tag_file_ids(guest_policy) if guest_policy and guest_policy.has_tag_restriction else None
    if tag_ids is not None and not tag_ids:
        return {'total': 0, 'by_type': {}}

    where_clauses = ["is_excluded=0"]
    params: list = []
    if guest_policy is not None and guest_policy.is_favorites_only_file_scope:
        where_clauses.append("is_favorite=1")
    if folder_sql:
        where_clauses.append(folder_sql)
        params.extend(folder_params)
    scope_sql = " WHERE " + " AND ".join(where_clauses)

    total = 0
    by_type: dict[str, int] = {}
    connection = _read_only_files_connection()
    try:
        if tag_ids is None:
            total = int(connection.execute(
                "SELECT COUNT(*) FROM files" + scope_sql, tuple(params)
            ).fetchone()[0])
            rows = connection.execute(
                "SELECT file_type, COUNT(*) FROM files" + scope_sql + " GROUP BY file_type",
                tuple(params),
            ).fetchall()
            for t, c in rows:
                by_type[t] = int(c)
        else:
            id_list = sorted(tag_ids)
            for start in range(0, len(id_list), _CHUNK_SIZE):
                chunk = id_list[start:start + _CHUNK_SIZE]
                ph = ",".join("?" * len(chunk))
                rows = connection.execute(
                    f"SELECT file_type, COUNT(*) FROM files{scope_sql} AND id IN ({ph}) GROUP BY file_type",
                    (*params, *chunk),
                ).fetchall()
                for t, c in rows:
                    by_type[t] = by_type.get(t, 0) + int(c)
                    total += int(c)
    finally:
        connection.close()
    return {'total': total, 'by_type': by_type}


@gallery_router.get("/gallery/stats")
async def get_gallery_stats(folder: str = Query('')):
    """图库统计（内存缓存 → 派生缓存 → 实时聚合，命中 <1ms）"""
    guest_policy = get_current_guest_policy()
    if guest_policy is not None and folder and not guest_policy.can_area("folders"):
        raise HTTPException(status_code=403, detail="管理员未开放文件目录区域")
    scope_prefix = guest_cache_scope_prefix(guest_policy)
    stats_key = f"{scope_prefix}{folder}"
    cached = _lru_cache_get(_stats_cache, stats_key, STATS_CACHE_TTL)
    if cached is not None:
        return cached

    payload, _state = await asyncio.get_running_loop().run_in_executor(
        None,
        lambda: view_cache.get_or_compute(
            "%sgallery-stats|%s" % (scope_prefix, folder),
            view_cache.scan_generation(),
            lambda: _gallery_stats_live(folder, guest_policy=guest_policy),
            ttl=STATS_CACHE_TTL,
            schedule=_schedule_gallery_refresh,
        ),
    )
    _lru_cache_put(_stats_cache, stats_key, payload, _STATS_CACHE_LIMIT)
    return payload


_original_thumb_headers = {
    "Cache-Control": "public, max-age=604800",
    "Content-Encoding": "identity",                   # 跳过 GZip（AVIF 已压缩）
}

_jpeg_thumb_headers = {
    "Cache-Control": "public, no-cache",
    "Content-Encoding": "identity",
}

def _convert_avif_to_webp(avif_data: bytes) -> bytes | None:
    """AVIF → WebP 转换。失败返回 None。"""
    try:
        import pyvips
        img = pyvips.Image.new_from_buffer(avif_data, '')
        return img.write_to_buffer('.webp[Q=45]')
    except Exception as e:
        logger.debug("AVIF→WebP conversion failed: %s", e)
        return None


def _convert_avif_to_jpeg(avif_data: bytes, quality: int) -> bytes:
    """Convert an opaque AVIF thumbnail to JPEG without compositing alpha."""
    from services.jpeg_thumbnail_cache import JpegConversionError

    try:
        import pyvips

        image = pyvips.Image.new_from_buffer(avif_data, "", access="sequential")
        if image.hasalpha():
            raise JpegConversionError(
                "AVIF thumbnail contains alpha; background compositing is not permitted"
            )
        return image.write_to_buffer(f".jpg[Q={quality},strip,optimize_coding]")
    except JpegConversionError:
        raise
    except Exception as exc:
        raise JpegConversionError(f"AVIF to JPEG conversion failed: {exc}") from exc


def _thumbnail_response(
    data: bytes,
    mime: str,
    request: Request,
    requested_format: str | None,
    etag: str | None = None,
):
    """Build a deterministic thumbnail response for original and derived formats.

    调用方传入 etag 时必须以它为准：调用方的 304 短路用的是
    md5(key + _THUMB_VERSION + format) 稳定键，如果 200 响应改用内容哈希，浏览器
    拿到的 ETag 就永远匹配不上服务端的 304 判断，缓存再验证彻底失效（2026-09-14 修复）。
    """
    if requested_format == "jpeg":
        if mime == "image/avif":
            from services.jpeg_thumbnail_cache import (
                JpegCacheError,
                get_jpeg_thumbnail_cache,
            )

            try:
                cached = get_jpeg_thumbnail_cache().get_or_create(
                    data, _convert_avif_to_jpeg
                )
            except JpegCacheError as exc:
                logger.error("JPEG thumbnail unavailable: %s", exc)
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            data, mime, digest = cached.data, "image/jpeg", cached.etag
        elif mime == "image/jpeg":
            digest = hashlib.sha256(data).hexdigest()
        else:
            raise HTTPException(
                status_code=503,
                detail=f"JPEG conversion requires an AVIF source, got {mime}",
            )
    elif requested_format == "webp" and mime == "image/avif":
        converted = _convert_avif_to_webp(data)
        if converted:
            data, mime = converted, "image/webp"
        digest = hashlib.sha256(data).hexdigest()
    else:
        digest = hashlib.sha256(data).hexdigest()

    etag = etag or f'"{digest}"'
    base_headers = (
        _jpeg_thumb_headers if requested_format == "jpeg" else _original_thumb_headers
    )
    headers = {**base_headers, "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type=mime, headers=headers)


@gallery_router.get("/thumbnail-cache/stats")
def get_thumbnail_cache_stats():
    """Return read-only statistics for the derived JPEG thumbnail cache."""
    from services.jpeg_thumbnail_cache import get_jpeg_thumbnail_cache

    return get_jpeg_thumbnail_cache().stats()


@gallery_router.get("/thumbnail/{file_path:path}")
def get_thumbnail(file_path: str, request: Request, format: str = Query(None)):
    """
    获取缩略图（从 BLOB 数据库读取，按需生成）。

    性能策略（同步端点 = FastAPI 自动线程池，线程复用 = SQLite 连接持久化）：
      - 同步 def：FastAPI 在线程池执行，线程复用 → SQLite 连接持久化（零创建开销）
      - Content-Encoding: identity → 跳过 GZipMiddleware（AVIF 已压缩，再 GZip 纯浪费 CPU）
      - ETag + 304 Not Modified → 已缓存的缩略图零传输
      - Cache-Control 7 天 → 浏览器缓存后不再请求
    """
    from services.thumb_store import get_thumb_store

    guest_policy = get_current_guest_policy()
    if guest_policy is not None:
        assert_guest_can_access_path_sync(guest_policy, file_path)

    store = get_thumb_store()
    base, _ = os.path.splitext(file_path)
    key = base.replace('\\', '/')

    # 稳定 ETag（基于 key 哈希 + 版本号，缩略图重新生成时递增版本号）
    # 必须用 md5 而不是内建 hash()：hash() 带 PYTHONHASHSEED 进程随机盐，
    # 服务重启后全部 ETag 变化 → 浏览器缓存整体失效全量重传
    _THUMB_VERSION = 2  # 递增此值可强制浏览器丢弃旧缓存
    etag_key = guest_cache_scope_prefix(guest_policy) + key + f"_v{_THUMB_VERSION}" + (f"_{format}" if format else "")
    etag = '"%s"' % hashlib.md5(etag_key.encode('utf-8')).hexdigest()[:16]

    # 304 Not Modified（浏览器已有缓存 → 零传输）
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={
            "Cache-Control": "public, max-age=604800",
            "ETag": etag,
        })

    # 1. BLOB 数据库读取（同步直调，线程池内执行）
    data, mime = store.load(key)
    if data:
        # 传入手算好的稳定 ETag，保证 200 响应的 ETag 与上面的 304 短路完全一致
        return _thumbnail_response(data, mime, request, format, etag=etag)

    # 访客模式严格只读：不触发按需写库/生成流水线
    if guest_policy is not None:
        raise HTTPException(status_code=404, detail="缩略图不存在")

    # 2. 不存在 → 按需生成 + 统一流水线（原图只读一次）
    db_path = file_path.replace('/', '\\')
    from models.database import get_session, File as FileModel
    session = get_session()
    try:
        file_record = session.query(FileModel).filter(
            FileModel.is_excluded == 0,
            (FileModel.relative_path == db_path) |
            (FileModel.relative_path == file_path)
        ).first()
    finally:
        session.close()

    if not file_record:
        raise HTTPException(status_code=404, detail="文件不存在")

    # ── 统一流水线：读原图一次，全部任务共享 ──
    from services.ondemand_pipeline import process_file_ondemand
    pipeline_result = process_file_ondemand(
        file_id=file_record.id,
        absolute_path=source_relative_path(file_record.relative_path),
        relative_path=file_record.relative_path,
        extension=file_record.extension,
        file_type=file_record.file_type,
        record_thumbnail_signature=False,
    )
    pipeline_result['file_id'] = file_record.id

    # A failed thumbnail may still have yielded valid source dimensions. Keep
    # those dimensions while leaving has_thumbnail unchanged (normally 0), then
    # write failure evidence only after the files.db transaction is closed.
    from services.thumbnail import _record_thumbnail_failures
    source_row = {
        'id': file_record.id,
        'absolute_path': source_relative_path(file_record.relative_path),
        'relative_path': file_record.relative_path,
        'extension': file_record.extension,
        'size': file_record.size,
        'modified_time': file_record.modified_time,
    }

    if not pipeline_result['success']:
        from services.thumbnail_persistence import update_thumbnail_metadata
        update_thumbnail_metadata([pipeline_result])
        _record_thumbnail_failures([source_row], [pipeline_result], raise_on_error=True)
        if pipeline_result.get('orig_width', 0) > 0 and pipeline_result.get('orig_height', 0) > 0:
            invalidate_gallery_cache()

    if pipeline_result['success']:
        # 一次性更新数据库
        from models.database import get_engine
        engine = get_engine()
        w = pipeline_result['orig_width']
        h = pipeline_result['orig_height']
        colors = pipeline_result['colors_json']
        disguised = pipeline_result['is_disguised']
        d_reason = pipeline_result['disguise_reason']

        with engine.connect() as conn:
            marker_outcome = conn.execute(text("""
                UPDATE files SET thumbnail_path = :thumb_key, has_thumbnail = 1
                WHERE relative_path = :rel
            """), {'rel': file_record.relative_path, 'thumb_key': key})
            _verify_single_thumbnail_update(
                conn, marker_outcome, file_record.relative_path, "thumbnail marker update"
            )

            if w > 0 and h > 0:
                dimensions_outcome = conn.execute(text("""
                    UPDATE files SET width = :w, height = :h, resolution = :res
                    WHERE relative_path = :rel
                """), {'rel': file_record.relative_path,
                       'w': w, 'h': h, 'res': w * h})
                _verify_single_thumbnail_update(
                    conn, dimensions_outcome, file_record.relative_path,
                    "thumbnail dimensions update",
                )

            if colors:
                from models.database import get_colors_session, FileColor
                colors_session = get_colors_session()
                try:
                    existing = colors_session.query(FileColor).filter_by(file_id=file_record.id).first()
                    if existing:
                        existing.dominant_colors = colors
                    else:
                        colors_session.add(FileColor(file_id=file_record.id, dominant_colors=colors))
                    colors_session.commit()
                finally:
                    colors_session.close()

            if disguised:
                disguise_outcome = conn.execute(text("""
                    UPDATE files SET is_disguised = :d, disguise_reason = :r
                    WHERE relative_path = :rel
                """), {'rel': file_record.relative_path,
                       'd': disguised, 'r': d_reason})
                _verify_single_thumbnail_update(
                    conn, disguise_outcome, file_record.relative_path,
                    "thumbnail disguise update",
                )

            conn.commit()

        # The thumbnail signature is the final step of this single-file
        # checkpoint: files.db is durable before the independent signature DB.
        try:
            from services import signature_store, signatures
            signature_store.record_signature(
                file_record.id, 'thumbnail', signatures.thumbnail_signature(),
            )
        except Exception as exc:
            pipeline_result['success'] = False
            pipeline_result['error_code'] = 'thumbnail_signature_write_failed'
            _record_thumbnail_failures([source_row], [pipeline_result], raise_on_error=True)
            logger.error("缩略图签名提交失败 file_id=%s: %s", file_record.id, exc)
            raise HTTPException(status_code=503, detail="缩略图状态提交失败") from exc

        _record_thumbnail_failures([source_row], [pipeline_result], raise_on_error=True)

        # 宽高更新后必须清缓存，否则 justified 布局拿到旧的 width=0
        invalidate_gallery_cache()

        # 返回缩略图
        data, mime = store.load(key)
        if data:
            return _thumbnail_response(data, mime, request, format, etag=etag)

    raise HTTPException(status_code=404, detail="缩略图生成失败")


# ──────── 批量缩略图：打破浏览器 6 连接 × 每请求 ~5-15ms 开销的吞吐墙 ────────
# 浏览器对同源 HTTP/1.1 只有 6 个并发连接，逐张请求实测聚合仅 ~59MB/s（磁盘大量闲置）。
# 批量接口一次往返带 24 张，且服务端并行读（磁盘队列深度 6 → 100+），实测聚合数百 MB/s。

_THUMB_BATCH_MAX = 24            # 每批上限（与前端 THUMB_BATCH_SIZE 一致）
_THUMB_BATCH_WORKERS = 16        # 批内并行读线程数（每线程独立 SQLite 连接）
_thumb_batch_executor = None
_thumb_batch_executor_lock = threading.Lock()


def _get_thumb_batch_executor():
    """惰性创建批读共享线程池（线程复用 → SQLite 连接复用）"""
    global _thumb_batch_executor
    if _thumb_batch_executor is None:
        with _thumb_batch_executor_lock:
            if _thumb_batch_executor is None:
                _thumb_batch_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_THUMB_BATCH_WORKERS,
                    thread_name_prefix="thumb-batch",
                )
    return _thumb_batch_executor


class _ThumbBatchRequest(BaseModel):
    """POST /api/thumbnails/batch 请求体"""
    paths: List[str]


@gallery_router.post("/thumbnails/batch")
def get_thumbnails_batch(payload: _ThumbBatchRequest):
    """
    批量读取缩略图（multipart 响应，浏览器原生 formData() 解析）。

    设计约束：
      - 纯读接口：不触发按需生成（缺失的 key 直接省略，前端回退单张接口）
      - Content-Encoding: identity → 跳过 GZip 中间件（AVIF/JPEG 已压缩，再压纯烧 CPU）
      - Cache-Control: no-store → 批响应本身不进浏览器缓存（单张 7 天缓存与会话内
        objectURL 缓存已覆盖复用场景，批响应按 URL 缓存无意义且体积大）
      - parts 按 name="i<下标>" 对应请求 paths 顺序，缺失下标 = 该缩略图不存在
    """
    import uuid

    if not payload.paths:
        return Response(status_code=400, content='{"detail": "paths 不能为空"}',
                        media_type="application/json")
    if len(payload.paths) > _THUMB_BATCH_MAX:
        return Response(
            status_code=400,
            content=json.dumps({"detail": f"每批最多 {_THUMB_BATCH_MAX} 张"}),
            media_type="application/json",
        )

    from services.thumb_store import get_thumb_store, make_thumbnail_key

    guest_policy = get_current_guest_policy()
    allowed_mask = (
        filter_thumb_batch_paths_sync(guest_policy, payload.paths)
        if guest_policy is not None
        else None
    )

    store = get_thumb_store()
    keys = [make_thumbnail_key(p) for p in payload.paths]

    # 批内并行读：单批延迟 = max(单张) 而非 sum(单张)，这是打破吞吐墙的关键。
    # LRU 命中的 key 在 load() 内部直接返回（锁保护、微秒级），不会真的占线程。
    def _load_one(item):
        idx, key = item
        if allowed_mask is not None and not allowed_mask[idx]:
            return (None, None)
        return store.load(key)

    executor = _get_thumb_batch_executor()
    results = list(executor.map(_load_one, enumerate(keys)))

    boundary = "thumbbatch_" + uuid.uuid4().hex
    parts: list[bytes] = []
    for idx, ((data, mime), path) in enumerate(zip(results, payload.paths)):
        if not data:
            continue  # 缺失：省略该 part，前端按下标识别并回退单张接口
        header = (
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="i{idx}"; filename="t"\r\n'
            f'Content-Type: {mime}\r\n'
            f'Content-Length: {len(data)}\r\n'
            f'X-Path: {urllib.parse.quote(path, safe="")}\r\n'
            f'\r\n'
        ).encode('utf-8')
        parts.append(header + data + b'\r\n')
    parts.append(f'--{boundary}--\r\n'.encode('utf-8'))
    body = b''.join(parts)

    return Response(
        content=body,
        media_type=f"multipart/form-data; boundary={boundary}",
        headers={
            "Content-Encoding": "identity",  # 跳过 GZip（关键：~MB 级不可压数据）
            "Cache-Control": "no-store",
            "X-Batch-Total": str(len(payload.paths)),
            "X-Batch-Hit": str(sum(1 for d, _ in results if d)),
        },
    )
