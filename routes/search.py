"""搜索路由（异步 + FTS5 + 排序稳定 + 上限放宽 + 色调搜索）"""
import asyncio
import re
import json
import logging
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select, text, func, delete as sa_delete, literal_column

from config import DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS, MAX_SEARCH_HISTORY
from models.database import get_db, File, SearchHistory
from services.gallery_metadata import enrich_gallery_files_with_colors
from services.guest_access import (
    filter_file_ids_by_guest_scope_sync,
    get_allowed_tag_file_ids,
    get_current_guest_policy,
    guest_cache_scope_prefix,
    sqlalchemy_folder_condition,
)

logger = logging.getLogger(__name__)

search_router = APIRouter(prefix="/api", tags=["search"])
_CHUNK_SIZE = 500


def _chunked(values, size: int = _CHUNK_SIZE):
    items = list(values)
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _sort_key_rows_sqlite_order(rows: list[tuple[int, object]], sort_order: str) -> list[int]:
    """Order (id, sort_val) tuples identically to SQLite ORDER BY col ASC/DESC, id ASC/DESC."""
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


def _strip_fav_if_guest(items: list[dict], policy) -> list[dict]:
    if policy is None or policy.can_area("favorites"):
        return items
    return [{**item, "is_favorite": 0} for item in items]


@search_router.get("/search/color")
async def search_by_color(
    hex: str = Query(..., description="HEX 颜色值，如 #FF5733"),
    tolerance: int = Query(30, ge=1, le=100, description="容差 1-100"),
    page: int = Query(1, ge=1),
    per_page: int = Query(DEFAULT_PAGE_SIZE),
):
    """按色调搜索图片"""
    from services.color_extract import hex_to_hsl, search_colors_fast

    guest_policy = get_current_guest_policy()
    if guest_policy is not None and not guest_policy.can_search_mode("color"):
        raise HTTPException(status_code=403, detail="管理员未开放色调搜索功能")

    if per_page not in PAGE_SIZE_OPTIONS:
        per_page = DEFAULT_PAGE_SIZE

    try:
        target_h, target_s, target_l = hex_to_hsl(hex)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"无效的颜色值: {exc}") from exc
    threshold = tolerance / 10.0

    scored = search_colors_fast(target_h, target_s, target_l, threshold)

    files_data = []
    total = 0
    if scored:
        all_ids = [int(fid) for fid, _ in scored]
        if guest_policy is not None:
            scoped_ids = set(await asyncio.to_thread(filter_file_ids_by_guest_scope_sync, guest_policy, all_ids))
            filtered = [(fid, score) for fid, score in scored if int(fid) in scoped_ids]
            total = len(filtered)
            start = (page - 1) * per_page
            end = start + per_page
            page_ids = [int(fid) for fid, _ in filtered[start:end]]
            if page_ids:
                async with get_db() as session:
                    file_map = {}
                    for chunk in _chunked(page_ids, _CHUNK_SIZE):
                        result = await session.execute(
                            select(File).where(File.is_excluded == 0, File.id.in_(chunk))
                        )
                        for f in result.scalars().all():
                            file_map[int(f.id)] = f.to_gallery_dict()
                    files_data = [file_map[fid] for fid in page_ids if fid in file_map]
        else:
            async with get_db() as session:
                active_ids = set()
                for chunk in _chunked(all_ids, _CHUNK_SIZE):
                    res = await session.execute(
                        select(File.id).where(File.is_excluded == 0, File.id.in_(chunk))
                    )
                    for (fid,) in res.all():
                        active_ids.add(int(fid))

                filtered = [(fid, score) for fid, score in scored if int(fid) in active_ids]
                total = len(filtered)
                start = (page - 1) * per_page
                end = start + per_page
                page_ids = [int(fid) for fid, _ in filtered[start:end]]

                if page_ids:
                    file_map = {}
                    for chunk in _chunked(page_ids, _CHUNK_SIZE):
                        result = await session.execute(
                            select(File).where(File.is_excluded == 0, File.id.in_(chunk))
                        )
                        for f in result.scalars().all():
                            file_map[int(f.id)] = f.to_gallery_dict()
                    files_data = [file_map[fid] for fid in page_ids if fid in file_map]
        if files_data:
            files_data = _strip_fav_if_guest(
                await enrich_gallery_files_with_colors(files_data),
                guest_policy,
            )

    return {
        'files': files_data,
        'total': total, 'page': page, 'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page if total > 0 else 0,
        'color': hex, 'search_type': 'color',
    }


async def _cached_search_total(session, stmt, query_str: str, search_type: str, *, scope_prefix: str = "") -> int:
    """Exact match count, cached per (query, type) and files generation.

    A substring search over 4.5M filenames cannot use an index for counting, so
    the number is remembered instead of being paid again on every re-search or
    sort switch; a scan/data change simply misses the entry.
    """
    import asyncio as _asyncio

    from services import view_cache

    key = "%ssearch-total|%s|%s" % (scope_prefix, search_type, query_str)
    # 只依赖"已扫描文件集合"的代次：否则保存搜索历史本身就会让缓存失效。
    generation = view_cache.scan_generation()
    entry = await _asyncio.get_running_loop().run_in_executor(None, view_cache.load, key)
    if entry is not None and entry[2] == generation:
        value = (entry[0] or {}).get("total")
        if value is not None:
            return int(value)
    count_stmt = select(func.count()).select_from(stmt.order_by(None).subquery())
    total = int((await session.execute(count_stmt)).scalar() or 0)
    await _asyncio.get_running_loop().run_in_executor(
        None, view_cache.store, key, generation, {"total": total}
    )
    return total


@search_router.get("/search")
async def search_files(
    q: str = Query(''),
    type: str = Query('filename'),
    page: int = Query(1, ge=1),
    per_page: int = Query(DEFAULT_PAGE_SIZE),
    sort_by: str = Query('filename'),
    sort_order: str = Query('asc'),
):
    """搜索 API"""
    query_str = q.strip()
    search_type = type
    guest_policy = get_current_guest_policy()
    if guest_policy is not None:
        mode = "description" if search_type == "description" else "filename"
        if not guest_policy.can_search_mode(mode):
            raise HTTPException(status_code=403, detail="管理员未开放该搜索模式")

    if not query_str:
        return {'files': [], 'total': 0, 'query': '', 'search_type': search_type}
    if per_page not in PAGE_SIZE_OPTIONS:
        per_page = DEFAULT_PAGE_SIZE

    allowed_sort = {'filename', 'modified_time', 'created_time', 'size', 'resolution'}
    if sort_by not in allowed_sort:
        sort_by = 'filename'

    scope_prefix = guest_cache_scope_prefix(guest_policy)
    folder_empty, folder_clause = sqlalchemy_folder_condition(File, guest_policy, "")
    if folder_empty:
        return {
            'files': [], 'total': 0, 'page': page, 'per_page': per_page,
            'total_pages': 0, 'query': query_str, 'search_type': search_type,
        }

    tag_allowed_ids = None
    if guest_policy is not None and guest_policy.has_tag_restriction:
        tag_allowed_ids = await asyncio.to_thread(get_allowed_tag_file_ids, guest_policy)
        if not tag_allowed_ids:
            return {
                'files': [], 'total': 0, 'page': page, 'per_page': per_page,
                'total_pages': 0, 'query': query_str, 'search_type': search_type,
            }

    async with get_db() as session:
        if search_type == 'description':
            desc_ids = await _search_description_file_ids(query_str)
            if guest_policy is not None and desc_ids:
                desc_ids = await asyncio.to_thread(filter_file_ids_by_guest_scope_sync, guest_policy, desc_ids)
            if not desc_ids:
                if guest_policy is None:
                    await _save_search_history(session, query_str, search_type)
                return {
                    'files': [], 'total': 0, 'page': page, 'per_page': per_page,
                    'total_pages': 0, 'query': query_str, 'search_type': search_type,
                }
            if len(desc_ids) > _CHUNK_SIZE:
                sort_column = getattr(File, sort_by, File.filename)
                key_rows: list[tuple[int, object]] = []
                for chunk in _chunked(desc_ids, _CHUNK_SIZE):
                    res = await session.execute(
                        select(File.id, sort_column).where(
                            File.is_excluded == 0, File.id.in_(chunk)
                        )
                    )
                    key_rows.extend((int(r[0]), r[1]) for r in res.all())
                ordered_ids = _sort_key_rows_sqlite_order(key_rows, sort_order)
                total = len(ordered_ids)
                start = (page - 1) * per_page
                page_ids = ordered_ids[start:start + per_page]
                by_id = {}
                for chunk in _chunked(page_ids, _CHUNK_SIZE):
                    res = await session.execute(
                        select(File).where(File.is_excluded == 0, File.id.in_(chunk))
                    )
                    for item in res.scalars().all():
                        by_id[int(item.id)] = item
                files = [by_id[fid] for fid in page_ids if fid in by_id]
                if guest_policy is None:
                    await _save_search_history(session, query_str, search_type)
                return {
                    'files': _strip_fav_if_guest(
                        await enrich_gallery_files_with_colors([f.to_gallery_dict() for f in files]),
                        guest_policy,
                    ),
                    'total': total, 'page': page, 'per_page': per_page,
                    'total_pages': (total + per_page - 1) // per_page,
                    'query': query_str, 'search_type': search_type,
                }
            stmt = select(File).where(File.is_excluded == 0, File.id.in_(desc_ids))
        else:
            stmt = await _build_async_search(session, query_str, search_type)
            if folder_clause is not None:
                stmt = stmt.where(folder_clause)
            if guest_policy is not None and guest_policy.is_favorites_only_file_scope:
                stmt = stmt.where(File.is_favorite == 1)
            if tag_allowed_ids is not None:
                if len(tag_allowed_ids) > _CHUNK_SIZE:
                    sort_column = getattr(File, sort_by, File.filename)
                    key_rows = []
                    for chunk in _chunked(sorted(tag_allowed_ids), _CHUNK_SIZE):
                        res = await session.execute(
                            stmt.where(File.id.in_(chunk)).with_only_columns(File.id, sort_column, maintain_column_froms=True)
                        )
                        key_rows.extend((int(r[0]), r[1]) for r in res.all())
                    ordered_ids = _sort_key_rows_sqlite_order(key_rows, sort_order)
                    total = len(ordered_ids)
                    start = (page - 1) * per_page
                    page_ids = ordered_ids[start:start + per_page]
                    by_id = {}
                    for chunk in _chunked(page_ids, _CHUNK_SIZE):
                        res = await session.execute(select(File).where(File.is_excluded == 0, File.id.in_(chunk)))
                        for item in res.scalars().all():
                            by_id[int(item.id)] = item
                    files = [by_id[fid] for fid in page_ids if fid in by_id]
                    return {
                        'files': _strip_fav_if_guest(
                            await enrich_gallery_files_with_colors([f.to_gallery_dict() for f in files]),
                            guest_policy,
                        ),
                        'total': total, 'page': page, 'per_page': per_page,
                        'total_pages': (total + per_page - 1) // per_page if total else 0,
                        'query': query_str, 'search_type': search_type,
                    }
                stmt = stmt.where(File.id.in_(sorted(tag_allowed_ids)))

        sort_column = getattr(File, sort_by, File.filename)
        if sort_order == 'desc':
            stmt = stmt.order_by(sort_column.desc(), File.id.desc())
        else:
            stmt = stmt.order_by(sort_column.asc(), File.id.asc())

        # COUNT 不需要排序：把 ORDER BY 带进子查询会让 SQLite 先物化整表
        # 排序再计数（F 库 filename 搜索实测 0.99s → 0.55s，全库排序更明显）。
        if guest_policy is not None and guest_policy.has_tag_restriction:
            count_stmt = select(func.count()).select_from(stmt.order_by(None).subquery())
            total = int((await session.execute(count_stmt)).scalar() or 0)
        else:
            total = await _cached_search_total(session, stmt, query_str, search_type, scope_prefix=scope_prefix)
        result = await session.execute(stmt.offset((page - 1) * per_page).limit(per_page))
        files = result.scalars().all()

        if guest_policy is None:
            await _save_search_history(session, query_str, search_type)

        return {
            'files': _strip_fav_if_guest(
                await enrich_gallery_files_with_colors([f.to_gallery_dict() for f in files]),
                guest_policy,
            ),
            'total': total, 'page': page, 'per_page': per_page,
            'total_pages': (total + per_page - 1) // per_page if total else 0,
            'query': query_str, 'search_type': search_type,
        }


@search_router.get("/search/history")
async def get_search_history():
    async with get_db() as session:
        result = await session.execute(
            select(SearchHistory).order_by(SearchHistory.created_time.desc()).limit(MAX_SEARCH_HISTORY)
        )
        return [h.to_dict() for h in result.scalars().all()]


async def _search_description_file_ids(query_str: str) -> list[int]:
    from models.database import get_desc_db, FileDescription
    async with get_desc_db() as desc_session:
        desc_stmt = select(FileDescription.file_id).where(
            FileDescription.content.like(f'%{query_str}%')
        )
        result = await desc_session.execute(desc_stmt)
        return [int(row[0]) for row in result.all()]


async def _build_async_search(session, query_str: str, search_type: str):
    """构建异步搜索：filename 用 FTS5 子查询（无 IN 上限），description 查 descriptions.db"""
    stmt = select(File).where(File.is_excluded == 0)

    # 描述搜索走 descriptions.db
    if search_type == 'description':
        file_ids = await _search_description_file_ids(query_str)
        if not file_ids:
            return stmt.where(File.id == -1)
        return stmt.where(File.id.in_(file_ids[:_CHUNK_SIZE]))

    # filename 搜索
    if '*' in query_str:
        return stmt.where(File.filename.like(query_str.replace('*', '%')))

    try:
        fts_expr = _to_fts5_match(query_str)
        fts_probe = await session.execute(text(
            "SELECT rowid FROM files_fts WHERE filename MATCH :query LIMIT 1"
        ), {"query": fts_expr})
        has_fts_match = any(True for _ in fts_probe)
        if not has_fts_match:
            return stmt.where(File.filename.like(f'%{query_str}%'))
        fts_subq = (
            select(literal_column("rowid"))
            .select_from(text("files_fts"))
            .where(text("filename MATCH :fts_query"))
            .params(fts_query=fts_expr)
        )
        return stmt.where(File.id.in_(fts_subq))
    except Exception as e:
        logger.debug("FTS5 降级为 LIKE: %s", e)
        return stmt.where(File.filename.like(f'%{query_str}%'))


def _to_fts5_match(query_str: str) -> str:
    """将搜索表达式转为 FTS5 trigram MATCH 语法"""
    expr = query_str.strip()

    if expr.startswith('"') and expr.endswith('"'):
        inner = expr[1:-1]
        if len(inner) < 3:
            raise ValueError(f"trigram: term too short ({len(inner)} chars)")
        return expr

    if re.search(r'\b(AND|OR|NOT)\b', expr):
        clean = re.sub(r'\b(AND|OR|NOT)\b', ' ', expr)
        terms = [t.strip('"') for t in clean.split() if t.strip('" ')]
        if any(len(t) < 3 for t in terms):
            raise ValueError("trigram: some terms too short")
        return expr

    terms = expr.split()
    if any(len(t) < 3 for t in terms):
        raise ValueError("trigram: term too short")

    if len(terms) == 1:
        return f'"{expr}"'
    return ' AND '.join(f'"{t}"' for t in terms)


async def _save_search_history(session, query_str, search_type):
    try:
        async with session.begin_nested():
            await session.execute(
                sa_delete(SearchHistory).where(
                    SearchHistory.search_query == query_str,
                    SearchHistory.search_type == search_type,
                )
            )
            session.add(SearchHistory(search_query=query_str, search_type=search_type))
            count = (await session.execute(select(func.count(SearchHistory.id)))).scalar()
            if count > MAX_SEARCH_HISTORY:
                oldest = await session.execute(
                    select(SearchHistory).order_by(SearchHistory.created_time.asc())
                    .limit(count - MAX_SEARCH_HISTORY)
                )
                for item in oldest.scalars().all():
                    await session.delete(item)
    except Exception as e:
        logger.debug("保存搜索历史失败: %s", e)
