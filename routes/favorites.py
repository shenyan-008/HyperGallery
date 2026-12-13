"""收藏路由（异步 + 稳定排序）+ 批量操作"""
import asyncio
import logging
from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel
from typing import List
from sqlalchemy import select, func

from config import DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS
from models.database import get_db, File
from services.gallery_metadata import enrich_gallery_files_with_colors
from services.guest_access import (
    get_allowed_tag_file_ids,
    get_current_guest_policy,
    sqlalchemy_folder_condition,
)

logger = logging.getLogger(__name__)

favorites_router = APIRouter(prefix="/api", tags=["favorites"])
_CHUNK_SIZE = 500


def _chunked(values, size: int = _CHUNK_SIZE):
    items = list(values)
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _invalidate_view_caches() -> None:
    """清除画廊、统计、时间线、文件树缓存及收藏时间线持久化缓存。"""
    try:
        from routes.gallery import invalidate_gallery_cache, invalidate_stats_cache
        invalidate_gallery_cache()
        invalidate_stats_cache()
    except Exception:
        logger.debug("清除画廊/统计缓存跳过", exc_info=True)
    try:
        from routes.timeline import invalidate_timeline_cache
        invalidate_timeline_cache()
    except Exception:
        logger.debug("清除时间线缓存跳过", exc_info=True)
    try:
        from routes.file_tree import invalidate_tree_cache
        invalidate_tree_cache()
    except Exception:
        logger.debug("清除文件树缓存跳过", exc_info=True)
    try:
        from services import view_cache
        view_cache.invalidate("favorite-months")
    except Exception:
        logger.debug("清除收藏持久化视图缓存跳过", exc_info=True)


def _schedule_tag_directory_file_change(file_ids):
    """Notify the optional directory index after files.db state changes."""
    try:
        from services import tag_directory_index

        result = tag_directory_index.schedule_after_file_change(
            file_ids=file_ids,
            wait=False,
        )
        logger.info(
            "tag directory index scheduled after file state change: %s",
            result.get("status", "unknown"),
        )
    except Exception as exc:
        logger.warning("tag directory index file-state notification failed: %s", exc)


@favorites_router.post("/favorites/{file_id}")
async def toggle_favorite(file_id: int):
    async with get_db() as session:
        result = await session.execute(select(File).where(File.id == file_id))
        file_record = result.scalar_one_or_none()
        if not file_record:
            raise HTTPException(status_code=404, detail="文件不存在")
        file_record.is_favorite = 0 if file_record.is_favorite else 1
        response = {
            'status': 'ok', 'file_id': file_id,
            'is_favorite': file_record.is_favorite,
        }
    _invalidate_view_caches()
    return response


@favorites_router.get("/favorites")
async def get_favorites(
    page: int = Query(1, ge=1),
    per_page: int = Query(DEFAULT_PAGE_SIZE),
    sort_by: str = Query('filename'),
    sort_order: str = Query('asc'),
):
    if per_page not in PAGE_SIZE_OPTIONS:
        per_page = DEFAULT_PAGE_SIZE

    allowed_sort = {'filename', 'modified_time', 'created_time', 'size', 'resolution'}
    if sort_by not in allowed_sort:
        sort_by = 'filename'

    guest_policy = get_current_guest_policy()
    if guest_policy is not None and not guest_policy.can_area("favorites"):
        raise HTTPException(status_code=403, detail="管理员未开放收藏夹区域")

    folder_empty, folder_clause = sqlalchemy_folder_condition(File, guest_policy, "")
    if folder_empty:
        return {'files': [], 'total': 0, 'page': page, 'per_page': per_page, 'total_pages': 0}

    tag_allowed_ids = None
    if guest_policy is not None and guest_policy.has_tag_restriction:
        tag_allowed_ids = await asyncio.to_thread(get_allowed_tag_file_ids, guest_policy)
        if not tag_allowed_ids:
            return {'files': [], 'total': 0, 'page': page, 'per_page': per_page, 'total_pages': 0}

    async with get_db() as session:
        stmt = select(File).where(File.is_favorite == 1, File.is_excluded == 0)
        if folder_clause is not None:
            stmt = stmt.where(folder_clause)

        if tag_allowed_ids is not None and len(tag_allowed_ids) > _CHUNK_SIZE:
            sort_column = getattr(File, sort_by, File.filename)
            key_rows = []
            for chunk in _chunked(sorted(tag_allowed_ids), _CHUNK_SIZE):
                res = await session.execute(
                    stmt.where(File.id.in_(chunk)).with_only_columns(File.id, sort_column, maintain_column_froms=True)
                )
                key_rows.extend((int(r[0]), r[1]) for r in res.all())
            non_null = [pair for pair in key_rows if pair[1] is not None]
            nulls = [pair for pair in key_rows if pair[1] is None]
            if sort_order == 'desc':
                non_null.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
                nulls.sort(key=lambda pair: pair[0], reverse=True)
                ordered_ids = [pair[0] for pair in (non_null + nulls)]
            else:
                nulls.sort(key=lambda pair: pair[0])
                non_null.sort(key=lambda pair: (pair[1], pair[0]))
                ordered_ids = [pair[0] for pair in (nulls + non_null)]
            total = len(ordered_ids)
            start = (page - 1) * per_page
            page_ids = ordered_ids[start:start + per_page]
            by_id = {}
            for chunk in _chunked(page_ids, _CHUNK_SIZE):
                r = await session.execute(select(File).where(File.id.in_(chunk)))
                for item in r.scalars().all():
                    by_id[int(item.id)] = item
            files = [by_id[fid] for fid in page_ids if fid in by_id]
        else:
            if tag_allowed_ids is not None:
                stmt = stmt.where(File.id.in_(sorted(tag_allowed_ids)))
            sort_column = getattr(File, sort_by, File.filename)
            if sort_order == 'desc':
                stmt = stmt.order_by(sort_column.desc(), File.id.desc())
            else:
                stmt = stmt.order_by(sort_column.asc(), File.id.asc())

            # COUNT 不需要排序（原写法会先物化排序结果再计数）。
            count_stmt = select(func.count()).select_from(stmt.order_by(None).subquery())
            total = (await session.execute(count_stmt)).scalar()
            result = await session.execute(stmt.offset((page - 1) * per_page).limit(per_page))
            files = result.scalars().all()

        return {
            'files': await enrich_gallery_files_with_colors(
                [f.to_gallery_dict() for f in files]
            ),
            'total': total, 'page': page, 'per_page': per_page,
            'total_pages': (total + per_page - 1) // per_page,
        }


# ──────── 批量操作 ────────

class BatchIdsRequest(BaseModel):
    file_ids: List[int]


@favorites_router.post("/batch/favorite")
async def batch_favorite(req: BatchIdsRequest):
    """批量切换收藏状态（全部设为收藏）"""
    if not req.file_ids:
        raise HTTPException(status_code=400, detail="未选择文件")

    unique_ids = list(dict.fromkeys(int(fid) for fid in req.file_ids))
    async with get_db() as session:
        files = []
        for chunk in _chunked(unique_ids, _CHUNK_SIZE):
            result = await session.execute(
                select(File).where(File.id.in_(chunk))
            )
            files.extend(result.scalars().all())
        count = 0
        for f in files:
            if not f.is_favorite:
                f.is_favorite = 1
                count += 1
        response = {'status': 'ok', 'updated': count, 'total': len(files)}
    _invalidate_view_caches()
    return response


@favorites_router.post("/batch/unfavorite")
async def batch_unfavorite(req: BatchIdsRequest):
    """批量取消收藏"""
    if not req.file_ids:
        raise HTTPException(status_code=400, detail="未选择文件")

    unique_ids = list(dict.fromkeys(int(fid) for fid in req.file_ids))
    async with get_db() as session:
        files = []
        for chunk in _chunked(unique_ids, _CHUNK_SIZE):
            result = await session.execute(
                select(File).where(File.id.in_(chunk))
            )
            files.extend(result.scalars().all())
        count = 0
        for f in files:
            if f.is_favorite:
                f.is_favorite = 0
                count += 1
        response = {'status': 'ok', 'updated': count, 'total': len(files)}
    _invalidate_view_caches()
    return response


@favorites_router.post("/batch/exclude")
async def batch_exclude(req: BatchIdsRequest):
    """
    批量排除文件（软删除）。
    只设置 is_excluded=1，绝不删除源文件。
    排除后的文件不会出现在图库列表中。
    """
    if not req.file_ids:
        raise HTTPException(status_code=400, detail="未选择文件")

    unique_ids = list(dict.fromkeys(int(fid) for fid in req.file_ids))
    async with get_db() as session:
        files = []
        for chunk in _chunked(unique_ids, _CHUNK_SIZE):
            result = await session.execute(
                select(File).where(File.id.in_(chunk))
            )
            files.extend(result.scalars().all())
        count = 0
        changed_ids = []
        for f in files:
            if not f.is_excluded:
                f.is_excluded = 1
                count += 1
                changed_ids.append(int(f.id))
        if count:
            from services.file_directory_ledger import record_file_directory_change_async
            await record_file_directory_change_async(
                session, kind="exclude_files",
                file_ids=changed_ids,
            )
        logger.info("批量排除 %d 个文件（共选中 %d 个）", count, len(files))
        response = {'status': 'ok', 'excluded': count, 'total': len(files)}
    if count:
        _invalidate_view_caches()
        _schedule_tag_directory_file_change(changed_ids)
    return response


@favorites_router.post("/batch/unexclude")
async def batch_unexclude(req: BatchIdsRequest):
    """批量恢复排除的文件"""
    if not req.file_ids:
        raise HTTPException(status_code=400, detail="未选择文件")

    unique_ids = list(dict.fromkeys(int(fid) for fid in req.file_ids))
    async with get_db() as session:
        files = []
        for chunk in _chunked(unique_ids, _CHUNK_SIZE):
            result = await session.execute(
                select(File).where(File.id.in_(chunk))
            )
            files.extend(result.scalars().all())
        count = 0
        changed_ids = []
        for f in files:
            if f.is_excluded:
                f.is_excluded = 0
                count += 1
                changed_ids.append(int(f.id))
        if count:
            from services.file_directory_ledger import record_file_directory_change_async
            await record_file_directory_change_async(
                session, kind="unexclude_files",
                file_ids=changed_ids,
            )
        response = {'status': 'ok', 'restored': count, 'total': len(files)}
    if count:
        _invalidate_view_caches()
        _schedule_tag_directory_file_change(changed_ids)
    return response
