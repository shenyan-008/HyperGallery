"""以图搜视频路由（独立于以图搜图）。"""

import asyncio
import logging
import os

from fastapi import APIRouter, File as FastAPIFile, HTTPException, UploadFile
from sqlalchemy import or_, select

from models.database import File, get_db
from services.gallery_metadata import enrich_gallery_files_with_colors
from services.security import read_upload_limited, source_relative_path

logger = logging.getLogger(__name__)

video_search_router = APIRouter(prefix="/api", tags=["video_search"])


@video_search_router.post("/search/video-image")
async def search_video_by_image(image: UploadFile = FastAPIFile(...)):
    """以图搜视频 API。"""
    from services.guest_access import (
        check_guest_can_access_file_record_sync,
        get_current_guest_policy,
    )

    guest_policy = get_current_guest_policy()
    if guest_policy is not None and not guest_policy.can_search_mode("video_image"):
        raise HTTPException(status_code=403, detail="管理员未开放以图搜视频功能")
    if not image.filename:
        raise HTTPException(status_code=400, detail="文件名为空")

    content = await read_upload_limited(image, max_size=50 * 1024 * 1024)

    try:
        from services.video_search import get_video_search_engine

        engine = get_video_search_engine()
        if not engine._initialized:
            await asyncio.to_thread(engine.initialize)

        if engine.index is None or engine.index.ntotal == 0:
            return {
                "files": [],
                "total": 0,
                "message": "以图搜视频索引为空，请先执行更新操作构建索引",
            }

        results = await asyncio.to_thread(engine.search_videos, content)
        logger.info("以图搜视频引擎返回 %d 条结果", len(results))

        video_paths = [item["video_path"] for item in results]
        if not video_paths:
            return {"files": [], "total": 0, "message": "未找到相似视频"}

        async with get_db() as session:
            norm_paths = [os.path.normpath(path.replace('\\', os.sep).replace('/', os.sep)) for path in video_paths]
            basenames = [path.replace('\\', '/').rsplit('/', 1)[-1] for path in video_paths]
            records_by_id = {}
            for start in range(0, len(norm_paths), 250):
                chunk_paths = norm_paths[start:start + 250]
                chunk_names = basenames[start:start + 250]
                db_result = await session.execute(
                    select(File).where(
                        File.is_excluded == 0,
                        or_(
                            File.absolute_path.in_(chunk_paths),
                            File.filename.in_(chunk_names),
                        ),
                    )
                )
                for rec in db_result.scalars().all():
                    records_by_id[int(rec.id)] = rec
            records = list(records_by_id.values())
            records_map = {}
            rel_records = []
            for record in records:
                records_map[os.path.normpath(record.absolute_path.replace('\\', os.sep).replace('/', os.sep))] = record
                records_map[os.path.normpath(source_relative_path(record.relative_path))] = record
                rel_slash = (record.relative_path or '').replace('\\', '/').lstrip('/')
                rel_records.append((rel_slash, record))

            files = []
            for item in results:
                raw_vpath = item["video_path"]
                norm_path = os.path.normpath(raw_vpath.replace('\\', os.sep).replace('/', os.sep))
                record = records_map.get(norm_path)
                if not record:
                    cand_slash = raw_vpath.replace('\\', '/').rstrip('/')
                    record = next(
                        (
                            rec for rel_s, rec in rel_records
                            if rel_s and (cand_slash == rel_s or cand_slash.endswith('/' + rel_s))
                        ),
                        None,
                    )
                if not record:
                    continue
                if guest_policy is not None:
                    allowed = await asyncio.to_thread(
                        check_guest_can_access_file_record_sync, guest_policy, record
                    )
                    if not allowed:
                        continue
                data = record.to_gallery_dict()
                if guest_policy is not None and not guest_policy.can_area("favorites"):
                    data["is_favorite"] = 0
                data["file_type"] = "video"
                data["similarity"] = item["best_similarity"]
                data["best_similarity"] = item["best_similarity"]
                data["best_match_time_sec"] = item["best_match_time_sec"]
                data["match_segments"] = item["match_segments"]
                files.append(data)

        message = "" if files else "未找到相似视频"
        return {
            "files": await enrich_gallery_files_with_colors(files),
            "total": len(files),
            "message": message,
        }
    except Exception as exc:
        from services.memory_guard import InsufficientMemoryError
        if isinstance(exc, InsufficientMemoryError):
            raise
        logger.error("以图搜视频失败: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
