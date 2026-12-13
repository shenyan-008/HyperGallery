"""SSD 媒体缓存池管理与预热路由"""
from __future__ import annotations

import asyncio
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from services.media_ssd_cache import ALL_KINDS, media_ssd_cache

ssd_cache_router = APIRouter(prefix="/api/media/ssd-cache", tags=["ssd-cache"])


class SSDCacheClearBody(BaseModel):
    kind: Optional[str] = None


class SSDCachePrewarmBody(BaseModel):
    scope: str = "folder"  # folder | favorites
    folder: str = ""


@ssd_cache_router.get("/status")
async def get_ssd_cache_status():
    """获取 SSD 媒体缓存配置、空间占用、分类统计、命中率与预热状态"""
    return await asyncio.to_thread(media_ssd_cache.get_stats)


@ssd_cache_router.post("/config")
async def update_ssd_cache_config(body: dict[str, Any]):
    """实时保存 SSD 媒体缓存配置并立即生效"""
    try:
        updated = await asyncio.to_thread(media_ssd_cache.update_config, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stats = await asyncio.to_thread(media_ssd_cache.get_stats)
    return {"status": "ok", "config": updated, "stats": stats}


@ssd_cache_router.post("/evict")
async def trigger_ssd_cache_evict():
    """立即执行一次按当前策略的容量整理"""
    result = await asyncio.to_thread(media_ssd_cache.evict_if_needed, force=True)
    stats = await asyncio.to_thread(media_ssd_cache.get_stats)
    return {"status": "ok", **result, "stats": stats}


@ssd_cache_router.post("/clear")
async def clear_ssd_cache(body: SSDCacheClearBody):
    """按类别或全量清空 SSD 媒体缓存"""
    kind = (body.kind or "").strip() or None
    if kind is not None and kind != "video" and kind not in ALL_KINDS:
        raise HTTPException(status_code=400, detail=f"未知缓存类别: {kind}")
    result = await asyncio.to_thread(media_ssd_cache.clear_cache, kind)
    stats = await asyncio.to_thread(media_ssd_cache.get_stats)
    return {"status": "ok", **result, "stats": stats}


@ssd_cache_router.post("/prewarm")
async def start_ssd_prewarm(body: SSDCachePrewarmBody):
    """后台顺序预热指定文件夹或收藏夹到 SSD 缓存保护区"""
    scope = (body.scope or "folder").strip().lower()
    if scope not in ("folder", "favorites"):
        raise HTTPException(status_code=400, detail="scope 必须是 folder 或 favorites")
    return await asyncio.to_thread(
        media_ssd_cache.start_prewarm,
        scope=scope,
        folder=(body.folder or "").strip(),
    )


@ssd_cache_router.get("/prewarm/status")
async def get_ssd_prewarm_status():
    return media_ssd_cache.get_prewarm_status()


@ssd_cache_router.post("/prewarm/cancel")
async def cancel_ssd_prewarm():
    return {"status": "ok", "prewarm": media_ssd_cache.cancel_prewarm()}
