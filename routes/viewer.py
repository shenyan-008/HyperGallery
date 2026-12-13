"""查看器路由（异步 + 路径安全 + 视频实时转码）"""
import asyncio
import os
import logging
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse, Response
from pydantic import BaseModel
from sqlalchemy import select

from config import SOURCE_DIR, ALL_SUPPORTED_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from models.database import get_db, File, get_tag_db, FileTag, Tag
from services.media_io_scheduler import (
    TrackedFileResponse,
    media_io_tracker,
    prewarm_native_video_head_tail,
    pull_first_chunk_cancellable,
    transcode_registry,
    wrap_cancellable_transcode_stream,
)
from services.media_ssd_cache import (
    KIND_ORIGINAL_IMAGE,
    KIND_VIDEO_TRANSCODE,
    get_or_build_viewport_image,
    media_ssd_cache,
)
from services.video_codec_cache import (
    classify_video_playback_mode,
    ensure_remux_cached_mp4,
    should_prefer_hls,
    tee_transcode_stream_to_ssd,
)
from services.security import safe_join
from services.tag_store import TAG_STORE_SOURCES, format_tag_key
from services.guest_access import (
    assert_guest_can_access_file_record_sync,
    assert_guest_can_access_path_sync,
    get_current_guest_policy,
    is_tag_key_allowed_for_guest,
)


async def _enforce_guest_media_path(rel_path: str) -> None:
    policy = get_current_guest_policy()
    if policy is not None:
        await asyncio.to_thread(assert_guest_can_access_path_sync, policy, rel_path)

logger = logging.getLogger(__name__)

viewer_router = APIRouter(prefix="/api", tags=["viewer"])

_SANDBOXED_MEDIA_TYPES = frozenset({
    'image/svg+xml',
    'application/pdf',
    'text/html',
    'application/xhtml+xml',
    'text/xml',
    'application/xml',
    'application/javascript',
    'text/javascript',
})
_SANDBOXED_EXTENSIONS = frozenset({
    '.svg', '.svgz', '.pdf', '.html', '.htm', '.xhtml', '.xml', '.js', '.mjs',
})


@viewer_router.get("/file/{file_path:path}")
async def get_file(file_path: str, request: Request):
    """获取原文件（路径安全校验 + 符号链接边界 + 异步文件访问 + 浏览器强缓存 + 大文件流式返回）"""
    import asyncio
    import mimetypes
    from email.utils import formatdate

    logger.info("[/api/file] 请求路径: %s", file_path)

    try:
        abs_path = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    except Exception as e:
        logger.error("[/api/file] safe_join 失败: %s -> %s", file_path, e)
        raise

    safe_rel = os.path.relpath(abs_path, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)

    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")

    logger.info("[/api/file] 解析后绝对路径: %s", abs_path)

    def _check():
        exists = os.path.isfile(abs_path)
        logger.info("[/api/file] 文件存在: %s", exists)
        if not exists:
            return None
        return os.stat(abs_path)

    stat_result = await asyncio.to_thread(_check)
    if stat_result is None:
        logger.warning("[/api/file] 文件不存在: %s", abs_path)
        raise HTTPException(status_code=404, detail="文件不存在")

    media_type = mimetypes.guess_type(abs_path)[0] or 'application/octet-stream'
    logger.info("[/api/file] 返回文件: %s (%.1f KB, %s)", abs_path, stat_result.st_size/1024, media_type)

    # 稳定 ETag：基于文件大小 + mtime，文件变化后自然失效
    mtime_ns = getattr(stat_result, 'st_mtime_ns', None)
    if mtime_ns is None:
        mtime_ns = int(stat_result.st_mtime * 1_000_000_000)
    etag = '"%x-%x"' % (mtime_ns & 0xFFFFFFFFFFFFFFFF, stat_result.st_size)

    # Last-Modified 用 email.utils 生成标准 GMT 格式，避免手动格式化出错
    try:
        last_modified = formatdate(stat_result.st_mtime, usegmt=True)
    except (OSError, ValueError, OverflowError):
        last_modified = None

    cache_headers = {
        "Cache-Control": "public, max-age=0, must-revalidate",  # 每次回源验证，未变更则 304 零传输
        "ETag": etag,
        # I-0571：原图/视频都是已压缩数据，必须显式 identity 跳过 GZipMiddleware。
        # 否则 app.py 的 GZipMiddleware(minimum_size=500) 会用单核 zlib 把 ~500MB 的
        # JPEG 重压一遍实测 168.6MB/s → 38.6MB/s，体积几乎不变（497MB→496MB）。
        "Content-Encoding": "identity",
        "X-Content-Type-Options": "nosniff",
        "X-IO-Load": media_io_tracker.get_load_level(),
    }
    if ext in _SANDBOXED_EXTENSIONS or media_type in _SANDBOXED_MEDIA_TYPES:
        # 防止 SVG / PDF 等潜在脚本载体在同源上下文执行 JS（绕过 CSRF 保护）
        cache_headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
    if last_modified:
        cache_headers["Last-Modified"] = last_modified

    # 304 Not Modified：浏览器已有缓存时零传输
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=cache_headers)

    if last_modified and request.headers.get("if-modified-since") == last_modified:
        return Response(status_code=304, headers=cache_headers)

    from datetime import datetime
    try:
        mtime_dt = datetime.fromtimestamp(stat_result.st_mtime)
        mtime_valid = 1970 <= mtime_dt.year <= datetime.now().year + 1
    except (OSError, ValueError, OverflowError):
        mtime_valid = False

    if mtime_valid:
        serve_path = abs_path
        serve_stat = stat_result
        cache_status = "bypass"
        if ext in IMAGE_EXTENSIONS:
            safe_rel = os.path.relpath(abs_path, os.path.normpath(os.path.abspath(SOURCE_DIR)))
            ssd_hit = await asyncio.to_thread(
                media_ssd_cache.get_entry,
                KIND_ORIGINAL_IMAGE,
                safe_rel,
                int(stat_result.st_size),
                int(mtime_ns),
            )
            if ssd_hit and ssd_hit.get("path") and os.path.isfile(ssd_hit["path"]):
                serve_path = ssd_hit["path"]
                try:
                    serve_stat = os.stat(serve_path)
                    cache_status = "hit"
                except OSError:
                    serve_path = abs_path
                    serve_stat = stat_result
                    cache_status = "miss"
            else:
                cache_status = "miss"
                # 仅在复访 >=2 次或用户开启“首次浏览即缓存”时异步入池，默认防冷图污染 SSD 寿命
                cfg = media_ssd_cache.get_config()
                if media_ssd_cache.is_kind_enabled(KIND_ORIGINAL_IMAGE, cfg):
                    max_orig = media_ssd_cache.max_item_bytes_for_kind(KIND_ORIGINAL_IMAGE, cfg)
                    if 0 < int(stat_result.st_size) <= max_orig:
                        visits = await asyncio.to_thread(
                            media_ssd_cache.record_original_visit,
                            safe_rel,
                            int(stat_result.st_size),
                            int(mtime_ns),
                        )
                        if visits >= 2:
                            media_ssd_cache.schedule_original_copy_async(
                                abs_path, safe_rel, int(stat_result.st_size), int(mtime_ns), zone="protected"
                            )
                        elif cfg.get("original_first_visit_cache"):
                            media_ssd_cache.schedule_original_copy_async(
                                abs_path, safe_rel, int(stat_result.st_size), int(mtime_ns), zone="probation"
                            )
        resp_headers = {**cache_headers, "X-Media-Cache": cache_status}
        response = TrackedFileResponse(
            serve_path,
            media_type=media_type,
            stat_result=serve_stat,
            headers=resp_headers,
        )
        # I-0577：Starlette 默认 64KB 一块，一块一次事件循环往返（27.8MB = 425 次）。
        # 页面同时还在拉缩略图/时间线时，这条大流会被饿死：实测同一文件在查看器里
        # 网络耗时 1.6~3.9s（≈9MB/s），而空闲时只要 0.16s（176MB/s）。改成 4MB 一块，
        # 事件循环往返降到 7 次，抗干扰能力大幅提升。
        response.chunk_size = 4 * 1024 * 1024
        return response

    # 时间戳异常：不能整文件读入内存，改为分块流式返回
    logger.warning("[/api/file] 时间戳异常，使用 StreamingResponse 流式返回: %s", abs_path)

    def _iterfile():
        started = media_io_tracker.begin_original_read()
        sent = 0
        try:
            with open(abs_path, 'rb') as f:
                while chunk := f.read(1024 * 1024):
                    sent += len(chunk)
                    yield chunk
        finally:
            media_io_tracker.end_original_read(sent, started)

    return StreamingResponse(
        _iterfile(),
        media_type=media_type,
        headers={**cache_headers, "Content-Length": str(stat_result.st_size)},
    )


@viewer_router.get("/file-viewport/{file_path:path}")
async def get_file_viewport(file_path: str, request: Request, max_edge: int = 0):
    """超大原图（>12MB / >20MP）的 2K/4K 视口高清中间层（自动落盘 SSD 缓存，放大后再无缝切无损原图）"""
    try:
        abs_path = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    except Exception:
        raise HTTPException(status_code=400, detail="非法文件路径")

    safe_rel = os.path.relpath(abs_path, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)

    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in IMAGE_EXTENSIONS or ext in _SANDBOXED_EXTENSIONS or ext == ".gif":
        raise HTTPException(status_code=404, detail="该类型不适用视口预览层")

    def _stat():
        if not os.path.isfile(abs_path):
            return None
        return os.stat(abs_path)

    st = await asyncio.to_thread(_stat)
    if st is None:
        raise HTTPException(status_code=404, detail="文件不存在")

    cfg = media_ssd_cache.get_config()
    eff_edge = int(max_edge) if (1024 <= int(max_edge or 0) <= 4096) else int(cfg.get("viewport_max_edge") or 2560)
    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    etag = '"vp-%x-%x-%d"' % (mtime_ns & 0xFFFFFFFFFFFFFFFF, int(st.st_size), eff_edge)
    base_headers = {
        "Cache-Control": "public, max-age=86400",
        "ETag": etag,
        "Content-Encoding": "identity",
        "X-Content-Type-Options": "nosniff",
        "X-Viewport-Proxy": "1",
        "X-IO-Load": media_io_tracker.get_load_level(),
    }
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=base_headers)

    safe_rel = os.path.relpath(abs_path, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    res = await asyncio.to_thread(
        get_or_build_viewport_image,
        abs_path,
        safe_rel,
        int(st.st_size),
        mtime_ns,
        max_edge=eff_edge,
    )
    if not res:
        raise HTTPException(status_code=404, detail="视口预览图不可用")

    headers = {
        **base_headers,
        "X-Media-Cache": "hit" if res.get("cache_hit") else "miss",
    }
    media_type = str(res.get("media_type") or "image/webp")
    if res.get("path") and os.path.isfile(res["path"]):
        return TrackedFileResponse(res["path"], media_type=media_type, headers=headers)
    raw_bytes = res.get("data") or b""
    return Response(content=raw_bytes, media_type=media_type, headers=headers)


@viewer_router.get("/video/{file_path:path}")
async def serve_video(file_path: str, request: Request, sid: str = ""):
    """获取视频文件（L1 原生直放 / L2 极速零损 Remux 进 SSD / L3 3级算力转码+边播边存 SSD + 同会话单飞）"""
    abs_source = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    from services.media_tools import ffmpeg_executable
    from services.video import get_playable_video, ffmpeg_transcode_stream

    ext = os.path.splitext(abs_source)[1].lower()
    if ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")
    play_path, needs_transcode = get_playable_video(safe_rel, ext)

    if not play_path:
        raise HTTPException(status_code=404, detail="视频文件不存在")

    actual_ext = os.path.splitext(play_path)[1].lower()
    plan = await asyncio.to_thread(classify_video_playback_mode, play_path, actual_ext)
    playback_mode = str(plan.get("mode") or ("transcode" if needs_transcode else "direct"))
    codec_info = plan.get("info") or {}
    try:
        st_play = os.stat(play_path)
        play_size = int(st_play.st_size)
        play_mtime_ns = int(getattr(st_play, "st_mtime_ns", int(st_play.st_mtime * 1e9)))
    except OSError:
        play_size, play_mtime_ns = 0, 0

    # L1：真原生兼容（Direct Play），0 算力直出
    if not needs_transcode and playback_mode == "direct":
        if sid:
            transcode_registry.cancel_session(sid, reason="switched_native")
            from services.video_hls_cache import hls_manager
            hls_manager.cancel_session(sid)
        media_type_map = {
            '.mp4': 'video/mp4', '.webm': 'video/webm',
            '.ogg': 'video/ogg', '.ogv': 'video/ogg',
        }
        media_type = media_type_map.get(actual_ext, 'video/mp4')
        # I-0571：视频同理，压缩已压好的媒体数据只会烧 CPU 并拖垮吞吐
        return FileResponse(
            play_path, media_type=media_type,
            headers={
                "Content-Encoding": "identity",
                "X-Content-Type-Options": "nosniff",
                "X-Playback-Mode": "direct",
            },
        )

    # L2：容器不对或仅音频不兼容，但视频本身是 8-bit H.264 → 极速零损 Remux 落盘 SSD（不唤醒 GPU）
    if playback_mode in ("remux", "remux_audio"):
        remux_res = await ensure_remux_cached_mp4(
            play_path,
            safe_rel,
            audio_transcode=(playback_mode == "remux_audio"),
            is_disconnected=request.is_disconnected,
        )
        if remux_res and remux_res.get("path") and os.path.isfile(remux_res["path"]):
            if sid:
                transcode_registry.cancel_session(sid, reason="switched_remux")
                from services.video_hls_cache import hls_manager
                hls_manager.cancel_session(sid)
            return FileResponse(
                remux_res["path"],
                media_type="video/mp4",
                headers={
                    "Content-Encoding": "identity",
                    "X-Content-Type-Options": "nosniff",
                    "X-Playback-Mode": playback_mode,
                    "X-Transcode-Route": "ssd-cache:remux" if remux_res.get("cache_hit") else f"local-remux:{remux_res.get('mode')}",
                    "X-Media-Cache": "hit" if remux_res.get("cache_hit") else "miss",
                },
            )

    # L3 缓存快路径：若该视频已完成过一次转码并落在 SSD 缓存池，直接当原生 MP4 毫秒 206 Range 播放！
    if play_size > 0:
        ssd_vid = await asyncio.to_thread(
            media_ssd_cache.get_entry, KIND_VIDEO_TRANSCODE, safe_rel, play_size, play_mtime_ns, "original_mp4"
        )
        if ssd_vid and ssd_vid.get("path") and os.path.isfile(ssd_vid["path"]):
            if sid:
                transcode_registry.cancel_session(sid, reason="switched_cached_video")
                from services.video_hls_cache import hls_manager
                hls_manager.cancel_session(sid)
            return FileResponse(
                ssd_vid["path"],
                media_type="video/mp4",
                headers={
                    "Content-Encoding": "identity",
                    "X-Content-Type-Options": "nosniff",
                    "X-Playback-Mode": "cached",
                    "X-Transcode-Route": "ssd-cache:transcode",
                    "X-Media-Cache": "hit",
                },
            )

    # 决定是否对本次流式转码启用“边播边存 SSD”（长片由 Phase 3 HLS 分片接管，短中片 Tee 落盘）
    if sid:
        from services.video_hls_cache import hls_manager
        hls_manager.cancel_session(sid)
    dur_sec = float(codec_info.get("duration") or 0.0)
    enable_tee = not should_prefer_hls(dur_sec, "original")

    from services import remote_compute as _rc
    from services.video import detect_local_gpu_video_encoder

    # 3 级优先级：1. 本机 GPU 硬件转码（非仅远程模式） → 2. 远程算力节点 → 3. 本机 CPU libx264
    if not _rc.is_remote_only("video_transcode") and ffmpeg_executable() is not None:
        local_hwenc = await asyncio.to_thread(detect_local_gpu_video_encoder)
        if local_hwenc:
            lease = transcode_registry.acquire(sid)
            hw_gen = ffmpeg_transcode_stream(play_path, encoder=local_hwenc)
            try:
                first_hw_chunk = await pull_first_chunk_cancellable(hw_gen, lease, request)
            except Exception as exc:
                await hw_gen.aclose()
                lease.release()
                logger.warning("本机 GPU(%s) 转码失败(%s)，尝试算力节点/CPU 降级: %s", local_hwenc, type(exc).__name__, safe_rel)
            else:
                if first_hw_chunk is None:
                    await hw_gen.aclose()
                    cancelled = lease.cancel_event.is_set()
                    lease.release()
                    if cancelled:
                        return Response(status_code=204)
                    logger.warning("本机 GPU(%s) 转码返回空流，尝试算力节点/CPU 降级: %s", local_hwenc, safe_rel)
                else:
                    logger.info("本机 GPU(%s) 实时转码请求: %s (%s)", local_hwenc, safe_rel, ext)
                    raw_stream = wrap_cancellable_transcode_stream(hw_gen, lease, request, first_chunk=first_hw_chunk)
                    return StreamingResponse(
                        tee_transcode_stream_to_ssd(
                            raw_stream,
                            safe_rel=safe_rel,
                            src_size=play_size,
                            mtime_ns=play_mtime_ns,
                            variant="original_mp4",
                            lease=lease,
                            enable_cache=enable_tee,
                        ),
                        media_type="video/mp4",
                        headers={
                            "Cache-Control": "no-cache",
                            "Accept-Ranges": "none",
                            "Content-Encoding": "identity",
                            "X-Content-Type-Options": "nosniff",
                            "X-Transcode-Route": f"local-gpu:{local_hwenc}",
                            "X-Media-Cache": "miss",
                        },
                    )

    if _rc.should_try_remote("video_transcode"):
        remote_targets = await asyncio.to_thread(_rc._candidate_targets, "video_transcode")
        if remote_targets:
            logger.info("远程算力实时转码请求: %s (%s) -> %s", safe_rel, ext, remote_targets[0]["node_id"])
            lease = transcode_registry.acquire(sid)
            remote_gen = _rc.remote_transcode_video_stream(play_path, ext)
            try:
                first_chunk = await pull_first_chunk_cancellable(remote_gen, lease, request)
            except Exception as exc:
                await remote_gen.aclose()
                lease.release()
                _rc.clear_probe_cache()
                if _rc.is_remote_only("video_transcode"):
                    raise HTTPException(
                        status_code=503,
                        detail="远程算力节点不可用（当前为仅远程视频转码模式，未在本地执行转码）",
                    ) from exc
                logger.warning("远程视频转码连接失败(%s)，降级本地 FFmpeg: %s", type(exc).__name__, safe_rel)
            else:
                if first_chunk is None:
                    await remote_gen.aclose()
                    cancelled = lease.cancel_event.is_set()
                    lease.release()
                    if cancelled:
                        return Response(status_code=204)
                    if _rc.is_remote_only("video_transcode"):
                        raise HTTPException(
                            status_code=503,
                            detail="远程算力节点未返回有效转码流（当前为仅远程视频转码模式）",
                        )
                    logger.warning("远程视频转码返回空流，降级本地 FFmpeg: %s", safe_rel)
                else:
                    raw_stream = wrap_cancellable_transcode_stream(remote_gen, lease, request, first_chunk=first_chunk)
                    return StreamingResponse(
                        tee_transcode_stream_to_ssd(
                            raw_stream,
                            safe_rel=safe_rel,
                            src_size=play_size,
                            mtime_ns=play_mtime_ns,
                            variant="original_mp4",
                            lease=lease,
                            enable_cache=enable_tee,
                        ),
                        media_type="video/mp4",
                        headers={
                            "Cache-Control": "no-cache",
                            "Accept-Ranges": "none",
                            "Content-Encoding": "identity",
                            "X-Content-Type-Options": "nosniff",
                            "X-Transcode-Route": "remote",
                            "X-Media-Cache": "miss",
                        },
                    )
        elif _rc.is_remote_only("video_transcode"):
            raise HTTPException(
                status_code=503,
                detail="远程算力节点不可用（当前为仅远程视频转码模式，未在本地执行转码）",
            )
        else:
            logger.warning("远程视频转码节点不可用，降级本地 FFmpeg: %s", safe_rel)

    if ffmpeg_executable() is None:
        raise HTTPException(status_code=503, detail="视频转码需要 FFmpeg（系统或项目依赖）")
    logger.info("本机 CPU 实时转码请求: %s (%s)", safe_rel, ext)
    lease = transcode_registry.acquire(sid)
    cpu_gen = ffmpeg_transcode_stream(play_path, encoder="libx264")
    raw_stream = wrap_cancellable_transcode_stream(cpu_gen, lease, request)
    return StreamingResponse(
        tee_transcode_stream_to_ssd(
            raw_stream,
            safe_rel=safe_rel,
            src_size=play_size,
            mtime_ns=play_mtime_ns,
            variant="original_mp4",
            lease=lease,
            enable_cache=enable_tee,
        ),
        media_type="video/mp4",
        headers={
            "Cache-Control": "no-cache",
            "Accept-Ranges": "none",
            "Content-Encoding": "identity",  # I-0571：转码流已是 mp4，禁止再 GZip
            "X-Content-Type-Options": "nosniff",
            "X-Transcode-Route": "local-cpu",
            "X-Media-Cache": "miss",
        },
    )


@viewer_router.get("/video-sprite-meta/{file_path:path}")
async def get_video_sprite_meta(file_path: str, request: Request):
    """按需生成并返回视频进度条悬停雪碧图元数据（串行队列 + 断连立杀 FFmpeg）"""
    abs_source = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    ext = os.path.splitext(abs_source)[1].lower()
    if ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")
    from services.video import get_playable_video
    from services.video_sprite import get_or_generate_sprite_async

    play_path, _ = get_playable_video(safe_rel, ext)
    if not play_path or not os.path.isfile(play_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")

    res = await get_or_generate_sprite_async(play_path, is_disconnected=request.is_disconnected)
    if not res:
        return {"available": False}
    meta, _ = res
    from urllib.parse import quote
    encoded_rel = quote(safe_rel.replace("\\", "/"), safe="/")
    return {
        "available": True,
        "url": f"/api/video-sprite-image/{encoded_rel}?v={meta['key']}",
        **meta,
    }


@viewer_router.get("/video-sprite-image/{file_path:path}")
async def get_video_sprite_image(file_path: str, request: Request):
    """返回已缓存的视频进度条预览雪碧图 JPEG"""
    abs_source = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    ext = os.path.splitext(abs_source)[1].lower()
    if ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")
    from services.video import get_playable_video
    from services.video_sprite import get_or_generate_sprite_async

    play_path, _ = get_playable_video(safe_rel, ext)
    if not play_path or not os.path.isfile(play_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")

    res = await get_or_generate_sprite_async(play_path, is_disconnected=request.is_disconnected)
    if not res:
        raise HTTPException(status_code=404, detail="雪碧图不可用")
    _, jpg_path = res
    return FileResponse(
        jpg_path,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "public, max-age=86400",
            "Content-Encoding": "identity",
            "X-Content-Type-Options": "nosniff",
        },
    )


@viewer_router.get("/video-meta/{file_path:path}")
async def get_video_meta(file_path: str):
    """获取视频播放元数据（时长、可选清晰度、同目录外挂字幕列表）"""
    abs_source = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    ext = os.path.splitext(abs_source)[1].lower()
    if ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")
    from services.video import get_playable_video
    from services.video_playback import get_video_playback_meta

    play_path, needs_transcode = get_playable_video(safe_rel, ext)
    if not play_path or not os.path.isfile(play_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")

    return await asyncio.to_thread(get_video_playback_meta, abs_source, play_path, safe_rel, needs_transcode)


@viewer_router.get("/video-stream/{file_path:path}")
async def serve_video_quality_stream(
    file_path: str,
    request: Request,
    q: str = "original",
    start: float = 0.0,
    sid: str = "",
):
    """支持清晰度切换（original/1080p/720p/480p）与任意时间点 -ss 秒跳的视频流（同会话单飞秒杀旧流）"""
    abs_source = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    ext = os.path.splitext(abs_source)[1].lower()
    if ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")
    from services.video import get_playable_video
    from services.video_playback import QUALITY_PRESETS, stream_seekable_transcode

    play_path, needs_transcode = get_playable_video(safe_rel, ext)
    if not play_path or not os.path.isfile(play_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")

    clean_q = (q or "original").lower()
    actual_ext = os.path.splitext(play_path)[1].lower()
    try:
        st_play = os.stat(play_path)
        play_size = int(st_play.st_size)
        play_mtime_ns = int(getattr(st_play, "st_mtime_ns", int(st_play.st_mtime * 1e9)))
    except OSError:
        play_size, play_mtime_ns = 0, 0

    if sid:
        from services.video_hls_cache import hls_manager
        hls_manager.cancel_session(sid)

    plan_stream = await asyncio.to_thread(classify_video_playback_mode, play_path, actual_ext)
    stream_codec_info = plan_stream.get("info") or {}
    stream_dur_sec = float(stream_codec_info.get("duration") or 0.0)

    if clean_q == "original" and start <= 0.05:
        playback_mode = str(plan_stream.get("mode") or ("transcode" if needs_transcode else "direct"))
        if not needs_transcode and playback_mode == "direct":
            if sid:
                transcode_registry.cancel_session(sid, reason="switched_native")
            media_type_map = {
                '.mp4': 'video/mp4', '.webm': 'video/webm',
                '.ogg': 'video/ogg', '.ogv': 'video/ogg',
            }
            return FileResponse(
                play_path,
                media_type=media_type_map.get(actual_ext, 'video/mp4'),
                headers={
                    "Content-Encoding": "identity",
                    "X-Content-Type-Options": "nosniff",
                    "X-Playback-Mode": "direct",
                },
            )
        if playback_mode in ("remux", "remux_audio"):
            remux_res = await ensure_remux_cached_mp4(
                play_path,
                safe_rel,
                audio_transcode=(playback_mode == "remux_audio"),
                is_disconnected=request.is_disconnected,
            )
            if remux_res and remux_res.get("path") and os.path.isfile(remux_res["path"]):
                if sid:
                    transcode_registry.cancel_session(sid, reason="switched_remux")
                return FileResponse(
                    remux_res["path"],
                    media_type="video/mp4",
                    headers={
                        "Content-Encoding": "identity",
                        "X-Content-Type-Options": "nosniff",
                        "X-Playback-Mode": playback_mode,
                        "X-Transcode-Route": "ssd-cache:remux" if remux_res.get("cache_hit") else f"local-remux:{remux_res.get('mode')}",
                        "X-Media-Cache": "hit" if remux_res.get("cache_hit") else "miss",
                    },
                )

    if clean_q not in QUALITY_PRESETS:
        clean_q = "original"

    # 若从头播放该清晰度且已命中 SSD 缓存成品，直接 206 Range 秒放！
    variant_key = f"{clean_q}_mp4"
    enable_stream_tee = (start <= 0.05) and not should_prefer_hls(stream_dur_sec, clean_q)
    if start <= 0.05 and play_size > 0:
        ssd_q_hit = await asyncio.to_thread(
            media_ssd_cache.get_entry, KIND_VIDEO_TRANSCODE, safe_rel, play_size, play_mtime_ns, variant_key
        )
        if ssd_q_hit and ssd_q_hit.get("path") and os.path.isfile(ssd_q_hit["path"]):
            if sid:
                transcode_registry.cancel_session(sid, reason="switched_cached_quality")
            return FileResponse(
                ssd_q_hit["path"],
                media_type="video/mp4",
                headers={
                    "Content-Encoding": "identity",
                    "X-Content-Type-Options": "nosniff",
                    "X-Video-Quality": clean_q,
                    "X-Transcode-Route": "ssd-cache:transcode",
                    "X-Media-Cache": "hit",
                },
            )
    from services import remote_compute as _rc
    from services.media_tools import ffmpeg_executable
    from services.video import detect_local_gpu_video_encoder

    # 3 级优先级：1. 本机 GPU 硬件转码 → 2. 远程算力节点（原画/起始段） → 3. 本机 CPU libx264
    if not _rc.is_remote_only("video_transcode") and ffmpeg_executable() is not None:
        local_hwenc = await asyncio.to_thread(detect_local_gpu_video_encoder)
        if local_hwenc:
            lease = transcode_registry.acquire(sid)
            hw_gen = stream_seekable_transcode(play_path, quality=clean_q, start_sec=start, encoder=local_hwenc)
            try:
                first_hw_chunk = await pull_first_chunk_cancellable(hw_gen, lease, request)
            except Exception as exc:
                await hw_gen.aclose()
                lease.release()
                logger.warning("本机 GPU(%s) 分级转码失败(%s)，降级处理: %s", local_hwenc, type(exc).__name__, safe_rel)
            else:
                if first_hw_chunk is None:
                    await hw_gen.aclose()
                    cancelled = lease.cancel_event.is_set()
                    lease.release()
                    if cancelled:
                        return Response(status_code=204)
                    logger.warning("本机 GPU(%s) 分级转码返回空流，降级处理: %s", local_hwenc, safe_rel)
                else:
                    raw_hw = wrap_cancellable_transcode_stream(hw_gen, lease, request, first_chunk=first_hw_chunk)
                    return StreamingResponse(
                        tee_transcode_stream_to_ssd(
                            raw_hw,
                            safe_rel=safe_rel,
                            src_size=play_size,
                            mtime_ns=play_mtime_ns,
                            variant=variant_key,
                            lease=lease,
                            enable_cache=enable_stream_tee,
                        ),
                        media_type="video/mp4",
                        headers={
                            "Cache-Control": "no-cache",
                            "Accept-Ranges": "none",
                            "Content-Encoding": "identity",
                            "X-Content-Type-Options": "nosniff",
                            "X-Video-Quality": clean_q,
                            "X-Video-Start": f"{max(0.0, float(start or 0.0)):.3f}",
                            "X-Transcode-Route": f"local-gpu:{local_hwenc}",
                            "X-Media-Cache": "miss",
                        },
                    )

    if clean_q == "original" and start <= 0.05 and _rc.should_try_remote("video_transcode"):
        remote_targets = await asyncio.to_thread(_rc._candidate_targets, "video_transcode")
        if remote_targets:
            lease = transcode_registry.acquire(sid)
            remote_gen = _rc.remote_transcode_video_stream(play_path, ext)
            try:
                first_remote_chunk = await pull_first_chunk_cancellable(remote_gen, lease, request)
            except Exception:
                await remote_gen.aclose()
                lease.release()
                _rc.clear_probe_cache()
            else:
                if first_remote_chunk is None:
                    await remote_gen.aclose()
                    cancelled = lease.cancel_event.is_set()
                    lease.release()
                    if cancelled:
                        return Response(status_code=204)
                    _rc.clear_probe_cache()
                else:
                    raw_remote = wrap_cancellable_transcode_stream(remote_gen, lease, request, first_chunk=first_remote_chunk)
                    return StreamingResponse(
                        tee_transcode_stream_to_ssd(
                            raw_remote,
                            safe_rel=safe_rel,
                            src_size=play_size,
                            mtime_ns=play_mtime_ns,
                            variant=variant_key,
                            lease=lease,
                            enable_cache=enable_stream_tee,
                        ),
                        media_type="video/mp4",
                        headers={
                            "Cache-Control": "no-cache",
                            "Accept-Ranges": "none",
                            "Content-Encoding": "identity",
                            "X-Content-Type-Options": "nosniff",
                            "X-Video-Quality": clean_q,
                            "X-Video-Start": f"{max(0.0, float(start or 0.0)):.3f}",
                            "X-Transcode-Route": "remote",
                            "X-Media-Cache": "miss",
                        },
                    )

    lease = transcode_registry.acquire(sid)
    cpu_gen = stream_seekable_transcode(play_path, quality=clean_q, start_sec=start, encoder="libx264")
    raw_cpu = wrap_cancellable_transcode_stream(cpu_gen, lease, request)
    return StreamingResponse(
        tee_transcode_stream_to_ssd(
            raw_cpu,
            safe_rel=safe_rel,
            src_size=play_size,
            mtime_ns=play_mtime_ns,
            variant=variant_key,
            lease=lease,
            enable_cache=enable_stream_tee,
        ),
        media_type="video/mp4",
        headers={
            "Cache-Control": "no-cache",
            "Accept-Ranges": "none",
            "Content-Encoding": "identity",
            "X-Content-Type-Options": "nosniff",
            "X-Video-Quality": clean_q,
            "X-Video-Start": f"{max(0.0, float(start or 0.0)):.3f}",
            "X-Transcode-Route": "local-cpu",
            "X-Media-Cache": "miss",
        },
    )


class _MediaPrewarmRequest(BaseModel):
    relative_path: str


@viewer_router.get("/video-hls-playlist/{file_path:path}")
async def get_video_hls_playlist(file_path: str, q: str = "original", sid: str = ""):
    """返回标准 VOD fMP4 HLS M3U8 列表（每片 4s，按需生成并落入统一 SSD 缓存池）"""
    from urllib.parse import quote
    from services.media_tools import ffmpeg_executable
    from services.video import get_playable_video
    from services.video_hls_cache import hls_manager

    if ffmpeg_executable() is None:
        raise HTTPException(status_code=503, detail="HLS 视频分片需要 FFmpeg")

    abs_source = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    ext = os.path.splitext(abs_source)[1].lower()
    if ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")

    play_path, _ = get_playable_video(safe_rel, ext)
    if not play_path or not os.path.isfile(play_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")

    if sid:
        transcode_registry.cancel_session(sid, reason="switched_hls")

    encoded_rel = quote(safe_rel.replace("\\", "/"), safe="/")
    clean_q = (q or "original").lower()
    sid_part = f"&sid={quote(sid)}" if sid else ""
    seg_base_url = f"/api/video-hls-seg/{encoded_rel}?q={quote(clean_q)}{sid_part}&name="
    res = await hls_manager.get_playlist(play_path, safe_rel, clean_q, seg_base_url=seg_base_url, sid=sid)
    if not res:
        raise HTTPException(status_code=500, detail="无法生成 HLS 播放列表")

    return Response(
        content=res["m3u8"].encode("utf-8"),
        media_type="application/vnd.apple.mpegurl; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "X-HLS-Duration": f"{res['duration']:.3f}",
            "X-HLS-Segments": str(res["segment_count"]),
            "X-HLS-Has-Audio": "1" if res.get("has_audio") else "0",
        },
    )


@viewer_router.get("/video-hls-seg/{file_path:path}")
async def get_video_hls_segment(
    file_path: str,
    request: Request,
    name: str = "",
    q: str = "original",
    sid: str = "",
):
    """按需返回单个 fMP4 HLS 分片（init.mp4 或 seg_XXXXX.m4s）；已缓存 0ms 直出，未缓存按需 24s 窗口生成"""
    from services.video import get_playable_video
    from services.video_hls_cache import hls_manager

    if not name or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="非法分片名")

    abs_source = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    ext = os.path.splitext(abs_source)[1].lower()
    if ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")

    play_path, _ = get_playable_video(safe_rel, ext)
    if not play_path or not os.path.isfile(play_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")

    res = await hls_manager.ensure_asset(
        play_path,
        safe_rel,
        q,
        name,
        sid=sid,
        is_disconnected=request.is_disconnected,
    )
    if not res or not res.get("path") or not os.path.isfile(res["path"]):
        raise HTTPException(status_code=404, detail="HLS 分片不可用")

    media_type = "video/mp4" if name == "init.mp4" else "video/iso.segment"
    return FileResponse(
        res["path"],
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=86400",
            "Content-Encoding": "identity",
            "X-Content-Type-Options": "nosniff",
            "X-Media-Cache": "hit" if res.get("cache_hit") else "miss",
        },
    )


@viewer_router.get("/media/io-status")
async def get_media_io_status():
    """返回当前媒体读取 IO 负载状态（只读、零磁盘开销）"""
    snap = media_io_tracker.snapshot()
    snap["active_transcode_leases"] = transcode_registry.active_count()
    return snap


@viewer_router.post("/media/prewarm")
async def prewarm_media_file(payload: _MediaPrewarmRequest):
    """仅对浏览器原生直放视频做极轻 OS Page Cache 首尾预热（零转码、零网络流量、仅在空闲且内存充裕时触发）"""
    rel = str(payload.relative_path or "").strip()
    if not rel:
        return {"status": "skipped", "reason": "empty_path"}
    try:
        abs_source = safe_join(SOURCE_DIR, rel, resolve_symlinks=True)
    except Exception:
        raise HTTPException(status_code=400, detail="非法文件路径")
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    ext = os.path.splitext(abs_source)[1].lower()
    if ext not in VIDEO_EXTENSIONS:
        return {"status": "skipped", "reason": "not_video"}

    from services.video import get_playable_video

    play_path, needs_transcode = get_playable_video(safe_rel, ext)
    if not play_path or needs_transcode:
        # 绝不为需要转码的视频预热/触发转码
        return {"status": "skipped", "reason": "needs_transcode_or_missing"}

    if media_io_tracker.get_load_level() != "idle":
        return {"status": "skipped", "reason": "io_busy"}

    # 非阻塞触发后台轻读，不拖慢客户端响应
    asyncio.create_task(asyncio.to_thread(prewarm_native_video_head_tail, play_path))
    return {"status": "scheduled"}


@viewer_router.get("/video-subtitle-vtt/{file_path:path}")
async def get_video_subtitle_vtt(file_path: str, name: str = ""):
    """安全返回指定视频同目录下的外挂字幕（自动转换为 WebVTT）"""
    if not name or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="非法字幕文件名")
    abs_source = safe_join(SOURCE_DIR, file_path, resolve_symlinks=True)
    safe_rel = os.path.relpath(abs_source, os.path.normpath(os.path.abspath(SOURCE_DIR)))
    await _enforce_guest_media_path(safe_rel)
    sub_abs = safe_join(os.path.dirname(abs_source), name, resolve_symlinks=True)
    from services.video_playback import SUBTITLE_EXTENSIONS, convert_subtitle_to_vtt

    if os.path.splitext(sub_abs)[1].lower() not in SUBTITLE_EXTENSIONS:
        raise HTTPException(status_code=403, detail="不支持的字幕格式")
    vtt_text = await asyncio.to_thread(convert_subtitle_to_vtt, sub_abs)
    if vtt_text is None:
        raise HTTPException(status_code=404, detail="字幕文件不可用")
    return Response(
        content=vtt_text.encode("utf-8"),
        media_type="text/vtt; charset=utf-8",
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )


@viewer_router.get("/file_info/{file_id}")
async def get_file_info(file_id: int):
    """获取文件详细信息（跨库查询）"""
    guest_policy = get_current_guest_policy()

    # 文件基础信息（files.db）
    async with get_db() as session:
        result = await session.execute(select(File).where(File.id == file_id))
        file_record = result.scalar_one_or_none()
        if not file_record:
            raise HTTPException(status_code=404, detail="文件不存在")
        if guest_policy is not None:
            await asyncio.to_thread(assert_guest_can_access_file_record_sync, guest_policy, file_record)
        data = file_record.to_dict()
        data.pop('absolute_path', None)
        if guest_policy is not None and not guest_policy.can_area("favorites"):
            data['is_favorite'] = 0

    # 描述（descriptions.db）
    if guest_policy is not None and not guest_policy.can_capability("allow_description"):
        data['description_content'] = ''
        data['description_model'] = ''
        data['description_tokens'] = 0
    else:
        from models.database import get_desc_db, FileDescription
        async with get_desc_db() as desc_session:
            desc = (await desc_session.execute(
                select(FileDescription).where(FileDescription.file_id == file_id)
            )).scalar_one_or_none()
            data['description_content'] = desc.content if desc else ''
            data['description_model'] = desc.model if desc else ''
            data['description_tokens'] = desc.tokens if desc else 0

    # 色调（colors.db）
    from models.database import get_colors_db, FileColor
    async with get_colors_db() as color_session:
        color = (await color_session.execute(
            select(FileColor).where(FileColor.file_id == file_id)
        )).scalar_one_or_none()
        data['dominant_colors'] = color.dominant_colors if color else ''

    # 标签（tags.db）
    data['tags'] = []
    if guest_policy is None or guest_policy.can_area("tags"):
        for source in TAG_STORE_SOURCES:
            async with get_tag_db(source) as tag_session:
                ft_result = await tag_session.execute(
                    select(FileTag).where(FileTag.file_id == file_id)
                )
                tag_ids = [ft.tag_id for ft in ft_result.scalars().all()]
                if tag_ids:
                    tags_result = await tag_session.execute(
                        select(Tag).where(Tag.id.in_(tag_ids)).order_by(Tag.name, Tag.id)
                    )
                    for tag in tags_result.scalars().all():
                        tkey = format_tag_key(source, tag.id)
                        if guest_policy is not None and not is_tag_key_allowed_for_guest(guest_policy, tkey):
                            continue
                        data['tags'].append({
                            'id': tkey,
                            'source': source,
                            'name': tag.name,
                        })

    return data
