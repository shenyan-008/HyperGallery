"""
视频进度条悬停雪碧图（Sprite Sheet）按需生成与缓存服务。

设计要点：
- 单次 FFmpeg 抽帧拼图（fps + fast_bilinear scale + tile），单视频仅 1 张轻量 JPEG（约 30~150KB）；
- 缓存落盘至 TEMP/aismart_video_sprites（由 disk_guard 锚定在 logs/tmp，不污染仓库根目录）；
- 按文件 (path, size, mtime_ns) 哈希缓存 + 单飞锁防并发重复生成 + LRU 自动清理（保留最近 150 个）。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import subprocess
import tempfile
import threading
import time
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple
import weakref

from services.media_tools import ffmpeg_executable, ffprobe_executable

logger = logging.getLogger(__name__)

_MAX_CACHE_ITEMS = 150
_SPRITE_VERSION = "v1"
_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS: Dict[str, threading.Lock] = {}
_LOOP_SEMAPHORES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()
_LOOP_KEY_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, asyncio.Lock]]" = weakref.WeakKeyDictionary()


def _async_sprite_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _LOOP_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(1)
        _LOOP_SEMAPHORES[loop] = sem
    return sem


def _async_key_lock(key: str) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    locks = _LOOP_KEY_LOCKS.get(loop)
    if locks is None:
        locks = {}
        _LOOP_KEY_LOCKS[loop] = locks
    lock = locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        locks[key] = lock
    return lock


async def _check_disconnected(
    is_disconnected: Optional[Callable[[], Awaitable[bool]]],
) -> bool:
    if is_disconnected is None:
        return False
    try:
        return bool(await is_disconnected())
    except Exception:
        return False


def _sprite_cache_dir() -> str:
    d = os.path.join(tempfile.gettempdir(), "aismart_video_sprites")
    os.makedirs(d, exist_ok=True)
    return d


def _lock_for(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _KEY_LOCKS[key] = lock
        return lock


def _cache_key(abs_path: str) -> Optional[str]:
    try:
        st = os.stat(abs_path)
    except OSError:
        return None
    raw = f"{os.path.normpath(abs_path)}|{st.st_size}|{st.st_mtime_ns}|{_SPRITE_VERSION}"
    return hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()[:20]


def _probe_video_info(abs_path: str) -> Tuple[float, int, int]:
    """返回 (duration_sec, width, height)，优先 ffprobe，缺失时回退 OpenCV。"""
    ffprobe = ffprobe_executable()
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe, "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,duration:format=duration",
                    "-of", "json",
                    abs_path,
                ],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                data = json.loads(proc.stdout)
                stream = (data.get("streams") or [{}])[0]
                fmt = data.get("format") or {}
                w = int(stream.get("width") or 0)
                h = int(stream.get("height") or 0)
                dur = float(stream.get("duration") or fmt.get("duration") or 0.0)
                if dur > 0 and w > 0 and h > 0:
                    return dur, w, h
        except Exception as exc:
            logger.debug("ffprobe 探测失败，回退 OpenCV: %s", exc)

    try:
        import cv2
        cap = cv2.VideoCapture(abs_path)
        try:
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                dur = frames / fps if fps > 0 and frames > 0 else 0.0
                if dur > 0 and w > 0 and h > 0:
                    return dur, w, h
        finally:
            cap.release()
    except Exception:
        pass
    return 0.0, 0, 0


def _compute_tile_geometry(duration: float, vid_w: int, vid_h: int) -> Dict[str, Any]:
    """根据视频时长与横竖屏比例计算雪碧图网格参数。"""
    max_w, max_h = 160, 116
    scale = min(max_w / max(vid_w, 1), max_h / max(vid_h, 1), 1.0)
    tile_w = max(48, int(round(vid_w * scale / 2.0)) * 2)
    tile_h = max(48, int(round(vid_h * scale / 2.0)) * 2)

    if duration <= 24:
        count = max(4, min(24, int(round(duration))))
    elif duration <= 180:
        count = min(48, max(24, int(round(duration / 2.5))))
    else:
        count = 64

    interval = max(0.25, duration / count)
    cols = min(8, count)
    rows = int(math.ceil(count / cols))
    return {
        "duration": round(duration, 3),
        "interval": round(interval, 4),
        "count": count,
        "cols": cols,
        "rows": rows,
        "tile_w": tile_w,
        "tile_h": tile_h,
    }


def _prune_cache(cache_dir: str) -> None:
    try:
        jpgs = [
            os.path.join(cache_dir, f)
            for f in os.listdir(cache_dir)
            if f.endswith(".jpg")
        ]
        if len(jpgs) <= _MAX_CACHE_ITEMS:
            return
        jpgs.sort(key=lambda p: os.path.getmtime(p))
        for stale in jpgs[: len(jpgs) - _MAX_CACHE_ITEMS]:
            for ext_path in (stale, stale[:-4] + ".json"):
                try:
                    os.remove(ext_path)
                except OSError:
                    pass
    except OSError:
        pass


def get_or_generate_sprite(abs_path: str) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    返回 (meta_dict, jpg_path)；若视频过短、损坏或无 FFmpeg 则返回 None。
    """
    key = _cache_key(abs_path)
    if not key:
        return None

    cache_dir = _sprite_cache_dir()
    jpg_path = os.path.join(cache_dir, f"{key}.jpg")
    meta_path = os.path.join(cache_dir, f"{key}.json")

    # 快速命中缓存
    if os.path.isfile(jpg_path) and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return meta, jpg_path
        except Exception:
            pass

    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        return None

    lock = _lock_for(key)
    with lock:
        if os.path.isfile(jpg_path) and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    return json.load(f), jpg_path
            except Exception:
                pass

        duration, vid_w, vid_h = _probe_video_info(abs_path)
        if duration < 0.8 or vid_w <= 0 or vid_h <= 0:
            return None

        geom = _compute_tile_geometry(duration, vid_w, vid_h)
        geom["key"] = key

        tmp_jpg = os.path.join(cache_dir, f".{key}.{os.getpid()}.tmp.jpg")
        tmp_meta = os.path.join(cache_dir, f".{key}.{os.getpid()}.tmp.json")
        vf = (
            f"fps=1/{geom['interval']:.6f},"
            f"scale={geom['tile_w']}:{geom['tile_h']}:flags=fast_bilinear,"
            f"tile={geom['cols']}x{geom['rows']}"
        )
        try:
            proc = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", abs_path,
                    "-vf", vf,
                    "-frames:v", "1",
                    "-q:v", "6",
                    tmp_jpg,
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0 or not os.path.isfile(tmp_jpg) or os.path.getsize(tmp_jpg) < 100:
                logger.debug("雪碧图生成失败 (%s): rc=%s", abs_path, proc.returncode)
                return None

            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(geom, f, ensure_ascii=False)
            os.replace(tmp_jpg, jpg_path)
            os.replace(tmp_meta, meta_path)
            _prune_cache(cache_dir)
            return geom, jpg_path
        except Exception as exc:
            logger.debug("雪碧图生成异常 (%s): %s", abs_path, exc)
            return None
        finally:
            for p in (tmp_jpg, tmp_meta):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass


async def _terminate_async_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.kill()
    except ProcessLookupError:
        return
    except Exception:
        pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=3.0)
    except Exception:
        pass


async def get_or_generate_sprite_async(
    abs_path: str,
    is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
    *,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.15,
) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    异步可取消、单并发串行化的视频雪碧图生成与缓存服务（统一纳管进 SSD 媒体缓存池，关闭时回退临时缓存目录）。

    特点：
    - 优先命中统一 SSD 缓存池（受容量上限/SLRU 热度权重/一键清空管理）；
    - 未命中时进入单并发串行队列（最多 1 个 FFmpeg 在途，防止快切视频打爆机械盘磁头）；
    - 等待排队与 FFmpeg 执行期间每 150ms 检测客户端断连，客户端切走后立即 kill FFmpeg 子进程并清理临时文件。
    """
    key = _cache_key(abs_path)
    if not key:
        return None

    try:
        st = os.stat(abs_path)
        src_size = int(st.st_size)
        src_mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    except OSError:
        return None

    from services.media_ssd_cache import KIND_VIDEO_SPRITE, media_ssd_cache

    ssd_enabled = media_ssd_cache.is_kind_enabled(KIND_VIDEO_SPRITE)
    if ssd_enabled:
        ssd_hit = await asyncio.to_thread(
            media_ssd_cache.get_entry, KIND_VIDEO_SPRITE, os.path.normpath(abs_path), src_size, src_mtime_ns, _SPRITE_VERSION
        )
        if ssd_hit and ssd_hit.get("path") and os.path.isfile(ssd_hit["path"]):
            meta = ssd_hit.get("meta")
            if isinstance(meta, dict) and meta.get("count"):
                return meta, str(ssd_hit["path"])

    cache_dir = _sprite_cache_dir()
    jpg_path = os.path.join(cache_dir, f"{key}.jpg")
    meta_path = os.path.join(cache_dir, f"{key}.json")

    if os.path.isfile(jpg_path) and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f), jpg_path
        except Exception:
            pass

    if await _check_disconnected(is_disconnected):
        return None

    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        return None

    from services.media_io_scheduler import media_io_tracker

    key_lock = _async_key_lock(key)
    sem = _async_sprite_semaphore()

    # 等待 key 锁与全局串行槽时可响应客户端断连，不盲目排队
    async with key_lock:
        if os.path.isfile(jpg_path) and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    return json.load(f), jpg_path
            except Exception:
                pass

        if await _check_disconnected(is_disconnected):
            return None

        acquire_task = asyncio.create_task(sem.acquire())
        try:
            while not acquire_task.done():
                await asyncio.wait({acquire_task}, timeout=poll_interval_sec)
                if acquire_task.done():
                    break
                if await _check_disconnected(is_disconnected):
                    acquire_task.cancel()
                    try:
                        await acquire_task
                    except asyncio.CancelledError:
                        pass
                    else:
                        sem.release()
                    return None
            await acquire_task
        except asyncio.CancelledError:
            acquire_task.cancel()
            try:
                await acquire_task
            except asyncio.CancelledError:
                pass
            else:
                sem.release()
            raise

        media_io_tracker.begin_sprite()
        tmp_jpg = os.path.join(cache_dir, f".{key}.{os.getpid()}.{id(key_lock)}.tmp.jpg")
        tmp_meta = os.path.join(cache_dir, f".{key}.{os.getpid()}.{id(key_lock)}.tmp.json")
        proc: Optional[asyncio.subprocess.Process] = None
        try:
            if os.path.isfile(jpg_path) and os.path.isfile(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        return json.load(f), jpg_path
                except Exception:
                    pass

            if await _check_disconnected(is_disconnected):
                return None

            duration, vid_w, vid_h = await asyncio.to_thread(_probe_video_info, abs_path)
            if duration < 0.8 or vid_w <= 0 or vid_h <= 0:
                return None

            if await _check_disconnected(is_disconnected):
                return None

            geom = _compute_tile_geometry(duration, vid_w, vid_h)
            geom["key"] = key

            vf = (
                f"fps=1/{geom['interval']:.6f},"
                f"scale={geom['tile_w']}:{geom['tile_h']}:flags=fast_bilinear,"
                f"tile={geom['cols']}x{geom['rows']}"
            )
            proc = await asyncio.create_subprocess_exec(
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", abs_path,
                "-vf", vf,
                "-frames:v", "1",
                "-q:v", "6",
                tmp_jpg,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )

            deadline = time.monotonic() + max(1.0, float(timeout_sec))
            wait_task = asyncio.create_task(proc.wait())
            try:
                while not wait_task.done():
                    if await _check_disconnected(is_disconnected):
                        logger.debug("客户端已断开，取消雪碧图 FFmpeg 生成: %s", os.path.basename(abs_path))
                        wait_task.cancel()
                        try:
                            await wait_task
                        except asyncio.CancelledError:
                            pass
                        await _terminate_async_process(proc)
                        return None
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        logger.debug("雪碧图生成超时，终止 FFmpeg: %s", os.path.basename(abs_path))
                        wait_task.cancel()
                        try:
                            await wait_task
                        except asyncio.CancelledError:
                            pass
                        await _terminate_async_process(proc)
                        return None
                    await asyncio.wait({wait_task}, timeout=min(poll_interval_sec, remaining))
                await wait_task
            except asyncio.CancelledError:
                wait_task.cancel()
                try:
                    await wait_task
                except asyncio.CancelledError:
                    pass
                raise

            if proc.returncode != 0 or not os.path.isfile(tmp_jpg) or os.path.getsize(tmp_jpg) < 100:
                logger.debug("雪碧图生成失败 (%s): rc=%s", abs_path, proc.returncode)
                return None

            if ssd_enabled:
                stored = await asyncio.to_thread(
                    media_ssd_cache.put_file_atomic,
                    KIND_VIDEO_SPRITE,
                    os.path.normpath(abs_path),
                    src_size,
                    src_mtime_ns,
                    src_file_path=tmp_jpg,
                    move_src=True,
                    ext=".jpg",
                    variant=_SPRITE_VERSION,
                    zone="protected",
                    meta=geom,
                )
                if stored and stored.get("path") and os.path.isfile(stored["path"]):
                    return geom, str(stored["path"])

            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(geom, f, ensure_ascii=False)
            os.replace(tmp_jpg, jpg_path)
            os.replace(tmp_meta, meta_path)
            await asyncio.to_thread(_prune_cache, cache_dir)
            return geom, jpg_path
        except asyncio.CancelledError:
            if proc is not None:
                await _terminate_async_process(proc)
            raise
        except Exception as exc:
            logger.debug("雪碧图异步生成异常 (%s): %s", abs_path, exc)
            if proc is not None:
                await _terminate_async_process(proc)
            return None
        finally:
            media_io_tracker.end_sprite()
            sem.release()
            for p in (tmp_jpg, tmp_meta):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
