# PURPOSE: Probe and cache real video/audio codecs via ffprobe to route playback across L1 Direct Play, L2 lossless Remux, and L3 Transcode/HLS.
# WHEN: Invoked by routes/viewer.py and services/video_playback.py before serving or planning playback for any video file.
# MAINTAIN: Persist probe results in a lightweight profile-scoped SQLite cache keyed by (path, size, mtime_ns) so repeat opens do zero disk ffprobe.
# DO NOT: Trust file extensions blindly (e.g. HEVC/AC-3 inside .mp4) or block the event loop with uncached subprocesses.
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
import weakref
from typing import Any, Optional

from services.media_tools import ffmpeg_executable, ffprobe_executable

logger = logging.getLogger(__name__)

# Browser-native 8-bit video & audio codec sets
_MP4_NATIVE_VIDEO_CODECS = frozenset({"h264"})
_WEBM_NATIVE_VIDEO_CODECS = frozenset({"vp8", "vp9"})
_OGG_NATIVE_VIDEO_CODECS = frozenset({"theora"})

_MP4_NATIVE_AUDIO_CODECS = frozenset({"aac", "mp3", "opus", "flac", ""})
_WEBM_NATIVE_AUDIO_CODECS = frozenset({"opus", "vorbis", ""})
_OGG_NATIVE_AUDIO_CODECS = frozenset({"vorbis", "opus", ""})

_UNSAFE_PIX_FMTS = frozenset({
    "yuv420p10le", "yuv420p10be", "yuv422p10le", "yuv444p10le",
    "yuv420p12le", "p010le", "yuv444p", "gbrp",
})

_REMUX_CONTAINERS = frozenset({".mkv", ".mov", ".ts", ".m2ts", ".mts", ".m4v", ".flv", ".mp4"})

# Default threshold: videos <= 10 min (600s) use Tee-to-SSD cached MP4; longer videos prefer on-demand HLS
DEFAULT_HLS_MIN_DURATION_SEC = 600.0
DEFAULT_CACHED_TRANSCODE_MAX_SRC_BYTES = 800 * 1024 * 1024  # 800 MiB source cap for single-file cached MP4

_cache_lock = threading.Lock()
_initialized_dbs: set[str] = set()
_remux_inflight_lock = threading.Lock()
_remux_key_locks: dict[str, threading.Lock] = {}
_remux_async_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)


def _codec_db_path() -> str:
    import config

    cache_dir = os.path.join(config.DATABASE_DIR, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, "video_codec_cache.sqlite3")


def _connect_codec_db() -> sqlite3.Connection:
    db_path = _codec_db_path()
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    if db_path not in _initialized_dbs:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS video_codecs (
                abs_path TEXT PRIMARY KEY,
                size_bytes INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                duration REAL NOT NULL DEFAULT 0,
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                bit_rate INTEGER NOT NULL DEFAULT 0,
                video_codec TEXT NOT NULL DEFAULT '',
                video_profile TEXT NOT NULL DEFAULT '',
                pix_fmt TEXT NOT NULL DEFAULT '',
                audio_codec TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            )
            """
        )
        _initialized_dbs.add(db_path)
    return conn


def _probe_streams_ffprobe(abs_path: str) -> Optional[dict[str, Any]]:
    ffprobe = ffprobe_executable()
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-show_entries",
                "format=duration,bit_rate:stream=codec_type,codec_name,profile,pix_fmt,width,height,duration",
                "-of", "json",
                abs_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        data = json.loads(proc.stdout)
    except Exception as exc:
        logger.debug("ffprobe codec probe failed (%s): %s", abs_path, exc)
        return None

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def _safe_float(val: Any) -> float:
        try:
            f = float(val or 0.0)
            return f if f > 0 else 0.0
        except (TypeError, ValueError):
            return 0.0

    def _safe_int(val: Any) -> int:
        try:
            return max(0, int(float(val or 0)))
        except (TypeError, ValueError):
            return 0

    duration = _safe_float((v_stream or {}).get("duration")) or _safe_float(fmt.get("duration"))
    return {
        "duration": round(duration, 3),
        "width": _safe_int((v_stream or {}).get("width")),
        "height": _safe_int((v_stream or {}).get("height")),
        "bit_rate": _safe_int(fmt.get("bit_rate")),
        "video_codec": str((v_stream or {}).get("codec_name") or "").strip().lower(),
        "video_profile": str((v_stream or {}).get("profile") or "").strip().lower(),
        "pix_fmt": str((v_stream or {}).get("pix_fmt") or "").strip().lower(),
        "audio_codec": str((a_stream or {}).get("codec_name") or "").strip().lower(),
    }


def get_cached_codec_info(abs_path: str) -> Optional[dict[str, Any]]:
    """Return cached or freshly probed codec metadata for `abs_path`."""
    if not abs_path or not os.path.isfile(abs_path):
        return None
    try:
        st = os.stat(abs_path)
    except OSError:
        return None
    norm = os.path.normpath(os.path.abspath(abs_path))
    size_bytes = int(st.st_size)
    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))

    with _cache_lock:
        try:
            conn = _connect_codec_db()
            try:
                row = conn.execute(
                    "SELECT * FROM video_codecs WHERE abs_path = ?",
                    (norm,),
                ).fetchone()
                if row and int(row["size_bytes"]) == size_bytes and int(row["mtime_ns"]) == mtime_ns:
                    return {
                        "duration": float(row["duration"] or 0.0),
                        "width": int(row["width"] or 0),
                        "height": int(row["height"] or 0),
                        "bit_rate": int(row["bit_rate"] or 0),
                        "video_codec": str(row["video_codec"] or ""),
                        "video_profile": str(row["video_profile"] or ""),
                        "pix_fmt": str(row["pix_fmt"] or ""),
                        "audio_codec": str(row["audio_codec"] or ""),
                        "size_bytes": size_bytes,
                        "mtime_ns": mtime_ns,
                        "probed": True,
                    }
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("read video_codec_cache failed: %s", exc)

    probed = _probe_streams_ffprobe(norm)
    if probed is None:
        return None

    with _cache_lock:
        try:
            conn = _connect_codec_db()
            try:
                conn.execute(
                    """
                    INSERT INTO video_codecs(
                        abs_path, size_bytes, mtime_ns, duration, width, height, bit_rate,
                        video_codec, video_profile, pix_fmt, audio_codec, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(abs_path) DO UPDATE SET
                        size_bytes = excluded.size_bytes,
                        mtime_ns = excluded.mtime_ns,
                        duration = excluded.duration,
                        width = excluded.width,
                        height = excluded.height,
                        bit_rate = excluded.bit_rate,
                        video_codec = excluded.video_codec,
                        video_profile = excluded.video_profile,
                        pix_fmt = excluded.pix_fmt,
                        audio_codec = excluded.audio_codec,
                        updated_at = excluded.updated_at
                    """,
                    (
                        norm, size_bytes, mtime_ns,
                        probed["duration"], probed["width"], probed["height"], probed["bit_rate"],
                        probed["video_codec"], probed["video_profile"], probed["pix_fmt"],
                        probed["audio_codec"], time.time(),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("write video_codec_cache failed: %s", exc)

    return {**probed, "size_bytes": size_bytes, "mtime_ns": mtime_ns, "probed": True}


def _is_8bit_h264(info: dict[str, Any]) -> bool:
    if info.get("video_codec") != "h264":
        return False
    pix = str(info.get("pix_fmt") or "").lower()
    prof = str(info.get("video_profile") or "").lower()
    if pix in _UNSAFE_PIX_FMTS or "10" in pix or "12" in pix or "high 10" in prof or "high 4:4:4" in prof:
        return False
    return True


def classify_video_playback_mode(abs_path: str, ext: str, *, info: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """
    Decide playback mode using real probed codecs (falls back to extension if ffprobe unavailable):
      - direct      (L1): Browser-native container + compatible 8-bit video + compatible audio -> zero compute
      - remux       (L2): H.264 8-bit + native audio inside non-MP4 container -> lossless container copy (-c copy)
      - remux_audio (L2): H.264 8-bit + incompatible audio (e.g. AC-3/DTS in MP4 or MKV) -> copy video, encode AAC
      - transcode   (L3): Incompatible video codec (HEVC/10-bit/WMV/AVI/MPEG-4) -> GPU/remote/CPU encode
    """
    clean_ext = str(ext or os.path.splitext(abs_path)[1]).lower()
    codec_info = info if info is not None else get_cached_codec_info(abs_path)

    if codec_info is None:
        # No ffprobe available or unreadable header -> safe extension fallback
        if clean_ext in (".mp4", ".webm", ".ogg", ".ogv"):
            return {"mode": "direct", "reason": "ext_fallback", "info": None}
        return {"mode": "transcode", "reason": "ext_fallback", "info": None}

    vcodec = str(codec_info.get("video_codec") or "").lower()
    acodec = str(codec_info.get("audio_codec") or "").lower()
    h264_ok = _is_8bit_h264(codec_info)

    # 1. Native WebM / OGG direct check
    if clean_ext == ".webm" and vcodec in _WEBM_NATIVE_VIDEO_CODECS and acodec in _WEBM_NATIVE_AUDIO_CODECS:
        return {"mode": "direct", "reason": "native_webm", "info": codec_info}
    if clean_ext in (".ogg", ".ogv") and vcodec in _OGG_NATIVE_VIDEO_CODECS and acodec in _OGG_NATIVE_AUDIO_CODECS:
        return {"mode": "direct", "reason": "native_ogg", "info": codec_info}

    # 2. Native MP4 check: verify ACTUAL video + audio codecs (fixes silent/black HEVC or AC-3 .mp4!)
    if clean_ext == ".mp4":
        if h264_ok and acodec in _MP4_NATIVE_AUDIO_CODECS:
            return {"mode": "direct", "reason": "native_mp4_h264", "info": codec_info}
        if h264_ok and acodec not in _MP4_NATIVE_AUDIO_CODECS:
            return {"mode": "remux_audio", "reason": f"mp4_audio_{acodec}", "info": codec_info}
        return {"mode": "transcode", "reason": f"mp4_video_{vcodec or 'unknown'}", "info": codec_info}

    # 3. Non-MP4 container with already-compatible 8-bit H.264 -> L2 lossless Remux (zero GPU wakeups!)
    if h264_ok and clean_ext in _REMUX_CONTAINERS:
        if acodec in _MP4_NATIVE_AUDIO_CODECS:
            return {"mode": "remux", "reason": f"lossless_remux_{clean_ext}", "info": codec_info}
        return {"mode": "remux_audio", "reason": f"remux_audio_{acodec}", "info": codec_info}

    return {"mode": "transcode", "reason": f"transcode_{vcodec or clean_ext}", "info": codec_info}


def should_prefer_hls(duration_sec: float, quality: str = "original") -> bool:
    """Decide whether on-demand HLS 4s segmentation is preferable over single-file cached MP4."""
    try:
        threshold = float(os.environ.get("AISMART_HLS_MIN_DURATION_SEC", str(DEFAULT_HLS_MIN_DURATION_SEC)))
    except ValueError:
        threshold = DEFAULT_HLS_MIN_DURATION_SEC
    if quality and quality.lower() != "original":
        # Non-original quality switching on medium/long videos benefits strongly from HLS seeking
        return float(duration_sec or 0.0) >= min(threshold, 120.0)
    return float(duration_sec or 0.0) >= max(30.0, threshold)


def _remux_lock_for(key: str) -> threading.Lock:
    with _remux_inflight_lock:
        lock = _remux_key_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _remux_key_locks[key] = lock
        return lock


def _async_remux_lock_for(key: str) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    locks = _remux_async_locks.get(loop)
    if locks is None:
        locks = {}
        _remux_async_locks[loop] = locks
    lock = locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        locks[key] = lock
    return lock


def can_remux_into_ssd(src_size: int, cfg: Optional[dict[str, Any]] = None) -> bool:
    """Return True iff L2 lossless remux can legally materialize a faststart MP4 in the SSD pool."""
    from services.media_ssd_cache import KIND_VIDEO_REMUX, media_ssd_cache

    if not ffmpeg_executable():
        return False
    c = cfg or media_ssd_cache.get_config()
    if not media_ssd_cache.is_kind_enabled(KIND_VIDEO_REMUX, c):
        return False
    max_video_bytes = media_ssd_cache.max_item_bytes_for_kind(KIND_VIDEO_REMUX, c)
    return 0 < int(src_size or 0) <= max_video_bytes


def ensure_remux_cached_mp4_sync(
    abs_path: str,
    safe_rel: str,
    *,
    audio_transcode: bool = False,
    cancel_event: Optional[threading.Event] = None,
    pinned: bool = False,
    cache=None,
) -> Optional[dict[str, Any]]:
    """Synchronous L2 lossless Remux helper for background folder/favorites SSD prewarm."""
    from services.media_ssd_cache import KIND_VIDEO_REMUX, make_cache_key, media_ssd_cache

    pool = cache or media_ssd_cache
    cfg = pool.get_config()
    ffmpeg = ffmpeg_executable()
    if not ffmpeg or not pool.is_kind_enabled(KIND_VIDEO_REMUX, cfg):
        return None
    try:
        st = os.stat(abs_path)
    except OSError:
        return None
    src_size = int(st.st_size)
    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    if src_size <= 0 or src_size > pool.max_item_bytes_for_kind(KIND_VIDEO_REMUX, cfg):
        return None

    variant = "remux_aac_mp4" if audio_transcode else "remux_copy_mp4"
    hit = pool.get_entry(KIND_VIDEO_REMUX, safe_rel, src_size, mtime_ns, variant, record_metric=False)
    if hit and hit.get("path") and os.path.isfile(hit["path"]):
        return {"path": hit["path"], "cache_hit": True, "mode": variant, "size_bytes": int(hit.get("size_bytes") or 0)}

    key = make_cache_key(KIND_VIDEO_REMUX, safe_rel, src_size, mtime_ns, variant)
    lock = _remux_lock_for(key)
    with lock:
        hit = pool.get_entry(KIND_VIDEO_REMUX, safe_rel, src_size, mtime_ns, variant, record_metric=False)
        if hit and hit.get("path") and os.path.isfile(hit["path"]):
            return {"path": hit["path"], "cache_hit": True, "mode": variant, "size_bytes": int(hit.get("size_bytes") or 0)}
        if cancel_event is not None and cancel_event.is_set():
            return None
        cache_root = Path(cfg["effective_cache_dir"])
        cache_root.mkdir(parents=True, exist_ok=True)
        tmp_out = cache_root / f".remux_{key}_{os.getpid()}_{uuid.uuid4().hex[:8]}.mp4"
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", abs_path, "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy",
        ]
        if audio_transcode:
            cmd.extend(["-c:a", "aac", "-b:a", "160k", "-ac", "2"])
        else:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(tmp_out)])
        proc = None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + 45.0
            while proc.poll() is None:
                if (cancel_event is not None and cancel_event.is_set()) or time.monotonic() >= deadline:
                    proc.kill()
                    proc.wait(timeout=5)
                    return None
                time.sleep(0.12)
            if proc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size < 1024:
                return None
            stored = pool.put_file_atomic(
                KIND_VIDEO_REMUX,
                safe_rel,
                src_size,
                mtime_ns,
                src_file_path=tmp_out,
                move_src=True,
                ext=".mp4",
                variant=variant,
                zone="protected",
                pinned=pinned,
                meta={"mode": variant},
            )
            if stored and stored.get("path") and os.path.isfile(stored["path"]):
                return {
                    "path": stored["path"],
                    "cache_hit": False,
                    "mode": variant,
                    "size_bytes": int(stored.get("size_bytes") or 0),
                }
            return None
        except Exception:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
            return None
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink(missing_ok=True)
                except OSError:
                    pass


async def ensure_remux_cached_mp4(
    abs_path: str,
    safe_rel: str,
    *,
    audio_transcode: bool = False,
    is_disconnected=None,
) -> Optional[dict[str, Any]]:
    """
    L2 lossless Remux (or video-copy + AAC audio) into the unified SSD media cache as a faststart MP4.
    Deduplicated per cache key so parallel browser range probes share one FFmpeg run.
    Returns {"path": str, "cache_hit": bool, "mode": str} on success, or None to fall back to streaming.
    """
    from services.media_ssd_cache import KIND_VIDEO_REMUX, make_cache_key, media_ssd_cache

    cfg = media_ssd_cache.get_config()
    if not media_ssd_cache.is_kind_enabled(KIND_VIDEO_REMUX, cfg):
        return None
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        return None
    try:
        st = os.stat(abs_path)
    except OSError:
        return None

    src_size = int(st.st_size)
    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    max_video_bytes = media_ssd_cache.max_item_bytes_for_kind(KIND_VIDEO_REMUX, cfg)
    if src_size <= 0 or src_size > max_video_bytes:
        return None

    variant = "remux_aac_mp4" if audio_transcode else "remux_copy_mp4"
    hit = await asyncio.to_thread(
        media_ssd_cache.get_entry, KIND_VIDEO_REMUX, safe_rel, src_size, mtime_ns, variant
    )
    if hit and hit.get("path") and os.path.isfile(hit["path"]):
        return {"path": hit["path"], "cache_hit": True, "mode": variant}

    key = make_cache_key(KIND_VIDEO_REMUX, safe_rel, src_size, mtime_ns, variant)
    async_lock = _async_remux_lock_for(key)
    async with async_lock:
        # Re-check after acquiring per-key lock: concurrent <video> probe hits cache with zero duplicate FFmpeg!
        hit = await asyncio.to_thread(
            media_ssd_cache.get_entry, KIND_VIDEO_REMUX, safe_rel, src_size, mtime_ns, variant
        )
        if hit and hit.get("path") and os.path.isfile(hit["path"]):
            return {"path": hit["path"], "cache_hit": True, "mode": variant}

        cache_root = Path(cfg["effective_cache_dir"])
        cache_root.mkdir(parents=True, exist_ok=True)
        tmp_out = cache_root / f".remux_{key}_{os.getpid()}_{uuid.uuid4().hex[:8]}.mp4"

        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", abs_path,
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-c:v", "copy",
        ]
        if audio_transcode:
            cmd.extend(["-c:a", "aac", "-b:a", "160k", "-ac", "2"])
        else:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(tmp_out)])

        proc: Optional[asyncio.subprocess.Process] = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            wait_task = asyncio.create_task(proc.wait())
            deadline = time.monotonic() + 45.0
            while not wait_task.done():
                if is_disconnected is not None:
                    try:
                        if await is_disconnected():
                            wait_task.cancel()
                            try:
                                await wait_task
                            except asyncio.CancelledError:
                                pass
                            proc.kill()
                            await proc.wait()
                            return None
                    except Exception:
                        pass
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    wait_task.cancel()
                    try:
                        await wait_task
                    except asyncio.CancelledError:
                        pass
                    proc.kill()
                    await proc.wait()
                    return None
                await asyncio.wait({wait_task}, timeout=min(0.15, remaining))
            rc = await wait_task
            if rc != 0 or not tmp_out.is_file() or tmp_out.stat().st_size < 1024:
                return None

            stored = await asyncio.to_thread(
                media_ssd_cache.put_file_atomic,
                KIND_VIDEO_REMUX,
                safe_rel,
                src_size,
                mtime_ns,
                src_file_path=tmp_out,
                move_src=True,
                ext=".mp4",
                variant=variant,
                zone="protected",
                meta={"mode": variant},
            )
            if stored and stored.get("path") and os.path.isfile(stored["path"]):
                return {"path": stored["path"], "cache_hit": False, "mode": variant}
            return None
        except Exception as exc:
            logger.debug("L2 remux failed (%s): %s", safe_rel, exc)
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
            return None
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink(missing_ok=True)
                except OSError:
                    pass


def _finalize_tee_transcode_to_ssd(
    tmp_fmp4_path: Path,
    safe_rel: str,
    src_size: int,
    mtime_ns: int,
    variant: str,
) -> None:
    """Convert completed streamed fMP4 into a seekable faststart MP4 and store atomically in SSD cache."""
    from services.media_ssd_cache import KIND_VIDEO_TRANSCODE, media_ssd_cache

    faststart_tmp: Optional[Path] = None
    try:
        if not tmp_fmp4_path.is_file() or tmp_fmp4_path.stat().st_size < 4096:
            return
        final_src = tmp_fmp4_path
        ffmpeg = ffmpeg_executable()
        if ffmpeg:
            faststart_tmp = tmp_fmp4_path.with_suffix(".faststart.mp4")
            proc = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(tmp_fmp4_path),
                    "-c", "copy",
                    "-movflags", "+faststart",
                    "-f", "mp4",
                    str(faststart_tmp),
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and faststart_tmp.is_file() and faststart_tmp.stat().st_size >= 4096:
                final_src = faststart_tmp

        media_ssd_cache.put_file_atomic(
            KIND_VIDEO_TRANSCODE,
            safe_rel,
            src_size,
            mtime_ns,
            src_file_path=final_src,
            move_src=True,
            ext=".mp4",
            variant=variant,
            zone="protected",
            meta={"variant": variant, "faststart": final_src == faststart_tmp},
        )
    except Exception as exc:
        logger.debug("finalize L3 cached MP4 failed (%s): %s", safe_rel, exc)
    finally:
        for p in (tmp_fmp4_path, faststart_tmp):
            if p is not None and p.exists():
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass


async def tee_transcode_stream_to_ssd(
    stream_gen,
    *,
    safe_rel: str,
    src_size: int,
    mtime_ns: int,
    variant: str,
    lease=None,
    enable_cache: bool = True,
):
    """Stream chunks directly to client while teeing a copy to disk; commit to SSD cache only on clean EOF."""
    from services.media_ssd_cache import KIND_VIDEO_TRANSCODE, media_ssd_cache

    cfg = media_ssd_cache.get_config()
    can_tee = (
        enable_cache
        and media_ssd_cache.is_kind_enabled(KIND_VIDEO_TRANSCODE, cfg)
        and src_size > 0
        and src_size <= min(
            DEFAULT_CACHED_TRANSCODE_MAX_SRC_BYTES,
            media_ssd_cache.max_item_bytes_for_kind(KIND_VIDEO_TRANSCODE, cfg),
        )
    )
    if not can_tee:
        async for chunk in stream_gen:
            yield chunk
        return

    max_out_bytes = media_ssd_cache.max_item_bytes_for_kind(KIND_VIDEO_TRANSCODE, cfg)
    tmp_dir = Path(cfg["effective_cache_dir"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f".tee_{os.getpid()}_{uuid.uuid4().hex[:10]}.fmp4"
    fh = None
    written = 0
    aborted = False
    completed = False
    try:
        fh = open(tmp_path, "wb")
        async for chunk in stream_gen:
            if fh is not None and chunk:
                written += len(chunk)
                if written <= max_out_bytes:
                    try:
                        fh.write(chunk)
                    except OSError:
                        fh.close()
                        fh = None
                        aborted = True
                else:
                    fh.close()
                    fh = None
                    aborted = True
            yield chunk
        completed = not aborted and not (lease is not None and lease.cancel_event.is_set())
    except BaseException:
        aborted = True
        raise
    finally:
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        if completed and written >= 4096 and tmp_path.is_file():
            # Finalize faststart + commit in background thread so client close isn't delayed
            t = threading.Thread(
                target=_finalize_tee_transcode_to_ssd,
                args=(tmp_path, safe_rel, src_size, mtime_ns, variant),
                name="ssd-transcode-commit",
                daemon=True,
            )
            t.start()
        elif tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def reset_codec_cache_for_tests() -> None:
    with _cache_lock:
        _initialized_dbs.clear()
