# PURPOSE: On-demand 4-second fMP4 HLS transcoder backed by the unified SSD media cache pool.
# WHEN: Used for long non-native videos or quality-switched playback so arbitrary seeking reuses cached segments and never restarts from scratch.
# MAINTAIN: Keep segments strictly standard fMP4 (init.mp4 + seg_%05d.m4s) with accurate timestamps, bounded idle stop, and GPU-first encoding.
# DO NOT: Transcode an entire 2-hour video up front if the user stops watching after 20 seconds; always honor SSD cache quotas and session cancellation.
from __future__ import annotations

import asyncio
import logging
import math
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any, Optional

from services.media_io_scheduler import media_io_tracker
from services.media_ssd_cache import KIND_VIDEO_HLS, make_cache_key, media_ssd_cache
from services.media_tools import ffmpeg_executable
from services.video import build_video_encoder_args, detect_local_gpu_video_encoder
from services.video_codec_cache import get_cached_codec_info
from services.video_playback import QUALITY_PRESETS

logger = logging.getLogger(__name__)

HLS_SEGMENT_DURATION = 4.0
HLS_WINDOW_SEGMENTS = 6        # Transcode 6 segments (24s) per on-demand burst window, then pause cleanly
HLS_SEGMENT_WAIT_TIMEOUT = 25.0
HLS_VIDEO_TIMESCALE = 90000
HLS_AUDIO_TIMESCALE = 48000


def _iter_bmff_boxes(buf: bytes | bytearray, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size = struct.unpack_from(">I", buf, pos)[0]
        btype = bytes(buf[pos + 4 : pos + 8])
        hdr = 8
        if size == 1:
            if pos + 16 > end:
                break
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            break
        yield pos, hdr, size, btype
        pos += size


def _parse_init_mp4_timescales(init_raw: bytes) -> dict[int, int]:
    """Read exact per-track mdhd timescale directly from `init.mp4` (handles any fps/sample-rate)."""
    timescales: dict[int, int] = {}
    total = len(init_raw)
    for m_pos, m_hdr, m_size, m_type in _iter_bmff_boxes(init_raw, 0, total):
        if m_type != b"moov":
            continue
        for t_pos, t_hdr, t_size, t_type in _iter_bmff_boxes(init_raw, m_pos + m_hdr, m_pos + m_size):
            if t_type != b"trak":
                continue
            track_id = None
            timescale = None
            for c_pos, c_hdr, c_size, c_type in _iter_bmff_boxes(init_raw, t_pos + t_hdr, t_pos + t_size):
                body = c_pos + c_hdr
                if c_type == b"tkhd" and c_size >= c_hdr + 24:
                    ver = init_raw[body]
                    tid_off = body + (20 if ver == 1 else 12)
                    if tid_off + 4 <= c_pos + c_size:
                        track_id = struct.unpack_from(">I", init_raw, tid_off)[0]
                elif c_type == b"mdia":
                    for md_pos, md_hdr, md_size, md_type in _iter_bmff_boxes(init_raw, body, c_pos + c_size):
                        if md_type == b"mdhd" and md_size >= md_hdr + 20:
                            mbody = md_pos + md_hdr
                            mver = init_raw[mbody]
                            ts_off = mbody + (20 if mver == 1 else 12)
                            if ts_off + 4 <= md_pos + md_size:
                                timescale = struct.unpack_from(">I", init_raw, ts_off)[0]
            if track_id is not None and timescale:
                timescales[track_id] = timescale
    return timescales


def _patch_fmp4_tfdt_bytes(raw: bytes, offset_sec: float, track_timescales: dict[int, int]) -> bytes:
    """Shift ISO BMFF moof/traf/tfdt baseMediaDecodeTime in-place by `offset_sec` for seeked HLS windows.

    Allows segments produced by an independent `-ss <offset>` FFmpeg window to splice seamlessly onto
    the video's single shared `init.mp4` in Chrome/Edge MSE, Safari native HLS, and VLC/ffprobe.
    """
    if offset_sec <= 0.001 or len(raw) < 16:
        return raw
    buf = bytearray(raw)
    total = len(buf)

    for m_pos, m_hdr, m_size, m_type in _iter_bmff_boxes(buf, 0, total):
        if m_type != b"moof":
            continue
        for t_pos, t_hdr, t_size, t_type in _iter_bmff_boxes(buf, m_pos + m_hdr, m_pos + m_size):
            if t_type != b"traf":
                continue
            track_id = None
            tfdt_loc = None
            for b_pos, b_hdr, b_size, b_type in _iter_bmff_boxes(buf, t_pos + t_hdr, t_pos + t_size):
                body_start = b_pos + b_hdr
                if b_type == b"tfhd" and b_size >= b_hdr + 8:
                    track_id = struct.unpack_from(">I", buf, body_start + 4)[0]
                elif b_type == b"tfdt" and b_size >= b_hdr + 8:
                    tfdt_loc = (body_start, b_pos + b_size)
            if track_id is None or tfdt_loc is None:
                continue
            timescale = track_timescales.get(track_id)
            if not timescale:
                continue
            delta_ticks = int(round(offset_sec * timescale))
            if delta_ticks <= 0:
                continue
            body_start, box_end = tfdt_loc
            version = buf[body_start]
            if version == 1 and body_start + 12 <= box_end:
                cur_val = struct.unpack_from(">Q", buf, body_start + 4)[0]
                struct.pack_into(">Q", buf, body_start + 4, cur_val + delta_ticks)
            elif version == 0 and body_start + 8 <= box_end:
                cur_val = struct.unpack_from(">I", buf, body_start + 4)[0]
                new_val = cur_val + delta_ticks
                if new_val <= 0xFFFFFFFF:
                    struct.pack_into(">I", buf, body_start + 4, new_val)
    return bytes(buf)


def _patch_window_segments_tfdt(
    stage_dir: Path,
    hls_dir: Path,
    start_idx: int,
    offset_sec: float,
    published: Optional[set[str]] = None,
) -> int:
    """Atomically patch tfdt timestamps on newly completed staged segments using exact timescales from `init.mp4`."""
    init_file = hls_dir / "init.mp4"
    staged_init = stage_dir / "init.mp4"
    if not init_file.is_file() and staged_init.is_file() and staged_init.stat().st_size > 64:
        try:
            tmp_init = hls_dir / f".pub_init.{os.getpid()}.mp4"
            tmp_init.write_bytes(staged_init.read_bytes())
            os.replace(str(tmp_init), str(init_file))
        except OSError:
            pass
    track_timescales = {1: HLS_VIDEO_TIMESCALE, 2: HLS_AUDIO_TIMESCALE}
    if init_file.is_file():
        try:
            parsed = _parse_init_mp4_timescales(init_file.read_bytes())
            if parsed:
                track_timescales.update(parsed)
        except OSError:
            pass
    count = 0
    for seg_file in sorted(stage_dir.glob("seg_*.m4s")):
        if published is not None and seg_file.name in published:
            continue
        try:
            raw = seg_file.read_bytes()
            if len(raw) < 64:
                continue
            patched = _patch_fmp4_tfdt_bytes(raw, offset_sec, track_timescales)
            target = hls_dir / seg_file.name
            tmp_pub = hls_dir / f".pub_{seg_file.name}.{os.getpid()}"
            tmp_pub.write_bytes(patched)
            os.replace(str(tmp_pub), str(target))
            if published is not None:
                published.add(seg_file.name)
            count += 1
        except OSError as exc:
            logger.debug("publish patched HLS segment failed (%s): %s", seg_file.name, exc)
    return count


def get_hls_segment_count(duration_sec: float, segment_duration: float = HLS_SEGMENT_DURATION) -> int:
    dur = max(0.5, float(duration_sec or 0.0))
    seg_len = max(1.0, float(segment_duration))
    full = int(dur // seg_len)
    rem = dur - full * seg_len
    # Fold tiny trailing tails (<0.5s, e.g. 32.02s AAC priming padding) into the final segment;
    # FFmpeg merges such sub-half-second tails into the previous segment rather than creating a phantom file.
    return max(1, full + (1 if rem >= 0.5 else 0))


def build_vod_m3u8(duration_sec: float, *, seg_base_url: str, segment_duration: float = HLS_SEGMENT_DURATION) -> str:
    """Generate a deterministic standard VOD fMP4 M3U8 playlist for arbitrary seeking."""
    dur = max(0.5, float(duration_sec or 0.0))
    seg_len = max(1.0, float(segment_duration))
    count = get_hls_segment_count(dur, seg_len)
    last_dur = dur - (count - 1) * seg_len
    target_dur = int(math.ceil(max(seg_len, last_dur)))
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:7",
        f"#EXT-X-TARGETDURATION:{target_dur}",
        "#EXT-X-MEDIA-SEQUENCE:0",
        "#EXT-X-PLAYLIST-TYPE:VOD",
        f'#EXT-X-MAP:URI="{seg_base_url}init.mp4"',
    ]
    for idx in range(count):
        if idx == count - 1:
            this_dur = max(0.1, dur - idx * seg_len)
        else:
            this_dur = seg_len
        lines.append(f"#EXTINF:{this_dur:.3f},")
        lines.append(f"{seg_base_url}seg_{idx:05d}.m4s")
    lines.append("#EXT-X-ENDLIST")
    return "\n".join(lines) + "\n"


class _HLSBurstJob:
    """Tracks one active bounded FFmpeg window generating segments [start_idx .. end_idx] into `hls_dir`."""

    def __init__(self, start_idx: int, end_idx: int, task: asyncio.Task, proc_ref: dict[str, Any]) -> None:
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.task = task
        self.proc_ref = proc_ref
        self.started_at = time.monotonic()

    def covers(self, seg_idx: int) -> bool:
        return self.start_idx <= seg_idx <= self.end_idx and not self.task.done()

    def cancel(self) -> None:
        proc = self.proc_ref.get("proc")
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        if not self.task.done():
            self.task.cancel()


class OnDemandHLSManager:
    """Coordinate on-demand 4s fMP4 HLS segment generation stored directly inside MediaSSDCache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_jobs: dict[str, _HLSBurstJob] = {}  # cache_key -> _HLSBurstJob
        self._by_session: dict[str, str] = {}            # sid -> cache_key (preempt old video on tab switch)

    def _resolve_dir_and_meta(
        self,
        abs_path: str,
        safe_rel: str,
        quality: str,
    ) -> Optional[dict[str, Any]]:
        try:
            st = os.stat(abs_path)
        except OSError:
            return None
        src_size = int(st.st_size)
        mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
        info = get_cached_codec_info(abs_path)
        duration = float((info or {}).get("duration") or 0.0)
        if duration <= 0:
            from services.video_sprite import _probe_video_info
            duration, _, _ = _probe_video_info(abs_path)
        if duration <= 0:
            duration = 4.0

        clean_q = (quality or "original").lower()
        if clean_q not in QUALITY_PRESETS:
            clean_q = "original"
        variant = f"hls_{clean_q}_fmp4_v1"
        cache_key = make_cache_key(KIND_VIDEO_HLS, safe_rel, src_size, mtime_ns, variant)

        # Allocate inside unified SSD cache pool if enabled; fallback to project temp dir if SSD cache disabled
        hls_dir = media_ssd_cache.allocate_dir_for_entry(
            KIND_VIDEO_HLS, safe_rel, src_size, mtime_ns, variant
        )
        in_ssd_pool = hls_dir is not None
        if hls_dir is None:
            import tempfile
            hls_dir = Path(tempfile.gettempdir()) / "aismart_hls_fallback" / cache_key
            hls_dir.mkdir(parents=True, exist_ok=True)

        return {
            "abs_path": abs_path,
            "safe_rel": safe_rel,
            "src_size": src_size,
            "mtime_ns": mtime_ns,
            "duration": duration,
            "has_audio": bool((info or {}).get("audio_codec")),
            "quality": clean_q,
            "variant": variant,
            "cache_key": cache_key,
            "hls_dir": hls_dir,
            "in_ssd_pool": in_ssd_pool,
            "segment_count": get_hls_segment_count(duration),
        }

    def cancel_session(self, sid: str) -> None:
        clean_sid = str(sid or "").strip()
        if not clean_sid:
            return
        job_to_cancel: Optional[_HLSBurstJob] = None
        with self._lock:
            old_key = self._by_session.pop(clean_sid, None)
            if old_key:
                job_to_cancel = self._active_jobs.pop(old_key, None)
        if job_to_cancel is not None:
            job_to_cancel.cancel()

    def _register_ssd_dir(self, meta: dict[str, Any]) -> None:
        if not meta.get("in_ssd_pool"):
            return
        try:
            media_ssd_cache.register_dir_entry(
                KIND_VIDEO_HLS,
                meta["safe_rel"],
                meta["src_size"],
                meta["mtime_ns"],
                meta["hls_dir"],
                variant=meta["variant"],
                meta={"quality": meta["quality"], "duration": meta["duration"]},
            )
        except Exception as exc:
            logger.debug("register HLS SSD dir entry failed: %s", exc)

    def _build_window_ffmpeg_cmd(
        self,
        *,
        ffmpeg: str,
        abs_path: str,
        start_idx: int,
        seg_count: int,
        quality: str,
        encoder: str,
        write_init: bool,
    ) -> list[str]:
        start_sec = start_idx * HLS_SEGMENT_DURATION
        window_dur = max(HLS_SEGMENT_DURATION, seg_count * HLS_SEGMENT_DURATION)
        # Keep slightly under the next boundary so we don't emit a tiny stub segment for start_idx + seg_count
        clip_dur = max(1.0, window_dur - 0.08)
        spec = QUALITY_PRESETS.get(quality)

        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        if start_sec > 0.01:
            cmd.extend(["-ss", f"{start_sec:.3f}"])
        cmd.extend(["-i", abs_path])
        cmd.extend(["-t", f"{clip_dur:.3f}"])
        cmd.extend(["-map", "0:v:0", "-map", "0:a:0?"])

        if spec:
            h = spec["height"]
            cmd.extend(["-vf", f"scale='if(gt(ih,{h}),-2,trunc(iw/2)*2)':'if(gt(ih,{h}),{h},trunc(ih/2)*2)'"])
            crf = spec["crf"]
            audio_br = spec["audio_br"]
        else:
            # 原画也强制偶数宽高，防止奇数尺寸视频触发 yuv420p/NVENC 编码失败
            cmd.extend(["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"])
            crf = "23"
            audio_br = "128k"

        cmd.extend([
            *build_video_encoder_args(encoder, crf=crf, cpu_preset="ultrafast", baseline=False),
            "-force_key_frames", f"expr:gte(t,n_forced*{HLS_SEGMENT_DURATION:.1f})",
            "-video_track_timescale", str(HLS_VIDEO_TIMESCALE),
        ])
        if encoder == "h264_nvenc":
            cmd.extend(["-forced-idr", "1"])
        elif encoder == "libx264":
            cmd.extend(["-sc_threshold", "0"])
        cmd.extend([
            "-c:a", "aac",
            "-ar", str(HLS_AUDIO_TIMESCALE),
            "-b:a", audio_br,
            "-ac", "2",
            "-use_editlist", "0",
            "-f", "hls",
            "-hls_time", f"{HLS_SEGMENT_DURATION:.1f}",
            "-hls_list_size", "0",
            "-hls_segment_type", "fmp4",
            "-hls_flags", "independent_segments+temp_file",
            "-hls_segment_options", "use_editlist=0",
            "-start_number", str(start_idx),
            "-hls_fmp4_init_filename", "init.mp4" if write_init else f".init_tmp_{start_idx}.mp4",
            "-hls_segment_filename", "seg_%05d.m4s",
            f".window_{start_idx}.m3u8",
        ])
        return cmd

    async def _run_burst_window(
        self,
        meta: dict[str, Any],
        start_idx: int,
        end_idx: int,
        proc_ref: dict[str, Any],
    ) -> None:
        import shutil
        import uuid

        ffmpeg = ffmpeg_executable()
        if not ffmpeg:
            return
        hls_dir: Path = meta["hls_dir"]
        hls_dir.mkdir(parents=True, exist_ok=True)
        seg_count = max(1, end_idx - start_idx + 1)
        offset_sec = start_idx * HLS_SEGMENT_DURATION
        needs_tfdt_patch = offset_sec > 0.01

        from services import remote_compute as _rc
        encoder = "libx264"
        if not _rc.is_remote_only("video_transcode"):
            hw = await asyncio.to_thread(detect_local_gpu_video_encoder)
            if hw:
                encoder = hw

        init_path = hls_dir / "init.mp4"
        write_init = not (init_path.is_file() and init_path.stat().st_size > 64)
        # Seeked windows render into an isolated staging dir so segments are tfdt-patched BEFORE becoming visible
        work_dir = (
            hls_dir / f".stage_{start_idx}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
            if needs_tfdt_patch
            else hls_dir
        )
        work_dir.mkdir(parents=True, exist_ok=True)

        media_io_tracker.begin_transcode()
        try:
            for chosen_enc in ([encoder, "libx264"] if encoder != "libx264" else ["libx264"]):
                cmd = self._build_window_ffmpeg_cmd(
                    ffmpeg=ffmpeg,
                    abs_path=meta["abs_path"],
                    start_idx=start_idx,
                    seg_count=seg_count,
                    quality=meta["quality"],
                    encoder=chosen_enc,
                    write_init=write_init,
                )
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(work_dir),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                proc_ref["proc"] = proc
                published_segs: set[str] = set()
                watcher_task: Optional[asyncio.Task] = None
                if needs_tfdt_patch:
                    async def _live_stage_publisher() -> None:
                        while proc.returncode is None:
                            await asyncio.to_thread(
                                _patch_window_segments_tfdt,
                                work_dir,
                                hls_dir,
                                start_idx,
                                offset_sec,
                                published_segs,
                            )
                            await asyncio.sleep(0.10)

                    watcher_task = asyncio.create_task(_live_stage_publisher())
                try:
                    _, stderr_bytes = await proc.communicate()
                except asyncio.CancelledError:
                    if watcher_task is not None:
                        watcher_task.cancel()
                        try:
                            await watcher_task
                        except asyncio.CancelledError:
                            pass
                    if proc.returncode is None:
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                        await proc.wait()
                    raise
                finally:
                    if watcher_task is not None and not watcher_task.done():
                        watcher_task.cancel()
                        try:
                            await watcher_task
                        except asyncio.CancelledError:
                            pass

                if proc.returncode == 0:
                    if needs_tfdt_patch:
                        await asyncio.to_thread(
                            _patch_window_segments_tfdt,
                            work_dir,
                            hls_dir,
                            start_idx,
                            offset_sec,
                            published_segs,
                        )
                    else:
                        for tmp_name in (f".window_{start_idx}.m3u8", f".init_tmp_{start_idx}.mp4"):
                            tp = hls_dir / tmp_name
                            if tp.exists():
                                try:
                                    tp.unlink(missing_ok=True)
                                except OSError:
                                    pass
                    await asyncio.to_thread(self._register_ssd_dir, meta)
                    return
                if chosen_enc != "libx264":
                    logger.warning("HLS GPU(%s) 分片编码失败，降级 CPU libx264: %s", chosen_enc, meta["safe_rel"])
                else:
                    err_txt = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()[:300]
                    logger.warning("HLS 分片编码失败 [%d]: %s", proc.returncode, err_txt)
        finally:
            if needs_tfdt_patch and work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
            media_io_tracker.end_transcode()
            with self._lock:
                cur = self._active_jobs.get(meta["cache_key"])
                if cur is not None and cur.proc_ref is proc_ref:
                    self._active_jobs.pop(meta["cache_key"], None)

    async def get_playlist(
        self,
        abs_path: str,
        safe_rel: str,
        quality: str,
        *,
        seg_base_url: str,
        sid: str = "",
    ) -> Optional[dict[str, Any]]:
        meta = await asyncio.to_thread(self._resolve_dir_and_meta, abs_path, safe_rel, quality)
        if not meta:
            return None
        # Switching a tab to a new HLS playlist cancels any prior HLS job owned by that tab
        if sid:
            with self._lock:
                prev_key = self._by_session.get(sid)
                if prev_key and prev_key != meta["cache_key"]:
                    old_job = self._active_jobs.pop(prev_key, None)
                    if old_job:
                        old_job.cancel()
                self._by_session[sid] = meta["cache_key"]
        m3u8 = build_vod_m3u8(meta["duration"], seg_base_url=seg_base_url)
        return {
            "m3u8": m3u8,
            "duration": meta["duration"],
            "has_audio": bool(meta.get("has_audio", False)),
            "segment_count": meta["segment_count"],
            "quality": meta["quality"],
        }

    async def ensure_asset(
        self,
        abs_path: str,
        safe_rel: str,
        quality: str,
        asset_name: str,
        *,
        sid: str = "",
        is_disconnected=None,
    ) -> Optional[dict[str, Any]]:
        """Return path to `init.mp4` or `seg_XXXXX.m4s`, generating an on-demand 24s window into SSD if needed."""
        clean_name = str(asset_name or "").strip()
        if clean_name == "init.mp4":
            target_idx = 0
        elif clean_name.startswith("seg_") and clean_name.endswith(".m4s"):
            raw_num = clean_name[4:-4]
            if not raw_num.isdigit():
                return None
            target_idx = int(raw_num)
        else:
            return None

        meta = await asyncio.to_thread(self._resolve_dir_and_meta, abs_path, safe_rel, quality)
        if not meta:
            return None
        if target_idx < 0 or target_idx >= meta["segment_count"]:
            return None

        hls_dir: Path = meta["hls_dir"]
        target_path = hls_dir / clean_name

        # 1. Fast path: already cached in SSD pool! Zero FFmpeg, 0ms instant serve!
        if target_path.is_file() and target_path.stat().st_size > 64:
            await asyncio.to_thread(self._register_ssd_dir, meta)
            return {"path": str(target_path), "cache_hit": True}

        # 2. Check if an active burst window already covers target_idx; if not, preempt & start a new window at target_idx
        cache_key = meta["cache_key"]
        job_to_wait: Optional[_HLSBurstJob] = None
        stale_jobs: list[_HLSBurstJob] = []

        with self._lock:
            if sid:
                prev_key = self._by_session.get(sid)
                if prev_key and prev_key != cache_key:
                    old_other = self._active_jobs.pop(prev_key, None)
                    if old_other:
                        stale_jobs.append(old_other)
                self._by_session[sid] = cache_key

            existing = self._active_jobs.get(cache_key)
            if existing is not None and existing.covers(target_idx):
                job_to_wait = existing
            else:
                if existing is not None:
                    stale_jobs.append(existing)
                    self._active_jobs.pop(cache_key, None)
                end_idx = min(meta["segment_count"] - 1, target_idx + HLS_WINDOW_SEGMENTS - 1)
                proc_ref: dict[str, Any] = {"proc": None}
                task = asyncio.create_task(self._run_burst_window(meta, target_idx, end_idx, proc_ref))
                job_to_wait = _HLSBurstJob(target_idx, end_idx, task, proc_ref)
                self._active_jobs[cache_key] = job_to_wait

        for sj in stale_jobs:
            sj.cancel()

        # 3. Wait cleanly until `target_path` is atomically moved into place by FFmpeg (-hls_flags temp_file)
        deadline = time.monotonic() + HLS_SEGMENT_WAIT_TIMEOUT
        while time.monotonic() < deadline:
            if target_path.is_file() and target_path.stat().st_size > 64:
                return {"path": str(target_path), "cache_hit": False}
            if is_disconnected is not None:
                try:
                    if await is_disconnected():
                        return None
                except Exception:
                    pass
            if job_to_wait is not None and job_to_wait.task.done():
                if target_path.is_file() and target_path.stat().st_size > 64:
                    return {"path": str(target_path), "cache_hit": False}
                # Edge case: final short segment might not be emitted if duration rounded up slightly
                return None
            await asyncio.sleep(0.08)

        return None

    def shutdown_all(self) -> None:
        with self._lock:
            jobs = list(self._active_jobs.values())
            self._active_jobs.clear()
            self._by_session.clear()
        for job in jobs:
            job.cancel()


hls_manager = OnDemandHLSManager()
