"""
视频进阶播放服务（Phase 3）：
1. 视频元数据探测（时长、分辨率、可用清晰度档位、同目录外挂字幕发现）；
2. 按需清晰度切换（原画 / 1080P / 720P / 480P）与支持任意时间点 -ss 秒跳的碎片化 MP4 流；
3. 同名外挂字幕自动发现与实时 WebVTT 转换（.vtt / .srt 自动识别 UTF-8/GB18030 / .ass FFmpeg 转 VTT）。
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import subprocess
from typing import Any, AsyncGenerator, Dict, List, Optional
from urllib.parse import quote

from services.media_tools import ffmpeg_executable
from services.video_sprite import _probe_video_info

logger = logging.getLogger(__name__)

QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "1080p": {"height": 1080, "crf": "23", "audio_br": "160k", "label": "1080P"},
    "720p": {"height": 720, "crf": "24", "audio_br": "128k", "label": "720P"},
    "480p": {"height": 480, "crf": "26", "audio_br": "96k", "label": "480P"},
}

SUBTITLE_EXTENSIONS = (".vtt", ".srt", ".ass")

_SRT_TIME_RE = re.compile(
    r"(\d{1,2}:\d{2}:\d{2}),(\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}),(\d{3})"
)


def discover_sidecar_subtitles(abs_video_path: str, safe_rel_path: str) -> List[Dict[str, str]]:
    """安全扫描视频所在目录中与视频同名的外挂字幕（如 foo.srt / foo.zh.srt / foo.en.vtt）。"""
    if not abs_video_path or not os.path.isfile(abs_video_path):
        return []
    folder = os.path.dirname(abs_video_path)
    stem = os.path.splitext(os.path.basename(abs_video_path))[0]
    stem_lower = stem.lower()
    encoded_rel = quote(safe_rel_path.replace("\\", "/"), safe="/")
    found: List[Dict[str, str]] = []
    try:
        entries = sorted(os.listdir(folder))
    except OSError:
        return []

    for fname in entries:
        lower = fname.lower()
        ext = os.path.splitext(lower)[1]
        if ext not in SUBTITLE_EXTENSIONS:
            continue
        base_lower = lower[: -len(ext)]
        if base_lower != stem_lower and not base_lower.startswith(stem_lower + "."):
            continue
        suffix = fname[len(stem) : -len(ext)].lstrip(".")
        label = suffix.upper() if suffix else ext.lstrip(".").upper()
        lang = suffix.lower()[:8] if suffix else "und"
        found.append({
            "name": fname,
            "label": label,
            "lang": lang,
            "url": f"/api/video-subtitle-vtt/{encoded_rel}?name={quote(fname)}",
        })
    return found


def _decode_subtitle_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def convert_subtitle_to_vtt(abs_sub_path: str) -> Optional[str]:
    """将 .vtt / .srt / .ass 转换为标准 WebVTT 文本。"""
    if not abs_sub_path or not os.path.isfile(abs_sub_path):
        return None
    ext = os.path.splitext(abs_sub_path)[1].lower()
    if ext == ".vtt":
        try:
            with open(abs_sub_path, "rb") as f:
                text = _decode_subtitle_bytes(f.read())
            return text if text.lstrip().startswith("WEBVTT") else ("WEBVTT\n\n" + text)
        except OSError:
            return None

    if ext == ".srt":
        try:
            with open(abs_sub_path, "rb") as f:
                text = _decode_subtitle_bytes(f.read()).replace("\r\n", "\n").replace("\r", "\n")
            converted = _SRT_TIME_RE.sub(r"\1.\2 --> \3.\4", text)
            return "WEBVTT\n\n" + converted.strip() + "\n"
        except OSError:
            return None

    if ext == ".ass":
        ffmpeg = ffmpeg_executable()
        if not ffmpeg:
            return None
        try:
            proc = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", abs_sub_path, "-f", "webvtt", "pipe:1"],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                return _decode_subtitle_bytes(proc.stdout)
        except Exception as exc:
            logger.debug("ASS 转 WebVTT 失败 (%s): %s", abs_sub_path, exc)
    return None


def get_video_playback_meta(abs_source: str, play_path: str, safe_rel: str, needs_transcode: bool) -> Dict[str, Any]:
    """返回视频播放元数据：真实时长、分辨率、真实 Codec 决策、是否推荐 HLS、可选清晰度与外挂字幕。"""
    from services.video_codec_cache import (
        can_remux_into_ssd,
        classify_video_playback_mode,
        get_cached_codec_info,
        should_prefer_hls,
    )
    from services.media_ssd_cache import KIND_VIDEO_REMUX, KIND_VIDEO_TRANSCODE, media_ssd_cache

    ext = os.path.splitext(play_path)[1].lower()
    codec_info = get_cached_codec_info(play_path)
    if codec_info and codec_info.get("duration", 0) > 0 and codec_info.get("width", 0) > 0:
        duration = float(codec_info["duration"])
        width = int(codec_info["width"])
        height = int(codec_info["height"])
    else:
        duration, width, height = _probe_video_info(play_path)

    plan = classify_video_playback_mode(play_path, ext, info=codec_info)
    playback_mode = str(plan.get("mode") or ("transcode" if needs_transcode else "direct"))

    # 检查是否已命中 L2 Remux 或 L3 转码 SSD 缓存（命中则视为原生可任意 206 Range 拖拽！）
    cached_seekable = False
    src_size = int((codec_info or {}).get("size_bytes") or 0)
    if src_size <= 0:
        try:
            src_size = int(os.path.getsize(play_path))
        except OSError:
            src_size = 0
    if codec_info:
        mtime_ns = int(codec_info.get("mtime_ns") or 0)
        if playback_mode in ("remux", "remux_audio"):
            var = "remux_aac_mp4" if playback_mode == "remux_audio" else "remux_copy_mp4"
            if media_ssd_cache.get_entry(KIND_VIDEO_REMUX, safe_rel, src_size, mtime_ns, var, record_metric=False):
                cached_seekable = True
        elif playback_mode == "transcode":
            if media_ssd_cache.get_entry(
                KIND_VIDEO_TRANSCODE, safe_rel, src_size, mtime_ns, "original_mp4", record_metric=False
            ):
                cached_seekable = True

    # L2 Remux 只有在 SSD 视频缓存开启且体积未超上限时才可落盘为 206 Range faststart MP4；
    # 否则 /api/video/ 会降级走 L3 流式转码，此时必须诚实上报 needs_transcode=True，防止前端拖拽失效！
    remux_will_seekable = playback_mode in ("remux", "remux_audio") and (
        cached_seekable or can_remux_into_ssd(src_size)
    )
    eff_needs_transcode = (
        (bool(needs_transcode) or playback_mode in ("transcode", "remux", "remux_audio"))
        and not cached_seekable
        and playback_mode != "direct"
        and not remux_will_seekable
    )

    min_dim = min(width, height) if (width > 0 and height > 0) else 0
    max_dim = max(width, height) if (width > 0 and height > 0) else 0

    qualities = [{"id": "original", "label": "原画"}]
    if ffmpeg_executable():
        for qid, spec in QUALITY_PRESETS.items():
            # 仅提供低于或等于源视频短边/高度的清晰度档位（始终保留 480P 作为低带宽兜底）
            if qid == "480p" or max_dim == 0 or min_dim >= spec["height"] or height >= spec["height"]:
                qualities.append({"id": qid, "label": spec["label"]})

    subtitles = discover_sidecar_subtitles(abs_source, safe_rel)
    prefer_hls = bool(
        ffmpeg_executable()
        and eff_needs_transcode
        and should_prefer_hls(duration, "original")
    )
    return {
        "duration": round(duration, 3) if duration > 0 else 0,
        "width": width,
        "height": height,
        "needs_transcode": bool(eff_needs_transcode),
        "playback_mode": "cached" if cached_seekable else playback_mode,
        "video_codec": str((codec_info or {}).get("video_codec") or ""),
        "audio_codec": str((codec_info or {}).get("audio_codec") or ""),
        "has_audio": bool((codec_info or {}).get("audio_codec")),
        "cached_in_ssd": cached_seekable,
        "prefer_hls": prefer_hls,
        "hls_available": bool(ffmpeg_executable()),
        "qualities": qualities,
        "subtitles": subtitles,
    }


async def stream_seekable_transcode(
    video_path: str,
    quality: str = "720p",
    start_sec: float = 0.0,
    *,
    encoder: str | None = None,
) -> AsyncGenerator[bytes, None]:
    """
    按指定清晰度与起始秒数（-ss 输入级秒跳）流式转码为碎片化 MP4（浏览器 100% 原生支持）。
    优先使用本机 GPU 硬件编码（NVENC/QSV/AMF），不可用时回退 libx264。
    """
    from services.video import build_video_encoder_args, detect_local_gpu_video_encoder

    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("FFmpeg 未安装")

    spec = QUALITY_PRESETS.get(quality)
    start_val = max(0.0, float(start_sec or 0.0))
    chosen_encoder = encoder if encoder is not None else (detect_local_gpu_video_encoder() or "libx264")

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if start_val > 0.05:
        cmd.extend(["-ss", f"{start_val:.3f}"])
    cmd.extend(["-i", video_path])

    if spec:
        h = spec["height"]
        # 仅在超出目标高度时缩小，保持偶数尺寸且不放大低清视频
        vf = f"scale='if(gt(ih,{h}),-2,trunc(iw/2)*2)':'if(gt(ih,{h}),{h},trunc(ih/2)*2)'"
        cmd.extend(["-vf", vf])
        crf = spec["crf"]
        audio_br = spec["audio_br"]
    else:
        # 原画也强制偶数尺寸，防止奇数宽高视频触发 yuv420p/NVENC 报错
        cmd.extend(["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"])
        crf = "23"
        audio_br = "128k"

    cmd.extend([
        *build_video_encoder_args(chosen_encoder, crf=crf, cpu_preset="ultrafast", baseline=False),
        "-c:a", "aac",
        "-b:a", audio_br,
        "-ac", "2",
        "-movflags", "frag_keyframe+empty_moov+default_base_moof",
        "-f", "mp4",
        "pipe:1",
    ])

    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    def _kill_process_now() -> None:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    try:
        from services.media_io_scheduler import register_active_transcode_cancel_callback
        register_active_transcode_cancel_callback(_kill_process_now)
    except Exception:
        pass
    try:
        while True:
            chunk = await process.stdout.read(65536)
            if not chunk:
                break
            yield chunk
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.wait()
