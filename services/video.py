"""
视频播放服务 — 最大化浏览器兼容性

播放优先级：
1. MP4 源文件 → 直接发送
2. 预转码 MP4（CONVERT_MP4_DIR） → 直接发送
3. WebM 源文件 → 直接发送（浏览器原生支持）
4. 以上都不存在 → FFmpeg 实时转码为 MP4 流式发送
"""
import os
import asyncio
import logging
import subprocess
import threading
from typing import AsyncGenerator, Optional, Tuple

from config import SOURCE_DIR, CONVERT_MP4_DIR, NON_MP4_VIDEO_EXTENSIONS, GIF_EXTENSION

logger = logging.getLogger(__name__)

# 浏览器可直接播放的格式（无需转码）
BROWSER_NATIVE_FORMATS = {'.mp4', '.webm', '.ogg', '.ogv'}

from services.media_tools import ffmpeg_executable
from services.security import safe_join

_HWENC_LOCK = threading.Lock()
_HWENC_PROBED = False
_HWENC_NAME: Optional[str] = None
_HWENC_CANDIDATES = ("h264_nvenc", "h264_qsv", "h264_amf")


def detect_local_gpu_video_encoder(*, force_refresh: bool = False) -> Optional[str]:
    """Probe whether local FFmpeg has a working GPU H.264 encoder (NVENC > QSV > AMF)."""
    global _HWENC_PROBED, _HWENC_NAME
    flag = str(os.environ.get("AISMART_LOCAL_VIDEO_HWENC", "1") or "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return None
    if _HWENC_PROBED and not force_refresh:
        return _HWENC_NAME
    with _HWENC_LOCK:
        if _HWENC_PROBED and not force_refresh:
            return _HWENC_NAME
        executable = ffmpeg_executable()
        found: Optional[str] = None
        if executable:
            for candidate in _HWENC_CANDIDATES:
                try:
                    proc = subprocess.run(
                        [
                            executable,
                            "-hide_banner",
                            "-loglevel", "error",
                            "-f", "lavfi",
                            "-i", "color=c=black:s=256x256:d=0.1",
                            "-frames:v", "2",
                            "-c:v", candidate,
                            "-pix_fmt", "yuv420p",
                            "-f", "null",
                            "-",
                        ],
                        capture_output=True,
                        timeout=8,
                        check=False,
                    )
                    if proc.returncode == 0:
                        found = candidate
                        break
                except Exception:
                    continue
        _HWENC_NAME = found
        _HWENC_PROBED = True
        if found:
            logger.info("检测到本机 GPU 硬件视频编码器: %s", found)
        return _HWENC_NAME


def build_video_encoder_args(
    encoder: Optional[str],
    *,
    crf: str = "23",
    cpu_preset: str = "fast",
    baseline: bool = False,
) -> list[str]:
    """Build FFmpeg video encoder args for GPU hardware encoder or CPU libx264."""
    enc = (encoder or "libx264").strip().lower()
    if enc == "h264_nvenc":
        return [
            "-c:v", "h264_nvenc",
            "-preset", "p4",
            "-rc", "vbr",
            "-cq", str(crf),
            "-b:v", "0",
            "-pix_fmt", "yuv420p",
        ]
    if enc == "h264_qsv":
        return [
            "-c:v", "h264_qsv",
            "-global_quality", str(crf),
            "-pix_fmt", "yuv420p",
        ]
    if enc == "h264_amf":
        return [
            "-c:v", "h264_amf",
            "-quality", "speed",
            "-pix_fmt", "yuv420p",
        ]
    args = [
        "-c:v", "libx264",
        "-preset", cpu_preset,
        "-crf", str(crf),
    ]
    if baseline:
        args.extend(["-profile:v", "baseline", "-level", "4.0"])
    args.extend(["-pix_fmt", "yuv420p"])
    return args


def _safe_video_path(base_dir: str, relative_path: str) -> str:
    if not base_dir or not str(base_dir).strip():
        return ''
    try:
        return safe_join(base_dir, relative_path, resolve_symlinks=True)
    except Exception:
        return ''


def get_video_play_path(relative_path: str, extension: str) -> str:
    """
    获取视频文件的实际播放路径。

    规则：
    - MP4 文件 → 直接播放源文件
    - 非 MP4 视频/GIF → 映射到 CONVERT_MP4_DIR 中的同名 MP4 文件（仅当 CONVERT_MP4_DIR 已配置）

    返回绝对路径，如果映射文件不存在则返回空字符串。
    """
    abs_path = _safe_video_path(SOURCE_DIR, relative_path)
    ext = extension.lower()

    if ext == '.mp4':
        if abs_path and os.path.isfile(abs_path):
            return abs_path
        return ''

    if (ext in NON_MP4_VIDEO_EXTENSIONS or ext == GIF_EXTENSION) and CONVERT_MP4_DIR and CONVERT_MP4_DIR.strip():
        # 构建转换后的 MP4 路径（保持与 SOURCE_DIR 一致的目录结构，并受 CONVERT_MP4_DIR 边界约束）
        cleaned = (relative_path or '').lstrip('/').lstrip('\\')
        rel_dir = os.path.dirname(cleaned)
        base_name = os.path.splitext(os.path.basename(cleaned))[0]
        mp4_rel = os.path.join(rel_dir, base_name + '.mp4') if rel_dir else (base_name + '.mp4')
        mp4_path = _safe_video_path(CONVERT_MP4_DIR, mp4_rel)

        if mp4_path and os.path.isfile(mp4_path):
            return mp4_path

        logger.debug("MP4 转换文件不存在: %s", mp4_path)
        return ''

    return ''


def check_converted_video_exists(relative_path: str, extension: str) -> bool:
    """检查非 MP4 视频是否有对应的转换后 MP4 文件"""
    return bool(get_video_play_path(relative_path, extension))


def get_playable_video(relative_path: str, extension: str) -> Tuple[Optional[str], bool]:
    """
    获取可播放的视频路径。

    返回:
        (path, needs_transcode):
        - (abs_path, False) — 可直接发送的文件
        - (abs_path, True)  — 需要实时转码
        - (None, False)     — 文件不存在
    """
    ext = extension.lower()
    abs_path = _safe_video_path(SOURCE_DIR, relative_path)
    if not abs_path:
        return (None, False)

    # 1. 尝试预转码 MP4（优先级最高，质量最好）
    play_path = get_video_play_path(relative_path, ext)
    if play_path:
        return (play_path, False)

    # 2. 浏览器原生支持的格式直接发送
    if ext in BROWSER_NATIVE_FORMATS:
        if os.path.isfile(abs_path):
            return (abs_path, False)
        return (None, False)

    # 3. 源文件存在但浏览器不支持 → 需要实时转码
    if os.path.isfile(abs_path):
        return (abs_path, True)

    return (None, False)


async def ffmpeg_transcode_stream(
    input_path: str,
    chunk_size: int = 65536,
    *,
    encoder: Optional[str] = None,
) -> AsyncGenerator[bytes, None]:
    """
    使用 FFmpeg 实时转码视频为 MP4 (H.264 + AAC)，流式输出到客户端。

    特性：
    - 使用 fragmented MP4 (fMP4)，支持边转码边播放
    - 优先使用本机 GPU 硬件编码（h264_nvenc / h264_qsv / h264_amf），不可用时回退 libx264
    - 音频：AAC 128k
    - 输出到 stdout pipe，零中间文件
    """
    executable = ffmpeg_executable()
    if executable is None:
        raise RuntimeError('视频转码需要 FFmpeg（系统 PATH 或项目 imageio-ffmpeg）')
    chosen_encoder = encoder if encoder is not None else (detect_local_gpu_video_encoder() or "libx264")
    cmd = [
        executable,
        "-hide_banner",
        "-loglevel", "error",
        "-i", input_path,
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        *build_video_encoder_args(chosen_encoder, crf="23", cpu_preset="fast", baseline=True),
        # 音频：AAC
        "-c:a", "aac",
        "-b:a", "128k",
        "-ac", "2",
        # fragmented MP4，支持流式播放（不需要 moov atom 在文件末尾）
        "-movflags", "frag_keyframe+empty_moov+default_base_moof",
        # 输出格式
        "-f", "mp4",
        # 输出到 stdout
        "pipe:1",
    ]

    logger.info("开始实时转码(%s): %s", chosen_encoder, os.path.basename(input_path))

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

    stderr_chunks: list[bytes] = []
    stderr_limit = 8192

    async def _drain_stderr() -> None:
        collected = 0
        if process.stderr is None:
            return
        while True:
            data = await process.stderr.read(4096)
            if not data:
                break
            if collected < stderr_limit:
                take = data[: stderr_limit - collected]
                stderr_chunks.append(take)
                collected += len(take)

    stderr_task = asyncio.create_task(_drain_stderr())

    try:
        while True:
            chunk = await process.stdout.read(chunk_size)
            if not chunk:
                break
            yield chunk
    except (asyncio.CancelledError, GeneratorExit):
        # 客户端断开连接，终止 FFmpeg 进程
        logger.info("客户端断开，终止转码: %s", os.path.basename(input_path))
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        raise
    finally:
        # 确保进程完全结束且 stderr 排空任务退出（避免管道写满死锁）
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
        try:
            await asyncio.wait_for(stderr_task, timeout=2.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            stderr_task.cancel()

        # 检查退出码
        if process.returncode and process.returncode != 0:
            err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            if err_msg:
                logger.error("FFmpeg 转码失败 [%d]: %s", process.returncode, err_msg[:500])
