"""Resolve project/system video tools without changing global PATH or installing anything."""
from __future__ import annotations

import os
from pathlib import Path
from shutil import which


def _project_ffmpeg_tool(name: str) -> str | None:
    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(__file__).resolve().parents[1] / ".envs" / "ffmpeg" / "bin" / f"{name}{suffix}"
    if candidate.is_file():
        return str(candidate)
    return None


def ffmpeg_executable() -> str | None:
    """Prefer a PATH FFmpeg, then project .envs/ffmpeg, then imageio-ffmpeg."""
    executable = which('ffmpeg')
    if executable is not None:
        return executable
    project_bin = _project_ffmpeg_tool('ffmpeg')
    if project_bin is not None:
        return project_bin
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        return None


def ffprobe_executable() -> str | None:
    """imageio-ffmpeg does not bundle ffprobe."""
    return which('ffprobe') or _project_ffmpeg_tool('ffprobe')


def opencv_video_dimensions(source: str) -> tuple[int, int]:
    """Fallback for simple local video containers when ffprobe is not installed."""
    import cv2

    capture = cv2.VideoCapture(source)
    try:
        if not capture.isOpened():
            return (0, 0)
        return (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
    finally:
        capture.release()
