import os
import hashlib
import logging
from datetime import datetime
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# 图片格式（可用 Pillow 读取分辨率）
PILLOW_SUPPORTED = {
    '.jpeg', '.jpg', '.png', '.gif', '.bmp', '.tiff', '.tif',
    '.webp', '.ico', '.tga', '.pcx', '.ppm', '.pgm', '.pbm',
    '.dds', '.apng', '.icns', '.blp',
}


def compute_sha512(file_path: str) -> str:
    """计算文件的 SHA-512 哈希值（仅在需要去重时调用）"""
    sha512 = hashlib.sha512()
    try:
        with open(file_path, 'rb') as f:
            while True:
                chunk = f.read(8192)
                if not chunk:
                    break
                sha512.update(chunk)
        return sha512.hexdigest()
    except (OSError, IOError) as e:
        logger.warning("计算 SHA-512 失败: %s, 错误: %s", file_path, e)
        return ''


def compute_fast_hash(file_path: str, file_size: int) -> str:
    """
    快速指纹哈希：只读前 64KB + 中间 64KB + 末尾 64KB。

    用于去重初筛，百万文件从读 5TB 降到 ~180GB。
    只有快速指纹一致时才需要计算完整 SHA-512。

    参数:
        file_path: 文件路径
        file_size: 文件大小（避免重复 stat）
    返回:
        SHA-256 快速指纹
    """
    CHUNK = 65536  # 64KB
    sha256 = hashlib.sha256()

    try:
        with open(file_path, 'rb') as f:
            # 前 64KB
            sha256.update(f.read(CHUNK))

            if file_size > CHUNK * 3:
                # 中间 64KB
                f.seek(file_size // 2)
                sha256.update(f.read(CHUNK))

                # 末尾 64KB
                f.seek(max(0, file_size - CHUNK))
                sha256.update(f.read(CHUNK))
            elif file_size > CHUNK:
                # 文件不够大，读剩余全部
                sha256.update(f.read())

        return sha256.hexdigest()
    except (OSError, IOError) as e:
        logger.warning("计算快速哈希失败: %s, 错误: %s", file_path, e)
        return ''


def get_image_dimensions(file_path: str, extension: str) -> tuple:
    """获取图片的宽高，返回 (width, height)"""
    ext = extension.lower()
    if ext not in PILLOW_SUPPORTED:
        return 0, 0
    try:
        from PIL import Image
        with Image.open(file_path) as img:
            return img.size
    except Exception as e:
        logger.debug("无法读取图片尺寸: %s, 错误: %s", file_path, e)
        return 0, 0


def get_video_dimensions(file_path: str) -> tuple:
    """Read video dimensions using ffprobe, or the installed OpenCV decoder."""
    from services.media_tools import ffprobe_executable, opencv_video_dimensions

    executable = ffprobe_executable()
    if executable:
        try:
            import subprocess
            cmd = [executable, '-v', 'error', '-select_streams', 'v:0',
                   '-show_entries', 'stream=width,height', '-of', 'csv=p=0:s=x', file_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
            parts = result.stdout.strip().split('x')
            if len(parts) == 2:
                width, height = (int(part) for part in parts)
                if width > 0 and height > 0:
                    return (width, height)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logger.debug('ffprobe 无法读取视频尺寸，尝试 OpenCV: %s', type(exc).__name__)
    try:
        return opencv_video_dimensions(file_path)
    except Exception as exc:
        logger.debug('OpenCV 无法读取视频尺寸: %s', type(exc).__name__)
        return (0, 0)


def get_file_times(file_path: str) -> tuple:
    """获取文件的创建时间和修改时间"""
    try:
        stat = os.stat(file_path)
        created = datetime.fromtimestamp(stat.st_ctime)
        modified = datetime.fromtimestamp(stat.st_mtime)
        return created, modified
    except OSError as e:
        logger.warning("无法获取文件时间: %s, 错误: %s", file_path, e)
        return None, None


def extract_metadata_batch(file_list: list, progress_callback=None) -> list:
    """
    批量构建文件元数据（纯内存操作，零磁盘 I/O）。

    HDD 百万级优化：
    1. size/ctime/mtime 已在 scandir 阶段免费收集（Windows NTFS DirEntry.stat() 缓存）
    2. 图片分辨率(width/height)延迟到缩略图阶段（反正要打开文件）
    3. 无需多进程（纯字典组装，436 万条 ~5 秒）

    旧方案: 每文件 3 次 I/O（getsize + Pillow.open + stat）
           = 436 万 × 3 = 1300 万次 HDD 随机寻道 → ~7 小时
    新方案: 零 I/O，纯内存 → ~5 秒

    参数:
        file_list: scan_source_directory() 返回的文件信息列表（已含 size/ctime/mtime）
        progress_callback: 进度回调 callback(done, total)（兼容旧接口）
    返回:
        元数据字典列表
    """
    import time as _time

    total = len(file_list)
    start_time = _time.monotonic()

    logger.info("开始构建 %d 个文件的元数据（纯内存，零 I/O）", total)

    results = []
    for i, fi in enumerate(file_list):
        results.append({
            'absolute_path': fi['absolute_path'],
            'relative_path': fi['relative_path'],
            'filename': fi['filename'],
            'extension': fi['extension'],
            'size': fi.get('size', 0),
            'file_sha512': '',
            'width': 0,     # 延迟到缩略图阶段填充
            'height': 0,
            'resolution': 0,
            'created_time': fi.get('created_time'),
            'modified_time': fi.get('modified_time'),
            'file_type': fi['file_type'],
        })

        if progress_callback and (i + 1) % 100 == 0:
            progress_callback(i + 1, total)

        if (i + 1) % 500000 == 0:
            elapsed = _time.monotonic() - start_time
            speed = (i + 1) / elapsed if elapsed > 0 else 0
            pct = (i + 1) / total * 100
            print(f"\r[元数据] {i+1}/{total} ({pct:.1f}%) - {speed:.0f} 文件/秒",
                  end='', flush=True)

    elapsed = _time.monotonic() - start_time
    if total >= 50000:
        print()  # 换行结束原地刷新
    logger.info("元数据构建完成: %d 条, 耗时 %.1fs", len(results), elapsed)
    return results
