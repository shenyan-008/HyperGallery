"""
缩略图生成服务（多线程并行 + SQLite BLOB 存储）

优化策略：
  ThreadPoolExecutor 多线程，Pillow C 层释放 GIL 实现真并行。
  文件按路径排序 + chunk 提交，HDD 近似顺序读取。
  生成的缩略图直接写入 SQLite BLOB 数据库，无文件系统散落。
  AISMART_THUMB_PROCESS_WORKERS（默认关闭）：Pillow-only 批量重生可选进程隔离。
"""
import os
import io
import logging
import math
import subprocess
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from concurrent.futures.process import BrokenProcessPool
from collections import deque
from contextlib import closing, contextmanager
from multiprocessing import get_context
from PIL import Image, UnidentifiedImageError

# Load profile config only in parent-side functions. Its import may probe disk
# type and write a cache; Windows spawn re-imports this module in each worker.
from services.pillow_runtime import pillow_truncated_images
from services.processing_settings import get_thumbnail_short_edge, get_thumbnail_quality

logger = logging.getLogger(__name__)

_PILLOW_PIXEL_LIMIT_LOCK = threading.RLock()
_PIXEL_LIMIT_ACTIVE: list[int | None] = []
_PIXEL_LIMIT_SAVED: int | None = None
_PIXEL_LIMIT_HAS_SAVED = False
_DEFAULT_THUMBNAIL_MAX_PIXELS = 500_000_000


def _configured_thumbnail_max_pixels() -> int:
    raw = (os.environ.get("AISMART_THUMBNAIL_MAX_IMAGE_PIXELS") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_THUMBNAIL_MAX_PIXELS


def _effective_pixel_limit(saved: int | None, active: list[int | None]) -> int | None:
    if saved is None or any(item is None for item in active):
        return None
    best = saved
    for item in active:
        if item is not None and item > best:
            best = item
    return best


@contextmanager
def _scoped_pillow_pixel_limit(max_pixels: int | None = None):
    """Temporarily raise Pillow's pixel limit without serializing concurrent threads."""
    global _PIXEL_LIMIT_SAVED, _PIXEL_LIMIT_HAS_SAVED
    limit = _configured_thumbnail_max_pixels() if max_pixels is None else max_pixels
    with _PILLOW_PIXEL_LIMIT_LOCK:
        if not _PIXEL_LIMIT_ACTIVE:
            _PIXEL_LIMIT_SAVED = Image.MAX_IMAGE_PIXELS
            _PIXEL_LIMIT_HAS_SAVED = True
        _PIXEL_LIMIT_ACTIVE.append(limit)
        Image.MAX_IMAGE_PIXELS = _effective_pixel_limit(_PIXEL_LIMIT_SAVED, _PIXEL_LIMIT_ACTIVE)
    try:
        yield
    finally:
        with _PILLOW_PIXEL_LIMIT_LOCK:
            try:
                _PIXEL_LIMIT_ACTIVE.remove(limit)
            except ValueError:
                pass
            if not _PIXEL_LIMIT_ACTIVE:
                if _PIXEL_LIMIT_HAS_SAVED:
                    Image.MAX_IMAGE_PIXELS = _PIXEL_LIMIT_SAVED
                _PIXEL_LIMIT_SAVED = None
                _PIXEL_LIMIT_HAS_SAVED = False
            else:
                Image.MAX_IMAGE_PIXELS = _effective_pixel_limit(_PIXEL_LIMIT_SAVED, _PIXEL_LIMIT_ACTIVE)


def _parse_ffprobe_float(raw: str, default: float = 1.0) -> float:
    text_val = (raw or "").strip()
    if not text_val or text_val.upper() == "N/A":
        return default
    try:
        value = float(text_val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value) or value <= 0:
        return default
    return value


def _safe_positive_int(value) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or cleaned.upper() == "N/A":
            return 0
        value = cleaned
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


# ──────── 能力检测 ────────

PYVIPS_AVAILABLE = False
try:
    import pyvips
    PYVIPS_AVAILABLE = True
    logger.info("使用 pyvips 生成缩略图（高性能模式）")
except (ImportError, OSError):
    logger.info("pyvips 不可用，使用 Pillow 备选方案")

PILLOW_SUPPORTED = {
    '.jpeg', '.jpg', '.png', '.gif', '.bmp', '.tiff', '.tif',
    '.webp', '.ico', '.tga', '.pcx', '.ppm', '.pgm', '.pbm',
    '.dds', '.apng', '.icns', '.blp',
}

# PSD/PSB 格式（需要 psd-tools 库）
PSD_EXTENSIONS = {'.psd', '.psb'}

PSD_TOOLS_AVAILABLE = False
try:
    from psd_tools import PSDImage  # noqa: F401
    PSD_TOOLS_AVAILABLE = True
    logger.info("psd-tools 可用，支持 PSD/PSB 缩略图")
except ImportError:
    logger.info("psd-tools 不可用，PSD/PSB 将尝试 pyvips 备选")

PILLOW_AVIF_SUPPORT = False
try:
    from PIL import Image
    import pillow_avif  # noqa: F401
    PILLOW_AVIF_SUPPORT = True
except ImportError:
    try:
        from PIL import Image
        _test_img = Image.new('RGB', (1, 1))
        _buf = io.BytesIO()
        _test_img.save(_buf, format='AVIF')
        PILLOW_AVIF_SUPPORT = True
    except Exception:
        PILLOW_AVIF_SUPPORT = False

# ──────── 并发配置 ────────
def _thumb_workers() -> int:
    """Concurrent thumbnail generation workers (env override, default min(cpu, 8))."""
    raw = (os.environ.get("AISMART_THUMB_WORKERS") or "").strip()
    if not raw:
        return min(os.cpu_count() or 4, 8)
    try:
        return max(1, min(64, int(raw)))
    except (TypeError, ValueError):
        return min(os.cpu_count() or 4, 8)


_MAX_THUMB_PROCESS_WORKERS = 4
_PROCESS_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def _thumb_process_workers(thread_workers: int) -> int:
    """Opt-in count, capped by the existing thumbnail and CPU budgets."""
    # Do not override the existing vips-first decoder/encoder or its fallback.
    if PYVIPS_AVAILABLE:
        return 0
    try:
        requested = int(os.environ.get('AISMART_THUMB_PROCESS_WORKERS', '0'))
    except ValueError:
        return 0
    return max(0, min(requested, _MAX_THUMB_PROCESS_WORKERS, thread_workers, os.cpu_count() or 1))


def _avif_effort() -> int | None:
    """AVIF encode effort clamp (libvips heif effort valid range 1..8), None = default."""
    raw = (os.environ.get("AISMART_THUMB_AVIF_EFFORT") or "").strip()
    if not raw:
        return None
    try:
        return max(1, min(8, int(raw)))
    except (TypeError, ValueError):
        return None


def _avif_speed() -> int | None:
    """Optional Pillow AVIF encoder speed override (0=slowest .. 10=fastest; None = plugin default)."""
    raw = (os.environ.get("AISMART_THUMB_AVIF_SPEED") or "").strip()
    if not raw:
        return None
    try:
        return max(0, min(10, int(raw)))
    except (TypeError, ValueError):
        return None


def _avif_max_threads() -> int:
    raw = (os.environ.get("AISMART_AVIF_MAX_THREADS") or "").strip()
    if raw:
        try:
            return max(1, min(64, int(raw)))
        except (TypeError, ValueError):
            pass
    # Prevent libaom/libavif DEFAULT_MAX_THREADS=0 from spawning 32-36 threads (and ~2.6 GiB
    # of AV1 tile arenas) inside each concurrent worker thread/subprocess!
    return 1


def _save_pillow_avif(img, buf, quality: int, avif_speed: int | None = None) -> None:
    speed = _avif_speed() if avif_speed is None else max(0, min(10, int(avif_speed)))
    max_threads = _avif_max_threads()
    if speed is not None:
        try:
            img.save(buf, format='AVIF', quality=quality, speed=speed, max_threads=max_threads)
            return
        except TypeError:
            buf.seek(0)
            buf.truncate(0)
            try:
                img.save(buf, format='AVIF', quality=quality, speed=speed)
                return
            except TypeError:
                buf.seek(0)
                buf.truncate(0)
    try:
        img.save(buf, format='AVIF', quality=quality, max_threads=max_threads)
    except TypeError:
        buf.seek(0)
        buf.truncate(0)
        img.save(buf, format='AVIF', quality=quality)


THUMBNAIL_WORKERS = _thumb_workers()


def get_thumbnail_extension() -> str:
    """获取缩略图使用的扩展名"""
    if PILLOW_AVIF_SUPPORT or PYVIPS_AVAILABLE:
        return '.avif'
    return '.webp'


def get_thumbnail_mime() -> str:
    """获取缩略图使用的 MIME 类型"""
    if PILLOW_AVIF_SUPPORT or PYVIPS_AVAILABLE:
        return 'image/avif'
    return 'image/webp'


def _read_source_dimensions(src_path: str, extension: str, file_type: str,
                            src_data: bytes = None) -> tuple:
    """独立读取原始媒体尺寸，返回 ``(width, height, reader)``。

    该函数只在缩略图阶段或显式修复路径调用，绝不进入轻量扫库路径。
    reader 仅用于诊断，不参与尺寸计算。
    """
    from config import VIDEO_EXTENSIONS

    ext = (extension or '').lower()

    if file_type == 'video' or ext in VIDEO_EXTENSIONS:
        if src_data is None:
            try:
                from services.metadata import get_video_dimensions
                width, height = get_video_dimensions(src_path)
                if width > 0 and height > 0:
                    return width, height, 'ffprobe'
            except Exception as exc:
                logger.debug("视频元数据读取失败: %s -> %s", src_path, exc)
        return 0, 0, ''

    if ext in PSD_EXTENSIONS and PSD_TOOLS_AVAILABLE:
        try:
            from psd_tools import PSDImage
            source = io.BytesIO(src_data) if src_data is not None else src_path
            psd = PSDImage.open(source)
            width, height = int(psd.width), int(psd.height)
            if width > 0 and height > 0:
                return width, height, 'psd-tools'
        except Exception as exc:
            logger.debug("PSD 元数据读取失败: %s -> %s", src_path, exc)

    width, height, reader = _read_pillow_dimensions(src_path, src_data)
    if reader:
        return width, height, reader

    # Pillow 不支持的格式再尝试 pyvips；同样只取 header，不解码像素。
    if PYVIPS_AVAILABLE:
        try:
            import pyvips
            if src_data is not None:
                image = pyvips.Image.new_from_buffer(bytes(src_data), '')
            else:
                image = pyvips.Image.new_from_file(src_path, access='sequential')
            width, height = int(image.width), int(image.height)
            if width > 0 and height > 0:
                return width, height, 'pyvips-header'
        except Exception as exc:
            logger.debug("pyvips 元数据读取失败: %s -> %s", src_path, exc)

    return 0, 0, ''


def _read_pillow_dimensions(src_path: str, src_data: bytes = None) -> tuple:
    # Pillow 只读取文件头即可取得尺寸；src_data 路径避免再次读取源文件。
    try:
        source = io.BytesIO(src_data) if src_data is not None else src_path
        with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
            with Image.open(source) as image:
                width, height = image.size
        if width > 0 and height > 0:
            return int(width), int(height), 'pillow-header'
    except Exception as exc:
        logger.debug("Pillow 元数据读取失败: %s -> %s", src_path, exc)
    return 0, 0, ''


# ──────── 生成缩略图字节（返回 bytes，不写文件） ────────

def _generate_image_bytes_pyvips(src_path: str) -> tuple:
    return _generate_image_bytes_pyvips_unlocked(src_path)


_MAX_THUMB_LONG_EDGE = 8192


def _clamped_thumbnail_target_size(width: int, height: int, se: int) -> tuple[int, int]:
    """Scale short edge to `se` while capping long edge at `_MAX_THUMB_LONG_EDGE` (<= 8192).

    Prevents corrupt 1-pixel-high strips (e.g. 4032x1) from upscaling 640x into 2.58M-pixel
    5 GB buffers and breaching libaom/AV1's 16384px maximum frame dimension.
    """
    short_edge = min(width, height)
    long_edge = max(width, height)
    if short_edge <= 0 or long_edge <= 0:
        raise ValueError("image has zero dimension")
    max_long = max(int(se) * 4, _MAX_THUMB_LONG_EDGE)
    ratio = se / short_edge
    if long_edge * ratio > max_long:
        ratio = max_long / long_edge
    return max(1, int(width * ratio)), max(1, int(height * ratio))


def _generate_image_bytes_pyvips_unlocked(src_path: str) -> tuple:
    """pyvips 生成缩略图字节。返回 (success, thumb_bytes, mime, orig_w, orig_h)"""
    orig_w, orig_h = 0, 0
    try:
        se = get_thumbnail_short_edge()
        q = get_thumbnail_quality()
        import pyvips
        # 读原始尺寸（只读头部）
        header = pyvips.Image.new_from_file(src_path, access='sequential')
        orig_w, orig_h = header.width, header.height

        if orig_w <= 0 or orig_h <= 0:
            return False, b'', '', 0, 0  # 损坏/零尺寸头 → 回退或跳过（避免除零静默失败）
        tw, th = _clamped_thumbnail_target_size(orig_w, orig_h, se)
        image = pyvips.Image.thumbnail(src_path, tw, height=th)
        effort = _avif_effort()
        if effort is None:
            thumb_bytes = image.write_to_buffer('.avif[Q=%d]' % q)
        else:
            thumb_bytes = image.write_to_buffer('.avif[Q=%d, effort=%d]' % (q, effort))
        return True, thumb_bytes, 'image/avif', orig_w, orig_h
    except Exception as e:
        logger.debug("pyvips 缩略图生成失败: %s -> %s", src_path, e)
        return False, b'', '', orig_w, orig_h


def _generate_image_bytes_pillow(src_path: str, src_data: bytes = None, *,
                                 settings: tuple[int, int, bool] | None = None,
                                 avif_speed: int | None = None) -> tuple:
    """Return image bytes plus a path-free decode/encode failure code.

    Spawned workers receive settings; only the legacy caller consults the DB.
    Uses libjpeg DCT draft() downscaling on oversized JPEGs and deterministically
    closes every intermediate C image buffer so multi-megapixel batches never leak RSS.
    """
    orig_w, orig_h = 0, 0
    resized = None
    try:
        se = get_thumbnail_short_edge() if settings is None else settings[0]
        from PIL import ImageOps
        source = io.BytesIO(src_data) if src_data is not None else src_path
        with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
            with Image.open(source) as opened:
                raw_w, raw_h = opened.size
                orient = 1
                try:
                    orient = int(opened.getexif().get(274, 1) or 1)
                except Exception:
                    orient = 1
                orig_w, orig_h = (raw_h, raw_w) if orient in (5, 6, 7, 8) else (raw_w, raw_h)
                used_draft = False
                if opened.format == 'JPEG' and raw_w > 0 and raw_h > 0:
                    raw_short = min(raw_w, raw_h)
                    if raw_short >= se * 2:
                        dw, dh = _clamped_thumbnail_target_size(raw_w, raw_h, se * 2)
                        opened.draft('RGB', (dw, dh))
                        used_draft = True

                transposed = ImageOps.exif_transpose(opened)
                try:
                    if not used_draft or orig_w <= 0 or orig_h <= 0:
                        orig_w, orig_h = transposed.size
                    rgb_img = None
                    try:
                        if transposed.mode in ('RGBA', 'LA', 'PA'):
                            rgb_img = Image.new('RGB', transposed.size, (30, 30, 46))
                            alpha_ch = transposed.split()[-1]
                            try:
                                rgb_img.paste(transposed, mask=alpha_ch)
                            finally:
                                alpha_ch.close()
                            work_img = rgb_img
                        elif transposed.mode != 'RGB':
                            rgb_img = transposed.convert('RGB')
                            work_img = rgb_img
                        else:
                            work_img = transposed

                        new_w, new_h = _clamped_thumbnail_target_size(work_img.width, work_img.height, se)
                        resized = work_img.resize((new_w, new_h), Image.LANCZOS)
                    finally:
                        if rgb_img is not None and rgb_img is not resized:
                            rgb_img.close()
                finally:
                    if transposed is not opened and transposed is not resized:
                        transposed.close()
    except Exception as e:
        if resized is not None:
            resized.close()
        logger.debug("Pillow thumbnail decode failed: %s", e)
        if isinstance(e, UnidentifiedImageError):
            return False, b'', '', orig_w, orig_h, 'image_header_unrecognized'
        if isinstance(e, OSError) and 'truncated' in str(e).lower():
            return False, b'', '', orig_w, orig_h, 'image_payload_truncated_unrecoverable'
        return False, b'', '', orig_w, orig_h, 'image_payload_decode_failed'

    try:
        q = get_thumbnail_quality() if settings is None else settings[1]
        avif = PILLOW_AVIF_SUPPORT if settings is None else settings[2]
        buf = io.BytesIO()
        if avif:
            _save_pillow_avif(resized, buf, q, avif_speed=avif_speed)
            mime = 'image/avif'
        else:
            resized.save(buf, format='WebP', quality=q)
            mime = 'image/webp'
        return True, buf.getvalue(), mime, orig_w, orig_h, ''
    except Exception as e:
        logger.debug("Pillow thumbnail encode failed: %s", e)
        return False, b'', '', orig_w, orig_h, 'thumbnail_encode_failed'
    finally:
        if resized is not None:
            resized.close()

def _generate_psd_bytes(src_path: str, src_data: bytes = None) -> tuple:
    """PSD/PSB 缩略图：psd-tools 提取合成图。返回 (success, thumb_bytes, mime, orig_w, orig_h)"""
    orig_w, orig_h = 0, 0
    try:
        se = get_thumbnail_short_edge()
        q = get_thumbnail_quality()
        from psd_tools import PSDImage

        if src_data is not None:
            psd = PSDImage.open(io.BytesIO(src_data))
        else:
            psd = PSDImage.open(src_path)

        orig_w, orig_h = psd.width, psd.height
        img = psd.composite()

        if img.mode in ('RGBA', 'LA', 'PA'):
            background = Image.new('RGB', img.size, (30, 30, 46))
            background.paste(img, mask=img.split()[-1])
            img = background
        elif img.mode != 'RGB':
            img = img.convert('RGB')

        short_edge = min(img.width, img.height)
        ratio = se / short_edge
        new_w = int(img.width * ratio)
        new_h = int(img.height * ratio)
        img = img.resize((new_w, new_h), Image.LANCZOS)

        buf = io.BytesIO()
        if PILLOW_AVIF_SUPPORT:
            img.save(buf, format='AVIF', quality=q)
            mime = 'image/avif'
        else:
            img.save(buf, format='WebP', quality=q)
            mime = 'image/webp'

        return True, buf.getvalue(), mime, orig_w, orig_h
    except Exception as e:
        logger.debug("PSD/PSB 缩略图生成失败: %s -> %s", src_path, e)
        return False, b'', '', orig_w, orig_h


def _generate_gif_bytes(src_path: str,
                         src_data: bytes = None) -> tuple:
    """GIF 缩略图：提取第一帧。返回 (success, thumb_bytes, mime, orig_w, orig_h)"""
    orig_w, orig_h = 0, 0
    try:
        se = get_thumbnail_short_edge()
        q = get_thumbnail_quality()
        from PIL import ImageOps
        source = io.BytesIO(src_data) if src_data is not None else src_path
        with _scoped_pillow_pixel_limit():
            with Image.open(source) as img:
                # 处理 EXIF 方向标签
                img = ImageOps.exif_transpose(img)
                orig_w, orig_h = img.size
                img.seek(0)
                frame = img.copy()
                if frame.mode != 'RGB':
                    frame = frame.convert('RGB')

                short_edge = min(frame.width, frame.height)
                ratio = se / short_edge
                new_w = int(frame.width * ratio)
                new_h = int(frame.height * ratio)
                frame = frame.resize((new_w, new_h), Image.LANCZOS)

                buf = io.BytesIO()
                if PILLOW_AVIF_SUPPORT:
                    frame.save(buf, format='AVIF', quality=q)
                    mime = 'image/avif'
                else:
                    frame.save(buf, format='WebP', quality=q)
                    mime = 'image/webp'

        return True, buf.getvalue(), mime, orig_w, orig_h
    except Exception as e:
        logger.debug("GIF 缩略图生成失败: %s -> %s", src_path, e)
        return False, b'', '', orig_w, orig_h


def _opencv_video_thumbnail(src_path):
    """Read the 10%-position frame in process when command-line tools are absent."""
    import cv2

    capture = cv2.VideoCapture(src_path)
    width = height = 0
    try:
        if not capture.isOpened():
            return (False, b'', '', width, height)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, min(count - 1, count // 10))
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        if not ok or frame is None:
            return (False, b'', '', width, height)
        height, width = frame.shape[:2]
        short_edge = get_thumbnail_short_edge()
        scale = short_edge / min(height, width)
        with Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) as image:
            with image.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                              Image.Resampling.LANCZOS) as thumbnail, io.BytesIO() as buffer:
                fmt, mime = ('AVIF', 'image/avif') if PILLOW_AVIF_SUPPORT else ('WebP', 'image/webp')
                thumbnail.save(buffer, format=fmt, quality=get_thumbnail_quality())
                return (True, buffer.getvalue(), mime, width, height)
    except Exception as exc:
        logger.debug('OpenCV 视频缩略图后备解码失败: %s', type(exc).__name__)
        return (False, b'', '', width, height)
    finally:
        capture.release()


def _generate_video_bytes(src_path: str) -> tuple:
    """Prefer FFmpeg for frame thumbnails, with OpenCV fallback on local decodable files."""
    from services.media_tools import ffmpeg_executable, ffprobe_executable

    ffmpeg = ffmpeg_executable()
    ffprobe = ffprobe_executable()
    if ffmpeg is None or ffprobe is None:
        try:
            return _opencv_video_thumbnail(src_path)
        except (ImportError, OSError) as e:
            logger.debug('视频缩略图需要 FFmpeg 或 OpenCV: %s', type(e).__name__)
            return (False, b'', '', 0, 0)

    temp_png = None
    orig_w = orig_h = 0
    try:
        probe_cmd = [ffprobe, '-v', 'error', '-show_entries', 'format=duration',
                     '-of', 'csv=p=0', src_path]
        result = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=10, check=True)
        duration = _parse_ffprobe_float(result.stdout, default=1.0)

        try:
            from services.metadata import get_video_dimensions
            raw_w, raw_h = get_video_dimensions(src_path)
            orig_w = _safe_positive_int(raw_w)
            orig_h = _safe_positive_int(raw_h)
        except Exception:
            pass

        fd, temp_png = tempfile.mkstemp(suffix='.png')
        os.close(fd)
        se = get_thumbnail_short_edge()
        extract_cmd = [ffmpeg, '-ss', str(duration * 0.1), '-i', src_path,
                       '-vframes', '1', '-vf', f'scale={se}:{se}:force_original_aspect_ratio=increase',
                       temp_png, '-y']
        subprocess.run(extract_cmd, capture_output=True, timeout=30, check=True)
        if os.path.getsize(temp_png):
            with Image.open(temp_png) as image, image.convert('RGB') as rgb, io.BytesIO() as buffer:
                fmt, mime = ('AVIF', 'image/avif') if PILLOW_AVIF_SUPPORT else ('WebP', 'image/webp')
                rgb.save(buffer, format=fmt, quality=get_thumbnail_quality())
                return (True, buffer.getvalue(), mime, orig_w, orig_h)
    except Exception as e:
        logger.debug('FFmpeg 视频缩略图生成失败，尝试 OpenCV: %s', type(e).__name__)
    finally:
        if temp_png:
            try:
                os.remove(temp_png)
            except OSError:
                pass

    try:
        fallback = _opencv_video_thumbnail(src_path)
    except (ImportError, OSError):
        return (False, b'', '', orig_w, orig_h)
    if not fallback[0] and not fallback[3] and orig_w > 0:
        return (False, b'', '', orig_w, orig_h)
    return fallback


# ──────── 单文件入口 ────────

def _can_use_save_batch(store) -> bool:
    save_batch_fn = getattr(store, 'save_batch', None)
    if not callable(save_batch_fn):
        return False
    from services.thumb_store import ThumbnailStore
    if isinstance(store, ThumbnailStore):
        if (
            type(store).save is not ThumbnailStore.save
            and type(store).save_batch is ThumbnailStore.save_batch
        ):
            return False
    return True


def _finalize_thumbnail_result(relative_path, ext, file_type, src_data,
                               require_dimensions, computed, metadata_source,
                               *, artifact_created: bool, store_failed: bool = False) -> dict:
    from services.thumbnail_diagnostics import classify_failure

    success, thumb_bytes, mime, orig_width, orig_height, generation_error_code = computed
    error_code = ''
    if not success or not thumb_bytes:
        artifact_created = False
        error_code = generation_error_code or 'decode_or_encode_failed'
    elif store_failed:
        success = False
        artifact_created = False
        error_code = 'thumbnail_store_write_failed'

    diagnostic = {}
    if not success or not thumb_bytes:
        diagnostic = classify_failure(error_code, ext, file_type, src_data)
        error_code = diagnostic['error_code']

    return {
        'relative_path': relative_path,
        'success': bool(success and len(thumb_bytes) > 0),
        'orig_width': orig_width,
        'orig_height': orig_height,
        'error_code': error_code,
        'diagnostic': diagnostic,
        'artifact_created': artifact_created,
        'metadata_recovered': orig_width > 0 and orig_height > 0,
        'metadata_source': metadata_source,
        'metadata_error': '' if orig_width > 0 and orig_height > 0 else (
            'source_dimensions_unavailable' if require_dimensions else ''
        ),
    }


def _store_thumbnail_results_batch(store, entries: list) -> list[dict]:
    """Commit multiple prepared thumbnails in one store.save_batch transaction."""
    if not entries:
        return []
    if not _can_use_save_batch(store):
        out = []
        for kind, payload in entries:
            if kind == 'ready_dict':
                out.append(payload)
            else:
                out.append(_store_thumbnail_result(store, *payload))
        return out

    batch_items = []
    batch_indices = []
    for idx, (kind, payload) in enumerate(entries):
        if kind != 'save_pending':
            continue
        key, _rel, _ext, _ftype, _src, _req_dim, computed, _meta_src = payload
        success, thumb_bytes, mime = computed[0], computed[1], computed[2]
        if success and thumb_bytes:
            batch_items.append({'key': key, 'data': thumb_bytes, 'mime_type': mime})
            batch_indices.append(idx)

    failed_indices = set()
    if len(batch_items) > 1:
        try:
            store.save_batch(batch_items)
        except Exception:
            for item, entry_idx in zip(batch_items, batch_indices):
                try:
                    store.save(item['key'], item['data'], item['mime_type'])
                except Exception:
                    failed_indices.add(entry_idx)
    elif len(batch_items) == 1:
        item = batch_items[0]
        try:
            store.save_batch([item])
        except Exception:
            failed_indices.add(batch_indices[0])

    saved_indices = set(batch_indices) - failed_indices
    results = []
    for idx, (kind, payload) in enumerate(entries):
        if kind == 'ready_dict':
            results.append(payload)
            continue
        _key, rel, ext, ftype, src_data, req_dim, computed, meta_src = payload
        results.append(_finalize_thumbnail_result(
            rel, ext, ftype, src_data, req_dim, computed, meta_src,
            artifact_created=(idx in saved_indices),
            store_failed=(idx in failed_indices),
        ))
    return results


def _emit_or_defer_result(store, key, relative_path, ext, file_type, src_data,
                          require_dimensions, computed, metadata_source, defer_save: bool):
    if defer_save:
        return ('save_pending', (
            key, relative_path, ext, file_type, src_data,
            require_dimensions, computed, metadata_source,
        ))
    return _store_thumbnail_result(
        store, key, relative_path, ext, file_type, src_data,
        require_dimensions, computed, metadata_source,
    )


def generate_thumbnail(src_path: str, relative_path: str,
                       extension: str, file_type: str,
                       src_data: bytes = None, overwrite: bool = False,
                       require_dimensions: bool = False,
                       *, _defer_save: bool = False) -> dict:
    """
    为单个文件生成缩略图并存入 BLOB 数据库。

    overwrite=False（默认）：缩略图已存在则跳过（原有行为不变）。
    overwrite=True：忽略已存在，按当前参数重新生成并覆盖（store.save 为
        INSERT OR REPLACE）。1d 选择性收敛重生 STALE 缩略图时使用——否则
        旧参数缩略图会被 exists() 早退挡住、冲突清不掉。

    require_dimensions=True 时，即使已有 BLOB 也独立读取原图尺寸。

    返回: {'relative_path': str, 'success': bool,
           'orig_width': int, 'orig_height': int,
           'artifact_created': bool, 'metadata_recovered': bool}
    """
    from config import GIF_EXTENSION, VIDEO_EXTENSIONS, IMAGE_EXTENSIONS
    from services.thumb_store import get_thumb_store, make_thumbnail_key

    store = get_thumb_store()
    key = make_thumbnail_key(relative_path)

    # 缩略图已存在则跳过（overwrite=True 时不跳过，强制按当前参数覆盖）。
    # 旧逻辑错误地假设 files.db 已有宽高；修复路径在这里补读原图头。
    if store.exists(key) and not overwrite:
        width, height, metadata_source = (0, 0, '')
        if require_dimensions:
            width, height, metadata_source = _read_source_dimensions(
                src_path, extension, file_type, src_data=src_data,
            )
        existing_res = {
            'relative_path': relative_path,
            'success': True,
            'orig_width': width,
            'orig_height': height,
            'error_code': '',
            'diagnostic': {},
            'artifact_created': False,
            'metadata_recovered': width > 0 and height > 0,
            'metadata_source': metadata_source,
            'metadata_error': '' if width > 0 and height > 0 else (
                'source_dimensions_unavailable' if require_dimensions else ''
            ),
        }
        return ('ready_dict', existing_res) if _defer_save else existing_res

    success = False
    generation_error_code = ''
    thumb_bytes = b''
    mime = ''
    orig_width, orig_height = 0, 0
    metadata_source = ''
    ext = extension.lower()

    if file_type == 'gif' or ext == GIF_EXTENSION:
        remote_workload = 'thumbnail'
    elif file_type == 'video' or ext in VIDEO_EXTENSIONS:
        remote_workload = 'video_thumbnail'
    else:
        remote_workload = 'thumbnail'

    from services import remote_compute as _rc
    if _rc.should_try_remote(remote_workload):
        if remote_workload == 'video_thumbnail' and src_data is None and src_path and os.path.isfile(src_path):
            try:
                remote_res = _rc.remote_generate_video_thumbnail_file(
                    src_path,
                    extension=ext,
                    short_edge=get_thumbnail_short_edge(),
                    quality=get_thumbnail_quality(),
                )
                return _emit_or_defer_result(
                    store, key, relative_path, ext, file_type, None, require_dimensions,
                    (
                        bool(remote_res['success']),
                        remote_res['thumb_bytes'],
                        remote_res['mime'],
                        int(remote_res['orig_width']),
                        int(remote_res['orig_height']),
                        str(remote_res['error_code'] or ''),
                    ),
                    'remote_worker',
                    _defer_save,
                )
            except _rc.RemoteComputeUnavailable:
                if _rc.is_remote_only(remote_workload):
                    raise
                logger.warning("远程视频缩略图节点不可用，降级本地处理: %s", relative_path)
        else:
            raw_bytes = src_data
            if raw_bytes is None and src_path and os.path.isfile(src_path):
                max_single = 256 * 1024 * 1024
                try:
                    if os.path.getsize(src_path) <= max_single:
                        with open(src_path, 'rb') as fh:
                            raw_bytes = fh.read()
                except OSError:
                    raw_bytes = None
            if raw_bytes is not None:
                if len(raw_bytes) == 0:
                    return _emit_or_defer_result(
                        store, key, relative_path, ext, file_type, raw_bytes, require_dimensions,
                        (False, b'', '', 0, 0, 'image_header_unrecognized'),
                        'remote_worker',
                        _defer_save,
                    )
                try:
                    remote_res = _rc.remote_generate_thumbnails(
                        [{'bytes': raw_bytes, 'extension': ext, 'file_type': file_type}],
                        short_edge=get_thumbnail_short_edge(),
                        quality=get_thumbnail_quality(),
                        avif_effort=_avif_effort(),
                    )[0]
                    return _emit_or_defer_result(
                        store, key, relative_path, ext, file_type, raw_bytes, require_dimensions,
                        (
                            bool(remote_res['success']),
                            remote_res['thumb_bytes'],
                            remote_res['mime'],
                            int(remote_res['orig_width']),
                            int(remote_res['orig_height']),
                            str(remote_res['error_code'] or ''),
                        ),
                        'remote_worker',
                        _defer_save,
                    )
                except _rc.RemoteComputeUnavailable:
                    if _rc.is_remote_only(remote_workload):
                        raise
                    logger.warning("远程缩略图节点不可用，降级本地处理: %s", relative_path)
                except _rc.RemotePayloadRejected:
                    return _emit_or_defer_result(
                        store, key, relative_path, ext, file_type, None, require_dimensions,
                        (False, b'', '', 0, 0, 'payload_too_large_for_remote_worker'),
                        'remote_worker',
                        _defer_save,
                    )

    if file_type == 'gif' or ext == GIF_EXTENSION:
        success, thumb_bytes, mime, orig_width, orig_height = \
            _generate_gif_bytes(src_path, src_data=src_data)
    elif file_type == 'video' or ext in VIDEO_EXTENSIONS:
        success, thumb_bytes, mime, orig_width, orig_height = \
            _generate_video_bytes(src_path)
    elif file_type == 'image' or ext in IMAGE_EXTENSIONS:
        if ext in PSD_EXTENSIONS:
            # PSD/PSB: 优先 psd-tools（合成图层），回退 pyvips
            if PSD_TOOLS_AVAILABLE:
                success, thumb_bytes, mime, orig_width, orig_height = \
                    _generate_psd_bytes(src_path, src_data=src_data)
            if not success and PYVIPS_AVAILABLE and not src_data:
                success, thumb_bytes, mime, orig_width, orig_height = \
                    _generate_image_bytes_pyvips(src_path)
        elif ext in PILLOW_SUPPORTED:
            if PYVIPS_AVAILABLE and not src_data:
                success, thumb_bytes, mime, orig_width, orig_height = \
                    _generate_image_bytes_pyvips(src_path)
            if not success:
                (
                    success, thumb_bytes, mime, orig_width, orig_height,
                    generation_error_code,
                ) = _generate_image_bytes_pillow(src_path, src_data=src_data)
        elif PYVIPS_AVAILABLE:
            success, thumb_bytes, mime, orig_width, orig_height = \
                _generate_image_bytes_pyvips(src_path)

    # 生成器可能在编码阶段失败，但已经读到的尺寸应保留；只有完全没拿到时才走独立兜底。
    if require_dimensions and (orig_width <= 0 or orig_height <= 0):
        recovered_w, recovered_h, metadata_source = _read_source_dimensions(
            src_path, extension, file_type, src_data=src_data,
        )
        if recovered_w > 0 and recovered_h > 0:
            orig_width, orig_height = recovered_w, recovered_h

    if not generation_error_code and not (
        file_type == 'gif' or ext == GIF_EXTENSION or file_type == 'video'
        or ext in VIDEO_EXTENSIONS or file_type == 'image' or ext in IMAGE_EXTENSIONS
    ):
        generation_error_code = 'image_format_unsupported'
    return _emit_or_defer_result(
        store, key, relative_path, ext, file_type, src_data, require_dimensions,
        (success, thumb_bytes, mime, orig_width, orig_height, generation_error_code),
        metadata_source,
        _defer_save,
    )


def _store_thumbnail_result(store, key, relative_path, ext, file_type, src_data,
                            require_dimensions, computed, metadata_source):
    """Publish bytes through the same BLOB store and preserve result diagnostics."""
    success, thumb_bytes, mime = computed[0], computed[1], computed[2]
    artifact_created = False
    store_failed = False
    if success and thumb_bytes:
        try:
            store.save(key, thumb_bytes, mime)
            artifact_created = True
        except Exception:
            store_failed = True
    return _finalize_thumbnail_result(
        relative_path, ext, file_type, src_data, require_dimensions,
        computed, metadata_source,
        artifact_created=artifact_created, store_failed=store_failed,
    )


# ──────── 批量生成 ────────

def _generate_batch_record(record, overwrite):
    try:
        return generate_thumbnail(
            record['absolute_path'],
            record['relative_path'],
            record['extension'],
            record['file_type'],
            src_data=record.get('src_data'),
            overwrite=record.get('overwrite', overwrite),
            require_dimensions=record.get('require_dimensions', True),
        )
    except Exception as exc:
        logger.warning("缩略图工作线程异常: %s -> %s", record.get('relative_path'), exc)
        return {
            'relative_path': record['relative_path'],
            'success': False,
            'orig_width': 0,
            'orig_height': 0,
            'artifact_created': False,
            'metadata_recovered': False,
            'metadata_error': 'thumbnail_worker_exception',
        }


_DEFAULT_GENERATE_BATCH_RECORD = _generate_batch_record


def _compute_batch_record_deferred(record, overwrite):
    try:
        return generate_thumbnail(
            record['absolute_path'],
            record['relative_path'],
            record['extension'],
            record['file_type'],
            src_data=record.get('src_data'),
            overwrite=record.get('overwrite', overwrite),
            require_dimensions=record.get('require_dimensions', True),
            _defer_save=True,
        )
    except Exception as exc:
        logger.warning("缩略图工作线程异常: %s -> %s", record.get('relative_path'), exc)
        return ('ready_dict', {
            'relative_path': record['relative_path'],
            'success': False,
            'orig_width': 0,
            'orig_height': 0,
            'artifact_created': False,
            'metadata_recovered': False,
            'metadata_error': 'thumbnail_worker_exception',
        })


def _can_spawn_thumbnail(record, overwrite):
    # Forced regeneration avoids speculating past the existing BLOB fast path
    # (including colliding stem-based keys). Keep memory-read fanout, metadata-
    # only repair, and all other decoders on their existing paths.
    return (record.get('overwrite', overwrite)
            and record.get('src_data') is None
            and record.get('file_type') == 'image'
            and str(record.get('extension') or '').lower() in _PROCESS_IMAGE_EXTENSIONS)


def _compute_pillow_thumbnail(src_path, require_dimensions, settings):
    """Windows-spawn entry point: source path and scalar inputs, result only."""
    computed = _generate_image_bytes_pillow(src_path, settings=settings)
    metadata_source = ''
    if require_dimensions and (computed[3] <= 0 or computed[4] <= 0):
        width, height, metadata_source = _read_pillow_dimensions(src_path)
        if width > 0 and height > 0:
            computed = (*computed[:3], width, height, computed[5])
    return computed, metadata_source


class ThumbnailWorkerAccessDenied(RuntimeError):
    """Permission denied while starting the pool or submitting a job to it."""

    def __init__(self, operation, cause):
        super().__init__(f"缩略图进程池{operation}失败：{cause}。请检查服务启动环境的子进程及进程间通信权限。")


def _ordered_process_thumbnails(file_records, workers, overwrite, should_cancel):
    """Keep at most one window of results; the caller is the only BLOB writer."""
    from services.thumb_store import get_thumb_store, make_thumbnail_key

    if should_cancel and should_cancel():
        return
    try:
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))
    except PermissionError as exc:
        raise ThumbnailWorkerAccessDenied('初始化', exc) from exc
    pending = deque()
    records = iter(file_records)
    settings = None
    store = None
    try:
        while True:
            while len(pending) < workers:
                if should_cancel and should_cancel():
                    return
                record = next(records, None)
                if record is None:
                    break
                future = None
                if _can_spawn_thumbnail(record, overwrite):
                    if settings is None:
                        # The settings getters can create/open an SQLite DB. Read
                        # them once in the coordinator, never inside the pool.
                        settings = (get_thumbnail_short_edge(), get_thumbnail_quality(),
                                    PILLOW_AVIF_SUPPORT)
                    try:
                        future = executor.submit(
                            _compute_pillow_thumbnail, record['absolute_path'],
                            record.get('require_dimensions', True), settings,
                        )
                    except PermissionError as exc:
                        raise ThumbnailWorkerAccessDenied('提交', exc) from exc
                pending.append((record, future))
            if not pending:
                return

            record, future = pending.popleft()
            if future is None:
                # Unverified cases still use their exact legacy conversion. Run
                # inline to preserve one ordered writer in a mixed batch.
                if should_cancel and should_cancel():
                    return
                yield _generate_batch_record(record, overwrite)
                continue
            if should_cancel:
                while not should_cancel():
                    done, _ = wait((future,), timeout=0.1)
                    if done:
                        break
                if should_cancel():
                    return

            try:
                computed, metadata_source = future.result()
            except BrokenProcessPool:
                raise
            except Exception:
                # A Python exception affects one item; record a retryable
                # failure, not a content verdict and not an in-parent retry.
                computed = (False, b'', '', 0, 0, 'thumbnail_internal_error')
                metadata_source = ''
            if should_cancel and should_cancel():
                return
            if store is None:
                store = get_thumb_store()
            relative_path = record['relative_path']
            ready_entries = [(
                'save_pending',
                (
                    make_thumbnail_key(relative_path), relative_path,
                    record['extension'].lower(), record['file_type'], None,
                    record.get('require_dimensions', True), computed, metadata_source,
                ),
            )]
            while pending and pending[0][1] is not None and pending[0][1].done():
                if should_cancel and should_cancel():
                    break
                next_record, next_future = pending.popleft()
                try:
                    next_computed, next_meta_source = next_future.result()
                except BrokenProcessPool:
                    raise
                except Exception:
                    next_computed = (False, b'', '', 0, 0, 'thumbnail_internal_error')
                    next_meta_source = ''
                next_rel = next_record['relative_path']
                ready_entries.append((
                    'save_pending',
                    (
                        make_thumbnail_key(next_rel), next_rel,
                        next_record['extension'].lower(), next_record['file_type'], None,
                        next_record.get('require_dimensions', True), next_computed, next_meta_source,
                    ),
                ))
            for stored_res in _store_thumbnail_results_batch(store, ready_entries):
                yield stored_res
    except BrokenProcessPool as exc:
        # Do not decode these inputs in the parent or pretend the affected
        # rows completed. thumbnail_persistence leaves the checkpoint open
        # for replay and does not advance its cursor or publish progress.
        raise RuntimeError('Thumbnail process pool lost a worker; retry the open batch.') from exc
    finally:
        # Only already-published results are returned on cancellation. Pending
        # futures have no side effects; wait only for the bounded running work.
        executor.shutdown(wait=True, cancel_futures=True)


def _threaded_thumbnails(file_records, workers, overwrite, should_cancel):
    # Dispatch window only; thumbnail_persistence owns database checkpoints.
    from services.thumb_store import get_thumb_store

    dispatch_chunk_size = 2000
    use_deferred_batch = _generate_batch_record is _DEFAULT_GENERATE_BATCH_RECORD
    store = None
    if use_deferred_batch and file_records:
        store = get_thumb_store()
        if not _can_use_save_batch(store):
            use_deferred_batch = False

    worker_fn = _compute_batch_record_deferred if use_deferred_batch else _generate_batch_record
    save_flush_size = min(64, max(8, int(workers) * 4))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(file_records), dispatch_chunk_size):
            if should_cancel and should_cancel():
                return
            futures = [
                executor.submit(worker_fn, record, overwrite)
                for record in file_records[start:start + dispatch_chunk_size]
            ]
            cancelled = False
            pending_entries = []
            for future in as_completed(futures):
                if should_cancel and should_cancel() and not cancelled:
                    cancelled = True
                    for other in futures:
                        if other is not future:
                            other.cancel()
                    logger.info("缩略图批次收到取消，停止派发剩余文件")
                if future.cancelled():
                    continue
                if use_deferred_batch:
                    pending_entries.append(future.result())
                    if len(pending_entries) >= save_flush_size or cancelled:
                        for stored_res in _store_thumbnail_results_batch(store, pending_entries):
                            yield stored_res
                        pending_entries.clear()
                else:
                    # Threads may already have written a BLOB. Return those results
                    # even when the parent has cancelled the rest of the batch.
                    yield future.result()
            if pending_entries:
                for stored_res in _store_thumbnail_results_batch(store, pending_entries):
                    yield stored_res
                pending_entries.clear()
            if cancelled:
                return


def _remote_thumbnails_stream(file_records, overwrite, should_cancel):
    """Pipeline image batches and zero-RAM streamed videos to remote Compute Workers."""
    from services import remote_compute as _rc
    from services.thumb_store import get_thumb_store, make_thumbnail_key

    store = get_thumb_store()
    se = get_thumbnail_short_edge()
    q = get_thumbnail_quality()
    effort = _avif_effort()
    pipe = _rc.get_remote_pipeline_settings("thumbnail")
    concurrency = int(pipe["concurrency"])
    image_batch_max = int(pipe["batch_size"])
    avif_speed = int(pipe["avif_speed"])
    image_byte_cap = int(getattr(_rc, "REMOTE_JSON_BATCH_MAX_BYTES", 24 * 1024 * 1024))

    immediate_results = []

    def _pack_image_batch(batch_rows):
        payloads = []
        valid_rows = []
        for row in batch_rows:
            rel = row['relative_path']
            ext = (row.get('extension') or '').lower()
            ftype = (row.get('file_type') or 'image').lower()
            key = make_thumbnail_key(rel)
            if store.exists(key) and not row.get('overwrite', overwrite):
                immediate_results.append({
                    'relative_path': rel, 'success': True, 'orig_width': 0, 'orig_height': 0,
                    'error_code': '', 'diagnostic': {}, 'artifact_created': False,
                    'metadata_recovered': False, 'metadata_source': '', 'metadata_error': '',
                })
                continue
            raw = row.get('src_data')
            if raw is None:
                path = row.get('absolute_path') or ''
                try:
                    with open(path, 'rb') as fh:
                        raw = fh.read()
                except OSError:
                    immediate_results.append(_store_thumbnail_result(
                        store, key, rel, ext, ftype, None,
                        row.get('require_dimensions', True),
                        (False, b'', '', 0, 0, 'source_file_unreadable'),
                        '',
                    ))
                    continue
            if len(raw) == 0:
                immediate_results.append(_store_thumbnail_result(
                    store, key, rel, ext, ftype, raw,
                    row.get('require_dimensions', True),
                    (False, b'', '', 0, 0, 'image_header_unrecognized'),
                    'remote_worker',
                ))
                continue
            payloads.append({'bytes': raw, 'extension': ext, 'file_type': ftype})
            valid_rows.append((row, key, rel, ext, ftype, raw))
        if not payloads:
            return None
        return ('images', payloads, valid_rows)

    def _iter_remote_jobs():
        pending_images = []
        pending_image_bytes = 0

        def _row_est_size(r):
            raw = r.get('src_data')
            if raw is not None:
                return len(raw)
            p = r.get('absolute_path') or ''
            try:
                return os.path.getsize(p) if p else 0
            except OSError:
                return 0

        for row in file_records:
            if should_cancel and should_cancel():
                return
            ftype = (row.get('file_type') or 'image').lower()
            if ftype == 'video':
                rel = row['relative_path']
                ext = (row.get('extension') or '').lower()
                key = make_thumbnail_key(rel)
                if store.exists(key) and not row.get('overwrite', overwrite):
                    immediate_results.append({
                        'relative_path': rel, 'success': True, 'orig_width': 0, 'orig_height': 0,
                        'error_code': '', 'diagnostic': {}, 'artifact_created': False,
                        'metadata_recovered': False, 'metadata_source': '', 'metadata_error': '',
                    })
                    continue
                if row.get('src_data') is not None:
                    # In-memory bytes (e.g. tests): route via single-item thumbnail batch.
                    raw = row['src_data']
                    yield ('images', [{'bytes': raw, 'extension': ext, 'file_type': 'video'}], [(row, key, rel, ext, 'video', raw)])
                else:
                    # Production file on disk: stream directly without Base64/RAM buffering (handles multi-GB 4K videos!).
                    path = row.get('absolute_path') or ''
                    yield ('video_file', path, [(row, key, rel, ext, 'video', None)])
            else:
                est = _row_est_size(row)
                if pending_images and (
                    len(pending_images) >= image_batch_max
                    or (pending_image_bytes + est) > image_byte_cap
                ):
                    packed = _pack_image_batch(pending_images)
                    pending_images.clear()
                    pending_image_bytes = 0
                    if packed is not None:
                        yield packed
                pending_images.append(row)
                pending_image_bytes += est
                if len(pending_images) >= image_batch_max or pending_image_bytes >= image_byte_cap:
                    packed = _pack_image_batch(pending_images)
                    pending_images.clear()
                    pending_image_bytes = 0
                    if packed is not None:
                        yield packed
        if pending_images:
            packed = _pack_image_batch(pending_images)
            if packed is not None:
                yield packed

    def _call_job(job):
        kind = job[0]
        if kind == 'video_file':
            _kind, path, valid_rows = job
            ext = valid_rows[0][3]
            return [
                _rc.remote_generate_video_thumbnail_file(
                    path, extension=ext, short_edge=se, quality=q, avif_speed=avif_speed,
                )
            ]
        _kind, payloads, _valid_rows = job
        try:
            return _rc.remote_generate_thumbnails(
                payloads, short_edge=se, quality=q, avif_effort=effort, avif_speed=avif_speed,
            )
        except _rc.RemotePayloadRejected:
            # Split oversized image batch into individual uploads so one huge file never fails the batch.
            out = []
            for item in payloads:
                try:
                    out.append(
                        _rc.remote_generate_thumbnails(
                            [item], short_edge=se, quality=q, avif_effort=effort, avif_speed=avif_speed,
                        )[0]
                    )
                except _rc.RemotePayloadRejected:
                    out.append({
                        'success': False, 'thumb_bytes': b'', 'mime': '',
                        'orig_width': 0, 'orig_height': 0,
                        'error_code': 'payload_too_large_for_remote_worker',
                    })
            return out

    for job, remote_items in _rc.pipelined_remote_batches(
        _iter_remote_jobs(),
        _call_job,
        concurrency=concurrency,
        should_cancel=should_cancel,
    ):
        valid_rows = job[2]
        while immediate_results:
            yield immediate_results.pop(0)
        batch_entries = [
            (
                'save_pending',
                (
                    key, rel, ext, ftype, raw,
                    row.get('require_dimensions', True),
                    (
                        bool(res['success']),
                        res['thumb_bytes'],
                        res['mime'],
                        int(res['orig_width']),
                        int(res['orig_height']),
                        str(res['error_code'] or ''),
                    ),
                    'remote_worker',
                ),
            )
            for (row, key, rel, ext, ftype, raw), res in zip(valid_rows, remote_items)
        ]
        for stored_res in _store_thumbnail_results_batch(store, batch_entries):
            yield stored_res
    while immediate_results:
        yield immediate_results.pop(0)


def generate_thumbnails_batch(file_records: list,
                              progress_callback=None, overwrite: bool = False,
                              should_cancel=None) -> list:
    """Generate one batch with the existing BLOB and result contract.

    Default: legacy threaded generation. If opted in, path-based JPEG/PNG
    regenerations in Pillow-only mode use a bounded Windows-spawn compute pool
    and the caller writes BLOBs in input order. Cancel stops new work and returns
    the already-published results; the persistence coordinator owns replay.
    """
    import time
    from services import remote_compute as _rc

    total = len(file_records)
    if _rc.should_try_remote('thumbnail'):
        try:
            # Preflight candidate availability before starting remote stream
            has_video = any((r.get('file_type') or '').lower() == 'video' for r in file_records)
            if not _rc._candidate_targets('video_thumbnail' if has_video else 'thumbnail'):
                raise _rc.RemoteComputeUnavailable("No healthy remote compute worker supports thumbnail")
            logger.info("开始远程生成 %d 个缩略图（remote worker）", total)
            results = []
            success_count = 0
            start_time = time.monotonic()
            with closing(_remote_thumbnails_stream(file_records, overwrite, should_cancel)) as stream:
                for done_count, result in enumerate(stream, 1):
                    if result:
                        results.append(result)
                        if result.get('success'):
                            success_count += 1
                    if progress_callback and done_count % 50 == 0:
                        progress_callback(done_count, total, success_count)
            logger.info("远程缩略图生成完成: 成功 %d / %d", success_count, total)
            return results
        except _rc.RemoteComputeUnavailable:
            if _rc.is_remote_only('thumbnail'):
                raise
            logger.warning("远程缩略图节点不可用，自动降级为本地生成")

    workers = _thumb_workers()
    process_workers = min(total, _thumb_process_workers(workers))
    if process_workers and any(_can_spawn_thumbnail(row, overwrite) for row in file_records):
        stream = _ordered_process_thumbnails(file_records, process_workers, overwrite, should_cancel)
        mode = f'{process_workers} Pillow 进程，单写入者'
    else:
        stream = _threaded_thumbnails(file_records, workers, overwrite, should_cancel)
        mode = f'{workers} 线程'

    logger.info("开始生成 %d 个缩略图（%s）", total, mode)
    results = []
    success_count = 0
    start_time = time.monotonic()
    with closing(stream):
        for done_count, result in enumerate(stream, 1):
            if result:
                results.append(result)
                if result.get('success'):
                    success_count += 1
            if progress_callback and done_count % 50 == 0:
                progress_callback(done_count, total, success_count)
            if done_count % 500 == 0:
                elapsed = time.monotonic() - start_time
                speed = done_count / elapsed if elapsed > 0 else 0
                pct = done_count / total * 100 if total else 0
                print(f"\r[缩略图] {done_count}/{total} ({pct:.1f}%) "
                      f"成功={success_count} {speed:.0f}文件/秒", end='', flush=True)

    print()  # 换行结束原地刷新
    logger.info("缩略图生成完成: 成功 %d / %d（%s）", success_count, total, mode)
    return results


def _failure_source_fingerprint(row):
    """Return the source size/mtime used by the retry policy, when available."""
    source_size = row.get('size') if hasattr(row, 'get') else None
    source_mtime_ns = None
    path = row.get('absolute_path') if hasattr(row, 'get') else None
    if path:
        try:
            stat = os.stat(path)
            source_size = int(stat.st_size)
            source_mtime_ns = int(stat.st_mtime_ns)
        except OSError:
            pass
    modified = row.get('modified_time') if hasattr(row, 'get') else None
    if source_mtime_ns is None and modified is not None:
        try:
            source_mtime_ns = int(modified.timestamp() * 1_000_000_000)
        except (AttributeError, TypeError, ValueError, OverflowError):
            pass
    return source_size, source_mtime_ns


def _build_thumbnail_failure_rows(file_rows, results, current_signature=None):
    """Build path-free failure evidence without writing it."""
    failures = []
    file_rows = list(file_rows or [])
    row_by_rel = {
        row.get('relative_path'): row
        for row in file_rows
        if hasattr(row, 'get') and row.get('relative_path')
    }
    row_by_id = {}
    for row in file_rows:
        if not hasattr(row, 'get'):
            continue
        row_id = row.get('id', row.get('file_id'))
        if row_id is not None:
            try:
                row_by_id[int(row_id)] = row
            except (TypeError, ValueError):
                pass
    if current_signature is None:
        from services import signatures
        current_signature = signatures.thumbnail_signature()

    for result in results or []:
        error_code = result.get('error_code') or result.get('metadata_error')
        if not error_code:
            continue
        row = row_by_rel.get(result.get('relative_path'))
        if row is None:
            result_id = result.get('id', result.get('file_id'))
            try:
                row = row_by_id.get(int(result_id)) if result_id is not None else None
            except (TypeError, ValueError):
                row = None
        file_id = row.get('id', row.get('file_id')) if row else result.get('file_id')
        if file_id is None:
            logger.warning("缩略图失败结果缺少有效 file_id: %s", result.get('relative_path'))
            continue
        diagnostic = result.get('diagnostic') or {}
        source_size, source_mtime_ns = _failure_source_fingerprint(row or result)
        failures.append({
            'file_id': int(file_id),
            'dimension': 'thumbnail',
            'signature': current_signature,
            'error_code': str(error_code),
            'failure_stage': diagnostic.get('failure_stage', 'thumbnail'),
            'failure_class': diagnostic.get('failure_class', 'metadata_or_thumbnail'),
            'reason_key': diagnostic.get('reason_key', str(error_code)),
            'reason_text': diagnostic.get('reason_text', 'Thumbnail or source metadata was unavailable.'),
            'retry_disposition': diagnostic.get(
                'retry_disposition',
                'skip_until_source_or_config_changes'
                if result.get('metadata_error') else 'retry_next_run',
            ),
            'declared_extension': (row or result).get('extension', ''),
            'observed_format': diagnostic.get('observed_format', 'unknown'),
            'observed_mime': diagnostic.get('observed_mime', 'application/octet-stream'),
            'diagnostic_version': int(diagnostic.get('diagnostic_version', 1)),
            'policy_signature': diagnostic.get('policy_signature', ''),
            'source_size': source_size,
            'source_mtime_ns': source_mtime_ns,
        })
    return failures


def _record_thumbnail_failures(file_rows, results, *, raise_on_error=True,
                               current_signature=None):
    """Persist path-free failure evidence and propagate writeback failures.

    ``raise_on_error`` is retained as a source-compatible keyword for older
    embedders, but failure evidence is part of the thumbnail checkpoint and
    can no longer be treated as best-effort.  A failed write must reach the
    caller so the task cannot be reported as a success.
    """
    try:
        from services import signature_store
        failures = _build_thumbnail_failure_rows(
            file_rows, results, current_signature=current_signature,
        )
    except Exception as exc:
        logger.error("无法记录缩略图失败状态: %s", exc)
        raise

    if failures:
        try:
            signature_store.record_failures_batch(failures)
        except Exception as exc:
            logger.error("缩略图失败状态写入失败: %s", exc)
            raise
    return failures


def reconcile_thumbnail_metadata(progress_callback=None, should_cancel=None,
                                 *, batch_callback=None, batch_started_callback=None,
                                 replay_ids=None, replay_last_id=None, start_id=0) -> dict:
    """Repair only missing thumbnails or dimensions through the thumbnail pipeline.

    Existing healthy BLOBs take the metadata-only fast path in
    ``generate_thumbnail``; a persisted ``has_thumbnail=0`` marker is treated
    as incomplete/replaced and is regenerated even if stale bytes remain.
    Missing BLOBs are generated and their source dimensions are persisted from
    the same result.  No force clear, schema change, or full-library rebuild is
    performed here.
    """
    from services import signatures
    from services.thumbnail_persistence import run_thumbnail_db_batches

    return run_thumbnail_db_batches(
        signature=signatures.thumbnail_signature(),
        progress_callback=progress_callback,
        batch_callback=batch_callback,
        batch_started_callback=batch_started_callback,
        should_cancel=should_cancel,
        replay_ids=replay_ids,
        replay_last_id=replay_last_id,
        start_id=start_id,
    )
