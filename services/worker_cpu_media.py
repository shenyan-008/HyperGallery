# PURPOSE: Stateless CPU/GPU light-media and model-aligned AI runtime for Gallery Workers.
# WHEN: A local or remote Worker handles thumbnail, color, video transcode, video index, or aligned AI requests.
# MAINTAIN: Never access Gallery databases, never accept NAS filesystem paths, and clean up all temp files.
# DO NOT: Persist source media across requests or download models from external networks without opt-in.
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import AsyncGenerator

# Align PyTorch / ONNX Runtime CUDA device indices with nvidia-smi PCI bus order
# so GPU 0..N matches physical slots on multi-GPU rigs (e.g. 10x T10 or RTX 3050 + T10).
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CAPABILITY_LOCK = threading.Lock()
_CAPABILITY_CACHE: dict | None = None
_NVENC_LOCK = threading.Lock()
_NVENC_AVAILABLE: bool | None = None
_MEDIA_POOL_LOCK = threading.Lock()
_MEDIA_POOL: ThreadPoolExecutor | None = None
_MEDIA_POOL_SIZE: int = 0
_BLAS_SINGLE_THREAD_INIT = False

_PROC_POOL_LOCK = threading.Lock()
_PROC_POOL = None
_PROC_POOL_SIZE: int = 0
_HEAVY_THUMB_BATCH_SEM = threading.BoundedSemaphore(8)
def _heavy_original_ai_slots() -> int:
    # Concurrent >=20 MB original-image AI batches. JPEG originals are DCT-drafted and
    # >2048px pre-shrunk before preprocessing, so 4 slots keep the decode pool busy
    # without the full-resolution RAM spikes that once forced this down to 2.
    try:
        return max(1, min(16, int(os.environ.get("AISMART_HEAVY_ORIGINAL_AI_SLOTS", "3"))))
    except ValueError:
        return 3


_HEAVY_ORIGINAL_AI_SEM = threading.BoundedSemaphore(_heavy_original_ai_slots())
_LIBC_HANDLE = False
_TRIM_CALL_COUNT = 0


def _maybe_trim_libc_heap(*, force: bool = False, every: int = 32) -> None:
    """Return freed C-heap arenas (libjpeg/libavif/OpenCV) to Linux OS to prevent OOM."""
    global _LIBC_HANDLE, _TRIM_CALL_COUNT
    _TRIM_CALL_COUNT += 1
    if not force and (_TRIM_CALL_COUNT % max(1, int(every))) != 0:
        return
    if force:
        import gc
        gc.collect()
    if os.name == "nt":
        return
    if _LIBC_HANDLE is False:
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            _LIBC_HANDLE = getattr(libc, "malloc_trim", None)
        except Exception:
            _LIBC_HANDLE = None
    if _LIBC_HANDLE is not None:
        try:
            _LIBC_HANDLE(0)
        except Exception:
            pass


def _init_cpu_media_subprocess(extra_sys_path: list[str]) -> None:
    """Initialize a CUDA-free, GIL-independent CPU media decoder/color subprocess."""
    import sys

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    for env_name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_name] = "1"
    for entry in reversed(extra_sys_path or []):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)
    try:
        import pillow_avif  # noqa: F401
        import pillow_avif.AvifImagePlugin as _avif_plugin
        _avif_plugin.DEFAULT_MAX_THREADS = 1
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass


def _noop_warm(_: int | None = None) -> int:
    return os.getpid()


def default_cpu_process_workers(requested: int | None = None) -> int:
    raw = (os.environ.get("AISMART_WORKER_PROCESS_POOL") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val <= 0:
                return 0
            return min(64, val)
        except ValueError:
            pass
    cpus = os.cpu_count() or 4
    if cpus <= 2:
        return 0
    cap = max(2, min(28, cpus - 4 if cpus >= 12 else cpus - 1))
    if requested is not None and int(requested) > 0:
        cap = min(cap, max(1, int(requested)))
    return cap


def _get_shared_cpu_process_pool(worker_count: int | None = None):
    """Return a persistent multi-process pool to bypass pillow_avif / PIL GIL contention on 32-36 core nodes."""
    global _PROC_POOL, _PROC_POOL_SIZE
    if os.environ.get("AISMART_WORKER_USE_PROCESS_POOL", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None, 0
    desired = default_cpu_process_workers(worker_count)
    if desired <= 1:
        return None, 0
    with _PROC_POOL_LOCK:
        if _PROC_POOL is None:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing as mp
            import sys

            ctx = mp.get_context("spawn")
            _PROC_POOL = ProcessPoolExecutor(
                max_workers=desired,
                mp_context=ctx,
                initializer=_init_cpu_media_subprocess,
                initargs=(list(sys.path),),
            )
            _PROC_POOL_SIZE = desired
        return _PROC_POOL, _PROC_POOL_SIZE


def warm_cpu_process_pool() -> None:
    pool, count = _get_shared_cpu_process_pool()
    if pool is None or count <= 0:
        return
    list(pool.map(_noop_warm, range(min(count, 8))))


def _subproc_media_item(args: tuple) -> dict:
    item, wanted_tuple, short_edge, quality, avif_effort, avif_speed, n_colors = args
    wanted = set(wanted_tuple)
    raw = item["bytes"]
    ext = item.get("extension", ".jpg")
    ftype = item.get("file_type", "image")
    out: dict = {}
    thumb_bytes_for_color: bytes | None = None
    try:
        if "thumbnail" in wanted:
            tres = generate_thumbnail_stateless(
                raw, extension=ext, file_type=ftype,
                short_edge=short_edge, quality=quality,
                avif_effort=avif_effort, avif_speed=avif_speed,
            )
            out["thumbnail"] = tres
            if tres.get("success") and tres.get("thumb_b64"):
                try:
                    thumb_bytes_for_color = base64.b64decode(tres["thumb_b64"])
                except Exception:
                    thumb_bytes_for_color = None
        if "color" in wanted:
            cres = extract_colors_stateless(
                raw, n_colors=n_colors, thumbnail=bool(item.get("thumbnail", False)),
            )
            if not cres.get("success") and thumb_bytes_for_color:
                cres = extract_colors_stateless(thumb_bytes_for_color, n_colors=n_colors, thumbnail=True)
            out["color"] = cres
        return out
    finally:
        if "thumbnail" in wanted:
            _maybe_trim_libc_heap(force=(len(raw) >= 2 * 1024 * 1024), every=8)
        else:
            _maybe_trim_libc_heap(force=False, every=64)


def _open_transposed_rgb(raw: bytes, *, draft_min_edge: int | None = None):
    """Open raw image bytes and return a standalone RGB Image while closing all intermediates.

    Pixel output is identical to ``ImageOps.exif_transpose(opened).copy()``, but the
    decoded frame is transposed in place, so we no longer pay two full-resolution
    copies per original (exif_transpose's defensive copy + the final standalone copy).
    """
    from PIL import Image, ImageOps

    opened = Image.open(BytesIO(raw))
    try:
        if (
            draft_min_edge
            and getattr(opened, "format", None) == "JPEG"
            and min(opened.size) >= draft_min_edge * 2
        ):
            try:
                scale = max(1, min(8, min(opened.size) // draft_min_edge))
                opened.draft(
                    "RGB",
                    (max(1, opened.size[0] // scale), max(1, opened.size[1] // scale)),
                )
            except Exception:
                pass
        opened.load()
        transposed = opened
        try:
            ImageOps.exif_transpose(opened, in_place=True)
        except TypeError:  # very old Pillow without in_place support
            transposed = ImageOps.exif_transpose(opened)
        try:
            if draft_min_edge and min(transposed.size) > draft_min_edge * 2 and max(transposed.size) <= min(transposed.size) * 8:
                scale_f = float(draft_min_edge * 2) / float(max(1, min(transposed.size)))
                nw = max(1, int(round(transposed.size[0] * scale_f)))
                nh = max(1, int(round(transposed.size[1] * scale_f)))
                shrunk = transposed.resize((nw, nh), Image.Resampling.BILINEAR)
                try:
                    return shrunk if shrunk.mode == "RGB" else shrunk.convert("RGB")
                finally:
                    if shrunk.mode != "RGB":
                        shrunk.close()
            if transposed.mode == "RGB":
                # Already a standalone, fully-loaded frame: hand it over without copying.
                result = transposed
                transposed = None
                if result is opened:
                    opened = None
                return result
            return transposed.convert("RGB")
        finally:
            if transposed is not None and transposed is not opened:
                transposed.close()
    finally:
        if opened is not None:
            try:
                opened.close()
            except Exception:
                pass


def _subproc_decode_rgb_bytes(raw: bytes) -> tuple:
    """Decode AVIF/JPEG bytes in a separate GIL-free process -> (w, h, rgb_bytes, err_code, bomb_recovered)."""
    from PIL import Image
    from services.pillow_runtime import pillow_truncated_images
    from services.thumbnail import _scoped_pillow_pixel_limit

    if not raw:
        return (0, 0, b"", "image_decode_failed", False)
    try:
        with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
            rgb = _open_transposed_rgb(raw)
            try:
                return (rgb.width, rgb.height, rgb.tobytes(), "", False)
            finally:
                rgb.close()
    except Image.DecompressionBombError:
        if raw[:3] == b"\xff\xd8\xff":
            try:
                from services.search_source_policy import bounded_large_jpeg
                rec_src = bounded_large_jpeg(BytesIO(raw))
                try:
                    rec = rec_src if rec_src.mode == "RGB" else rec_src.convert("RGB")
                    try:
                        return (rec.width, rec.height, rec.tobytes(), "", True)
                    finally:
                        if rec is not rec_src:
                            rec.close()
                finally:
                    rec_src.close()
            except Exception:
                pass
        return (0, 0, b"", "image_size_limit", False)
    except Exception:
        return (0, 0, b"", "image_decode_failed", False)
    finally:
        _maybe_trim_libc_heap(force=(len(raw) >= 2 * 1024 * 1024), every=32)


def _prep_wd_bgr_u8_from_rgb(rgb, target_sz: int = 448) -> bytes:
    import numpy as np
    from PIL import Image

    max_dim = max(rgb.size)
    if rgb.width == max_dim and rgb.height == max_dim:
        resized = rgb.resize((target_sz, target_sz), Image.LANCZOS)
    elif max_dim > target_sz * 2:
        # Scale proportionally to fit inside target_sz FIRST before white-padding so
        # extreme strips (e.g. 8192x2 or 50000x800) never allocate multi-GB square canvases.
        rw = max(1, int(round(rgb.width * target_sz / max_dim)))
        rh = max(1, int(round(rgb.height * target_sz / max_dim)))
        resized = Image.new("RGB", (target_sz, target_sz), (255, 255, 255))
        with rgb.resize((rw, rh), Image.LANCZOS) as scaled:
            resized.paste(scaled, ((target_sz - rw) // 2, (target_sz - rh) // 2))
    else:
        canvas = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        try:
            canvas.paste(rgb, ((max_dim - rgb.width) // 2, (max_dim - rgb.height) // 2))
            resized = canvas.resize((target_sz, target_sz), Image.LANCZOS)
        finally:
            canvas.close()
    try:
        return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8)[:, :, ::-1]).tobytes()
    finally:
        resized.close()


def _subproc_decode_and_prep_scene(raw: bytes) -> tuple:
    """Decode AVIF/JPEG + 224x224 BICUBIC RGB uint8 bytes in subprocess (4x smaller IPC, zero main-process GIL)."""
    from PIL import Image
    from services.pillow_runtime import pillow_truncated_images
    from services.thumbnail import _scoped_pillow_pixel_limit

    if not raw:
        return (b"", "image_decode_failed")
    try:
        with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
            rgb = _open_transposed_rgb(raw)
            try:
                with rgb.resize((224, 224), Image.Resampling.BICUBIC) as resized:
                    return (resized.tobytes(), "")
            finally:
                rgb.close()
    except Image.DecompressionBombError:
        if raw[:3] == b"\xff\xd8\xff":
            try:
                from services.search_source_policy import bounded_large_jpeg
                rec_src = bounded_large_jpeg(BytesIO(raw))
                try:
                    rec = rec_src if rec_src.mode == "RGB" else rec_src.convert("RGB")
                    try:
                        with rec.resize((224, 224), Image.Resampling.BICUBIC) as resized:
                            return (resized.tobytes(), "")
                    finally:
                        if rec is not rec_src:
                            rec.close()
                finally:
                    rec_src.close()
            except Exception:
                pass
        return (b"", "image_size_limit")
    except Exception:
        return (b"", "image_decode_failed")
    finally:
        _maybe_trim_libc_heap(force=False, every=64)


def _subproc_decode_and_prep_wd(raw: bytes) -> tuple:
    """Decode AVIF/JPEG + 448x448 white-pad LANCZOS BGR uint8 bytes in subprocess (4x smaller IPC, zero GIL)."""
    from PIL import Image
    from services.pillow_runtime import pillow_truncated_images
    from services.thumbnail import _scoped_pillow_pixel_limit

    if not raw:
        return (b"", "image_decode_failed")
    try:
        with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
            rgb = _open_transposed_rgb(raw)
            try:
                return (_prep_wd_bgr_u8_from_rgb(rgb, 448), "")
            finally:
                rgb.close()
    except Image.DecompressionBombError:
        if raw[:3] == b"\xff\xd8\xff":
            try:
                from services.search_source_policy import bounded_large_jpeg
                rec_src = bounded_large_jpeg(BytesIO(raw))
                try:
                    rgb = rec_src if rec_src.mode == "RGB" else rec_src.convert("RGB")
                    try:
                        return (_prep_wd_bgr_u8_from_rgb(rgb, 448), "")
                    finally:
                        if rgb is not rec_src:
                            rgb.close()
                finally:
                    rec_src.close()
            except Exception:
                pass
        return (b"", "image_size_limit")
    except Exception:
        return (b"", "image_decode_failed")
    finally:
        _maybe_trim_libc_heap(force=False, every=64)


def _subproc_decode_and_prep_multi(args: tuple) -> tuple:
    """Decode AVIF/JPEG ONCE in subprocess and emit compact uint8 buffers for wd/ram/scene simultaneously."""
    from PIL import Image
    from services.pillow_runtime import pillow_truncated_images
    from services.thumbnail import _scoped_pillow_pixel_limit

    raw, need_wd, need_ram, need_scene = args
    if not raw:
        return (b"", b"", b"", "image_decode_failed")

    def _build_from_rgb(rgb):
        wd_b = _prep_wd_bgr_u8_from_rgb(rgb, 448) if need_wd else b""
        ram_b = b""
        if need_ram:
            with rgb.resize((384, 384), Image.Resampling.BICUBIC) as r_ram:
                ram_b = r_ram.tobytes()
        sc_b = b""
        if need_scene:
            with rgb.resize((224, 224), Image.Resampling.BICUBIC) as r_sc:
                sc_b = r_sc.tobytes()
        return (wd_b, ram_b, sc_b, "")

    try:
        with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
            rgb = _open_transposed_rgb(raw)
            try:
                return _build_from_rgb(rgb)
            finally:
                rgb.close()
    except Image.DecompressionBombError:
        if raw[:3] == b"\xff\xd8\xff":
            try:
                from services.search_source_policy import bounded_large_jpeg
                rec_src = bounded_large_jpeg(BytesIO(raw))
                try:
                    rgb = rec_src if rec_src.mode == "RGB" else rec_src.convert("RGB")
                    try:
                        return _build_from_rgb(rgb)
                    finally:
                        if rgb is not rec_src:
                            rgb.close()
                finally:
                    rec_src.close()
            except Exception:
                pass
        return (b"", b"", b"", "image_size_limit")
    except Exception:
        return (b"", b"", b"", "image_decode_failed")
    finally:
        _maybe_trim_libc_heap(force=False, every=64)


def default_media_workers() -> int:
    """Default bounded CPU thread pool size for stateless thumbnail/color batches (<=0 means auto)."""
    raw = (os.environ.get("AISMART_WORKER_MEDIA_WORKERS") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return min(128, val)
        except (TypeError, ValueError):
            pass
    raw_threads = (os.environ.get("AISMART_WORKER_MEDIA_THREADS") or "").strip()
    if raw_threads:
        try:
            val_t = int(raw_threads)
            if val_t > 0:
                return min(64, val_t)
        except (TypeError, ValueError):
            pass
    cpus = os.cpu_count() or 4
    # Default up to 32 threads (unlocking 32T 5950X / 36T Xeon workstations;
    # users can override up to 64 via AISMART_WORKER_MEDIA_THREADS or 128 via Web UI / AISMART_WORKER_MEDIA_WORKERS).
    return max(1, min(cpus, 32))


def default_avif_speed() -> int:
    """Default Pillow AVIF encoder speed (0=slowest .. 10=fastest; 8 gives ~3x speedup at near-identical size)."""
    raw = (os.environ.get("AISMART_WORKER_AVIF_SPEED") or "").strip()
    if raw:
        try:
            return max(0, min(10, int(raw)))
        except (TypeError, ValueError):
            pass
    return 8


def _get_shared_media_pool(worker_count: int) -> ThreadPoolExecutor:
    """Return a shared bounded ThreadPoolExecutor so pipelined HTTP batches saturate cores without thrashing."""
    global _MEDIA_POOL, _MEDIA_POOL_SIZE, _BLAS_SINGLE_THREAD_INIT
    desired = max(1, min(128, int(worker_count)))
    with _MEDIA_POOL_LOCK:
        if not _BLAS_SINGLE_THREAD_INIT:
            _BLAS_SINGLE_THREAD_INIT = True
            try:
                from threadpoolctl import threadpool_limits
                threadpool_limits(limits=1)
            except Exception:
                pass
        if _MEDIA_POOL is None or _MEDIA_POOL_SIZE != desired:
            old = _MEDIA_POOL
            _MEDIA_POOL = ThreadPoolExecutor(max_workers=desired, thread_name_prefix="worker-media")
            _MEDIA_POOL_SIZE = desired
            if old is not None:
                old.shutdown(wait=False)
        return _MEDIA_POOL

_ALLOWED_VIDEO_EXTS = frozenset({
    ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm", ".m4v", ".ts", ".mts", ".3gp", ".ogv", ".mpg", ".mpeg",
})
_ALLOWED_IMAGE_EXTS = frozenset({
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp", ".ico",
    ".tga", ".pcx", ".ppm", ".pgm", ".pbm", ".dds", ".apng", ".icns", ".blp",
    ".psd", ".psb", ".avif", ".heic", ".heif",
})


def _safe_extension(extension: str, default: str = ".jpg") -> str:
    raw = str(extension or "").strip().lower()
    if not raw:
        return default
    if not raw.startswith("."):
        raw = "." + raw
    if len(raw) > 10 or any(ch not in ".abcdefghijklmnopqrstuvwxyz0123456789" for ch in raw):
        return default
    return raw


def _probe_nvenc() -> bool:
    global _NVENC_AVAILABLE
    with _NVENC_LOCK:
        if _NVENC_AVAILABLE is not None:
            return _NVENC_AVAILABLE
        try:
            from services.media_tools import ffmpeg_executable
            exe = ffmpeg_executable()
            if not exe:
                _NVENC_AVAILABLE = False
                return False
            proc = subprocess.run(
                [exe, "-hide_banner", "-encoders"],
                capture_output=True, text=True, timeout=8, check=False,
            )
            _NVENC_AVAILABLE = proc.returncode == 0 and "h264_nvenc" in (proc.stdout or "")
        except Exception:
            _NVENC_AVAILABLE = False
        return _NVENC_AVAILABLE


def _detect_cuda_devices() -> list[dict]:
    if os.environ.get("AISMART_WORKER_ROLE", "").strip().lower() == "cpu-only":
        return []
    if os.environ.get("AISMART_WORKER_DEVICE", "").strip().lower() == "cpu":
        return []
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        devices = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            devices.append({
                "id": idx,
                "name": str(props.name),
                "total_memory_mb": int(props.total_memory // (1024 * 1024)),
            })
        return devices
    except Exception:
        return []


def _probe_aligned_ai_workloads() -> dict:
    """Inspect locally available aligned AI model assets without loading heavy weights."""
    from services.local_clip import verified_project_checkpoint

    search_models: list[str] = []
    try:
        if verified_project_checkpoint("ViT-H-14", "laion2b_s32b_b79k") is not None:
            search_models.append("clip:ViT-H-14:laion2b_s32b_b79k")
    except Exception:
        pass
    mobilenet_path = _REPO_ROOT / "models" / "mobilenet_v3_small-047dcff4.pth"
    if mobilenet_path.is_file():
        search_models.append("mobilenet:mobilenet_v3_small")
    else:
        try:
            import torchvision  # noqa: F401
            search_models.append("mobilenet:mobilenet_v3_small")
        except Exception:
            pass

    wd_ok = (
        (_REPO_ROOT / "models_cache" / "wd_tagger" / "model.onnx").is_file()
        and (_REPO_ROOT / "models_cache" / "wd_tagger" / "selected_tags.csv").is_file()
    )
    ram_ok = (_REPO_ROOT / "models" / "tagging" / "ram_plus" / "ram_plus_swin_large_14m.pth").is_file()
    scene_ok = (
        (_REPO_ROOT / "models" / "scene" / "rope_vit_reg4_b14_capi-places365.onnx").is_file()
        and (_REPO_ROOT / "models" / "scene" / "rope_vit_reg4_b14_capi-places365.onnx_metadata.json").is_file()
    )
    face_root = Path(
        os.environ.get("AISMART_FACE_MODEL_ROOT")
        or str(_REPO_ROOT / "models_cache" / "insightface")
    )
    face_model_name = os.environ.get("AISMART_FACE_MODEL_NAME", "buffalo_l").strip() or "buffalo_l"
    face_ok = (face_root / "models" / face_model_name).is_dir()

    cuda_devices = _detect_cuda_devices()
    device = "cuda" if cuda_devices else "cpu"
    workloads: list[str] = []
    if search_models:
        workloads.append("search")
        try:
            import cv2  # noqa: F401
            workloads.append("video_search")
        except Exception:
            pass
    if wd_ok:
        workloads.append("wd")
    if ram_ok:
        workloads.append("ram")
    if scene_ok:
        workloads.append("scene")
    if face_ok:
        workloads.append("face")

    return {
        "available": bool(workloads),
        "device": device,
        "cuda_devices": cuda_devices,
        "workloads": workloads,
        "search_models": search_models,
    }


def cpu_media_capabilities(*, refresh: bool = False) -> dict:
    """Return cached stateless CPU/GPU media + aligned AI capabilities."""
    global _CAPABILITY_CACHE
    with _CAPABILITY_LOCK:
        if _CAPABILITY_CACHE is not None and not refresh:
            return dict(_CAPABILITY_CACHE)

    try:
        from services import thumbnail as thumb_mod
    except Exception:
        thumb_mod = None
    from services.media_tools import ffmpeg_executable

    has_ffmpeg = ffmpeg_executable() is not None
    try:
        import cv2  # noqa: F401
        has_opencv = True
    except Exception:
        has_opencv = False

    workloads = ["face_cluster"]
    if thumb_mod is not None:
        workloads = ["thumbnail", "color", "face_cluster"]
        if has_ffmpeg or has_opencv:
            workloads.append("video_thumbnail")
    if has_ffmpeg:
        workloads.append("video_transcode")

    payload = {
        "available": True,
        "cpu_count": int(os.cpu_count() or 1),
        "media_workers": default_media_workers(),
        "media_workers_control": True,
        "device_control": True,
        "multi_gpu_slots": True,
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        "default_avif_speed": default_avif_speed(),
        "avif_speed_control": True,
        "video_thumbnail_stream": True,
        "pyvips": bool(getattr(thumb_mod, "PYVIPS_AVAILABLE", False)) if thumb_mod is not None else False,
        "avif": bool(
            (getattr(thumb_mod, "PILLOW_AVIF_SUPPORT", False) or getattr(thumb_mod, "PYVIPS_AVAILABLE", False))
            if thumb_mod is not None else False
        ),
        "psd": bool(getattr(thumb_mod, "PSD_TOOLS_AVAILABLE", False)) if thumb_mod is not None else False,
        "ffmpeg": has_ffmpeg,
        "opencv": has_opencv,
        "nvenc": _probe_nvenc() if has_ffmpeg else False,
        "workloads": workloads,
        "aligned_ai": _probe_aligned_ai_workloads(),
    }
    with _CAPABILITY_LOCK:
        _CAPABILITY_CACHE = dict(payload)
    return payload


def _encode_pil_thumbnail(
    img,
    short_edge: int,
    quality: int,
    avif_support: bool,
    avif_speed: int | None = None,
) -> tuple[bytes, str]:
    from PIL import Image
    from services import thumbnail as thumb_mod

    work_img = img
    converted = None
    try:
        if img.mode in ("RGBA", "LA", "PA"):
            converted = Image.new("RGB", img.size, (30, 30, 46))
            alpha_ch = img.split()[-1]
            try:
                converted.paste(img, mask=alpha_ch)
            finally:
                alpha_ch.close()
            work_img = converted
        elif img.mode != "RGB":
            converted = img.convert("RGB")
            work_img = converted
        new_w, new_h = thumb_mod._clamped_thumbnail_target_size(work_img.width, work_img.height, short_edge)
        resized = work_img.resize((new_w, new_h), Image.LANCZOS)
        try:
            buf = BytesIO()
            if avif_support:
                resolved_speed = default_avif_speed() if avif_speed is None else max(0, min(10, int(avif_speed)))
                thumb_mod._save_pillow_avif(resized, buf, quality, avif_speed=resolved_speed)
                return buf.getvalue(), "image/avif"
            resized.save(buf, format="WebP", quality=quality)
            return buf.getvalue(), "image/webp"
        finally:
            resized.close()
    finally:
        if converted is not None:
            converted.close()


def _generate_pyvips_thumbnail(
    temp_path: str,
    short_edge: int,
    quality: int,
    avif_effort: int | None,
    avif_speed: int | None = None,
) -> tuple:
    from services import thumbnail as thumb_mod
    if not thumb_mod.PYVIPS_AVAILABLE:
        return False, b"", "", 0, 0
    orig_w, orig_h = 0, 0
    try:
        import pyvips
        header = pyvips.Image.new_from_file(temp_path, access="sequential")
        orig_w, orig_h = int(header.width), int(header.height)
        if orig_w <= 0 or orig_h <= 0:
            return False, b"", "", 0, 0
        if orig_w <= orig_h:
            tw, th = short_edge, max(1, round(orig_h * short_edge / orig_w))
        else:
            th, tw = short_edge, max(1, round(orig_w * short_edge / orig_h))
        image = pyvips.Image.thumbnail(temp_path, tw, height=th)
        effective_effort = avif_effort
        if effective_effort is None and avif_speed is not None:
            effective_effort = max(1, min(8, 9 - round(max(0, min(10, int(avif_speed))) * 0.8)))
        if effective_effort is None:
            thumb_bytes = image.write_to_buffer(".avif[Q=%d]" % quality)
        else:
            clamped = max(1, min(8, int(effective_effort)))
            thumb_bytes = image.write_to_buffer(".avif[Q=%d, effort=%d]" % (quality, clamped))
        return True, thumb_bytes, "image/avif", orig_w, orig_h
    except Exception:
        return False, b"", "", orig_w, orig_h


def _generate_video_thumbnail_stateless(
    temp_path: str,
    short_edge: int,
    quality: int,
    avif_support: bool,
    avif_speed: int | None = None,
) -> tuple:
    """Generate a video thumbnail using ffmpeg or OpenCV without consulting local settings DB."""
    from PIL import Image
    from services.media_tools import ffmpeg_executable, ffprobe_executable
    from services import thumbnail as thumb_mod

    orig_w, orig_h = 0, 0
    ffmpeg = ffmpeg_executable()
    ffprobe = ffprobe_executable()

    if ffmpeg:
        duration = 1.0
        if ffprobe:
            try:
                p_dur = subprocess.run(
                    [ffprobe, "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=noprint_wrappers=1:nokey=1", temp_path],
                    capture_output=True, text=True, timeout=15, check=False,
                )
                duration = thumb_mod._parse_ffprobe_float(p_dur.stdout, default=1.0)
                p_dim = subprocess.run(
                    [ffprobe, "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=width,height",
                     "-of", "csv=s=x:p=0", temp_path],
                    capture_output=True, text=True, timeout=15, check=False,
                )
                parts = (p_dim.stdout or "").strip().splitlines()
                if parts and "x" in parts[0]:
                    w_s, h_s = parts[0].split("x", 1)
                    orig_w = thumb_mod._safe_positive_int(w_s)
                    orig_h = thumb_mod._safe_positive_int(h_s)
            except Exception:
                pass
        seek = max(0.0, min(duration * 0.1, 30.0))
        try:
            proc = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{seek:.3f}",
                 "-i", temp_path, "-vframes", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                capture_output=True, timeout=30, check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                with Image.open(BytesIO(proc.stdout)) as img:
                    if orig_w <= 0 or orig_h <= 0:
                        orig_w, orig_h = img.size
                    thumb_bytes, mime = _encode_pil_thumbnail(
                        img, short_edge, quality, avif_support, avif_speed=avif_speed,
                    )
                    return True, thumb_bytes, mime, orig_w, orig_h, ""
        except Exception:
            pass

    # OpenCV fallback (10% frame)
    try:
        import cv2
        cap = cv2.VideoCapture(temp_path)
        try:
            if not cap.isOpened():
                return False, b"", "", orig_w, orig_h, "video_decode_failed"
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target = max(0, int(total_frames * 0.1)) if total_frames > 1 else 0
            if target > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = cap.read()
            if (not ok or frame is None) and target > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok or frame is None:
                return False, b"", "", orig_w, orig_h, "video_decode_failed"
            h, w = frame.shape[:2]
            if orig_w <= 0 or orig_h <= 0:
                orig_w, orig_h = int(w), int(h)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            thumb_bytes, mime = _encode_pil_thumbnail(
                img, short_edge, quality, avif_support, avif_speed=avif_speed,
            )
            return True, thumb_bytes, mime, orig_w, orig_h, ""
        finally:
            cap.release()
    except Exception:
        return False, b"", "", orig_w, orig_h, "video_decode_failed"


def generate_thumbnail_stateless(
    payload: bytes,
    *,
    extension: str,
    file_type: str = "image",
    short_edge: int = 320,
    quality: int = 75,
    avif_effort: int | None = None,
    avif_speed: int | None = None,
) -> dict:
    """Statelessly generate thumbnail bytes + original dimensions from raw file bytes."""
    from PIL import Image, ImageOps
    from services import thumbnail as thumb_mod

    se = max(64, min(2048, int(short_edge)))
    q = max(10, min(100, int(quality)))
    ext = _safe_extension(extension, ".jpg")
    ftype = str(file_type or "image").strip().lower()
    avif_ok = bool(getattr(thumb_mod, "PILLOW_AVIF_SUPPORT", False))
    resolved_speed = default_avif_speed() if avif_speed is None else max(0, min(10, int(avif_speed)))

    if not payload:
        return {
            "success": False, "thumb_b64": "", "mime": "",
            "orig_width": 0, "orig_height": 0, "error_code": "image_header_unrecognized",
        }

    # Video thumbnail via temporary file
    if ftype == "video" or ext in _ALLOWED_VIDEO_EXTS:
        with tempfile.TemporaryDirectory(prefix="aismart_vthumb_") as tmpdir:
            tmp_file = Path(tmpdir) / f"input{ext}"
            tmp_file.write_bytes(payload)
            ok, tbytes, mime, ow, oh, err = _generate_video_thumbnail_stateless(
                str(tmp_file), se, q, avif_ok, avif_speed=resolved_speed,
            )
            return {
                "success": bool(ok and tbytes),
                "thumb_b64": base64.b64encode(tbytes).decode("ascii") if ok and tbytes else "",
                "mime": mime if ok and tbytes else "",
                "orig_width": int(ow), "orig_height": int(oh),
                "error_code": "" if (ok and tbytes) else (err or "video_decode_failed"),
            }

    # GIF first frame
    if ftype == "gif" or ext == ".gif":
        try:
            with thumb_mod._scoped_pillow_pixel_limit():
                with Image.open(BytesIO(payload)) as opened:
                    img = ImageOps.exif_transpose(opened)
                    ow, oh = img.size
                    img.seek(0)
                    frame = img.copy()
                    tbytes, mime = _encode_pil_thumbnail(frame, se, q, avif_ok, avif_speed=resolved_speed)
            return {
                "success": True, "thumb_b64": base64.b64encode(tbytes).decode("ascii"),
                "mime": mime, "orig_width": int(ow), "orig_height": int(oh), "error_code": "",
            }
        except Exception:
            return {
                "success": False, "thumb_b64": "", "mime": "",
                "orig_width": 0, "orig_height": 0, "error_code": "image_payload_decode_failed",
            }

    # PSD/PSB
    if ext in thumb_mod.PSD_EXTENSIONS and thumb_mod.PSD_TOOLS_AVAILABLE:
        try:
            from psd_tools import PSDImage
            psd = PSDImage.open(BytesIO(payload))
            ow, oh = int(psd.width), int(psd.height)
            tbytes, mime = _encode_pil_thumbnail(psd.composite(), se, q, avif_ok, avif_speed=resolved_speed)
            return {
                "success": True, "thumb_b64": base64.b64encode(tbytes).decode("ascii"),
                "mime": mime, "orig_width": ow, "orig_height": oh, "error_code": "",
            }
        except Exception:
            pass

    # Try pyvips when available (for AVIF effort / HEIC / fast decode) via short temp file
    if thumb_mod.PYVIPS_AVAILABLE and (avif_effort is not None or ext not in thumb_mod.PILLOW_SUPPORTED):
        with tempfile.TemporaryDirectory(prefix="aismart_ithumb_") as tmpdir:
            tmp_file = Path(tmpdir) / f"input{ext}"
            tmp_file.write_bytes(payload)
            ok, tbytes, mime, ow, oh = _generate_pyvips_thumbnail(
                str(tmp_file), se, q, avif_effort, avif_speed=resolved_speed,
            )
            if ok and tbytes:
                return {
                    "success": True, "thumb_b64": base64.b64encode(tbytes).decode("ascii"),
                    "mime": mime, "orig_width": int(ow), "orig_height": int(oh), "error_code": "",
                }

    # Fast in-memory Pillow path (lock-free parallel decode + configurable AVIF speed)
    ok, tbytes, mime, ow, oh, err = thumb_mod._generate_image_bytes_pillow(
        "", src_data=payload, settings=(se, q, avif_ok), avif_speed=resolved_speed,
    )
    if ok and tbytes:
        return {
            "success": True, "thumb_b64": base64.b64encode(tbytes).decode("ascii"),
            "mime": mime, "orig_width": int(ow), "orig_height": int(oh), "error_code": "",
        }
    return {
        "success": False, "thumb_b64": "", "mime": "",
        "orig_width": int(ow), "orig_height": int(oh),
        "error_code": err or "image_payload_decode_failed",
    }


def extract_colors_stateless(
    payload: bytes,
    *,
    n_colors: int = 10,
    thumbnail: bool = False,
) -> dict:
    """Statelessly extract dominant colors JSON from raw image/thumbnail bytes."""
    from services.color_extract import _extract_colors

    if not payload:
        return {"success": False, "colors_json": "", "error_code": "empty_payload"}
    try:
        colors_json = _extract_colors(BytesIO(payload), max(1, min(32, int(n_colors))), thumbnail=bool(thumbnail))
        return {"success": bool(colors_json), "colors_json": colors_json, "error_code": ""}
    except Exception as exc:
        return {"success": False, "colors_json": "", "error_code": type(exc).__name__}


def process_media_batch_stateless(
    items: list[dict],
    workloads: list[str],
    *,
    short_edge: int = 320,
    quality: int = 75,
    avif_effort: int | None = None,
    avif_speed: int | None = None,
    n_colors: int = 10,
    max_workers: int | None = None,
) -> list[dict]:
    """Process a batch of media payloads for thumbnail and/or color in parallel."""
    wanted = set(workloads)
    configured_workers = (
        max(1, min(128, int(max_workers)))
        if (max_workers is not None and int(max_workers) > 0)
        else default_media_workers()
    )
    worker_count = max(1, min(len(items), configured_workers))

    def _one(item: dict) -> dict:
        raw = item["bytes"]
        ext = item.get("extension", ".jpg")
        ftype = item.get("file_type", "image")
        out: dict = {}
        thumb_bytes_for_color: bytes | None = None
        if "thumbnail" in wanted:
            tres = generate_thumbnail_stateless(
                raw, extension=ext, file_type=ftype,
                short_edge=short_edge, quality=quality,
                avif_effort=avif_effort, avif_speed=avif_speed,
            )
            out["thumbnail"] = tres
            if tres.get("success") and tres.get("thumb_b64"):
                try:
                    thumb_bytes_for_color = base64.b64decode(tres["thumb_b64"])
                except Exception:
                    thumb_bytes_for_color = None
        if "color" in wanted:
            # Prefer raw image bytes for exact color fidelity; fall back to generated thumbnail if needed.
            cres = extract_colors_stateless(
                raw, n_colors=n_colors, thumbnail=bool(item.get("thumbnail", False)),
            )
            if not cres.get("success") and thumb_bytes_for_color:
                cres = extract_colors_stateless(thumb_bytes_for_color, n_colors=n_colors, thumbnail=True)
            out["color"] = cres
        return out

    total_raw_bytes = sum(len(item.get("bytes") or b"") for item in items)
    heavy_thumb_batch = ("thumbnail" in wanted) and (total_raw_bytes >= 16 * 1024 * 1024)
    if heavy_thumb_batch:
        configured_workers = min(configured_workers, 20)
        worker_count = max(1, min(len(items), configured_workers))

    def _run_batch() -> list[dict]:
        if worker_count <= 1:
            return [_one(item) for item in items]
        if len(items) >= 8:
            proc_pool, proc_cnt = _get_shared_cpu_process_pool(configured_workers)
            if proc_pool is not None and proc_cnt > 1:
                try:
                    wanted_tuple = tuple(wanted)
                    task_args = [
                        (item, wanted_tuple, short_edge, quality, avif_effort, avif_speed, n_colors)
                        for item in items
                    ]
                    chunk_sz = 1 if ("thumbnail" in wanted) else max(1, len(task_args) // (proc_cnt * 2))
                    return list(proc_pool.map(_subproc_media_item, task_args, chunksize=chunk_sz))
                except Exception as exc:
                    logger.debug("Worker CPU process pool fallback to thread pool: %s", exc)
        pool = _get_shared_media_pool(configured_workers)
        return list(pool.map(_one, items))

    if heavy_thumb_batch:
        with _HEAVY_THUMB_BATCH_SEM:
            try:
                return _run_batch()
            finally:
                _maybe_trim_libc_heap(force=True)
    return _run_batch()


async def transcode_video_file_stream(
    temp_path: Path,
    cleanup_dir: tempfile.TemporaryDirectory,
    *,
    prefer_nvenc: bool = True,
    gpu_id: int | None = None,
    force_cpu: bool = False,
    cpu_threads: int | None = None,
    chunk_size: int = 65536,
) -> AsyncGenerator[bytes, None]:
    """Stream fragmented MP4 output from a temporary uploaded video file, then delete it."""
    from services.media_tools import ffmpeg_executable

    exe = ffmpeg_executable()
    if not exe:
        cleanup_dir.cleanup()
        raise RuntimeError("Worker FFmpeg executable is unavailable")

    def _build_cmd(use_nvenc: bool) -> list[str]:
        if use_nvenc:
            v_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "24", "-pix_fmt", "yuv420p"]
            if gpu_id is not None and int(gpu_id) >= 0:
                v_args.extend(["-gpu", str(int(gpu_id))])
        else:
            v_args = [
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-profile:v", "baseline", "-level", "4.0", "-pix_fmt", "yuv420p",
            ]
            if cpu_threads is not None and int(cpu_threads) > 0:
                v_args.extend(["-threads", str(max(1, min(64, int(cpu_threads))))])
        return [
            exe, "-hide_banner", "-loglevel", "error",
            "-i", str(temp_path),
            *v_args,
            "-c:a", "aac", "-b:a", "128k", "-ac", "2",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            "-f", "mp4", "pipe:1",
        ]

    use_nvenc = bool((not force_cpu) and prefer_nvenc and _probe_nvenc())

    async def _run_once(nvenc_flag: bool):
        proc = await asyncio.create_subprocess_exec(
            *_build_cmd(nvenc_flag),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stderr_chunks: list[bytes] = []

        async def _drain():
            total = 0
            if proc.stderr is None:
                return
            while True:
                data = await proc.stderr.read(4096)
                if not data:
                    break
                if total < 8192:
                    stderr_chunks.append(data[: 8192 - total])
                    total += len(data)

        drain_task = asyncio.create_task(_drain())
        return proc, drain_task, stderr_chunks

    proc = None
    drain_task = None
    from services.worker_pstate import worker_pstate_busy
    with worker_pstate_busy(enabled=use_nvenc):
        try:
            emitted = False
            proc, drain_task, stderr_chunks = await _run_once(use_nvenc)
            first_chunk = await proc.stdout.read(chunk_size) if proc.stdout else b""
            if not first_chunk and use_nvenc:
                # NVENC failed to initialize on this input — seamlessly fall back to CPU libx264.
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
                await drain_task
                logger.info("Worker NVENC produced no output; falling back to libx264")
                proc, drain_task, stderr_chunks = await _run_once(False)
                first_chunk = await proc.stdout.read(chunk_size) if proc.stdout else b""

            if first_chunk:
                emitted = True
                yield first_chunk
                while True:
                    chunk = await proc.stdout.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
            await proc.wait()
            await drain_task
            if not emitted and proc.returncode != 0:
                err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Worker video transcode failed (rc={proc.returncode}): {err_msg}")
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
            if drain_task is not None and not drain_task.done():
                drain_task.cancel()
            try:
                cleanup_dir.cleanup()
            except Exception:
                pass


# ════════════════════════════════════════════════════════════════
# Aligned Universal AI Runtime (works on both CUDA GPU & CPU-only)
# ════════════════════════════════════════════════════════════════

def parse_gpu_id_spec(spec: str) -> list[int]:
    """Parse GPU spec like '0,1', '0-3,5', 'gpu:0,2', or 'cuda:1' into sorted unique non-negative ints."""
    raw = str(spec or "").strip().lower()
    for prefix in ("gpu:", "cuda:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    out: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            if bounds[0].strip().isdecimal() and bounds[1].strip().isdecimal():
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
                if lo <= hi and (hi - lo) <= 64:
                    for idx in range(lo, hi + 1):
                        if idx not in seen:
                            seen.add(idx)
                            out.append(idx)
                    continue
            raise ValueError(f"invalid GPU ID range: {token}")
        if not token.isdecimal():
            raise ValueError(f"invalid GPU ID: {token}")
        idx = int(token)
        if idx < 0 or idx > 63:
            raise ValueError(f"GPU ID out of range: {idx}")
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _cuda_device_context(device_str: str | None):
    """Bind the calling OS thread's CUDA context to `cuda:<id>` so ORT/PyTorch multi-GPU streams never hit error 400."""
    from contextlib import contextmanager, nullcontext

    @contextmanager
    def _cm():
        dev_ctx = None
        if device_str and str(device_str).startswith("cuda:"):
            try:
                import torch
                if torch.cuda.is_available():
                    idx = int(str(device_str).split(":", 1)[1])
                    if 0 <= idx < int(torch.cuda.device_count()):
                        dev_ctx = torch.cuda.device(idx)
            except Exception:
                dev_ctx = None
        with (dev_ctx if dev_ctx is not None else nullcontext()):
            yield

    return _cm()


class AlignedAiWorkerRuntime:
    """Lazy, thread-safe, multi-GPU / CPU model-aligned AI runtime for Gallery Workers."""

    _LEGACY_SLOT = "default"

    def __init__(self):
        self._lock = threading.RLock()
        self._ort_init_lock = threading.Lock()
        self._state_cond = threading.Condition(self._lock)
        self._device_active: dict[str, dict[str, int]] = {}
        self._device_inflight: dict[str, int] = {}
        self._device_rr_cursor: int = 0
        self._slot_locks: dict[tuple[str, str], threading.Lock] = {}
        self._search_cache: dict[tuple, dict] = {}
        self._wd_taggers: dict[str, object] = {}
        self._ram_taggers: dict[str, object] = {}
        self._scene_models: dict[str, object] = {}
        self._face_apps: dict[str, object] = {}
        self._configure_torch_host_runtime()

    @staticmethod
    def _configure_torch_host_runtime() -> None:
        """Prevent multi-GPU worker threads from spawning N*18 OpenMP CPU threads while enabling cuDNN autotune."""
        try:
            import torch
            if hasattr(torch, "get_num_threads") and hasattr(torch, "set_num_threads"):
                cur_t = int(torch.get_num_threads())
                cap_t = max(1, min(4, (os.cpu_count() or 4) // 8))
                if cur_t > cap_t:
                    torch.set_num_threads(cap_t)
            if hasattr(torch, "backends") and hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = True
        except Exception:
            pass

    @staticmethod
    def _map_cpu(fn, items: list, *, cpu_threads: int | None = None) -> list:
        """Parallelize CPU-bound PIL decode / resize / tensor normalization across the shared worker pool."""
        if not items:
            return []
        if len(items) == 1:
            return [fn(items[0])]
        workers = (
            max(1, min(128, int(cpu_threads)))
            if (cpu_threads is not None and int(cpu_threads) > 0)
            else default_media_workers()
        )
        if workers <= 1:
            return [fn(item) for item in items]
        pool = _get_shared_media_pool(workers)
        return list(pool.map(fn, items))

    # Backward-compatible single-slot properties for existing unit tests/callers
    @property
    def _wd_tagger(self):
        return self._wd_taggers.get(self._LEGACY_SLOT)

    @_wd_tagger.setter
    def _wd_tagger(self, value):
        if value is None:
            self._wd_taggers.pop(self._LEGACY_SLOT, None)
        else:
            self._wd_taggers[self._LEGACY_SLOT] = value

    @property
    def _ram_tagger(self):
        return self._ram_taggers.get(self._LEGACY_SLOT)

    @_ram_tagger.setter
    def _ram_tagger(self, value):
        if value is None:
            self._ram_taggers.pop(self._LEGACY_SLOT, None)
        else:
            self._ram_taggers[self._LEGACY_SLOT] = value

    @property
    def _scene_model(self):
        return self._scene_models.get(self._LEGACY_SLOT)

    @_scene_model.setter
    def _scene_model(self, value):
        if value is None:
            self._scene_models.pop(self._LEGACY_SLOT, None)
        else:
            self._scene_models[self._LEGACY_SLOT] = value

    @property
    def _face_app(self):
        return self._face_apps.get(self._LEGACY_SLOT)

    @_face_app.setter
    def _face_app(self, value):
        if value is None:
            self._face_apps.pop(self._LEGACY_SLOT, None)
        else:
            self._face_apps[self._LEGACY_SLOT] = value

    def _slot_lock(self, workload: str, device_str: str) -> threading.Lock:
        key = (str(workload), str(device_str))
        with self._lock:
            lock = self._slot_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._slot_locks[key] = lock
            return lock

    @staticmethod
    def _available_gpu_ids() -> list[int]:
        return [int(g["id"]) for g in _detect_cuda_devices() if isinstance(g, dict) and "id" in g]

    @classmethod
    def resolve_target_devices(
        cls,
        *,
        device: str | None = None,
        gpu_ids: list[int] | None = None,
    ) -> list[str]:
        """Resolve concrete candidate devices (['cpu'] or ['cuda:0', 'cuda:1', ...])."""
        avail_gpus = cls._available_gpu_ids()
        avail_set = set(avail_gpus)
        raw_dev = str(device or "auto").strip().lower()

        if raw_dev == "cpu":
            return ["cpu"]

        # Normalize node-level allowed GPU pool (None = unrestricted, [] = CPU-only on this node)
        pool: list[int] | None = None
        if gpu_ids is not None:
            pool = [int(g) for g in gpu_ids if int(g) in avail_set]

        if raw_dev in ("", "auto"):
            if gpu_ids is not None:
                if pool:
                    return [f"cuda:{g}" for g in pool]
                return ["cpu"]
            if avail_gpus:
                return [f"cuda:{g}" for g in avail_gpus]
            return ["cpu"]

        if raw_dev in ("gpu", "cuda", "gpu:all", "cuda:all"):
            selected = pool if pool is not None else avail_gpus
            if not selected:
                raise ValueError("no CUDA GPU is enabled or available on this worker")
            return [f"cuda:{g}" for g in selected]

        if raw_dev.startswith(("gpu:", "cuda:")) or re.fullmatch(r"\d+(?:[-,]\d+)*", raw_dev):
            requested_ids = parse_gpu_id_spec(raw_dev)
            if not requested_ids:
                raise ValueError(f"empty GPU selector: {device}")
            allowed_set = set(pool) if pool is not None else avail_set
            matched = [g for g in requested_ids if g in allowed_set]
            if not matched:
                raise ValueError(
                    f"requested GPU IDs {requested_ids} are unavailable or disabled on this worker "
                    f"(allowed={sorted(allowed_set)})"
                )
            return [f"cuda:{g}" for g in matched]

        raise ValueError(f"unsupported compute device selector: {device}")

    def _search_keys_for_device_locked(self, device_str: str) -> list[tuple]:
        if device_str == self._LEGACY_SLOT:
            return list(self._search_cache.keys())
        return [
            key for key, entry in self._search_cache.items()
            if (isinstance(entry, dict) and str(entry.get("device_str") or "") == device_str)
            or (len(key) >= 4 and str(key[3]) == device_str)
            or (device_str == "cuda:0" and len(key) >= 4 and str(key[3]) == "cuda")
        ]

    def _loaded_workloads_on_device_locked(self, device_str: str) -> set[str]:
        loaded: set[str] = set()
        if self._search_keys_for_device_locked(device_str):
            loaded.add("search")
        if device_str in self._wd_taggers:
            loaded.add("wd")
        if device_str in self._ram_taggers:
            loaded.add("ram")
        if device_str in self._scene_models:
            loaded.add("scene")
        if device_str in self._face_apps:
            loaded.add("face")
        return loaded

    def _evict_workloads_on_device_locked(self, device_str: str, targets: set[str]) -> bool:
        import gc

        evicted = False
        if "search" in targets:
            for key in self._search_keys_for_device_locked(device_str):
                self._search_cache.pop(key, None)
                evicted = True
        if "wd" in targets and device_str in self._wd_taggers:
            tagger = self._wd_taggers.pop(device_str, None)
            try:
                if tagger is not None:
                    tagger.model = None
            except Exception:
                pass
            evicted = True
        if "ram" in targets and device_str in self._ram_taggers:
            tagger = self._ram_taggers.pop(device_str, None)
            try:
                if tagger is not None:
                    tagger.model = None
            except Exception:
                pass
            evicted = True
        if "scene" in targets and device_str in self._scene_models:
            model = self._scene_models.pop(device_str, None)
            try:
                if model is not None:
                    model.session = None
            except Exception:
                pass
            evicted = True
        if "face" in targets and device_str in self._face_apps:
            svc = self._face_apps.pop(device_str, None)
            try:
                if svc is not None:
                    svc._app = None
                    svc._loaded = False
            except Exception:
                pass
            evicted = True

        if evicted:
            gc.collect()
            if device_str != "cpu":
                try:
                    import torch
                    if torch.cuda.is_available():
                        if device_str.startswith("cuda:"):
                            with torch.cuda.device(device_str):
                                torch.cuda.empty_cache()
                        else:
                            torch.cuda.empty_cache()
                except Exception:
                    pass
            logger.info(
                "Worker evicted idle AI model slots %s on %s to prevent CUDA VRAM OOM",
                sorted(targets), device_str,
            )
        return evicted

    def _pick_candidate_device_locked(self, candidate_devices: list[str], needed: set[str]) -> str:
        if len(candidate_devices) == 1:
            return candidate_devices[0]
        n = len(candidate_devices)
        start = self._device_rr_cursor % n
        self._device_rr_cursor = (self._device_rr_cursor + 1) % n
        ordered = [candidate_devices[(start + i) % n] for i in range(n)]

        def _score(dev: str):
            inflight = self._device_inflight.get(dev, 0)
            loaded = self._loaded_workloads_on_device_locked(dev)
            missing = needed - loaded
            # Prefer GPUs with enough physical VRAM headroom (skipping GPUs occupied by external
            # services such as fastllm/ComfyUI), then least busy, then warm slots, then empty GPUs.
            vram_starved = (
                1
                if (
                    missing
                    and dev.startswith("cuda:")
                    and not self._has_vram_headroom_for_coexistence(dev, missing, min_reserve_mb=512)
                )
                else 0
            )
            has_all = 0 if not missing else 1
            needs_evict = 1 if (has_all and bool(loaded - needed) and dev != "cpu") else 0
            return (vram_starved, inflight, has_all, needs_evict)

        return min(ordered, key=_score)

    _WORKLOAD_VRAM_ESTIMATE_MB = {
        "scene": 600,
        "face": 1100,
        "wd": 2600,
        "search": 3000,
        "video_search": 3000,
        "ram": 3500,
    }

    @classmethod
    def _has_vram_headroom_for_coexistence(
        cls, device_str: str, missing: set[str], *, min_reserve_mb: int = 1800
    ) -> bool:
        """Return True when real CUDA device has ample free VRAM to keep existing models co-resident."""
        if not device_str.startswith("cuda:") or os.environ.get("AISMART_WORKER_STRICT_VRAM_EVICT") == "1":
            return False
        try:
            import torch
            if not torch.cuda.is_available():
                return False
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_str)
            if not isinstance(free_bytes, int) or not isinstance(total_bytes, int) or total_bytes <= 0:
                return False
            free_mb = free_bytes // (1024 * 1024)
            needed_mb = sum(cls._WORKLOAD_VRAM_ESTIMATE_MB.get(w, 2500) for w in missing) + max(256, int(min_reserve_mb))
            return free_mb >= needed_mb
        except Exception:
            return False

    def _acquire_device_workloads(
        self,
        workloads: list[str] | set[str],
        candidate_devices: list[str],
    ):
        """Pick the least-busy candidate device and evict idle VRAM slots ONLY when VRAM headroom is tight."""
        from contextlib import contextmanager

        needed = {str(w) for w in workloads}
        candidates = list(dict.fromkeys(candidate_devices)) or [self._LEGACY_SLOT]

        @contextmanager
        def _cm():
            chosen = None
            with self._state_cond:
                while True:
                    chosen = self._pick_candidate_device_locked(candidates, needed)
                    if chosen == "cpu":
                        # CPU RAM does not need per-switch CUDA VRAM eviction
                        break
                    loaded = self._loaded_workloads_on_device_locked(chosen)
                    missing = needed - loaded
                    other_loaded = loaded - needed
                    if not missing or not other_loaded:
                        break
                    if self._has_vram_headroom_for_coexistence(chosen, missing):
                        break
                    dev_active = self._device_active.get(chosen, {})
                    if any(dev_active.get(w, 0) > 0 for w in other_loaded):
                        self._state_cond.wait(timeout=0.5)
                        continue
                    self._evict_workloads_on_device_locked(chosen, other_loaded)
                    break
                self._device_inflight[chosen] = self._device_inflight.get(chosen, 0) + 1
                active_map = self._device_active.setdefault(chosen, {})
                for w in needed:
                    active_map[w] = active_map.get(w, 0) + 1
            from services.worker_pstate import worker_pstate_busy
            try:
                with worker_pstate_busy(enabled=(chosen != "cpu")):
                    yield chosen
            finally:
                with self._state_cond:
                    rem_in = self._device_inflight.get(chosen, 1) - 1
                    if rem_in <= 0:
                        self._device_inflight.pop(chosen, None)
                    else:
                        self._device_inflight[chosen] = rem_in
                    active_map = self._device_active.get(chosen)
                    if active_map is not None:
                        for w in needed:
                            rem = active_map.get(w, 1) - 1
                            if rem <= 0:
                                active_map.pop(w, None)
                            else:
                                active_map[w] = rem
                        if not active_map:
                            self._device_active.pop(chosen, None)
                    self._state_cond.notify_all()

        return _cm()

    def _acquire_workloads(self, workloads: list[str] | set[str]):
        """Backward-compatible default-slot workload acquisition."""
        return self._acquire_device_workloads(workloads, [self._LEGACY_SLOT])

    @staticmethod
    def _preferred_device() -> str:
        role = os.environ.get("AISMART_WORKER_ROLE", "").strip().lower()
        forced = os.environ.get("AISMART_WORKER_DEVICE", "").strip().lower()
        if role == "cpu-only" or forced == "cpu":
            return "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda:0"
        except Exception:
            pass
        return "cpu"

    def _resolve_single_device(self, device: str | None) -> str:
        if device and device != self._LEGACY_SLOT:
            return device
        return self._preferred_device()

    def _get_search_encoder(self, model_spec: dict | None, *, device_str: str | None = None) -> dict:
        import torch

        spec = model_spec or {}
        itoi_model = str(spec.get("itoi_model") or os.environ.get("ITOI_MODEL") or "clip").strip().lower()
        clip_name = str(spec.get("clip_model_name") or os.environ.get("CLIP_MODEL_NAME") or "ViT-H-14").strip()
        clip_pretrained = str(
            spec.get("clip_pretrained") or os.environ.get("CLIP_PRETRAINED") or "laion2b_s32b_b79k"
        ).strip()
        precision = str(spec.get("precision") or os.environ.get("SEARCH_GPU_PRECISION") or "fp32").strip().lower()
        resolved_dev = self._resolve_single_device(device_str)
        is_cuda = resolved_dev.startswith("cuda")
        if not is_cuda:
            precision = "fp32"
        key = (itoi_model, clip_name if itoi_model == "clip" else "mobilenet_v3_small",
               clip_pretrained if itoi_model == "clip" else "default", resolved_dev, precision)

        with self._lock:
            cached = self._search_cache.get(key)
            if cached is not None:
                return cached

        load_lock = self._slot_lock("search_load", resolved_dev)
        with load_lock:
            with self._lock:
                cached = self._search_cache.get(key)
                if cached is not None:
                    return cached

            device = torch.device(resolved_dev)
            if itoi_model == "clip":
                from services.local_clip import create_clip_with_transforms
                model, _, preprocess = create_clip_with_transforms(clip_name, clip_pretrained)
                dtype = torch.float16 if (is_cuda and precision == "fp16") else torch.float32
                if dtype == torch.float16:
                    model = model.half()
                model = model.to(device).eval()
                with torch.no_grad():
                    dummy = torch.randn(1, 3, 224, 224, device=device, dtype=dtype)
                    dim = int(model.encode_image(dummy).shape[1])
                entry = {
                    "kind": "clip",
                    "model": model,
                    "preprocess": preprocess,
                    "device": device,
                    "device_str": resolved_dev,
                    "dtype": dtype,
                    "dimension": dim,
                    "model_name": f"clip:{clip_name}",
                    "encoder_signature": f"clip:{clip_name}:{clip_pretrained}:{precision}",
                    "infer_lock": threading.Lock(),
                }
            elif itoi_model in ("mobilenet", "torch", "mobilenet_v3_small"):
                import torchvision.models as tv_models
                import torchvision.transforms as transforms
                model = tv_models.mobilenet_v3_small(weights=None)
                weight_path = _REPO_ROOT / "models" / "mobilenet_v3_small-047dcff4.pth"
                if weight_path.is_file():
                    state_dict = torch.load(str(weight_path), map_location=device, weights_only=True)
                    model.load_state_dict(state_dict)
                else:
                    model = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT)
                model.classifier = torch.nn.Identity()
                model = model.to(device).eval()
                preprocess = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                with torch.no_grad():
                    dummy = torch.randn(1, 3, 224, 224, device=device)
                    dim = int(model(dummy).shape[1])
                entry = {
                    "kind": "torch",
                    "model": model,
                    "preprocess": preprocess,
                    "device": device,
                    "device_str": resolved_dev,
                    "dtype": torch.float32,
                    "dimension": dim,
                    "model_name": "torch:mobilenet_v3_small",
                    "encoder_signature": "torch:mobilenet_v3_small:047dcff4:fp32",
                    "infer_lock": threading.Lock(),
                }
            else:
                raise ValueError(f"Unsupported aligned search model: {itoi_model}")

            with self._lock:
                self._search_cache[key] = entry
            logger.info(
                "Aligned worker search encoder loaded: %s dim=%d device=%s",
                entry["encoder_signature"], entry["dimension"], resolved_dev,
            )
            return entry

    @staticmethod
    def _search_micro_batch_size(entry: dict) -> int:
        dev_str = str(entry.get("device_str") or entry.get("device") or "cpu").strip().lower()
        if not dev_str.startswith("cuda"):
            return 16
        gpu_idx = 0
        if ":" in dev_str:
            try:
                gpu_idx = max(0, int(dev_str.split(":", 1)[1]))
            except (TypeError, ValueError):
                gpu_idx = 0
        for item in _detect_cuda_devices():
            if isinstance(item, dict) and int(item.get("id", -1)) == gpu_idx:
                mem_mb = int(item.get("total_memory_mb") or 0)
                if mem_mb > 0:
                    return 16 if mem_mb <= 10 * 1024 else 32
        try:
            import torch
            if torch.cuda.is_available():
                total_bytes = int(torch.cuda.get_device_properties(gpu_idx).total_memory)
                return 16 if total_bytes <= 10 * 1024 * 1024 * 1024 else 32
        except Exception:
            pass
        return 16

    @staticmethod
    def _guard_extreme_aspect_for_center_crop(pil_img):
        """Crop extreme (>8:1) strips to central min_d*8 before Resize(S)+CenterCrop(224)."""
        w, h = pil_img.size
        min_d = min(w, h)
        max_d = max(w, h)
        if min_d <= 0 or max_d <= 2048 or max_d <= min_d * 8:
            return pil_img, False
        keep = max(8, min_d * 8)
        if w > keep:
            x0 = (w - keep) // 2
            return pil_img.crop((x0, 0, x0 + keep, h)), True
        y0 = (h - keep) // 2
        return pil_img.crop((0, y0, w, y0 + keep)), True

    def infer_search(
        self,
        pil_images: list,
        model_spec: dict | None = None,
        *,
        device_str: str | None = None,
        cpu_threads: int | None = None,
        preprepared_tensors: list | None = None,
    ) -> list[dict]:
        import numpy as np
        import torch

        if not pil_images and not preprepared_tensors:
            return []
        entry = self._get_search_encoder(model_spec, device_str=device_str)
        micro_batch = self._search_micro_batch_size(entry)
        prep_fn = entry["preprocess"]

        def _safe_prep(img):
            guarded, created = self._guard_extreme_aspect_for_center_crop(img)
            try:
                return prep_fn(guarded)
            finally:
                if created:
                    guarded.close()

        # Parallelize PIL resize/crop/normalize across CPU cores OUTSIDE the GPU lock
        tensors = (
            preprepared_tensors
            if preprepared_tensors is not None
            else self._map_cpu(_safe_prep, pil_images, cpu_threads=cpu_threads)
        )

        def _encode_chunk(sub_tensors: list) -> np.ndarray:
            batch = torch.stack(sub_tensors).to(device=entry["device"], dtype=entry["dtype"])
            if entry["kind"] == "clip":
                feats = entry["model"].encode_image(batch).float()
            else:
                feats = entry["model"](batch).float()
            norms = feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            feats = feats / norms
            return feats.detach().cpu().numpy().astype(np.float32)

        vec_chunks: list[np.ndarray] = []
        with entry["infer_lock"], _cuda_device_context(entry.get("device_str")), torch.inference_mode():
            for start in range(0, len(tensors), micro_batch):
                sub_tensors = tensors[start : start + micro_batch]
                try:
                    vec_chunks.append(_encode_chunk(sub_tensors))
                except RuntimeError as exc:
                    if len(sub_tensors) > 1 and "out of memory" in str(exc).lower():
                        try:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                        for single_t in sub_tensors:
                            vec_chunks.append(_encode_chunk([single_t]))
                    else:
                        raise

        vecs = np.concatenate(vec_chunks, axis=0) if len(vec_chunks) > 1 else vec_chunks[0]
        dim_val = int(vecs.shape[1]) if vecs.ndim == 2 else int(entry["dimension"])
        model_name = entry["model_name"]
        enc_sig = entry["encoder_signature"]
        results = []
        for vec in vecs:
            vec_c = np.ascontiguousarray(vec.reshape(-1), dtype=np.float32)
            results.append({
                "dimension": dim_val,
                "dtype": "float32",
                "normalized": True,
                "model_name": model_name,
                "encoder_signature": enc_sig,
                "embedding_b64": base64.b64encode(vec_c.tobytes()).decode("ascii"),
            })
        return results

    def index_video_file(
        self,
        video_path: str,
        model_spec: dict | None = None,
        *,
        device: str | None = None,
        gpu_ids: list[int] | None = None,
    ) -> dict:
        """Run single-pass video frame sampling + shot dedup + aligned feature encoding on the Worker."""
        candidates = self.resolve_target_devices(device=device, gpu_ids=gpu_ids)
        with self._acquire_device_workloads(["search"], candidates) as chosen_device:
            res = self._index_video_file_acquired(
                video_path, model_spec=model_spec, device_str=chosen_device,
            )
            res["device"] = chosen_device
            return res

    def _index_video_file_acquired(
        self,
        video_path: str,
        model_spec: dict | None = None,
        *,
        device_str: str | None = None,
    ) -> dict:
        import cv2
        import numpy as np
        from PIL import Image
        from services.video_search import VideoIndexTaskState, VideoSearchEngine, _round_time

        entry = self._get_search_encoder(model_spec, device_str=device_str)
        helper = VideoSearchEngine.__new__(VideoSearchEngine)
        helper._task_state = VideoIndexTaskState()
        helper._cancel_event = threading.Event()
        helper._log_last_ts = 0.0

        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            capture.release()
            return {
                "encoder_signature": entry["encoder_signature"],
                "model_name": entry["model_name"],
                "dimension": int(entry["dimension"]),
                "metadata": {},
                "records": [],
            }
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (frame_count / fps) if (fps > 0.0 and frame_count > 0) else 0.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        capture.release()

        metadata = {
            "duration_sec": float(duration),
            "fps": float(fps),
            "frame_count": int(frame_count),
            "width": width,
            "height": height,
        }
        if duration <= 0.0:
            fixed_points = {0.0}
            probe_set = set()
            scan_points = [0.0]
        else:
            fixed_points = {
                _round_time(min(float(sec), duration))
                for sec in np.arange(0.0, duration + 0.0001, 1.0)
            }
            probe_raw = [float(x) for x in np.arange(0.0, duration + 0.0001, 0.25)]
            probe_set = {_round_time(x) for x in probe_raw}
            scan_points = sorted(probe_set | fixed_points)

        records: list[dict] = []
        pending: list[tuple[float, Image.Image]] = []
        prev_probe_sig = None
        last_shot_ts = -999.0
        last_cand_ts: float | None = None
        last_kept_sig = None
        last_kept_ts: float | None = None

        def _flush():
            if not pending:
                return
            encoded = self.infer_search(
                [img for _, img in pending], model_spec=model_spec, device_str=device_str,
            )
            for (ts_val, img), enc in zip(pending, encoded):
                img.close()
                records.append({
                    "timestamp_sec": float(ts_val),
                    "vector_b64": enc["embedding_b64"],
                })
            pending.clear()

        frames_iter = helper._iter_frames_at_timestamps(
            video_path, scan_points, fps, frame_count, read_ahead=True,
        )
        try:
            for ts_val, frame_bgr in frames_iter:
                if frame_bgr is None:
                    continue
                ts_r = _round_time(float(ts_val))
                sig = helper._frame_signature(frame_bgr)
                is_shot = False
                if duration > 0.0 and ts_r in probe_set:
                    if (
                        helper._looks_like_new_shot(prev_probe_sig, sig)
                        and (float(ts_val) - last_shot_ts) >= 0.4
                    ):
                        is_shot = True
                        last_shot_ts = float(ts_val)
                    prev_probe_sig = sig
                if not ((ts_r in fixed_points) or is_shot):
                    continue
                if last_cand_ts is not None and abs(ts_r - last_cand_ts) < 0.2:
                    continue
                last_cand_ts = ts_r
                if not helper._should_keep_frame(last_kept_sig, sig, last_kept_ts, ts_r):
                    continue
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pending.append((float(ts_r), Image.fromarray(rgb)))
                last_kept_sig = sig
                last_kept_ts = float(ts_r)
                if len(pending) >= 32:
                    _flush()
            _flush()
        finally:
            try:
                frames_iter.close()
            except Exception:
                pass
            for _, img in pending:
                try:
                    img.close()
                except Exception:
                    pass

        return {
            "encoder_signature": entry["encoder_signature"],
            "model_name": entry["model_name"],
            "dimension": int(entry["dimension"]),
            "metadata": metadata,
            "records": records,
        }

    @staticmethod
    def _is_static_batch1_input(input_meta) -> bool:
        shape = getattr(input_meta, "shape", None)
        if isinstance(shape, (list, tuple)) and len(shape) >= 1:
            dim0 = shape[0]
            if isinstance(dim0, int) and not isinstance(dim0, bool) and dim0 == 1:
                return True
        return False

    def _get_wd_tagger(self, resolved_dev: str, cpu_threads: int | None = None):
        from services.wd_tagger import WDTagger

        tagger = self._wd_taggers.get(resolved_dev)
        if tagger is not None:
            return tagger
        slot_lock = self._slot_lock("wd", resolved_dev)
        with slot_lock, _cuda_device_context(resolved_dev):
            tagger = self._wd_taggers.get(resolved_dev)
            if tagger is None:
                with self._ort_init_lock:
                    tagger = self._wd_taggers.get(resolved_dev)
                    if tagger is None:
                        tagger = WDTagger(device=resolved_dev, cpu_threads=cpu_threads)
                        tagger.ensure_loaded()
                        with self._lock:
                            self._wd_taggers[resolved_dev] = tagger
        return tagger

    def infer_wd(
        self,
        pil_images: list,
        floor: float = 0.50,
        *,
        device_str: str | None = None,
        cpu_threads: int | None = None,
        preprepared_tensors: list | None = None,
        preprepared_u8_bgr: list[bytes] | None = None,
    ) -> list[dict]:
        import numpy as np
        from PIL import Image
        from services.wd_tagger import MODEL_INPUT_SIZE

        if not pil_images and not preprepared_tensors and not preprepared_u8_bgr:
            return []
        resolved_dev = self._resolve_single_device(device_str)
        tagger = self._get_wd_tagger(resolved_dev, cpu_threads=cpu_threads)
        slot_lock = self._slot_lock("wd", resolved_dev)

        def _prep_wd_one(pil_img) -> np.ndarray:
            rgb_local = pil_img if getattr(pil_img, "mode", "") == "RGB" else None
            if rgb_local is None:
                rgba = pil_img.convert("RGBA")
                try:
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    try:
                        bg.paste(rgba, (0, 0), rgba)
                        rgb_local = bg.convert("RGB")
                    finally:
                        bg.close()
                finally:
                    rgba.close()
            try:
                u8_bgr = _prep_wd_bgr_u8_from_rgb(rgb_local, MODEL_INPUT_SIZE)
                return np.frombuffer(u8_bgr, dtype=np.uint8).reshape(
                    (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3)
                ).astype(np.float32)
            finally:
                if rgb_local is not pil_img and rgb_local is not None:
                    rgb_local.close()

        preprocessed = None
        if preprepared_u8_bgr is None:
            if preprepared_tensors is not None:
                preprocessed = preprepared_tensors
            else:
                # Parallelize 448x448 Lanczos white-pad across CPU cores OUTSIDE GPU slot_lock
                preprocessed = self._map_cpu(_prep_wd_one, pil_images, cpu_threads=cpu_threads)

        total_items = len(preprepared_u8_bgr) if preprepared_u8_bgr is not None else len(preprocessed)
        all_scores: list = []
        micro_batch = 16
        with slot_lock, _cuda_device_context(resolved_dev):
            inp0 = tagger.model.get_inputs()[0]
            input_name = inp0.name
            batch1_only = bool(getattr(tagger, "_wd_batch1_only", False))
            if not batch1_only and self._is_static_batch1_input(inp0):
                batch1_only = True
                try:
                    tagger._wd_batch1_only = True
                except Exception:
                    pass
            for start in range(0, total_items, micro_batch):
                if preprepared_u8_bgr is not None:
                    chunk_u8 = preprepared_u8_bgr[start : start + micro_batch]
                    batch_arr = np.frombuffer(b"".join(chunk_u8), dtype=np.uint8).reshape(
                        (len(chunk_u8), MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3)
                    ).astype(np.float32)
                    chunk_len = len(chunk_u8)
                else:
                    chunk = preprocessed[start : start + micro_batch]
                    batch_arr = None if (batch1_only or len(chunk) == 1) else np.stack(chunk, axis=0)
                    chunk_len = len(chunk)
                if batch1_only or chunk_len == 1:
                    if batch_arr is not None:
                        for r_i in range(chunk_len):
                            all_scores.append(tagger.model.run(None, {input_name: batch_arr[r_i : r_i + 1]})[0][0])
                    else:
                        for arr in chunk:
                            all_scores.append(tagger.model.run(None, {input_name: np.expand_dims(arr, axis=0)})[0][0])
                else:
                    try:
                        preds = tagger.model.run(None, {input_name: batch_arr})[0]
                        if len(preds) != chunk_len:
                            raise RuntimeError(f"unexpected WD batch output length: {len(preds)} != {chunk_len}")
                        for row_idx in range(chunk_len):
                            all_scores.append(preds[row_idx])
                    except Exception:
                        batch1_only = True
                        try:
                            tagger._wd_batch1_only = True
                        except Exception:
                            pass
                        for r_i in range(chunk_len):
                            single_in = (
                                batch_arr[r_i : r_i + 1]
                                if batch_arr is not None
                                else np.expand_dims(chunk[r_i], axis=0)
                            )
                            all_scores.append(tagger.model.run(None, {input_name: single_in})[0][0])

        # Post-processing OUTSIDE GPU slot_lock (np.flatnonzero reduces 9k classes to ~10 passing tags)
        tag_names = tagger.tag_names
        tag_categories = tagger.tag_categories
        max_len = min(len(tag_names), len(tag_categories))
        outputs = []
        for scores in all_scores:
            scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
            bound = min(max_len, int(scores_arr.size))
            passing = np.flatnonzero(scores_arr[:bound] >= floor)
            tags = []
            for i in passing:
                idx = int(i)
                cat = int(tag_categories[idx])
                if cat in {0, 4}:
                    sc = float(scores[idx])
                    if sc >= floor:
                        tags.append({"name": tag_names[idx], "category": cat, "score": sc})
            tags.sort(key=lambda item: item["score"], reverse=True)
            outputs.append({"tags": tags})
        return outputs

    @staticmethod
    def _forward_ram_batch(tagger, batch_tensor, floor: float) -> list[dict]:
        import numpy as np
        import torch

        m = tagger.model
        bsz = int(batch_tensor.shape[0])
        if (
            hasattr(m, "visual_encoder")
            and hasattr(m, "image_proj")
            and hasattr(m, "label_embed")
            and hasattr(m, "wordvec_proj")
            and hasattr(m, "tagging_head")
            and hasattr(m, "fc")
        ):
            from contextlib import nullcontext

            dev_str = str(getattr(batch_tensor, "device", ""))
            use_fp16 = (
                dev_str.startswith("cuda")
                and os.environ.get("AISMART_RAM_FP32", "").strip().lower() not in {"1", "true", "yes", "on"}
                and hasattr(torch, "amp")
                and hasattr(torch.amp, "autocast")
            )
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_fp16 else nullcontext()
            with amp_ctx:
                image_embeds = m.image_proj(m.visual_encoder(batch_tensor))
                image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=batch_tensor.device)
                image_cls = image_embeds[:, 0, :].float() if use_fp16 else image_embeds[:, 0, :]
                num_class = int(m.num_class)
                des_per_class = int(m.label_embed.shape[0] // num_class)
                embed_dim = int(m.label_embed.shape[-1])
                label_embed_f = m.label_embed.float() if use_fp16 else m.label_embed
                reweight_f = m.reweight_scale.float() if use_fp16 else m.reweight_scale
                image_cls = image_cls / image_cls.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                logits_pi = (reweight_f.exp() * (image_cls @ label_embed_f.t())).view(
                    bsz, num_class, des_per_class
                )
                wn = torch.nn.functional.softmax(logits_pi, dim=2)
                reshaped = label_embed_f.view(num_class, des_per_class, embed_dim)
                lab = torch.einsum("bcd,cde->bce", wn, reshaped).to(image_embeds.dtype)
                lab = torch.nn.functional.relu(m.wordvec_proj(lab))
                tagging_embed = m.tagging_head(
                    encoder_embeds=lab,
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_atts,
                    return_dict=False,
                    mode="tagging",
                )
                logits = m.fc(tagging_embed[0]).squeeze(-1)
                if use_fp16:
                    logits = logits.float()
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            probs_batch = torch.sigmoid(logits).detach().cpu().numpy()
            names = m.tag_list
            delete_raw = getattr(m, "delete_tag_index", ()) or ()
        elif callable(m):
            raw_out = m(batch_tensor)
            if hasattr(raw_out, "detach"):
                probs_batch = raw_out.detach().cpu().numpy()
            else:
                probs_batch = np.asarray(raw_out, dtype=np.float32)
            if probs_batch.ndim != 2 or probs_batch.shape[0] != bsz:
                raise RuntimeError(f"unexpected RAM batch output shape: {probs_batch.shape}")
            names = getattr(m, "tag_list", None) or getattr(tagger, "tag_list", None)
            if names is None:
                raise RuntimeError("RAM model missing tag_list")
            num_class = min(len(names), int(probs_batch.shape[1]))
            delete_raw = getattr(m, "delete_tag_index", None) or getattr(tagger, "delete_tag_index", ()) or ()
        else:
            raise RuntimeError("RAM model does not expose batched forward interface")

        if int(probs_batch.shape[0]) != bsz:
            raise RuntimeError(f"unexpected RAM batch output count: {probs_batch.shape[0]} != {bsz}")

        delete_set = set(int(x) for x in delete_raw)
        chunk_outputs: list[dict] = []
        for row_idx in range(bsz):
            probs = probs_batch[row_idx]
            bound = min(num_class, int(probs.size))
            passing = np.flatnonzero(probs[:bound] >= floor)
            tags = [
                {"name": str(names[int(i)]), "score": float(probs[int(i)])}
                for i in passing
                if int(i) not in delete_set and float(probs[int(i)]) >= floor
            ]
            tags.sort(key=lambda item: item["score"], reverse=True)
            chunk_outputs.append({"tags": tags})
        return chunk_outputs

    def _get_ram_tagger(self, resolved_dev: str):
        from services.ram_tagger import RamTagger

        tagger = self._ram_taggers.get(resolved_dev)
        if tagger is not None:
            return tagger
        slot_lock = self._slot_lock("ram", resolved_dev)
        with slot_lock, _cuda_device_context(resolved_dev):
            tagger = self._ram_taggers.get(resolved_dev)
            if tagger is None:
                tagger = RamTagger(device=resolved_dev)
                tagger.ensure_loaded()
                with self._lock:
                    self._ram_taggers[resolved_dev] = tagger
        return tagger

    def infer_ram(
        self,
        pil_images: list,
        floor: float = 0.50,
        *,
        device_str: str | None = None,
        cpu_threads: int | None = None,
        preprepared_u8_rgb: list[bytes] | None = None,
    ) -> list[dict]:
        import numpy as np
        import torch
        from PIL import Image

        if not pil_images and not preprepared_u8_rgb:
            return []
        resolved_dev = self._resolve_single_device(device_str)
        tagger = self._get_ram_tagger(resolved_dev)
        slot_lock = self._slot_lock("ram", resolved_dev)

        def _single_ram(img) -> dict:
            pairs = tagger.tag_with_scores(img, floor=floor)
            tags = [{"name": str(name), "score": float(score)} for name, score in pairs]
            tags.sort(key=lambda item: item["score"], reverse=True)
            return {"tags": tags}

        batch1_only = bool(getattr(tagger, "_ram_batch1_only", False))
        transform = getattr(tagger, "transform", None)
        model = getattr(tagger, "model", None)
        if batch1_only or transform is None or model is None:
            imgs_src = (
                [Image.frombytes("RGB", (384, 384), raw_b) for raw_b in preprepared_u8_rgb]
                if preprepared_u8_rgb is not None
                else pil_images
            )
            with slot_lock, _cuda_device_context(resolved_dev), torch.inference_mode():
                return [_single_ram(pil_img) for pil_img in imgs_src]

        # Detect standard Normalize(mean, std) at tail of torchvision Compose for zero-CPU GPU u8->fp32 normalization
        norm_mean_std = None
        t_steps = getattr(transform, "transforms", None)
        if preprepared_u8_rgb is not None and isinstance(t_steps, (list, tuple)) and t_steps:
            last_t = t_steps[-1]
            if hasattr(last_t, "mean") and hasattr(last_t, "std"):
                try:
                    norm_mean_std = (
                        [float(x) for x in last_t.mean],
                        [float(x) for x in last_t.std],
                    )
                except Exception:
                    norm_mean_std = None

        prepped_all = None
        if preprepared_u8_rgb is None and (hasattr(model, "visual_encoder") or callable(model)):
            try:
                prepped_all = self._map_cpu(
                    lambda img: transform(img.convert("RGB")),
                    pil_images,
                    cpu_threads=cpu_threads,
                )
            except Exception:
                prepped_all = None

        target_dev = getattr(tagger, "device", None) or resolved_dev
        total_items = len(preprepared_u8_rgb) if preprepared_u8_rgb is not None else len(pil_images)
        outputs: list[dict] = []
        micro_batch = 16
        with slot_lock, _cuda_device_context(resolved_dev), torch.inference_mode():
            mean_t = None
            std_t = None
            if norm_mean_std is not None and hasattr(torch, "tensor"):
                mean_t = torch.tensor(norm_mean_std[0], dtype=torch.float32, device=target_dev).view(1, 3, 1, 1)
                std_t = torch.tensor(norm_mean_std[1], dtype=torch.float32, device=target_dev).view(1, 3, 1, 1)
            for start in range(0, total_items, micro_batch):
                chunk_len = min(micro_batch, total_items - start)
                if batch1_only:
                    for idx_c in range(start, start + chunk_len):
                        pil_img = (
                            Image.frombytes("RGB", (384, 384), preprepared_u8_rgb[idx_c])
                            if preprepared_u8_rgb is not None
                            else pil_images[idx_c]
                        )
                        outputs.append(_single_ram(pil_img))
                    continue
                if chunk_len == 1 and hasattr(tagger, "tag_with_scores") and not (
                    hasattr(model, "visual_encoder") or callable(model)
                ):
                    pil_img = (
                        Image.frombytes("RGB", (384, 384), preprepared_u8_rgb[start])
                        if preprepared_u8_rgb is not None
                        else pil_images[start]
                    )
                    outputs.append(_single_ram(pil_img))
                    continue
                try:
                    if preprepared_u8_rgb is not None and mean_t is not None and std_t is not None:
                        chunk_u8 = preprepared_u8_rgb[start : start + chunk_len]
                        arr_u8 = np.frombuffer(b"".join(chunk_u8), dtype=np.uint8).reshape((chunk_len, 384, 384, 3))
                        gpu_u8 = torch.from_numpy(arr_u8.copy()).to(target_dev, non_blocking=True)
                        batch_tensor = (gpu_u8.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0) - mean_t) / std_t
                    elif preprepared_u8_rgb is not None:
                        chunk_u8 = preprepared_u8_rgb[start : start + chunk_len]
                        tensors = [transform(Image.frombytes("RGB", (384, 384), raw_b)) for raw_b in chunk_u8]
                        batch_tensor = torch.stack(tensors, dim=0).to(target_dev)
                    else:
                        chunk_imgs = pil_images[start : start + chunk_len]
                        tensors = (
                            prepped_all[start : start + chunk_len]
                            if prepped_all is not None
                            else [transform(img.convert("RGB")) for img in chunk_imgs]
                        )
                        batch_tensor = torch.stack(tensors, dim=0).to(target_dev)
                    outputs.extend(self._forward_ram_batch(tagger, batch_tensor, floor))
                except Exception:
                    if chunk_len > 1 or hasattr(tagger, "tag_with_scores"):
                        batch1_only = True
                        try:
                            tagger._ram_batch1_only = True
                        except Exception:
                            pass
                        for idx_c in range(start, start + chunk_len):
                            pil_img = (
                                Image.frombytes("RGB", (384, 384), preprepared_u8_rgb[idx_c])
                                if preprepared_u8_rgb is not None
                                else pil_images[idx_c]
                            )
                            outputs.append(_single_ram(pil_img))
                    else:
                        raise
        return outputs

    def _get_scene_model(self, resolved_dev: str, cpu_threads: int | None = None):
        from services.scene_local_runtime import load_bundled_local_scene

        model = self._scene_models.get(resolved_dev)
        if model is not None:
            return model
        slot_lock = self._slot_lock("scene", resolved_dev)
        with slot_lock, _cuda_device_context(resolved_dev):
            model = self._scene_models.get(resolved_dev)
            if model is None:
                with self._ort_init_lock:
                    model = self._scene_models.get(resolved_dev)
                    if model is None:
                        model = load_bundled_local_scene(device=resolved_dev, cpu_threads=cpu_threads)
                        with self._lock:
                            self._scene_models[resolved_dev] = model
        return model

    def infer_scene(
        self,
        pil_images: list,
        top_k: int = 25,
        *,
        device_str: str | None = None,
        cpu_threads: int | None = None,
        preprepared_tensors: list | None = None,
        preprepared_u8_rgb: list[bytes] | None = None,
        rgb_stats: tuple | None = None,
    ) -> list[dict]:
        import numpy as np

        if not pil_images and not preprepared_tensors and not preprepared_u8_rgb:
            return []
        resolved_dev = self._resolve_single_device(device_str)
        model = self._get_scene_model(resolved_dev, cpu_threads=cpu_threads)
        slot_lock = self._slot_lock("scene", resolved_dev)

        limit = max(1, min(365, int(top_k)))
        prepared = None
        mean_arr = None
        std_arr = None
        if preprepared_u8_rgb is not None and rgb_stats is not None:
            mean_arr = np.asarray(rgb_stats[0], dtype=np.float32)
            std_arr = np.asarray(rgb_stats[1], dtype=np.float32)
        elif preprepared_u8_rgb is not None:
            from PIL import Image
            prepared = self._map_cpu(
                lambda raw_b: model.prepare(Image.frombytes("RGB", (224, 224), raw_b)),
                preprepared_u8_rgb,
                cpu_threads=cpu_threads,
            )
        elif preprepared_tensors is not None:
            prepared = preprepared_tensors
        else:
            # Parallelize 224x224 BICUBIC resize + normalize across CPU cores OUTSIDE GPU slot_lock
            prepared = self._map_cpu(
                lambda pil_img: model.prepare(pil_img.convert("RGB")),
                pil_images,
                cpu_threads=cpu_threads,
            )
        session = getattr(model, "session", None)
        names = getattr(model, "names", None)
        if session is None or names is None:
            if prepared is None and preprepared_u8_rgb is not None:
                u8_all = np.frombuffer(b"".join(preprepared_u8_rgb), dtype=np.uint8).reshape(
                    (len(preprepared_u8_rgb), 224, 224, 3)
                ).astype(np.float32)
                norm_all = np.ascontiguousarray(
                    np.transpose((u8_all * np.float32(1.0 / 255.0) - mean_arr) / std_arr, (0, 3, 1, 2)),
                    dtype=np.float32,
                )
                prepared = [norm_all[i] for i in range(len(preprepared_u8_rgb))]
            with slot_lock, _cuda_device_context(resolved_dev):
                outputs = []
                for tensor in prepared:
                    pairs = model.topk(tensor, limit)
                    outputs.append({
                        "scenes": [{"name": str(name), "score": float(score)} for name, score in pairs]
                    })
                return outputs

        def _logits_row_to_scenes(row_logits: np.ndarray) -> dict:
            scores = np.exp(row_logits - row_logits.max())
            scores /= scores.sum()
            k = min(limit, int(scores.size), len(names))
            top_idx = np.argsort(-scores)[:k]
            return {
                "scenes": [{"name": str(names[int(idx)]), "score": float(scores[int(idx)])} for idx in top_idx]
            }

        total_items = len(preprepared_u8_rgb) if (preprepared_u8_rgb is not None and mean_arr is not None) else len(prepared)
        raw_steps: list[tuple[str, object]] = []
        micro_batch = 32
        with slot_lock, _cuda_device_context(resolved_dev):
            inp0 = session.get_inputs()[0] if hasattr(session, "get_inputs") else None
            input_name = getattr(model, "input_name", None) or (inp0.name if inp0 is not None else "input")
            batch1_only = bool(getattr(model, "_scene_batch1_only", False))
            if not batch1_only and inp0 is not None and self._is_static_batch1_input(inp0):
                batch1_only = True
                try:
                    model._scene_batch1_only = True
                except Exception:
                    pass

            def _single_scene_locked(tensor: np.ndarray) -> tuple[str, object]:
                if hasattr(model, "topk"):
                    pairs = model.topk(tensor, limit)
                    return ("pairs", [{"name": str(name), "score": float(score)} for name, score in pairs])
                preds = session.run(None, {input_name: np.expand_dims(tensor, axis=0)})[0]
                logits = np.asarray(preds, dtype=np.float32)
                if logits.ndim != 2 or logits.shape[0] != 1 or not np.isfinite(logits).all():
                    raise RuntimeError("bundled Places365 returned invalid logits")
                return ("logits", logits[0])

            for start in range(0, total_items, micro_batch):
                if preprepared_u8_rgb is not None and mean_arr is not None:
                    chunk_u8 = preprepared_u8_rgb[start : start + micro_batch]
                    chunk_len = len(chunk_u8)
                    u8_batch = np.frombuffer(b"".join(chunk_u8), dtype=np.uint8).reshape(
                        (chunk_len, 224, 224, 3)
                    ).astype(np.float32)
                    batch_arr = np.ascontiguousarray(
                        np.transpose((u8_batch * np.float32(1.0 / 255.0) - mean_arr) / std_arr, (0, 3, 1, 2)),
                        dtype=np.float32,
                    )
                    chunk = None
                else:
                    chunk = prepared[start : start + micro_batch]
                    chunk_len = len(chunk)
                    batch_arr = None if (batch1_only or chunk_len == 1) else np.stack(chunk, axis=0)
                if batch1_only or chunk_len == 1:
                    for r_i in range(chunk_len):
                        single_t = batch_arr[r_i] if batch_arr is not None else chunk[r_i]
                        raw_steps.append(_single_scene_locked(single_t))
                else:
                    try:
                        preds = session.run(None, {input_name: batch_arr})[0]
                        logits_batch = np.asarray(preds, dtype=np.float32)
                        if (
                            logits_batch.ndim != 2
                            or logits_batch.shape[0] != chunk_len
                            or not np.isfinite(logits_batch).all()
                        ):
                            raise RuntimeError("bundled Places365 returned invalid batch logits")
                        raw_steps.append(("batch_logits", logits_batch))
                    except Exception:
                        batch1_only = True
                        try:
                            model._scene_batch1_only = True
                        except Exception:
                            pass
                        for r_i in range(chunk_len):
                            single_t = batch_arr[r_i] if batch_arr is not None else chunk[r_i]
                            raw_steps.append(_single_scene_locked(single_t))

        # Softmax + top-k post-processing OUTSIDE GPU slot_lock
        outputs: list[dict] = []
        for kind, val in raw_steps:
            if kind == "pairs":
                outputs.append({"scenes": val})
            elif kind == "logits":
                outputs.append(_logits_row_to_scenes(val))
            else:
                logits_batch = val
                for row_idx in range(int(logits_batch.shape[0])):
                    outputs.append(_logits_row_to_scenes(logits_batch[row_idx]))
        return outputs

    def _get_face_service(self, resolved_dev: str, cpu_threads: int | None = None):
        from services.face_recognition import FaceRecognitionService

        svc = self._face_apps.get(resolved_dev)
        if svc is not None:
            return svc
        slot_lock = self._slot_lock("face", resolved_dev)
        with slot_lock, _cuda_device_context(resolved_dev):
            svc = self._face_apps.get(resolved_dev)
            if svc is None:
                with self._ort_init_lock:
                    svc = self._face_apps.get(resolved_dev)
                    if svc is None:
                        svc = FaceRecognitionService(device=resolved_dev, cpu_threads=cpu_threads)
                        svc.ensure_loaded()
                        with self._lock:
                            self._face_apps[resolved_dev] = svc
        return svc

    def infer_face(
        self,
        payloads: list[bytes],
        *,
        device_str: str | None = None,
        cpu_threads: int | None = None,
        predecoded_bgrs: list | None = None,
        predecoded_errors: dict[int, str] | None = None,
    ) -> list[dict]:
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
        from services.pillow_runtime import pillow_truncated_images
        from services.thumbnail import _scoped_pillow_pixel_limit

        if not payloads and not predecoded_bgrs:
            return []
        try:
            import pillow_avif  # noqa: F401
        except Exception:
            pass

        resolved_dev = self._resolve_single_device(device_str)
        svc = self._get_face_service(resolved_dev, cpu_threads=cpu_threads)
        slot_lock = self._slot_lock("face", resolved_dev)

        def _decode_bgr_one(raw: bytes):
            if not raw:
                return (None, "image_decode_failed")
            try:
                with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
                    with Image.open(BytesIO(raw)) as hdr:
                        _ = hdr.size
                arr_buf = np.frombuffer(raw, dtype=np.uint8)
                bgr_direct = cv2.imdecode(arr_buf, cv2.IMREAD_COLOR)
                if bgr_direct is not None and bgr_direct.ndim == 3 and bgr_direct.shape[0] > 0 and bgr_direct.shape[1] > 0:
                    return (bgr_direct, "")
                with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
                    rgb = _open_transposed_rgb(raw)
                    try:
                        return (cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), "")
                    finally:
                        rgb.close()
            except Image.DecompressionBombError:
                return (None, "image_size_limit")
            except Exception:
                return (None, "image_decode_failed")

        if predecoded_bgrs is not None:
            err_map = predecoded_errors or {}
            decoded_items = [
                (bgr, err_map.get(idx, "image_decode_failed" if bgr is None else ""))
                for idx, bgr in enumerate(predecoded_bgrs)
            ]
        else:
            # Parallelize full-resolution image decode across CPU cores OUTSIDE GPU slot_lock
            decoded_items = self._map_cpu(_decode_bgr_one, payloads, cpu_threads=cpu_threads)

        detected_per_idx: list[list | None] = [None] * len(decoded_items)
        with slot_lock, _cuda_device_context(resolved_dev):
            for idx, (bgr, err_code) in enumerate(decoded_items):
                if bgr is None or err_code:
                    continue
                try:
                    detected_per_idx[idx] = svc.detect_faces_from_array(bgr)
                except cv2.error:
                    decoded_items[idx] = (None, "image_decode_failed")
                    continue
                if not detected_per_idx[idx]:
                    decoded_items[idx] = (None, "")

        def _post_face_one(idx: int) -> dict:
            bgr, err_code = decoded_items[idx]
            if err_code:
                decoded_items[idx] = (None, err_code)
                return {"faces": [], "error_code": err_code}
            detected = detected_per_idx[idx] or []
            if not detected:
                decoded_items[idx] = (None, "")
                return {"faces": []}
            if bgr is None:
                return {"faces": [], "error_code": "image_decode_failed"}
            try:
                faces_out = []
                for face in detected:
                    emb = np.asarray(face["embedding"], dtype=np.float32).reshape(-1)
                    crop_bytes = svc.crop_face_array_to_blob(bgr, face["bbox"])
                    faces_out.append({
                        "bbox": [int(v) for v in face["bbox"]],
                        "det_score": float(face["det_score"]),
                        "embedding_b64": base64.b64encode(emb.tobytes()).decode("ascii"),
                        "crop_b64": base64.b64encode(crop_bytes).decode("ascii") if crop_bytes else "",
                        "crop_mime": "image/jpeg",
                        "age": int(face.get("age") or 0),
                        "gender": str(face.get("gender") or ""),
                    })
                return {"faces": faces_out}
            finally:
                decoded_items[idx] = (None, "")

        # Encode JPEG face crops + base64 in parallel OUTSIDE GPU slot_lock
        return self._map_cpu(_post_face_one, list(range(len(decoded_items))), cpu_threads=cpu_threads)

    def infer_batch_detailed(
        self,
        payloads: list[bytes],
        workloads: list[str],
        *,
        model_spec: dict | None = None,
        device: str | None = None,
        gpu_ids: list[int] | None = None,
        cpu_threads: int | None = None,
    ) -> tuple[list[dict], str]:
        from contextlib import nullcontext
        import numpy as np
        from PIL import Image
        from services.pillow_runtime import pillow_truncated_images
        from services.thumbnail import _scoped_pillow_pixel_limit

        try:
            import pillow_avif  # noqa: F401
        except Exception:
            pass

        wanted = list(dict.fromkeys(workloads))
        candidates = self.resolve_target_devices(device=device, gpu_ids=gpu_ids)
        outputs = [{} for _ in payloads]
        total_raw_bytes = sum(len(b) for b in payloads) if payloads else 0
        heavy_original_ai = (
            any(w in ("face", "search") for w in wanted)
            and total_raw_bytes >= 20 * 1024 * 1024
        )
        need_pil = any(w in ("search", "wd", "ram", "scene") for w in wanted)
        pil_images: list = []
        preprep_search_tensors: list | None = None
        preprep_wd_u8: list[bytes] | None = None
        preprep_ram_u8: list[bytes] | None = None
        preprep_scene_u8: list[bytes] | None = None
        sc_rgb_stats: tuple | None = None
        valid_indices: list[int] = []
        decode_errors: dict[int, str] = {}
        bomb_recovered_indices: set[int] = set()

        def _load_scene_stats():
            cached = getattr(self, "_cached_scene_rgb_stats", None)
            if cached is not None:
                return cached
            sc_meta_path = _REPO_ROOT / "models" / "scene" / "rope_vit_reg4_b14_capi-places365.onnx_metadata.json"
            if not sc_meta_path.is_file():
                return None
            import json as _json

            raw_meta = _json.loads(sc_meta_path.read_text(encoding="utf-8"))["rgb_stats"]
            stats = (
                tuple(float(x) for x in raw_meta["mean"]),
                tuple(float(x) for x in raw_meta["std"]),
            )
            self._cached_scene_rgb_stats = stats
            return stats

        def _decode_pil_one(raw: bytes, *, for_search: bool = False):
            if not raw:
                return (None, "image_decode_failed", False)
            try:
                with _scoped_pillow_pixel_limit(), pillow_truncated_images(True):
                    return (_open_transposed_rgb(raw, draft_min_edge=1024 if for_search else None), "", False)
            except Image.DecompressionBombError:
                if raw[:3] == b"\xff\xd8\xff":
                    try:
                        from services.search_source_policy import bounded_large_jpeg
                        return (bounded_large_jpeg(BytesIO(raw)), "", True)
                    except Exception:
                        pass
                return (None, "image_size_limit", False)
            except Exception:
                return (None, "image_decode_failed", False)

        heavy_ctx = _HEAVY_ORIGINAL_AI_SEM if heavy_original_ai else nullcontext()
        with heavy_ctx:
            try:
                # Fast fused search-only path: decode -> preprocess (224x224 tensor) -> close immediately per thread!
                # Drops 32x80MP peak RAM from ~4.8 GB raw RGB IPC to <60 MB with zero accuracy change.
                if wanted == ["search"] and payloads:
                    with self._acquire_device_workloads(wanted, candidates) as chosen_device:
                        entry = self._get_search_encoder(model_spec, device_str=chosen_device)
                        prep_fn = entry["preprocess"]

                        def _decode_and_prep_search_one(raw: bytes):
                            pil_img, err_code, _bomb = _decode_pil_one(raw, for_search=True)
                            if pil_img is None:
                                return (None, err_code or "image_decode_failed")
                            guarded, created = self._guard_extreme_aspect_for_center_crop(pil_img)
                            try:
                                return (prep_fn(guarded), "")
                            except Exception:
                                return (None, "image_decode_failed")
                            finally:
                                if created:
                                    guarded.close()
                                pil_img.close()

                        prepped_search = self._map_cpu(
                            _decode_and_prep_search_one, payloads, cpu_threads=cpu_threads,
                        )
                        preprep_search_tensors = []
                        for idx, (tensor, err_code) in enumerate(prepped_search):
                            if tensor is not None:
                                preprep_search_tensors.append(tensor)
                                valid_indices.append(idx)
                            else:
                                decode_errors[idx] = err_code or "image_decode_failed"
                        if preprep_search_tensors:
                            for idx, item in zip(
                                valid_indices,
                                self.infer_search(
                                    [],
                                    model_spec=model_spec,
                                    device_str=chosen_device,
                                    cpu_threads=cpu_threads,
                                    preprepared_tensors=preprep_search_tensors,
                                ),
                            ):
                                outputs[idx]["search"] = item
                        for idx, err in decode_errors.items():
                            outputs[idx]["search"] = {"embedding_b64": "", "error_code": err}
                        # malloc_trim(0) walks every arena while holding its lock and stalled
                        # all decode threads (~11% of worker CPU at every=8); 64 keeps RSS bounded.
                        _maybe_trim_libc_heap(every=16)
                        return outputs, chosen_device

                # Decode AVIF/JPEG bytes across multi-process CPU workers (bypassing pillow_avif GIL!) BEFORE acquiring any GPU slot!
                if need_pil and payloads:
                    wanted_set = set(wanted)
                    use_subproc_for_pil = wanted_set.issubset({"wd", "ram", "scene"})
                    proc_pool, proc_cnt = (
                        _get_shared_cpu_process_pool(cpu_threads)
                        if (use_subproc_for_pil and len(payloads) >= 8)
                        else (None, 0)
                    )
                    used_proc = False
                    if proc_pool is not None and proc_cnt > 1:
                        chunk_sz = max(1, len(payloads) // (proc_cnt * 2))
                        try:
                            if wanted == ["wd"]:
                                preprep_wd_u8 = []
                                for idx, (u8_b, err_code) in enumerate(
                                    proc_pool.map(_subproc_decode_and_prep_wd, payloads, chunksize=chunk_sz)
                                ):
                                    if u8_b:
                                        preprep_wd_u8.append(u8_b)
                                        valid_indices.append(idx)
                                    else:
                                        decode_errors[idx] = err_code or "image_decode_failed"
                                used_proc = True
                            elif wanted == ["scene"]:
                                sc_rgb_stats = _load_scene_stats()
                                if sc_rgb_stats is not None:
                                    preprep_scene_u8 = []
                                    for idx, (u8_b, err_code) in enumerate(
                                        proc_pool.map(_subproc_decode_and_prep_scene, payloads, chunksize=chunk_sz)
                                    ):
                                        if u8_b:
                                            preprep_scene_u8.append(u8_b)
                                            valid_indices.append(idx)
                                        else:
                                            decode_errors[idx] = err_code or "image_decode_failed"
                                    used_proc = True
                            elif wanted_set and wanted_set.issubset({"wd", "ram", "scene"}):
                                need_w = "wd" in wanted_set
                                need_r = "ram" in wanted_set
                                need_s = "scene" in wanted_set
                                if need_s:
                                    sc_rgb_stats = _load_scene_stats()
                                if not need_s or sc_rgb_stats is not None:
                                    if need_w:
                                        preprep_wd_u8 = []
                                    if need_r:
                                        preprep_ram_u8 = []
                                    if need_s:
                                        preprep_scene_u8 = []
                                    multi_args = [(raw, need_w, need_r, need_s) for raw in payloads]
                                    for idx, (wb, rb, sb, err_code) in enumerate(
                                        proc_pool.map(_subproc_decode_and_prep_multi, multi_args, chunksize=chunk_sz)
                                    ):
                                        if not err_code and ((not need_w or wb) and (not need_r or rb) and (not need_s or sb)):
                                            if need_w:
                                                preprep_wd_u8.append(wb)
                                            if need_r:
                                                preprep_ram_u8.append(rb)
                                            if need_s:
                                                preprep_scene_u8.append(sb)
                                            valid_indices.append(idx)
                                        else:
                                            decode_errors[idx] = err_code or "image_decode_failed"
                                    used_proc = True
                        except Exception as exc:
                            logger.debug("Worker AI process-pool decode fallback to threadpool: %s", exc)
                            pil_images.clear()
                            valid_indices.clear()
                            decode_errors.clear()
                            bomb_recovered_indices.clear()
                            preprep_wd_u8 = None
                            preprep_ram_u8 = None
                            preprep_scene_u8 = None
                            used_proc = False

                    if not used_proc:
                        decoded_pil = self._map_cpu(_decode_pil_one, payloads, cpu_threads=cpu_threads)
                        for idx, (pil_img, err_code, bomb_recovered) in enumerate(decoded_pil):
                            if pil_img is not None:
                                pil_images.append(pil_img)
                                valid_indices.append(idx)
                                if bomb_recovered:
                                    bomb_recovered_indices.add(idx)
                            else:
                                decode_errors[idx] = err_code or "image_decode_failed"

                predecoded_bgrs = None
                predecoded_face_errors = None
                if "face" in wanted and payloads and need_pil and pil_images:
                    predecoded_bgrs = [None] * len(payloads)
                    predecoded_face_errors = dict(decode_errors)
                    non_bomb_pairs = [
                        (idx, img)
                        for idx, img in zip(valid_indices, pil_images)
                        if idx not in bomb_recovered_indices
                    ]
                    for b_idx in bomb_recovered_indices:
                        predecoded_face_errors[b_idx] = "image_size_limit"
                    if non_bomb_pairs:
                        bgr_list = self._map_cpu(
                            lambda img: np.ascontiguousarray(np.asarray(img)[:, :, ::-1]),
                            [img for _, img in non_bomb_pairs],
                            cpu_threads=cpu_threads,
                        )
                        for (idx, _img), bgr_arr in zip(non_bomb_pairs, bgr_list):
                            predecoded_bgrs[idx] = bgr_arr

                with self._acquire_device_workloads(wanted, candidates) as chosen_device:
                    if "search" in wanted:
                        if pil_images:
                            for idx, item in zip(
                                valid_indices,
                                self.infer_search(
                                    pil_images,
                                    model_spec=model_spec,
                                    device_str=chosen_device,
                                    cpu_threads=cpu_threads,
                                ),
                            ):
                                outputs[idx]["search"] = item
                        for idx, err in decode_errors.items():
                            outputs[idx]["search"] = {"embedding_b64": "", "error_code": err}
                    if "wd" in wanted:
                        if preprep_wd_u8 is not None and preprep_wd_u8:
                            for idx, item in zip(
                                valid_indices,
                                self.infer_wd(
                                    [],
                                    device_str=chosen_device,
                                    cpu_threads=cpu_threads,
                                    preprepared_u8_bgr=preprep_wd_u8,
                                ),
                            ):
                                outputs[idx]["wd"] = item
                        elif pil_images:
                            for idx, item in zip(
                                valid_indices,
                                self.infer_wd(pil_images, device_str=chosen_device, cpu_threads=cpu_threads),
                            ):
                                outputs[idx]["wd"] = item
                        for idx, err in decode_errors.items():
                            outputs[idx]["wd"] = {"tags": [], "error_code": err}
                    if "ram" in wanted:
                        if preprep_ram_u8 is not None and preprep_ram_u8:
                            for idx, item in zip(
                                valid_indices,
                                self.infer_ram(
                                    [],
                                    device_str=chosen_device,
                                    cpu_threads=cpu_threads,
                                    preprepared_u8_rgb=preprep_ram_u8,
                                ),
                            ):
                                outputs[idx]["ram"] = item
                        elif pil_images:
                            for idx, item in zip(
                                valid_indices,
                                self.infer_ram(pil_images, device_str=chosen_device, cpu_threads=cpu_threads),
                            ):
                                outputs[idx]["ram"] = item
                        for idx, err in decode_errors.items():
                            outputs[idx]["ram"] = {"tags": [], "error_code": err}
                    if "scene" in wanted:
                        if preprep_scene_u8 is not None and preprep_scene_u8:
                            for idx, item in zip(
                                valid_indices,
                                self.infer_scene(
                                    [],
                                    device_str=chosen_device,
                                    cpu_threads=cpu_threads,
                                    preprepared_u8_rgb=preprep_scene_u8,
                                    rgb_stats=sc_rgb_stats,
                                ),
                            ):
                                outputs[idx]["scene"] = item
                        elif pil_images:
                            for idx, item in zip(
                                valid_indices,
                                self.infer_scene(pil_images, device_str=chosen_device, cpu_threads=cpu_threads),
                            ):
                                outputs[idx]["scene"] = item
                        for idx, err in decode_errors.items():
                            outputs[idx]["scene"] = {"scenes": [], "error_code": err}
                    for img in pil_images:
                        try:
                            img.close()
                        except Exception:
                            pass
                    pil_images.clear()
                    if "face" in wanted:
                        for out, item in zip(
                            outputs,
                            self.infer_face(
                                payloads,
                                device_str=chosen_device,
                                cpu_threads=cpu_threads,
                                predecoded_bgrs=predecoded_bgrs,
                                predecoded_errors=predecoded_face_errors,
                            ),
                        ):
                            out["face"] = item
                    return outputs, chosen_device
            finally:
                for img in pil_images:
                    try:
                        img.close()
                    except Exception:
                        pass
                pil_images.clear()
                predecoded_bgrs = None
                if total_raw_bytes >= 8 * 1024 * 1024:
                    # A forced gc.collect()+malloc_trim(0) after EVERY >=8 MB batch held the GIL
                    # and every arena lock, serializing all concurrent original-image batches
                    # (~24% of worker time, GPUs idle). Trim periodically; force only for
                    # exceptionally large payloads.
                    _maybe_trim_libc_heap(
                        force=(total_raw_bytes >= 128 * 1024 * 1024), every=16
                    )

    def infer_batch(
        self,
        payloads: list[bytes],
        workloads: list[str],
        *,
        model_spec: dict | None = None,
        device: str | None = None,
        gpu_ids: list[int] | None = None,
        cpu_threads: int | None = None,
    ) -> list[dict]:
        outputs, _chosen = self.infer_batch_detailed(
            payloads,
            workloads,
            model_spec=model_spec,
            device=device,
            gpu_ids=gpu_ids,
            cpu_threads=cpu_threads,
        )
        return outputs


_aligned_runtime: AlignedAiWorkerRuntime | None = None
_aligned_runtime_lock = threading.Lock()


def get_aligned_ai_runtime() -> AlignedAiWorkerRuntime:
    global _aligned_runtime
    if _aligned_runtime is None:
        with _aligned_runtime_lock:
            if _aligned_runtime is None:
                _aligned_runtime = AlignedAiWorkerRuntime()
    return _aligned_runtime
