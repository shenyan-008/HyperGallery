# PURPOSE: Execute on-demand artifact generation and authoritative per-file persistence. WHEN: A Gallery task processes one file or a remote tag batch. MAINTAIN: Keep source replacements transactional and signatures after commits. DO NOT: Inspect media outside processing calls or bypass source-store change records.
"""
按需处理流水线（On-demand Processing Pipeline）

按需加载缩略图时，读取原图一次，所有任务共享同一份数据：
  - 同步快速任务：缩略图 + 宽高 + 色调 + 伪装检测
  - 异步慢速任务：WD Tagger + 人脸识别
  - LLM 描述仅由用户显式的单文件/批量任务触发，浏览缩略图绝不自动消耗 API 配额
  - 模型不可用时自动跳过
"""
import io
import json
import os
import logging
import threading
import colorsys
import math
import time
from collections import deque

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def _ensure_torch_loaded_before_numpy():
    """On Windows, torch must be imported before numpy in processes that use both."""
    try:
        import torch  # noqa: F401
    except Exception as e:
        logger.debug("torch preload before numpy failed: %s", e)


# 各模型可用性缓存（None=未检测, True=可用, False=不可用）
_model_available = {
    'wd_tagger': None,
    'face': None,
    'clip': None,
    'ram': None,
}


def _check_model_available(model_name: str) -> bool:
    """检测模型是否可用（只检测一次，结果缓存）"""
    if _model_available[model_name] is not None:
        return _model_available[model_name]

    available = False
    try:
        if model_name == 'wd_tagger':
            model_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                'models_cache', 'wd_tagger', 'model.onnx'
            )
            available = os.path.exists(model_path)
            logger.info("WD Tagger: %s", "✅ 可用" if available else "⏭ 模型不存在")

        elif model_name == 'face':
            try:
                import insightface  # noqa
                available = True
            except ImportError:
                pass
            logger.info("InsightFace: %s", "✅ 可用" if available else "⏭ 未安装")

        elif model_name == 'clip':
            try:
                from services.image_search import get_search_engine
                engine = get_search_engine()
                available = engine._initialized and engine._model_type is not None
            except Exception:
                pass
            logger.info("CLIP 以图搜图: %s", "✅ 可用" if available else "⏭ 未初始化")

        elif model_name == 'ram':
            from services.ram_tagger import _CKPT
            available = os.path.exists(_CKPT)

    except Exception as e:
        logger.debug("模型检测异常 %s: %s", model_name, e)

    _model_available[model_name] = available
    return available


# ──────── 核心：统一处理函数 ────────

_MAX_ONDEMAND_MEMORY_BYTES = 128 * 1024 * 1024
_DISGUISE_HEADER_BYTES = 64
_GPU_QUEUE_MAXSIZE = 256
_clip_index_fallback_lock = threading.RLock()


def process_file_ondemand(
    file_id: int,
    absolute_path: str,
    relative_path: str,
    extension: str,
    file_type: str,
    *,
    record_thumbnail_signature: bool = False,
) -> dict:
    """
    读取原图一次，完成所有处理。

    返回: {
        'success': bool,
        'thumb_bytes': bytes, 'thumb_mime': str,
        'orig_width': int, 'orig_height': int,
        'colors_json': str,
        'is_disguised': int, 'disguise_reason': str,
    }
    """
    result = {
        'relative_path': relative_path,
        'success': False,
        'thumb_bytes': b'', 'thumb_mime': '',
        'orig_width': 0, 'orig_height': 0,
        'error_code': '', 'diagnostic': {}, 'metadata_error': '',
        'colors_json': '',
        'is_disguised': 0, 'disguise_reason': '',
    }

    # ━━━ 1. 有界读取原文件（视频和超大文件只读文件头，绝不整文件读入内存） ━━━
    file_bytes = None
    header_bytes = b''
    try:
        if file_type in ('image', 'gif'):
            file_size = os.path.getsize(absolute_path)
            if file_size <= _MAX_ONDEMAND_MEMORY_BYTES:
                with open(absolute_path, 'rb') as f:
                    file_bytes = f.read()
                header_bytes = file_bytes[:_DISGUISE_HEADER_BYTES]
            else:
                with open(absolute_path, 'rb') as f:
                    header_bytes = f.read(_DISGUISE_HEADER_BYTES)
        else:
            with open(absolute_path, 'rb') as f:
                header_bytes = f.read(_DISGUISE_HEADER_BYTES)
    except Exception as e:
        logger.warning("读取文件失败: %s -> %s", absolute_path, e)
        result['error_code'] = 'source_read_failed'
        return result

    # ━━━ 2. 伪装检测 ━━━
    is_disguised, disguise_reason = _detect_disguise(header_bytes, extension)
    result['is_disguised'] = 1 if is_disguised else 0
    result['disguise_reason'] = disguise_reason

    # ━━━ 3. 生成缩略图 ━━━
    from services.thumbnail import generate_thumbnail
    thumb_result = generate_thumbnail(
        absolute_path, relative_path, extension, file_type,
        src_data=file_bytes,
        require_dimensions=True,
    )

    result['success'] = thumb_result.get('success', False)
    result['orig_width'] = thumb_result.get('orig_width', 0)
    result['orig_height'] = thumb_result.get('orig_height', 0)
    result['error_code'] = thumb_result.get('error_code', '')
    result['diagnostic'] = thumb_result.get('diagnostic') or {}
    result['metadata_error'] = thumb_result.get('metadata_error', '')

    # The route closes the files.db transaction before recording the thumbnail
    # signature.  Keep an opt-in compatibility hook for non-route embedders,
    # but do not close the cross-database checkpoint here by default.
    if result['success'] and record_thumbnail_signature:
        try:
            from services.signatures import thumbnail_signature
            from services import signature_store
            signature_store.record_signature(file_id, "thumbnail", thumbnail_signature())
        except Exception as exc:
            from services.thumbnail_persistence import ThumbnailPersistenceError
            raise ThumbnailPersistenceError(
                "signature",
                f"file_id={file_id}: {exc}",
                cause=exc,
            ) from exc

    # ━━━ 4. 色调提取（按 color 输入源策略读取；先持久化 colors.db 再写签名） ━━━
    if file_type in ('image', 'gif') and result['success']:
        try:
            raw_img = _load_tagging_image(
                file_id,
                absolute_path,
                file_bytes,
                dimension="color",
                relative_path=relative_path,
            )
            try:
                img = ImageOps.exif_transpose(raw_img)
                try:
                    if img.mode != 'RGB':
                        rgb_img = img.convert('RGB')
                        try:
                            colors_json = _extract_colors_from_image(rgb_img)
                        finally:
                            rgb_img.close()
                    else:
                        colors_json = _extract_colors_from_image(img)
                finally:
                    if img is not raw_img:
                        img.close()
            finally:
                raw_img.close()

            result['colors_json'] = colors_json
            if colors_json:
                persisted = _persist_file_color(file_id, colors_json)
                if persisted:
                    from services.signatures import color_signature
                    from services import signature_store
                    signature_store.record_signature(file_id, "color", color_signature())
        except Exception as e:
            logger.debug("色调提取失败: %s", e)

    # ━━━ 5. 异步慢速任务（不持有原图大字节缓冲） ━━━
    _enqueue_async_tasks(file_id, absolute_path, file_type)

    return result


def _persist_file_color(file_id: int, colors_json: str) -> bool:
    """持久化色调到 colors.db，成功提交后返回 True。"""
    from models.database import get_colors_session, FileColor

    colors_session = get_colors_session()
    try:
        existing = colors_session.query(FileColor).filter_by(file_id=file_id).first()
        if existing:
            existing.dominant_colors = colors_json
        else:
            colors_session.add(FileColor(file_id=file_id, dominant_colors=colors_json))
        colors_session.commit()
        return True
    except Exception as e:
        colors_session.rollback()
        logger.debug("色调持久化失败 file_id=%d: %s", file_id, e)
        return False
    finally:
        colors_session.close()


# ──────── 同步快速任务 ────────

def _extract_colors_from_image(img: Image.Image, n_colors: int = 10) -> str:
    """从 PIL Image 提取主色调，返回 JSON 字符串"""
    try:
        _ensure_torch_loaded_before_numpy()
        import numpy as np
        from services.color_extract import _fast_weighted_rgb_kmeans

        thumb = img.copy()
        if thumb.mode != 'RGB':
            thumb = thumb.convert('RGB')
        thumb.thumbnail((150, 150))
        arr_u8 = np.asarray(thumb, dtype=np.uint8).reshape(-1, 3)
        centers, counts, total = _fast_weighted_rgb_kmeans(arr_u8, n_colors)
        if total <= 0 or len(counts) == 0:
            return ''

        colors = []
        for center, count in sorted(zip(centers, counts), key=lambda x: -float(x[1])):
            r = max(0, min(255, int(center[0])))
            g = max(0, min(255, int(center[1])))
            b = max(0, min(255, int(center[2])))
            hex_val = f'#{r:02X}{g:02X}{b:02X}'
            h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
            colors.append({
                'hex': hex_val,
                'h': round(h * 360),
                's': round(s * 100),
                'l': round(l * 100),
                'pct': round(float(count) / total * 100),
            })

        return json.dumps(colors, ensure_ascii=False)
    except Exception as e:
        logger.debug("KMeans 色彩提取失败: %s", e)
        return ''


def _detect_disguise(file_bytes: bytes, extension: str) -> tuple:
    """检测文件伪装"""
    MAGIC_MAP = {
        b'\xff\xd8\xff': {'.jpg', '.jpeg'},
        b'\x89PNG': {'.png'},
        b'GIF8': {'.gif'},
        b'BM': {'.bmp'},
        b'II\x2a\x00': {'.tif', '.tiff'},
        b'MM\x00\x2a': {'.tif', '.tiff'},
    }

    if len(file_bytes) < 4:
        return False, ''

    ext = extension.lower()
    if file_bytes[:4] == b'RIFF':
        if len(file_bytes) >= 12 and file_bytes[8:12] == b'WEBP':
            if ext != '.webp':
                return True, f"文件头是 .webp 但扩展名是 {ext}"
        return False, ''

    for magic, valid_exts in MAGIC_MAP.items():
        if file_bytes[:len(magic)] == magic:
            if ext not in valid_exts:
                return True, f"文件头是 {list(valid_exts)[0]} 但扩展名是 {ext}"
            return False, ''

    return False, ''


# ──────── 异步慢速任务（GPU 批量） ────────

_gpu_queue = deque(maxlen=_GPU_QUEUE_MAXSIZE)
_gpu_worker_running = False
_gpu_lock = threading.Lock()


def _enqueue_async_tasks(file_id: int, absolute_path: str,
                         file_type: str, file_bytes=None):
    global _gpu_worker_running
    if file_type not in ('image', 'gif'):
        return

    any_gpu = (
        _check_model_available('wd_tagger') or
        (_check_model_available('face') and file_type == 'image') or
        _check_model_available('clip') or
        (_check_model_available('ram') and file_type == 'image')
    )
    if not any_gpu:
        return

    with _gpu_lock:
        # 只存路径和元数据，不缓存大体积 file_bytes
        _gpu_queue.append((file_id, absolute_path, file_type, None))
        if not _gpu_worker_running:
            _gpu_worker_running = True
            threading.Thread(target=_gpu_worker, daemon=True).start()


def _ensure_gpu_worker():
    global _gpu_worker_running
    with _gpu_lock:
        if _gpu_worker_running:
            return
        _gpu_worker_running = True
        threading.Thread(target=_gpu_worker, daemon=True).start()


def _pop_gpu_batch(max_items: int = 32) -> list:
    batch = []
    while len(batch) < max_items and _gpu_queue:
        batch.append(_gpu_queue.popleft())
    return batch


def _gpu_worker():
    """GPU worker：按模型类型批量处理"""
    global _gpu_worker_running

    try:
        while True:
            with _gpu_lock:
                batch = _pop_gpu_batch()

            if not batch:
                time.sleep(0.05)
                with _gpu_lock:
                    batch = _pop_gpu_batch()
                    if not batch:
                        _gpu_worker_running = False
                        return

            logger.debug("GPU 批量处理: %d 个文件", len(batch))
            completed_tag_sources = set()
            normalized_batch = [
                (
                    item[0],
                    item[1],
                    item[2],
                    item[3] if len(item) > 3 else None,
                )
                for item in batch
            ]

            if _check_model_available('face'):
                for file_id, abs_path, file_type, file_bytes in normalized_batch:
                    if file_type == 'image':
                        try:
                            _run_face_detection(file_id, abs_path, file_bytes)
                        except Exception as e:
                            logger.debug("人脸识别失败 %d: %s", file_id, e)

            if _check_model_available('clip'):
                for file_id, abs_path, file_type, file_bytes in normalized_batch:
                    try:
                        _run_clip_encoding(file_id, abs_path, file_bytes)
                    except Exception as e:
                        logger.debug("CLIP 编码失败 %d: %s", file_id, e)

            if _check_model_available('wd_tagger'):
                for file_id, abs_path, file_type, file_bytes in normalized_batch:
                    try:
                        _run_wd_tagger(file_id, abs_path, file_bytes)
                        completed_tag_sources.add("wd")
                    except Exception as e:
                        logger.debug("WD Tagger 失败 %d: %s", file_id, e)

            if _check_model_available('ram'):
                for file_id, abs_path, file_type, file_bytes in normalized_batch:
                    if file_type == 'image':
                        try:
                            _run_ram_tagger(file_id, abs_path, file_bytes)
                            completed_tag_sources.add("ram")
                        except Exception as e:
                            logger.debug("RAM++ 失败 %d: %s", file_id, e)

            if completed_tag_sources:
                try:
                    from services import tag_directory_index

                    tag_directory_index.schedule_after_tag_task(
                        completed_tag_sources, wait=False
                    )
                except Exception:
                    logger.warning(
                        "按需打标完成后目录索引调度失败", exc_info=True
                    )

    finally:
        with _gpu_lock:
            _gpu_worker_running = False


def _upsert_file_tag(session, file_id, tag_id, score, source):
    """Insert a FileTag with confidence(×1000)+source, skipping if (file_id,tag_id,source) exists."""
    from models.database import FileTag
    existing = session.query(FileTag).filter_by(
        file_id=file_id, tag_id=tag_id, source=source
    ).first()
    if existing:
        return
    session.add(FileTag(
        file_id=file_id, tag_id=tag_id,
        confidence=int(round(score * 1000)), source=source,
    ))


_remote_tag_sqlite_tuned = False
_remote_tag_sqlite_tune_lock = threading.Lock()


def _configure_remote_tag_sqlite(session):
    """Give the long-running tag writer enough cache for the F-library indexes."""
    global _remote_tag_sqlite_tuned
    if _remote_tag_sqlite_tuned:
        return
    with _remote_tag_sqlite_tune_lock:
        if _remote_tag_sqlite_tuned:
            return
        from sqlalchemy import text
        from services.memory_guard import get_sqlite_memory_profile
        profile = get_sqlite_memory_profile()
        session.execute(text(f"PRAGMA cache_size={int(profile['ondemand_cache_kb'])}"))
        session.execute(text(f"PRAGMA mmap_size={int(profile['ondemand_mmap_bytes'])}"))
        _remote_tag_sqlite_tuned = True


def _persist_remote_tag_batch(dimension: str, items: list, timing_sink=None) -> list[int]:
    """Replace changed remote tags, then checkpoint every completed file."""
    if dimension not in {"tags_wd", "tags_ram"}:
        raise ValueError("remote tag persistence requires tags_wd or tags_ram")
    if not items:
        return []

    from sqlalchemy import bindparam, text
    from models.database import get_tag_session, FileTag, Tag
    from services.signatures import RAM_STORAGE_FLOOR, WD_STORAGE_FLOOR
    from services.tag_store import record_tag_store_change

    source = "wd" if dimension == "tags_wd" else "ram"
    skip_tags = set()
    floor = WD_STORAGE_FLOOR if source == "wd" else RAM_STORAGE_FLOOR
    if source == "wd":
        from services.wd_tagger import SKIP_TAGS
        skip_tags = SKIP_TAGS

    timings = {}
    timing_started = time.perf_counter()
    normalized = []
    all_names = set()
    for file_id, pairs in items:
        seen = set()
        kept = []
        for name, score in pairs:
            name = str(name)
            score = float(score)
            if not name or name in seen or name in skip_tags or score < floor:
                continue
            seen.add(name)
            kept.append((name, score))
            all_names.add(name)
        normalized.append((int(file_id), kept))
    timings["normalize_ms"] = (time.perf_counter() - timing_started) * 1000.0

    file_ids = [file_id for file_id, _pairs in normalized]
    session = get_tag_session(source)
    try:
        _configure_remote_tag_sqlite(session)
        timing_started = time.perf_counter()
        tags_by_name = {
            tag.name: tag for tag in session.query(Tag).filter(Tag.name.in_(all_names)).all()
        } if all_names else {}
        missing = [Tag(name=name) for name in sorted(all_names - set(tags_by_name))]
        if missing:
            session.add_all(missing)
            session.flush()
            tags_by_name.update((tag.name, tag) for tag in missing)
        timings["tag_lookup_ms"] = (time.perf_counter() - timing_started) * 1000.0

        expected_by_file = {}
        mappings_by_file = {}
        for file_id, pairs in normalized:
            mappings = [{
                "file_id": file_id,
                "tag_id": tags_by_name[name].id,
                "confidence": int(round(score * 1000)),
                "source": source,
            } for name, score in pairs]
            mappings_by_file[file_id] = mappings
            expected_by_file[file_id] = {
                (mapping["tag_id"], mapping["confidence"])
                for mapping in mappings
            }

        timing_started = time.perf_counter()
        existing_by_file = {file_id: set() for file_id in file_ids}
        existing_row_ids_by_file = {file_id: [] for file_id in file_ids}
        existing_statement = text(
            "SELECT id, file_id, tag_id, confidence "
            "FROM file_tags INDEXED BY ix_file_tags_file_id "
            "WHERE file_id IN :file_ids AND source = :source"
        ).bindparams(bindparam("file_ids", expanding=True))
        existing_rows = session.execute(
            existing_statement,
            {"file_ids": file_ids, "source": source},
        ).all()
        for row_id, file_id, tag_id, confidence in existing_rows:
            existing_by_file.setdefault(int(file_id), set()).add(
                (int(tag_id), int(confidence or 0))
            )
            existing_row_ids_by_file.setdefault(int(file_id), []).append(int(row_id))
        changed_file_ids = [
            file_id for file_id in file_ids
            if existing_by_file.get(file_id, set()) != expected_by_file[file_id]
        ]
        timings["existing_lookup_ms"] = (
            time.perf_counter() - timing_started
        ) * 1000.0

        rewrite_started = time.perf_counter()
        rewritten_mappings = [
            mapping
            for file_id in changed_file_ids
            for mapping in mappings_by_file[file_id]
        ]
        row_ids_to_delete = [
            row_id
            for file_id in changed_file_ids
            for row_id in existing_row_ids_by_file.get(file_id, [])
        ]
        timing_started = time.perf_counter()
        for offset in range(0, len(row_ids_to_delete), 500):
            session.query(FileTag).filter(
                FileTag.id.in_(row_ids_to_delete[offset:offset + 500])
            ).delete(synchronize_session=False)
        timings["delete_ms"] = (time.perf_counter() - timing_started) * 1000.0

        timing_started = time.perf_counter()
        if rewritten_mappings:
            session.bulk_insert_mappings(FileTag, rewritten_mappings)
        timings["insert_ms"] = (time.perf_counter() - timing_started) * 1000.0
        timings["rewrite_ms"] = (time.perf_counter() - rewrite_started) * 1000.0

        timing_started = time.perf_counter()
        if changed_file_ids:
            record_tag_store_change(
                session,
                source=source,
                kind="replace_files",
                file_ids=tuple(changed_file_ids),
            )
            session.commit()
        else:
            session.rollback()
        timings["commit_ms"] = (time.perf_counter() - timing_started) * 1000.0
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

    from services import signature_store, signatures
    signature = (
        signatures.tags_wd_signature()
        if dimension == "tags_wd"
        else signatures.tags_ram_signature()
    )
    timing_started = time.perf_counter()
    signature_store.record_signatures_batch(
        [(file_id, dimension, signature) for file_id in file_ids]
    )
    timings.update({
        "signature_ms": (time.perf_counter() - timing_started) * 1000.0,
        "unchanged_files": len(file_ids) - len(changed_file_ids),
        "rewritten_files": len(changed_file_ids),
        "mapping_rows": sum(len(value) for value in mappings_by_file.values()),
        "rewritten_rows": len(rewritten_mappings),
    })
    if timing_sink is not None:
        timing_sink(dict(timings))
    return file_ids


def _wd_filter(output, tag_names, tag_categories, skip_tags, floor):
    """Full-vocab WD filter: keep every non-meta English tag with score >= floor (no top-N cap)."""
    seen = set()
    kept = []
    for i, (name, cat) in enumerate(zip(tag_names, tag_categories)):
        if i >= len(output):
            break
        score = float(output[i])
        if cat == 9 or name in skip_tags:
            continue
        if score < floor:
            continue
        if name in seen:
            continue
        seen.add(name)
        kept.append({'tag_name': name, 'confidence': score})
    return kept


_REMOTE_TAG_PAIRS_UNSET = object()


def _remote_tag_pairs_batch(images, workload, timing_sink=None):
    """Send bounded in-memory thumbnails to the Worker and validate each tag result."""
    from services import gpu_remote_inference, remote_compute as _rc

    use_legacy = gpu_remote_inference.enabled()
    use_universal = (not use_legacy) and _rc.should_try_remote(workload)
    if not use_legacy and not use_universal:
        return None
    if not 1 <= len(images) <= 64:
        raise ValueError("remote tag batch must contain between 1 and 64 images")
    payloads = []
    for image in images:
        payload = io.BytesIO()
        image.convert("RGB").save(payload, format="JPEG", quality=90)
        payloads.append(payload.getvalue())
    if use_legacy:
        if timing_sink is None:
            results = gpu_remote_inference.infer_batch(payloads, [workload])
        else:
            results = gpu_remote_inference.infer_batch(
                payloads, [workload], timing_sink=timing_sink
            )
    else:
        try:
            results = _rc.remote_infer_ai(payloads, [workload])
        except _rc.RemoteComputeUnavailable:
            if _rc.is_remote_only(workload):
                raise
            logger.warning("远程 %s 单图推理节点不可用，降级本地推理", workload)
            return None
    pairs_by_image = []
    for result in results:
        slot = result.get(workload) or {}
        if slot.get("error_code"):
            raise RuntimeError(f"remote {workload} worker decode failed: {slot['error_code']}")
        values = slot.get("tags", [])
        pairs = []
        for value in values:
            name, score = str(value.get("name", "")), float(value.get("score", -1))
            if not name or not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise RuntimeError("GPU worker returned invalid tag data")
            pairs.append((name, score))
        pairs_by_image.append(pairs)
    if len(pairs_by_image) != len(images):
        raise RuntimeError("GPU worker returned an incomplete tag batch")
    return pairs_by_image


def _remote_tag_pairs(image, workload):
    """Single-image compatibility wrapper for the bounded Worker batch API."""
    if image is None:
        return None
    pairs_by_image = _remote_tag_pairs_batch([image], workload)
    return None if pairs_by_image is None else pairs_by_image[0]


def _load_tagging_image(file_id: int, absolute_path: str, file_bytes=None,
                        dimension: str = "tags_wd", relative_path: str = None,
                        return_source: bool = False, *, input_source: str | None = None):
    """Open a tagger input with the existing thumbnail/original fallback order.

    An explicit source overrides the settings lookup. Original mode first tries
    the original; otherwise try the stored thumbnail, then in-memory bytes or
    the original on disk. With return_source, also return the audit bucket.
    """
    def loaded(image, source):
        return (image, source) if return_source else image

    try:
        import pillow_avif  # noqa: F401  register AVIF decoder for PIL
    except Exception:
        pass
    try:
        if input_source is None:
            import services.processing_settings as ps
            input_source = ps.get_dimension_input_source(dimension)
        if input_source == "original":
            if file_bytes:
                return loaded(Image.open(io.BytesIO(file_bytes)), 'original_fallbacks')
            with open(absolute_path, 'rb') as fh:
                return loaded(Image.open(io.BytesIO(fh.read())), 'original_fallbacks')
    except Exception:
        pass
    # 1) stored current thumbnail, keyed by relative_path (see thumbnail.py / gallery.py)
    try:
        from services.thumb_store import get_thumb_store, make_thumbnail_key
        if not relative_path:
            from models.database import get_session, File
            session = get_session()
            try:
                rec = session.query(File.relative_path).filter(File.id == file_id).first()
                relative_path = rec.relative_path if rec else None
            finally:
                session.close()
        if relative_path:
            data, _mime = get_thumb_store().load(make_thumbnail_key(relative_path))
            if data:
                return loaded(Image.open(io.BytesIO(data)), 'thumbnail_hits')
    except Exception as e:
        logger.debug("缩略图读取失败 file_id=%s，回退原图: %s", file_id, e)
    # 2) in-memory original bytes (on-demand path already read them once)
    if file_bytes:
        return loaded(Image.open(io.BytesIO(file_bytes)), 'original_fallbacks')
    # 3) last resort: read the original from disk (batch path passes no bytes)
    with open(absolute_path, 'rb') as fh:
        return loaded(Image.open(io.BytesIO(fh.read())), 'original_fallbacks')


class _PreparedLocalTagInput:
    """One detached image owned by the convergence coordinator."""

    __slots__ = ("_file_id", "_dimension", "_image")

    def __init__(self, file_id: int, dimension: str, image: Image.Image):
        self._file_id = file_id
        self._dimension = dimension
        self._image = image

    def _for_runner(self, file_id: int, dimension: str) -> Image.Image:
        if (file_id, dimension) != (self._file_id, self._dimension):
            raise ValueError("prepared input does not match the file or tag dimension")
        if self._image is None:
            raise ValueError("prepared tag input is closed")
        return self._image

    def close(self) -> None:
        image, self._image = self._image, None
        if image is not None:
            image.close()


def _prepare_wd_rgb(img: Image.Image) -> Image.Image:
    """Pad the RGBA image with white and resize exactly as the local WD model expects."""
    max_dim = max(img.size)
    canvas = Image.new('RGBA', (max_dim, max_dim), (255, 255, 255, 255))
    canvas.paste(img, ((max_dim - img.width) // 2, (max_dim - img.height) // 2))
    return canvas.convert('RGB').resize((448, 448), Image.LANCZOS)


def _prepare_local_tag_input(file_id: int, absolute_path: str, file_bytes=None,
                             dimension: str = "tags_wd", relative_path: str = None,
                             *, input_source: str | None = None) -> _PreparedLocalTagInput:
    """Read/decode one local tag input without loading models or persisting tags.

    Pass the coordinator's effective input_source across worker threads (runtime
    settings are context-local). The caller owns the result and must close it,
    whether consumed by a serial runner or discarded during cancellation.
    """
    if dimension not in ("tags_wd", "tags_ram"):
        raise ValueError(f"unsupported local tag dimension: {dimension}")
    image = _load_tagging_image(
        file_id, absolute_path, file_bytes, dimension, relative_path,
        input_source=input_source,
    )
    try:
        # A RAM copy detaches the decoded first frame without changing the mode.
        # WD's NumPy conversion stays on the runner for Windows DLL import order.
        prepared = image.convert('RGBA') if dimension == "tags_wd" else image.copy()
    finally:
        image.close()
    if dimension == "tags_wd":
        try:
            return _PreparedLocalTagInput(file_id, dimension, _prepare_wd_rgb(prepared))
        finally:
            prepared.close()
    return _PreparedLocalTagInput(file_id, dimension, prepared)


def _run_wd_tagger(file_id: int, absolute_path: str, file_bytes=None, overwrite: bool = False,
                   remote_pairs=_REMOTE_TAG_PAIRS_UNSET, *,
                   prepared_input: _PreparedLocalTagInput | None = None):
    """WD Tagger 自动标签 → tags.db（输入=640 缩略图，见 _load_tagging_image）。

    overwrite=False（默认）：已打 wd 标签则跳过（原有按需/批量行为不变）。
    overwrite=True（1d 收敛重做 STALE）：即使已打标也重打——先删除【本文件】旧的 wd 标签
        （仅此 file_id，绝非批量清空整库），再按当前模型/参数重新生成并写入新签名，
        使 STALE 标签得以清除。"""
    try:
        from models.database import get_tag_session, Tag, FileTag
        from services.signatures import WD_STORAGE_FLOOR
        from services.tag_store import record_tag_store_change
        session = get_tag_session('wd')
        try:
            already = session.query(FileTag).filter_by(file_id=file_id, source='wd').count() > 0
        finally:
            session.close()
        if already and not overwrite:
            return

        from services.wd_tagger import SKIP_TAGS
        if prepared_input is not None:
            if remote_pairs is not _REMOTE_TAG_PAIRS_UNSET:
                raise ValueError("prepared local input cannot be combined with remote pairs")
            img_rgb = prepared_input._for_runner(file_id, "tags_wd")
            remote_pairs = None
        elif remote_pairs is _REMOTE_TAG_PAIRS_UNSET or remote_pairs is None:
            img = _load_tagging_image(file_id, absolute_path, file_bytes, "tags_wd").convert('RGBA')
            if remote_pairs is _REMOTE_TAG_PAIRS_UNSET:
                remote_pairs = _remote_tag_pairs(img, "wd")
        if remote_pairs is None:
            from services.wd_tagger import get_tagger
            tagger = get_tagger()
            _ensure_torch_loaded_before_numpy()
            tagger.ensure_loaded()
            if prepared_input is None:
                img_rgb = _prepare_wd_rgb(img)
            import numpy as np
            arr = np.array(img_rgb, dtype=np.float32)[:, :, ::-1]
            output = tagger.model.run(None, {tagger.model.get_inputs()[0].name: np.expand_dims(arr, 0)})[0][0]
            deduped = _wd_filter(
                output,
                tagger.tag_names,
                tagger.tag_categories,
                SKIP_TAGS,
                WD_STORAGE_FLOOR,
            )
        else:
            deduped = [
                {"tag_name": name, "confidence": score}
                for name, score in remote_pairs
                if name not in SKIP_TAGS and float(score) >= WD_STORAGE_FLOOR
            ]

        # 写入单事务：overwrite 重做时在【同一 session】先删本文件旧 wd 标签再写新标签，原子替换。
        # 推理在前——若上面推理抛错则旧标签未删、签名不更新（保持 STALE，下次重跑自愈），
        # 不会出现"已删旧标签却没写新标签"的空窗（审查 MED 修复）。
        session = get_tag_session('wd')
        try:
            if overwrite and already:
                session.query(FileTag).filter_by(file_id=file_id, source='wd').delete()
            for t in deduped:
                tag_name = t['tag_name']
                tag = session.query(Tag).filter_by(name=tag_name).first()
                if not tag:
                    tag = Tag(name=tag_name)
                    session.add(tag)
                    session.flush()
                _upsert_file_tag(session, file_id, tag.id, t['confidence'], 'wd')
            if deduped or (overwrite and already):
                record_tag_store_change(
                    session,
                    source="wd",
                    kind="replace_files",
                    file_ids=(int(file_id),),
                )
            session.commit()
            if deduped:
                logger.debug("WD Tagger: file_id=%d, %d 标签", file_id, len(deduped))
        finally:
            session.close()

        # 1b: record the generation signature (processed with current model/params),
        # even when 0 tags passed the floor (the file WAS processed).
        from services.signatures import tags_wd_signature
        from services import signature_store
        signature_store.record_signature(file_id, "tags_wd", tags_wd_signature())

    except Exception as e:
        logger.warning("WD Tagger failed file_id=%d: %s", file_id, e)
        raise


def _run_ram_tagger(file_id: int, absolute_path: str, file_bytes=None, overwrite: bool = False,
                    remote_pairs=_REMOTE_TAG_PAIRS_UNSET, *,
                    prepared_input: _PreparedLocalTagInput | None = None):
    """RAM++ general tags → tags.db (source='ram')（输入=640 缩略图，见 _load_tagging_image）.

    overwrite=False（默认）：已打 ram 标签则跳过（原有行为不变）。
    overwrite=True（1d 收敛重做 STALE）：先删【本文件】旧 ram 标签（仅此 file_id）再重打 + 写签名。"""
    try:
        from models.database import get_tag_session, Tag, FileTag
        from services.signatures import RAM_STORAGE_FLOOR
        from services.tag_store import record_tag_store_change
        session = get_tag_session('ram')
        try:
            already = session.query(FileTag).filter_by(file_id=file_id, source='ram').count() > 0
        finally:
            session.close()
        if already and not overwrite:
            return
        if prepared_input is not None:
            if remote_pairs is not _REMOTE_TAG_PAIRS_UNSET:
                raise ValueError("prepared local input cannot be combined with remote pairs")
            img = prepared_input._for_runner(file_id, "tags_ram")
            remote_pairs = None
        elif remote_pairs is _REMOTE_TAG_PAIRS_UNSET or remote_pairs is None:
            img = _load_tagging_image(file_id, absolute_path, file_bytes, "tags_ram")
            if remote_pairs is _REMOTE_TAG_PAIRS_UNSET:
                remote_pairs = _remote_tag_pairs(img, "ram")
        pairs = remote_pairs
        if pairs is None:
            from services.ram_tagger import get_ram_tagger
            pairs = get_ram_tagger().tag_with_scores(img, floor=RAM_STORAGE_FLOOR)
        pairs = [
            (name, float(score))
            for name, score in pairs
            if float(score) >= RAM_STORAGE_FLOOR
        ]
        # 写入单事务：overwrite 重做时同一 session 先删后写，原子替换（审查 MED 修复）。
        session = get_tag_session('ram')
        try:
            if overwrite and already:
                session.query(FileTag).filter_by(file_id=file_id, source='ram').delete()
            for name, score in pairs:
                tag = session.query(Tag).filter_by(name=name).first()
                if not tag:
                    tag = Tag(name=name); session.add(tag); session.flush()
                _upsert_file_tag(session, file_id, tag.id, score, 'ram')
            if pairs or (overwrite and already):
                record_tag_store_change(
                    session,
                    source="ram",
                    kind="replace_files",
                    file_ids=(int(file_id),),
                )
            session.commit()
            if pairs:
                logger.debug("RAM++: file_id=%d, %d 标签", file_id, len(pairs))
        finally:
            session.close()
        # 1b: record the generation signature (processed with current model/params).
        from services.signatures import tags_ram_signature
        from services import signature_store
        signature_store.record_signature(file_id, "tags_ram", tags_ram_signature())
    except Exception as e:
        logger.debug("RAM++ 失败 file_id=%d: %s", file_id, e)
        raise


def _run_face_detection(file_id: int, absolute_path: str, file_bytes: bytes = None):
    """人脸识别 → faces.db（裁剪图存 BLOB）"""
    try:
        from services.face_recognition import get_face_service, prepare_face_image
        from services.signatures import face_signature
        from services import signature_store
        import config

        service = get_face_service()
        service.ensure_loaded()

        _ensure_torch_loaded_before_numpy()
        import numpy as np

        source = file_bytes if file_bytes else absolute_path
        img = prepare_face_image(source)
        if img is None:
            return

        faces = service._app.get(img) or []

        from models.database import get_faces_session, Face, FaceScan
        from datetime import datetime

        signature = face_signature()
        session = get_faces_session()
        try:
            count = 0
            for face in faces:
                bbox = face.bbox.astype(int).tolist()
                existing = session.query(Face.id).filter_by(
                    file_id=file_id,
                    bbox_x1=bbox[0], bbox_y1=bbox[1],
                    bbox_x2=bbox[2], bbox_y2=bbox[3],
                ).first()
                if existing:
                    continue

                # 裁剪人脸 → BLOB
                face_blob = _crop_face_to_blob(img, bbox, config.FACE_CROP_SIZE)

                face_record = Face(
                    file_id=file_id,
                    bbox_x1=bbox[0], bbox_y1=bbox[1],
                    bbox_x2=bbox[2], bbox_y2=bbox[3],
                    det_score=float(face.det_score),
                    embedding=face.normed_embedding.astype(np.float32).tobytes(),
                    face_image=face_blob,
                    face_image_mime='image/jpeg',
                    age=int(face.age) if face.age is not None else 0,
                    gender='M' if face.gender == 1 else 'F' if face.gender is not None else '',
                    created_time=datetime.now(),
                )
                session.add(face_record)
                count += 1

            session.flush()
            total_faces = session.query(Face.id).filter(Face.file_id == file_id).count()
            scan = session.get(FaceScan, file_id)
            if scan is None:
                session.add(FaceScan(
                    file_id=file_id,
                    signature=signature,
                    face_count=total_faces,
                    updated_at=time.time(),
                ))
            else:
                scan.signature = signature
                scan.face_count = total_faces
                scan.updated_at = time.time()

            session.commit()
            if count > 0:
                logger.debug("人脸识别: file_id=%d, %d 张脸", file_id, count)
                # 自动匹配已有人物
                _match_new_faces_to_persons(session, file_id)
        finally:
            session.close()

        signature_store.record_signature(file_id, "face", signature)

    except Exception as e:
        logger.debug("人脸识别失败 file_id=%d: %s", file_id, e)


def _match_new_faces_to_persons(session, file_id: int):
    """将新检测到的人脸匹配到已有人物，匹配不上则创建新人物"""
    try:
        import config
        _ensure_torch_loaded_before_numpy()
        import numpy as np
        from models.database import Face, Person
        from datetime import datetime

        # 取该文件中未分组的人脸
        unassigned = session.query(Face).filter(
            Face.file_id == file_id,
            Face.person_id.is_(None),
            Face.embedding.isnot(None),
        ).all()

        if not unassigned:
            return

        # 单次列查询聚合已有人物 embedding，避免 N+1 查询与加载裁剪图 BLOB
        emb_rows = session.query(Face.person_id, Face.embedding).filter(
            Face.person_id.isnot(None),
            Face.embedding.isnot(None),
        ).all()
        grouped_embs = {}
        for pid, emb_blob in emb_rows:
            grouped_embs.setdefault(pid, []).append(
                np.frombuffer(emb_blob, dtype=np.float32)
            )
        person_centroids = {}
        for pid, embs in grouped_embs.items():
            centroid = np.mean(embs, axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
            person_centroids[pid] = centroid

        affected_person_ids = set()
        now = datetime.now()
        with session.no_autoflush:
            existing_person_count = session.query(Person.id).count()
            for face in unassigned:
                emb = np.frombuffer(face.embedding, dtype=np.float32)
                best_pid = None
                best_sim = -1.0

                for pid, centroid in person_centroids.items():
                    sim = float(np.dot(emb, centroid))
                    if sim > best_sim:
                        best_sim = sim
                        best_pid = pid

                if best_pid is not None and best_sim >= config.FACE_MATCH_THRESH:
                    face.person_id = best_pid
                    affected_person_ids.add(best_pid)
                else:
                    existing_person_count += 1
                    person = Person(
                        name=f"人物 {existing_person_count}",
                        face_count=1,
                        cover_face_id=face.id,
                        created_time=now,
                        updated_time=now,
                    )
                    session.add(person)
                    session.flush()
                    face.person_id = person.id
                    affected_person_ids.add(person.id)
                    person_centroids[person.id] = emb.copy()

        session.flush()
        for pid in affected_person_ids:
            person = session.get(Person, pid)
            if person is None:
                continue
            person.face_count = session.query(Face.id).filter(
                Face.person_id == pid
            ).count()
            if person.cover_face_id is None:
                first_face = session.query(Face.id).filter(
                    Face.person_id == pid
                ).order_by(Face.det_score.desc(), Face.id.asc()).first()
                if first_face:
                    person.cover_face_id = first_face[0]
            person.updated_time = now

        session.commit()

    except Exception as e:
        logger.debug("人脸匹配失败 file_id=%d: %s", file_id, e)
        try:
            session.rollback()
        except Exception:
            pass


def _crop_face_to_blob(img, bbox: list, crop_size: int) -> bytes:
    """从内存中的 cv2 图片裁剪人脸，返回 JPEG bytes"""
    try:
        from services.face_remote_inference import consume_crop
        remote_crop = consume_crop(img, bbox)
        if remote_crop is not None:
            return remote_crop
    except ImportError:
        pass
    import cv2

    try:
        h_img, w_img = img.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_w = int((x2 - x1) * 0.3)
        pad_h = int((y2 - y1) * 0.3)
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w_img, x2 + pad_w)
        y2 = min(h_img, y2 + pad_h)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return b''

        crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes()
    except Exception:
        return b''


def _run_clip_encoding(file_id: int, absolute_path: str, file_bytes: bytes = None):
    """CLIP 特征提取（无数据库改动）"""
    try:
        from services.image_search import get_search_engine

        engine = get_search_engine()
        if not engine._initialized or engine._model_type is None:
            return

        index_lock = getattr(engine, '_index_lock', _clip_index_fallback_lock)
        with index_lock:
            is_id_mapped = bool(getattr(engine, '_index_returns_file_ids', False))
            if not is_id_mapped and absolute_path in engine.file_mapping:
                return

        if file_bytes:
            img_ctx = Image.open(io.BytesIO(file_bytes))
        else:
            img_ctx = Image.open(absolute_path)

        with img_ctx as raw_img:
            img = raw_img.convert('RGB')
            try:
                if engine._model_type == 'clip':
                    import torch
                    import numpy as np
                    tensor = engine._clip_preprocess(img).unsqueeze(0).to(engine._device)
                    with torch.no_grad():
                        features = engine._clip_model.encode_image(tensor)
                        features = features / features.norm(dim=-1, keepdim=True)
                    vec = features.cpu().numpy().flatten().astype(np.float32)

                elif engine._model_type == 'torch':
                    import torch
                    import numpy as np
                    tensor = engine._transform(img).unsqueeze(0).to(engine._device)
                    with torch.no_grad():
                        features = engine._torch_model(tensor)
                    vec = features.cpu().numpy().flatten().astype(np.float32)

                else:
                    return
            finally:
                img.close()

        if vec is None:
            return

        import faiss
        import numpy as np
        vec_2d = vec.reshape(1, -1).astype('float32')
        faiss.normalize_L2(vec_2d)

        with index_lock:
            if engine.index is None:
                engine.index = engine._build_faiss_index(vec_2d)
                if not getattr(engine, '_index_returns_file_ids', False):
                    if absolute_path not in engine.file_mapping:
                        engine.file_mapping.append(absolute_path)
            else:
                index_dim = getattr(engine.index, 'd', vec_2d.shape[1])
                if index_dim != vec_2d.shape[1]:
                    logger.debug(
                        "CLIP 编码跳过维度不匹配 file_id=%d: index_d=%s vec_d=%s",
                        file_id, index_dim, vec_2d.shape[1],
                    )
                    return

                id_map_types = tuple(
                    t for t in (
                        getattr(faiss, 'IndexIDMap', None),
                        getattr(faiss, 'IndexIDMap2', None),
                    )
                    if isinstance(t, type)
                )
                is_id_map = bool(
                    getattr(engine, '_index_returns_file_ids', False)
                    or (id_map_types and isinstance(engine.index, id_map_types))
                )
                if is_id_map:
                    if hasattr(engine.index, 'add_with_ids'):
                        try:
                            ids = np.array([int(file_id)], dtype=np.int64)
                            engine.index.add_with_ids(vec_2d, ids)
                        except Exception as add_exc:
                            logger.debug(
                                "CLIP IDMap 增量写入跳过 file_id=%d: %s",
                                file_id, add_exc,
                            )
                            return
                    else:
                        logger.debug(
                            "CLIP 索引不支持增量 add_with_ids，跳过 file_id=%d",
                            file_id,
                        )
                        return
                else:
                    if absolute_path in engine.file_mapping:
                        return
                    engine.index.add(vec_2d)
                    engine.file_mapping.append(absolute_path)

            total_indexed = getattr(engine.index, 'ntotal', len(engine.file_mapping))
            logger.debug("CLIP 编码: file_id=%d, 索引总数=%d", file_id, total_indexed)

    except Exception as e:
        logger.debug("CLIP 编码失败 file_id=%d: %s", file_id, e)


# ──────── 队列状态 ────────

def get_queue_status() -> dict:
    with _gpu_lock:
        pending = len(_gpu_queue)
        running = _gpu_worker_running
    return {
        'gpu_pending': pending,
        'gpu_worker_running': running,
        'llm_mode': 'explicit_only',
        'models': {k: v for k, v in _model_available.items()},
    }
