"""
人脸识别服务（InsightFace）

功能：
  - 检测人脸（bbox + embedding）
  - 裁剪人脸 → BLOB
  - DBSCAN 聚类 / 增量匹配
  - 人物合并/搜索/统计
"""
import os
import logging
import time
from typing import Optional
from datetime import datetime

import config
from services import face_progress

logger = logging.getLogger(__name__)
np = None


def _ensure_torch_loaded():
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        import torch
        return torch
    except ImportError:
        return None


def _ensure_numpy():
    global np
    if np is None:
        _ensure_torch_loaded()
        import numpy as _np
        np = _np
    return np


def _validate_face_image(image_bgr):
    shape = getattr(image_bgr, "shape", ())
    if len(shape) != 3 or shape[0] <= 0 or shape[1] <= 0 or shape[2] != 3:
        raise ValueError("face input must be a non-empty decoded BGR image")
    return image_bgr


class FaceImageDecodeError(ValueError):
    """OpenCV and Pillow both rejected the source; retrying cannot change that.

    Carries the fields the convergence failure store needs so a proven
    unreadable source is recorded once as a terminal failure instead of being
    retried on every run.
    """

    def __init__(self, message, *, source_head=b'', exception_type='face_source_decode_failed'):
        super().__init__(message)
        self.error_code = 'face_source_decode_failed'
        self.stage = 'face_decode'
        self.exception_type = exception_type
        self.source_head = bytes(source_head or b'')[:64]


def _decode_face_bytes_with_pillow(source_bytes):
    """Decode formats OpenCV cannot read (GIF first frame, AVIF/HEIF with a plugin).

    Reached only after cv2.imdecode returned None, so healthy files keep the
    existing fast path and never pay for this conversion.
    """
    import io
    from PIL import Image
    from services.pillow_runtime import pillow_truncated_images

    with pillow_truncated_images(False):
        with Image.open(io.BytesIO(source_bytes)) as value:
            rgb = _ensure_numpy().asarray(value.convert('RGB'))
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError('pillow did not produce an RGB image')
    return _ensure_numpy().ascontiguousarray(rgb[:, :, ::-1])


def _decode_face_bytes(encoded):
    """OpenCV first (legacy contract), then Pillow for unsupported formats."""
    import cv2

    data = bytes(encoded or b'')
    if not data:
        # An empty source is a deterministic terminal condition: nothing will
        # ever decode it, so it must not be reported as a retryable failure.
        raise FaceImageDecodeError('cannot decode an empty face image buffer',
                                   source_head=b'', exception_type='empty_source')
    image_bgr = cv2.imdecode(_ensure_numpy().frombuffer(data, dtype=_ensure_numpy().uint8),
                             cv2.IMREAD_COLOR)
    if image_bgr is not None:
        return _validate_face_image(image_bgr)
    try:
        return _validate_face_image(_decode_face_bytes_with_pillow(data))
    except Exception as exc:
        raise FaceImageDecodeError(
            'face input must be a non-empty decoded BGR image',
            source_head=data, exception_type=type(exc).__name__,
        ) from exc


def prepare_face_image(source):
    """Read/decode one path or encoded byte buffer into OpenCV's original BGR image.

    This is model-free and has no environment/thread-pool configuration side effects.
    Callers own the bounded prefetch window and must load their single model before
    launching decode threads to preserve the existing native-library import order.
    No resizing, RGB conversion, or extra EXIF transformation is applied.
    OpenCV is always tried first; Pillow only decodes formats OpenCV rejects
    (GIF/AVIF/HEIF sources misnamed as .jpg/.png), so normal files are unaffected.
    Undecodable sources raise FaceImageDecodeError so coordinators can record one
    terminal failure instead of persisting a false zero-face scan or retrying it
    forever.
    """
    import cv2

    if isinstance(source, (str, os.PathLike)):
        # Keep the legacy imread defaults (including OpenCV's orientation handling).
        image_bgr = cv2.imread(os.fspath(source))
        if image_bgr is not None:
            return _validate_face_image(image_bgr)
        # Some Windows OpenCV builds cannot open Unicode paths with imread.
        # Reading once also lets Pillow handle GIF/AVIF/HEIF sources.
        try:
            with open(source, 'rb') as handle:
                data = handle.read()
        except OSError as exc:
            raise ValueError('face input must be a non-empty decoded BGR image') from exc
        return _decode_face_bytes(data)
    if isinstance(source, (bytes, bytearray, memoryview)):
        return _decode_face_bytes(source)
    raise TypeError("face image source must be a path or encoded bytes")


class FaceRecognitionService:
    def __init__(self, device: str | None = None, cpu_threads: int | None = None):
        self._app = None
        self._loaded = False
        self.device = (str(device).strip().lower() if device else None)
        self.cpu_threads = int(cpu_threads) if cpu_threads and int(cpu_threads) > 0 else None

    def ensure_loaded(self):
        if self._loaded:
            return
        try:
            # Windows 长路径保护：预注册 torch DLL 目录，避免 WinError 206
            _ensure_torch_loaded()
            _ensure_numpy()
            if os.name == 'nt':
                self._fix_windows_dll_paths()
            import insightface
            import onnxruntime as ort

            # kSameAsRequested: 按需精确分配，禁用 power-of-two 翻倍预分配
            available = ort.get_available_providers()
            requested = (self.device or "auto").strip().lower()
            providers = []
            ctx_id = 0
            if requested == "cpu":
                providers = ['CPUExecutionProvider']
                ctx_id = -1
            else:
                gpu_id = 0
                if requested.startswith("cuda:"):
                    try:
                        gpu_id = max(0, int(requested.split(":", 1)[1]))
                    except (TypeError, ValueError):
                        gpu_id = 0
                if 'CUDAExecutionProvider' in available:
                    providers.append(('CUDAExecutionProvider', {
                        'device_id': gpu_id,
                        'arena_extend_strategy': 'kSameAsRequested',
                    }))
                    ctx_id = gpu_id
                else:
                    ctx_id = -1
                providers.append('CPUExecutionProvider')

            sess_opts = None
            if ctx_id >= 0:
                try:
                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = 2
                    sess_opts.inter_op_num_threads = 1
                    if hasattr(sess_opts, "add_session_config_entry"):
                        sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                        sess_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
                except Exception:
                    sess_opts = None
            elif self.cpu_threads:
                try:
                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = max(1, min(128, int(self.cpu_threads)))
                except Exception:
                    sess_opts = None

            from services.memory_guard import InsufficientMemoryError, check_memory_for_allocation
            check_memory_for_allocation("face_model", 1_000_000_000)

            fa_kwargs = {
                "name": config.FACE_MODEL_NAME,
                "root": os.fsdecode(config.FACE_CACHE_DIR),
                "providers": providers,
            }
            if sess_opts is not None:
                fa_kwargs["sess_options"] = sess_opts
            try:
                self._app = insightface.app.FaceAnalysis(**fa_kwargs)
            except TypeError:
                fa_kwargs.pop("sess_options", None)
                self._app = insightface.app.FaceAnalysis(**fa_kwargs)
            self._app.prepare(
                ctx_id=ctx_id,
                det_size=tuple(config.FACE_DET_SIZE),
                det_thresh=float(config.FACE_DET_THRESH),
            )
            self._loaded = True
            logger.info("InsightFace 模型已加载 (device=%s, ctx_id=%s)", requested, ctx_id)
        except InsufficientMemoryError:
            raise
        except Exception as e:
            logger.error("InsightFace 加载失败: %s", e)
            raise

    @staticmethod
    def _fix_windows_dll_paths():
        """修复 Windows 下 PATH 过长导致 [WinError 206] 的问题。
        
        PyTorch 等库会向 PATH 添加 DLL 目录，当 PATH 总长度超过 Windows
        限制时，后续的 os.listdir / DLL 加载会失败。
        此方法：1) 去重 PATH 条目  2) 通过 os.add_dll_directory 注册 torch 路径
        """
        try:
            # 去重 + 清理空条目，缩短 PATH
            path_entries = os.environ.get('PATH', '').split(';')
            seen = set()
            clean = []
            for p in path_entries:
                p_stripped = p.strip()
                if p_stripped and p_stripped.lower() not in seen:
                    seen.add(p_stripped.lower())
                    clean.append(p_stripped)
            os.environ['PATH'] = ';'.join(clean)

            # 确保 torch DLL 目录已通过 add_dll_directory 注册
            try:
                import torch
                torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
                if os.path.isdir(torch_lib) and hasattr(os, 'add_dll_directory'):
                    os.add_dll_directory(torch_lib)
            except ImportError:
                pass

            logger.debug("PATH 已清理: %d → %d 条目", len(path_entries), len(clean))
        except Exception as e:
            logger.debug("DLL 路径修复跳过: %s", e)

    def detect_faces(self, image_path: str) -> list:
        """检测单张图片中的所有人脸；保留旧入口的失败返回空列表语义。"""
        self.ensure_loaded()
        try:
            return self.detect_faces_from_array(prepare_face_image(image_path))
        except Exception as e:
            logger.warning("人脸检测失败 %s: %s", image_path, e)
            return []

    def detect_faces_from_array(self, image_bgr) -> list:
        """Detect on an already decoded BGR array; no reads, copies, or color conversion.

        Inference remains the caller's single-model operation, not prefetch work.
        Unlike the legacy path wrapper, failures propagate for checkpoint safety.
        """
        _validate_face_image(image_bgr)
        h, w = image_bgr.shape[:2]
        min_det = min(tuple(config.FACE_DET_SIZE)) if getattr(config, 'FACE_DET_SIZE', None) else 640
        if int(min(h, w) * min_det / max(1, max(h, w))) < 1:
            # Degenerate 1-pixel scanline strips (e.g. 4032x1) scale to 0px height in SCRFD
            # cv2.resize and physically cannot contain a detectable face.
            return []
        self.ensure_loaded()
        faces = self._app.get(image_bgr)
        results = []
        for face in faces:
            bbox = face.bbox.astype(int).tolist()
            results.append({
                'bbox': bbox,
                'det_score': float(face.det_score),
                'embedding': face.normed_embedding,
                'age': int(face.age) if face.age is not None else 0,
                'gender': 'M' if face.gender == 1 else 'F' if face.gender is not None else '',
            })
        return results

    def crop_face_to_blob(self, image_path: str, bbox: list) -> bytes:
        """从原图裁剪人脸，返回 JPEG bytes（BLOB 存储）；保留旧接口。"""
        try:
            return self.crop_face_array_to_blob(prepare_face_image(image_path), bbox)
        except Exception as e:
            logger.warning("人脸裁剪失败: %s", e)
            return b''

    def crop_face_array_to_blob(self, image_bgr, bbox: list) -> bytes:
        """Crop the shared decoded BGR image without reopening or decoding its source.

        Retain the path API's 30% padding, configured size, INTER_AREA, JPEG quality
        90, and empty-bytes-on-failure contract. The source array is never modified.
        """
        try:
            import cv2

            _validate_face_image(image_bgr)
            h, w = image_bgr.shape[:2]
            x1, y1, x2, y2 = bbox

            pad_w = int((x2 - x1) * 0.3)
            pad_h = int((y2 - y1) * 0.3)
            x1 = max(0, x1 - pad_w)
            y1 = max(0, y1 - pad_h)
            x2 = min(w, x2 + pad_w)
            y2 = min(h, y2 + pad_h)

            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                return b''

            size = config.FACE_CROP_SIZE
            crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

            ok, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return buf.tobytes() if ok else b''
        except Exception as e:
            logger.warning("人脸裁剪失败: %s", e)
            return b''

    # ──────── 数据库操作 ────────

    def scan_single_file(self, file_id: int) -> int:
        """扫描单张图片的人脸 → faces.db"""
        import base64
        from models.database import get_session, File
        from models.database import get_faces_session, Face, FaceScan
        from services import remote_compute as _rc, signature_store
        from services.security import source_relative_path
        from services.signatures import face_signature

        # 查文件信息（files.db）
        session = get_session()
        try:
            file_obj = session.query(File).filter_by(id=file_id).first()
            if not file_obj:
                return 0
            if file_obj.file_type == 'video':
                return 0
            abs_path = source_relative_path(file_obj.relative_path)
            ext = file_obj.extension or os.path.splitext(abs_path)[1].lower() or '.jpg'
        finally:
            session.close()

        remote_faces = None
        if _rc.should_try_remote("face"):
            try:
                with open(abs_path, 'rb') as fh:
                    raw = fh.read()
                if not raw:
                    remote_faces = []
                else:
                    out = _rc.remote_infer_ai([raw], ["face"], extensions=[ext])[0]
                    face_slot = out.get("face") or {}
                    if face_slot.get("error_code"):
                        remote_faces = []
                    else:
                        remote_faces = face_slot.get("faces") or []
            except _rc.RemoteComputeUnavailable:
                if _rc.is_remote_only("face"):
                    raise
                logger.warning("远程单图人脸检测节点不可用，降级本地检测 file_id=%d", file_id)

        if remote_faces is not None:
            face_session = get_faces_session()
            try:
                face_session.query(Face).filter_by(file_id=file_id).delete()
                count = 0
                for f in remote_faces:
                    bbox = f['bbox']
                    emb_bytes = base64.b64decode(f['embedding_b64'])
                    crop_bytes = base64.b64decode(f['crop_b64']) if f.get('crop_b64') else b''
                    face_session.add(Face(
                        file_id=file_id,
                        bbox_x1=int(bbox[0]), bbox_y1=int(bbox[1]),
                        bbox_x2=int(bbox[2]), bbox_y2=int(bbox[3]),
                        det_score=float(f.get('det_score', 0.0)),
                        embedding=emb_bytes,
                        face_image=crop_bytes,
                        face_image_mime=str(f.get('crop_mime') or 'image/jpeg'),
                        age=int(f.get('age') or 0),
                        gender=str(f.get('gender') or ''),
                        created_time=datetime.now(),
                    ))
                    count += 1
                signature = face_signature()
                scan = face_session.get(FaceScan, file_id)
                if scan is None:
                    face_session.add(FaceScan(
                        file_id=file_id, signature=signature, face_count=count, updated_at=time.time()
                    ))
                else:
                    scan.signature = signature
                    scan.face_count = count
                    scan.updated_at = time.time()
                face_session.commit()
                try:
                    signature_store.record_signature(file_id, 'face', signature)
                except Exception as sig_exc:
                    logger.debug("单图人脸签名写入跳过 file_id=%d: %s", file_id, sig_exc)
                return count
            except Exception as e:
                face_session.rollback()
                logger.error("远程扫描文件人脸落库失败 file_id=%d: %s", file_id, e)
                return 0
            finally:
                face_session.close()

        faces = self.detect_faces(abs_path) or []

        # 写入 faces.db
        face_session = get_faces_session()
        try:
            face_session.query(Face).filter_by(file_id=file_id).delete()
            count = 0
            for face_data in faces:
                bbox = face_data['bbox']

                face_blob = self.crop_face_to_blob(abs_path, bbox)

                face_record = Face(
                    file_id=file_id,
                    bbox_x1=bbox[0], bbox_y1=bbox[1],
                    bbox_x2=bbox[2], bbox_y2=bbox[3],
                    det_score=face_data['det_score'],
                    embedding=face_data['embedding'].astype(np.float32).tobytes(),
                    face_image=face_blob,
                    face_image_mime='image/jpeg',
                    age=face_data['age'],
                    gender=face_data['gender'],
                    created_time=datetime.now(),
                )
                face_session.add(face_record)
                count += 1

            signature = face_signature()
            scan = face_session.get(FaceScan, file_id)
            if scan is None:
                face_session.add(FaceScan(
                    file_id=file_id, signature=signature, face_count=count, updated_at=time.time()
                ))
            else:
                scan.signature = signature
                scan.face_count = count
                scan.updated_at = time.time()
            face_session.commit()
            return count
        except Exception as e:
            face_session.rollback()
            logger.error("扫描文件人脸失败 file_id=%d: %s", file_id, e)
            return 0
        finally:
            face_session.close()

    def scan_batch(self, progress_callback=None) -> dict:
        """批量扫描所有图片文件的人脸"""
        from models.database import get_session, File
        from services.security import source_relative_path

        # 查文件列表（files.db）
        session = get_session()
        try:
            all_files = session.query(File.id, File.relative_path).filter(
                File.file_type == 'image'
            ).all()
        finally:
            session.close()

        # 查已扫描 ID（faces.db）
        from services import face_progress
        from services.signatures import face_signature
        scanned_ids = face_progress.scanned_file_ids(face_signature())

        total = len(all_files)
        pending = [f for f in all_files if f.id not in scanned_ids]
        pending_count = len(pending)

        stats = {
            'total_files': total,
            'already_scanned': total - pending_count,
            'pending': pending_count,
            'scanned': 0,
            'faces_found': 0,
            'errors': 0,
        }

        if progress_callback:
            progress_callback(0, pending_count, '', 0)
        if pending_count == 0:
            return stats

        remaining_pending = list(pending)
        try:
            from services import face_remote_inference, remote_compute as _rc
            if not face_remote_inference.enabled() and _rc.should_try_remote('face') and _rc._candidate_targets('face'):
                from services.converge_run import _persist_remote_face_batch
                sig = face_signature()
                pipe = _rc.get_remote_pipeline_settings('face')
                f_batch_sz = max(1, min(64, int(pipe['batch_size'])))
                byte_cap = int(getattr(_rc, 'REMOTE_JSON_BATCH_MAX_BYTES', 24 * 1024 * 1024))
                done_fids: set[int] = set()
                pending_face_writes: list[tuple[int, list]] = []
                last_name = ''

                def _flush_face_writes():
                    if not pending_face_writes:
                        return
                    to_commit = list(pending_face_writes)
                    pending_face_writes.clear()
                    dummy_state = {'faces_found': 0}
                    found_n = _persist_remote_face_batch(to_commit, sig, state=dummy_state)
                    stats['scanned'] += len(to_commit)
                    stats['faces_found'] += int(found_n)
                    done_fids.update(fid for fid, _ in to_commit)
                    if progress_callback:
                        progress_callback(len(done_fids), pending_count, last_name, stats['faces_found'])

                def _iter_face_batches():
                    payloads, exts, meta_batch = [], [], []
                    b_bytes = 0
                    for fid, rpath in remaining_pending:
                        apath = source_relative_path(rpath)
                        try:
                            with open(apath, 'rb') as fh:
                                raw = fh.read()
                            if not raw:
                                raise ValueError('empty_image_payload')
                        except Exception:
                            stats['errors'] += 1
                            done_fids.add(int(fid))
                            continue
                        if payloads and (len(payloads) >= f_batch_sz or (b_bytes + len(raw)) > byte_cap):
                            yield (meta_batch, payloads, exts)
                            payloads, exts, meta_batch = [], [], []
                            b_bytes = 0
                        payloads.append(raw)
                        exts.append(os.path.splitext(rpath)[1].lower() or '.jpg')
                        meta_batch.append((int(fid), os.path.basename(apath)))
                        b_bytes += len(raw)
                        if len(payloads) >= f_batch_sz or b_bytes >= byte_cap:
                            yield (meta_batch, payloads, exts)
                            payloads, exts, meta_batch = [], [], []
                            b_bytes = 0
                    if payloads:
                        yield (meta_batch, payloads, exts)

                try:
                    for (meta_batch, _payloads, _exts), out_items in _rc.pipelined_remote_batches(
                        _iter_face_batches(),
                        lambda b: _rc.remote_infer_ai(b[1], ['face'], extensions=b[2]),
                        concurrency=pipe['concurrency'],
                    ):
                        for (fid, bname), item in zip(meta_batch, out_items):
                            last_name = bname
                            slot = item.get('face') or {}
                            if slot.get('error_code'):
                                stats['errors'] += 1
                                done_fids.add(fid)
                                continue
                            pending_face_writes.append((fid, slot.get('faces') or []))
                        if len(pending_face_writes) >= 128:
                            _flush_face_writes()
                    _flush_face_writes()
                    return stats
                except _rc.RemoteComputeUnavailable as exc:
                    _flush_face_writes()
                    if _rc.is_remote_only('face'):
                        raise
                    logger.warning("远程批量人脸扫描中断，未完成项降级本地扫描: %s", exc)
                    remaining_pending = [(fid, rp) for fid, rp in remaining_pending if int(fid) not in done_fids]
        except Exception as rem_exc:
            from services import remote_compute as _rc_chk
            if isinstance(rem_exc, _rc_chk.RemoteComputeUnavailable) and _rc_chk.is_remote_only('face'):
                raise
            logger.debug("远程批量人脸扫描未启用或回退本地: %s", rem_exc)

        base_done = pending_count - len(remaining_pending)
        for i, (file_id, rel_path) in enumerate(remaining_pending):
            abs_path = source_relative_path(rel_path)
            try:
                count = self.scan_single_file(file_id)
                stats['scanned'] += 1
                stats['faces_found'] += count
            except Exception as e:
                stats['errors'] += 1
                logger.warning("批量扫描失败 file_id=%d: %s", file_id, e)

            if progress_callback:
                progress_callback(
                    base_done + i + 1, pending_count,
                    os.path.basename(abs_path),
                    stats['faces_found']
                )

        return stats

    # ──────── 聚类 ────────

    def cluster_faces(self) -> int:
        """对所有未分组的人脸执行智能聚类（流式紧凑 float32 质心，绝不加载 face_image BLOB）"""
        _ensure_numpy()
        from models.database import get_faces_session, Face, Person

        session = get_faces_session()
        try:
            unassigned_count = session.query(Face.id).filter(
                Face.person_id.is_(None)
            ).count()
            remote_min_faces = int(os.environ.get(
                "AISMART_FACE_CLUSTER_REMOTE_MIN_FACES", "5000"
            ))
            if unassigned_count >= remote_min_faces:
                from services.face_cluster_p100 import cluster_unassigned_faces
                return cluster_unassigned_faces(session, Face, Person)

            # NOTE: Never call session.query(Face).filter(Face.person_id.is_(None)).all()
            # because loading Face ORM entities pulls multi-GB face_image JPEG BLOBs into RAM.
            if unassigned_count == 0:
                logger.info("没有未分组的人脸")
                return 0

            from services.memory_guard import check_memory_for_allocation
            check_memory_for_allocation("face_cluster", unassigned_count * 512 * 4, multiplier=1.5)

            unassigned_ids = []
            unassigned_scores = {}
            unassigned_emb_list = []
            dim = 0
            for fid, emb_blob, det_score in (
                session.query(Face.id, Face.embedding, Face.det_score)
                .filter(Face.person_id.is_(None), Face.embedding.isnot(None))
                .order_by(Face.id.asc())
                .yield_per(8192)
            ):
                if not emb_blob or len(emb_blob) % 4 != 0:
                    continue
                emb = np.frombuffer(emb_blob, dtype=np.float32)
                if dim == 0:
                    dim = int(emb.size)
                elif emb.size != dim:
                    continue
                fid_int = int(fid)
                unassigned_ids.append(fid_int)
                unassigned_scores[fid_int] = float(det_score or 0.0)
                unassigned_emb_list.append(emb.copy())

            if not unassigned_ids:
                logger.info("没有未分组的人脸")
                return 0

            unassigned_embs = np.vstack(unassigned_emb_list).astype(np.float32, copy=False)
            del unassigned_emb_list

            # Stream (Face.person_id, Face.embedding) via SQLite cursor in 8192-row chunks
            # to accumulate compact float32 centroids (~80 MB for 40k persons, 0 BLOBs loaded).
            raw_conn = session.connection().connection.driver_connection
            cur = raw_conn.execute(
                f"SELECT person_id, embedding FROM {Face.__tablename__} "
                "WHERE person_id IS NOT NULL AND embedding IS NOT NULL"
            )
            person_sums: dict[int, np.ndarray] = {}
            expected_bytes = dim * 4
            while True:
                rows = cur.fetchmany(8192)
                if not rows:
                    break
                valid_pids = []
                valid_blobs = []
                for pid, emb_blob in rows:
                    if pid is not None and emb_blob is not None and len(emb_blob) == expected_bytes:
                        valid_pids.append(int(pid))
                        valid_blobs.append(bytes(emb_blob))
                if not valid_blobs:
                    continue
                batch_arr = np.frombuffer(b"".join(valid_blobs), dtype=np.float32).reshape(len(valid_blobs), dim)
                batch_pids = np.asarray(valid_pids, dtype=np.int64)
                unique_pids, inv = np.unique(batch_pids, return_inverse=True)
                chunk_sums = np.zeros((len(unique_pids), dim), dtype=np.float32)
                np.add.at(chunk_sums, inv, batch_arr)
                for idx_u, pid_val in enumerate(unique_pids.tolist()):
                    acc = person_sums.get(pid_val)
                    if acc is None:
                        person_sums[pid_val] = chunk_sums[idx_u].copy()
                    else:
                        acc += chunk_sums[idx_u]

            matched_count = 0
            matched_person_ids: set[int] = set()
            still_indices: list[int] = []

            if person_sums:
                centroid_pids = np.asarray(list(person_sums.keys()), dtype=np.int64)
                centroids = np.vstack([person_sums[int(pid)] for pid in centroid_pids]).astype(np.float32, copy=False)
                person_sums.clear()
                norms = np.linalg.norm(centroids, axis=1, keepdims=True)
                centroids = centroids / (norms + 1e-8)

                # Vectorized assignment in bounded query slices so U x P matrix stays tiny
                assignments_to_write: list[tuple[int, int]] = []
                match_thresh = float(config.FACE_MATCH_THRESH)
                slice_size = 1024
                for start in range(0, len(unassigned_ids), slice_size):
                    end = min(start + slice_size, len(unassigned_ids))
                    sims = unassigned_embs[start:end] @ centroids.T
                    best_col = np.argmax(sims, axis=1)
                    best_sim = sims[np.arange(end - start), best_col]
                    for offset_i in range(end - start):
                        global_i = start + offset_i
                        if float(best_sim[offset_i]) >= match_thresh:
                            target_pid = int(centroid_pids[int(best_col[offset_i])])
                            assignments_to_write.append((target_pid, unassigned_ids[global_i]))
                            matched_person_ids.add(target_pid)
                            matched_count += 1
                        else:
                            still_indices.append(global_i)
                del centroids

                if assignments_to_write:
                    raw_conn.executemany(
                        f"UPDATE {Face.__tablename__} SET person_id = ? WHERE id = ?",
                        assignments_to_write,
                    )
                    session.flush()
            else:
                still_indices = list(range(len(unassigned_ids)))

            logger.info("增量匹配: %d 张人脸匹配到已有人物, %d 张仍未匹配",
                         matched_count, len(still_indices))

            if matched_person_ids:
                matched_list = sorted(matched_person_ids)
                for offset in range(0, len(matched_list), 900):
                    sub_pids = matched_list[offset:offset + 900]
                    for person in session.query(Person).filter(Person.id.in_(sub_pids)).all():
                        self._sync_person_metadata(session, person)

            existing_count = int(session.query(Person.id).count())

            if len(still_indices) < 2:
                if len(still_indices) == 1:
                    only_fid = unassigned_ids[still_indices[0]]
                    person = Person(
                        name=f"人物 {existing_count + 1}",
                        face_count=1,
                        cover_face_id=only_fid,
                        created_time=datetime.now(),
                        updated_time=datetime.now(),
                    )
                    session.add(person)
                    session.flush()
                    session.query(Face).filter(Face.id == only_fid).update(
                        {'person_id': person.id}, synchronize_session=False
                    )
                    session.commit()
                    logger.info("创建 1 个单人 Person")
                    return 1
                else:
                    session.commit()
                    return 0

            face_ids = [unassigned_ids[i] for i in still_indices]
            embeddings = np.ascontiguousarray(unassigned_embs[still_indices], dtype=np.float32)
            del unassigned_embs

            eps = 1.0 - config.FACE_CLUSTER_THRESH
            labels = None
            from services import remote_compute as _rc
            if _rc.should_try_remote("face_cluster"):
                try:
                    labels = _rc.remote_cluster_embeddings(
                        embeddings,
                        thresh=float(config.FACE_CLUSTER_THRESH),
                        min_samples=int(config.FACE_CLUSTER_MIN_SAMPLES),
                    )
                    logger.info("远程算力节点完成增量人脸聚类: %d 张脸", len(face_ids))
                except _rc.RemoteComputeUnavailable:
                    if _rc.is_remote_only("face_cluster"):
                        raise
                    logger.warning("远程人脸聚类节点不可用，降级本地 DBSCAN 聚类")
            if labels is None:
                from sklearn.cluster import DBSCAN

                similarity = np.dot(embeddings, embeddings.T)
                distance_matrix = 1.0 - similarity
                distance_matrix = np.clip(distance_matrix, 0, 2)

                clustering = DBSCAN(
                    eps=eps,
                    min_samples=config.FACE_CLUSTER_MIN_SAMPLES,
                    metric='precomputed',
                ).fit(distance_matrix)

                labels = clustering.labels_

            labels = np.asarray(labels)
            unique_clusters = sorted(int(c) for c in set(labels.tolist()) if int(c) >= 0)
            n_clusters = len(unique_clusters)
            n_noise = int((labels == -1).sum())
            logger.info("DBSCAN 聚类: %d 个聚类, %d 个噪声点 (eps=%.3f)", n_clusters, n_noise, eps)

            new_persons = 0
            now = datetime.now()

            for cluster_id in unique_clusters:
                mask = labels == cluster_id
                cluster_face_ids = [face_ids[i] for i in range(len(face_ids)) if mask[i]]
                if not cluster_face_ids:
                    continue

                best_face_id = max(
                    cluster_face_ids,
                    key=lambda fid: (unassigned_scores.get(fid, -1.0), -fid),
                )
                person = Person(
                    name=f"人物 {existing_count + new_persons + 1}",
                    face_count=len(cluster_face_ids),
                    cover_face_id=best_face_id,
                    created_time=now,
                    updated_time=now,
                )
                session.add(person)
                session.flush()

                for offset in range(0, len(cluster_face_ids), 500):
                    chunk = cluster_face_ids[offset:offset + 500]
                    session.query(Face).filter(Face.id.in_(chunk)).update(
                        {'person_id': person.id},
                        synchronize_session=False,
                    )
                new_persons += 1

            noise_ids = [face_ids[i] for i in range(len(face_ids)) if int(labels[i]) == -1]
            for fid in noise_ids:
                person = Person(
                    name=f"人物 {existing_count + new_persons + 1}",
                    face_count=1,
                    cover_face_id=fid,
                    created_time=now,
                    updated_time=now,
                )
                session.add(person)
                session.flush()
                session.query(Face).filter(Face.id == fid).update(
                    {'person_id': person.id},
                    synchronize_session=False,
                )
                new_persons += 1

            session.commit()
            logger.info("聚类完成: 新建 %d 个人物 (增量匹配 %d)", new_persons, matched_count)
            return new_persons

        except Exception as e:
            session.rollback()
            logger.error("人脸聚类失败: %s", e)
            raise
        finally:
            session.close()

    # ──────── 搜索 ────────

    def find_similar_faces(self, face_id: int, threshold: float = 0.5, top_k: int = 50) -> list:
        _ensure_numpy()
        from models.database import get_faces_session, Face

        session = get_faces_session()
        try:
            target_blob = (
                session.query(Face.embedding)
                .filter(Face.id == face_id)
                .scalar()
            )
            if not target_blob or len(target_blob) % 4 != 0:
                return []

            target_emb = np.frombuffer(target_blob, dtype=np.float32).copy()
            dim = int(target_emb.size)
            if dim <= 0:
                return []
            expected_bytes = dim * 4

            raw_conn = session.connection().connection.driver_connection
            cur = raw_conn.execute(
                f"SELECT id, file_id, embedding FROM {Face.__tablename__} "
                "WHERE id != ? AND embedding IS NOT NULL",
                (int(face_id),),
            )

            results = []
            thresh_val = float(threshold)
            while True:
                rows = cur.fetchmany(8192)
                if not rows:
                    break
                chunk_meta = []
                chunk_blobs = []
                for fid, file_id, emb_bytes in rows:
                    if emb_bytes is not None and len(emb_bytes) == expected_bytes:
                        chunk_meta.append((int(fid), int(file_id)))
                        chunk_blobs.append(bytes(emb_bytes))
                if not chunk_blobs:
                    continue
                block = np.frombuffer(b"".join(chunk_blobs), dtype=np.float32).reshape(len(chunk_blobs), dim)
                sims = block @ target_emb
                hit_indices = np.flatnonzero(sims >= thresh_val)
                for idx in hit_indices.tolist():
                    fid, file_id = chunk_meta[idx]
                    results.append({
                        'face_id': fid,
                        'file_id': file_id,
                        'similarity': round(float(sims[idx]) * 100, 1),
                    })

            results.sort(key=lambda x: x['similarity'], reverse=True)
            return results[:top_k]
        finally:
            session.close()

    # ──────── 人物管理 ────────

    @staticmethod
    def _sync_person_metadata(session, person) -> None:
        """同步单个人物的 face_count 与 cover_face_id。"""
        from models.database import Face

        person.face_count = session.query(Face.id).filter(
            Face.person_id == person.id
        ).count()
        if person.face_count == 0:
            person.cover_face_id = None
        else:
            cover_valid = False
            if person.cover_face_id is not None:
                cover_valid = session.query(Face.id).filter(
                    Face.id == person.cover_face_id,
                    Face.person_id == person.id,
                ).first() is not None
            if not cover_valid:
                best_face = session.query(Face.id).filter(
                    Face.person_id == person.id
                ).order_by(Face.det_score.desc(), Face.id.asc()).first()
                person.cover_face_id = best_face[0] if best_face else None
        person.updated_time = datetime.now()

    def recluster(self) -> dict:
        """重新聚类所有人脸：先在内存中计算新聚类与名字恢复，成功后再原子替换人物表。"""
        import re
        _ensure_numpy()
        from models.database import get_faces_session, Face, Person
        from sklearn.cluster import DBSCAN

        session = get_faces_session()
        try:
            face_count = session.query(Face.id).count()
            remote_min_faces = int(os.environ.get(
                "AISMART_FACE_CLUSTER_REMOTE_MIN_FACES", "5000"
            ))
            from services import remote_compute as _rc
            remote_cluster_ready = bool(
                _rc.should_try_remote("face_cluster") and _rc._candidate_targets("face_cluster")
            )
            max_inline_faces = max(remote_min_faces, 100000) if remote_cluster_ready else remote_min_faces
            if face_count >= max_inline_faces:
                raise RuntimeError(
                    "Large-library recluster is blocked before destructive reset; "
                    "use the staged face-cluster workflow"
                )

            # 1. 在内存保存所有手动命名人物的质心（单次列查询，不加载裁剪图 BLOB）
            all_persons = session.query(Person.id, Person.name).all()
            named_person_ids = {
                pid: name for pid, name in all_persons
                if name and not re.match(r'^人物\s*\d+$', name)
            }
            named_memory = []
            if named_person_ids:
                emb_rows = session.query(Face.person_id, Face.embedding).filter(
                    Face.person_id.in_(list(named_person_ids.keys())),
                    Face.embedding.isnot(None),
                ).all()
                grouped_embs = {}
                for pid, emb_blob in emb_rows:
                    grouped_embs.setdefault(pid, []).append(
                        np.frombuffer(emb_blob, dtype=np.float32)
                    )
                for pid, name in named_person_ids.items():
                    embs = grouped_embs.get(pid)
                    if not embs:
                        continue
                    centroid = np.mean(embs, axis=0)
                    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
                    named_memory.append({'name': name, 'centroid': centroid})

            # 2. 在修改任何旧 Person 行之前，先完整计算全部新聚类
            face_rows = session.query(
                Face.id, Face.embedding, Face.det_score
            ).filter(Face.embedding.isnot(None)).order_by(Face.id.asc()).all()

            planned_groups = []  # list of dict: {face_ids, cover_face_id, centroid}
            if len(face_rows) == 1:
                fid, emb_blob, _score = face_rows[0]
                emb = np.frombuffer(emb_blob, dtype=np.float32).copy()
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                planned_groups.append({
                    'face_ids': [fid],
                    'cover_face_id': fid,
                    'centroid': emb,
                })
            elif len(face_rows) >= 2:
                face_ids = [row[0] for row in face_rows]
                det_scores = [float(row[2] or 0.0) for row in face_rows]
                embeddings = np.array(
                    [np.frombuffer(row[1], dtype=np.float32) for row in face_rows],
                    dtype=np.float32,
                )
                labels = None
                from services import remote_compute as _rc
                if _rc.should_try_remote("face_cluster"):
                    try:
                        labels = _rc.remote_cluster_embeddings(
                            embeddings,
                            thresh=float(config.FACE_CLUSTER_THRESH),
                            min_samples=int(config.FACE_CLUSTER_MIN_SAMPLES),
                        )
                        logger.info("远程算力节点完成人脸聚类: %d 张脸", len(face_rows))
                    except _rc.RemoteComputeUnavailable:
                        if _rc.is_remote_only("face_cluster"):
                            raise
                        logger.warning("远程人脸聚类节点不可用，降级本地 DBSCAN 聚类")
                if labels is None:
                    similarity = np.dot(embeddings, embeddings.T)
                    distance_matrix = np.clip(1.0 - similarity, 0.0, 2.0)

                    eps = 1.0 - config.FACE_CLUSTER_THRESH
                    clustering = DBSCAN(
                        eps=eps,
                        min_samples=config.FACE_CLUSTER_MIN_SAMPLES,
                        metric='precomputed',
                    ).fit(distance_matrix)
                    labels = clustering.labels_
                n_clusters = len(set(labels) - {-1})

                for cluster_id in range(n_clusters):
                    indices = [i for i, lbl in enumerate(labels) if lbl == cluster_id]
                    if not indices:
                        continue
                    best_i = max(indices, key=lambda idx: (det_scores[idx], -face_ids[idx]))
                    centroid = np.mean(embeddings[indices], axis=0)
                    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
                    planned_groups.append({
                        'face_ids': [face_ids[i] for i in indices],
                        'cover_face_id': face_ids[best_i],
                        'centroid': centroid,
                    })

                for i, lbl in enumerate(labels):
                    if lbl == -1:
                        emb = embeddings[i].copy()
                        emb = emb / (np.linalg.norm(emb) + 1e-8)
                        planned_groups.append({
                            'face_ids': [face_ids[i]],
                            'cover_face_id': face_ids[i],
                            'centroid': emb,
                        })

            # 3. 在内存中完成手动命名恢复
            restored = 0
            remaining_named = list(named_memory)
            for idx, group in enumerate(planned_groups, start=1):
                assigned_name = f"人物 {idx}"
                if remaining_named:
                    best_idx = -1
                    best_sim = -1.0
                    for mem_i, mem in enumerate(remaining_named):
                        sim = float(np.dot(group['centroid'], mem['centroid']))
                        if sim > best_sim:
                            best_sim = sim
                            best_idx = mem_i
                    if best_idx >= 0 and best_sim >= 0.6:
                        assigned_name = remaining_named[best_idx]['name']
                        remaining_named.pop(best_idx)
                        restored += 1
                group['name'] = assigned_name

            # 4. 仅在全部计算成功之后，在同一事务中原子替换旧分组
            now = datetime.now()
            session.query(Face).update({'person_id': None}, synchronize_session=False)
            session.query(Person).delete(synchronize_session=False)

            for group in planned_groups:
                person = Person(
                    name=group['name'],
                    face_count=len(group['face_ids']),
                    cover_face_id=group['cover_face_id'],
                    created_time=now,
                    updated_time=now,
                )
                session.add(person)
                session.flush()
                for offset in range(0, len(group['face_ids']), 500):
                    chunk = group['face_ids'][offset:offset + 500]
                    session.query(Face).filter(Face.id.in_(chunk)).update(
                        {'person_id': person.id},
                        synchronize_session=False,
                    )

            session.commit()
            logger.info(
                "重新聚类完成: 新建 %d 个人物, 恢复命名 %d",
                len(planned_groups), restored,
            )
            return {
                'reset': True,
                'new_persons': len(planned_groups),
                'names_restored': restored,
            }
        except Exception as e:
            session.rollback()
            logger.error("重新聚类失败（已回滚，保留原有分组）: %s", e)
            raise
        finally:
            session.close()

    def merge_persons(self, keep_id: int, merge_id: int) -> bool:
        if int(keep_id) == int(merge_id):
            raise ValueError("cannot merge a person with itself")

        from models.database import get_faces_session, Face, Person

        session = get_faces_session()
        try:
            keep = session.get(Person, keep_id)
            merge = session.get(Person, merge_id)
            if not keep or not merge:
                return False

            session.query(Face).filter_by(person_id=merge_id).update(
                {'person_id': keep_id}, synchronize_session=False
            )
            session.flush()
            self._sync_person_metadata(session, keep)
            session.delete(merge)
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error("合并人物失败: %s", e)
            return False
        finally:
            session.close()

    def get_stats(self) -> dict:
        from models.database import get_session, File
        from models.database import get_faces_session, Face, FaceScan, Person

        # files.db
        file_session = get_session()
        try:
            total_images = file_session.query(File).filter_by(file_type='image').count()
        finally:
            file_session.close()

        # faces.db
        face_session = get_faces_session()
        try:
            scan_count = face_session.query(FaceScan.file_id).count()
            face_file_count = face_session.query(Face.file_id).distinct().count()
            scanned_images = max(scan_count, face_file_count)
            total_faces = face_session.query(Face).count()
            total_persons = face_session.query(Person).count()
            unassigned = face_session.query(Face).filter(Face.person_id.is_(None)).count()
        finally:
            face_session.close()

        return {
            'total_images': total_images,
            'scanned_images': scanned_images,
            'pending_images': max(0, total_images - scanned_images),
            'total_faces': total_faces,
            'total_persons': total_persons,
            'unassigned_faces': unassigned,
        }


# ──────── 全局单例 ────────

_service_instance: Optional[FaceRecognitionService] = None


def get_face_service() -> FaceRecognitionService:
    global _service_instance
    if _service_instance is None:
        _service_instance = FaceRecognitionService()
    return _service_instance
