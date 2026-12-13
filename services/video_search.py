"""
以图搜视频服务（标准版：1 秒抽帧 + 切镜检测 + 视频级聚合）
"""

from __future__ import annotations

import io
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing
from datetime import datetime
from typing import Iterable, List, Optional

import numpy as np

from config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    DATABASE_DIR,
    DATABASE_PROFILE,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_M,
    HNSW_THRESHOLD,
    ITOI_MODEL,
    MODELS_DIR,
    SIMILARITY_THRESHOLD,
    CURRENT_PROFILE,
)

logger = logging.getLogger(__name__)

VIDEO_SEARCH_PARQUET_PATH = os.path.join(
    DATABASE_DIR, f"{DATABASE_PROFILE}_video_features.parquet"
)
_LEGACY_VIDEO_PARQUET_CANDIDATES = tuple(
    dict.fromkeys(
        os.path.join(DATABASE_DIR, f"{prefix}_video_features.parquet")
        for prefix in (
            (CURRENT_PROFILE, "sy")
            if DATABASE_PROFILE == "photos"
            else (CURRENT_PROFILE,)
        )
        if prefix and prefix != DATABASE_PROFILE
    )
)

# Each read emits a checkpoint and (on success) a frame. Four queued events
# allow at most two decoded frames ahead of the coordinator.
_FRAME_READ_AHEAD_EVENTS = 4


def _frame_pipeline_enabled(device_type: str) -> bool:
    # CPU-only hosts keep the legacy schedule unless explicitly opted in.
    setting = os.environ.get("AISMART_VIDEO_FRAME_PIPELINE", "").strip()
    return setting == "1" if setting in ("0", "1") else device_type == "cuda"


def _frame_preprocess_workers() -> int:
    return min(8, os.cpu_count() or 4)


def _prefetch_frame_read_events(events):
    """Advance and close the capture iterator on one worker, in FIFO order."""
    pending = deque()
    ready = threading.Condition()
    stopped = False
    finished = False
    failure = None

    def produce():
        nonlocal finished, failure
        error = None
        try:
            with closing(events):
                while True:
                    with ready:
                        ready.wait_for(lambda: stopped or len(pending) < _FRAME_READ_AHEAD_EVENTS)
                        if stopped:
                            return
                    # Wait for space before decoding, not after obtaining a frame.
                    try:
                        event = next(events)
                    except StopIteration:
                        return
                    with ready:
                        if stopped:
                            return
                        pending.append(event)
                        ready.notify_all()
                    del event
        except BaseException as exc:
            error = exc
        finally:
            with ready:
                failure = error
                finished = True
                ready.notify_all()

    producer = threading.Thread(target=produce, name="video-frame-decode")
    producer.start()
    try:
        while True:
            with ready:
                ready.wait_for(lambda: pending or finished)
                if not pending:
                    if failure is not None:
                        raise failure
                    return
                event = pending.popleft()
                ready.notify_all()
            yield event
    finally:
        with ready:
            stopped = True
            pending.clear()
            ready.notify_all()
        producer.join()


def _round_time(value: float) -> float:
    return round(float(value), 3)


def merge_match_segments(matches: List[dict], gap_sec: float = 2.0) -> List[dict]:
    """把同一视频内相近命中帧合并成时间段。"""
    if not matches:
        return []

    sorted_matches = sorted(matches, key=lambda item: item["timestamp_sec"])
    segments = []
    current = None

    for match in sorted_matches:
        timestamp = float(match["timestamp_sec"])
        similarity = float(match["similarity"])

        if current is None:
            current = {
                "start_sec": timestamp,
                "end_sec": timestamp,
                "best_time_sec": timestamp,
                "best_similarity": similarity,
            }
            continue

        if timestamp - current["end_sec"] <= gap_sec:
            current["end_sec"] = timestamp
            if similarity > current["best_similarity"]:
                current["best_similarity"] = similarity
                current["best_time_sec"] = timestamp
            continue

        segments.append(
            {
                "start_sec": _round_time(current["start_sec"]),
                "end_sec": _round_time(current["end_sec"]),
                "best_time_sec": _round_time(current["best_time_sec"]),
                "best_similarity": round(current["best_similarity"], 1),
            }
        )
        current = {
            "start_sec": timestamp,
            "end_sec": timestamp,
            "best_time_sec": timestamp,
            "best_similarity": similarity,
        }

    if current is not None:
        segments.append(
            {
                "start_sec": _round_time(current["start_sec"]),
                "end_sec": _round_time(current["end_sec"]),
                "best_time_sec": _round_time(current["best_time_sec"]),
                "best_similarity": round(current["best_similarity"], 1),
            }
        )

    return segments


def aggregate_video_matches(frame_matches: List[dict], gap_sec: float = 2.0) -> List[dict]:
    """帧级命中按视频聚合，返回视频卡片级结果。"""
    grouped: dict[str, list[dict]] = {}
    for match in frame_matches:
        grouped.setdefault(match["video_path"], []).append(match)

    aggregated = []
    for video_path, matches in grouped.items():
        segments = merge_match_segments(matches, gap_sec=gap_sec)
        if not segments:
            continue

        best_segment = max(segments, key=lambda item: item["best_similarity"])
        aggregated.append(
            {
                "video_path": video_path,
                "best_similarity": round(best_segment["best_similarity"], 1),
                "best_match_time_sec": _round_time(best_segment["best_time_sec"]),
                "match_segments": segments,
            }
        )

    aggregated.sort(
        key=lambda item: (item["best_similarity"], -item["best_match_time_sec"]),
        reverse=True,
    )
    return aggregated


class VideoIndexCancelledError(Exception):
    """视频索引任务被取消。"""


class VideoModelUnavailable(RuntimeError):
    """The configured encoder is unavailable; do not change the old index."""


class VideoIndexTaskState:
    """视频索引任务状态（进度、阶段、结果）。"""

    STAGE_PROGRESS = {
        "initializing": 0.02,
        "collecting_candidates": 0.45,
        "encoding_frames": 0.9,
        "building_faiss": 0.96,
        "saving_parquet": 0.99,
        "done": 1.0,
        "error": 1.0,
    }

    def __init__(self):
        self._lock = threading.Lock()
        self._state = self._make_default_state()
        self._cancel_event = None

    def _make_default_state(self) -> dict:
        return {
            "running": False,
            "started_at": "",
            "finished_at": "",
            "status": "idle",
            "status_text": "未开始",
            "stage": "idle",
            "current_video": "",
            "video_index": 0,
            "video_total": 0,
            "candidate_done": 0,
            "candidate_total": 0,
            "encoded_done": 0,
            "encoded_total": 0,
            "segments_merged": 0,
            "saved_records": 0,
            "percent": 0.0,
            "result": {},
            "error": "",
            "error_code": "",
            "cancel_requested": False,
            "owner_task_id": None,
            "attempted": 0, "decoded": 0, "failed": 0, "frames": 0,
        }

    def start(self, *, owner_task_id=None, cancel_event=None) -> bool:
        with self._lock:
            if self._state["running"]:
                return False
            self._state = self._make_default_state()
            self._cancel_event = cancel_event
            self._state.update(
                {
                    "owner_task_id": owner_task_id,
                    "running": True,
                    "started_at": datetime.now().isoformat(timespec="seconds"),
                    "status": "running",
                    "status_text": "正在启动视频索引任务...",
                    "stage": "initializing",
                }
            )
            return True

    def update(self, **fields):
        with self._lock:
            self._state.update(fields)
            self._state["percent"] = self._compute_percent_locked()

    def request_cancel(self):
        with self._lock:
            self._state["cancel_requested"] = True
            if self._state["running"]:
                self._state["status_text"] = "正在取消视频索引任务..."

    def is_cancel_requested(self) -> bool:
        with self._lock:
            return bool(self._state["cancel_requested"] or (
                self._cancel_event is not None and self._cancel_event.is_set()
            ))

    def finish(self, result: Optional[dict] = None):
        with self._lock:
            self._state["running"] = False
            self._state["finished_at"] = datetime.now().isoformat(timespec="seconds")
            self._state["status"] = "done"
            self._state["stage"] = "done"
            self._state["status_text"] = "视频索引任务已完成"
            self._state["result"] = result or {}
            self._state["percent"] = 100.0
            return self._completed_locked()

    def cancel(self, result: Optional[dict] = None):
        with self._lock:
            self._state["running"] = False
            self._state["finished_at"] = datetime.now().isoformat(timespec="seconds")
            self._state["status"] = "cancelled"
            self._state["stage"] = "done"
            self._state["status_text"] = "视频索引任务已取消"
            self._state["result"] = {**self._state['result'], **(result or {})}
            return self._completed_locked()

    def fail(self, message: str, error_code: str = ""):
        with self._lock:
            self._state["running"] = False
            self._state["finished_at"] = datetime.now().isoformat(timespec="seconds")
            self._state["status"] = "error"
            self._state["stage"] = "error"
            self._state["status_text"] = message
            self._state["error"] = message
            self._state["error_code"] = error_code
            self._state["percent"] = min(max(self._state["percent"], 0.0), 99.9)
            return self._completed_locked()

    def _completed_locked(self):
        self._state["cancel_requested"] = False
        self._cancel_event = None
        return dict(self._state)

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _compute_percent_locked(self) -> float:
        stage = self._state.get("stage") or "initializing"
        if stage == "done":
            return 100.0

        video_total = max(int(self._state.get("video_total") or 0), 1)
        video_index = max(int(self._state.get("video_index") or 0), 1)
        base = ((video_index - 1) / video_total) * 100.0
        span = 100.0 / video_total

        stage_cap = self.STAGE_PROGRESS.get(stage, 0.0)
        stage_ratio = 0.0
        if stage == "collecting_candidates":
            total = int(self._state.get("candidate_total") or 0)
            done = int(self._state.get("candidate_done") or 0)
            stage_ratio = (done / total) if total > 0 else 0.0
        elif stage == "encoding_frames":
            total = int(self._state.get("encoded_total") or 0)
            done = int(self._state.get("encoded_done") or 0)
            stage_ratio = (done / total) if total > 0 else 0.0
        else:
            stage_ratio = 1.0

        percent = base + span * stage_cap * max(0.0, min(stage_ratio, 1.0))
        return round(max(0.0, min(percent, 99.9)), 1)


class _VideoStagingStore:
    """Resumable SQLite WAL checkpoint staging for video frame feature extraction."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS staged_videos (
                video_path TEXT PRIMARY KEY,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                status TEXT NOT NULL,
                records_json TEXT NOT NULL,
                vectors_blob BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                encoder_signature TEXT NOT NULL,
                error TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def load_staged(self, expected_signature: str | None) -> dict[str, dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT video_path, size, mtime_ns, status, records_json, "
                "vectors_blob, embedding_dim, encoder_signature, error "
                "FROM staged_videos WHERE status = 'decoded'"
            ).fetchall()
        loaded: dict[str, dict] = {}
        for vpath, size, mtime_ns, _status, rec_json, vec_blob, dim, sig, _err in rows:
            if expected_signature and str(sig) != str(expected_signature):
                continue
            dim_int = int(dim or 0)
            if dim_int <= 0:
                continue
            try:
                timestamps = json.loads(rec_json)
            except (TypeError, ValueError):
                continue
            raw_blob = bytes(vec_blob)
            vec_bytes = dim_int * 4
            if not isinstance(timestamps, list) or not timestamps or len(raw_blob) != len(timestamps) * vec_bytes:
                continue
            stamp = (int(size), int(mtime_ns))
            records = []
            for idx, ts in enumerate(timestamps):
                chunk = raw_blob[idx * vec_bytes:(idx + 1) * vec_bytes]
                records.append({
                    "video_path": str(vpath),
                    "timestamp_sec": float(ts),
                    "feature_vector": chunk,
                    "source_stamp": stamp,
                })
            loaded[str(vpath)] = {
                "stamp": stamp,
                "embedding_dim": dim_int,
                "encoder_signature": str(sig),
                "records": records,
            }
        return loaded

    def upsert_batch(self, entries: list[tuple]) -> None:
        if not entries:
            return
        now = time.time()
        payload = []
        for vpath, stamp, status, records, dim, sig, error in entries:
            size, mtime_ns = stamp if stamp is not None else (-1, -1)
            timestamps = [float(r["timestamp_sec"]) for r in records]
            blob = b"".join(bytes(r["feature_vector"]) for r in records)
            payload.append((
                str(vpath),
                int(size),
                int(mtime_ns),
                str(status),
                json.dumps(timestamps, separators=(",", ":")),
                sqlite3.Binary(blob),
                int(dim),
                str(sig),
                str(error or ""),
                now,
            ))
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO staged_videos (
                    video_path, size, mtime_ns, status, records_json,
                    vectors_blob, embedding_dim, encoder_signature, error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_path) DO UPDATE SET
                    size=excluded.size,
                    mtime_ns=excluded.mtime_ns,
                    status=excluded.status,
                    records_json=excluded.records_json,
                    vectors_blob=excluded.vectors_blob,
                    embedding_dim=excluded.embedding_dim,
                    encoder_signature=excluded.encoder_signature,
                    error=excluded.error,
                    updated_at=excluded.updated_at
                """,
                payload,
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            conn, self._conn = self._conn, None
            if conn is not None:
                conn.close()

    def purge(self) -> None:
        self.close()
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(f"{self.db_path}{suffix}")
            except FileNotFoundError:
                pass
            except OSError:
                pass


class VideoSearchEngine:
    """独立的视频帧检索引擎。"""

    def __init__(self, parquet_path: str | None = None):
        self.parquet_path = parquet_path or VIDEO_SEARCH_PARQUET_PATH
        self.index = None
        self.frame_records: list[dict] = []
        self._initialized = False
        self._model_type = None
        self._index_type = None
        self._embedding_dim = 0
        self._init_lock = threading.Lock()
        self._index_lock = threading.Lock()

        cpu_only = os.environ.get("AISMART_APP_CPU_ONLY", "").strip().lower() in {
            "1", "true", "yes", "on"
        }
        self._device = "cpu"
        if not cpu_only:
            try:
                import torch
                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            except ImportError:
                self._device = "cpu"
        logger.info("以图搜视频设备: %s", self._device)

        self._clip_model = None
        self._clip_preprocess = None
        self._torch_model = None
        self._transform = None
        self._remote_encoder_signature = None
        self._task_state = get_video_index_task_state()

    def initialize(self):
        with self._init_lock:
            if self._initialized:
                return
            from services import remote_compute as _rc
            remote_ready = False
            if _rc.should_try_remote("video_search"):
                if _rc._candidate_targets("video_search") or _rc.is_remote_only("video_search"):
                    remote_ready = True
                    self._model_type = "clip" if ITOI_MODEL == "clip" else "torch"
                    logger.info("以图搜视频引擎启用远程算力模式（免加载本地权重）")
            if not remote_ready:
                self._load_model()
            if os.path.exists(self._resolve_read_parquet_path()):
                self._load_index_from_parquet()
            self._initialized = True
        logger.info(
            "以图搜视频引擎初始化完成 [模型=%s, 索引=%s, 记录=%d]",
            self._model_type,
            self._index_type or "空",
            len(self.frame_records),
        )

    def reset(self):
        self.index = None
        self.frame_records = []
        self._initialized = False

    def release_model(self):
        """释放视频检索模型权重并回收 GPU 显存。"""
        with self._init_lock:
            self._clip_model = None
            self._clip_preprocess = None
            self._torch_model = None
            self._transform = None
            self._model_type = None
            self._embedding_dim = 0
            self._initialized = False
        if self._device is not None and str(self._device).startswith("cuda"):
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    @property
    def task_state(self) -> VideoIndexTaskState:
        return self._task_state

    def _check_cancelled(self):
        if self._task_state.is_cancel_requested():
            raise VideoIndexCancelledError("视频索引任务已取消")

    def _log_progress(
        self,
        stage: str,
        message: str,
        *,
        status_text: Optional[str] = None,
        force: bool = False,
    ):
        now = time.monotonic()
        marker = getattr(self, "_progress_marker", {})
        last = marker.get(stage, 0.0)
        if force or now - last >= 5.0:
            logger.info(message)
            marker[stage] = now
            self._progress_marker = marker
        if status_text:
            self._task_state.update(status_text=status_text)

    def _load_model(self):
        from services.memory_guard import InsufficientMemoryError, check_memory_for_allocation
        check_memory_for_allocation(
            "video_search_model",
            3_500_000_000 if ITOI_MODEL == "clip" else 400_000_000,
        )
        try:
            if ITOI_MODEL == "clip":
                self._load_clip()
            else:
                self._load_mobilenet()
        except InsufficientMemoryError:
            raise
        except Exception as exc:
            request = f"{CLIP_MODEL_NAME}/{CLIP_PRETRAINED}" if ITOI_MODEL == "clip" else "MobileNetV3"
            self._clip_model = self._clip_preprocess = self._torch_model = self._transform = None
            self._model_type = None
            self._embedding_dim = 0
            raise VideoModelUnavailable(f"无法加载配置的视频检索模型 {request}；未改写已保存索引。") from exc

    def _encoder_signature(self) -> str:
        remote_sig = getattr(self, "_remote_encoder_signature", None)
        if remote_sig:
            return str(remote_sig)
        if self._model_type == "clip":
            return f"clip:{CLIP_MODEL_NAME}:{CLIP_PRETRAINED}:fp32"
        if self._model_type == "torch":
            return "torch:mobilenet_v3_small:047dcff4:fp32"
        raise VideoModelUnavailable("未加载视频检索模型")

    def _load_clip(self):
        import torch
        from services.local_clip import create_clip_with_transforms

        if isinstance(self._device, str):
            self._device = torch.device(self._device)
        model, _, preprocess = create_clip_with_transforms(CLIP_MODEL_NAME, CLIP_PRETRAINED)
        model = model.to(self._device).eval()
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224, device=self._device)
            out = model.encode_image(dummy)
        self._clip_model = model
        self._clip_preprocess = preprocess
        self._embedding_dim = out.shape[1]
        self._model_type = "clip"

    def _load_mobilenet(self):
        import torch
        import torchvision.models as models
        import torchvision.transforms as transforms

        if isinstance(self._device, str):
            self._device = torch.device(self._device)
        model = models.mobilenet_v3_small(weights=None)
        weight_path = os.path.join(MODELS_DIR, "mobilenet_v3_small-047dcff4.pth")
        if os.path.exists(weight_path):
            state_dict = torch.load(
                weight_path, map_location=self._device, weights_only=True
            )
            model.load_state_dict(state_dict)
        else:
            model = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.DEFAULT
            )

        model.classifier = torch.nn.Identity()
        self._torch_model = model.to(self._device).eval()
        self._transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self._model_type = "torch"

        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224, device=self._device)
            out = self._torch_model(dummy)
            self._embedding_dim = out.shape[1]

    def _encode_pil(self, image) -> Optional[np.ndarray]:
        try:
            import torch

            if self._model_type == "clip":
                tensor = self._clip_preprocess(image).unsqueeze(0).to(self._device)
                with torch.no_grad():
                    features = self._clip_model.encode_image(tensor)
                    features = features / features.norm(dim=-1, keepdim=True)
                return features.cpu().numpy().flatten().astype(np.float32)

            tensor = self._transform(image).unsqueeze(0).to(self._device)
            with torch.no_grad():
                features = self._torch_model(tensor)
            return features.cpu().numpy().flatten().astype(np.float32)
        except Exception as exc:
            logger.debug("视频检索图片编码失败: %s", exc)
            return None

    def encode_query_bytes(self, content: bytes) -> Optional[np.ndarray]:
        import base64
        from PIL import Image
        from services import remote_compute as _rc

        if _rc.should_try_remote("video_search"):
            try:
                res = _rc.remote_infer_ai([content], ["search"])[0]
                sdata = res.get("search") or {}
                vec = np.frombuffer(base64.b64decode(sdata["embedding_b64"]), dtype=np.float32).copy()
                if vec.size > 0 and np.isfinite(vec).all():
                    self._embedding_dim = int(vec.size)
                    return vec
            except _rc.RemoteComputeUnavailable:
                if _rc.is_remote_only("video_search"):
                    raise
                logger.warning("远程视频检索节点不可用，降级本地编码查询图")
                if self._clip_model is None and self._torch_model is None:
                    self._load_model()
            except Exception as exc:
                if _rc.is_remote_only("video_search"):
                    raise
                logger.debug("远程视频查询图编码失败，降级本地: %s", exc)
                if self._clip_model is None and self._torch_model is None:
                    self._load_model()

        if self._clip_model is None and self._torch_model is None:
            self._load_model()
        with Image.open(io.BytesIO(content)) as raw_image:
            image = raw_image.convert("RGB")
            try:
                return self._encode_pil(image)
            finally:
                image.close()

    def encode_frame(self, frame_bgr) -> Optional[np.ndarray]:
        from PIL import Image
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        return self._encode_pil(image)

    def _preprocess_frame_for_batch(self, frame_bgr):
        from PIL import Image
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        if self._model_type == "clip":
            return self._clip_preprocess(image)
        return self._transform(image)

    def encode_frame_batch(self, frames_bgr: list) -> list[Optional[np.ndarray]]:
        if not frames_bgr:
            return []

        num_workers = min(len(frames_bgr), _frame_preprocess_workers())
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            tensors = list(executor.map(self._preprocess_frame_for_batch, frames_bgr))
        return self._encode_preprocessed_batch(tensors)

    def _encode_preprocessed_batch(self, tensors) -> list[Optional[np.ndarray]]:
        import torch

        batch_tensor = torch.stack(tensors).to(self._device)
        with torch.no_grad():
            if self._model_type == "clip":
                features = self._clip_model.encode_image(batch_tensor)
                features = features / features.norm(dim=-1, keepdim=True)
            else:
                features = self._torch_model(batch_tensor)

        features_np = features.cpu().numpy().astype(np.float32)
        return [feature for feature in features_np]

    @staticmethod
    def _index_kind(index) -> str | None:
        if index is None:
            return None
        return "hnsw_l2" if hasattr(index, "hnsw") else "flat_ip"

    def _build_faiss_index(self, features: np.ndarray):
        import faiss

        n, dim = features.shape
        if n >= HNSW_THRESHOLD:
            index = faiss.IndexHNSWFlat(dim, HNSW_M)
            index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
            index.hnsw.efSearch = HNSW_EF_SEARCH
        else:
            index = faiss.IndexFlatIP(dim)

        faiss.normalize_L2(features)
        index.add(features)
        return index

    def _set_index_snapshot(self, index, records):
        with self._index_lock:
            self.index = index
            self.frame_records = records
            self._index_type = self._index_kind(index)

    def _disk_persistence_enabled(self) -> bool:
        p = getattr(self, "parquet_path", None)
        if not p or p == "unused":
            return False
        parent = os.path.dirname(str(p))
        return parent not in ("", "unused")

    def _staging_db_path(self) -> str:
        return f"{self.parquet_path}.staging.sqlite"

    def _failures_json_path(self) -> str:
        return f"{self.parquet_path}.failures.json"

    def _get_hdd_semaphore(self) -> threading.Semaphore:
        sem = getattr(self, "_hdd_stream_sem", None)
        if sem is None:
            sem = threading.Semaphore(2)
            self._hdd_stream_sem = sem
        return sem

    def _get_local_infer_lock(self) -> threading.Lock:
        lock = getattr(self, "_local_infer_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._local_infer_lock = lock
        return lock

    def _try_encoder_signature(self) -> str | None:
        try:
            return self._encoder_signature()
        except Exception:
            return None

    def _load_failures_map(self) -> dict[str, dict]:
        if not self._disk_persistence_enabled():
            return {}
        fpath = self._failures_json_path()
        if not os.path.isfile(fpath):
            return {}
        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            raw = payload.get("failures") if isinstance(payload, dict) and "failures" in payload else payload
            if not isinstance(raw, dict):
                return {}
            return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
        except Exception:
            return {}

    def _save_failures_map(self, failures: dict[str, dict]) -> None:
        if not self._disk_persistence_enabled():
            return
        fpath = self._failures_json_path()
        parent = os.path.dirname(os.path.abspath(fpath))
        os.makedirs(parent, exist_ok=True)
        payload = {"version": 1, "failures": failures}
        fd, tmp_path = tempfile.mkstemp(prefix=".video-failures-", suffix=".json.tmp", dir=parent)
        os.close(fd)
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, fpath)
        finally:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass

    def _resolve_read_parquet_path(self) -> str:
        if os.path.isfile(self.parquet_path):
            return self.parquet_path
        if self.parquet_path == VIDEO_SEARCH_PARQUET_PATH:
            for cand in _LEGACY_VIDEO_PARQUET_CANDIDATES:
                if os.path.isfile(cand):
                    return cand
        return self.parquet_path

    def _read_parquet_table_dict(self) -> dict[str, list] | None:
        read_path = self._resolve_read_parquet_path()
        if not os.path.isfile(read_path):
            return None
        try:
            import pyarrow.parquet as pq
            table = pq.read_table(read_path)
            if table.num_rows == 0:
                return None
            return table.to_pydict()
        except ImportError:
            import pandas as pd
            df = pd.read_parquet(read_path)
            if df.empty:
                return None
            return {col: df[col].tolist() for col in df.columns}

    def _load_existing_parquet_by_video(self, expected_sig: str | None) -> dict[str, tuple[tuple[int, int] | None, list[dict]]]:
        """Load unchanged video frame records directly from existing Parquet without re-encoding."""
        read_path = self._resolve_read_parquet_path()
        if not self._disk_persistence_enabled() or not os.path.isfile(read_path):
            return {}
        try:
            cols = self._read_parquet_table_dict()
        except Exception as exc:
            logger.debug("读取既有视频 Parquet 跳过增量复用: %s", exc)
            return {}
        if not cols or "encoder_signature" not in cols:
            return {}
        sigs = cols.get("encoder_signature") or []
        if not sigs:
            return {}
        first_sig = str(sigs[0] or "")
        if not first_sig or any(str(s or "") != first_sig for s in sigs):
            return {}
        if expected_sig and first_sig != expected_sig:
            return {}

        vpaths = cols.get("video_path") or []
        tsecs = cols.get("timestamp_sec") or []
        fvecs = cols.get("feature_vector") or []
        sizes = cols.get("source_size") or [None] * len(vpaths)
        mtimes = cols.get("source_mtime_ns") or [None] * len(vpaths)

        grouped: dict[str, tuple[tuple[int, int] | None, list[dict]]] = {}
        inferred_dim = 0
        for vpath, ts, fvec, sz, mt in zip(vpaths, tsecs, fvecs, sizes, mtimes):
            if vpath is None or fvec is None or ts is None:
                continue
            raw_bytes = bytes(fvec) if isinstance(fvec, (bytes, bytearray, memoryview)) else np.asarray(fvec, dtype=np.float32).tobytes()
            if len(raw_bytes) % 4 != 0 or len(raw_bytes) == 0:
                return {}
            dim = len(raw_bytes) // 4
            if inferred_dim == 0:
                inferred_dim = dim
            elif dim != inferred_dim:
                return {}
            stamp = (int(sz), int(mt)) if (sz is not None and mt is not None and sz == sz and mt == mt) else None
            rec = {
                "video_path": str(vpath),
                "timestamp_sec": float(ts),
                "feature_vector": raw_bytes,
            }
            if stamp is not None:
                rec["source_stamp"] = stamp
            existing_entry = grouped.get(str(vpath))
            if existing_entry is None:
                grouped[str(vpath)] = (stamp, [rec])
            else:
                existing_entry[1].append(rec)

        if inferred_dim > 0 and self._embedding_dim <= 0:
            self._embedding_dim = inferred_dim
        if first_sig and not expected_sig and not getattr(self, "_remote_encoder_signature", None):
            self._remote_encoder_signature = first_sig
        return grouped

    def release_index(self):
        """释放常驻内存的视频索引与帧记录以回收 RAM（下次搜视频时按需重新加载）。"""
        from services.memory_guard import trim_process_memory, unregister_resident
        with self._index_lock:
            self.index = None
            self.frame_records = []
            self._index_type = None
        self._initialized = False
        unregister_resident("video_search_index")
        trim_process_memory()

    def _load_index_from_parquet(self):
        from services.memory_guard import InsufficientMemoryError, check_memory_for_file, register_resident
        parquet_path = self._resolve_read_parquet_path()
        try:
            check_memory_for_file("video_search_index", parquet_path, multiplier=2.0)
        except InsufficientMemoryError as exc:
            if parquet_path and os.path.isfile(parquet_path):
                with self._index_lock:
                    self.index = None
                    self.frame_records = []
                    self._index_type = "parquet_streaming"
                    self._streaming_parquet_path = parquet_path
                logger.warning(
                    "内存受限，以图搜视频自动切换为低内存流式分块 Parquet 检索模式 (%s): %s",
                    os.path.basename(parquet_path), exc,
                )
                return
            raise
        cols = self._read_parquet_table_dict()
        if not cols:
            return
        expected_sig = self._encoder_signature()
        sigs = cols.get("encoder_signature")
        if not sigs or not all(s is not None and str(s) == expected_sig for s in sigs):
            # Older files only had "clip"/"torch", not an exact model identity.
            # Leave them intact until a successful build (no same-dim mixing).
            logger.warning("旧视频索引与当前编码器身份不同或无确切签名；保留原文件，需先更新索引")
            return
        raw_vecs = cols["feature_vector"]
        features = np.vstack([
            np.frombuffer(value, dtype=np.float32)
            if isinstance(value, (bytes, bytearray, memoryview))
            else np.asarray(value, dtype=np.float32)
            for value in raw_vecs
        ]).astype("float32")
        if (self._embedding_dim > 0 and features.shape[1] != self._embedding_dim) or (
            not np.isfinite(features).all() or not np.any(features != 0, axis=1).all()
        ):
            logger.warning("视频索引向量与当前编码器维度不符或非有限；保留原文件，需先更新索引")
            return
        if self._embedding_dim <= 0:
            self._embedding_dim = int(features.shape[1])

        vpaths = cols["video_path"]
        tsecs = cols["timestamp_sec"]
        sizes = cols.get("source_size")
        mtimes = cols.get("source_mtime_ns")
        records = []
        for idx, (vp, ts, fv) in enumerate(zip(vpaths, tsecs, raw_vecs)):
            rec = {
                "video_path": vp,
                "timestamp_sec": float(ts),
                "feature_vector": bytes(fv) if isinstance(fv, (bytes, bytearray, memoryview)) else np.asarray(fv, dtype=np.float32).tobytes(),
            }
            if sizes is not None and mtimes is not None:
                sz, mt = sizes[idx], mtimes[idx]
                if sz is not None and mt is not None and sz == sz and mt == mt:
                    rec["source_stamp"] = (int(sz), int(mt))
            records.append(rec)
        self._streaming_parquet_path = None
        self._set_index_snapshot(self._build_faiss_index(features), records)
        try:
            est_bytes = os.path.getsize(parquet_path) * 2
        except OSError:
            est_bytes = int(features.nbytes * 2)
        register_resident("video_search_index", self.release_index, estimated_bytes=est_bytes)

    def _save_records_to_parquet(self, records):
        """Publish the fully prepared index records with a same-directory replace."""
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq

        parent = os.path.dirname(os.path.abspath(self.parquet_path))
        os.makedirs(parent, exist_ok=True)
        now = datetime.now()
        table = pa.table({
            "video_path": pa.array([record["video_path"] for record in records], type=pa.string()),
            "timestamp_sec": pa.array([float(record["timestamp_sec"]) for record in records], type=pa.float64()),
            "feature_vector": pa.array([record["feature_vector"] for record in records], type=pa.binary()),
            "model_name": pa.array([self._model_type] * len(records), type=pa.string()),
            "encoder_signature": pa.array([self._encoder_signature()] * len(records), type=pa.string()),
            "created_time": pa.array([now] * len(records), type=pa.timestamp('us')),
            "source_size": pa.array([r.get("source_stamp", (None, None))[0] for r in records], type=pa.int64()),
            "source_mtime_ns": pa.array([r.get("source_stamp", (None, None))[1] for r in records], type=pa.int64()),
        })
        fd, temporary = tempfile.mkstemp(prefix='.video-index-', suffix='.parquet.tmp', dir=parent)
        os.close(fd)
        try:
            pq.write_table(table, temporary)
            with open(temporary, 'r+b') as staged:
                os.fsync(staged.fileno())
            self._check_cancelled()
            os.replace(temporary, self.parquet_path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def _publish_index(self, index, records):
        # Disk failure cannot expose a new in-memory index or wipe the old file.
        self._check_cancelled()
        self._save_records_to_parquet(records)
        self._set_index_snapshot(index, records)


    def _frame_signature(self, frame_bgr) -> np.ndarray:
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        sig = resized.astype(np.float32).reshape(-1)
        norm = np.linalg.norm(sig)
        if norm == 0:
            return sig
        return sig / norm

    def _looks_like_new_shot(
        self,
        prev_signature: np.ndarray | None,
        current_signature: np.ndarray,
        threshold: float = 0.22,
    ) -> bool:
        if prev_signature is None:
            return False
        similarity = float(np.dot(prev_signature, current_signature))
        return similarity < (1.0 - threshold)

    def _should_keep_frame(
        self,
        last_signature: np.ndarray | None,
        current_signature: np.ndarray,
        last_timestamp: float | None,
        timestamp: float,
    ) -> bool:
        if last_signature is None or last_timestamp is None:
            return True
        if timestamp - last_timestamp >= 1.5:
            return True
        similarity = float(np.dot(last_signature, current_signature))
        return similarity < 0.992

    def _read_frame_at(self, capture, timestamp_sec: float):
        import cv2

        capture.set(cv2.CAP_PROP_POS_MSEC, max(timestamp_sec, 0.0) * 1000.0)
        ok, frame = capture.read()
        if not ok or frame is None:
            return None
        return frame

    def _iter_frames_at_timestamps(
        self,
        video_path: str,
        timestamps: list[float],
        fps: float,
        frame_count: int,
        *,
        read_ahead: bool = False,
    ):
        events = self._iter_frame_read_events(video_path, timestamps, fps, frame_count)
        if read_ahead:
            events = _prefetch_frame_read_events(events)
        with closing(events):
            for event in events:
                if event is None:
                    # Keep the cancellation point for every attempted timestamp,
                    # even a failed read. Prefetch itself cannot advance progress.
                    self._check_cancelled()
                else:
                    yield event

    def _iter_frame_read_events(
        self, video_path: str, timestamps: list[float], fps: float, frame_count: int
    ):
        import cv2

        capture = cv2.VideoCapture(video_path)
        try:
            if not capture.isOpened():
                logger.warning("无法顺序读取视频: %s", video_path)
                return

            max_frame_index = max(int(frame_count) - 1, 0)
            current_index = -1
            for timestamp in timestamps:
                yield None  # Coordinator cancellation checkpoint before this read.
                target_index = int(round(max(timestamp, 0.0) * fps)) if fps > 0 else 0
                target_index = max(0, min(target_index, max_frame_index))

                if target_index < current_index:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, target_index)
                    current_index = target_index - 1

                while current_index + 1 < target_index:
                    if not capture.grab():
                        return
                    current_index += 1

                ok, frame = capture.read()
                if not ok or frame is None:
                    continue
                current_index = target_index
                yield timestamp, frame
        finally:
            capture.release()

    def _collect_candidate_timestamps(self, video_path: str) -> tuple[list[float], dict]:
        import cv2

        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            logger.warning("无法打开视频: %s", video_path)
            capture.release()
            return [], {}

        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        metadata = {
            "duration_sec": float(duration),
            "fps": float(fps),
            "frame_count": int(frame_count),
            "width": width,
            "height": height,
        }
        if duration <= 0:
            capture.release()
            return [0.0], metadata

        fixed_points = {
            _round_time(min(sec, duration))
            for sec in np.arange(0, duration + 0.0001, 1.0)
        }
        probe_points = np.arange(0, duration + 0.0001, 0.25)
        probe_total = len(probe_points)
        self._task_state.update(
            stage="collecting_candidates",
            candidate_done=0,
            candidate_total=probe_total,
            status_text=(
                f"收集候选帧中... {os.path.basename(video_path)} "
                f"(0/{probe_total})"
            ),
        )

        capture.release()

        shot_points = set()
        prev_signature = None
        last_shot_ts = -999.0
        for idx, (timestamp, frame) in enumerate(
            self._iter_frames_at_timestamps(
                video_path,
                [float(item) for item in probe_points],
                fps,
                int(frame_count),
            ),
            start=1,
        ):
            if frame is None:
                self._task_state.update(candidate_done=idx)
                continue
            signature = self._frame_signature(frame)
            if (
                self._looks_like_new_shot(prev_signature, signature)
                and timestamp - last_shot_ts >= 0.4
            ):
                shot_points.add(_round_time(float(timestamp)))
                last_shot_ts = float(timestamp)
            prev_signature = signature
            self._task_state.update(candidate_done=idx)
            if idx == probe_total or idx % 200 == 0:
                self._log_progress(
                    "collecting_candidates",
                    (
                        "视频候选点收集中: %s [%d/%d, %.1f%%]"
                        % (
                            os.path.basename(video_path),
                            idx,
                            probe_total,
                            idx / probe_total * 100 if probe_total else 0,
                        )
                    ),
                    status_text=(
                        f"收集候选帧中... {os.path.basename(video_path)} "
                        f"({idx}/{probe_total})"
                    ),
                    force=idx == probe_total,
                )

        merged = sorted(fixed_points | shot_points)
        normalized = []
        for timestamp in merged:
            if normalized and abs(timestamp - normalized[-1]) < 0.2:
                continue
            normalized.append(timestamp)
        self._task_state.update(
            candidate_done=probe_total,
            candidate_total=probe_total,
            encoded_total=len(normalized),
            segments_merged=max(0, len(merged) - len(normalized)),
        )
        logger.info(
            "视频候选点收集完成: %s -> probe=%d, fixed=%d, shot=%d, merged=%d, dedup=%d",
            video_path,
            probe_total,
            len(fixed_points),
            len(shot_points),
            len(merged),
            len(normalized),
        )
        return normalized, metadata

    def _warm_or_gate_hdd_remote_index(self, _rc, video_path: str, remote_spec: dict) -> dict:
        """Gate local HDD reads with Semaphore(2) while allowing multi-GPU workers to encode concurrently."""
        sem = self._get_hdd_semaphore()
        warm_cap = 256 * 1024 * 1024
        file_size = -1
        try:
            if os.path.isfile(video_path):
                file_size = os.path.getsize(video_path)
        except OSError:
            file_size = -1

        if file_size > warm_cap:
            with sem:
                return _rc.remote_index_video(video_path, model_spec=remote_spec)

        if file_size > 0:
            with sem:
                try:
                    with open(video_path, "rb") as fh:
                        while fh.read(1024 * 1024):
                            self._check_cancelled()
                except OSError:
                    pass
        return _rc.remote_index_video(video_path, model_spec=remote_spec)

    def _extract_video_records(self, video_path: str) -> list[dict]:
        import base64

        try:
            from services import remote_compute as _rc
            try_remote = _rc.should_try_remote("video_search")
        except Exception:
            _rc = None
            try_remote = False

        if try_remote and _rc is not None:
            video_name = os.path.basename(video_path)
            try:
                self._task_state.update(
                    stage="encoding_frames",
                    status_text=f"远程算力解析并编码视频中... {video_name}",
                )
                remote_spec = {**_rc.current_search_model_spec(), "precision": "fp32"}
                remote_res = self._warm_or_gate_hdd_remote_index(_rc, video_path, remote_spec)
                dim = int(remote_res.get("dimension") or 0)
                if dim <= 0:
                    raise ValueError("远程视频索引返回维度无效")
                with self._init_lock if hasattr(self, "_init_lock") else self._get_local_infer_lock():
                    self._embedding_dim = dim
                    sig = str(remote_res.get("encoder_signature") or "").strip()
                    if sig:
                        self._remote_encoder_signature = sig
                records = []
                for row in remote_res.get("records") or []:
                    vec_bytes = base64.b64decode(row["vector_b64"])
                    records.append({
                        "video_path": video_path,
                        "timestamp_sec": float(row["timestamp_sec"]),
                        "feature_vector": vec_bytes,
                    })
                self._task_state.update(
                    encoded_done=len(records),
                    encoded_total=len(records),
                    saved_records=len(records),
                    status_text=f"远程视频编码完成: {video_name}（保留 {len(records)} 帧）",
                )
                logger.info("远程视频索引完成: %s -> 保留 %d 帧 (dim=%d)", video_path, len(records), dim)
                return records
            except _rc.RemoteComputeUnavailable:
                if _rc.is_remote_only("video_search"):
                    raise
                logger.warning("远程视频索引节点不可用，自动降级本地抽帧编码: %s", video_name)

        with self._get_local_infer_lock():
            if getattr(self, "_clip_model", None) is None and getattr(self, "_torch_model", None) is None:
                if hasattr(self, "_initialized") or getattr(self, "_embedding_dim", 0) <= 0:
                    self._load_model()
        candidate_timestamps, metadata = self._collect_candidate_timestamps(video_path)
        if not candidate_timestamps:
            return []

        duration = metadata.get("duration_sec", 0.0)
        fps = metadata.get("fps", 0.0)
        width = metadata.get("width", 0)
        height = metadata.get("height", 0)
        frame_count = metadata.get("frame_count", 0)
        total_candidates = len(candidate_timestamps)
        video_name = os.path.basename(video_path)
        start_time = time.monotonic()
        self._task_state.update(
            stage="encoding_frames",
            encoded_done=0,
            encoded_total=total_candidates,
            status_text=f"编码视频帧中... {video_name} (0/{total_candidates})",
        )
        logger.info(
            "开始处理视频索引: %s [时长=%.1fs, fps=%.3f, 分辨率=%dx%d, 候选点=%d]",
            video_path,
            duration,
            fps,
            width,
            height,
            total_candidates,
        )

        records = []
        pending_batch: list[tuple[float, object]] = []
        last_signature = None
        last_timestamp = None
        prepare_pool = None
        device_type = getattr(self._device, "type", str(self._device or "cpu"))
        use_pipeline = _frame_pipeline_enabled(device_type)

        def _flush_pending(batch_end_index: int):
            if not pending_batch:
                return
            if prepare_pool is None:
                vectors = self.encode_frame_batch([frame for _, frame in pending_batch])
            else:
                # Workers only transform CPU data. Await in timestamp order and
                # let the coordinator alone run inference and publish records.
                tensors = [future.result() for _, future in pending_batch]
                vectors = self._encode_preprocessed_batch(tensors)
            if len(vectors) != len(pending_batch):
                raise ValueError("模型返回帧数量不一致")
            for (timestamp_value, _), vector in zip(pending_batch, vectors):
                if vector is None:
                    continue
                vector = np.asarray(vector, dtype=np.float32)
                if (vector.shape != (self._embedding_dim,) or not np.isfinite(vector).all()
                        or not np.any(vector != 0)):
                    raise ValueError("无效视频帧向量（维度、有限性或零向量）")
                records.append(
                    {
                        "video_path": video_path,
                        "timestamp_sec": float(timestamp_value),
                        "feature_vector": vector.tobytes(),
                    }
                )
            pending_batch.clear()
            self._task_state.update(
                encoded_done=batch_end_index,
                saved_records=len(records),
                status_text=(
                    f"编码视频帧中... {video_name} "
                    f"({batch_end_index}/{total_candidates}, 保留 {len(records)} 帧)"
                ),
            )
            if batch_end_index == total_candidates or batch_end_index % 50 == 0:
                current_time = candidate_timestamps[min(batch_end_index - 1, total_candidates - 1)]
                self._log_progress(
                    "encoding_frames",
                    (
                        "视频帧编码中: %s [%d/%d, %.1f%%, 当前=%.1fs, 保留=%d]"
                        % (
                            video_name,
                            batch_end_index,
                            total_candidates,
                            batch_end_index / total_candidates * 100 if total_candidates else 0,
                            current_time,
                            len(records),
                        )
                    ),
                    status_text=(
                        f"编码视频帧中... {video_name} "
                        f"({batch_end_index}/{total_candidates}, 保留 {len(records)} 帧)"
                    ),
                    force=batch_end_index == total_candidates,
                )

        with ExitStack() as stack:
            if use_pipeline:
                # Reuse the bounded pool across batches of this video. There
                # are never more than 32 submitted transforms at a time.
                prepare_pool = ThreadPoolExecutor(
                    max_workers=_frame_preprocess_workers(),
                    thread_name_prefix="video-frame-preprocess",
                )
                stack.callback(prepare_pool.shutdown, wait=True, cancel_futures=True)
            frames = self._iter_frames_at_timestamps(
                video_path,
                candidate_timestamps,
                fps,
                int(frame_count),
                read_ahead=use_pipeline,
            )
            stack.enter_context(closing(frames))
            for idx, (timestamp, frame) in enumerate(frames, start=1):
                self._check_cancelled()
                if frame is None:
                    self._task_state.update(encoded_done=idx)
                    continue
                signature = self._frame_signature(frame)
                if not self._should_keep_frame(
                    last_signature, signature, last_timestamp, timestamp
                ):
                    self._task_state.update(encoded_done=idx)
                    continue
                prepared = (
                    prepare_pool.submit(self._preprocess_frame_for_batch, frame)
                    if prepare_pool is not None else frame
                )
                pending_batch.append((timestamp, prepared))
                last_signature = signature
                last_timestamp = float(timestamp)
                if len(pending_batch) >= 32:
                    _flush_pending(idx)

            # Finish in-flight inference, but never publish a cancelled result.
            self._check_cancelled()
            _flush_pending(total_candidates)
        elapsed = max(time.monotonic() - start_time, 0.001)
        logger.info(
            "视频索引抽帧完成: %s -> 保留 %d 帧, 候选 %d, 耗时 %.1fs, 吞吐 %.2f 候选/s",
            video_path,
            len(records),
            total_candidates,
            elapsed,
            total_candidates / elapsed,
        )
        return records

    @staticmethod
    def _source_stamp(path):
        try:
            stat = os.stat(path)
        except OSError:
            return None
        return stat.st_size, stat.st_mtime_ns

    @staticmethod
    def _rel_slash_under_source(path: str) -> str | None:
        try:
            import config as _cfg
            src = (getattr(_cfg, "SOURCE_DIR", "") or "").replace("\\", "/").rstrip("/")
        except Exception:
            src = ""
        norm = str(path or "").replace("\\", "/")
        if src and norm.lower().startswith(src.lower() + "/"):
            return norm[len(src) + 1 :]
        return None

    @classmethod
    def _find_cross_os_key(cls, target_path: str, mapping: dict) -> str | None:
        if target_path in mapping:
            return target_path
        rel_slash = cls._rel_slash_under_source(target_path)
        if not rel_slash:
            return None
        suffix = "/" + rel_slash
        for k in mapping:
            ks = str(k).replace("\\", "/")
            if ks == rel_slash or ks.endswith(suffix):
                return k
        return None

    def has_changed_sources(self, paths):
        paths = list(dict.fromkeys(paths))
        stamps = {}
        with self._index_lock:
            for record in self.frame_records:
                vp = record["video_path"]
                if vp not in stamps:
                    stamps[vp] = record.get("source_stamp")
        failures_map = self._load_failures_map()
        for path in paths:
            current_stamp = self._source_stamp(path)
            matched_key = self._find_cross_os_key(path, stamps)
            if matched_key is not None:
                if stamps[matched_key] is None or current_stamp != stamps[matched_key]:
                    return True
                continue
            f_key = self._find_cross_os_key(path, failures_map)
            failed_entry = failures_map.get(f_key) if f_key is not None else None
            if failed_entry and current_stamp is not None:
                if (failed_entry.get("size"), failed_entry.get("mtime_ns")) == current_stamp:
                    continue
            return True
        return False

    def build_index(self, video_paths: Iterable[str], progress_callback=None, *, force: bool = False):
        return self._build_or_append(video_paths, append=False, progress_callback=progress_callback, force=force)

    def incremental_update(self, new_video_paths: Iterable[str]):
        return self._build_or_append(new_video_paths, append=True, force=False)

    def _validate_extracted_records(self, records: list[dict], stamp) -> list[dict]:
        if not records:
            raise ValueError("没有可解码并编码的有效视频帧")
        validated = []
        for record in records:
            rec = dict(record)
            if stamp is not None:
                rec["source_stamp"] = stamp
            features = np.frombuffer(rec["feature_vector"], dtype=np.float32)
            if (
                features.shape != (self._embedding_dim,)
                or not np.isfinite(features).all()
                or not np.any(features != 0)
                or not np.isfinite(rec["timestamp_sec"])
                or rec["timestamp_sec"] < 0
            ):
                raise ValueError("无效视频帧向量或时间戳")
            validated.append(rec)
        return validated

    def _build_or_append(self, video_paths, *, append, progress_callback=None, force: bool = False):
        """Build or incrementally update video search index with WAL staging, corrupt-video isolation, and multi-GPU dispatch."""
        paths = list(dict.fromkeys(os.fspath(path) for path in video_paths))
        total = len(paths)
        report = {
            "attempted": 0,
            "decoded": 0,
            "failed": 0,
            "skipped_corrupt": 0,
            "retained": 0,
            "resumed_from_stage": 0,
            "frames": 0,
            "published": False,
            "video_results": [],
        }
        self._progress_marker = {}
        self._task_state.update(
            stage="initializing",
            video_total=total,
            video_index=0,
            saved_records=0,
            status_text=f"准备处理 {total} 个视频...",
        )
        if not paths:
            self._task_state.update(result=report)
            return report

        persist_disk = self._disk_persistence_enabled()
        current_sig = self._try_encoder_signature()
        existing_by_video = (
            self._load_existing_parquet_by_video(current_sig)
            if (persist_disk and not force)
            else {}
        )
        if not existing_by_video and append and not force:
            with self._index_lock:
                for rec in self.frame_records:
                    vp = rec.get("video_path")
                    if vp:
                        st = rec.get("source_stamp")
                        entry = existing_by_video.get(vp)
                        if entry is None:
                            existing_by_video[vp] = (st, [dict(rec)])
                        else:
                            entry[1].append(dict(rec))

        failures_map = self._load_failures_map() if persist_disk else {}
        failures_dirty = False

        staging_store = _VideoStagingStore(self._staging_db_path()) if persist_disk else None
        staged_by_video = (
            staging_store.load_staged(self._try_encoder_signature())
            if (staging_store is not None and not force)
            else {}
        )

        # Pre-allocate ordered result slots so parallel remote dispatch keeps deterministic order.
        results_by_idx: list[dict] = [{"video_path": p, "frames": 0} for p in paths]
        report["video_results"] = results_by_idx
        records_by_idx: dict[int, list[dict]] = {}
        work_queue: list[tuple[int, str]] = []
        valid_video_count = 0

        for idx0, path in enumerate(paths):
            stamp = self._source_stamp(path)
            item = results_by_idx[idx0]

            # 1) Retain unchanged rows from existing Parquet / active snapshot (supports cross-OS DB copy)
            existing_key = self._find_cross_os_key(path, existing_by_video) if (not force and stamp is not None) else None
            if existing_key is not None:
                prev_stamp, prev_records = existing_by_video[existing_key]
                if prev_stamp is not None and prev_stamp == stamp and prev_records:
                    if existing_key != path:
                        prev_records = [{**r, "video_path": path} for r in prev_records]
                    records_by_idx[idx0] = prev_records
                    item.update(status="decoded", frames=len(prev_records), retained=True)
                    report["decoded"] += 1
                    report["retained"] += 1
                    report["frames"] += len(prev_records)
                    valid_video_count += 1
                    if path in failures_map:
                        failures_map.pop(path, None)
                        failures_dirty = True
                    continue

            # 2) Reuse already-staged video from <index_path>.staging.sqlite WAL checkpoint
            if not force and stamp is not None and path in staged_by_video:
                staged_entry = staged_by_video[path]
                if staged_entry["stamp"] == stamp and staged_entry["records"]:
                    if self._embedding_dim <= 0:
                        self._embedding_dim = int(staged_entry["embedding_dim"])
                    if not self._try_encoder_signature() and staged_entry.get("encoder_signature"):
                        self._remote_encoder_signature = staged_entry["encoder_signature"]
                    records_by_idx[idx0] = staged_entry["records"]
                    item.update(status="decoded", frames=len(staged_entry["records"]), resumed=True)
                    report["decoded"] += 1
                    report["resumed_from_stage"] += 1
                    report["frames"] += len(staged_entry["records"])
                    valid_video_count += 1
                    if path in failures_map:
                        failures_map.pop(path, None)
                        failures_dirty = True
                    continue

            # 3) On incremental_update (or non-force update), skip known unchanged corrupt videos
            if append and not force and stamp is not None and path in failures_map:
                f_entry = failures_map[path]
                if (f_entry.get("size"), f_entry.get("mtime_ns")) == stamp:
                    item.update(
                        status="skipped_corrupt",
                        error=str(f_entry.get("error") or "unchanged corrupt video"),
                    )
                    report["skipped_corrupt"] += 1
                    continue

            work_queue.append((idx0, path))

        pending_stage_commits: list[tuple] = []
        stage_commit_lock = threading.Lock()
        systemic_errors: list[BaseException] = []

        def _flush_stage_buffer(force_flush: bool = False) -> None:
            if staging_store is None:
                return
            to_write: list[tuple] = []
            with stage_commit_lock:
                if pending_stage_commits and (force_flush or len(pending_stage_commits) >= 8):
                    to_write = list(pending_stage_commits)
                    pending_stage_commits.clear()
            if to_write:
                staging_store.upsert_batch(to_write)

        def _process_single_video(idx0: int, path: str) -> tuple[int, str, object, list[dict] | None, BaseException | None]:
            self._check_cancelled()
            stamp = self._source_stamp(path)
            try:
                raw_records = self._extract_video_records(path)
                self._check_cancelled()
                if self._source_stamp(path) != stamp:
                    raise ValueError("视频在读取期间发生变化")
                validated = self._validate_extracted_records(raw_records, stamp)
                return (idx0, path, stamp, validated, None)
            except VideoIndexCancelledError as exc:
                return (idx0, path, stamp, None, exc)
            except BaseException as exc:
                return (idx0, path, stamp, None, exc)

        def _record_outcome(
            done_seq: int,
            idx0: int,
            path: str,
            stamp,
            validated: list[dict] | None,
            exc: BaseException | None,
        ) -> None:
            nonlocal valid_video_count, failures_dirty
            item = results_by_idx[idx0]
            report["attempted"] += 1
            if exc is not None:
                if isinstance(exc, VideoIndexCancelledError):
                    item["status"] = "cancelled"
                    raise exc
                if isinstance(exc, VideoModelUnavailable):
                    raise exc
                try:
                    from services import remote_compute as _rc
                    if isinstance(exc, _rc.RemoteComputeUnavailable) and _rc.is_remote_only("video_search"):
                        raise exc
                except ImportError:
                    pass
                report["failed"] += 1
                item.update(status="failed", error=str(exc))
                logger.warning("视频索引未能处理 %s: %s", path, exc)
                if isinstance(exc, (RuntimeError, MemoryError)):
                    systemic_errors.append(exc)
                elif stamp is not None:
                    failures_map[path] = {
                        "path": path,
                        "size": int(stamp[0]),
                        "mtime_ns": int(stamp[1]),
                        "error": str(exc),
                        "updated_at": time.time(),
                    }
                    failures_dirty = True
                if stamp is not None and not isinstance(exc, (RuntimeError, MemoryError)):
                    pass
                elif stamp is not None:
                    # Even if worker returned HTTP error on a single corrupt video, record failure stamp
                    failures_map[path] = {
                        "path": path,
                        "size": int(stamp[0]),
                        "mtime_ns": int(stamp[1]),
                        "error": str(exc),
                        "updated_at": time.time(),
                    }
                    failures_dirty = True
            else:
                assert validated is not None
                records_by_idx[idx0] = validated
                item.update(status="decoded", frames=len(validated))
                report["decoded"] += 1
                report["frames"] += len(validated)
                valid_video_count += 1
                if path in failures_map:
                    failures_map.pop(path, None)
                    failures_dirty = True
                if staging_store is not None and stamp is not None:
                    sig = self._try_encoder_signature() or "unknown"
                    with stage_commit_lock:
                        pending_stage_commits.append((
                            path,
                            stamp,
                            "decoded",
                            validated,
                            int(self._embedding_dim),
                            sig,
                            "",
                        ))
                    _flush_stage_buffer(force_flush=False)

            completed_so_far = (total - len(work_queue)) + done_seq
            self._task_state.update(
                video_index=completed_so_far,
                current_video=path,
                attempted=report["attempted"],
                decoded=report["decoded"],
                failed=report["failed"],
                frames=report["frames"],
            )
            if progress_callback:
                progress_callback(completed_so_far, total)

        remote_parallel_workers = 1
        try:
            from services import remote_compute as _rc
            if _rc.should_try_remote("video_search") and len(work_queue) > 1:
                pipe = _rc.get_remote_pipeline_settings("video_search")
                remote_parallel_workers = min(8, max(2, int(pipe.get("concurrency", 4))))
        except Exception:
            remote_parallel_workers = 1

        try:
            if remote_parallel_workers > 1:
                logger.info(
                    "启动多节点并行视频检索编码: 待编码=%d, 并发=%d, HDD流控=Semaphore(2)",
                    len(work_queue),
                    remote_parallel_workers,
                )
                done_seq = 0
                with ThreadPoolExecutor(
                    max_workers=remote_parallel_workers,
                    thread_name_prefix="video-remote-dispatch",
                ) as pool:
                    in_flight = {}
                    work_iter = iter(work_queue)
                    while True:
                        while len(in_flight) < remote_parallel_workers:
                            if self._task_state.is_cancel_requested():
                                break
                            nxt = next(work_iter, None)
                            if nxt is None:
                                break
                            fut = pool.submit(_process_single_video, nxt[0], nxt[1])
                            in_flight[fut] = nxt
                        if not in_flight:
                            break
                        for fut in as_completed(list(in_flight.keys())):
                            in_flight.pop(fut, None)
                            idx0, path, stamp, validated, exc = fut.result()
                            done_seq += 1
                            try:
                                _record_outcome(done_seq, idx0, path, stamp, validated, exc)
                            except BaseException:
                                for other in in_flight:
                                    other.cancel()
                                raise
                            break
            else:
                for done_seq, (idx0, path) in enumerate(work_queue, start=1):
                    self._check_cancelled()
                    overall_idx = idx0 + 1
                    self._task_state.update(
                        video_index=overall_idx,
                        current_video=path,
                        candidate_done=0,
                        candidate_total=0,
                        encoded_done=0,
                        encoded_total=0,
                        segments_merged=0,
                        attempted=report["attempted"] + 1,
                        status_text=f"开始处理视频 {overall_idx}/{total}: {os.path.basename(path)}",
                    )
                    _, _, stamp, validated, exc = _process_single_video(idx0, path)
                    _record_outcome(done_seq, idx0, path, stamp, validated, exc)

            _flush_stage_buffer(force_flush=True)
            if failures_dirty:
                self._save_failures_map(failures_map)

            self._check_cancelled()

            ordered_new_or_retained = []
            for idx0 in range(len(paths)):
                if idx0 in records_by_idx:
                    ordered_new_or_retained.extend(records_by_idx[idx0])

            # Base records when append=True (incremental_update of subset of videos)
            target_path_set = set(paths)
            base_records: list[dict] = []
            pure_append_onto_active = False
            if append:
                with self._index_lock:
                    active_records = list(self.frame_records)
                    previous_index = self.index
                if active_records:
                    overlapping = any(r.get("video_path") in target_path_set for r in active_records)
                    base_records = [r for r in active_records if r.get("video_path") not in target_path_set]
                    pure_append_onto_active = (
                        previous_index is not None
                        and not overlapping
                        and report["retained"] == 0
                        and bool(ordered_new_or_retained)
                    )
                elif existing_by_video:
                    for vp, (_st, recs) in existing_by_video.items():
                        if vp not in target_path_set:
                            base_records.extend(recs)

            all_records = base_records + ordered_new_or_retained

            if valid_video_count == 0 and not all_records:
                if systemic_errors:
                    first_err = systemic_errors[0]
                    raise RuntimeError(
                        f"{report['failed']}/{total} 个视频索引失败，旧索引未改写：{first_err}"
                    ) from first_err
                return report

            if not ordered_new_or_retained and append and base_records:
                # Only unchanged corrupt videos were seen during incremental_update; active index stays valid.
                return report

            self._task_state.update(
                stage="building_faiss",
                status_text=f"正在构建向量索引... 共 {len(all_records)} 帧",
            )
            if pure_append_onto_active:
                import faiss

                new_vectors = np.vstack([
                    np.frombuffer(row["feature_vector"], dtype=np.float32)
                    for row in ordered_new_or_retained
                ])
                faiss.normalize_L2(new_vectors)
                new_index = faiss.clone_index(previous_index)
                new_index.add(new_vectors)
            else:
                vectors = np.vstack([
                    np.frombuffer(row["feature_vector"], dtype=np.float32)
                    for row in all_records
                ])
                new_index = self._build_faiss_index(vectors)

            self._task_state.update(
                stage="saving_parquet",
                status_text=f"正在保存 parquet... 共 {len(all_records)} 帧",
            )
            self._publish_index(new_index, all_records)
            if staging_store is not None:
                staging_store.purge()
                staging_store = None
            report["published"] = True
            self._task_state.update(saved_records=len(all_records))
            return report
        finally:
            try:
                _flush_stage_buffer(force_flush=True)
            except Exception:
                pass
            if failures_dirty:
                try:
                    self._save_failures_map(failures_map)
                except Exception:
                    pass
            if staging_store is not None:
                staging_store.close()
            self._task_state.update(result=report)

    def replace_path_prefix(self, old_prefix: str, new_prefix: str) -> int:
        with self._index_lock:
            index, records = self.index, self.frame_records
        changed = 0
        new_records = []
        for record in records:
            path = record["video_path"]
            if path.startswith(old_prefix):
                record = {**record, "video_path": new_prefix + path[len(old_prefix):]}
                changed += 1
            new_records.append(record)
        if changed:
            self._publish_index(index, new_records)
        return changed

    def search_frames(
        self,
        query_content: bytes,
        top_k: int = 200,
        threshold: float | None = None,
    ) -> list[dict]:
        if threshold is None:
            threshold = SIMILARITY_THRESHOLD

        with self._index_lock:
            index, frame_records, index_type = self.index, self.frame_records, self._index_type
            streaming_path = getattr(self, "_streaming_parquet_path", None)
        if (index is None or index.ntotal == 0) and not streaming_path:
            return []

        query_vec = self.encode_query_bytes(query_content)
        if query_vec is None:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm

        if (index is None or index.ntotal == 0) and streaming_path:
            return self._search_frames_parquet_streaming(
                q, streaming_path, top_k=top_k, threshold=threshold
            )

        import faiss
        from services.memory_guard import touch_resident
        touch_resident("video_search_index")

        query_vec = q.reshape(1, -1).astype("float32")
        faiss.normalize_L2(query_vec)
        if query_vec.shape[1] != index.d:
            return []
        k = min(top_k, index.ntotal)
        distances, indices = index.search(query_vec, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(frame_records):
                continue

            if index_type == "hnsw_l2":
                similarity = 1.0 - float(dist) / 2.0
            else:
                similarity = float(dist)

            if similarity < threshold:
                continue

            record = frame_records[idx]
            results.append(
                {
                    "video_path": record["video_path"],
                    "timestamp_sec": float(record["timestamp_sec"]),
                    "similarity": round(similarity * 100, 1),
                }
            )

        results.sort(key=lambda item: item["similarity"], reverse=True)
        return results

    def _search_frames_parquet_streaming(
        self,
        query_unit_vec: np.ndarray,
        parquet_path: str,
        *,
        top_k: int = 200,
        threshold: float = 0.5,
        batch_size: int = 16384,
    ) -> list[dict]:
        """Ultra-low-memory (~100MB peak) chunked exact cosine search over video frame Parquet."""
        import heapq
        import pyarrow as pa
        import pyarrow.parquet as pq

        q = np.asarray(query_unit_vec, dtype=np.float32).reshape(-1)
        q_dim = int(q.shape[0])
        if q_dim <= 0 or not os.path.isfile(parquet_path):
            return []
        expected_sig = self._encoder_signature()
        heap: list[tuple[float, str, float]] = []
        k = max(1, int(top_k))
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(
            columns=["video_path", "timestamp_sec", "feature_vector", "encoder_signature"],
            batch_size=max(1024, int(batch_size)),
        ):
            payload = batch.to_pydict()
            meta = []
            vecs = []
            for vp, ts, raw, sig in zip(
                payload["video_path"],
                payload["timestamp_sec"],
                payload["feature_vector"],
                payload["encoder_signature"],
            ):
                if not vp or raw is None:
                    continue
                if expected_sig and str(sig) != str(expected_sig):
                    continue
                arr = np.frombuffer(raw, dtype=np.float32)
                if arr.shape[0] != q_dim:
                    continue
                meta.append((str(vp), float(ts)))
                vecs.append(arr)
            del payload, batch
            if not vecs:
                continue
            mat = np.vstack(vecs).astype(np.float32, copy=False)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            scores = (mat / norms) @ q
            del mat, norms, vecs
            mask = scores >= float(threshold)
            if bool(np.any(mask)):
                for pos in np.flatnonzero(mask):
                    sc = float(scores[int(pos)])
                    vp, ts = meta[int(pos)]
                    if len(heap) < k:
                        heapq.heappush(heap, (sc, vp, ts))
                    elif sc > heap[0][0]:
                        heapq.heapreplace(heap, (sc, vp, ts))
            del scores, meta
            pa.default_memory_pool().release_unused()
        if not heap:
            return []
        heap.sort(key=lambda item: item[0], reverse=True)
        return [
            {"video_path": vp, "timestamp_sec": ts, "similarity": round(sc * 100, 1)}
            for sc, vp, ts in heap
        ]

    def search_videos(
        self,
        query_content: bytes,
        top_k: int = 200,
        threshold: float | None = None,
    ) -> list[dict]:
        frame_matches = self.search_frames(
            query_content, top_k=top_k, threshold=threshold
        )
        return aggregate_video_matches(frame_matches)


_video_engine_instance: VideoSearchEngine | None = None
_video_engine_lock = threading.Lock()
_video_task_state = VideoIndexTaskState()


def get_video_search_engine() -> VideoSearchEngine:
    global _video_engine_instance
    with _video_engine_lock:
        if _video_engine_instance is None:
            _video_engine_instance = VideoSearchEngine()
        return _video_engine_instance


def get_video_index_task_state() -> VideoIndexTaskState:
    # Progress and cancellation stay available even if Torch import fails.
    return _video_task_state