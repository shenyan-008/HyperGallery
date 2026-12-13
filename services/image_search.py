# PURPOSE: Image-to-image search engine and FAISS index management.
# WHEN: Use for gallery visual search encoding, index rebuilds, and search queries.
# MAINTAIN: Keep model loading lazy and index/file_mapping publication atomic.
# DO NOT: Rebuild production indexes implicitly from lightweight scan commands.
"""
以图搜图服务（CLIP + FAISS HNSW 高性能版）

模型优先级：
1. CLIP (ViT-B/32) via open_clip — 最高精度，语义级检索
2. MobileNetV3 via torchvision — 轻量级备选
3. imagededup CNN — 传统备选

索引策略：
- >= HNSW_THRESHOLD 条: HNSW O(log n) 近似搜索
- < HNSW_THRESHOLD 条: FlatIP O(n) 精确搜索
"""

import os
import logging
import threading
import time
import numpy as np
from typing import List, Optional

from config import (
    ITOI_PARQUET_PATH, SIMILARITY_THRESHOLD,
    ITOI_MODEL, CLIP_MODEL_NAME, CLIP_PRETRAINED, MODELS_DIR,
    HNSW_THRESHOLD, HNSW_M, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH, SEARCH_GPU_PRECISION,
)

logger = logging.getLogger(__name__)


class SearchModelUnavailable(RuntimeError):
    """Do not write a durable index if the declared search model cannot load."""


def _feature_parts_dir(parquet_path):
    return f"{parquet_path}.parts"


def _feature_part_paths(parquet_path, committed_only=True):
    parquet_path = str(parquet_path)
    parts_dir = _feature_parts_dir(parquet_path)
    paths = []
    from services import search_index_store

    _pointer, manifest = search_index_store.load_current_manifest(parquet_path)
    if manifest and manifest.get("vector_store"):
        selected = search_index_store.current_vector_store_path(parquet_path)
        candidates = [selected] if selected else []
    else:
        candidates = [parquet_path] if os.path.isfile(parquet_path) else []
        if os.path.isdir(parts_dir):
            candidates.extend(
                os.path.join(parts_dir, name) for name in sorted(os.listdir(parts_dir))
            )
    for part_path in candidates:
        if not part_path.lower().endswith(".parquet") or not os.path.isfile(part_path):
            continue
        if not committed_only:
            paths.append(part_path)
            continue
        try:
            import pyarrow.parquet as pq
            columns = set(pq.ParquetFile(part_path).schema.names)
        except Exception as exc:
            logger.warning("skip unreadable feature parquet part %s: %s", part_path, exc)
            continue
        if {"file_id", "generation_signature"}.issubset(columns):
            paths.append(part_path)
        else:
            logger.warning("skip legacy uncommitted feature parquet part %s", part_path)
    return paths


def _read_feature_dataframe(parquet_path, columns=None):
    import pandas as pd

    frames = []
    for part_path in _feature_part_paths(parquet_path):
        try:
            frames.append(pd.read_parquet(part_path, columns=columns))
        except Exception as e:
            logger.warning("skip unreadable feature parquet part %s: %s", part_path, e)
    if not frames:
        return pd.DataFrame(columns=columns)
    df = pd.concat(frames, ignore_index=True)
    if "file_path" in df.columns:
        df = df.drop_duplicates(subset=["file_path"], keep="last")
    return df


def feature_file_paths(parquet_path=None):
    """Return indexed file paths from the main feature parquet plus live append parts."""
    try:
        df = _read_feature_dataframe(parquet_path or ITOI_PARQUET_PATH, columns=["file_path"])
    except Exception:
        logger.exception("failed to read feature file paths")
        return set()
    if df.empty or "file_path" not in df.columns:
        return set()
    return {str(path) for path in df["file_path"].tolist() if path}


def feature_file_ids_for_signature(generation_signature, parquet_path=None):
    """Return durable search file IDs produced by one exact generation signature."""
    import pyarrow.parquet as pq

    base_path = parquet_path or ITOI_PARQUET_PATH
    part_paths = _feature_part_paths(base_path, committed_only=False)

    target_signature = str(generation_signature)
    durable_ids = set()
    for part_path in part_paths:
        try:
            parquet_file = pq.ParquetFile(part_path)
            columns = set(parquet_file.schema.names)
            if not {"file_id", "generation_signature"}.issubset(columns):
                logger.warning("skip legacy uncommitted feature parquet part %s", part_path)
                continue
            for batch in parquet_file.iter_batches(
                columns=["file_id", "generation_signature"], batch_size=65536
            ):
                payload = batch.to_pydict()
                for file_id, signature in zip(
                    payload["file_id"], payload["generation_signature"]
                ):
                    if file_id is None or str(signature) != target_signature:
                        continue
                    normalized_id = int(file_id)
                    if normalized_id > 0:
                        durable_ids.add(normalized_id)
        except Exception as exc:
            logger.warning("skip unreadable feature parquet part %s: %s", part_path, exc)
    return durable_ids


def feature_vector_for_file_id(file_id, generation_signature, parquet_path=None):
    """Return one committed vector for an exact file ID and generation signature."""
    import pyarrow.parquet as pq

    base_path = parquet_path or ITOI_PARQUET_PATH
    part_paths = _feature_part_paths(base_path, committed_only=False)
    target_id = int(file_id)
    target_signature = str(generation_signature)
    matched = None
    for part_path in part_paths:
        try:
            parquet_file = pq.ParquetFile(part_path)
            columns = set(parquet_file.schema.names)
            if not {"file_id", "generation_signature", "feature_vector"}.issubset(columns):
                continue
            for batch in parquet_file.iter_batches(
                columns=["file_id", "generation_signature", "feature_vector"],
                batch_size=65536,
            ):
                payload = batch.to_pydict()
                for row_id, signature, vector in zip(
                    payload["file_id"],
                    payload["generation_signature"],
                    payload["feature_vector"],
                ):
                    if row_id is None or int(row_id) != target_id:
                        continue
                    if str(signature) != target_signature or vector is None:
                        continue
                    matched = np.frombuffer(vector, dtype=np.float32).copy()
        except Exception as exc:
            logger.warning("skip unreadable feature parquet part %s: %s", part_path, exc)
    return matched


class ImageSearchEngine:
    """
    以图搜图引擎（独立模块，接口固定，实现可替换）
    """

    def __init__(self, parquet_path: str = None):
        self.parquet_path = parquet_path or ITOI_PARQUET_PATH
        self.index = None
        self.file_mapping = []
        # Guards the atomic (index, file_mapping, _index_type) publish vs a concurrent search().
        # A rebuild (build_index / converge) replaces these as a SET; search() must see a
        # consistent snapshot, never a torn index/mapping pair. RLock = reentrant same-thread.
        self._index_lock = threading.RLock()
        self._init_lock = threading.Lock()
        self._initialized = False
        self._model_type = None   # 'clip', 'torch', 'imagededup'
        self._index_type = None   # 'flat_ip', 'hnsw_l2'
        self._index_returns_file_ids = False
        self._embedding_dim = 0
        self._inference_dtype = None

        # 自动检测 GPU
        self._device = None
        logger.info("以图搜图设备: %s", self._device)

        # CLIP 相关
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None

        # torchvision 备选
        self._torch_model = None
        self._transform = None

        # imagededup 备选
        self._cnn_model = None

    # ──────── 初始化 ────────

    def initialize(self):
        """启动时加载模型 + 特征库"""
        with self._init_lock:
            if self._initialized:
                return
            from services import remote_compute as _rc
            remote_search_ready = False
            if _rc.should_try_remote("search"):
                if _rc._candidate_targets("search"):
                    remote_search_ready = True
                    self._model_type = 'clip' if ITOI_MODEL == 'clip' else 'torch'
                    logger.info("以图搜图引擎启用远程算力模式（免加载本地权重）")
                elif _rc.is_remote_only("search"):
                    if os.path.exists(self.parquet_path) or os.path.isdir(_feature_parts_dir(self.parquet_path)):
                        self._load_persistent_index()
                    self._model_type = 'clip' if ITOI_MODEL == 'clip' else 'torch'
                    self._initialized = True
                    return
            if not remote_search_ready and self._model_type is None:
                self._load_model()
            if os.path.exists(self.parquet_path) or os.path.isdir(_feature_parts_dir(self.parquet_path)):
                self._load_persistent_index()
            self._initialized = True
        logger.info("以图搜图引擎初始化完成 [模型=%s, 索引=%s, 记录=%d]",
                     self._model_type, self._index_type or '空', len(self.file_mapping))

    def initialize_for_encoding(self):
        """Only encode under the configured model; never sign fallback vectors as CLIP."""
        expected = 'clip' if ITOI_MODEL == 'clip' else 'torch'
        with self._init_lock:
            if self._model_type == expected:
                return
            try:
                self._configure_local_runtime()
                if expected == 'clip':
                    self._load_clip()
                else:
                    self._load_mobilenet()
                if self._model_type != expected:
                    raise RuntimeError(f'actual model: {self._model_type}')
            except Exception as exc:
                self._clip_model = self._clip_preprocess = self._clip_tokenizer = None
                self._torch_model = self._transform = self._cnn_model = None
                self._model_type = None
                self._embedding_dim = 0
                self._initialized = False
                request = f'{CLIP_MODEL_NAME}/{CLIP_PRETRAINED}' if expected == 'clip' else 'MobileNetV3'
                raise SearchModelUnavailable(
                    f'无法加载配置的搜图模型 {request}；没有写入替代模型的索引。请补齐权重后重试。'
                ) from exc

    def initialize_for_remote_search(self):
        """Load only the durable index when embeddings come from a remote Worker."""
        with self._init_lock:
            if self._initialized:
                return
            self._load_persistent_index()
            self._initialized = True

    def release_index(self):
        """释放常驻内存的 FAISS 索引以回收 RAM（下次搜图时自动按需重新加载）。"""
        from services.memory_guard import trim_process_memory, unregister_resident
        with self._index_lock:
            self.index = None
            self.file_mapping = []
            self._index_type = None
            self._initialized = False
        unregister_resident("image_search_index")
        trim_process_memory()

    def _load_persistent_index(self, generation_signature=None):
        """Load only a published streaming index; never concatenate production feature parts."""
        if generation_signature is None:
            from services import signatures
            generation_signature = signatures.current_signatures()['search']
        from services import search_index_store
        from services.memory_guard import InsufficientMemoryError, register_resident
        try:
            index, manifest = search_index_store.load_current_index(
                self.parquet_path, generation_signature
            )
        except InsufficientMemoryError as exc:
            vector_store = search_index_store.current_vector_store_path(
                self.parquet_path, generation_signature
            )
            if vector_store and os.path.isfile(vector_store):
                with self._index_lock:
                    self.index = None
                    self.file_mapping = []
                    self._index_type = 'parquet_streaming'
                    self._index_returns_file_ids = True
                    self._streaming_vector_store = vector_store
                    self._streaming_signature = str(generation_signature)
                logger.warning(
                    "内存受限，以图搜图自动切换为低内存流式分块 Parquet 检索模式 (%s): %s",
                    os.path.basename(vector_store), exc,
                )
                return True
            raise
        if index is None:
            logger.info("no matching durable search index is published yet")
            return False
        with self._index_lock:
            self.index = index
            self.file_mapping = []
            self._index_type = 'hnsw_l2'
            self._index_returns_file_ids = True
            self._streaming_vector_store = None
            self._streaming_signature = None
        est_bytes = int((manifest or {}).get("index_size") or 0)
        register_resident("image_search_index", self.release_index, estimated_bytes=est_bytes)
        logger.info("durable search index loaded: %d vectors", index.ntotal)
        return True

    def build_persistent_index(self, generation_signature, progress_callback=None):
        """Build or resume a durable ID-mapped HNSW index from committed feature parts."""
        from services import search_index_store
        index, manifest = search_index_store.build_or_resume(
            self.parquet_path, generation_signature, progress_callback=progress_callback
        )
        if index is None or index.ntotal == 0:
            raise RuntimeError("no committed search vectors are available for persistent indexing")
        with self._index_lock:
            self.index = index
            self.file_mapping = []
            self._index_type = 'hnsw_l2'
            self._index_returns_file_ids = True
            self._initialized = True
        return manifest

    def release_model(self):
        """Release GPU model memory before the CPU-only persistent index stage."""
        self._clip_model = None
        self._torch_model = None
        self._cnn_model = None
        self._clip_preprocess = None
        self._transform = None
        self._model_type = None
        if self._device is not None and str(self._device).startswith('cuda'):
            import torch
            torch.cuda.empty_cache()

    def _configure_local_runtime(self):
        if self._device is not None:
            return
        from services import search_cpu_runtime
        search_cpu_runtime.configure_process()
        import torch
        search_cpu_runtime.configure_torch(torch)
        cpu_only = os.environ.get("AISMART_APP_CPU_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}
        self._device = torch.device('cpu' if cpu_only or not torch.cuda.is_available() else 'cuda')

    def _load_model(self):
        """按配置加载模型；ITOI_MODEL=='clip' 时禁止静默降级为 MobileNetV3。"""
        from services.memory_guard import InsufficientMemoryError, check_memory_for_allocation
        check_memory_for_allocation(
            "image_search_model",
            3_500_000_000 if ITOI_MODEL == 'clip' else 400_000_000,
        )
        self._configure_local_runtime()
        if ITOI_MODEL == 'clip':
            try:
                self._load_clip()
                return
            except InsufficientMemoryError:
                raise
            except Exception as exc:
                self._clip_model = self._clip_preprocess = self._clip_tokenizer = None
                self._torch_model = self._transform = self._cnn_model = None
                self._model_type = None
                self._embedding_dim = 0
                raise SearchModelUnavailable(
                    f'无法加载配置的搜图模型 {CLIP_MODEL_NAME}/{CLIP_PRETRAINED}；禁止静默降级到替代模型。请补齐权重后重试。'
                ) from exc

        # 备选 1: torchvision MobileNetV3
        try:
            self._load_mobilenet()
            return
        except Exception as e:
            logger.warning("MobileNetV3 加载失败，降级为 imagededup: %s", e)

        # 备选 2: imagededup
        try:
            self._load_imagededup()
        except Exception as e:
            logger.error("所有模型均加载失败: %s", e)
            raise RuntimeError("无法加载任何以图搜图模型")

    def _load_clip(self):
        """加载 CLIP 模型（自动使用 GPU）"""
        import torch
        from services.local_clip import create_clip_with_transforms

        model, _, preprocess = create_clip_with_transforms(CLIP_MODEL_NAME, CLIP_PRETRAINED)
        if self._device.type == 'cuda' and SEARCH_GPU_PRECISION == 'fp16':
            model = model.half()
            self._inference_dtype = torch.float16
        else:
            self._inference_dtype = torch.float32
        model = model.to(self._device).eval()
        self._clip_model = model
        self._clip_preprocess = preprocess
        self._model_type = 'clip'

        # 测试获取输出维度
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224, device=self._device, dtype=self._inference_dtype)
            out = model.encode_image(dummy)
            self._embedding_dim = out.shape[1]

        logger.info("CLIP 模型加载成功 [%s, 维度=%d, 设备=%s, 精度=%s]",
                     CLIP_MODEL_NAME, self._embedding_dim, self._device, SEARCH_GPU_PRECISION)

    def _load_mobilenet(self):
        """加载 MobileNetV3 备选模型（自动使用 GPU）"""
        import torch
        import torchvision.models as models
        import torchvision.transforms as transforms

        self._torch_model = models.mobilenet_v3_small(weights=None)

        weight_path = os.path.join(MODELS_DIR, 'mobilenet_v3_small-047dcff4.pth')
        if os.path.exists(weight_path):
            state_dict = torch.load(weight_path, map_location=self._device, weights_only=True)
            self._torch_model.load_state_dict(state_dict)
            logger.info("加载本地 MobileNetV3 权重")
        else:
            self._torch_model = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.DEFAULT
            )
            logger.info("使用 torchvision 默认 MobileNetV3 权重")

        self._torch_model.classifier = torch.nn.Identity()
        self._torch_model = self._torch_model.to(self._device).eval()
        self._inference_dtype = torch.float32

        self._transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._model_type = 'torch'

        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224, device=self._device)
            out = self._torch_model(dummy)
            self._embedding_dim = out.shape[1]

        logger.info("MobileNetV3 加载成功 [维度=%d, 设备=%s]", self._embedding_dim, self._device)

    def _load_imagededup(self):
        """加载 imagededup CNN 备选模型"""
        from imagededup.methods import CNN
        self._cnn_model = CNN()
        self._model_type = 'imagededup'
        self._embedding_dim = 0  # imagededup 内部管理
        logger.info("imagededup CNN 模型加载成功")

    # ──────── 图片编码 ────────

    def encode_image(self, image_path: str) -> Optional[np.ndarray]:
        """编码单张图片为特征向量（支持远程算力对齐推理）"""
        import base64
        from services import remote_compute as _rc
        if _rc.should_try_remote("search"):
            try:
                with open(image_path, 'rb') as fh:
                    raw = fh.read()
                ext = os.path.splitext(image_path)[1].lower() or '.jpg'
                res = _rc.remote_infer_ai([raw], ["search"], extensions=[ext])[0]
                sdata = res.get("search") or {}
                vec = np.frombuffer(base64.b64decode(sdata["embedding_b64"]), dtype=np.float32).copy()
                if vec.size > 0 and np.isfinite(vec).all():
                    self._embedding_dim = int(vec.size)
                    return vec
            except _rc.RemoteComputeUnavailable:
                if _rc.is_remote_only("search"):
                    raise
                logger.warning("远程以图搜图节点不可用，降级本地编码: %s", os.path.basename(image_path))
                if self._clip_model is None and self._torch_model is None and self._cnn_model is None:
                    self._load_model()
            except Exception as exc:
                if _rc.is_remote_only("search"):
                    raise
                logger.debug("远程以图搜图单图编码失败，尝试本地回退: %s", exc)
                if self._clip_model is None and self._torch_model is None and self._cnn_model is None:
                    self._load_model()

        if self._model_type == 'clip':
            if self._clip_model is None:
                self._load_model()
            return self._encode_clip(image_path)
        elif self._model_type == 'torch':
            if self._torch_model is None:
                self._load_model()
            return self._encode_torch(image_path)
        elif self._model_type == 'imagededup':
            return self._encode_imagededup(image_path)
        return None

    @staticmethod
    def _open_search_rgb(image_path):
        from PIL import Image
        try:
            with Image.open(image_path) as image:
                return image.convert('RGB')
        except Image.DecompressionBombError:
            from services.search_source_policy import bounded_large_jpeg
            with open(image_path, 'rb') as source:
                return bounded_large_jpeg(source)

    def _encode_clip(self, image_path: str) -> Optional[np.ndarray]:
        """CLIP 编码（GPU 加速）"""
        try:
            import torch

            with self._open_search_rgb(image_path) as img:
                tensor = self._clip_preprocess(img).unsqueeze(0).to(
                    self._device, dtype=self._inference_dtype
                )

            with torch.no_grad():
                features = self._clip_model.encode_image(tensor)
                features = features / features.norm(dim=-1, keepdim=True)

            return features.cpu().numpy().flatten().astype(np.float32)
        except Exception as e:
            logger.debug("CLIP 编码失败: %s -> %s", image_path, e)
            return None

    def _encode_torch(self, image_path: str) -> Optional[np.ndarray]:
        """MobileNetV3 编码（GPU 加速）"""
        try:
            import torch

            with self._open_search_rgb(image_path) as img:
                tensor = self._transform(img).unsqueeze(0).to(
                    self._device, dtype=self._inference_dtype
                )

            with torch.no_grad():
                features = self._torch_model(tensor)

            return features.cpu().numpy().flatten().astype(np.float32)
        except Exception as e:
            logger.debug("MobileNetV3 编码失败: %s -> %s", image_path, e)
            return None

    def _encode_imagededup(self, image_path: str) -> Optional[np.ndarray]:
        """imagededup 编码"""
        try:
            encoding = self._cnn_model.encode_image(image_file=image_path)
            if encoding is not None:
                return np.array(encoding, dtype=np.float32).flatten()
        except Exception as e:
            logger.debug("imagededup 编码失败: %s -> %s", image_path, e)
        return None

    # ──────── 批量编码（GPU 高吞吐） ────────

    def _preload_image(self, image_path: str):
        """在 CPU 线程中预加载并预处理单张图片，返回 (path, tensor|None)"""
        try:
            with self._open_search_rgb(image_path) as img:
                if self._model_type == 'clip':
                    tensor = self._clip_preprocess(img)
                elif self._model_type == 'torch':
                    tensor = self._transform(img)
                else:
                    return (image_path, None)
            return (image_path, tensor)
        except Exception as e:
            logger.debug("预加载失败: %s -> %s", image_path, e)
            return (image_path, None)

    def encode_batch(self, file_list: List[str], batch_size: int = 64,
                     progress_callback=None) -> tuple:
        """
        批量编码图片（远程算力对齐推理 / 本地多线程预加载 + GPU 批量推理）。
        返回: (paths_list, features_list)
        """
        import base64
        from services import remote_compute as _rc

        if _rc.should_try_remote("search"):
            pipe = _rc.get_remote_pipeline_settings("search")
            remote_batch = max(1, min(128, int(pipe["batch_size"] or batch_size or 24)))
            total = len(file_list)
            all_paths = []
            all_features = []
            completed_count = 0
            fallback_paths = None
            try:
                if not _rc._candidate_targets("search"):
                    raise _rc.RemoteComputeUnavailable("No healthy remote compute worker supports search")
                rem_iter = iter(file_list)

                def _iter_search_batches():
                    byte_cap = int(getattr(_rc, "REMOTE_JSON_BATCH_MAX_BYTES", 24 * 1024 * 1024))
                    payloads = []
                    exts = []
                    valid_paths = []
                    batch_bytes = 0
                    raw_count = 0
                    for p in rem_iter:
                        raw_count += 1
                        try:
                            with open(p, 'rb') as fh:
                                raw = fh.read()
                        except OSError:
                            continue
                        if not raw:
                            continue
                        if payloads and (len(payloads) >= remote_batch or (batch_bytes + len(raw)) > byte_cap):
                            yield (valid_paths, payloads, exts, raw_count - 1)
                            payloads, exts, valid_paths = [], [], []
                            batch_bytes = 0
                            raw_count = 1
                        payloads.append(raw)
                        exts.append(os.path.splitext(p)[1].lower() or '.jpg')
                        valid_paths.append(p)
                        batch_bytes += len(raw)
                        if len(payloads) >= remote_batch or batch_bytes >= byte_cap:
                            yield (valid_paths, payloads, exts, raw_count)
                            payloads, exts, valid_paths = [], [], []
                            batch_bytes = 0
                            raw_count = 0
                    if payloads:
                        yield (valid_paths, payloads, exts, raw_count)

                try:
                    for (valid_paths, _payloads, _exts, chunk_len), items in _rc.pipelined_remote_batches(
                        _iter_search_batches(),
                        lambda b: _rc.remote_infer_ai(b[1], ["search"], extensions=b[2]),
                        concurrency=pipe["concurrency"],
                    ):
                        for p, item in zip(valid_paths, items):
                            sdata = item.get("search") or {}
                            b64 = sdata.get("embedding_b64") or ""
                            if not b64:
                                continue
                            vec = np.frombuffer(base64.b64decode(b64), dtype=np.float32).copy()
                            if vec.size > 0 and np.isfinite(vec).all():
                                self._embedding_dim = int(vec.size)
                                all_paths.append(p)
                                all_features.append(vec)
                        completed_count = min(total, completed_count + chunk_len)
                        if progress_callback:
                            progress_callback(completed_count, total)
                except _rc.RemoteComputeUnavailable as exc:
                    if _rc.is_remote_only("search"):
                        raise
                    logger.warning("远程以图搜图批量节点离线，剩余降级本地编码")
                    retry_paths = []
                    for b in exc.uncompleted_batches:
                        retry_paths.extend(b[0])
                    fallback_paths = retry_paths + list(rem_iter)
                if fallback_paths is None:
                    return all_paths, all_features
                file_list = fallback_paths
            except _rc.RemoteComputeUnavailable:
                if _rc.is_remote_only("search"):
                    raise
                logger.warning("远程以图搜图节点不可用，自动降级为本地批量编码")
            if self._clip_model is None and self._torch_model is None and self._cnn_model is None:
                self._load_model()
        else:
            all_paths = []
            all_features = []

        import torch
        from concurrent.futures import ThreadPoolExecutor

        total = len(file_list)
        num_workers = min(8, (os.cpu_count() or 4))

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # 分批处理
            for batch_start in range(0, total, batch_size):
                batch_files = file_list[batch_start:batch_start + batch_size]

                # 多线程并行预加载 + 预处理
                results = list(executor.map(self._preload_image, batch_files))

                # 过滤成功的
                valid = [(p, t) for p, t in results if t is not None]
                if not valid:
                    if progress_callback:
                        progress_callback(min(batch_start + batch_size, total), total)
                    continue

                paths_batch, tensors_batch = zip(*valid)
                batch_tensor = torch.stack(tensors_batch).to(
                    self._device, dtype=self._inference_dtype
                )

                # GPU 批量推理
                with torch.no_grad():
                    if self._model_type == 'clip':
                        feats = self._clip_model.encode_image(batch_tensor)
                        feats = feats / feats.norm(dim=-1, keepdim=True)
                    elif self._model_type == 'torch':
                        feats = self._torch_model(batch_tensor)
                    else:
                        feats = batch_tensor  # fallback

                feats_np = feats.cpu().numpy().astype(np.float32)

                all_paths.extend(paths_batch)
                all_features.extend(feats_np)

                if progress_callback:
                    progress_callback(min(batch_start + batch_size, total), total)

                done_so_far = min(batch_start + batch_size, total)
                if done_so_far % (batch_size * 5) < batch_size or done_so_far >= total:
                    pct = done_so_far / total * 100
                    print(f"\r[以图搜图] 特征提取: {done_so_far}/{total} ({pct:.1f}%)",
                          end='', flush=True)

        if total > 0:
            print()  # 换行结束原地刷新
        return all_paths, all_features

    # ──────── 索引管理 ────────

    def _build_faiss_index(self, features: np.ndarray):
        """根据数据量自动选择 HNSW 或 FlatIP 索引"""
        import faiss

        n, dim = features.shape

        if n >= HNSW_THRESHOLD:
            # HNSW: O(log n) 近似搜索，百万级恒速
            index = faiss.IndexHNSWFlat(dim, HNSW_M)
            index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
            index.hnsw.efSearch = HNSW_EF_SEARCH
            # HNSW 用 L2 距离，需要对归一化向量做距离转换
            self._index_type = 'hnsw_l2'
            logger.info("使用 HNSW 索引 [M=%d, efC=%d, efS=%d]",
                         HNSW_M, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH)
        else:
            # FlatIP: 精确暴力搜索，小数据集足够快
            index = faiss.IndexFlatIP(dim)
            self._index_type = 'flat_ip'
            logger.info("使用 FlatIP 精确索引")

        # 统一归一化（HNSW L2 + 归一化 ≈ 余弦相似度）
        faiss.normalize_L2(features)
        index.add(features)

        return index

    def _load_index_from_parquet(self):
        """从 Parquet 文件加载特征数据并构建索引"""
        try:
            df = _read_feature_dataframe(self.parquet_path)
            if df.empty:
                return

            # 检测模型是否变更（维度不匹配则需要重新编码）
            stored_model = df['model_name'].iloc[0] if 'model_name' in df.columns else ''
            current_model = ITOI_MODEL

            features = np.vstack(
                df['feature_vector'].apply(
                    lambda x: np.frombuffer(x, dtype=np.float32) if isinstance(x, bytes)
                    else np.array(x, dtype=np.float32)
                ).values
            ).astype('float32')

            # 如果模型变更且维度不匹配，跳过加载（需要重新编码）
            if self._embedding_dim > 0 and features.shape[1] != self._embedding_dim:
                logger.warning(
                    "特征维度不匹配 [存储=%d, 当前模型=%d]，需要重新编码",
                    features.shape[1], self._embedding_dim
                )
                return

            new_mapping = df['file_path'].tolist()
            new_index = self._build_faiss_index(features)
            with self._index_lock:
                self.file_mapping = new_mapping
                self.index = new_index

            logger.info("索引加载完成: %d 条记录, 维度 %d, 模型 %s",
                         len(self.file_mapping), features.shape[1], stored_model)

        except Exception as e:
            logger.error("加载索引失败: %s", e)

    # ──────── 索引构建 ────────

    def build_index(self, file_list: List[str], progress_callback=None, batch_size: int = 64):
        """批量编码全库图片，构建索引（GPU 批量推理）"""
        if len(file_list) > HNSW_THRESHOLD:
            raise RuntimeError(
                "large search builds must use process --only search "
                "--schedule hdd-readonce so features and index checkpoints stay resumable"
            )
        try:
            effective_batch_size = max(1, int(batch_size or 64))
        except (TypeError, ValueError):
            effective_batch_size = 64
        if self._model_type in ('clip', 'torch'):
            # GPU 批量模式
            all_paths, all_features = self.encode_batch(
                file_list, batch_size=effective_batch_size, progress_callback=progress_callback
            )
        else:
            # imagededup 降级为逐张
            all_features = []
            all_paths = []
            total = len(file_list)
            for i, fpath in enumerate(file_list):
                vec = self.encode_image(fpath)
                if vec is not None:
                    all_features.append(vec)
                    all_paths.append(fpath)
                if progress_callback and (i + 1) % 100 == 0:
                    progress_callback(i + 1, total)
                if (i + 1) % 500 == 0:
                    pct = (i + 1) / total * 100
                    print(f"\r[以图搜图] 特征提取: {i+1}/{total} ({pct:.1f}%)",
                          end='', flush=True)
            print()

        if not all_features:
            logger.warning("没有成功编码任何图片")
            return

        features = np.vstack(all_features).astype('float32')
        new_index = self._build_faiss_index(features)
        with self._index_lock:
            self.index = new_index
            self.file_mapping = all_paths

        self._save_to_parquet(all_paths, all_features)
        logger.info("索引构建完成: %d 条记录", len(all_paths))

    def incremental_update(self, new_files: List[str]):
        """增量更新：仅编码新增文件（GPU 批量推理）"""
        import faiss

        if self._model_type in ('clip', 'torch'):
            new_paths, new_features = self.encode_batch(new_files, batch_size=64)
        else:
            new_features = []
            new_paths = []
            for fpath in new_files:
                vec = self.encode_image(fpath)
                if vec is not None:
                    new_features.append(vec)
                    new_paths.append(fpath)

        if not new_features:
            return

        features = np.vstack(new_features).astype('float32')
        faiss.normalize_L2(features)

        with self._index_lock:
            if self.index is None:
                self.index = self._build_faiss_index(features)
            else:
                self.index.add(features)
            self.file_mapping.extend(new_paths)

        self._save_full_parquet()
        logger.info("增量更新完成: 新增 %d 条", len(new_paths))

    # ──────── 搜索 ────────

    def search(self, query_image_path: str = None, top_k: int = 100,
               threshold: float = None, query_embedding: np.ndarray = None) -> List[dict]:
        """
        以图搜图查询。

        返回：[{"file_path": "xxx", "similarity": 87.5}, ...]
        """
        if threshold is None:
            threshold = SIMILARITY_THRESHOLD

        streaming_store = getattr(self, "_streaming_vector_store", None)
        # Empty-index early-out (benign racy read; the authoritative check is under the lock below).
        if (self.index is None or self.index.ntotal == 0) and not streaming_store:
            logger.warning("FAISS 索引为空")
            return []

        if query_embedding is None:
            query_vec = self.encode_image(query_image_path)
            if query_vec is None:
                logger.warning("查询图片编码失败: %s", query_image_path)
                return []
        else:
            query_vec = np.asarray(query_embedding, dtype=np.float32)

        q = query_vec.reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm

        if (self.index is None or self.index.ntotal == 0) and streaming_store:
            return self._search_parquet_streaming(
                q,
                streaming_store,
                getattr(self, "_streaming_signature", None),
                top_k=top_k,
                threshold=threshold,
            )

        import faiss
        from services.memory_guard import touch_resident
        touch_resident("image_search_index")
        query_vec = q.reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_vec)

        # Hold the lock for the actual index search + mapping/type read so a concurrent rebuild
        # (build_index / converge / incremental_update) cannot swap or mutate the index mid-query;
        # search() then sees a consistent (index, file_mapping, index_type) snapshot.
        with self._index_lock:
            index = self.index
            file_mapping = self.file_mapping
            index_type = self._index_type
            index_returns_file_ids = self._index_returns_file_ids
            if index is None or index.ntotal == 0:
                return []
            if query_vec.shape[1] != getattr(index, 'd', query_vec.shape[1]):
                return []
            k = min(top_k, index.ntotal)
            distances, indices = index.search(query_vec, k)

        result_rows = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            if not index_returns_file_ids and idx >= len(file_mapping):
                continue

            # 距离→相似度转换
            if index_type == 'hnsw_l2':
                # HNSW L2: squared_L2 = 2(1 - cos_sim) → cos_sim = 1 - squared_L2/2
                similarity = 1.0 - float(dist) / 2.0
            else:
                # FlatIP: 内积 = cos_sim（已归一化）
                similarity = float(dist)

            if similarity >= threshold:
                result_rows.append((int(idx), round(similarity * 100, 1)))

        if index_returns_file_ids:
            paths = self._file_paths_for_ids([file_id for file_id, _score in result_rows])
            results = [
                {'file_path': paths[file_id], 'similarity': score}
                for file_id, score in result_rows if file_id in paths
            ]
        else:
            results = [
                {'file_path': file_mapping[idx], 'similarity': score}
                for idx, score in result_rows
            ]

        return sorted(results, key=lambda x: x['similarity'], reverse=True)

    def _search_parquet_streaming(
        self,
        query_unit_vec: np.ndarray,
        vector_store_path: str,
        expected_signature: str | None,
        *,
        top_k: int = 100,
        threshold: float = 0.5,
        batch_size: int = 32768,
    ) -> List[dict]:
        """Ultra-low-memory (~200MB peak) chunked exact cosine search directly over Parquet."""
        import heapq
        import pyarrow as pa
        import pyarrow.parquet as pq

        q = np.asarray(query_unit_vec, dtype=np.float32).reshape(-1)
        q_dim = int(q.shape[0])
        if q_dim <= 0 or not os.path.isfile(vector_store_path):
            return []
        heap: list[tuple[float, int]] = []
        k = max(1, int(top_k))
        parquet = pq.ParquetFile(vector_store_path)
        batch_idx = 0
        for batch in parquet.iter_batches(
            columns=["file_id", "generation_signature", "feature_vector"],
            batch_size=max(1024, int(batch_size)),
        ):
            payload = batch.to_pydict()
            ids = []
            vecs = []
            for fid, sig, raw in zip(
                payload["file_id"], payload["generation_signature"], payload["feature_vector"]
            ):
                if fid is None or raw is None:
                    continue
                if expected_signature and str(sig) != str(expected_signature):
                    continue
                arr = np.frombuffer(raw, dtype=np.float32)
                if arr.shape[0] != q_dim:
                    continue
                ids.append(int(fid))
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
                hit_indices = np.flatnonzero(mask)
                for pos in hit_indices:
                    sc = float(scores[int(pos)])
                    fid = ids[int(pos)]
                    if len(heap) < k:
                        heapq.heappush(heap, (sc, fid))
                    elif sc > heap[0][0]:
                        heapq.heapreplace(heap, (sc, fid))
            del scores, ids
            batch_idx += 1
            if batch_idx % 8 == 0:
                pa.default_memory_pool().release_unused()
        pa.default_memory_pool().release_unused()
        if not heap:
            return []
        heap.sort(key=lambda item: item[0], reverse=True)
        paths = self._file_paths_for_ids([fid for _sc, fid in heap])
        return [
            {"file_path": paths[fid], "similarity": round(sc * 100, 1)}
            for sc, fid in heap
            if fid in paths
        ]

    @staticmethod
    def _file_paths_for_ids(file_ids):
        """Resolve only returned FAISS labels, avoiding a full in-memory path mapping."""
        import sqlite3
        from config import DATABASE_PATH
        from services.security import source_relative_path

        unique_ids = sorted({int(file_id) for file_id in file_ids if int(file_id) > 0})
        if not unique_ids:
            return {}
        rows = []
        connection = sqlite3.connect(DATABASE_PATH)
        try:
            for start in range(0, len(unique_ids), 900):
                chunk = unique_ids[start:start + 900]
                placeholders = ','.join('?' for _ in chunk)
                rows.extend(
                    connection.execute(
                        f"SELECT id, relative_path FROM files WHERE id IN ({placeholders})",
                        chunk,
                    ).fetchall()
                )
        finally:
            connection.close()
        return {
            int(file_id): source_relative_path(relative_path)
            for file_id, relative_path in rows
        }

    # ──────── 持久化 ────────

    def _save_to_parquet(self, file_paths, features_list):
        """保存特征数据到 Parquet"""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            from datetime import datetime

            os.makedirs(os.path.dirname(self.parquet_path) or ".", exist_ok=True)

            records_path = []
            records_feat = []
            records_model = []
            records_time = []

            for path, feat in zip(file_paths, features_list):
                feat_arr = np.array(feat, dtype=np.float32)
                records_path.append(path)
                records_feat.append(feat_arr.tobytes())
                records_model.append(self._model_type or ITOI_MODEL)
                records_time.append(datetime.now())

            table = pa.table({
                'file_path': records_path,
                'feature_vector': records_feat,
                'model_name': records_model,
                'created_time': records_time,
            })

            pq.write_table(table, self.parquet_path)
            logger.info("特征数据已保存: %d 条", len(records_path))

        except Exception as e:
            logger.error("保存特征数据失败: %s", e)

    def append_to_parquet(self, file_paths, features_list, file_ids=None, generation_signature=None):
        """Append feature rows so already-encoded batches survive mid-run crashes."""
        if not file_paths or not features_list:
            return
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            from datetime import datetime

            parts_dir = _feature_parts_dir(self.parquet_path)
            os.makedirs(parts_dir, exist_ok=True)
            now = datetime.now()
            payload = {
                'file_path': list(file_paths),
                'feature_vector': [np.array(feat, dtype=np.float32).tobytes() for feat in features_list],
                'model_name': [self._model_type or ITOI_MODEL] * len(file_paths),
                'created_time': [now] * len(file_paths),
            }
            if file_ids is not None and generation_signature is not None:
                if len(file_ids) != len(file_paths):
                    raise ValueError("file_ids must align with appended search features")
                payload['file_id'] = [int(file_id) for file_id in file_ids]
                payload['generation_signature'] = [str(generation_signature)] * len(file_paths)
            table = pa.table(payload)

            part_name = f"part-{time.time_ns()}-{threading.get_ident()}.parquet"
            final_path = os.path.join(parts_dir, part_name)
            tmp_path = f"{final_path}.tmp"
            pq.write_table(table, tmp_path)
            with open(tmp_path, "rb+") as output:
                os.fsync(output.fileno())
            os.replace(tmp_path, final_path)
            return final_path
        except Exception as e:
            logger.error("append feature data failed: %s", e)
            raise

    def append_features(self, file_paths, features_list, file_ids=None, generation_signature=None):
        """Incrementally publish search features to both FAISS and parquet."""
        if not file_paths or not features_list:
            return
        import faiss

        features = np.vstack(features_list).astype('float32')
        faiss.normalize_L2(features)

        self.append_to_parquet(
            file_paths,
            features_list,
            file_ids=file_ids,
            generation_signature=generation_signature,
        )

        with self._index_lock:
            if self.index is None or not self.file_mapping:
                self.index = self._build_faiss_index(features.copy())
                self.file_mapping = list(file_paths)
            else:
                self.index.add(features)
                self.file_mapping.extend(file_paths)


    def _save_full_parquet(self):
        """全量重写 Parquet（增量更新后使用）"""
        if self.index is None or not self.file_mapping:
            return

        try:
            import faiss
            import pyarrow as pa
            import pyarrow.parquet as pq
            from datetime import datetime

            os.makedirs(os.path.dirname(self.parquet_path) or ".", exist_ok=True)

            # 从索引中提取全部向量
            n = self.index.ntotal
            if self._index_type == 'hnsw_l2':
                # HNSW: 使用 reconstruct 逐个提取
                dim = self.index.d
                all_vecs = np.zeros((n, dim), dtype='float32')
                for i in range(n):
                    all_vecs[i] = self.index.reconstruct(i)
            else:
                # FlatIP: 直接从 storage 提取
                all_vecs = np.zeros((n, self.index.d), dtype='float32')
                for i in range(n):
                    all_vecs[i] = self.index.reconstruct(i)

            now = datetime.now()
            table = pa.table({
                'file_path': self.file_mapping[:n],
                'feature_vector': [all_vecs[i].tobytes() for i in range(n)],
                'model_name': [self._model_type or ITOI_MODEL] * n,
                'created_time': [now] * n,
            })
            pq.write_table(table, self.parquet_path)
            logger.info("全量特征数据重写完成: %d 条", n)

        except Exception as e:
            logger.error("全量保存失败: %s", e)


# ──────── 全局单例 ────────

_engine_instance = None


def get_search_engine() -> ImageSearchEngine:
    """获取全局以图搜图引擎实例"""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = ImageSearchEngine()
    return _engine_instance
