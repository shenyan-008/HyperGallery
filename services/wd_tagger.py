"""
WD Tagger 图片自动标签服务

使用 wd-eva02-large-tagger-v3 (ONNX) 进行快速本地图片标签识别。
通过外部 tag_mapping.json 将 Danbooru 英文标签翻译为归一化中文，自动去重同义词。
"""
import os
import json
import logging
import threading
import numpy as np
from PIL import Image
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# ──────── 模型配置 ────────
MODEL_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"
MODEL_FILENAME = "model.onnx"
TAGS_FILENAME = "selected_tags.csv"
MODEL_INPUT_SIZE = 448

DEFAULT_GENERAL_THRESHOLD = 0.35
DEFAULT_CHARACTER_THRESHOLD = 0.85

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models_cache', 'wd_tagger')


# ──────── 加载外部标签映射 ────────
TAG_MAPPING_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'tag_mapping.json')

def _load_tag_mapping() -> dict:
    """从 config/tag_mapping.json 加载 Danbooru英文→中文 映射表"""
    if not os.path.exists(TAG_MAPPING_PATH):
        logger.warning("标签映射文件不存在: %s，将返回空映射", TAG_MAPPING_PATH)
        return {}
    with open(TAG_MAPPING_PATH, 'r', encoding='utf-8') as f:
        mapping = json.load(f)
    logger.info("已加载标签映射: %d 条", len(mapping))
    return mapping

TAG_MAPPING = _load_tag_mapping()


# 要跳过的标签（太通用或无意义的 meta 标签）
SKIP_TAGS = {
    'rating:general', 'rating:sensitive', 'rating:questionable', 'rating:explicit',
    'general', 'sensitive', 'questionable', 'explicit',
    'highres', 'absurdres', 'incredibly_absurdres', 'lowres',
    'commentary', 'commentary_request', 'translated', 'translation_request',
    'bad_id', 'bad_pixiv_id', 'bad_twitter_id',
    'jpeg_artifacts', 'chromatic_aberration', 'scan',
    'novel_illustration', 'cover', 'source_request', 'artist_request',
    'sample', 'resized', 'third-party_edit',
}


class WDTagger:
    """WD Tagger 图片自动标签服务（ONNX 推理）"""

    def __init__(self, device: Optional[str] = None, cpu_threads: Optional[int] = None):
        self.model = None
        self.tag_names = []
        self.tag_categories = []
        self.device = (str(device).strip().lower() if device else None)
        self.cpu_threads = int(cpu_threads) if cpu_threads and int(cpu_threads) > 0 else None
        self._loaded = False
        self._load_lock = threading.Lock()

    def ensure_loaded(self):
        """确保模型已加载（懒加载：首次调用时下载+加载）"""
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            self._download_model()
            self._load_model()
            self._loaded = True

    def _download_model(self):
        """从 HuggingFace 下载模型（已缓存则跳过）"""
        os.makedirs(CACHE_DIR, exist_ok=True)
        model_path = os.path.join(CACHE_DIR, MODEL_FILENAME)
        tags_path = os.path.join(CACHE_DIR, TAGS_FILENAME)

        if os.path.exists(model_path) and os.path.exists(tags_path):
            logger.info("WD Tagger 模型已缓存: %s", CACHE_DIR)
            return

        logger.info("首次使用，正在从 HuggingFace 下载 WD Tagger 模型...")
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME, local_dir=CACHE_DIR)
            hf_hub_download(repo_id=MODEL_REPO, filename=TAGS_FILENAME, local_dir=CACHE_DIR)
        except Exception as exc:
            raise FileNotFoundError(
                f"WD Tagger 模型权重缺失且下载失败: {model_path} ({exc})"
            ) from exc
        if not (os.path.isfile(model_path) and os.path.isfile(tags_path)):
            raise FileNotFoundError(
                f"WD Tagger 模型权重文件不存在: {model_path}, {tags_path}"
            )
        logger.info("WD Tagger 模型下载完成")

    def _load_model(self):
        """加载 ONNX 模型和标签列表"""
        import onnxruntime as ort
        import csv

        model_path = os.path.join(CACHE_DIR, MODEL_FILENAME)
        tags_path = os.path.join(CACHE_DIR, TAGS_FILENAME)
        if not os.path.isfile(model_path) or not os.path.isfile(tags_path):
            raise FileNotFoundError(
                f"WD Tagger 模型权重文件不存在: {model_path}, {tags_path}"
            )
        from services.memory_guard import check_memory_for_file
        check_memory_for_file("wd_tagger_model", model_path, multiplier=2.0)

        # 将 pip 安装的 cuDNN DLL 路径加入 PATH（onnxruntime 需要找到 cudnn64_9.dll）
        try:
            import nvidia.cudnn
            cudnn_bin = os.path.join(os.path.dirname(nvidia.cudnn.__path__[0]), 'cudnn', 'bin')
            if os.path.isdir(cudnn_bin) and cudnn_bin not in os.environ.get('PATH', ''):
                os.environ['PATH'] = cudnn_bin + os.pathsep + os.environ.get('PATH', '')
                logger.info("已添加 cuDNN 路径: %s", cudnn_bin)
        except ImportError:
            pass

        # 加载 ONNX 模型（支持显式指定 cpu 或 cuda:N，默认优先 CUDA 回退 CPU）
        # kSameAsRequested: 按需精确分配，禁用 power-of-two 翻倍预分配
        available = ort.get_available_providers()
        providers = []
        requested = (self.device or "auto").strip().lower()
        sess_options = None
        if requested == "cpu":
            providers = ['CPUExecutionProvider']
            if self.cpu_threads:
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = max(1, min(128, int(self.cpu_threads)))
        else:
            if 'CUDAExecutionProvider' in available:
                preload = getattr(ort, 'preload_dlls', None)
                if preload is not None:
                    try:
                        preload()
                    except Exception:
                        pass
                try:
                    sess_options = ort.SessionOptions()
                    sess_options.intra_op_num_threads = 2
                    sess_options.inter_op_num_threads = 1
                    sess_options.enable_cpu_mem_arena = False
                    if hasattr(sess_options, "add_session_config_entry"):
                        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                        sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                        sess_options.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
                except Exception:
                    sess_options = None
                cuda_opts = {
                    'arena_extend_strategy': 'kSameAsRequested',
                    'cudnn_conv_algo_search': 'HEURISTIC',
                    'cudnn_conv_use_max_workspace': '0',
                    'gpu_mem_limit': str(4 * 1024 * 1024 * 1024),
                }
                if requested.startswith('cuda:'):
                    try:
                        cuda_opts['device_id'] = max(0, int(requested.split(':', 1)[1]))
                    except (TypeError, ValueError):
                        pass
                providers.append(('CUDAExecutionProvider', cuda_opts))
            providers.append('CPUExecutionProvider')

        try:
            self.model = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
        except Exception as exc:
            if "Protobuf parsing failed" not in str(exc):
                raise
            # Fallback for WSL2 9P (v9fs) where unbuffered 4MB C++ reads can fail with order:4 slab pressure:
            # read in small 256KB chunks and initialize session from memory bytes, then release buffer.
            buf = bytearray()
            with open(model_path, "rb") as fh:
                while True:
                    chunk = fh.read(262144)
                    if not chunk:
                        break
                    buf.extend(chunk)
            self.model = ort.InferenceSession(bytes(buf), sess_options=sess_options, providers=providers)
            del buf
        active_provider = self.model.get_providers()[0]
        logger.info("WD Tagger 使用: %s (device=%s)", active_provider, requested)

        # 加载标签（CSV 顺序与模型输出对应）
        self.tag_names = []
        self.tag_categories = []
        with open(tags_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # 跳过 header
            for row in reader:
                self.tag_names.append(row[1])       # tag name
                self.tag_categories.append(int(row[2]))  # category: 0=general, 4=character, 9=rating

        logger.info("WD Tagger 加载完成: %d 个标签", len(self.tag_names))

    def _preprocess(self, image_path: str) -> np.ndarray:
        """图片预处理: RGBA→白底正方形→448×448→BGR→float32"""
        with Image.open(image_path) as raw_img:
            img = raw_img.convert('RGBA')
            try:
                # 白色填充为正方形
                max_dim = max(img.size)
                canvas = Image.new('RGBA', (max_dim, max_dim), (255, 255, 255, 255))
                paste_x = (max_dim - img.width) // 2
                paste_y = (max_dim - img.height) // 2
                canvas.paste(img, (paste_x, paste_y))
                rgb = canvas.convert('RGB')
                canvas.close()
                resized = rgb.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.LANCZOS)
                rgb.close()
                try:
                    # 转 numpy: RGB→BGR, float32, shape (1, 448, 448, 3)
                    arr = np.array(resized, dtype=np.float32)
                finally:
                    resized.close()
            finally:
                img.close()
        arr = arr[:, :, ::-1]  # RGB → BGR
        return np.expand_dims(arr, 0)

    def predict(
        self,
        image_path: str,
        general_threshold: float = DEFAULT_GENERAL_THRESHOLD,
        character_threshold: float = DEFAULT_CHARACTER_THRESHOLD,
        max_tags: int = 15,
    ) -> List[Dict]:
        """
        预测图片标签。

        返回: [{'tag_en': 'blue_eyes', 'tag_zh': '蓝眼', 'confidence': 0.95, 'category': 'general'}, ...]
        已按置信度降序排列，同义词已去重（同中文名只保留最高分）。
        """
        self.ensure_loaded()

        # 预处理 + 推理
        img_input = self._preprocess(image_path)
        input_name = self.model.get_inputs()[0].name
        output = self.model.run(None, {input_name: img_input})[0][0]

        # 解析结果
        results = []
        for i, (name, cat) in enumerate(zip(self.tag_names, self.tag_categories)):
            if i >= len(output):
                break

            score = float(output[i])

            # 按类别过滤
            if cat == 9:  # rating → 跳过
                continue
            if cat == 0 and score < general_threshold:
                continue
            if cat == 4 and score < character_threshold:
                continue
            if name in SKIP_TAGS:
                continue

            # 映射中文（不在映射表中的标签直接跳过）
            zh = TAG_MAPPING.get(name)
            if zh is None:
                continue

            results.append({
                'tag_en': name,
                'tag_zh': zh,
                'confidence': round(score, 3),
                'category': 'character' if cat == 4 else 'general',
            })

        # 按置信度降序
        results.sort(key=lambda x: x['confidence'], reverse=True)

        # 去重: 同中文名只保留置信度最高的
        seen_zh = set()
        deduped = []
        for r in results:
            if r['tag_zh'] not in seen_zh:
                seen_zh.add(r['tag_zh'])
                deduped.append(r)
                if len(deduped) >= max_tags:
                    break

        return deduped

    def predict_batch(
        self,
        image_paths: List[str],
        general_threshold: float = DEFAULT_GENERAL_THRESHOLD,
        character_threshold: float = DEFAULT_CHARACTER_THRESHOLD,
        max_tags: int = 15,
        batch_size: int = 8,
    ) -> List[List[Dict]]:
        """
        批量预测：多线程预处理 + batch GPU 推理。
        返回与 image_paths 对应的结果列表。
        """
        from concurrent.futures import ThreadPoolExecutor
        self.ensure_loaded()
        input_name = self.model.get_inputs()[0].name

        all_results = [None] * len(image_paths)

        # 分 batch 处理
        for batch_start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[batch_start:batch_start + batch_size]
            batch_indices = list(range(batch_start, batch_start + len(batch_paths)))

            # 多线程并行预处理
            preprocessed = [None] * len(batch_paths)
            failed = [False] * len(batch_paths)

            def preprocess_one(idx_path):
                idx, path = idx_path
                try:
                    return idx, self._preprocess(path)
                except Exception as e:
                    logger.warning("预处理失败 %s: %s", path, e)
                    return idx, None

            with ThreadPoolExecutor(max_workers=4) as pool:
                for local_idx, arr in pool.map(preprocess_one, enumerate(batch_paths)):
                    preprocessed[local_idx] = arr
                    if arr is None:
                        failed[local_idx] = True

            # 组装 batch tensor（跳过失败的）
            valid = [(i, preprocessed[i]) for i in range(len(batch_paths)) if not failed[i]]
            if not valid:
                for i in range(len(batch_paths)):
                    all_results[batch_indices[i]] = []
                continue

            # 拼接为 (N, 448, 448, 3)
            batch_input = np.concatenate([arr for _, arr in valid], axis=0)

            # GPU batch 推理
            outputs = self.model.run(None, {input_name: batch_input})[0]

            # 解析每张图的结果
            for result_idx, (local_idx, _) in enumerate(valid):
                output = outputs[result_idx]
                results = []
                for i, (name, cat) in enumerate(zip(self.tag_names, self.tag_categories)):
                    if i >= len(output):
                        break
                    score = float(output[i])
                    if cat == 9:
                        continue
                    if cat == 0 and score < general_threshold:
                        continue
                    if cat == 4 and score < character_threshold:
                        continue
                    if name in SKIP_TAGS:
                        continue
                    zh = TAG_MAPPING.get(name)
                    if zh is None:
                        continue
                    results.append({
                        'tag_en': name,
                        'tag_zh': zh,
                        'confidence': round(score, 3),
                        'category': 'character' if cat == 4 else 'general',
                    })

                results.sort(key=lambda x: x['confidence'], reverse=True)
                seen_zh = set()
                deduped = []
                for r in results:
                    if r['tag_zh'] not in seen_zh:
                        seen_zh.add(r['tag_zh'])
                        deduped.append(r)
                        if len(deduped) >= max_tags:
                            break

                all_results[batch_indices[local_idx]] = deduped

            # 失败的给空列表
            for i in range(len(batch_paths)):
                if failed[i]:
                    all_results[batch_indices[i]] = []

        return all_results


# ──────── 全局单例 ────────

_tagger_instance: Optional[WDTagger] = None
_tagger_lock = threading.Lock()


def get_tagger() -> WDTagger:
    """获取全局 WDTagger 单例（懒加载）"""
    global _tagger_instance
    if _tagger_instance is None:
        with _tagger_lock:
            if _tagger_instance is None:
                _tagger_instance = WDTagger()
    return _tagger_instance


def unload_tagger():
    """释放 WD Tagger 显存：销毁 onnxruntime 会话并丢弃单例（下次 get_tagger 会重新加载）。"""
    global _tagger_instance
    import gc
    if _tagger_instance is not None:
        _tagger_instance.model = None
        _tagger_instance = None
    gc.collect()
