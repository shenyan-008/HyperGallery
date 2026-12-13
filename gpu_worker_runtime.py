# PURPOSE: Execute Gallery image and frame inference on one explicitly selected CUDA GPU.
# WHEN: The authenticated Worker receives an in-memory multi-workload media request.
# MAINTAIN: Keep models externally supplied, precision explicit, and CUDA first for model compute.
# DO NOT: Download models, persist media, accept source paths, or write Gallery databases.
from __future__ import annotations

import base64
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import threading
import time


MODEL_WORKLOADS = ("search", "video_search", "wd", "ram", "scene")
IMAGE_WORKLOADS = ("search", "wd", "ram", "scene")
_SEARCH_MODEL_NAME = "google/siglip2-so400m-patch16-384"
_SCENE_MODEL_NAME = "rope_vit_reg4_b14_capi-places365"
_SCENE_TOP_K = 25
_SCENE_EXECUTION_BATCH = 32
TAG_OUTPUT_SCHEMA = "full-threshold-v1"
WD_STORAGE_FLOOR = 0.50
RAM_STORAGE_FLOOR = 0.50


class GpuRuntimeError(RuntimeError):
    pass


class _RamInferenceTokenizer:
    def __len__(self):
        return 30524


def _execution_batch(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise GpuRuntimeError(f"{name} must be an integer") from exc
    if not 1 <= value <= 64:
        raise GpuRuntimeError(f"{name} must be between 1 and 64")
    return value


def _preload_onnx_cuda(ort) -> None:
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        preload()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _wd_tag_payloads(names, categories, scores) -> list[dict]:
    tags = [
        {"name": name, "category": category, "score": float(score)}
        for name, category, score in zip(names, categories, scores)
        if category in {0, 4} and float(score) >= WD_STORAGE_FLOOR
    ]
    tags.sort(key=lambda item: item["score"], reverse=True)
    return tags


def _ram_tag_payloads(names, scores, excluded_indices) -> list[dict]:
    tags = [
        {"name": str(names[index]), "score": float(score)}
        for index, score in enumerate(scores)
        if index not in excluded_indices and float(score) >= RAM_STORAGE_FLOOR
    ]
    tags.sort(key=lambda item: item["score"], reverse=True)
    return tags


def _ram_execution_batch() -> int:
    raw = os.environ.get("AISMART_RAM_EXECUTION_BATCH", "1")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise GpuRuntimeError("AISMART_RAM_EXECUTION_BATCH must be 1 or 16") from exc
    if value not in {1, 16}:
        raise GpuRuntimeError("AISMART_RAM_EXECUTION_BATCH must be 1 or 16")
    return value


def _ram_chunks(images, batch_size):
    for start in range(0, len(images), int(batch_size)):
        yield images[start:start + int(batch_size)]


class GpuInferenceRuntime:
    def __init__(self, model_root: str | Path | None = None):
        self.model_root = Path(
            model_root or os.environ.get("AISMART_GPU_MODEL_ROOT", "/data/models")
        ).resolve()
        self._hashes: dict[tuple[str, int, int], str] = {}
        self._model_fingerprints: dict[str, tuple[str, int, int]] = {}
        self._hash_lock = threading.Lock()
        self._search_precision = os.environ.get(
            "AISMART_REMOTE_SEARCH_PRECISION", "fp32"
        ).strip().lower()
        if self._search_precision not in {"fp32", "fp16"}:
            raise GpuRuntimeError("AISMART_REMOTE_SEARCH_PRECISION must be fp32 or fp16")
        self._search_execution_batch = _execution_batch(
            "AISMART_SEARCH_EXECUTION_BATCH", 8
        )
        self._wd_execution_batch = _execution_batch(
            "AISMART_WD_EXECUTION_BATCH", 32
        )
        self._ram_execution_batch = _execution_batch(
            "AISMART_RAM_EXECUTION_BATCH", 64
        )
        self._scene_execution_batch = _execution_batch(
            "AISMART_SCENE_EXECUTION_BATCH", _SCENE_EXECUTION_BATCH
        )
        self._gpu_locks: dict[int, threading.Lock] = {}
        self._wd_sessions: dict[tuple[int, bool], object] = {}
        self._wd_load_lock = threading.Lock()
        self._wd_metadata_cache: tuple[tuple[str, ...], tuple[int, ...]] | None = None
        self._wd_preprocess_workers = max(
            1, min(8, int(os.environ.get("AISMART_WD_PREPROCESS_WORKERS", "4")))
        )
        self._wd_preprocess_pool = (
            ThreadPoolExecutor(
                max_workers=self._wd_preprocess_workers,
                thread_name_prefix="wd-preprocess",
            )
            if self._wd_preprocess_workers > 1
            else None
        )
        self._ram_models: dict[int, tuple[object, object]] = {}
        self._ram_load_locks: dict[int, threading.Lock] = {}
        self._search_models: dict[int, tuple[object, object]] = {}
        self._scene_models: dict[int, tuple[object, str, tuple[str, ...], tuple[float, ...], tuple[float, ...]]] = {}
        self._scene_load_lock = threading.Lock()
        self._scene_preprocess_workers = max(
            1, min(16, int(os.environ.get("AISMART_SCENE_PREPROCESS_WORKERS", "8")))
        )
        self._scene_preprocess_pool = ThreadPoolExecutor(
            max_workers=self._scene_preprocess_workers,
            thread_name_prefix="scene-preprocess",
        )
        self._lock = threading.Lock()

    def _paths(self) -> dict[str, Path]:
        return {
            "search": Path(os.environ.get(
                "AISMART_CLIP_CHECKPOINT",
                str(
                    self.model_root
                    / "embedding"
                    / "siglip2-so400m-384"
                    / "model.safetensors"
                ),
            )).resolve(),
            "wd_model": Path(os.environ.get(
                "AISMART_WD_MODEL_PATH", str(self.model_root / "wd_tagger" / "model.onnx")
            )).resolve(),
            "wd_tags": Path(os.environ.get(
                "AISMART_WD_TAGS_PATH",
                str(self.model_root / "wd_tagger" / "selected_tags.csv"),
            )).resolve(),
            "ram": Path(os.environ.get(
                "AISMART_RAM_CHECKPOINT",
                str(self.model_root / "ram_plus" / "ram_plus_swin_large_14m.pth"),
            )).resolve(),
            "scene": Path(os.environ.get(
                "AISMART_SCENE_CHECKPOINT",
                str(self.model_root / "scene" / f"{_SCENE_MODEL_NAME}.onnx"),
            )).resolve(),
            "scene_metadata": Path(os.environ.get(
                "AISMART_SCENE_METADATA",
                str(self.model_root / "scene" / f"{_SCENE_MODEL_NAME}.onnx_metadata.json"),
            )).resolve(),
        }

    @staticmethod
    def _normalize_workloads(workloads=None) -> tuple[str, ...]:
        requested = tuple(dict.fromkeys(workloads or MODEL_WORKLOADS))
        if not requested or any(name not in MODEL_WORKLOADS for name in requested):
            raise GpuRuntimeError("unsupported GPU workload")
        return requested

    def _model_hashes(self, workloads=None) -> dict[str, str]:
        requested = self._normalize_workloads(workloads)
        required = set()
        for workload in requested:
            if workload in {"search", "video_search"}:
                required.add("search")
            elif workload == "wd":
                required.update(("wd_model", "wd_tags"))
            elif workload == "scene":
                required.update(("scene", "scene_metadata"))
            else:
                required.add(workload)
        with self._hash_lock:
            paths = self._paths()
            missing = [name for name in required if not paths[name].is_file()]
            if missing:
                raise GpuRuntimeError("missing authorized GPU model files: " + ",".join(missing))
            for name in sorted(required):
                path = paths[name]
                fingerprint = self._model_fingerprint(path)
                previous = self._model_fingerprints.get(name)
                if previous and previous != fingerprint and self._model_is_loaded(name):
                    raise GpuRuntimeError(
                        f"authorized GPU model changed after loading: {name}; restart worker"
                    )
                digest = self._hashes.get(fingerprint)
                if digest is None:
                    digest = _sha256_file(path)
                    if self._model_fingerprint(path) != fingerprint:
                        raise GpuRuntimeError(
                            f"authorized GPU model changed while hashing: {name}"
                        )
                    self._hashes[fingerprint] = digest
                self._model_fingerprints[name] = fingerprint
            return {
                name: self._hashes[self._model_fingerprints[name]]
                for name in sorted(required)
            }

    @staticmethod
    def _model_fingerprint(path: Path) -> tuple[str, int, int]:
        resolved = path.resolve()
        stat = resolved.stat()
        return str(resolved), int(stat.st_size), int(stat.st_mtime_ns)

    def _model_is_loaded(self, name: str) -> bool:
        if name == "search":
            return bool(self._search_models)
        if name == "wd_model":
            return bool(self._wd_sessions)
        if name == "wd_tags":
            return self._wd_metadata_cache is not None
        if name == "ram":
            return bool(self._ram_models)
        if name in {"scene", "scene_metadata"}:
            return bool(self._scene_models)
        return False

    def config_payload(self, workloads=None) -> dict:
        requested = self._normalize_workloads(workloads)
        payload = {
            "schema": 1,
            "precision": "fp32",
            "tf32": False,
            "search_model": _SEARCH_MODEL_NAME,
            "scene_model": _SCENE_MODEL_NAME,
            "scene_execution_batch": _SCENE_EXECUTION_BATCH,
            "model_hashes": self._model_hashes(requested),
            "workloads": list(requested),
        }
        if {"wd", "ram"} & set(requested):
            payload["tag_output_schema"] = TAG_OUTPUT_SCHEMA
        overrides = {}
        if {"search", "video_search"} & set(requested):
            overrides["search_execution_batch"] = self._search_execution_batch
        if "wd" in requested:
            overrides["wd_execution_batch"] = self._wd_execution_batch
        if "ram" in requested:
            overrides["ram_execution_batch"] = self._ram_execution_batch
        if {"search", "video_search"} & set(requested) and self._search_precision != "fp32":
            overrides["search_precision"] = self._search_precision
        if self._scene_execution_batch != _SCENE_EXECUTION_BATCH:
            overrides["scene_execution_batch"] = self._scene_execution_batch
        if overrides:
            payload["runtime_overrides"] = overrides
        return payload

    def semantic_config_payload(self, workloads=None) -> dict:
        requested = self._normalize_workloads(workloads)
        payload = self.config_payload(requested)
        payload.pop("runtime_overrides", None)
        payload["semantic_schema"] = 1
        payload["preprocessing_protocol"] = "gallery-worker-preprocess-v1"
        payload["output_protocol"] = {
            name: TAG_OUTPUT_SCHEMA if name in {"wd", "ram"} else "float32-v1"
            for name in requested
        }
        if {"search", "video_search"} & set(requested):
            payload["search_precision"] = self._search_precision
        return payload

    def config_hash(self, workloads=None) -> str:
        encoded = json.dumps(
            self.semantic_config_payload(workloads), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _gpu_lock(self, gpu_id: int) -> threading.Lock:
        with self._lock:
            return self._gpu_locks.setdefault(int(gpu_id), threading.Lock())

    def _ram_load_lock(self, gpu_id: int) -> threading.Lock:
        with self._lock:
            return self._ram_load_locks.setdefault(int(gpu_id), threading.Lock())

    def release_workload(self, workload: str, gpu_id: int) -> int:
        if workload != "wd":
            raise GpuRuntimeError("remote model release supports only WD")
        gpu_id = int(gpu_id)
        released = []
        with self._gpu_lock(gpu_id):
            with self._wd_load_lock:
                keys = [
                    key for key in self._wd_sessions
                    if int(key[0]) == gpu_id
                ]
                released = [self._wd_sessions.pop(key) for key in keys]
        count = len(released)
        if released:
            del released
            import gc
            gc.collect()
        return count

    @staticmethod
    def _device(gpu_id: int):
        import torch

        if not torch.cuda.is_available() or gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            raise GpuRuntimeError("requested CUDA GPU is unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        return torch.device(f"cuda:{gpu_id}")

    @staticmethod
    def _decode_image_fast(payload: bytes):
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            from PIL import Image

            image = Image.open(io.BytesIO(payload))
            image.load()
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _decode_images(payloads: list[bytes]):
        from PIL import Image

        images = []
        for payload in payloads:
            image = Image.open(io.BytesIO(payload))
            image.load()
            images.append(image.convert("RGB"))
        return images

    @staticmethod
    def _encode_vector(vector) -> dict:
        import numpy as np

        value = np.asarray(vector, dtype=np.float32).reshape(-1)
        if not value.size or not np.isfinite(value).all():
            raise GpuRuntimeError("GPU model returned an invalid embedding")
        norm = float(np.linalg.norm(value))
        if norm <= 0:
            raise GpuRuntimeError("GPU model returned a zero embedding")
        value /= norm
        return {
            "dimension": int(value.size),
            "dtype": "float32",
            "normalized": True,
            "embedding_b64": base64.b64encode(value.tobytes()).decode("ascii"),
        }

    def _search_runtime(self, gpu_id: int):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        device = self._device(gpu_id)
        cached = self._search_models.get(int(gpu_id))
        if cached is None:
            with self._lock:
                cached = self._search_models.get(int(gpu_id))
                if cached is None:
                    checkpoint = self._paths()["search"]
                    model_dir = checkpoint.parent
                    preprocess = AutoImageProcessor.from_pretrained(
                        str(model_dir), local_files_only=True
                    )
                    dtype = (
                        torch.float16
                        if self._search_precision == "fp16"
                        else torch.float32
                    )
                    model = AutoModel.from_pretrained(
                        str(model_dir),
                        local_files_only=True,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=True,
                    ).to(device=device, dtype=dtype).eval()
                    cached = (model, preprocess)
                    self._search_models[int(gpu_id)] = cached
        return cached

    @staticmethod
    def _search_preprocess(images, preprocess):
        return preprocess(images=images, return_tensors="pt")["pixel_values"]

    def _search_batch(self, images, gpu_id: int, preprocessed=None, runtime=None) -> list[dict]:
        import torch

        device = self._device(gpu_id)
        model, preprocess = runtime or self._search_runtime(gpu_id)
        if next(model.parameters()).device.type != "cuda":
            raise GpuRuntimeError("SigLIP2 silently fell back from CUDA")
        batch = (
            preprocessed
            if preprocessed is not None
            else self._search_preprocess(images, preprocess)
        )
        dtype = torch.float16 if self._search_precision == "fp16" else torch.float32
        encoded = []
        with torch.inference_mode():
            for start in range(0, len(images), self._search_execution_batch):
                chunk = batch[start:start + self._search_execution_batch].to(
                    device=device, dtype=dtype
                )
                vectors = model.get_image_features(pixel_values=chunk).float()
                vectors = vectors / vectors.norm(dim=-1, keepdim=True)
                encoded.extend(
                    self._encode_vector(vector.detach().cpu().numpy())
                    for vector in vectors
                )
        return encoded

    @staticmethod
    def _wd_preprocess_one(image):
        import numpy as np
        from PIL import Image

        max_dim = max(image.size)
        canvas = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        canvas.paste(image, ((max_dim - image.width) // 2, (max_dim - image.height) // 2))
        resized = canvas.resize((448, 448), Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.float32)[:, :, ::-1]

    def _wd_preprocess(self, images):
        import numpy as np

        if self._wd_preprocess_pool is None or len(images) == 1:
            values = [self._wd_preprocess_one(image) for image in images]
        else:
            values = list(self._wd_preprocess_pool.map(self._wd_preprocess_one, images))
        return np.stack(values)

    def _wd_metadata(self) -> tuple[tuple[str, ...], tuple[int, ...]]:
        with self._lock:
            if self._wd_metadata_cache is None:
                names = []
                categories = []
                with self._paths()["wd_tags"].open(
                    "r", encoding="utf-8", newline=""
                ) as handle:
                    reader = csv.reader(handle)
                    next(reader)
                    for row in reader:
                        names.append(row[1])
                        categories.append(int(row[2]))
                self._wd_metadata_cache = (tuple(names), tuple(categories))
            return self._wd_metadata_cache

    def _wd_runtime(self, gpu_id: int):
        import onnxruntime as ort

        _preload_onnx_cuda(ort)
        paths = self._paths()
        options = ort.SessionOptions()
        allow_cpu_auxiliary = os.environ.get(
            "AISMART_WD_ALLOW_CPU_AUXILIARY", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not allow_cpu_auxiliary:
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [("CUDAExecutionProvider", {
            "device_id": int(gpu_id),
            "arena_extend_strategy": "kSameAsRequested",
        })]
        if allow_cpu_auxiliary:
            providers.append("CPUExecutionProvider")
        cache_key = (int(gpu_id), allow_cpu_auxiliary)
        with self._wd_load_lock:
            session = self._wd_sessions.get(cache_key)
            if session is None:
                session = ort.InferenceSession(
                    str(paths["wd_model"]),
                    sess_options=options,
                    providers=providers,
                )
                self._wd_sessions[cache_key] = session
        active_providers = session.get_providers()
        if not active_providers or active_providers[0] != "CUDAExecutionProvider":
            raise GpuRuntimeError("WD Tagger silently fell back from CUDA")
        if not allow_cpu_auxiliary and "CPUExecutionProvider" in active_providers:
            raise GpuRuntimeError("WD Tagger silently enabled CPU execution")
        return session, active_providers

    def _wd_infer(self, images, gpu_id: int, preprocessed=None, runtime=None):
        session, active_providers = runtime or self._wd_runtime(gpu_id)
        inputs = preprocessed if preprocessed is not None else self._wd_preprocess(images)
        output_batches = []
        for start in range(0, len(images), self._wd_execution_batch):
            chunk = inputs[start:start + self._wd_execution_batch]
            output_batches.extend(
                session.run(None, {session.get_inputs()[0].name: chunk})[0]
            )
        return output_batches, active_providers

    def _wd_results(self, scores, active_providers) -> list[dict]:
        names, categories = self._wd_metadata()
        results = []
        for row in scores:
            results.append({
                "tags": _wd_tag_payloads(names, categories, row),
                "execution_providers": active_providers,
            })
        return results

    @staticmethod
    def _transformers_shim():
        import transformers.modeling_utils as modeling
        import transformers.pytorch_utils as utilities

        for name in dir(utilities):
            if not name.startswith("_") and not hasattr(modeling, name):
                setattr(modeling, name, getattr(utilities, name))

    def _load_ram_runtime(self, gpu_id: int):
        import torch

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self._transformers_shim()
        from ram import get_transform
        ram_plus_module = importlib.import_module("ram.models.ram_plus")
        ram_plus_module.init_tokenizer = lambda *_args, **_kwargs: _RamInferenceTokenizer()
        from ram.models import ram_plus

        model = ram_plus(
            pretrained=str(self._paths()["ram"]), image_size=384, vit="swin_l"
        ).to(device=self._device(gpu_id), dtype=torch.float32).eval()
        if next(model.parameters()).device.type != "cuda":
            raise GpuRuntimeError("RAM++ silently fell back from CUDA")
        return model, get_transform(image_size=384)

    def _ram_runtime(self, gpu_id: int):
        gpu_id = int(gpu_id)
        cached = self._ram_models.get(gpu_id)
        if cached is not None:
            return cached
        with self._ram_load_lock(gpu_id):
            cached = self._ram_models.get(gpu_id)
            if cached is None:
                cached = self._load_ram_runtime(gpu_id)
                self._ram_models[gpu_id] = cached
            return cached

    @staticmethod
    def _ram_probabilities(model, tensor, torch):
        image_embeds = model.image_proj(model.visual_encoder(tensor))
        image_atts = torch.ones(
            image_embeds.size()[:-1], dtype=torch.long, device=tensor.device
        )
        image_cls = image_embeds[:, 0, :]
        descriptions = int(model.label_embed.shape[0] / model.num_class)
        image_cls = image_cls / image_cls.norm(dim=-1, keepdim=True)
        logits = (model.reweight_scale.exp() * image_cls @ model.label_embed.t()).view(
            tensor.shape[0], -1, descriptions
        )
        weights = torch.nn.functional.softmax(logits, dim=2)
        label_values = model.label_embed.view(-1, descriptions, 512)
        labels = (weights.unsqueeze(-1) * label_values.unsqueeze(0)).sum(dim=2)
        labels = torch.nn.functional.relu(model.wordvec_proj(labels.to(tensor.dtype)))
        embedding = model.tagging_head(
            encoder_embeds=labels,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=False,
            mode="tagging",
        )
        return torch.sigmoid(model.fc(embedding[0]).squeeze(-1))

    @staticmethod
    def _ram_preprocess(images, transform):
        return [transform(image) for image in images]

    def _ram_infer(self, prepared, gpu_id: int, model):
        import torch

        device = self._device(gpu_id)
        score_batches = []
        with torch.inference_mode():
            for start in range(0, len(prepared), self._ram_execution_batch):
                tensor = torch.stack(
                    prepared[start:start + self._ram_execution_batch]
                ).to(device=device, dtype=torch.float32)
                probabilities = self._ram_probabilities(model, tensor, torch)
                score_batches.append(probabilities.detach().cpu())
        return tuple(model.tag_list), set(model.delete_tag_index), score_batches

    @staticmethod
    def _ram_results(names, excluded_indices, score_batches) -> list[dict]:
        return [
            {"tags": _ram_tag_payloads(names, scores, excluded_indices)}
            for batch in score_batches
            for scores in batch.tolist()
        ]

    def _scene_runtime(self, gpu_id: int):
        import onnxruntime as ort

        _preload_onnx_cuda(ort)
        gpu_id = int(gpu_id)
        with self._scene_load_lock:
            cached = self._scene_models.get(gpu_id)
            if cached is not None:
                return cached

            paths = self._paths()
            with paths["scene_metadata"].open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            class_to_idx = metadata.get("class_to_idx")
            signature = metadata.get("signature") or {}
            rgb_stats = metadata.get("rgb_stats") or {}
            if not isinstance(class_to_idx, dict) or len(class_to_idx) != 365:
                raise GpuRuntimeError("Places365 metadata has an invalid class mapping")
            indices = sorted(int(value) for value in class_to_idx.values())
            if indices != list(range(365)):
                raise GpuRuntimeError("Places365 metadata class indices are incomplete")
            names = [None] * 365
            for name, index in class_to_idx.items():
                if not str(name):
                    raise GpuRuntimeError("Places365 metadata has an empty class name")
                names[int(index)] = str(name)
            inputs = signature.get("inputs") or []
            outputs = signature.get("outputs") or []
            if (
                not inputs or list(inputs[0].get("data_shape") or []) != [0, 3, 224, 224]
                or not outputs or list(outputs[0].get("data_shape") or []) != [0, 365]
            ):
                raise GpuRuntimeError("Places365 metadata has an invalid tensor signature")
            mean = tuple(float(value) for value in rgb_stats.get("mean", ()))
            std = tuple(float(value) for value in rgb_stats.get("std", ()))
            if len(mean) != 3 or len(std) != 3 or any(value <= 0 for value in std):
                raise GpuRuntimeError("Places365 metadata has invalid RGB statistics")

            options = ort.SessionOptions()
            options.add_free_dimension_override_by_name(
                "s77", self._scene_execution_batch
            )
            session = ort.InferenceSession(
                str(paths["scene"]),
                sess_options=options,
                providers=[("CUDAExecutionProvider", {
                    "device_id": gpu_id,
                    "arena_extend_strategy": "kSameAsRequested",
                })],
            )
            active_providers = session.get_providers()
            if not active_providers or active_providers[0] != "CUDAExecutionProvider":
                raise GpuRuntimeError("Places365 silently fell back from CUDA")
            runtime = session, session.get_inputs()[0].name, tuple(names), mean, std
            self._scene_models[gpu_id] = runtime
            return runtime

    @staticmethod
    def _scene_preprocess_one(image, mean_array, std_array):
        import numpy as np
        from PIL import Image

        resized = image.resize((224, 224), Image.Resampling.BICUBIC)
        value = np.asarray(resized, dtype=np.float32) / 255.0
        value = (value - mean_array) / std_array
        return np.transpose(value, (2, 0, 1))

    def _scene_preprocess(self, images, mean, std):
        import numpy as np

        mean_array = np.asarray(mean, dtype=np.float32)
        std_array = np.asarray(std, dtype=np.float32)
        values = list(self._scene_preprocess_pool.map(
            lambda image: self._scene_preprocess_one(image, mean_array, std_array),
            images,
        ))
        return np.ascontiguousarray(np.stack(values), dtype=np.float32)

    @staticmethod
    def _scene_preprocess_fast(image_rgb, mean_array, std_array):
        import cv2
        import numpy as np

        resized = cv2.resize(image_rgb, (224, 224), interpolation=cv2.INTER_CUBIC)
        value = np.asarray(resized, dtype=np.float32) / 255.0
        value = (value - mean_array) / std_array
        return np.transpose(value, (2, 0, 1))

    def _scene_preprocess_payloads(
        self, payloads, mean, std, *, phase_timings=None,
    ):
        import numpy as np

        mean_array = np.asarray(mean, dtype=np.float32)
        std_array = np.asarray(std, dtype=np.float32)

        def prepare(payload):
            decode_started = time.perf_counter()
            image = self._decode_image_fast(payload)
            decode_ms = (time.perf_counter() - decode_started) * 1000.0
            preprocess_started = time.perf_counter()
            value = self._scene_preprocess_fast(image, mean_array, std_array)
            preprocess_ms = (
                time.perf_counter() - preprocess_started
            ) * 1000.0
            return value, decode_ms, preprocess_ms

        values = list(self._scene_preprocess_pool.map(prepare, payloads))
        if phase_timings is not None:
            phase_timings["decode"] = float(sum(value[1] for value in values))
            phase_timings["preprocess"] = float(sum(value[2] for value in values))
        return np.ascontiguousarray(
            np.stack([value[0] for value in values]), dtype=np.float32,
        )

    def _scene_logits(self, images, gpu_id: int, preprocessed=None, runtime=None):
        import numpy as np

        session, input_name, names, mean, std = runtime or self._scene_runtime(gpu_id)
        batch = preprocessed
        if batch is None:
            batch = self._scene_preprocess(images, mean, std)
        output_batches = []
        for start in range(0, len(images), self._scene_execution_batch):
            chunk = batch[start:start + self._scene_execution_batch]
            actual_count = int(chunk.shape[0])
            if actual_count < self._scene_execution_batch:
                padding = np.repeat(
                    chunk[-1:], self._scene_execution_batch - actual_count, axis=0
                )
                chunk = np.concatenate((chunk, padding), axis=0)
            values = np.asarray(
                session.run(None, {input_name: chunk})[0], dtype=np.float32
            )
            if values.shape != (self._scene_execution_batch, 365):
                raise GpuRuntimeError("Places365 returned invalid fixed-batch logits")
            output_batches.append(values[:actual_count])
        logits = np.concatenate(output_batches, axis=0)
        if logits.shape != (len(images), 365) or not np.isfinite(logits).all():
            raise GpuRuntimeError("Places365 returned invalid logits")
        return logits, names

    @staticmethod
    def _scene_results(logits, names) -> list[dict]:
        import numpy as np

        logits = np.asarray(logits, dtype=np.float32)
        logits -= np.max(logits, axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)
        results = []
        for row in probabilities:
            top_indices = np.argsort(-row)[:_SCENE_TOP_K]
            results.append({
                "scenes": [
                    {"name": names[int(index)], "score": float(row[index])}
                    for index in top_indices
                ]
            })
        return results

    def _scene_batch(self, images, gpu_id: int, preprocessed=None, runtime=None) -> list[dict]:
        logits, names = self._scene_logits(
            images, gpu_id, preprocessed=preprocessed, runtime=runtime
        )
        return self._scene_results(logits, names)

    def infer_batch(
        self,
        payloads: list[bytes],
        workloads: list[str],
        gpu_id: int,
        timings: dict[str, float] | None = None,
    ) -> list[dict]:
        total_started = time.perf_counter()
        requested = list(dict.fromkeys(workloads))
        if not payloads or len(payloads) > 64:
            raise GpuRuntimeError("media batch must contain between 1 and 64 items")
        if not requested or any(name not in MODEL_WORKLOADS for name in requested):
            raise GpuRuntimeError("unsupported GPU workload")
        scene_only = requested == ["scene"]
        decode_started = time.perf_counter()
        images = [None] * len(payloads) if scene_only else self._decode_images(payloads)
        decode_ms = (time.perf_counter() - decode_started) * 1000.0
        preprocess_started = time.perf_counter()
        prepared_wd = self._wd_preprocess(images) if "wd" in requested else None
        search_runtime = None
        prepared_search = None
        if any(name in {"search", "video_search"} for name in requested):
            search_runtime = self._search_runtime(gpu_id)
            prepared_search = self._search_preprocess(images, search_runtime[1])
        scene_runtime = None
        prepared_scene = None
        scene_phase_timings = {}
        if "scene" in requested:
            scene_runtime = self._scene_runtime(gpu_id)
            if scene_only:
                prepared_scene = self._scene_preprocess_payloads(
                    payloads, scene_runtime[3], scene_runtime[4],
                    phase_timings=scene_phase_timings,
                )
            else:
                prepared_scene = self._scene_preprocess(
                    images, scene_runtime[3], scene_runtime[4]
                )
        ram_runtime = self._ram_runtime(gpu_id) if "ram" in requested else None
        prepared_ram = (
            self._ram_preprocess(images, ram_runtime[1])
            if ram_runtime is not None else None
        )
        outputs = [{} for _ in images]
        wd_inference = None
        ram_inference = None
        scene_logits = None
        scene_names = None
        wd_runtime = self._wd_runtime(gpu_id) if "wd" in requested else None
        preprocess_ms = (time.perf_counter() - preprocess_started) * 1000.0
        if scene_only:
            decode_ms = float(scene_phase_timings.get("decode", 0.0))
            preprocess_ms = float(scene_phase_timings.get("preprocess", 0.0))
        lock_wait_started = time.perf_counter()
        with self._gpu_lock(gpu_id):
            lock_acquired = time.perf_counter()
            for workload in requested:
                if workload in {"search", "video_search"}:
                    values = self._search_batch(
                        images, gpu_id, preprocessed=prepared_search, runtime=search_runtime
                    )
                elif workload == "wd":
                    wd_inference = self._wd_infer(
                        images, gpu_id, preprocessed=prepared_wd, runtime=wd_runtime
                    )
                    for output in outputs:
                        output[workload] = None
                    continue
                elif workload == "ram":
                    ram_inference = self._ram_infer(
                        prepared_ram, gpu_id, ram_runtime[0]
                    )
                    for output in outputs:
                        output[workload] = None
                    continue
                else:
                    scene_logits, scene_names = self._scene_logits(
                        images, gpu_id,
                        preprocessed=prepared_scene,
                        runtime=scene_runtime,
                    )
                    continue
                for output, value in zip(outputs, values):
                    output[workload] = value
        gpu_finished = time.perf_counter()
        format_started = gpu_finished
        if wd_inference is not None:
            values = self._wd_results(*wd_inference)
            for output, value in zip(outputs, values):
                output["wd"] = value
        if ram_inference is not None:
            values = self._ram_results(*ram_inference)
            for output, value in zip(outputs, values):
                output["ram"] = value
        if scene_logits is not None:
            values = self._scene_results(scene_logits, scene_names)
            for output, value in zip(outputs, values):
                output["scene"] = value
        finished = time.perf_counter()
        if timings is not None:
            timings.update({
                "decode": float(decode_ms),
                "preprocess": float(preprocess_ms),
                "gpu_lock_wait": float((lock_acquired - lock_wait_started) * 1000.0),
                "gpu": float((gpu_finished - lock_acquired) * 1000.0),
                "format": float((finished - format_started) * 1000.0),
                "total": float((finished - total_started) * 1000.0),
            })
        return outputs

    def smoke_workloads(self, gpu_id: int, workloads) -> dict[str, object]:
        from PIL import Image

        image = Image.new("RGB", (32, 32), (31, 127, 223))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = buffer.getvalue()
        results: dict[str, object] = {}
        for workload in self._normalize_workloads(workloads):
            try:
                if workload == "scene":
                    session, _input_name, names, _mean, _std = self._scene_runtime(gpu_id)
                    results[workload] = bool(
                        session.get_providers()
                        and session.get_providers()[0] == "CUDAExecutionProvider"
                        and len(names) == 365
                    )
                    continue
                output = self.infer_batch([payload], [workload], gpu_id)[0][workload]
                results[workload] = bool(output)
            except Exception as exc:
                results[workload] = type(exc).__name__
        return results

    def smoke_all(self, gpu_id: int) -> dict[str, object]:
        return self.smoke_workloads(gpu_id, MODEL_WORKLOADS)
