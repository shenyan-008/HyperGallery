"""Local, no-download Places365 inference for the bundled ONNX export."""
from __future__ import annotations

import json
from pathlib import Path

from services.signatures import SCENE_MODEL


class LocalOnnxScene:
    def __init__(
        self,
        model: Path,
        metadata: Path,
        *,
        device: str | None = None,
        cpu_threads: int | None = None,
    ):
        import numpy as np
        import onnxruntime as ort

        value = json.loads(metadata.read_text(encoding='utf-8'))
        mapping = {int(idx): name for name, idx in value['class_to_idx'].items()}
        if set(mapping) != set(range(365)):
            raise ValueError('bundled Places365 label mapping is incomplete')
        self.names = tuple(mapping[idx] for idx in range(365))
        sig = value['signature']
        if (sig['inputs'][0]['data_shape'] != [0, 3, 224, 224]
                or sig['outputs'][0]['data_shape'] != [0, 365]):
            raise ValueError('bundled Places365 signature is incompatible')
        statistics = value['rgb_stats']
        self.mean = np.asarray(statistics['mean'], dtype=np.float32)
        self.std = np.asarray(statistics['std'], dtype=np.float32)
        if (self.mean.shape != (3,) or self.std.shape != (3,)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or (self.std <= 0).any()):
            raise ValueError('bundled Places365 RGB statistics are invalid')
        requested = str(device or "auto").strip().lower()
        sess_options = None
        providers = ['CPUExecutionProvider']
        if requested == "cpu":
            if cpu_threads and int(cpu_threads) > 0:
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = max(1, min(128, int(cpu_threads)))
        elif 'CUDAExecutionProvider' in ort.get_available_providers():
            preload = getattr(ort, 'preload_dlls', None)
            if preload is not None:
                preload()
            try:
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = 2
                sess_options.inter_op_num_threads = 1
                if hasattr(sess_options, "add_session_config_entry"):
                    sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            except Exception:
                sess_options = None
            cuda_opts = {'arena_extend_strategy': 'kSameAsRequested'}
            if requested.startswith('cuda:'):
                try:
                    cuda_opts['device_id'] = max(0, int(requested.split(':', 1)[1]))
                except (TypeError, ValueError):
                    pass
            providers.insert(0, ('CUDAExecutionProvider', cuda_opts))
        self.device = requested
        self.session = ort.InferenceSession(str(model), sess_options=sess_options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def prepare(self, image):
        import numpy as np
        from PIL import Image

        with image.resize((224, 224), Image.Resampling.BICUBIC) as resized:
            value = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
        return np.ascontiguousarray(np.transpose((value - self.mean) / self.std, (2, 0, 1)))

    def topk(self, tensor, limit):
        import numpy as np

        predictions = self.session.run(None, {self.input_name: tensor[None, ...]})[0]
        logits = np.asarray(predictions, dtype=np.float32)
        if logits.shape != (1, 365) or not np.isfinite(logits).all():
            raise RuntimeError('bundled Places365 returned invalid logits')
        scores = np.exp(logits[0] - logits.max())
        scores /= scores.sum()
        return [(self.names[int(idx)], float(scores[idx])) for idx in np.argsort(-scores)[:limit]]


def load_bundled_local_scene(*, device: str | None = None, cpu_threads: int | None = None):
    root = Path(__file__).resolve().parents[1] / 'models' / 'scene'
    model = root / (SCENE_MODEL + '.onnx')
    metadata = root / (SCENE_MODEL + '.onnx_metadata.json')
    if not model.is_file() or not metadata.is_file():
        raise FileNotFoundError('bundled Places365 ONNX and metadata are not both present')
    from services.memory_guard import check_memory_for_file
    check_memory_for_file("scene_model", model, multiplier=2.0)
    return LocalOnnxScene(model, metadata, device=device, cpu_threads=cpu_threads)
