"""RAM++ general-purpose tagger (real-world). Lazy singleton; returns English tags + scores."""
import os
import logging
import threading
import torch  # MUST precede numpy (Windows torch DLL order, WinError 127); app.py also imports it first
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(__file__))
_CKPT = os.path.join(_ROOT, 'models', 'tagging', 'ram_plus', 'ram_plus_swin_large_14m.pth')
_LOCAL_TOKENIZER = os.path.join(_ROOT, '.envs', 'tokenizers', 'bert-base-uncased')
_IMAGE_SIZE = 384


def _apply_transformers_shim():
    # ram 0.0.1 imports symbols that moved in newer transformers; copy them back.
    import transformers.pytorch_utils as _pu
    import transformers.modeling_utils as _mu
    for _n in dir(_pu):
        if not _n.startswith('_') and not hasattr(_mu, _n):
            setattr(_mu, _n, getattr(_pu, _n))


class RamTagger:
    def __init__(self, device: str | None = None):
        self.model = None
        self.transform = None
        requested = str(device or "").strip().lower()
        if requested and requested != "auto":
            self.device = requested
        else:
            cpu_only = os.environ.get("AISMART_APP_CPU_ONLY", "").strip().lower() in {
                "1", "true", "yes", "on"
            }
            self.device = 'cpu' if cpu_only or not torch.cuda.is_available() else 'cuda'
        self._loaded = False
        self._load_lock = threading.Lock()

    def ensure_loaded(self):
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            if not os.path.isfile(_CKPT):
                raise FileNotFoundError(
                    f"RAM++ 模型权重不存在，请先下载权重文件: {_CKPT}"
                )
            from services.memory_guard import check_memory_for_file
            check_memory_for_file("ram_tagger_model", _CKPT, multiplier=2.2)
            _apply_transformers_shim()
            from ram.models import ram_plus
            from ram import get_transform
            tokenizer = _LOCAL_TOKENIZER if os.path.isfile(os.path.join(_LOCAL_TOKENIZER, 'vocab.txt')) else 'bert-base-uncased'
            self.model = ram_plus(pretrained=_CKPT, image_size=_IMAGE_SIZE, vit='swin_l',
                                  text_encoder_type=tokenizer).to(self.device).eval()
            self.transform = get_transform(image_size=_IMAGE_SIZE)
            self._loaded = True
            logger.info("RAM++ 模型加载完成 (%s)", self.device)

    @torch.no_grad()
    def tag_with_scores(self, pil_image, floor=0.5):
        """Return [(english_tag, score)] for every class with sigmoid score >= floor.
        Floor = 0.5 (user-set): 0.25 floods with noise (~1860 tags/image); 0.5 keeps confident tags
        and still stores each score so you can filter UP later without reprocessing."""
        from contextlib import nullcontext

        self.ensure_loaded()
        img = self.transform(pil_image.convert('RGB')).unsqueeze(0).to(self.device)
        m = self.model
        use_fp16 = (
            str(self.device).startswith('cuda')
            and os.environ.get('AISMART_RAM_FP32', '').strip().lower() not in {'1', 'true', 'yes', 'on'}
            and hasattr(torch, 'amp')
            and hasattr(torch.amp, 'autocast')
        )
        amp_ctx = torch.amp.autocast('cuda', dtype=torch.float16) if use_fp16 else nullcontext()
        with amp_ctx:
            image_embeds = m.image_proj(m.visual_encoder(img))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=img.device)
            image_cls = image_embeds[:, 0, :].float()
            des_per_class = int(m.label_embed.shape[0] / m.num_class)
            label_embed_f = m.label_embed.float()
            image_cls = image_cls / image_cls.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            logits_pi = (m.reweight_scale.float().exp() * (image_cls @ label_embed_f.t())).view(1, -1, des_per_class)
            wn = torch.nn.functional.softmax(logits_pi, dim=2)
            reshaped = label_embed_f.view(-1, des_per_class, 512)
            lab = (wn[0].unsqueeze(-1) * reshaped).sum(dim=1).unsqueeze(0).to(image_embeds.dtype)
            lab = torch.nn.functional.relu(m.wordvec_proj(lab))
            tagging_embed = m.tagging_head(encoder_embeds=lab, encoder_hidden_states=image_embeds,
                                           encoder_attention_mask=image_atts, return_dict=False, mode='tagging')
            logits = m.fc(tagging_embed[0]).squeeze(-1).float()
        probs = torch.sigmoid(logits)[0].cpu().numpy()
        names = m.tag_list
        out = []
        for i in range(m.num_class):
            if i in m.delete_tag_index:
                continue
            s = float(probs[i])
            if s >= floor:
                out.append((str(names[i]), s))
        return out


_tagger = None
_tagger_lock = threading.Lock()


def get_ram_tagger():
    global _tagger
    if _tagger is None:
        with _tagger_lock:
            if _tagger is None:
                _tagger = RamTagger()
    return _tagger


def unload_ram_tagger():
    """释放 RAM++ 显存：丢弃 CUDA 上的模型 + empty_cache + 丢弃单例（下次会重新加载）。"""
    global _tagger
    import gc
    if _tagger is not None:
        _tagger.model = None
        _tagger.transform = None
        _tagger._loaded = False
        _tagger = None
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
