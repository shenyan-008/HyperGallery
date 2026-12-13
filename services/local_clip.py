"""Load an exact OpenCLIP tag from an optional project-managed checkpoint.

The official ViT-H-14 checkpoint has the same model identity as a normal
OpenCLIP download. Never use a file for an unrelated architecture or tag.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Any

# LAION: https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K
_BUNDLED = {
    ('ViT-H-14', 'laion2b_s32b_b79k'): (
        'ViT-H-14-laion2b_s32b_b79k',
        '0084e75319a50ad85ef45377bad5bc38f2f58824459eb690048d51c9f8863be5',
    ),
}


@lru_cache(maxsize=4)
def _checkpoint_digest(path: Path, size: int, modified: int) -> str:
    # Size and mtime invalidate the in-process verification cache when replaced.
    hasher = hashlib.sha256()
    with path.open('rb') as reader:
        for block in iter(lambda: reader.read(8 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def verified_project_checkpoint(model_name: str, pretrained: str) -> Path | None:
    entry = _BUNDLED.get((model_name, pretrained))
    if not entry:
        return None
    folder, expected = entry
    root = Path(__file__).resolve().parent.parent
    path = root / '.envs' / 'clip-checkpoints' / folder / 'open_clip_model.safetensors'
    if not path.is_file():
        return None
    stat = path.stat()
    if _checkpoint_digest(path, stat.st_size, stat.st_mtime_ns) != expected:
        raise ValueError(f'项目内 {model_name}/{pretrained} 权重 SHA-256 不匹配；未加载')
    return path


def create_clip_with_transforms(model_name: str, pretrained: str) -> tuple[Any, Any, Any]:
    import open_clip

    checkpoint = verified_project_checkpoint(model_name, pretrained)
    if checkpoint is None:
        return open_clip.create_model_and_transforms(model_name, pretrained=pretrained)

    # OpenCLIP applies the tag's preprocessing metadata when passed a tag, but
    # does not apply it when given a filesystem path. Keep them identical.
    tag_config = open_clip.get_pretrained_cfg(model_name, pretrained)
    if not tag_config:
        raise ValueError(f'OpenCLIP does not declare preprocessing for {model_name}/{pretrained}')
    options = {
        'image_mean': tag_config.get('mean'),
        'image_std': tag_config.get('std'),
        'image_interpolation': tag_config.get('interpolation'),
        'image_resize_mode': tag_config.get('resize_mode'),
    }
    return open_clip.create_model_and_transforms(
        model_name, pretrained=str(checkpoint), load_weights_only=True,
        **{key: val for key, val in options.items() if val is not None},
    )
