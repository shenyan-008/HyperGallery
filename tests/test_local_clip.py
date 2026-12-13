"""Local CLIP transport must preserve official identity and preprocessing."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from services import local_clip


def test_openclip_path_keeps_tag_preprocessing(monkeypatch):
    expected=Path('open_clip_model.safetensors')
    calls=[]
    def create(model_name, **options):
        calls.append((model_name, options))
        return ('real-model', 'train-transform', 'inference-transform')
    defaults={'mean':(0.4,0.5,0.6), 'std':(0.1,0.1,0.1), 'interpolation':'bicubic', 'resize_mode':'shortest', 'url':'ignored'}
    monkeypatch.setitem(sys.modules, 'open_clip', SimpleNamespace(create_model_and_transforms=create,get_pretrained_cfg=lambda model,tag:defaults))
    monkeypatch.setattr(local_clip, 'verified_project_checkpoint', lambda model,tag: expected)
    assert local_clip.create_clip_with_transforms('ViT-H-14','laion2b_s32b_b79k')[2]=='inference-transform'
    assert calls == [('ViT-H-14', {'pretrained':str(expected), 'load_weights_only':True, 'image_mean':defaults['mean'], 'image_std':defaults['std'], 'image_interpolation':'bicubic', 'image_resize_mode':'shortest'})]


def test_bad_project_digest_fails_closed(monkeypatch, tmp_path):
    name='ViT-H-14'
    tag='laion2b_s32b_b79k'
    folder=tmp_path/'.envs'/'clip-checkpoints'/f'{name}-{tag}'
    folder.mkdir(parents=True)
    (folder/'open_clip_model.safetensors').write_bytes(b'not real model bytes')
    monkeypatch.setattr(local_clip,'__file__',str(tmp_path/'services'/'local_clip.py'))
    with pytest.raises(ValueError,match='SHA-256'):
        local_clip.verified_project_checkpoint(name,tag)
    assert local_clip.verified_project_checkpoint(name,'different-tag') is None
