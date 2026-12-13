"""Durable search must not mislabel vectors from a fallback encoder."""
import threading

import pytest


def test_failed_clip_load_never_signs_a_legacy_fallback_model(monkeypatch):
    from services import image_search

    engine = image_search.ImageSearchEngine.__new__(image_search.ImageSearchEngine)
    engine._init_lock = threading.Lock()
    engine._model_type = 'torch'  # previous query may have used a fallback
    engine._initialized = True
    active_index = object()
    engine.index = active_index
    monkeypatch.setattr(image_search, 'ITOI_MODEL', 'clip')
    monkeypatch.setattr(engine, '_configure_local_runtime', lambda: None)
    def failed():
        raise FileNotFoundError('no cached checkpoint')
    def fallback():
        pytest.fail('durable CLIP feature export must not try MobileNet')
    monkeypatch.setattr(engine, '_load_clip', failed)
    monkeypatch.setattr(engine, '_load_mobilenet', fallback)
    with pytest.raises(image_search.SearchModelUnavailable, match='ViT'):
        engine.initialize_for_encoding()
    assert engine._model_type is None
    assert engine.index is active_index
    assert engine._embedding_dim == 0
