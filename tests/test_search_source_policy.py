"""Verify job-safe source exclusions and bounded JPEG fallback."""
import io
import sqlite3
from contextlib import closing

import pytest
from PIL import Image, UnidentifiedImageError

from services import search_source_policy as policy


def test_jpeg_size_fallback_does_not_change_global_pillow_limit(monkeypatch):
    from services.converge_run import _prepare_search_tensor
    from types import SimpleNamespace

    data = io.BytesIO()
    with Image.new('RGB', (1024, 768), (255, 20, 10)) as image:
        image.save(data, 'JPEG')
    monkeypatch.setattr(Image, 'MAX_IMAGE_PIXELS', 50_000)
    with pytest.raises(Image.DecompressionBombError):
        Image.open(io.BytesIO(data.getvalue()))
    def checked(image):
        assert image.mode == 'RGB'
        return image.size
    engine = SimpleNamespace(_model_type='clip', _clip_preprocess=checked)
    assert _prepare_search_tensor(engine, data.getvalue()) == (128, 96)
    assert Image.MAX_IMAGE_PIXELS == 50_000


def test_normal_jpeg_search_preserves_full_res_input(monkeypatch):
    from services.converge_run import _prepare_search_tensor
    from types import SimpleNamespace

    data = io.BytesIO()
    with Image.new('RGB', (64, 48), 'navy') as image:
        image.save(data, 'JPEG')
    monkeypatch.setattr(policy, 'bounded_large_jpeg', lambda _: pytest.fail('normal path changed'))
    engine = SimpleNamespace(_model_type='clip', _clip_preprocess=lambda image: image.size)
    assert _prepare_search_tensor(engine, data.getvalue()) == (64, 48)


def test_only_unchanged_source_with_same_policy_and_signature_can_be_excluded(tmp_path):
    db = tmp_path / 'search.db'
    corrupt = tmp_path / 'x.jpg'
    corrupt.write_bytes(b'not an image')
    diagnostic = policy.classify_decode_error(UnidentifiedImageError(), '.jpg', corrupt.read_bytes())
    assert diagnostic['error_code'] == 'search_image_decode_failed'
    assert policy.classify_decode_error(RuntimeError('GPU failed'), '.jpg', b'') is None
    token = policy.source_token(corrupt)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute('CREATE TABLE artifact_failure(file_id, dimension, signature, policy_signature, retry_disposition, diagnostic_version, error_code, source_size, source_mtime_ns)')
        values = (1,'search','current',policy.SEARCH_SOURCE_POLICY,'skip_until_source_or_config_changes',2,diagnostic['error_code'],*token)
        conn.execute('INSERT INTO artifact_failure VALUES(?,?,?,?,?,?,?,?,?)',values)
        conn.commit()
    universe = {1: (str(corrupt), 'x.jpg', '.jpg', 'image')}
    assert policy.terminal_source_exceptions(db,'current',universe) == {1:'search_image_decode_failed'}
    assert not policy.terminal_source_exceptions(db,'other',universe)
    corrupt.write_bytes(b'positive size change')
    assert not policy.terminal_source_exceptions(db,'current',universe)
