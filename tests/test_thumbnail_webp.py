# tests/test_thumbnail_webp.py
"""缩略图 WebP 格式转换测试"""
from pathlib import Path
import sys
import struct

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pyvips = pytest.importorskip("pyvips", reason="pyvips not installed")


def _is_webp(data: bytes) -> bool:
    """检查 bytes 是否为 WebP 格式（RIFF header + WEBP）"""
    return len(data) >= 12 and data[:4] == b'RIFF' and data[8:12] == b'WEBP'


def _is_avif(data: bytes) -> bool:
    """检查 bytes 是否为 AVIF 格式（ftyp box 含 avif/avis）"""
    if len(data) < 12:
        return False
    return b'ftyp' in data[:32] and (b'avif' in data[:32] or b'avis' in data[:32])


def test_webp_conversion_produces_valid_webp():
    """pyvips AVIF→WebP 转换产出合法 WebP"""
    img = pyvips.Image.new_from_memory(bytes([255, 0, 0]) * 1, 1, 1, 3, 'uchar')
    avif_data = img.write_to_buffer('.avif[Q=45]')
    assert _is_avif(avif_data), "测试前提：AVIF 数据合法"

    webp_data = pyvips.Image.new_from_buffer(avif_data, '').write_to_buffer('.webp[Q=45]')
    assert _is_webp(webp_data), "转换结果必须是合法 WebP"
    assert len(webp_data) > 0


def test_webp_conversion_performance():
    """单次转换应在 50ms 内完成（10KB 级缩略图）"""
    import time
    img = pyvips.Image.new_from_memory(bytes([128, 64, 32]) * (300 * 300), 300, 300, 3, 'uchar')
    avif_data = img.write_to_buffer('.avif[Q=45]')

    start = time.perf_counter()
    for _ in range(10):
        pyvips.Image.new_from_buffer(avif_data, '').write_to_buffer('.webp[Q=45]')
    elapsed = (time.perf_counter() - start) / 10

    assert elapsed < 0.05, f"单次转换 {elapsed*1000:.1f}ms 超过 50ms 上限"


def test_convert_avif_to_webp_function():
    """_convert_avif_to_webp 函数正确转换"""
    from routes.gallery import _convert_avif_to_webp
    img = pyvips.Image.new_from_memory(bytes([0, 255, 0]) * 1, 1, 1, 3, 'uchar')
    avif_data = img.write_to_buffer('.avif[Q=45]')

    webp_data = _convert_avif_to_webp(avif_data)
    assert _is_webp(webp_data)


def test_convert_avif_to_webp_returns_none_for_non_avif():
    """非 AVIF 数据返回 None"""
    from routes.gallery import _convert_avif_to_webp
    result = _convert_avif_to_webp(b'not avif data')
    assert result is None
