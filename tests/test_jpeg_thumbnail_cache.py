"""Tests for the persistent bounded AVIF-to-JPEG thumbnail cache."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import sqlite3
import sys
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.requests import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.jpeg_thumbnail_cache import (  # noqa: E402
    JpegCacheError,
    JpegConversionError,
    JpegThumbnailCache,
)


DiskUsage = namedtuple("DiskUsage", "total used free")


def _jpeg(payload: bytes = b"payload") -> bytes:
    return b"\xff\xd8" + payload + b"\xff\xd9"


def _request(if_none_match: str | None = None) -> Request:
    headers = []
    if if_none_match:
        headers.append((b"if-none-match", if_none_match.encode("ascii")))
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers})


def _cache(root: Path, **overrides) -> JpegThumbnailCache:
    options = {
        "max_bytes": 1024 * 1024,
        "low_bytes": 768 * 1024,
        "min_free_bytes": 0,
        "min_free_ratio": 0,
        "access_batch_size": 2,
        "background_flush": False,
        "disk_usage": lambda _: DiskUsage(10_000_000, 0, 10_000_000),
    }
    options.update(overrides)
    return JpegThumbnailCache(root, **options)


def _process_cache_worker(root, source, start_event, counter, result_queue):
    cache = _cache(Path(root), lease_seconds=5)

    def converter(_source, _quality):
        with counter.get_lock():
            counter.value += 1
        time.sleep(0.2)
        return _jpeg(b"multiprocess")

    start_event.wait(5)
    result = cache.get_or_create(source, converter)
    result_queue.put((result.key, result.data))
    cache.close()


def test_first_conversion_second_hit_promotes_hot_and_source_change_invalidates(tmp_path):
    cache = _cache(tmp_path / "jpeg")
    calls = 0

    def converter(source, quality):
        nonlocal calls
        calls += 1
        assert quality == 85
        return _jpeg(source)

    first = cache.get_or_create(b"avif-one", converter)
    second = cache.get_or_create(b"avif-one", converter)
    changed = cache.get_or_create(b"avif-two", converter)

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert changed.key != first.key
    assert calls == 2
    stats = cache.stats()
    assert stats["hot_entries"] == 1
    assert stats["cold_entries"] == 1
    assert stats["hits"] == 1
    assert stats["misses"] == 2
    assert stats["conversions"] == 2


def test_threaded_cache_instances_convert_same_key_once(tmp_path):
    root = tmp_path / "jpeg"
    caches = [_cache(root), _cache(root)]
    calls = 0
    lock = threading.Lock()

    def converter(_source, _quality):
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.15)
        return _jpeg(b"threaded")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda index: caches[index % 2].get_or_create(b"same-avif", converter),
                range(8),
            )
        )

    assert calls == 1
    assert len({result.etag for result in results}) == 1
    assert sum(not result.cache_hit for result in results) == 1


def test_lease_heartbeat_prevents_takeover_during_slow_conversion(tmp_path):
    root = tmp_path / "jpeg"
    caches = [
        _cache(root, lease_seconds=0.15),
        _cache(root, lease_seconds=0.15),
    ]
    calls = 0
    lock = threading.Lock()

    def converter(_source, _quality):
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.4)
        return _jpeg(b"slow")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda index: caches[index].get_or_create(b"same-avif", converter),
                range(2),
            )
        )

    assert calls == 1
    assert len({result.etag for result in results}) == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows spawn behavior is the deployment target")
def test_multiprocess_lease_converts_same_key_once(tmp_path):
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    counter = context.Value("i", 0)
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_process_cache_worker,
            args=(str(tmp_path / "jpeg"), b"same-avif", start_event, counter, result_queue),
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    start_event.set()
    for process in processes:
        process.join(15)

    assert [process.exitcode for process in processes] == [0, 0]
    assert counter.value == 1
    results = [result_queue.get(timeout=2) for _ in processes]
    assert results[0] == results[1]


def test_corrupt_cache_file_is_rebuilt(tmp_path):
    cache = _cache(tmp_path / "jpeg")
    calls = 0

    def converter(_source, _quality):
        nonlocal calls
        calls += 1
        return _jpeg(f"version-{calls}".encode("ascii"))

    first = cache.get_or_create(b"source", converter)
    cached_file = next((tmp_path / "jpeg").glob("*/*/*.jpg"))
    cached_file.write_bytes(b"corrupt")
    rebuilt = cache.get_or_create(b"source", converter)

    assert calls == 2
    assert rebuilt.cache_hit is False
    assert rebuilt.data != first.data


def test_invalid_conversion_returns_error_without_cache_entry(tmp_path):
    cache = _cache(tmp_path / "jpeg")

    with pytest.raises(JpegConversionError, match="invalid JPEG"):
        cache.get_or_create(b"source", lambda _source, _quality: b"not-jpeg")

    assert cache.stats()["total_entries"] == 0
    assert cache.stats()["failures"] == 1


def test_cold_entries_are_evicted_before_hot_entries(tmp_path):
    cache = _cache(
        tmp_path / "jpeg",
        max_bytes=120,
        low_bytes=80,
        hot_ratio=0.80,
    )
    converter = lambda source, _quality: _jpeg(source.ljust(26, b"x"))

    cache.get_or_create(b"hot", converter)
    cache.get_or_create(b"hot", converter)
    cache.get_or_create(b"cold-one", converter)
    cache.get_or_create(b"cold-two", converter)
    cache.get_or_create(b"cold-three", converter)
    cache.get_or_create(b"cold-four", converter)

    stats = cache.stats()
    assert stats["hot_entries"] == 1
    assert stats["cold_entries"] == 1
    assert stats["evictions"] == 3
    assert cache.get_or_create(b"hot", converter).cache_hit is True


def test_cold_segment_borrows_unused_hot_capacity(tmp_path):
    cache = _cache(
        tmp_path / "jpeg",
        max_bytes=200,
        low_bytes=160,
        hot_ratio=0.80,
    )
    converter = lambda source, _quality: _jpeg(source.ljust(26, b"x"))

    for index in range(4):
        cache.get_or_create(f"cold-{index}".encode("ascii"), converter)

    stats = cache.stats()
    assert stats["cold_entries"] == 4
    assert stats["cold_bytes"] > int(cache.max_bytes * (1.0 - cache.hot_ratio))
    assert stats["evictions"] == 0


def test_background_flush_and_close_persist_hot_accesses(tmp_path):
    root = tmp_path / "jpeg"
    cache = _cache(
        root,
        background_flush=True,
        access_batch_size=100,
        access_flush_seconds=0.05,
    )
    converter = lambda source, _quality: _jpeg(source)
    cache.get_or_create(b"source", converter)
    cache.get_or_create(b"source", converter)
    cache.get_or_create(b"source", converter)
    time.sleep(0.15)
    cache.close()

    reopened = _cache(root)
    with sqlite3.connect(reopened.db_path) as connection:
        hit_count = connection.execute(
            "SELECT hit_count FROM entries"
        ).fetchone()[0]
    assert hit_count == 3


def test_stats_reports_pending_hits_without_flushing_metadata(tmp_path):
    cache = _cache(tmp_path / "jpeg", access_batch_size=100)
    converter = lambda source, _quality: _jpeg(source)
    cache.get_or_create(b"source", converter)
    cache.get_or_create(b"source", converter)
    cache.get_or_create(b"source", converter)

    assert cache.stats()["hits"] == 2
    with sqlite3.connect(cache.db_path) as connection:
        persisted_hit_count = connection.execute(
            "SELECT hit_count FROM entries"
        ).fetchone()[0]
    assert persisted_hit_count == 2
    cache.close()


def test_high_water_cleanup_reaches_low_water_without_touching_avif_store(tmp_path):
    permanent_avif_db = tmp_path / "permanent-thumbnails.db"
    permanent_avif_db.write_bytes(b"synthetic-avif-database-sentinel")
    before = (
        hashlib.sha256(permanent_avif_db.read_bytes()).hexdigest(),
        permanent_avif_db.stat().st_size,
    )
    cache = _cache(
        tmp_path / "jpeg",
        max_bytes=120,
        low_bytes=80,
        hot_ratio=0.80,
    )
    converter = lambda source, _quality: _jpeg(source.ljust(26, b"x"))

    for index in range(5):
        source = f"source-{index}".encode("ascii")
        cache.get_or_create(source, converter)

    stats = cache.stats()
    after = (
        hashlib.sha256(permanent_avif_db.read_bytes()).hexdigest(),
        permanent_avif_db.stat().st_size,
    )
    assert stats["total_bytes"] <= 80
    assert before == after


def test_disk_reserve_can_evict_hot_entries(tmp_path):
    free_bytes = [1000]
    cache = _cache(
        tmp_path / "jpeg",
        max_bytes=500,
        low_bytes=400,
        min_free_bytes=100,
        disk_usage=lambda _: DiskUsage(1000, 1000 - free_bytes[0], free_bytes[0]),
    )
    converter = lambda source, _quality: _jpeg(source.ljust(56, b"x"))

    cache.get_or_create(b"hot", converter)
    cache.get_or_create(b"hot", converter)
    assert cache.stats()["hot_entries"] == 1
    free_bytes[0] = 50
    cache._enforce_limits()

    assert cache.stats()["total_entries"] == 0
    assert cache.stats()["evictions"] >= 1


def test_write_is_refused_when_disk_reserve_cannot_be_preserved(tmp_path):
    cache = _cache(
        tmp_path / "jpeg",
        min_free_bytes=100,
        disk_usage=lambda _: DiskUsage(1000, 950, 50),
    )

    with pytest.raises(JpegCacheError, match="free disk space"):
        cache.get_or_create(b"source", lambda _source, _quality: _jpeg(b"x" * 20))
    assert cache.stats()["total_entries"] == 0


def test_route_returns_deterministic_jpeg_etag_and_304(tmp_path, monkeypatch):
    from routes import gallery
    from services import jpeg_thumbnail_cache

    cache = _cache(tmp_path / "jpeg")
    monkeypatch.setattr(jpeg_thumbnail_cache, "get_jpeg_thumbnail_cache", lambda: cache)
    monkeypatch.setattr(gallery, "_convert_avif_to_jpeg", lambda _data, _quality: _jpeg())

    first = gallery._thumbnail_response(b"synthetic-avif", "image/avif", _request(), "jpeg")
    etag = first.headers["etag"]
    second = gallery._thumbnail_response(
        b"synthetic-avif", "image/avif", _request(etag), "jpeg"
    )

    assert first.media_type == "image/jpeg"
    assert first.headers["cache-control"] == "public, no-cache"
    assert first.body.startswith(b"\xff\xd8")
    assert second.status_code == 304
    assert second.headers["etag"] == etag


def test_original_and_webp_compatibility_keep_existing_cache_policy(monkeypatch):
    from routes import gallery

    original = gallery._thumbnail_response(
        b"synthetic-avif", "image/avif", _request(), None
    )
    monkeypatch.setattr(gallery, "_convert_avif_to_webp", lambda _data: b"webp")
    webp = gallery._thumbnail_response(
        b"synthetic-avif", "image/avif", _request(), "webp"
    )

    assert original.headers["cache-control"] == "public, max-age=604800"
    assert original.media_type == "image/avif"
    assert webp.headers["cache-control"] == "public, max-age=604800"
    assert webp.media_type == "image/webp"


def test_cache_key_changes_with_runtime_converter_version(tmp_path):
    first = _cache(tmp_path / "first", converter_version="jpeg-v1")
    second = _cache(tmp_path / "second", converter_version="jpeg-v2")
    assert first.cache_key(b"same-avif") != second.cache_key(b"same-avif")


def test_default_cache_directory_is_inside_profile_data_directory():
    from config import DATABASE_DIR, JPEG_THUMBNAIL_CACHE_DIR

    assert Path(JPEG_THUMBNAIL_CACHE_DIR).is_relative_to(Path(DATABASE_DIR))


def test_route_returns_503_instead_of_avif_on_jpeg_failure(tmp_path, monkeypatch):
    from routes import gallery
    from services import jpeg_thumbnail_cache

    cache = _cache(tmp_path / "jpeg")
    monkeypatch.setattr(jpeg_thumbnail_cache, "get_jpeg_thumbnail_cache", lambda: cache)

    def fail(_data, _quality):
        raise JpegConversionError("synthetic conversion failure")

    monkeypatch.setattr(gallery, "_convert_avif_to_jpeg", fail)
    with pytest.raises(HTTPException) as error:
        gallery._thumbnail_response(b"synthetic-avif", "image/avif", _request(), "jpeg")
    assert error.value.status_code == 503
    assert "synthetic conversion failure" in error.value.detail


def test_route_returns_503_on_cache_storage_failure(monkeypatch):
    from routes import gallery
    from services import jpeg_thumbnail_cache

    class FailingCache:
        def get_or_create(self, _data, _converter):
            raise JpegCacheError("synthetic cache storage failure")

    monkeypatch.setattr(
        jpeg_thumbnail_cache, "get_jpeg_thumbnail_cache", lambda: FailingCache()
    )
    with pytest.raises(HTTPException) as error:
        gallery._thumbnail_response(b"synthetic-avif", "image/avif", _request(), "jpeg")
    assert error.value.status_code == 503
    assert "synthetic cache storage failure" in error.value.detail


def test_synthetic_avif_to_jpeg_quality_thresholds():
    cv2 = pytest.importorskip("cv2")
    numpy = pytest.importorskip("numpy")
    pyvips = pytest.importorskip("pyvips")
    from routes.gallery import _convert_avif_to_jpeg

    width, height = 640, 360
    x = numpy.linspace(0, 255, width, dtype=numpy.uint8)
    y = numpy.linspace(0, 255, height, dtype=numpy.uint8)[:, None]
    rgb = numpy.empty((height, width, 3), dtype=numpy.uint8)
    rgb[:, :, 0] = x
    rgb[:, :, 1] = y
    rgb[:, :, 2] = ((x.astype(numpy.uint16) + y.astype(numpy.uint16)) // 2).astype(
        numpy.uint8
    )
    source = pyvips.Image.new_from_memory(rgb.tobytes(), width, height, 3, "uchar")
    avif_data = source.write_to_buffer(".avif[Q=85]")
    jpeg_data = _convert_avif_to_jpeg(avif_data, 85)
    avif = pyvips.Image.new_from_buffer(avif_data, "")
    jpeg = pyvips.Image.new_from_buffer(jpeg_data, "")

    assert (jpeg.width, jpeg.height, jpeg.bands) == (width, height, 3)
    avif_pixels = numpy.frombuffer(avif.write_to_memory(), dtype=numpy.uint8).reshape(
        height, width, avif.bands
    )[:, :, :3].astype(numpy.float64)
    jpeg_pixels = numpy.frombuffer(jpeg.write_to_memory(), dtype=numpy.uint8).reshape(
        height, width, jpeg.bands
    )[:, :, :3].astype(numpy.float64)
    mse = numpy.mean((avif_pixels - jpeg_pixels) ** 2)
    psnr = float("inf") if mse == 0 else 10 * numpy.log10((255**2) / mse)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(avif_pixels, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(jpeg_pixels, (11, 11), 1.5)
    sigma_x = cv2.GaussianBlur(avif_pixels**2, (11, 11), 1.5) - mu_x**2
    sigma_y = cv2.GaussianBlur(jpeg_pixels**2, (11, 11), 1.5) - mu_y**2
    sigma_xy = cv2.GaussianBlur(avif_pixels * jpeg_pixels, (11, 11), 1.5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    )
    ssim = float(ssim_map.mean())

    assert psnr >= 35, f"PSNR {psnr:.3f} dB is below 35 dB"
    assert ssim >= 0.98, f"SSIM {ssim:.5f} is below 0.98"


def test_alpha_avif_is_rejected_without_compositing():
    pyvips = pytest.importorskip("pyvips")
    from routes.gallery import _convert_avif_to_jpeg

    rgba = bytes([255, 0, 0, 128]) * 16
    source = pyvips.Image.new_from_memory(rgba, 4, 4, 4, "uchar")
    avif_data = source.write_to_buffer(".avif[Q=85]")
    with pytest.raises(JpegConversionError, match="contains alpha"):
        _convert_avif_to_jpeg(avif_data, 85)


def test_metadata_contains_no_permanent_thumbnail_table(tmp_path):
    cache = _cache(tmp_path / "jpeg")
    cache.get_or_create(b"source", lambda _source, _quality: _jpeg())
    with sqlite3.connect(cache.db_path) as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert tables == {"entries", "leases", "metrics"}
