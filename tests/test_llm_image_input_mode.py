import base64
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from services import llm_description, llm_provider_registry as reg


def _make_jpeg_bytes(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _decoded_size(b64: str) -> tuple[int, int]:
    with Image.open(BytesIO(base64.b64decode(b64))) as img:
        return img.size


def _make_runtime(mode: str, max_image_size: int = 2048) -> reg.LLMRuntimeConfig:
    return reg.LLMRuntimeConfig(
        provider_id="test",
        provider_name="Test",
        api_type="openai_compatible",
        base_url="http://127.0.0.1:8000/v1",
        api_key="",
        model="test-vlm",
        max_image_size=max_image_size,
        image_input_mode=mode,
    )


def test_provider_normalises_image_input_mode():
    for mode in ("original", "smart", "thumbnail"):
        p = reg._normalise_provider(
            {"id": "p1", "name": "P1", "base_url": "http://127.0.0.1:8000/v1", "model": "m1", "image_input_mode": mode}
        )
        assert p["image_input_mode"] == mode

    with pytest.raises(ValueError, match="unsupported image_input_mode"):
        reg._normalise_provider(
            {"id": "p1", "name": "P1", "base_url": "http://127.0.0.1:8000/v1", "model": "m1", "image_input_mode": "invalid"}
        )


def test_resize_and_encode_modes_original_thumbnail_and_smart(tmp_path, monkeypatch):
    src_dir = tmp_path / "library"
    src_dir.mkdir()
    normal_img = src_dir / "photo.jpg"
    tall_img = src_dir / "long_chat.jpg"
    normal_img.write_bytes(_make_jpeg_bytes((1600, 1200), (200, 50, 50)))
    tall_img.write_bytes(_make_jpeg_bytes((400, 1400), (50, 200, 50)))

    # Fake thumb_store returning smaller thumbnails (320x240 normal, 100x350 tall)
    thumbs = {
        "photo.jpg": _make_jpeg_bytes((320, 240), (200, 50, 50)),
        "long_chat.jpg": _make_jpeg_bytes((100, 350), (50, 200, 50)),
    }

    class _FakeThumbStore:
        def load(self, key: str):
            for name, payload in thumbs.items():
                if key.endswith(name) or name in key:
                    return payload, "image/jpeg"
            return None, None

    import config
    monkeypatch.setattr(config, "SOURCE_DIR", str(src_dir))
    import services.thumb_store as ts_mod

    monkeypatch.setattr(ts_mod, "get_thumb_store", lambda: _FakeThumbStore())
    monkeypatch.setattr(ts_mod, "make_thumbnail_key", lambda rel: rel.replace("\\", "/"))

    # 1. original -> always reads 1600x1200 original
    b64_orig, err = llm_description._resize_and_encode(str(normal_img), runtime=_make_runtime("original"))
    assert err == "" and _decoded_size(b64_orig) == (1600, 1200)

    # 2. thumbnail -> reads 320x240 thumbnail from thumb_store
    b64_thumb, err = llm_description._resize_and_encode(str(normal_img), runtime=_make_runtime("thumbnail"))
    assert err == "" and _decoded_size(b64_thumb) == (320, 240)

    # 3. smart on normal image without text tags -> reads 320x240 thumbnail
    monkeypatch.setattr(llm_description, "_file_has_text_or_doc_tags", lambda rel: False)
    b64_smart_norm, err = llm_description._resize_and_encode(str(normal_img), runtime=_make_runtime("smart"))
    assert err == "" and _decoded_size(b64_smart_norm) == (320, 240)

    # 4. smart on tall image (aspect 3.5 > 2.5) -> falls back to 400x1400 original
    b64_smart_tall, err = llm_description._resize_and_encode(str(tall_img), runtime=_make_runtime("smart"))
    assert err == "" and _decoded_size(b64_smart_tall) == (400, 1400)

    # 5. smart on normal image WITH text/screenshot tag -> falls back to 1600x1200 original
    monkeypatch.setattr(llm_description, "_file_has_text_or_doc_tags", lambda rel: True)
    b64_smart_text, err = llm_description._resize_and_encode(str(normal_img), runtime=_make_runtime("smart"))
    assert err == "" and _decoded_size(b64_smart_text) == (1600, 1200)


def test_smart_tag_lookup_queries_real_tag_store_tables(tmp_path, monkeypatch):
    import sqlite3
    import config
    from services import tag_store

    files_db = tmp_path / "files.db"
    wd_db = tmp_path / "tags_wd.db"
    ram_db = tmp_path / "tags_ram.db"

    fc = sqlite3.connect(files_db)
    fc.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, relative_path TEXT UNIQUE)")
    fc.execute("INSERT INTO files (id, relative_path) VALUES (1, 'shot.jpg'), (2, 'cat.jpg')")
    fc.commit()
    fc.close()

    for db_p, src, tag_name, fid in ((wd_db, "wd", "screenshot", 1), (ram_db, "ram", "cat", 2)):
        c = sqlite3.connect(db_p)
        c.execute("CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT UNIQUE)")
        c.execute("CREATE TABLE file_tags (id INTEGER PRIMARY KEY, file_id INTEGER, tag_id INTEGER, source TEXT)")
        c.execute("INSERT INTO tags (id, name) VALUES (10, ?)", (tag_name,))
        c.execute("INSERT INTO file_tags (file_id, tag_id, source) VALUES (?, 10, ?)", (fid, src))
        c.commit()
        c.close()

    monkeypatch.setattr(config, "DATABASE_PATH", str(files_db))
    monkeypatch.setattr(tag_store, "tag_store_path", lambda s: str(wd_db if s == "wd" else ram_db))
    llm_description._SMART_TAG_IDS_CACHE.clear()
    if hasattr(llm_description._SMART_RO_LOCAL, "conns"):
        for conn in llm_description._SMART_RO_LOCAL.conns.values():
            conn.close()
        llm_description._SMART_RO_LOCAL.conns.clear()

    assert llm_description._file_has_text_or_doc_tags("shot.jpg") is True
    assert llm_description._file_has_text_or_doc_tags("cat.jpg") is False


def test_offline_unplugged_hdd_uses_nvme_thumbnail_in_thumbnail_and_smart_modes(tmp_path, monkeypatch):
    import config
    import services.thumb_store as ts_mod

    # Simulate an unplugged drive path that does NOT exist on disk
    unplugged_dir = tmp_path / "offline_hdd"
    missing_img = unplugged_dir / "folder" / "tall_shot.jpg"
    assert not missing_img.exists()

    thumb_payload = _make_jpeg_bytes((120, 400), (10, 120, 220))  # aspect 3.3 > 2.5

    class _FakeThumbStore:
        def exists(self, key: str) -> bool:
            return "tall_shot.jpg" in key

        def load(self, key: str):
            return (thumb_payload, "image/jpeg") if "tall_shot.jpg" in key else (None, None)

    monkeypatch.setattr(config, "SOURCE_DIR", str(unplugged_dir))
    monkeypatch.setattr(ts_mod, "get_thumb_store", lambda: _FakeThumbStore())
    monkeypatch.setattr(ts_mod, "make_thumbnail_key", lambda rel: rel.replace("\\", "/"))

    # thumbnail & smart allow offline image when thumb exists; original & video do NOT
    assert llm_description._can_use_offline_thumbnail(str(missing_img), "image", _make_runtime("thumbnail")) is True
    assert llm_description._can_use_offline_thumbnail(str(missing_img), "image", _make_runtime("smart")) is True
    assert llm_description._can_use_offline_thumbnail(str(missing_img), "image", _make_runtime("original")) is False
    assert llm_description._can_use_offline_thumbnail(str(missing_img), "video", _make_runtime("thumbnail")) is False

    # Even for a tall image in smart mode, when HDD is unplugged it gracefully uses the NVMe thumbnail
    b64_sm, err_sm = llm_description._resize_and_encode(str(missing_img), runtime=_make_runtime("smart"))
    assert err_sm == "" and _decoded_size(b64_sm) == (120, 400)
    b64_th, err_th = llm_description._resize_and_encode(str(missing_img), runtime=_make_runtime("thumbnail"))
    assert err_th == "" and _decoded_size(b64_th) == (120, 400)


