"""Regression tests for the scan/thumbnail metadata contract."""

from __future__ import annotations

def _files_schema(connection):
    from sqlalchemy import text

    connection.execute(text("""
        CREATE TABLE files (
            id INTEGER PRIMARY KEY,
            absolute_path TEXT NOT NULL,
            relative_path TEXT NOT NULL UNIQUE,
            filename TEXT NOT NULL,
            extension TEXT NOT NULL,
            size INTEGER NOT NULL,
            file_sha512 TEXT,
            width INTEGER DEFAULT 0,
            height INTEGER DEFAULT 0,
            resolution INTEGER DEFAULT 0,
            created_time TEXT,
            modified_time TEXT,
            file_type TEXT NOT NULL,
            thumbnail_path TEXT DEFAULT '',
            has_thumbnail INTEGER DEFAULT 0
        );
    """))


def test_existing_thumbnail_hit_can_recover_dimensions(monkeypatch):
    from services import thumbnail, thumb_store

    class Store:
        def exists(self, key):
            assert key == "folder/image"
            return True

    monkeypatch.setattr(thumb_store, "get_thumb_store", lambda: Store())
    monkeypatch.setattr(
        thumbnail,
        "_read_source_dimensions",
        lambda *args, **kwargs: (1920, 1080, "header"),
    )

    result = thumbnail.generate_thumbnail(
        r"X:\folder\image.jpg", "folder/image.jpg", ".jpg", "image",
        require_dimensions=True,
    )

    assert result["success"] is True
    assert result["artifact_created"] is False
    assert (result["orig_width"], result["orig_height"]) == (1920, 1080)
    assert result["metadata_recovered"] is True


def test_encode_failure_keeps_dimensions_obtained_before_encode(monkeypatch):
    from services import thumbnail, thumb_store

    class Store:
        def exists(self, key):
            return False

        def save(self, *args, **kwargs):
            raise AssertionError("failed encode must not write a BLOB")

    monkeypatch.setattr(thumb_store, "get_thumb_store", lambda: Store())
    monkeypatch.setattr(
        thumbnail,
        "_generate_image_bytes_pyvips",
        lambda *args, **kwargs: (False, b"", "", 1600, 900),
    )
    monkeypatch.setattr(
        thumbnail,
        "_generate_image_bytes_pillow",
        lambda *args, **kwargs: (False, b"", "", 1600, 900, "thumbnail_encode_failed"),
    )

    result = thumbnail.generate_thumbnail(
        r"X:\image.jpg", "image.jpg", ".jpg", "image",
        require_dimensions=True,
    )

    assert result["success"] is False
    assert (result["orig_width"], result["orig_height"]) == (1600, 900)


def test_metadata_upsert_does_not_replace_known_dimensions_with_unknown(monkeypatch):
    import models.database as database
    from models import file_info
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _files_schema(connection)
        connection.execute(
            text(
                """
                INSERT INTO files (
                    id, absolute_path, relative_path, filename, extension, size,
                    file_sha512, width, height, resolution, file_type
                ) VALUES (1, :absolute_path, :relative_path, :filename, :extension,
                          10, '', 1920, 1080, 2073600, 'image')
                """
            ),
            {
                "absolute_path": r"X:\image.jpg",
                "relative_path": "image.jpg",
                "filename": "image.jpg",
                "extension": ".jpg",
            },
        )

    monkeypatch.setattr(database, "get_engine", lambda: engine)
    file_info.sync_metadata_to_db(
        [{
            "absolute_path": r"X:\image.jpg",
            "relative_path": "image.jpg",
            "filename": "image.jpg",
            "extension": ".jpg",
            "size": 10,
            "file_sha512": "",
            "width": 0,
            "height": 0,
            "resolution": 0,
            "created_time": None,
            "modified_time": None,
            "file_type": "image",
        }]
    )

    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT width, height, resolution FROM files WHERE id=1")
        ).one() == (1920, 1080, 2073600)


def test_replacement_sync_can_explicitly_invalidate_dimensions(monkeypatch):
    import models.database as database
    from models import file_info
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _files_schema(connection)
        connection.execute(
            text(
                """
                INSERT INTO files (
                    id, absolute_path, relative_path, filename, extension, size,
                    file_sha512, width, height, resolution, file_type
                ) VALUES (1, :absolute_path, :relative_path, :filename, :extension,
                          10, '', 1920, 1080, 2073600, 'image')
                """
            ),
            {
                "absolute_path": r"X:\image.jpg",
                "relative_path": "image.jpg",
                "filename": "image.jpg",
                "extension": ".jpg",
            },
        )

    monkeypatch.setattr(database, "get_engine", lambda: engine)
    row = {
        "absolute_path": r"X:\image.jpg",
        "relative_path": "image.jpg",
        "filename": "image.jpg",
        "extension": ".jpg",
        "size": 11,
        "file_sha512": "",
        "width": 0,
        "height": 0,
        "resolution": 0,
        "created_time": None,
        "modified_time": None,
        "file_type": "image",
    }
    file_info.sync_metadata_to_db([row], preserve_existing_dimensions=False)

    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT width, height, resolution FROM files WHERE id=1")
        ).one() == (0, 0, 0)


def test_writeback_keeps_dimensions_when_thumbnail_encoding_fails(monkeypatch):
    import models.database as database
    from services import initializer
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _files_schema(connection)
        connection.execute(
            text(
                """
                INSERT INTO files (
                    id, absolute_path, relative_path, filename, extension, size,
                    file_sha512, width, height, resolution, file_type
                ) VALUES (1, :absolute_path, :relative_path, :filename, :extension,
                          10, '', 0, 0, 0, 'image')
                """
            ),
            {
                "absolute_path": r"X:\image.jpg",
                "relative_path": "image.jpg",
                "filename": "image.jpg",
                "extension": ".jpg",
            },
        )

    monkeypatch.setattr(database, "get_engine", lambda: engine)
    initializer._update_thumbnail_paths([{
        "relative_path": "image.jpg",
        "success": False,
        "orig_width": 1600,
        "orig_height": 900,
    }])

    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT width, height, resolution, has_thumbnail FROM files WHERE id=1")
        ).one() == (1600, 900, 1440000, 0)


def test_batch_requires_dimensions_and_allows_per_record_overwrite(monkeypatch):
    from services import thumbnail

    calls = []

    def fake_generate(src, rel, ext, file_type, **kwargs):
        calls.append((rel, kwargs))
        return {
            "relative_path": rel,
            "success": True,
            "orig_width": 100,
            "orig_height": 50,
        }

    monkeypatch.setattr(thumbnail, "generate_thumbnail", fake_generate)
    monkeypatch.setattr(thumbnail, "_thumb_workers", lambda: 1)
    thumbnail.generate_thumbnails_batch([
        {
            "absolute_path": r"X:\a.jpg",
            "relative_path": "a.jpg",
            "extension": ".jpg",
            "file_type": "image",
            "overwrite": True,
        },
        {
            "absolute_path": r"X:\b.jpg",
            "relative_path": "b.jpg",
            "extension": ".jpg",
            "file_type": "image",
        },
    ])

    assert [item[0] for item in calls] == ["a.jpg", "b.jpg"]
    assert calls[0][1]["require_dimensions"] is True
    assert calls[0][1]["overwrite"] is True
    assert calls[1][1]["require_dimensions"] is True
    assert calls[1][1]["overwrite"] is False


def test_failure_record_uses_file_id_and_source_fingerprint(monkeypatch):
    from services import signature_store, signatures, thumbnail

    captured = []
    monkeypatch.setattr(signatures, "thumbnail_signature", lambda: "CURRENT")
    monkeypatch.setattr(
        signature_store,
        "record_failures_batch",
        lambda rows: captured.extend(rows),
    )

    thumbnail._record_thumbnail_failures(
        [{
            "id": 42,
            "relative_path": "broken.jpg",
            "extension": ".jpg",
            "size": 123,
            "absolute_path": r"X:\broken.jpg",
        }],
        [{
            "relative_path": "broken.jpg",
            "success": False,
            "error_code": "image_header_unrecognized",
            "diagnostic": {
                "failure_stage": "decoder_identify",
                "failure_class": "content_not_image",
                "reason_key": "image_header_unrecognized",
                "reason_text": "bad header",
                "retry_disposition": "skip_until_source_or_config_changes",
            },
        }],
    )

    assert len(captured) == 1
    assert captured[0]["file_id"] == 42
    assert captured[0]["signature"] == "CURRENT"
    assert captured[0]["source_size"] == 123


def test_gallery_keeps_unknown_cards_stable_without_natural_ratio_relayout():
    from pathlib import Path

    source = Path(__file__).parents[1] / "static" / "js" / "gallery.js"
    text = source.read_text(encoding="utf-8")
    assert "_dimensionFallbacks" not in text
    assert "naturalWidth" not in text
    assert "naturalHeight" not in text
    assert "_scheduleDimensionFallbackRelayout" not in text
    assert "objectFit = hasDimensions ? 'cover' : 'contain'" in text
    assert "return 1;" in text
