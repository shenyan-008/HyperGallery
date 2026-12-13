"""Regression tests for explicit thumbnail writeback failures (P0-10)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text


def _files_schema(connection):
    connection.execute(text("""
        CREATE TABLE files (
            id INTEGER PRIMARY KEY,
            relative_path TEXT NOT NULL UNIQUE,
            thumbnail_path TEXT DEFAULT '',
            has_thumbnail INTEGER DEFAULT 0,
            width INTEGER DEFAULT 0,
            height INTEGER DEFAULT 0,
            resolution INTEGER DEFAULT 0
        )
    """))


def _failure_row():
    return {
        "id": 7,
        "relative_path": "folder/7.jpg",
        "extension": ".jpg",
        "size": 10,
        "absolute_path": r"X:\folder\7.jpg",
    }


def _failure_result():
    return {
        "file_id": 7,
        "relative_path": "folder/7.jpg",
        "success": False,
        "error_code": "thumbnail_encode_failed",
    }


def test_failure_record_writer_error_propagates_by_default(monkeypatch):
    """A failed-evidence write must not degrade into a warning-only success."""
    from services import signature_store, thumbnail

    def fail(_rows):
        raise OSError("signature store unavailable")

    monkeypatch.setattr(signature_store, "record_failures_batch", fail)

    with pytest.raises(OSError, match="signature store unavailable"):
        thumbnail._record_thumbnail_failures(
            [_failure_row()], [_failure_result()], current_signature="sig"
        )

    # The legacy keyword remains accepted, but it must not re-enable a
    # warning-only path for a checkpoint write failure.
    with pytest.raises(OSError, match="signature store unavailable"):
        thumbnail._record_thumbnail_failures(
            [_failure_row()], [_failure_result()],
            current_signature="sig", raise_on_error=False,
        )


def test_gallery_update_guard_handles_rowcount_zero_one_and_unknown():
    """The single-file route must reject zero-row UPDATEs, including unknown targets."""
    from routes.gallery import _verify_single_thumbnail_update

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _files_schema(connection)
        connection.execute(
            text("INSERT INTO files (id, relative_path) VALUES (7, 'folder/7.jpg')")
        )

    with engine.connect() as connection:
        _verify_single_thumbnail_update(
            connection, SimpleNamespace(rowcount=1), "folder/7.jpg", "marker"
        )
        _verify_single_thumbnail_update(
            connection, SimpleNamespace(rowcount=-1), "folder/7.jpg", "marker"
        )
        with pytest.raises(RuntimeError, match="marker"):
            _verify_single_thumbnail_update(
                connection, SimpleNamespace(rowcount=0), "folder/7.jpg", "marker"
            )
        with pytest.raises(RuntimeError, match="missing"):
            _verify_single_thumbnail_update(
                connection, SimpleNamespace(rowcount=-1), "missing.jpg", "missing"
            )


def test_ondemand_signature_writer_error_is_explicit(monkeypatch):
    """The opt-in on-demand signature hook must fail the call instead of logging only."""
    from services import ondemand_pipeline, signature_store, thumbnail
    from services.thumbnail_persistence import ThumbnailPersistenceError

    source = __file__
    monkeypatch.setattr(
        thumbnail,
        "generate_thumbnail",
        lambda *args, **kwargs: {
            "success": True,
            "orig_width": 1920,
            "orig_height": 1080,
            "error_code": "",
            "diagnostic": {},
            "metadata_error": "",
        },
    )

    def fail(*args, **kwargs):
        raise OSError("signature store unavailable")

    monkeypatch.setattr(signature_store, "record_signature", fail)

    with pytest.raises(ThumbnailPersistenceError, match="signature"):
        ondemand_pipeline.process_file_ondemand(
            7,
            str(source),
            "clip.mp4",
            ".mp4",
            "video",
            record_thumbnail_signature=True,
        )


def test_batch_signature_writer_error_marks_run_failed_without_advancing_cursor(monkeypatch):
    """A checkpoint error must produce a failed run and retain its last committed id."""
    from services.thumbnail_persistence import run_thumbnail_records

    monkeypatch.setattr("services.thumbnail_persistence.os.path.isfile", lambda _path: True)

    row = {
        "id": 7,
        "relative_path": "folder/7.jpg",
        "absolute_path": r"X:\folder\7.jpg",
        "extension": ".jpg",
        "file_type": "image",
        "has_thumbnail": 0,
        "thumbnail_path": "",
    }

    result = run_thumbnail_records(
        [row],
        signature="sig",
        generate_batch=lambda tasks, **kwargs: [
            {
                "file_id": tasks[0]["file_id"],
                "relative_path": tasks[0]["relative_path"],
                "success": True,
                "orig_width": 100,
                "orig_height": 50,
            }
        ],
        metadata_writer=lambda _rows: {"updated_rows": 1},
        signature_writer=lambda _rows: (_ for _ in ()).throw(
            OSError("signature store unavailable")
        ),
    )

    assert result["status"] == "failed"
    assert result["last_committed_id"] == 0
    assert result["error_summary"][0]["stage"] == "signature"


@pytest.mark.asyncio
async def test_update_force_reset_error_is_reported(monkeypatch):
    """The update endpoint must stop when its BLOB reset cannot be completed."""
    import sqlite3

    from routes import update

    def fail_connect(*args, **kwargs):
        raise OSError("thumbnail database unavailable")

    monkeypatch.setattr(sqlite3, "connect", fail_connect)

    response = await update.trigger_thumbnail(force=1)

    assert response["status"] == "error"
    assert "缩略图数据库清理失败" in response["message"]
