# PURPOSE: Tests for same-path replacement detection during incremental gallery scans.
# WHEN: Run before/after changing services.initializer replacement detection.
# MAINTAIN: Use temp DBs only; no production profile or source library.
# DO NOT: Scan real libraries, open user images, or write protected database paths.
from datetime import datetime
import types


def _reset_database_bindings():
    import models.database as mdb

    for name in list(vars(mdb)):
        if name.endswith(("_engine", "_session_factory", "_async_engine", "_async_factory")):
            if not isinstance(getattr(mdb, name), types.FunctionType):
                setattr(mdb, name, None)


def test_detect_replaced_files_clears_sha_and_signatures(tmp_path, monkeypatch):
    import config

    db = tmp_path / "db"
    db.mkdir()
    monkeypatch.setattr(config, "CURRENT_PROFILE", "replace_test")
    monkeypatch.setattr(config, "DATABASE_DIR", str(db))
    monkeypatch.setattr(config, "DATABASE_PATH", str(db / "files.db"))
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(db / "sig.db"))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(db / "thumb_sig.db"),
        "tags_wd": str(db / "tag_sig.db"),
        "tags_ram": str(db / "tag_sig.db"),
        "scene": str(db / "tag_sig.db"),
        "face": str(db / "face_sig.db"),
        "search": str(db / "search_sig.db"),
        "color": str(db / "color_sig.db"),
    })


    _reset_database_bindings()

    from models.database import File, get_session, init_db
    from services import signature_store
    from services.initializer import _detect_replaced_files

    init_db()
    session = get_session()
    try:
        row = File(
            absolute_path=str(tmp_path / "src" / "a.jpg"),
            relative_path="a.jpg",
            filename="a.jpg",
            extension=".jpg",
            size=100,
            file_sha512="OLD_SHA",
            modified_time=datetime(2026, 1, 1, 1, 0, 0),
            file_type="image",
        )
        session.add(row)
        session.commit()
        fid = row.id

        signature_store.record_signature(fid, "search", "OLD_SIG")
        signature_store.record_failures_batch([{
            'file_id': fid,
            'dimension': 'thumbnail',
            'signature': 'OLD_THUMB_SIG',
            'error_code': 'image_header_unrecognized',
            'failure_stage': 'decoder_identify',
            'failure_class': 'content_not_image',
            'reason_key': 'image_header_unrecognized',
            'reason_text': 'Declared image bytes do not contain a recognized image header.',
            'retry_disposition': 'skip_until_source_or_config_changes',
            'declared_extension': '.jpg',
            'observed_format': 'unknown',
            'observed_mime': 'application/octet-stream',
            'diagnostic_version': 1,
        }])
        changed = _detect_replaced_files(session, [{
            "relative_path": "a.jpg",
            "size": 200,
            "modified_time": datetime(2026, 1, 1, 2, 0, 0),
            "absolute_path": str(tmp_path / "src" / "a.jpg"),
            "filename": "a.jpg",
            "extension": ".jpg",
            "file_type": "image",
        }], {"a.jpg"})

        session.expire_all()
        refreshed = session.query(File).filter_by(id=fid).first()
        assert changed and changed[0]["relative_path"] == "a.jpg"
        assert refreshed.file_sha512 == ""
        assert (refreshed.width, refreshed.height, refreshed.resolution) == (0, 0, 0)
        assert (refreshed.has_thumbnail, refreshed.thumbnail_path) == (0, "")
        assert signature_store.get_signature(fid, "search") is None
        assert signature_store.current_failure_file_ids('thumbnail', 'OLD_THUMB_SIG') == set()
    finally:
        session.close()
