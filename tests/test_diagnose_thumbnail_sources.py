# PURPOSE: Verify path-free, read-only thumbnail source diagnosis.
# WHEN: Changing scripts/diagnose_thumbnail_sources.py.
# MAINTAIN: Use temporary databases and files only.
# DO NOT: Read user media or production databases.
import sqlite3

from PIL import Image


def test_diagnose_reports_verified_jpeg_without_paths(tmp_path, monkeypatch):
    from scripts.diagnose_thumbnail_sources import diagnose

    source = tmp_path / "source"
    source.mkdir()
    image_path = source / "one.jpg"
    Image.new("RGB", (10, 10), (1, 2, 3)).save(image_path, format="JPEG")
    database = tmp_path / "database"
    database.mkdir()
    files_db = database / "f_files.db"
    sig_db = database / "f_artifact_sig.db"
    with sqlite3.connect(files_db) as connection:
        connection.execute(
            "CREATE TABLE files (id INTEGER PRIMARY KEY, relative_path TEXT, absolute_path TEXT, "
            "extension TEXT, size INTEGER, file_type TEXT)"
        )
        connection.execute(
            "INSERT INTO files VALUES (1, 'one.jpg', ?, '.jpg', ?, 'image')",
            (str(image_path), image_path.stat().st_size),
        )
    with sqlite3.connect(sig_db) as connection:
        connection.execute("CREATE TABLE artifact_sig (file_id INTEGER, dimension TEXT)")

    monkeypatch.setenv("AISMART_PROFILE", "f")
    import config
    monkeypatch.setattr(config, "SOURCE_DIR", str(source))

    report = diagnose(database, "f", 100)

    assert report["target_count"] == 1
    assert report["sample_file_ids"] == [1]
    assert report["magic_counts"] == {"jpeg": 1}
    assert report["pillow_verify"] == {"verified": 1}
    assert "one.jpg" not in str(report)
