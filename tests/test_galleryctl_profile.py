# PURPOSE: Lock the public galleryctl profile snapshot and verification commands.
# WHEN: Existing Gallery profile migration or CLI dispatch changes.
# MAINTAIN: Exercise the real CLI against synthetic profile files.
# DO NOT: Read user media, run Docker, or modify protected data.
import json
import sqlite3


def _inputs(tmp_path):
    library = tmp_path / "library"
    profile = tmp_path / "profile"
    library.mkdir()
    profile.mkdir()
    (library / "one.jpg").write_bytes(b"one")
    with sqlite3.connect(profile / "test_files.db") as connection:
        connection.execute(
            "CREATE TABLE files (id INTEGER PRIMARY KEY, absolute_path TEXT, "
            "relative_path TEXT UNIQUE, file_type TEXT)"
        )
        connection.execute(
            "INSERT INTO files VALUES (1, ?, ?, ?)",
            (r"E:\old\one.jpg", "one.jpg", "image"),
        )
    return library, profile


def test_galleryctl_profile_snapshot_and_verify(tmp_path, capsys):
    from galleryctl.__main__ import main

    library, profile = _inputs(tmp_path)
    bundle = tmp_path / "test.galleryprofile"
    assert main([
        "profile", "snapshot",
        "--source", str(profile),
        "--library", str(library),
        "--output", str(bundle),
        "--profile", "test",
        "--expected-files", "1",
        "--expected-images", "1",
    ]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created == {
        "action": "snapshot",
        "database_count": 1,
        "database_summary": {
            "file_count": 1,
            "image_count": 1,
            "missing_source_count": 0,
        },
        "file_count": 1,
        "profile": "test",
        "status": "passed",
    }

    assert main(["profile", "verify", "--bundle", str(bundle)]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified == {**created, "action": "verify"}
