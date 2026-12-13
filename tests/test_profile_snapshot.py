# PURPOSE: Prove complete Gallery profiles can be copied and verified without touching protected originals.
# WHEN: Profile snapshot, migration, packaging, or deployment behavior changes.
# MAINTAIN: Use synthetic files and SQLite only; assert every payload byte is accounted for.
# DO NOT: Read user media, write protected profiles, or depend on Docker.
import json
import os
import sqlite3

import pytest


def _profile(profile_dir, library_dir):
    library_dir.mkdir()
    (library_dir / "nested").mkdir()
    (library_dir / "one.jpg").write_bytes(b"one")
    (library_dir / "nested" / "two.png").write_bytes(b"two")
    profile_dir.mkdir()
    with sqlite3.connect(profile_dir / "test_files.db") as connection:
        connection.execute(
            "CREATE TABLE files ("
            "id INTEGER PRIMARY KEY, absolute_path TEXT UNIQUE NOT NULL, "
            "relative_path TEXT UNIQUE NOT NULL, file_type TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO files VALUES (?, ?, ?, ?)",
            [
                (7, r"E:\old\one.jpg", "one.jpg", "image"),
                (11, r"E:\old\nested\two.png", r"nested\two.png", "image"),
            ],
        )
    (profile_dir / "delta_lake").mkdir()
    (profile_dir / "delta_lake" / "state.bin").write_bytes(b"delta")
    (profile_dir / "test_features.parquet.parts").mkdir()
    (profile_dir / "test_features.parquet.parts" / "part-1.parquet").write_bytes(b"part")
    (profile_dir / "unknown.future-artifact").write_bytes(b"future")


def test_create_snapshot_copies_every_profile_file_and_preserves_source(tmp_path):
    from services.profile_snapshot import create_profile_snapshot, verify_profile_snapshot

    source = tmp_path / "source-profile"
    library = tmp_path / "library"
    destination = tmp_path / "test.galleryprofile"
    _profile(source, library)
    source_before = {
        path.relative_to(source).as_posix(): path.read_bytes()
        for path in source.rglob("*") if path.is_file()
    }

    manifest = create_profile_snapshot(
        source, library, destination, "test", expected_files=2, expected_images=2
    )

    assert verify_profile_snapshot(destination, library) == manifest
    assert {
        item["path"] for item in manifest["files"]
    } == set(source_before)
    assert manifest["database_summary"] == {
        "file_count": 2,
        "image_count": 2,
        "missing_source_count": 0,
    }
    assert manifest["sqlite"][0]["quick_check"] == "ok"
    assert manifest["sqlite"][0]["foreign_key_violations"] == 0
    assert {
        path.relative_to(source).as_posix(): path.read_bytes()
        for path in source.rglob("*") if path.is_file()
    } == source_before
    assert json.loads((destination / "profile-manifest.json").read_text("utf-8")) == manifest


def test_snapshot_rejects_incomplete_library_without_creating_final_bundle(tmp_path):
    from services.profile_snapshot import ProfileSnapshotError, create_profile_snapshot

    source = tmp_path / "source-profile"
    library = tmp_path / "library"
    destination = tmp_path / "test.galleryprofile"
    _profile(source, library)
    (library / "nested" / "two.png").unlink()

    with pytest.raises(ProfileSnapshotError, match="missing"):
        create_profile_snapshot(source, library, destination, "test")

    assert not destination.exists()
    with sqlite3.connect(source / "test_files.db") as connection:
        assert connection.execute(
            "SELECT absolute_path FROM files WHERE id=7"
        ).fetchone()[0] == r"E:\old\one.jpg"


def test_snapshot_verifier_rejects_tampered_or_extra_payload(tmp_path):
    from services.profile_snapshot import (
        ProfileSnapshotError,
        create_profile_snapshot,
        verify_profile_snapshot,
    )

    source = tmp_path / "source-profile"
    library = tmp_path / "library"
    destination = tmp_path / "test.galleryprofile"
    _profile(source, library)
    create_profile_snapshot(source, library, destination, "test")
    (destination / "payload" / "unknown.future-artifact").write_bytes(b"tampered")

    with pytest.raises(ProfileSnapshotError, match="hash"):
        verify_profile_snapshot(destination, library)

    (destination / "payload" / "unknown.future-artifact").write_bytes(b"future")
    (destination / "payload" / "unexpected").write_bytes(b"extra")
    with pytest.raises(ProfileSnapshotError, match="unexpected"):
        verify_profile_snapshot(destination, library)


def test_snapshot_requires_explicit_absolute_source_paths(tmp_path, monkeypatch):
    from services.profile_snapshot import ProfileSnapshotError, create_profile_snapshot

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ProfileSnapshotError, match="absolute"):
        create_profile_snapshot("profile", "library", tmp_path / "out", "test")


def test_snapshot_excludes_application_recycle_and_refuses_unsealed_search_stage(tmp_path):
    from services.profile_snapshot import ProfileSnapshotError, create_profile_snapshot

    source = tmp_path / "source-profile"
    library = tmp_path / "library"
    destination = tmp_path / "test.galleryprofile"
    _profile(source, library)
    recycle_file = source / ".gallery-recycle" / "search" / "old" / "artifact.bin"
    recycle_file.parent.mkdir(parents=True)
    recycle_file.write_bytes(b"recoverable-old-artifact")

    manifest = create_profile_snapshot(source, library, destination, "test")
    assert not any(item["path"].startswith(".gallery-recycle/") for item in manifest["files"])
    assert recycle_file.read_bytes() == b"recoverable-old-artifact"

    second = tmp_path / "second.galleryprofile"
    (source / "test_features.staging.sqlite").write_bytes(b"unsealed")
    with pytest.raises(ProfileSnapshotError, match="unsealed search staging"):
        create_profile_snapshot(source, library, second, "test")


def test_profile_validation_does_not_modify_wal_shared_memory(tmp_path):
    from services.profile_snapshot import validate_profile_directory

    source = tmp_path / "source-profile"
    library = tmp_path / "library"
    _profile(source, library)
    connection = sqlite3.connect(source / "test_files.db")
    assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    connection.commit()
    shared_memory = (source / "test_files.db-shm").read_bytes()
    connection.close()
    wal = source / "test_files.db-wal"
    shm = source / "test_files.db-shm"
    wal.write_bytes(b"")
    shm.write_bytes(shared_memory)
    old_time = 1_700_000_000_000_000_000
    os.utime(wal, ns=(old_time, old_time))
    os.utime(shm, ns=(old_time, old_time))
    tracked = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in source.glob("test_files.db*")
    }

    result = validate_profile_directory(
        source, library, "test", expected_files=2, expected_images=2
    )

    assert result["validated"] is True
    assert {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in source.glob("test_files.db*")
    } == tracked


def test_snapshot_rejects_nonzero_wal_before_copy(tmp_path):
    from services.profile_snapshot import ProfileSnapshotError, create_profile_snapshot

    source = tmp_path / "source-profile"
    library = tmp_path / "library"
    destination = tmp_path / "test.galleryprofile"
    _profile(source, library)
    wal = source / "test_files.db-wal"
    wal.write_bytes(b"uncheckpointed")

    with pytest.raises(ProfileSnapshotError, match="WAL"):
        create_profile_snapshot(source, library, destination, "test")

    assert wal.read_bytes() == b"uncheckpointed"
    assert not destination.exists()
