# PURPOSE: Regression tests for safe, idempotent face-persistence repair.
# WHEN: Run when face resume truth, persistence audit, or repair SQL changes.
# MAINTAIN: Use tiny SQLite fixtures and assert no ambiguous state is invented.
# DO NOT: Read media or invoke face models.
import sqlite3


def _databases(tmp_path):
    files = tmp_path / "files.db"
    faces = tmp_path / "faces.db"
    sig = tmp_path / "sig.db"
    connection = sqlite3.connect(files)
    connection.execute("CREATE TABLE files (id INTEGER PRIMARY KEY)")
    connection.executemany("INSERT INTO files VALUES (?)", [(1,), (2,), (3,)])
    connection.commit()
    connection.close()
    connection = sqlite3.connect(sig)
    connection.execute("CREATE TABLE artifact_sig (file_id INTEGER, dimension TEXT, signature TEXT, updated_at REAL, PRIMARY KEY(file_id,dimension))")
    connection.execute("CREATE TABLE artifact_failure (file_id INTEGER, dimension TEXT, signature TEXT, retry_disposition TEXT, PRIMARY KEY(file_id,dimension))")
    connection.executemany(
        "INSERT INTO artifact_sig VALUES (?,?,?,?)",
        [(1, "face", "current", 1.0), (2, "face", "current", 1.0)],
    )
    connection.commit()
    connection.close()
    connection = sqlite3.connect(faces)
    connection.execute("CREATE TABLE faces (id INTEGER PRIMARY KEY, file_id INTEGER, person_id INTEGER, embedding BLOB)")
    connection.executemany(
        "INSERT INTO faces VALUES (?,?,?,?)", [(1, 1, 7, b"12345678"), (2, 1, 7, b"12345678")]
    )
    connection.execute("CREATE TABLE face_scans (file_id INTEGER PRIMARY KEY, signature TEXT NOT NULL, face_count INTEGER NOT NULL, updated_at REAL NOT NULL)")
    connection.execute("CREATE TABLE persons (id INTEGER PRIMARY KEY, face_count INTEGER, cover_face_id INTEGER, updated_time TEXT)")
    connection.execute("INSERT INTO persons VALUES (7,99,1,NULL)")
    connection.commit()
    connection.close()
    return files, faces, sig


def test_repair_is_conservative_and_idempotent(tmp_path):
    from services.persistence_repair import audit_face_persistence, repair_proven_face_state

    files, faces, sig = _databases(tmp_path)
    preview = repair_proven_face_state(
        faces_db=faces, signature_db=sig, files_db=files, apply=False
    )
    assert preview["eligible_face_scans"] == 1
    assert preview["ambiguous_reprocess_required"] == 1
    assert preview["inserted_face_scans"] == 0

    applied = repair_proven_face_state(
        faces_db=faces, signature_db=sig, files_db=files, apply=True
    )
    assert applied["inserted_face_scans"] == 1
    assert applied["updated_person_counts"] == 1
    audit = audit_face_persistence(faces_db=faces, signature_db=sig, files_db=files)
    assert audit["face_scans"]["proven_backfill_candidates"] == 0
    assert audit["face_scans"]["ambiguous_signed_without_faces_or_scan"] == 1
    assert audit["database"]["quick_check"] == "deferred_to_face_deep_audit"
    assert audit["persons"]["cover_membership_mismatches"] == 0
    connection = sqlite3.connect(faces)
    assert connection.execute("SELECT signature,face_count FROM face_scans WHERE file_id=1").fetchone() == ("current", 2)
    assert connection.execute("SELECT COUNT(*) FROM face_scans WHERE file_id=2").fetchone()[0] == 0
    assert connection.execute("SELECT face_count FROM persons WHERE id=7").fetchone()[0] == 2
    connection.close()

    repeated = repair_proven_face_state(
        faces_db=faces, signature_db=sig, files_db=files, apply=True
    )
    assert repeated["inserted_face_scans"] == 0
    assert repeated["updated_person_counts"] == 0


def test_face_progress_scope_uses_scans_only(tmp_path, monkeypatch):
    import config
    from services import face_progress

    monkeypatch.setattr(config, "FACES_DB_PATH", str(tmp_path / "faces.db"))
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(tmp_path / "sig.db"))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(tmp_path / "thumb_sig.db"),
        "tags_wd": str(tmp_path / "tag_sig.db"),
        "tags_ram": str(tmp_path / "tag_sig.db"),
        "scene": str(tmp_path / "tag_sig.db"),
        "face": str(tmp_path / "face_sig.db"),
        "search": str(tmp_path / "search_sig.db"),
        "color": str(tmp_path / "color_sig.db"),
    })

    face_progress.mark_scanned(1, "current", 0)
    face_progress.mark_scanned(2, "old", 0)
    assert face_progress.files_to_process("current", [1, 2, 3], "stale") == [2]
    assert face_progress.files_to_process("current", [1, 2, 3], "stale_missing") == [2, 3]
    assert face_progress.files_to_process("current", [1, 2, 3], "all") == [1, 2, 3]


def test_face_audit_closes_scans_terminal_retryable_and_manual(tmp_path):
    from services.persistence_repair import audit_face_persistence

    files, faces, sig = _databases(tmp_path)
    connection = sqlite3.connect(files)
    connection.executemany("INSERT INTO files VALUES (?)", [(4,), (5,)])
    connection.commit()
    connection.close()
    connection = sqlite3.connect(faces)
    connection.executemany(
        "INSERT INTO face_scans VALUES (?,?,?,?)",
        [(1, "current", 2, 1.0), (2, "current", 0, 1.0)],
    )
    connection.commit()
    connection.close()
    connection = sqlite3.connect(sig)
    connection.executemany(
        "INSERT INTO artifact_failure VALUES (?,?,?,?)",
        [
            (3, "face", "current", "skip_until_source_or_config_changes"),
            (4, "face", "current", "retry_next_run"),
            (5, "face", "current", "manual_review_required"),
        ],
    )
    connection.commit()
    connection.close()

    report = audit_face_persistence(
        faces_db=faces,
        signature_db=sig,
        files_db=files,
        universe_ids=[1, 2, 3, 4, 5],
        current_signature="current",
    )
    current = report["current_universe"]
    assert current["current_scans"] == 2
    assert current["zero_face_scans"] == 1
    assert current["terminal_failures"] == 1
    assert current["retryable_failures"] == 1
    assert current["manual_review_required"] == 1
    assert current["actionable_missing"] == 1
    assert current["closure_total"] == current["files"] == 5
    assert current["processing_complete"] is False
    assert current["cluster_eligible"] is False


def test_terminal_source_failures_are_complete_but_not_source_healthy(tmp_path):
    from services.persistence_repair import audit_face_persistence

    files, faces, sig = _databases(tmp_path)
    connection = sqlite3.connect(faces)
    connection.executemany(
        "INSERT INTO face_scans VALUES (?,?,?,?)",
        [(1, "current", 2, 1.0), (2, "current", 0, 1.0)],
    )
    connection.execute("UPDATE persons SET face_count=2 WHERE id=7")
    connection.commit()
    connection.close()
    connection = sqlite3.connect(sig)
    connection.execute(
        "INSERT INTO artifact_failure VALUES (?,?,?,?)",
        (3, "face", "current", "skip_until_source_or_config_changes"),
    )
    connection.commit()
    connection.close()
    report = audit_face_persistence(
        faces_db=faces,
        signature_db=sig,
        files_db=files,
        universe_ids=[1, 2, 3],
        current_signature="current",
    )
    current = report["current_universe"]
    assert current["processing_complete"] is True
    assert current["source_quality_healthy"] is False
    assert current["cluster_eligible"] is True
    assert report["healthy"] is True


def test_database_universe_audit_keeps_closure_inside_sql(tmp_path):
    from services.persistence_repair import audit_face_persistence

    files, faces, sig = _databases(tmp_path)
    connection = sqlite3.connect(files)
    connection.execute("ALTER TABLE files ADD COLUMN file_type TEXT DEFAULT 'image'")
    connection.commit()
    connection.close()
    report = audit_face_persistence(
        faces_db=faces,
        signature_db=sig,
        files_db=files,
        current_signature="current",
        database_universe=True,
    )
    current = report["current_universe"]
    assert current["files"] == 3
    assert current["closure_total"] == 3


def test_repair_persistence_cli_defaults_to_preview():
    import cli

    args = cli.build_parser().parse_args(["--profile", "local", "repair-persistence"])
    assert args.profile == "local"
    assert args.apply is False
    assert args.func is cli.cmd_repair_persistence
