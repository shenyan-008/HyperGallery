# PURPOSE: Verify numeric-only Places365 completion auditing across separate SQLite databases.
# WHEN: Change scene signatures, ranked top-25 persistence, or completion checks.
# MAINTAIN: Use temporary numeric IDs and synthetic labels only.
# DO NOT: Open profile databases, source libraries, or media content.
import sqlite3


def test_scene_completion_audit_requires_current_signature_and_ranked_top_25(tmp_path):
    from scripts.audit_scene_completion import audit_databases

    files_path = tmp_path / "files.db"
    tags_path = tmp_path / "tags.db"
    signatures_path = tmp_path / "signatures.db"
    files = sqlite3.connect(files_path)
    files.execute(
        "CREATE TABLE files (id INTEGER PRIMARY KEY, is_excluded INTEGER, file_type TEXT)"
    )
    files.executemany(
        "INSERT INTO files VALUES (?,?,?)",
        [(1, 0, "image"), (2, 0, "image"), (3, 1, "image")],
    )
    files.commit()
    files.close()
    tags = sqlite3.connect(tags_path)
    tags.execute(
        "CREATE TABLE file_tags "
        "(file_id INTEGER, tag_id INTEGER, source TEXT, rank INTEGER)"
    )
    tags.executemany(
        "INSERT INTO file_tags VALUES (?, ?, 'scene', ?)",
        [(1, tag_id, rank) for rank, tag_id in enumerate(range(10, 35), start=1)]
        + [(2, tag_id, rank) for rank, tag_id in enumerate(range(10, 34), start=1)]
        + [(3, tag_id, rank) for rank, tag_id in enumerate(range(10, 35), start=1)],
    )
    tags.commit()
    tags.close()
    signatures = sqlite3.connect(signatures_path)
    signatures.execute(
        "CREATE TABLE artifact_sig (file_id INTEGER, dimension TEXT, signature TEXT)"
    )
    signatures.execute(
        "CREATE TABLE artifact_failure (file_id INTEGER, dimension TEXT, signature TEXT)"
    )
    signatures.executemany(
        "INSERT INTO artifact_sig VALUES (?, 'scene', ?)",
        [(1, "current"), (2, "old"), (3, "current")],
    )
    signatures.execute(
        "INSERT INTO artifact_failure VALUES (2, 'scene', 'current')"
    )
    signatures.commit()
    signatures.close()

    result = audit_databases(files_path, tags_path, signatures_path, "current")

    assert result["eligible_files"] == 2
    assert result["ranked_top25_files"] == 1
    assert result["current_signatures"] == 1
    assert result["signed_with_ranked_top25"] == 1
    assert result["current_failures"] == 1
    assert result["sample_scene_tag_id"] == 10
    assert result["sample_scene_tag_file_count"] == 3
    assert result["min_scene_labels"] == 24
    assert result["max_scene_labels"] == 25
    assert set(result["quick_check"].values()) == {"ok"}
