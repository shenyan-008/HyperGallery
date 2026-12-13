# PURPOSE: Verify numeric-only WD and RAM completion auditing across separate SQLite databases.
# WHEN: Change tag signatures, source-aware persistence, or full-library completion checks.
# MAINTAIN: Use temporary numeric IDs and synthetic tags only.
# DO NOT: Open profile databases, source libraries, or media content.
import sqlite3


def test_tag_completion_audit_binds_sources_to_current_signatures(tmp_path):
    from scripts.audit_tag_completion import audit_databases

    files_path = tmp_path / "files.db"
    tags_path = tmp_path / "tags.db"
    signatures_path = tmp_path / "signatures.db"

    with sqlite3.connect(files_path) as connection:
        connection.execute(
            "CREATE TABLE files (id INTEGER PRIMARY KEY, is_excluded INTEGER, file_type TEXT)"
        )
        connection.executemany(
            "INSERT INTO files VALUES (?,?,?)",
            [(1, 0, "image"), (2, 0, "image"), (3, 1, "image")],
        )
    with sqlite3.connect(tags_path) as connection:
        connection.execute(
            "CREATE TABLE file_tags (file_id INTEGER, tag_id INTEGER, source TEXT)"
        )
        connection.executemany(
            "INSERT INTO file_tags VALUES (?,?,?)",
            [(1, 10, "wd"), (1, 11, "ram"), (2, 12, "wd"), (3, 13, "ram")],
        )
    with sqlite3.connect(signatures_path) as connection:
        connection.execute(
            "CREATE TABLE artifact_sig (file_id INTEGER, dimension TEXT, signature TEXT)"
        )
        connection.execute(
            "CREATE TABLE artifact_failure (file_id INTEGER, dimension TEXT, signature TEXT)"
        )
        connection.executemany(
            "INSERT INTO artifact_sig VALUES (?,?,?)",
            [
                (1, "tags_wd", "wd-current"),
                (2, "tags_wd", "wd-old"),
                (1, "tags_ram", "ram-current"),
                (3, "tags_ram", "ram-current"),
            ],
        )
        connection.execute(
            "INSERT INTO artifact_failure VALUES (2, 'tags_ram', 'ram-current')"
        )

    result = audit_databases(
        files_path,
        tags_path,
        signatures_path,
        {"tags_wd": "wd-current", "tags_ram": "ram-current"},
    )

    assert result["eligible_files"] == 2
    assert result["tags_wd"] == {
        "current_signatures": 1,
        "tagged_files": 2,
        "signed_with_tags": 1,
        "current_failures": 0,
        "min_labels": 1,
        "max_labels": 1,
    }
    assert result["tags_ram"]["current_signatures"] == 1
    assert result["tags_ram"]["tagged_files"] == 1
    assert result["tags_ram"]["signed_with_tags"] == 1
    assert result["tags_ram"]["current_failures"] == 1
    assert set(result["quick_check"].values()) == {"ok"}
