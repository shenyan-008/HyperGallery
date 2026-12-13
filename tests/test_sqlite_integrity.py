# PURPOSE: Verify explicit deep SQLite checks are read-only and separate from fast status.
# WHEN: Integrity gates or face-deep-audit change.
# MAINTAIN: Use a tiny temporary database.
# DO NOT: Open production databases.
import sqlite3


def test_explicit_sqlite_integrity_check(tmp_path):
    from services.sqlite_integrity import run_sqlite_integrity_check

    path = tmp_path / "faces.db"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE faces (id INTEGER PRIMARY KEY, embedding BLOB NOT NULL)")
    connection.execute("INSERT INTO faces VALUES (1, ?)", (b"12345678",))
    connection.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
    connection.execute("CREATE TABLE child (parent_id INTEGER REFERENCES parent(id))")
    connection.commit()
    connection.close()
    result = run_sqlite_integrity_check(path)
    assert result["read_only"] is True
    assert result["quick_check"] == "ok"
    assert result["foreign_key_violations"] == 0
    assert result["invalid_embedding_shape"] == 0
    assert result["healthy"] is True


def test_face_deep_audit_cli_is_explicit():
    import cli

    args = cli.build_parser().parse_args(["--profile", "local", "face-deep-audit"])
    assert args.func is cli.cmd_face_deep_audit
