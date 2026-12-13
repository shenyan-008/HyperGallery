# PURPOSE: Verify numeric-only comparison of face scan counts across two profile databases.
# WHEN: A hardware runtime differs from the accepted face-count baseline.
# MAINTAIN: Use synthetic SQLite rows and assert that no media paths are exposed.
# DO NOT: Read real profile databases or media.
import sqlite3


def _database(path, rows):
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "CREATE TABLE face_scans (file_id INTEGER PRIMARY KEY, face_count INTEGER NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO face_scans(file_id, face_count) VALUES (?, ?)", rows
        )
        connection.commit()
    finally:
        connection.close()


def test_compare_face_scan_counts_reports_only_numeric_deltas(tmp_path):
    from scripts.compare_face_scan_counts import compare_databases

    baseline = tmp_path / "baseline.db"
    candidate = tmp_path / "candidate.db"
    _database(baseline, [(1, 2), (2, 0), (3, 1)])
    _database(candidate, [(1, 1), (2, 0), (4, 2)])

    result = compare_databases(baseline, candidate)

    assert result == {
        "baseline_rows": 3,
        "baseline_faces": 3,
        "candidate_rows": 3,
        "candidate_faces": 3,
        "missing_candidate_ids": [3],
        "extra_candidate_ids": [4],
        "count_differences": [
            {"file_id": 1, "baseline": 2, "candidate": 1, "delta": -1}
        ],
    }
    assert "path" not in repr(result).lower()
