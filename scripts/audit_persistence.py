# PURPOSE: Read-only relational consistency audit for a Gallery profile's persistent result stores.
# WHEN: Verify resumable processing before a large re-run or after an interrupted run.
# MAINTAIN: Keep queries numeric and relational only; do not select media paths or BLOB columns.
# DO NOT: Write to any production database or infer completion from in-memory progress counters.
"""Write a numeric, read-only persistence audit report for a Gallery profile."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _connect_readonly(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    connection.execute("PRAGMA query_only = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection


def _scalar(connection: sqlite3.Connection, query: str) -> int:
    return int(connection.execute(query).fetchone()[0])


def _write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def _audit_faces(
    faces_db: Path,
    files_db: Path,
    sig_db: Path,
    report: dict,
    output: Path,
    check_face_counts: bool,
) -> None:
    connection = _connect_readonly(faces_db)
    try:
        tables = _table_names(connection)
        report["faces_db_tables"] = sorted(tables)
        _write_report(output, report)
        if "faces" not in tables:
            report["faces_audit_error"] = "faces table is missing"
            return
        connection.execute("ATTACH DATABASE ? AS filesdb", (files_db.resolve().as_uri() + "?mode=ro",))
        connection.execute("ATTACH DATABASE ? AS sigdb", (sig_db.resolve().as_uri() + "?mode=ro",))
        report["faces"] = {
            "rows": _scalar(connection, "SELECT COUNT(*) FROM faces"),
            "distinct_file_ids": _scalar(connection, "SELECT COUNT(DISTINCT file_id) FROM faces"),
            "orphan_file_ids": _scalar(
                connection,
                """
                SELECT COUNT(DISTINCT f.file_id)
                FROM faces AS f
                LEFT JOIN filesdb.files AS source ON source.id=f.file_id
                WHERE source.id IS NULL
                """,
            ),
            "assigned_rows": _scalar(connection, "SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL"),
            "unassigned_rows": _scalar(connection, "SELECT COUNT(*) FROM faces WHERE person_id IS NULL"),
        }
        _write_report(output, report)
        if "face_scans" in tables:
            report["face_scans"] = {
                "rows": _scalar(connection, "SELECT COUNT(*) FROM face_scans"),
                "orphan_file_ids": _scalar(
                    connection,
                    """
                    SELECT COUNT(*)
                    FROM face_scans AS scan
                    LEFT JOIN filesdb.files AS source ON source.id=scan.file_id
                    WHERE source.id IS NULL
                    """,
                ),
                "face_file_ids_without_scan": _scalar(
                    connection,
                    """
                    SELECT COUNT(DISTINCT f.file_id)
                    FROM faces AS f
                    LEFT JOIN face_scans AS scan ON scan.file_id=f.file_id
                    WHERE scan.file_id IS NULL
                    """,
                ),
                "scan_file_ids_without_face_signature": _scalar(
                    connection,
                    """
                    SELECT COUNT(*)
                    FROM face_scans AS scan
                    LEFT JOIN sigdb.artifact_sig AS sig
                      ON sig.file_id=scan.file_id AND sig.dimension='face'
                    WHERE sig.file_id IS NULL
                    """,
                ),
                "face_signature_file_ids_without_scan": _scalar(
                    connection,
                    """
                    SELECT COUNT(*)
                    FROM sigdb.artifact_sig AS sig
                    LEFT JOIN face_scans AS scan ON scan.file_id=sig.file_id
                    WHERE sig.dimension='face' AND scan.file_id IS NULL
                    """,
                ),
            }
            if check_face_counts:
                report["face_scans"]["declared_face_count_mismatches"] = _scalar(
                    connection,
                    """
                    SELECT COUNT(*)
                    FROM face_scans AS scan
                    LEFT JOIN (
                        SELECT file_id, COUNT(*) AS actual_face_count
                        FROM faces
                        GROUP BY file_id
                    ) AS actual ON actual.file_id=scan.file_id
                    WHERE scan.face_count != COALESCE(actual.actual_face_count, 0)
                    """,
                )
        if "persons" in tables:
            report["persons"] = {
                "rows": _scalar(connection, "SELECT COUNT(*) FROM persons"),
                "orphan_cover_face_ids": _scalar(
                    connection,
                    """
                    SELECT COUNT(*)
                    FROM persons AS p
                    LEFT JOIN faces AS f ON f.id=p.cover_face_id
                    WHERE p.cover_face_id IS NOT NULL AND f.id IS NULL
                    """,
                ),
                "face_count_mismatches": _scalar(
                    connection,
                    """
                    SELECT COUNT(*)
                    FROM persons AS person
                    LEFT JOIN (
                        SELECT person_id, COUNT(*) AS actual_face_count
                        FROM faces
                        WHERE person_id IS NOT NULL
                        GROUP BY person_id
                    ) AS actual ON actual.person_id=person.id
                    WHERE person.face_count != COALESCE(actual.actual_face_count, 0)
                    """,
                ),
            }
            report["faces"]["assigned_rows_with_orphan_person"] = _scalar(
                connection,
                """
                SELECT COUNT(*)
                FROM faces AS face
                LEFT JOIN persons AS person ON person.id=face.person_id
                WHERE face.person_id IS NOT NULL AND person.id IS NULL
                """,
            )
        _write_report(output, report)
    finally:
        connection.close()


def _audit_thumbnails(
    thumbnails_db: Path, files_db: Path, sig_db: Path, report: dict, output: Path
) -> None:
    from services.thumb_store import make_thumbnail_key

    connection = _connect_readonly(thumbnails_db)
    try:
        thumbnail_keys = {
            row[0]
            for row in connection.execute(
                "SELECT key FROM thumbnails INDEXED BY sqlite_autoindex_thumbnails_1"
            )
        }
    finally:
        connection.close()
    files = _connect_readonly(files_db)
    try:
        image_rows = files.execute(
            "SELECT id,relative_path FROM files WHERE file_type='image'"
        ).fetchall()
    finally:
        files.close()
    signatures = _connect_readonly(sig_db)
    try:
        signed_ids = {
            int(row[0])
            for row in signatures.execute(
                "SELECT file_id FROM artifact_sig WHERE dimension='thumbnail'"
            )
        }
    finally:
        signatures.close()
    physical_ids = {
        int(file_id)
        for file_id, relative_path in image_rows
        if make_thumbnail_key(relative_path) in thumbnail_keys
    }
    image_ids = {int(row[0]) for row in image_rows}
    report["thumbnails"] = {
        "rows": len(thumbnail_keys),
        "distinct_keys": len(thumbnail_keys),
        "image_files": len(image_ids),
        "image_files_without_thumbnail": len(image_ids - physical_ids),
        "image_files_with_thumbnail_but_no_signature": len(physical_ids - signed_ids),
        "thumbnail_signatures_without_thumbnail": len((signed_ids & image_ids) - physical_ids),
    }
    _write_report(output, report)


def _audit_thumbnail_failures(sig_db: Path, report: dict, output: Path) -> None:
    """Report path-free structured thumbnail failure states when the schema is available."""
    connection = _connect_readonly(sig_db)
    try:
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if 'artifact_failure' not in tables:
            report['thumbnail_failure_states'] = {'available': False, 'open_total': 0}
            return
        columns = {row[1] for row in connection.execute('PRAGMA table_info(artifact_failure)')}
        required = {
            'failure_stage', 'failure_class', 'reason_key', 'reason_text',
            'retry_disposition', 'diagnostic_version',
        }
        if not required.issubset(columns):
            report['thumbnail_failure_states'] = {
                'available': False,
                'open_total': _scalar(
                    connection, "SELECT COUNT(*) FROM artifact_failure WHERE dimension='thumbnail'"
                ),
                'schema': 'legacy',
            }
            return
        report['thumbnail_failure_states'] = {
            'available': True,
            'open_total': _scalar(
                connection, "SELECT COUNT(*) FROM artifact_failure WHERE dimension='thumbnail'"
            ),
            'by_reason': [
                {
                    'error_code': row[0], 'failure_stage': row[1], 'failure_class': row[2],
                    'reason_key': row[3], 'reason_text': row[4], 'retry_disposition': row[5],
                    'diagnostic_version': int(row[6]), 'count': int(row[7]),
                }
                for row in connection.execute(
                    """SELECT error_code, failure_stage, failure_class, reason_key, reason_text,
                              retry_disposition, diagnostic_version, COUNT(*)
                       FROM artifact_failure
                       WHERE dimension='thumbnail'
                       GROUP BY error_code, failure_stage, failure_class, reason_key, reason_text,
                                retry_disposition, diagnostic_version
                       ORDER BY COUNT(*) DESC, reason_key"""
                )
            ],
        }
    finally:
        connection.close()
    _write_report(output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-dir", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-face-counts", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit report: {args.output}")

    files_db = args.database_dir / f"{args.profile}_files.db"
    faces_db = args.database_dir / f"{args.profile}_faces.db"
    thumbnails_db = args.database_dir / f"{args.profile}_thumbnails.db"
    thumb_sig_db = args.database_dir / f"{args.profile}_thumb_sig.db"
    face_sig_db = args.database_dir / f"{args.profile}_face_sig.db"
    if not all(path.is_file() for path in (files_db, faces_db, thumbnails_db, thumb_sig_db)):
        raise FileNotFoundError("profile database files are missing")
    effective_face_sig_db = face_sig_db if face_sig_db.is_file() else thumb_sig_db

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "started_at": time.time(),
        "database_dir": str(args.database_dir.resolve()),
        "profile": args.profile,
        "read_only": True,
    }
    _write_report(args.output, report)
    files = _connect_readonly(files_db)
    try:
        report["files"] = {
            "rows": _scalar(files, "SELECT COUNT(*) FROM files"),
            "distinct_ids": _scalar(files, "SELECT COUNT(DISTINCT id) FROM files"),
            "excluded": _scalar(files, "SELECT COUNT(*) FROM files WHERE is_excluded=1"),
        }
    finally:
        files.close()
    _write_report(args.output, report)

    sig_db_candidates = [thumb_sig_db]
    if face_sig_db.is_file() and face_sig_db != thumb_sig_db:
        sig_db_candidates.append(face_sig_db)
    for extra_name in ("tag_sig.db", "search_sig.db", "color_sig.db"):
        extra_path = args.database_dir / f"{args.profile}_{extra_name}"
        if extra_path.is_file() and extra_path not in sig_db_candidates:
            sig_db_candidates.append(extra_path)

    sig_rows_by_dim: dict[str, dict] = {}
    for candidate_sig_db in sig_db_candidates:
        signatures = _connect_readonly(candidate_sig_db)
        try:
            if "artifact_sig" not in _table_names(signatures):
                continue
            signatures.execute("ATTACH DATABASE ? AS filesdb", (files_db.resolve().as_uri() + "?mode=ro",))
            for row in signatures.execute(
                """
                SELECT sig.dimension,
                       COUNT(*),
                       COUNT(DISTINCT sig.file_id),
                       SUM(CASE WHEN source.id IS NULL THEN 1 ELSE 0 END)
                FROM artifact_sig AS sig
                LEFT JOIN filesdb.files AS source ON source.id=sig.file_id
                GROUP BY sig.dimension
                ORDER BY sig.dimension
                """
            ):
                dim = str(row[0])
                entry = sig_rows_by_dim.setdefault(
                    dim,
                    {
                        "dimension": dim,
                        "rows": 0,
                        "distinct_file_ids": 0,
                        "orphan_file_ids": 0,
                    },
                )
                entry["rows"] += int(row[1])
                entry["distinct_file_ids"] += int(row[2])
                entry["orphan_file_ids"] += int(row[3])
        finally:
            signatures.close()
    report["artifact_signatures"] = [
        sig_rows_by_dim[dim] for dim in sorted(sig_rows_by_dim)
    ]
    _write_report(args.output, report)
    _audit_thumbnails(thumbnails_db, files_db, thumb_sig_db, report, args.output)
    _audit_thumbnail_failures(thumb_sig_db, report, args.output)
    _audit_faces(
        faces_db,
        files_db,
        effective_face_sig_db,
        report,
        args.output,
        check_face_counts=args.check_face_counts,
    )
    report["completed_at"] = time.time()
    _write_report(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
