# PURPOSE: Audit and safely reconcile resumable face-persistence metadata.
# WHEN: Run before resuming an interrupted face pass and automatically after face convergence.
# MAINTAIN: Repair only state proven by committed faces plus a face signature; keep ambiguous zero-face files pending.
# DO NOT: Read media/BLOB columns, delete artifacts, invent zero-face completions, or change face assignments.
"""Reusable face-persistence audit and conservative metadata repair."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


def _readonly_uri(path: str | Path) -> str:
    return Path(path).resolve().as_uri() + "?mode=ro"


def _connect_readonly(path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(_readonly_uri(path), uri=True, timeout=30)
    connection.execute("PRAGMA query_only = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection


def _scalar(connection: sqlite3.Connection, query: str, parameters=()) -> int:
    return int(connection.execute(query, parameters).fetchone()[0])


def _face_failure_sets(connection: sqlite3.Connection, current_signature: str):
    """Return current face failures grouped by automatic retry policy."""
    try:
        rows = connection.execute(
            """
            SELECT file_id, retry_disposition
            FROM sigdb.artifact_failure
            WHERE dimension='face' AND signature=?
            """,
            (current_signature,),
        )
    except sqlite3.OperationalError:
        return set(), set(), set()
    terminal, retryable, manual = set(), set(), set()
    for file_id, disposition in rows:
        file_id = int(file_id)
        if disposition == "skip_until_source_or_config_changes":
            terminal.add(file_id)
        elif disposition == "manual_review_required":
            manual.add(file_id)
        else:
            retryable.add(file_id)
    return terminal, retryable, manual


def _database_universe_summary(connection, current_signature):
    row = connection.execute(
        """
        SELECT
            COUNT(*),
            COALESCE(SUM(CASE WHEN scan.file_id IS NOT NULL THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN scan.file_id IS NOT NULL AND scan.face_count=0 THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN scan.file_id IS NULL THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN scan.file_id IS NULL AND sig.file_id IS NOT NULL THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN scan.file_id IS NULL AND failure.retry_disposition='skip_until_source_or_config_changes' THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN scan.file_id IS NULL AND failure.retry_disposition='manual_review_required' THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN scan.file_id IS NULL AND failure.file_id IS NOT NULL AND failure.retry_disposition NOT IN (
                'skip_until_source_or_config_changes', 'manual_review_required'
            ) THEN 1 ELSE 0 END), 0)
        FROM filesdb.files AS u
        LEFT JOIN face_scans AS scan
            ON scan.file_id=u.id AND scan.signature=?
        LEFT JOIN sigdb.artifact_sig AS sig
            ON sig.file_id=u.id AND sig.dimension='face' AND sig.signature=?
        LEFT JOIN sigdb.artifact_failure AS failure
            ON failure.file_id=u.id AND failure.dimension='face' AND failure.signature=?
        WHERE u.file_type='image'
        """,
        (current_signature, current_signature, current_signature),
    ).fetchone()
    files, scans, zero, missing, signed_without_scan, terminal, manual, retryable = map(int, row)
    actionable = missing - terminal - manual
    return {
        "files": files,
        "current_scans": scans,
        "zero_face_scans": zero,
        "missing_current_scans": missing,
        "current_signatures_without_scan": signed_without_scan,
        "terminal_failures": terminal,
        "retryable_failures": retryable,
        "manual_review_required": manual,
        "unclassified_missing": actionable - retryable,
        "actionable_missing": actionable,
        "processing_complete": not actionable and not manual,
        "source_quality_healthy": not terminal and not manual,
        "cluster_eligible": not actionable and not manual,
        "closure_total": scans + terminal + manual + actionable,
    }


def audit_face_persistence(
    *,
    faces_db: str | Path,
    signature_db: str | Path,
    files_db: str | Path,
    universe_ids=None,
    current_signature: str | None = None,
    database_universe: bool = False,
) -> dict:
    """Return numeric consistency evidence without selecting media paths or BLOBs."""
    connection = _connect_readonly(faces_db)
    try:
        # ATTACH does not reliably parse a parameterized SQLite URI on every
        # supported Python/SQLite build.  These databases are referenced only
        # by SELECT statements below; all writes remain scoped to the main DB.
        connection.execute("ATTACH DATABASE ? AS sigdb", (str(Path(signature_db).resolve()),))
        connection.execute("ATTACH DATABASE ? AS filesdb", (str(Path(files_db).resolve()),))
        orphan_person_rows = _scalar(
            connection,
            """
            SELECT COUNT(*)
            FROM faces AS face
            LEFT JOIN persons AS person ON person.id=face.person_id
            WHERE face.person_id IS NOT NULL AND person.id IS NULL
            """,
        )
        fk_violations = 0
        for (tbl_name,) in connection.execute(
            "SELECT name FROM main.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall():
            fks = connection.execute(f'PRAGMA foreign_key_list("{tbl_name}")').fetchall()
            if not fks:
                continue
            if (
                tbl_name == "faces"
                and len(fks) == 1
                and fks[0][2] == "persons"
                and fks[0][3] == "person_id"
                and fks[0][4] == "id"
            ):
                # Avoid a 42 GB BLOB-table scan from PRAGMA foreign_key_check(faces);
                # ix_faces_person_id answers the exact same constraint check in <1 ms.
                fk_violations += orphan_person_rows
            else:
                fk_violations += len(connection.execute(f'PRAGMA foreign_key_check("{tbl_name}")').fetchall())

        report = {
            "read_only": True,
            "database": {
                "quick_check": "deferred_to_face_deep_audit",
                "foreign_key_violations": fk_violations,
            },
            "faces": {
                "rows": _scalar(connection, "SELECT COUNT(*) FROM faces"),
                "assigned_rows": _scalar(connection, "SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL"),
                "unassigned_rows": _scalar(connection, "SELECT COUNT(*) FROM faces WHERE person_id IS NULL"),
                "distinct_file_ids": _scalar(connection, "SELECT COUNT(DISTINCT file_id) FROM faces"),
                "orphan_file_ids": _scalar(
                    connection,
                    """
                    SELECT COUNT(DISTINCT face.file_id)
                    FROM faces AS face
                    LEFT JOIN filesdb.files AS source ON source.id=face.file_id
                    WHERE source.id IS NULL
                    """,
                ),
                "assigned_rows_with_orphan_person": orphan_person_rows,
                "invalid_embedding_shape": "deferred_to_face_deep_audit",
            },
            "face_scans": {
                "rows": _scalar(connection, "SELECT COUNT(*) FROM face_scans"),
                "zero_face_rows": _scalar(
                    connection, "SELECT COUNT(*) FROM face_scans WHERE face_count=0"
                ),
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
                    SELECT COUNT(DISTINCT face.file_id)
                    FROM faces AS face
                    LEFT JOIN face_scans AS scan ON scan.file_id=face.file_id
                    WHERE scan.file_id IS NULL
                    """,
                ),
                "proven_backfill_candidates": _scalar(
                    connection,
                    """
                    SELECT COUNT(*)
                    FROM (
                        SELECT face.file_id
                        FROM faces AS face
                        JOIN filesdb.files AS source ON source.id=face.file_id
                        JOIN sigdb.artifact_sig AS sig
                          ON sig.file_id=face.file_id AND sig.dimension='face'
                        LEFT JOIN face_scans AS scan ON scan.file_id=face.file_id
                        WHERE scan.file_id IS NULL
                        GROUP BY face.file_id
                    )
                    """,
                ),
                "ambiguous_signed_without_faces_or_scan": _scalar(
                    connection,
                    """
                    SELECT COUNT(*)
                    FROM sigdb.artifact_sig AS sig
                    JOIN filesdb.files AS source ON source.id=sig.file_id
                    LEFT JOIN face_scans AS scan ON scan.file_id=sig.file_id
                    LEFT JOIN faces AS face ON face.file_id=sig.file_id
                    WHERE sig.dimension='face' AND scan.file_id IS NULL AND face.id IS NULL
                    """,
                ),
                "declared_face_count_mismatches": _scalar(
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
                ),
            },
            "persons": {
                "rows": _scalar(connection, "SELECT COUNT(*) FROM persons"),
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
                "missing_cover_faces": _scalar(
                    connection,
                    "SELECT COUNT(*) FROM persons AS p LEFT JOIN faces AS f ON f.id=p.cover_face_id "
                    "WHERE p.cover_face_id IS NOT NULL AND f.id IS NULL",
                ),
                "cover_membership_mismatches": _scalar(
                    connection,
                    "SELECT COUNT(*) FROM persons AS p JOIN faces AS f ON f.id=p.cover_face_id "
                    "WHERE f.person_id IS NULL OR f.person_id != p.id",
                ),
            },
        }
        if database_universe and current_signature is not None:
            report["current_universe"] = _database_universe_summary(
                connection, current_signature
            )
        elif universe_ids is not None and current_signature is not None:
            universe = {int(file_id) for file_id in universe_ids}
            current_scans = {
                int(row[0])
                for row in connection.execute(
                    "SELECT file_id FROM face_scans WHERE signature=?", (current_signature,)
                )
            }
            current_signatures = {
                int(row[0])
                for row in connection.execute(
                    "SELECT file_id FROM sigdb.artifact_sig WHERE dimension='face' AND signature=?",
                    (current_signature,),
                )
            }
            terminal, retryable, manual = _face_failure_sets(
                connection, current_signature
            )
            terminal &= universe
            retryable &= universe
            manual &= universe
            current_scans &= universe
            missing = universe - current_scans
            terminal &= missing
            retryable &= missing
            manual &= missing
            actionable = missing - terminal - manual
            unclassified = actionable - retryable
            processing_complete = not actionable and not manual
            report["current_universe"] = {
                "files": len(universe),
                "current_scans": len(current_scans),
                "zero_face_scans": _scalar(
                    connection,
                    "SELECT COUNT(*) FROM face_scans WHERE signature=? AND face_count=0",
                    (current_signature,),
                ),
                "missing_current_scans": len(missing),
                "current_signatures_without_scan": len(
                    (current_signatures & universe) - current_scans
                ),
                "terminal_failures": len(terminal),
                "retryable_failures": len(retryable),
                "manual_review_required": len(manual),
                "unclassified_missing": len(unclassified),
                "actionable_missing": len(actionable),
                "processing_complete": processing_complete,
                "source_quality_healthy": not terminal and not manual,
                "cluster_eligible": processing_complete,
                "closure_total": len(current_scans) + len(terminal) + len(manual) + len(actionable),
            }
        violations = [
            report["database"]["foreign_key_violations"],
            report["faces"]["orphan_file_ids"],
            report["faces"]["assigned_rows_with_orphan_person"],
            report["face_scans"]["orphan_file_ids"],
            report["face_scans"]["declared_face_count_mismatches"],
            report["persons"]["face_count_mismatches"],
            report["persons"]["missing_cover_faces"],
            report["persons"]["cover_membership_mismatches"],
        ]
        if "current_universe" in report:
            current = report["current_universe"]
            violations.extend(
                [
                    current["actionable_missing"],
                    current["manual_review_required"],
                    int(current["closure_total"] != current["files"]),
                ]
            )
        else:
            violations.extend(
                [
                    report["face_scans"]["proven_backfill_candidates"],
                    report["face_scans"]["ambiguous_signed_without_faces_or_scan"],
                ]
            )
        report["healthy"] = not any(violations)
        return report
    finally:
        connection.close()


def repair_proven_face_state(
    *,
    faces_db: str | Path,
    signature_db: str | Path,
    files_db: str | Path,
    apply: bool,
    universe_ids=None,
    current_signature: str | None = None,
) -> dict:
    """Backfill only provable scan markers and repair cached Person counts."""
    before = audit_face_persistence(
        faces_db=faces_db,
        signature_db=signature_db,
        files_db=files_db,
        universe_ids=universe_ids,
        current_signature=current_signature,
    )
    result = {
        "applied": bool(apply),
        "eligible_face_scans": before["face_scans"]["proven_backfill_candidates"],
        "ambiguous_reprocess_required": before["face_scans"][
            "ambiguous_signed_without_faces_or_scan"
        ],
        "person_count_mismatches": before["persons"]["face_count_mismatches"],
        "inserted_face_scans": 0,
        "updated_person_counts": 0,
        "audit": before,
    }
    if not apply:
        return result

    connection = sqlite3.connect(str(Path(faces_db).resolve()), timeout=30)
    try:
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("ATTACH DATABASE ? AS sigdb", (str(Path(signature_db).resolve()),))
        connection.execute("ATTACH DATABASE ? AS filesdb", (str(Path(files_db).resolve()),))
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO face_scans (file_id, signature, face_count, updated_at)
            SELECT actual.file_id, sig.signature, actual.face_count, ?
            FROM (
                SELECT file_id, COUNT(*) AS face_count
                FROM faces
                GROUP BY file_id
            ) AS actual
            JOIN filesdb.files AS source ON source.id=actual.file_id
            JOIN sigdb.artifact_sig AS sig
              ON sig.file_id=actual.file_id AND sig.dimension='face'
            LEFT JOIN face_scans AS scan ON scan.file_id=actual.file_id
            WHERE scan.file_id IS NULL
            """,
            (time.time(),),
        )
        result["inserted_face_scans"] = max(0, int(cursor.rowcount or 0))
        cursor = connection.execute(
            """
            UPDATE persons
            SET face_count=(
                    SELECT COUNT(*) FROM faces WHERE faces.person_id=persons.id
                ),
                updated_time=CURRENT_TIMESTAMP
            WHERE face_count != (
                SELECT COUNT(*) FROM faces WHERE faces.person_id=persons.id
            )
            """
        )
        result["updated_person_counts"] = max(0, int(cursor.rowcount or 0))
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    after = audit_face_persistence(
        faces_db=faces_db,
        signature_db=signature_db,
        files_db=files_db,
        universe_ids=universe_ids,
        current_signature=current_signature,
    )
    result["audit"] = after
    result["postcheck"] = {
        "proven_backfill_candidates": after["face_scans"]["proven_backfill_candidates"],
        "declared_face_count_mismatches": after["face_scans"][
            "declared_face_count_mismatches"
        ],
        "person_count_mismatches": after["persons"]["face_count_mismatches"],
    }
    if any(result["postcheck"].values()):
        raise RuntimeError("persistence repair postcheck failed")
    return result


def write_audit_report(report: dict, output: str | Path) -> Path:
    path = Path(output)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite audit report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
