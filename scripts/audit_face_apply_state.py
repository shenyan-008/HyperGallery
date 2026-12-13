# PURPOSE: Read the minimal receipt and row counts needed to determine face-cluster apply state.
# WHEN: An apply process ended before its run metadata could be trusted.
# MAINTAIN: Keep the connection read-only and avoid embedding BLOB scans.
# DO NOT: Repair, checkpoint, vacuum, or modify the database.
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database")
    args = parser.parse_args()
    database = Path(args.database).resolve()
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=60)
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA busy_timeout=60000")
        has_receipts = bool(connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_cluster_applies'"
        ).fetchone())
        receipts = connection.execute(
            "SELECT run_id,status,groups,assigned,updated_at FROM face_cluster_applies"
        ).fetchall() if has_receipts else []
        result = {
            "read_only": True,
            "persons": int(connection.execute("SELECT COUNT(*) FROM persons").fetchone()[0]),
            "assigned_faces": int(connection.execute(
                "SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL"
            ).fetchone()[0]),
            "unassigned_faces": int(connection.execute(
                "SELECT COUNT(*) FROM faces WHERE person_id IS NULL"
            ).fetchone()[0]),
            "receipts": [
                {
                    "run_id": row[0], "status": row[1], "groups": int(row[2]),
                    "assigned": int(row[3]), "updated_at": row[4],
                }
                for row in receipts
            ],
        }
        print(json.dumps(result, sort_keys=True))
    finally:
        connection.close()


if __name__ == "__main__":
    main()
