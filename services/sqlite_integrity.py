# PURPOSE: Run explicit full SQLite integrity checks outside fast status paths.
# WHEN: Before and after protected database writes, or via face-deep-audit.
# MAINTAIN: Open databases read-only and return numeric, serializable evidence.
# DO NOT: Repair, vacuum, mutate, or inspect media/blob contents.
from __future__ import annotations

import sqlite3
import time
from pathlib import Path


def run_sqlite_integrity_check(database_path):
    path = Path(database_path).resolve()
    started = time.monotonic()
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        quick_check = connection.execute("PRAGMA quick_check").fetchone()[0]
        foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
        invalid_embedding_shape = int(connection.execute(
            "SELECT COUNT(*) FROM faces WHERE embedding IS NULL OR length(embedding)%4 != 0"
        ).fetchone()[0])
        return {
            "read_only": True,
            "quick_check": quick_check,
            "foreign_key_violations": len(foreign_keys),
            "invalid_embedding_shape": invalid_embedding_shape,
            "healthy": quick_check == "ok" and not foreign_keys and not invalid_embedding_shape,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "database_size": path.stat().st_size,
        }
    finally:
        connection.close()
