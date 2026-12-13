# PURPOSE: Durable per-file face scan completion markers.
# WHEN: Face detection can complete with zero faces, so faces rows alone are not progress.
# MAINTAIN: Keep this tiny and SQLite-only; callers still store face boxes in models.database.Face.
# DO NOT: Treat detected-face rows as the only source of face scan completion.
import os
import sqlite3
import time

import config


def _connect():
    db_dir = os.path.dirname(config.FACES_DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(config.FACES_DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS face_scans (
            file_id INTEGER PRIMARY KEY,
            signature TEXT NOT NULL DEFAULT '',
            face_count INTEGER NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL
        )
    """)
    return conn


def mark_scanned(file_id, signature, face_count=0):
    conn = _connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO face_scans (file_id, signature, face_count, updated_at) VALUES (?,?,?,?)",
            (int(file_id), signature or "", int(face_count or 0), time.time()),
        )
        conn.commit()
    finally:
        conn.close()


def scanned_file_ids(signature=None):
    conn = _connect()
    try:
        if signature is None:
            rows = conn.execute("SELECT file_id FROM face_scans").fetchall()
        else:
            rows = conn.execute(
                "SELECT file_id FROM face_scans WHERE signature=?", (signature,)
            ).fetchall()
        return {int(r[0]) for r in rows}
    finally:
        conn.close()


def files_to_process(current_signature, universe_ids, scope):
    """Use FaceScan, not artifact signatures or Face rows, as resume truth."""
    universe = {int(file_id) for file_id in universe_ids}
    if scope == "all":
        return sorted(universe)
    if scope == "stale":
        current = scanned_file_ids(current_signature)
        return sorted((scanned_file_ids() - current) & universe)
    if scope == "stale_missing":
        from services import signature_store
        from services.image_failure_diagnostics import RUNTIME_POLICY_SIGNATURE

        excluded = signature_store.current_nonretryable_failure_file_ids(
            "face", current_signature, manual_policy_signature=RUNTIME_POLICY_SIGNATURE
        )
        return sorted(universe - scanned_file_ids(current_signature) - excluded)
    raise ValueError("unknown face scope %r" % scope)
