"""Profile-scoped key-value settings store (plain sqlite3, decoupled from the 6 ORM bases).

Precedence is resolved one layer up in services.processing_settings; this module just
persists and reads raw string values. The DB path comes from config.SETTINGS_DB_PATH
(read lazily so tests can monkeypatch it).
"""
import os
import sqlite3
import threading

_lock = threading.Lock()


def _connect():
    import config
    os.makedirs(os.path.dirname(config.SETTINGS_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(config.SETTINGS_DB_PATH, timeout=30)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    return conn


def get_setting(key, default=None):
    with _lock:
        conn = _connect()
        try:
            row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
            return row[0] if row else default
        finally:
            conn.close()


def set_setting(key, value):
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )
            conn.commit()
        finally:
            conn.close()


def get_all_settings():
    with _lock:
        conn = _connect()
        try:
            return {k: v for k, v in conn.execute("SELECT key, value FROM settings").fetchall()}
        finally:
            conn.close()
