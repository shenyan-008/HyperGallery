# PURPOSE: Persistent directory-level breakpoint resume, low-memory staging, and NTFS USN incremental journal for multi-million-file HDD scans.
# WHEN: Invoked by services/initializer.py during profile file scans so interrupted HDD scans resume without re-reading completed folders,
#       and unchanged libraries diff against SQLite in seconds without multi-GB RAM spikes.
# MAINTAIN: Never touch the live `files` table until a scan reaches 100% completion (preserves the IncompleteScan deletion fence).
# DO NOT: Follow symlinks, swallow OSErrors during enumeration, or delete library rows on partial scans.
from __future__ import annotations

from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sqlite3
import struct
import sys
import time
from typing import Callable, Iterable, Iterator

from services.task_control import TaskCancelled, check_cancelled

logger = logging.getLogger(__name__)

CHECKPOINT_FLUSH_DIRS = 250
CHECKPOINT_FLUSH_SECONDS = 4.0
CHECKPOINT_MAX_AGE_SECONDS = 7 * 86400


def _readonly_uri(path: str | os.PathLike) -> str:
    return Path(os.path.abspath(os.fspath(path))).as_uri() + "?mode=ro"


def checkpoint_db_path(files_db_path: str | None = None) -> str:
    if files_db_path is not None:
        raw = str(files_db_path).strip()
        if raw and raw != ":memory:" and not raw.startswith("file::memory:"):
            abs_files = os.path.abspath(raw)
            parent = os.path.dirname(abs_files)
            if parent:
                os.makedirs(parent, exist_ok=True)
            return f"{abs_files}.scan_checkpoint.db"

    import config

    db_dir = getattr(config, "DATABASE_DIR", None) or os.path.dirname(os.path.abspath(config.DATABASE_PATH))
    profile = getattr(config, "DATABASE_PROFILE", None) or getattr(config, "CURRENT_PROFILE", "default")
    os.makedirs(db_dir, exist_ok=True)
    return os.path.join(db_dir, f"{profile}_scan_checkpoint.db")


def _connect_checkpoint(path: str | None = None) -> sqlite3.Connection:
    target = path or checkpoint_db_path()
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    conn = sqlite3.connect(target, timeout=60)
    conn.execute("PRAGMA busy_timeout = 60000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("PRAGMA cache_size = -64000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scan_meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dir_cache (
            rel_dir         TEXT PRIMARY KEY,
            dir_mtime_ns    INTEGER NOT NULL,
            child_dirs_json TEXT NOT NULL,
            run_gen         INTEGER NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_dir_cache_gen ON dir_cache(run_gen)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS staged_files (
            rel_path      TEXT PRIMARY KEY,
            dir_rel       TEXT NOT NULL,
            filename      TEXT NOT NULL,
            extension     TEXT NOT NULL,
            file_type     TEXT NOT NULL,
            size          INTEGER NOT NULL,
            ctime_ts      REAL,
            mtime_ts      REAL,
            mtime_sec_str TEXT,
            run_gen       INTEGER NOT NULL
        )
        """
    )
    cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(staged_files)").fetchall()}
    if "mtime_sec_str" not in cols:
        conn.execute("ALTER TABLE staged_files ADD COLUMN mtime_sec_str TEXT")
    if conn.execute(
        "SELECT 1 FROM staged_files WHERE mtime_ts IS NOT NULL AND mtime_sec_str IS NULL LIMIT 1"
    ).fetchone():
        conn.execute(
            "UPDATE staged_files "
            "SET mtime_sec_str = datetime(CAST(mtime_ts AS INTEGER), 'unixepoch', 'localtime') "
            "WHERE mtime_ts IS NOT NULL AND mtime_sec_str IS NULL"
        )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_staged_dir ON staged_files(dir_rel)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_staged_gen ON staged_files(run_gen)")
    conn.commit()
    return conn


def _get_meta(conn: sqlite3.Connection) -> dict[str, str]:
    return dict(conn.execute("SELECT key, value FROM scan_meta").fetchall())


def _set_meta(conn: sqlite3.Connection, updates: dict[str, str]) -> None:
    conn.executemany(
        "INSERT INTO scan_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        [(k, str(v)) for k, v in updates.items()],
    )


def _norm_source(source_dir: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(source_dir)))


def _dt_to_ts(dt: datetime | None) -> float | None:
    if dt is None:
        return None
    try:
        return float(dt.timestamp())
    except (OSError, OverflowError, ValueError):
        return None


def _ts_to_dt(ts: float | None) -> datetime | None:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(float(ts))
    except (OSError, OverflowError, ValueError):
        return None


def _dt_to_sec_str(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    try:
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return None


# ──────── Optional Windows NTFS USN Journal Cursor (Admin fast-path) ────────

def query_ntfs_usn_cursor(source_dir: str) -> tuple[int, int] | None:
    """Return (UsnJournalID, NextUsn) if running on Windows NTFS with volume read access, else None."""
    if sys.platform != "win32" or os.environ.get("AISMART_SCAN_DISABLE_MFT") == "1":
        return None
    try:
        import ctypes
        if ctypes.windll.shell32.IsUserAnAdmin() == 0:
            return None
        import win32con
        import win32file
        import winioctlcon
    except Exception:
        return None

    drive = os.path.splitdrive(os.path.abspath(source_dir))[0]
    if not drive:
        return None
    try:
        handle = win32file.CreateFile(
            f"\\\\.\\{drive}",
            win32con.GENERIC_READ,
            win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE,
            None,
            win32con.OPEN_EXISTING,
            0,
            None,
        )
    except Exception:
        return None
    try:
        # USN_JOURNAL_DATA_V0: UsnJournalID(Q), FirstUsn(q), NextUsn(q), LowestValidUsn(q), MaxUsn(q), MaximumSize(Q), AllocationDelta(Q)
        raw = win32file.DeviceIoControl(handle, winioctlcon.FSCTL_QUERY_USN_JOURNAL, None, 64)
        if len(raw) < 24:
            return None
        journal_id, _first_usn, next_usn = struct.unpack_from("<Qqq", raw, 0)
        return int(journal_id), int(next_usn)
    except Exception:
        return None
    finally:
        try:
            handle.Close()
        except Exception:
            pass


def check_ntfs_usn_zero_changes(source_dir: str, saved_journal_id: int, saved_usn: int) -> tuple[bool, int | None]:
    """Check whether NTFS USN Journal guarantees ZERO file/dir mutations occurred on the volume since saved_usn.
    Returns (zero_changes_guaranteed, latest_next_usn). Falls back safely (False, None) on any uncertainty.
    """
    if sys.platform != "win32" or os.environ.get("AISMART_SCAN_DISABLE_MFT") == "1":
        return False, None
    try:
        import ctypes
        if ctypes.windll.shell32.IsUserAnAdmin() == 0:
            return False, None
        import win32con
        import win32file
        import winioctlcon
    except Exception:
        return False, None

    drive = os.path.splitdrive(os.path.abspath(source_dir))[0]
    if not drive:
        return False, None
    try:
        handle = win32file.CreateFile(
            f"\\\\.\\{drive}",
            win32con.GENERIC_READ,
            win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE,
            None,
            win32con.OPEN_EXISTING,
            0,
            None,
        )
    except Exception:
        return False, None
    try:
        qraw = win32file.DeviceIoControl(handle, winioctlcon.FSCTL_QUERY_USN_JOURNAL, None, 64)
        if len(qraw) < 32:
            return False, None
        journal_id, first_usn, next_usn, lowest_valid = struct.unpack_from("<Qqqq", qraw, 0)
        if int(journal_id) != int(saved_journal_id) or saved_usn < first_usn or saved_usn < lowest_valid:
            return False, None
        if int(next_usn) == int(saved_usn):
            return True, int(next_usn)

        # Read USN records between saved_usn and next_usn; if none touch media extensions or directories, 0 changes!
        from config import ALL_SUPPORTED_EXTENSIONS

        # READ_USN_JOURNAL_DATA_V0: StartUsn(q), ReasonMask(I), ReturnOnlyOnClose(I), Timeout(Q), BytesToWaitFor(Q), UsnJournalId(Q)
        reason_mask = 0xFFFFFFFF
        cursor_usn = int(saved_usn)
        mutations_seen = 0
        while cursor_usn < int(next_usn):
            req = struct.pack("<qIIQQQ", cursor_usn, reason_mask, 0, 0, 0, int(journal_id))
            buf = win32file.DeviceIoControl(handle, winioctlcon.FSCTL_READ_USN_JOURNAL, req, 65536)
            if len(buf) <= 8:
                break
            new_cursor = struct.unpack_from("<q", buf, 0)[0]
            if new_cursor <= cursor_usn:
                break
            offset = 8
            while offset + 60 <= len(buf):
                rec_len, major = struct.unpack_from("<IH", buf, offset)
                if major != 2 or rec_len < 60 or offset + rec_len > len(buf):
                    return False, None
                file_attr = struct.unpack_from("<I", buf, offset + 52)[0]
                name_len, name_off = struct.unpack_from("<HH", buf, offset + 56)
                if name_off < 60 or name_off + name_len > rec_len:
                    return False, None
                fname = buf[offset + name_off : offset + name_off + name_len].decode("utf-16-le", errors="replace")
                is_dir = bool(file_attr & 0x10)
                ext = os.path.splitext(fname)[1].lower()
                if is_dir or ext in ALL_SUPPORTED_EXTENSIONS:
                    mutations_seen += 1
                    if mutations_seen > 0:
                        return False, None
                offset += rec_len
            cursor_usn = new_cursor
        return True, int(next_usn)
    except Exception:
        return False, None
    finally:
        try:
            handle.Close()
        except Exception:
            pass


# ──────── Resumable HDD-Friendly Directory Checkpoint Scanner ────────

class ResumableScanSession:
    """Streams directory scan progress into a WAL SQLite checkpoint DB.

    - Sorts child directories deterministically so HDD heads sweep sequentially.
    - Flushes every 250 completed directories (or 4s): if cancelled or power-lost at 70%,
      the next run skips all 70% already-scanned directories with ZERO disk seeks on them!
    - Optional trust_dir_mtime mode (`AISMART_SCAN_TRUST_DIR_MTIME=1`) skips unchanged directories
      across completed runs as well.
    """

    def __init__(
        self,
        source_dir: str,
        *,
        db_path: str | None = None,
        force_full: bool = False,
        progress_cb: Callable[[dict], None] | None = None,
    ):
        self.source_dir = os.path.abspath(source_dir)
        self.norm_source = _norm_source(self.source_dir)
        self.db_path = db_path or checkpoint_db_path()
        self.force_full = force_full
        self.progress_cb = progress_cb
        self.trust_dir_mtime = os.environ.get("AISMART_SCAN_TRUST_DIR_MTIME", "").strip() == "1"

    def run(self, *, cancel_event=None) -> dict:
        from services import scanner

        check_cancelled(cancel_event)
        if not os.path.isdir(self.source_dir):
            raise scanner._scan_error(self.source_dir, "源目录不存在或无法访问")

        conn = _connect_checkpoint(self.db_path)
        try:
            meta = _get_meta(conn)
            now = time.time()
            prev_source = meta.get("source_dir", "")
            prev_status = meta.get("status", "")
            prev_gen = int(meta.get("run_gen", "0") or 0)
            started_at = float(meta.get("started_at", "0") or 0.0)

            # Fast path 0: NTFS USN Journal proves 0 media/directory changes since last completed scan
            if (
                not self.force_full
                and prev_status == "completed"
                and prev_source == self.norm_source
                and meta.get("usn_journal_id")
                and meta.get("next_usn")
            ):
                zero_chg, new_usn = check_ntfs_usn_zero_changes(
                    self.source_dir,
                    int(meta["usn_journal_id"]),
                    int(meta["next_usn"]),
                )
                if zero_chg and new_usn is not None:
                    _set_meta(conn, {"next_usn": str(new_usn), "completed_at": str(now)})
                    conn.commit()
                    total_cached = conn.execute(
                        "SELECT COUNT(*) FROM staged_files WHERE run_gen = ?", (prev_gen,)
                    ).fetchone()[0]
                    logger.info("NTFS USN 增量日志快检命中: 0 变更 (缓存记录 %d 条)", total_cached)
                    return {
                        "run_gen": prev_gen,
                        "total_files": int(total_cached),
                        "resumed_dirs": 0,
                        "scanned_dirs": 0,
                        "usn_zero_change": True,
                        "db_path": self.db_path,
                    }

            resuming = (
                not self.force_full
                and prev_status == "in_progress"
                and prev_source == self.norm_source
                and prev_gen > 0
                and (now - started_at) < CHECKPOINT_MAX_AGE_SECONDS
            )

            if resuming:
                run_gen = prev_gen
                completed_dirs: dict[str, list[str]] = {
                    row[0]: json.loads(row[1])
                    for row in conn.execute(
                        "SELECT rel_dir, child_dirs_json FROM dir_cache WHERE run_gen = ?",
                        (run_gen,),
                    ).fetchall()
                }
                prev_mtime_dirs: dict[str, tuple[int, list[str]]] = {}
                logger.info(
                    "检测到未完成扫描检查点 (gen=%d): 已完成 %d 个目录，直接断点续传！",
                    run_gen,
                    len(completed_dirs),
                )
            else:
                run_gen = prev_gen + 1
                completed_dirs = {}
                prev_mtime_dirs = {}
                if self.trust_dir_mtime and not self.force_full and prev_source == self.norm_source and prev_gen > 0:
                    prev_mtime_dirs = {
                        row[0]: (int(row[1]), json.loads(row[2]))
                        for row in conn.execute(
                            "SELECT rel_dir, dir_mtime_ns, child_dirs_json FROM dir_cache WHERE run_gen = ?",
                            (prev_gen,),
                        ).fetchall()
                    }
                if prev_source != self.norm_source:
                    conn.execute("DELETE FROM dir_cache")
                    conn.execute("DELETE FROM staged_files")
                _set_meta(
                    conn,
                    {
                        "source_dir": self.norm_source,
                        "status": "in_progress",
                        "run_gen": str(run_gen),
                        "started_at": str(now),
                    },
                )
                conn.commit()

            usn_start = query_ntfs_usn_cursor(self.source_dir)

            pending_rel_dirs = [""]
            buffered_dirs: list[tuple[str, int, str, int]] = []
            buffered_files: list[tuple] = []
            touched_unchanged_dirs: list[str] = []
            resumed_dir_count = 0
            scanned_dir_count = 0
            last_flush = time.monotonic()

            def flush_buffers() -> None:
                nonlocal last_flush
                if not buffered_dirs and not touched_unchanged_dirs:
                    return
                if touched_unchanged_dirs:
                    for start in range(0, len(touched_unchanged_dirs), 400):
                        chunk = touched_unchanged_dirs[start : start + 400]
                        ph = ",".join("?" * len(chunk))
                        conn.execute(f"UPDATE dir_cache SET run_gen = ? WHERE rel_dir IN ({ph})", [run_gen, *chunk])
                        conn.execute(f"UPDATE staged_files SET run_gen = ? WHERE dir_rel IN ({ph})", [run_gen, *chunk])
                    touched_unchanged_dirs.clear()
                if buffered_dirs:
                    del_dirs = [d[0] for d in buffered_dirs]
                    for start in range(0, len(del_dirs), 400):
                        chunk = del_dirs[start : start + 400]
                        ph = ",".join("?" * len(chunk))
                        conn.execute(f"DELETE FROM staged_files WHERE dir_rel IN ({ph})", chunk)
                    conn.executemany(
                        """
                        INSERT INTO dir_cache(rel_dir, dir_mtime_ns, child_dirs_json, run_gen)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(rel_dir) DO UPDATE SET
                            dir_mtime_ns=excluded.dir_mtime_ns,
                            child_dirs_json=excluded.child_dirs_json,
                            run_gen=excluded.run_gen
                        """,
                        buffered_dirs,
                    )
                    buffered_dirs.clear()
                if buffered_files:
                    conn.executemany(
                        """
                        INSERT INTO staged_files(
                            rel_path, dir_rel, filename, extension, file_type, size, ctime_ts, mtime_ts, mtime_sec_str, run_gen
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(rel_path) DO UPDATE SET
                            dir_rel=excluded.dir_rel,
                            filename=excluded.filename,
                            extension=excluded.extension,
                            file_type=excluded.file_type,
                            size=excluded.size,
                            ctime_ts=excluded.ctime_ts,
                            mtime_ts=excluded.mtime_ts,
                            mtime_sec_str=excluded.mtime_sec_str,
                            run_gen=excluded.run_gen
                        """,
                        buffered_files,
                    )
                    buffered_files.clear()
                conn.commit()
                last_flush = time.monotonic()

            while pending_rel_dirs:
                check_cancelled(cancel_event)
                rel_dir = pending_rel_dirs.pop()

                # 1. Breakpoint resume hit: zero HDD I/O on already-checkpointed directory!
                if rel_dir in completed_dirs:
                    children_rels = completed_dirs[rel_dir]
                    resumed_dir_count += 1
                    for child_rel in reversed(children_rels):
                        pending_rel_dirs.append(child_rel)
                    continue

                abs_dir = self.source_dir if not rel_dir else os.path.join(self.source_dir, rel_dir)
                try:
                    dir_st = os.stat(abs_dir, follow_symlinks=False)
                except OSError as exc:
                    flush_buffers()
                    raise scanner._scan_error(abs_dir, exc) from exc

                # 2. Optional unchanged-directory mtime skip across runs
                prev_entry = prev_mtime_dirs.get(rel_dir)
                if prev_entry is not None and prev_entry[0] == dir_st.st_mtime_ns:
                    touched_unchanged_dirs.append(rel_dir)
                    resumed_dir_count += 1
                    for child_rel in reversed(prev_entry[1]):
                        pending_rel_dirs.append(child_rel)
                    if len(touched_unchanged_dirs) >= CHECKPOINT_FLUSH_DIRS:
                        flush_buffers()
                    continue

                # 3. Sequential HDD scandir of this single directory
                dir_rows: list[dict] = []
                child_abs_paths = scanner._scan_one_directory(
                    abs_dir,
                    self.source_dir,
                    dir_rows.append,
                    cancel_event=cancel_event,
                )
                # Sort subdirectories deterministically for sequential HDD head sweep
                child_abs_paths.sort(key=os.path.normcase)
                child_rels = [os.path.relpath(p, self.source_dir) for p in child_abs_paths]

                for r in dir_rows:
                    mtime_dt = r.get("modified_time")
                    buffered_files.append(
                        (
                            r["relative_path"],
                            rel_dir,
                            r["filename"],
                            r["extension"],
                            r["file_type"],
                            int(r.get("size") or 0),
                            _dt_to_ts(r.get("created_time")),
                            _dt_to_ts(mtime_dt),
                            _dt_to_sec_str(mtime_dt),
                            run_gen,
                        )
                    )
                buffered_dirs.append((rel_dir, int(dir_st.st_mtime_ns), json.dumps(child_rels, ensure_ascii=False), run_gen))
                scanned_dir_count += 1

                for child_rel in reversed(child_rels):
                    pending_rel_dirs.append(child_rel)

                if (
                    len(buffered_dirs) >= CHECKPOINT_FLUSH_DIRS
                    or len(buffered_files) >= 15000
                    or (time.monotonic() - last_flush) >= CHECKPOINT_FLUSH_SECONDS
                ):
                    flush_buffers()
                    if self.progress_cb is not None:
                        self.progress_cb(
                            {
                                "scanned_dirs": scanned_dir_count,
                                "resumed_dirs": resumed_dir_count,
                            }
                        )
                    if (scanned_dir_count + resumed_dir_count) % 1000 < CHECKPOINT_FLUSH_DIRS:
                        print(
                            f"\r[扫描检查点] 已完成目录={scanned_dir_count + resumed_dir_count} (断点跳过={resumed_dir_count}) ...",
                            end="",
                            flush=True,
                        )

            flush_buffers()
            # Prune stale rows from older generations now that the full tree succeeded
            conn.execute("DELETE FROM dir_cache WHERE run_gen != ?", (run_gen,))
            conn.execute("DELETE FROM staged_files WHERE run_gen != ?", (run_gen,))

            meta_done = {
                "status": "completed",
                "run_gen": str(run_gen),
                "completed_at": str(time.time()),
            }
            if usn_start is not None:
                meta_done["usn_journal_id"] = str(usn_start[0])
                meta_done["next_usn"] = str(usn_start[1])
            _set_meta(conn, meta_done)
            conn.commit()

            total_files = conn.execute(
                "SELECT COUNT(*) FROM staged_files WHERE run_gen = ?", (run_gen,)
            ).fetchone()[0]
            if scanned_dir_count + resumed_dir_count >= 1000:
                print()
            logger.info(
                "可续传扫描完成 (gen=%d): 总文件=%d, 本次实扫目录=%d, 断点跳过目录=%d",
                run_gen,
                total_files,
                scanned_dir_count,
                resumed_dir_count,
            )
            return {
                "run_gen": run_gen,
                "total_files": int(total_files),
                "resumed_dirs": resumed_dir_count,
                "scanned_dirs": scanned_dir_count,
                "usn_zero_change": False,
                "db_path": self.db_path,
            }
        except BaseException:
            # Ensure already-completed directory batches are committed before propagating cancel/error!
            try:
                if "flush_buffers" in locals():
                    flush_buffers()
                conn.commit()
            except Exception:
                pass
            raise
        finally:
            conn.close()


def iter_staged_files(db_path: str, source_dir: str, run_gen: int, chunk_size: int = 10000) -> Iterator[dict]:
    """Stream staged files out of SQLite without materializing multi-GB Python lists."""
    conn = sqlite3.connect(_readonly_uri(db_path), uri=True, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA query_only = ON")
        cur = conn.execute(
            """
            SELECT rel_path, filename, extension, file_type, size, ctime_ts, mtime_ts
            FROM staged_files
            WHERE run_gen = ?
            ORDER BY rel_path
            """,
            (run_gen,),
        )
        while True:
            rows = cur.fetchmany(chunk_size)
            if not rows:
                break
            for rel_path, filename, extension, file_type, size, ctime_ts, mtime_ts in rows:
                yield {
                    "absolute_path": os.path.normpath(os.path.join(source_dir, rel_path)),
                    "relative_path": rel_path,
                    "filename": filename,
                    "extension": extension,
                    "file_type": file_type,
                    "size": int(size or 0),
                    "created_time": _ts_to_dt(ctime_ts),
                    "modified_time": _ts_to_dt(mtime_ts),
                }
    finally:
        conn.close()


def stream_diff_against_files_db(
    checkpoint_path: str,
    files_db_path: str,
    source_dir: str,
    run_gen: int,
    *,
    change_key: str | tuple[str, ...] | None,
    cancel_event=None,
) -> dict:
    """Compute (new_entries, deleted_rels, changed_ids, changed_entries, drive_prefix_mismatch)
    using SQLite ATTACH + indexed SQL / streaming cursors instead of 9,056 ORM IN queries and 3 GB dicts!
    """
    from services import resume_policy

    policy_tuple = (
        resume_policy.parse_policy(change_key)
        if isinstance(change_key, str) and change_key.strip() and change_key.strip().lower() != "none"
        else tuple(change_key or ())
        if not isinstance(change_key, str)
        else ()
    )

    conn = sqlite3.connect(_readonly_uri(files_db_path), uri=True, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ckpt_uri = _readonly_uri(checkpoint_path)
        conn.execute("ATTACH DATABASE ? AS ckpt", (ckpt_uri,))
        conn.execute("PRAGMA query_only = ON")

        db_count = int(conn.execute("SELECT COUNT(*) FROM main.files").fetchone()[0])
        staged_count = int(
            conn.execute("SELECT COUNT(*) FROM ckpt.staged_files WHERE run_gen = ?", (run_gen,)).fetchone()[0]
        )
        if db_count > 0 and staged_count == 0:
            raise RuntimeError(
                "empty scan refused because the database already contains files; "
                "verify the source mount before deleting library records"
            )

        # 1. Exact NEW files (present in ckpt.staged_files, absent from main.files) — indexed B-tree anti-join!
        check_cancelled(cancel_event)
        new_entries: list[dict] = []
        cur_new = conn.execute(
            """
            SELECT s.rel_path, s.filename, s.extension, s.file_type, s.size, s.ctime_ts, s.mtime_ts
            FROM ckpt.staged_files s
            LEFT JOIN main.files f ON f.relative_path = s.rel_path
            WHERE s.run_gen = ? AND f.id IS NULL
            ORDER BY s.rel_path
            """,
            (run_gen,),
        )
        while True:
            batch = cur_new.fetchmany(5000)
            if not batch:
                break
            check_cancelled(cancel_event)
            for rel_path, filename, ext, ftype, size, ctime_ts, mtime_ts in batch:
                new_entries.append(
                    {
                        "absolute_path": os.path.normpath(os.path.join(source_dir, rel_path)),
                        "relative_path": rel_path,
                        "filename": filename,
                        "extension": ext,
                        "file_type": ftype,
                        "size": int(size or 0),
                        "created_time": _ts_to_dt(ctime_ts),
                        "modified_time": _ts_to_dt(mtime_ts),
                    }
                )

        # 2. Exact DELETED files (present in main.files, absent from ckpt.staged_files) — indexed B-tree anti-join!
        check_cancelled(cancel_event)
        deleted_rels: set[str] = set()
        cur_del = conn.execute(
            """
            SELECT f.relative_path
            FROM main.files f
            LEFT JOIN ckpt.staged_files s ON s.rel_path = f.relative_path AND s.run_gen = ?
            WHERE s.rel_path IS NULL
            """,
            (run_gen,),
        )
        while True:
            batch = cur_del.fetchmany(10000)
            if not batch:
                break
            check_cancelled(cancel_event)
            for (rel_path,) in batch:
                deleted_rels.add(rel_path)

        # 3. Exact REPLACED files (same relative_path where size or mtime changed) — pre-filtered in SQL!
        check_cancelled(cancel_event)
        changed_ids: list[int] = []
        changed_entries: list[dict] = []
        if policy_tuple:
            # SQLAlchemy stores File.modified_time as naive local string 'YYYY-MM-DD HH:MM:SS[.ffffff]'.
            # Comparing substr(f.modified_time, 1, 19) against local mtime_sec_str avoids SQLite's UTC
            # strftime('%s', ...) offset bug so unchanged files stream 0 rows into Python!
            cur_chg = conn.execute(
                """
                SELECT f.id, f.relative_path, f.size, f.modified_time,
                       s.filename, s.extension, s.file_type, s.size, s.ctime_ts, s.mtime_ts
                FROM main.files f
                JOIN ckpt.staged_files s ON s.rel_path = f.relative_path AND s.run_gen = ?
                WHERE COALESCE(f.size, -1) != COALESCE(s.size, -1)
                   OR (f.modified_time IS NULL) != (s.mtime_ts IS NULL)
                   OR (s.mtime_ts IS NOT NULL AND s.mtime_sec_str IS NULL)
                   OR (s.mtime_sec_str IS NOT NULL AND substr(f.modified_time, 1, 19) != s.mtime_sec_str)
                """,
                (run_gen,),
            )
            while True:
                batch = cur_chg.fetchmany(2000)
                if not batch:
                    break
                check_cancelled(cancel_event)
                for fid, rel_path, old_sz, old_mt, fname, ext, ftype, new_sz, ctime_ts, mtime_ts in batch:
                    old_dt = old_mt
                    if isinstance(old_mt, str):
                        try:
                            old_dt = datetime.fromisoformat(old_mt)
                        except ValueError:
                            old_dt = None
                    new_dt = _ts_to_dt(mtime_ts)
                    if resume_policy.has_changed(
                        {"size": old_sz, "mtime": old_dt},
                        {"size": int(new_sz or 0), "mtime": new_dt},
                        policy_tuple,
                    ):
                        changed_ids.append(int(fid))
                        changed_entries.append(
                            {
                                "absolute_path": os.path.normpath(os.path.join(source_dir, rel_path)),
                                "relative_path": rel_path,
                                "filename": fname,
                                "extension": ext,
                                "file_type": ftype,
                                "size": int(new_sz or 0),
                                "created_time": _ts_to_dt(ctime_ts),
                                "modified_time": new_dt,
                            }
                        )

        # 4. Safe case-normalized drive-root relocation check
        drive_prefix_mismatch = False
        sample = conn.execute("SELECT absolute_path, relative_path FROM main.files LIMIT 1").fetchone()
        if sample and sample[0] and sample[1]:
            expected_abs = os.path.normpath(os.path.join(source_dir, sample[1]))
            if os.path.normcase(os.path.normpath(sample[0])) != os.path.normcase(expected_abs):
                drive_prefix_mismatch = True

        return {
            "db_count": db_count,
            "staged_count": staged_count,
            "new_entries": new_entries,
            "deleted_rels": deleted_rels,
            "changed_ids": changed_ids,
            "changed_entries": changed_entries,
            "drive_prefix_mismatch": drive_prefix_mismatch,
        }
    finally:
        conn.close()
