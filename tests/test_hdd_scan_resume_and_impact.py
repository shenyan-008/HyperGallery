# PURPOSE: Comprehensive regression & equivalence tests for Milestone 1:
#          1) services/disk_guard.py (temp dir redirection, stale temp pruning, disk headroom guard)
#          2) services/scan_checkpoint.py (directory breakpoint resume, UTC+8 naive mtime zero-row SQL diff, schema auto-migration)
#          3) services/scanner.py (MFT parent-dir grouping without per-file os.stat random seeks, monotonic child dir sorting)
#          4) services/initializer.py (resumable incremental scan, USN zero-change fast-path, batched SQL drive-prefix relocation)
#          5) services/impact.py + models/database.py + services/view_warmup.py (sharded SQLite impact equivalence & fingerprint cache)
# MAINTAIN: Runnable via BOTH `python -m unittest tests/test_hdd_scan_resume_and_impact.py` (stdlib-only) AND `pytest`.
# DO NOT: Touch any production database (`database/f`, `database/photos`) or real media library (`F:\library`).
from __future__ import annotations

from collections import namedtuple
from contextlib import closing
from datetime import datetime
import os
from pathlib import Path
import sqlite3
import struct
import sys
from tempfile import TemporaryDirectory
import threading
import time
import types
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import sqlalchemy  # noqa: F401
    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False


def _pack_usn_record_v2(frn: int, parent_frn: int, filename: str, is_dir: bool) -> bytes:
    name_bytes = filename.encode("utf-16-le")
    name_len = len(name_bytes)
    name_offset = 60
    raw_len = name_offset + name_len
    rec_len = (raw_len + 7) & ~7
    file_attr = 0x10 if is_dir else 0x20
    header = struct.pack(
        "<IHHQQqqIIIIHH",
        rec_len,
        2,
        0,
        frn,
        parent_frn,
        0,
        0,
        0,
        0,
        0,
        file_attr,
        name_len,
        name_offset,
    )
    assert len(header) == 60
    pad = b"\x00" * (rec_len - raw_len)
    return header + name_bytes + pad


class DiskGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory(prefix="gallery-disk-guard-")))

    def test_ensure_project_temp_dir_sets_env_when_not_in_isolated_temp(self):
        from services import disk_guard

        env_clean = {
            "TEMP": r"C:\Windows\Temp",
            "TMP": r"C:\Windows\Temp",
            "TMPDIR": r"C:\Windows\Temp",
        }
        with patch.dict(os.environ, env_clean, clear=False):
            os.environ.pop("PYTEST_CURRENT_TEST", None)
            os.environ.pop("SQLITE_TMPDIR", None)
            target = disk_guard.ensure_project_temp_dir(root=self.tmp)
            expected = str((self.tmp / "logs" / "tmp").resolve())
            self.assertEqual(os.path.abspath(target), expected)
            self.assertTrue(os.path.isdir(expected))
            for key in ("TEMP", "TMP", "TMPDIR", "SQLITE_TMPDIR"):
                self.assertEqual(os.environ[key], target)

    def test_ensure_project_temp_dir_preserves_dot_tmp_and_pytest_env(self):
        from services import disk_guard

        dot_tmp = str(self.tmp / ".tmp" / "runner")
        with patch.dict(os.environ, {"TEMP": dot_tmp, "TMP": dot_tmp}, clear=False):
            target = disk_guard.ensure_project_temp_dir(root=self.tmp)
            self.assertTrue(os.path.isdir(target))
            self.assertEqual(os.environ["TEMP"], dot_tmp)
            self.assertEqual(os.environ["TMP"], dot_tmp)

        with patch.object(disk_guard, "_REPO_ROOT", self.tmp / "fake_repo"), patch.dict(
            os.environ,
            {"TEMP": r"C:\Users\Test\Temp", "TMP": r"C:\Users\Test\Temp", "PYTEST_CURRENT_TEST": "test_case"},
            clear=False,
        ):
            disk_guard.ensure_project_temp_dir(root=None)
            self.assertEqual(os.environ["TEMP"], r"C:\Users\Test\Temp")

    def test_prune_stale_temp_files_deletes_old_unlocked_and_swallows_locked_errors(self):
        from services import disk_guard

        tmp_dir = Path(disk_guard.ensure_project_temp_dir(root=self.tmp))
        old_file = tmp_dir / "old_sort.tmp"
        fresh_file = tmp_dir / "fresh_sort.tmp"
        locked_file = tmp_dir / "locked_ffmpeg.tmp"
        old_empty_dir = tmp_dir / "stale_subdir"
        old_empty_dir.mkdir()

        old_file.write_bytes(b"a" * 1500)
        fresh_file.write_bytes(b"b" * 400)
        locked_file.write_bytes(b"c" * 900)

        eight_hours_ago = time.time() - 8.0 * 3600.0
        os.utime(old_file, (eight_hours_ago, eight_hours_ago))
        os.utime(locked_file, (eight_hours_ago, eight_hours_ago))
        os.utime(old_empty_dir, (eight_hours_ago, eight_hours_ago))

        real_unlink = os.unlink

        def guarded_unlink(p, *args, **kwargs):
            if os.path.abspath(p) == os.path.abspath(str(locked_file)):
                raise PermissionError("simulated Windows sharing violation")
            return real_unlink(p, *args, **kwargs)

        with patch.object(disk_guard.os, "unlink", side_effect=guarded_unlink):
            stats = disk_guard.prune_stale_temp_files(max_age_hours=6.0, root=self.tmp)

        self.assertEqual(stats, {"removed_files": 1, "reclaimed_bytes": 1500})
        self.assertFalse(old_file.exists())
        self.assertFalse(old_empty_dir.exists())
        self.assertTrue(fresh_file.exists())
        self.assertTrue(locked_file.exists())

    def test_check_disk_headroom_validates_and_formats_gib_message(self):
        from services import disk_guard

        Usage = namedtuple("usage", ["total", "used", "free"])
        gib = 1024 ** 3
        non_existent_child = self.tmp / "nested" / "future_db" / "files.db"

        with patch.object(disk_guard.shutil, "disk_usage", return_value=Usage(100 * gib, 80 * gib, 20 * gib)):
            info = disk_guard.check_disk_headroom(str(non_existent_child), 10 * gib, label="incremental-scan")
            self.assertEqual(info, {"total": 100 * gib, "used": 80 * gib, "free": 20 * gib})

        with patch.object(disk_guard.shutil, "disk_usage", return_value=Usage(100 * gib, 98 * gib, 2 * gib)):
            with self.assertRaises(RuntimeError) as ctx:
                disk_guard.check_disk_headroom(str(non_existent_child), 5 * gib, label="sqlite-vacuum")
            msg = str(ctx.exception)
            self.assertIn("sqlite-vacuum", msg)
            self.assertIn("2.00 GiB", msg)
            self.assertIn("5.00 GiB", msg)


class ScanCheckpointAndDiffTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory(prefix="gallery-ckpt-test-")))
        import config

        self.src = self.tmp / "source"
        self.db_dir = self.tmp / "db"
        self.src.mkdir(parents=True, exist_ok=True)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.enterContext(patch.dict(os.environ, {"AISMART_SCAN_DISABLE_MFT": "1"}))
        self.enterContext(patch.object(config, "DATABASE_DIR", str(self.db_dir)))
        self.enterContext(patch.object(config, "DATABASE_PROFILE", "ckpt_unit"))
        self.enterContext(patch.object(config, "CURRENT_PROFILE", "ckpt_unit"))
        self.enterContext(patch.object(config, "DATABASE_PATH", str(self.db_dir / "ckpt_unit_files.db")))

    def test_checkpoint_db_path_resolution(self):
        from services.scan_checkpoint import checkpoint_db_path

        explicit = self.db_dir / "custom_files.db"
        self.assertEqual(
            checkpoint_db_path(str(explicit)),
            f"{os.path.abspath(str(explicit))}.scan_checkpoint.db",
        )
        default_expected = os.path.join(str(self.db_dir), "ckpt_unit_scan_checkpoint.db")
        self.assertEqual(checkpoint_db_path(None), default_expected)
        self.assertEqual(checkpoint_db_path(":memory:"), default_expected)

    def test_resumable_scan_breakpoint_resume_skips_already_scanned_directories(self):
        from services import scanner
        from services.scan_checkpoint import ResumableScanSession
        from services.task_control import TaskCancelled

        for folder in ("dir_a", "dir_b", "dir_c", "dir_d"):
            d = self.src / folder
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{folder}.jpg").write_bytes(b"img-bytes")

        ckpt_file = str(self.db_dir / "resume.scan_checkpoint.db")
        cancel = threading.Event()
        real_scan_one = scanner._scan_one_directory
        first_run_dirs: list[str] = []

        def cancel_after_two_subdirs(dir_path, source_dir, emit, **kwargs):
            res = real_scan_one(dir_path, source_dir, emit, **kwargs)
            first_run_dirs.append(os.path.relpath(dir_path, source_dir))
            if len(first_run_dirs) >= 3:
                cancel.set()
            return res

        with patch.object(scanner, "_scan_one_directory", side_effect=cancel_after_two_subdirs):
            with self.assertRaises(TaskCancelled):
                ResumableScanSession(str(self.src), db_path=ckpt_file).run(cancel_event=cancel)

        with closing(sqlite3.connect(ckpt_file)) as con:
            status = dict(con.execute("SELECT key, value FROM scan_meta").fetchall()).get("status")
            cached_dirs = {r[0] for r in con.execute("SELECT rel_dir FROM dir_cache").fetchall()}
        self.assertEqual(status, "in_progress")
        self.assertEqual(len(cached_dirs), 3)

        second_run_dirs: list[str] = []

        def record_resumed(dir_path, source_dir, emit, **kwargs):
            second_run_dirs.append(os.path.relpath(dir_path, source_dir))
            return real_scan_one(dir_path, source_dir, emit, **kwargs)

        with patch.object(scanner, "_scan_one_directory", side_effect=record_resumed):
            res = ResumableScanSession(str(self.src), db_path=ckpt_file).run()

        self.assertEqual(res["total_files"], 4)
        self.assertEqual(res["resumed_dirs"], 3)
        self.assertEqual(res["scanned_dirs"], 2)
        self.assertEqual(set(second_run_dirs), {"dir_c", "dir_d"})

    def test_timezone_bug_fix_unchanged_local_naive_mtime_streams_zero_rows(self):
        from services import resume_policy
        from services.scan_checkpoint import ResumableScanSession, stream_diff_against_files_db

        stamps = [
            ("2025.jpg", b"x" * 101, datetime(2025, 9, 1, 12, 34, 59, 235646)),
            ("sub/exact_sec.png", b"y" * 202, datetime(2025, 9, 1, 12, 35, 2, 0)),
            ("sub/vid.mp4", b"z" * 303, datetime(2024, 6, 15, 8, 15, 30, 500000)),
        ]
        files_db = self.db_dir / "tz_files.db"
        with closing(sqlite3.connect(str(files_db))) as con:
            con.execute(
                """
                CREATE TABLE files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    absolute_path TEXT NOT NULL UNIQUE,
                    relative_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    modified_time DATETIME
                )
                """
            )
            for idx, (rel_posix, payload, dt_obj) in enumerate(stamps, start=1):
                fpath = self.src / Path(rel_posix)
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_bytes(payload)
                ts = dt_obj.timestamp()
                os.utime(fpath, (ts, ts))
                actual_st = fpath.stat()
                actual_dt = datetime.fromtimestamp(actual_st.st_mtime)
                sa_str = (
                    actual_dt.strftime("%Y-%m-%d %H:%M:%S.%f")
                    if actual_dt.microsecond
                    else actual_dt.strftime("%Y-%m-%d %H:%M:%S")
                )
                rel_os = os.path.normpath(rel_posix)
                con.execute(
                    "INSERT INTO files(id, absolute_path, relative_path, filename, extension, file_type, size, modified_time) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        idx,
                        os.path.normpath(str(fpath)),
                        rel_os,
                        fpath.name,
                        fpath.suffix.lower(),
                        "video" if fpath.suffix.lower() == ".mp4" else "image",
                        len(payload),
                        sa_str,
                    ),
                )
            con.commit()

        ckpt_file = str(files_db) + ".scan_checkpoint.db"
        scan_res = ResumableScanSession(str(self.src), db_path=ckpt_file).run()
        self.assertEqual(scan_res["total_files"], 3)

        real_has_changed = resume_policy.has_changed
        python_filter_calls = []

        def spy_has_changed(old, new, policy):
            python_filter_calls.append((old, new))
            return real_has_changed(old, new, policy)

        with patch.object(resume_policy, "has_changed", side_effect=spy_has_changed):
            diff = stream_diff_against_files_db(
                ckpt_file,
                str(files_db),
                str(self.src),
                scan_res["run_gen"],
                change_key=("size", "mtime"),
            )

        self.assertEqual(len(python_filter_calls), 0, "Unchanged files must stream 0 rows out of SQLite!")
        self.assertEqual(diff["new_entries"], [])
        self.assertEqual(diff["deleted_rels"], set())
        self.assertEqual(diff["changed_ids"], [])
        self.assertFalse(diff["drive_prefix_mismatch"])

        f1 = self.src / "2025.jpg"
        new_ts = f1.stat().st_mtime + 5.0
        os.utime(f1, (new_ts, new_ts))
        (self.src / "added.jpg").write_bytes(b"new-img")
        (self.src / "sub" / "vid.mp4").unlink()

        scan_res2 = ResumableScanSession(str(self.src), db_path=ckpt_file).run()
        diff2 = stream_diff_against_files_db(
            ckpt_file,
            str(files_db),
            str(self.src),
            scan_res2["run_gen"],
            change_key="size+mtime",
        )
        self.assertEqual([e["relative_path"] for e in diff2["new_entries"]], ["added.jpg"])
        self.assertEqual(diff2["deleted_rels"], {os.path.normpath("sub/vid.mp4")})
        self.assertEqual(diff2["changed_ids"], [1])

    def test_checkpoint_auto_migrates_legacy_staged_files_table(self):
        from services.scan_checkpoint import _connect_checkpoint

        legacy_ckpt = self.db_dir / "legacy_ckpt.db"
        dt = datetime(2025, 8, 10, 14, 20, 33)
        with closing(sqlite3.connect(str(legacy_ckpt))) as raw_con:
            raw_con.execute(
                """
                CREATE TABLE staged_files (
                    rel_path   TEXT PRIMARY KEY,
                    dir_rel    TEXT NOT NULL,
                    filename   TEXT NOT NULL,
                    extension  TEXT NOT NULL,
                    file_type  TEXT NOT NULL,
                    size       INTEGER NOT NULL,
                    ctime_ts   REAL,
                    mtime_ts   REAL,
                    run_gen    INTEGER NOT NULL
                )
                """
            )
            raw_con.execute(
                "INSERT INTO staged_files VALUES ('a.jpg', '', 'a.jpg', '.jpg', 'image', 42, ?, ?, 1)",
                (dt.timestamp(), dt.timestamp()),
            )
            raw_con.commit()

        with closing(_connect_checkpoint(str(legacy_ckpt))) as migrated:
            cols = {r[1] for r in migrated.execute("PRAGMA table_info(staged_files)").fetchall()}
            self.assertIn("mtime_sec_str", cols)
            sec_str = migrated.execute(
                "SELECT mtime_sec_str FROM staged_files WHERE rel_path = 'a.jpg'"
            ).fetchone()[0]
            self.assertEqual(sec_str, "2025-08-10 14:20:33")


class ScannerMftAndOrderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory(prefix="gallery-mft-test-")))

    def test_scan_one_directory_sorts_children_and_skips_nas_dirs(self):
        from services import scanner

        for sub in ("z_folder", "A_folder", "m_folder", "@eaDir", "#recycle"):
            (self.tmp / sub).mkdir()
        emitted = []
        children = scanner._scan_one_directory(str(self.tmp), str(self.tmp), emitted.append)
        self.assertEqual(
            [Path(c).name for c in children],
            ["A_folder", "m_folder", "z_folder"],
        )

    @unittest.skipUnless(os.name == "nt", "Windows NTFS MFT volume test")
    def test_mft_groups_parent_dirs_sorted_without_per_file_os_stat(self):
        from services import scanner

        src = self.tmp / "library"
        outside = self.tmp / "outside_library"
        for rel in ("z_album/z1.jpg", "A_album/a1.jpg", "A_album/a2.png", "root_img.jpg", "@eaDir/hidden.jpg"):
            p = src / Path(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"media")
        (outside / "ignore.jpg").parent.mkdir(parents=True, exist_ok=True)
        (outside / "ignore.jpg").write_bytes(b"outside")

        _drive, tail = os.path.splitdrive(os.path.abspath(str(self.tmp)))
        parts = [p for p in tail.strip("\\/").split(os.sep) if p]

        records: list[bytes] = []
        cur_parent = 5
        next_frn = 100
        for part in parts:
            records.append(_pack_usn_record_v2(next_frn, cur_parent, part, True))
            cur_parent = next_frn
            next_frn += 1

        tmp_frn = cur_parent
        src_frn = 200
        out_frn = 201
        z_frn = 202
        a_frn = 203
        ea_frn = 204
        records.extend([
            _pack_usn_record_v2(src_frn, tmp_frn, "library", True),
            _pack_usn_record_v2(out_frn, tmp_frn, "outside_library", True),
            _pack_usn_record_v2(z_frn, src_frn, "z_album", True),
            _pack_usn_record_v2(a_frn, src_frn, "A_album", True),
            _pack_usn_record_v2(ea_frn, src_frn, "@eaDir", True),
            _pack_usn_record_v2(301, z_frn, "z1.jpg", False),
            _pack_usn_record_v2(302, out_frn, "ignore.jpg", False),
            _pack_usn_record_v2(303, ea_frn, "hidden.jpg", False),
            _pack_usn_record_v2(304, a_frn, "a2.png", False),
            _pack_usn_record_v2(305, src_frn, "root_img.jpg", False),
            _pack_usn_record_v2(306, a_frn, "a1.jpg", False),
        ])

        batch_buf = struct.pack("<Q", 9999) + b"".join(records)
        eof_buf = struct.pack("<Q", 9999)
        ioctl_calls = [batch_buf, eof_buf]

        class FakeHandle:
            def Close(self):
                pass

        fake_win32file = types.ModuleType("win32file")
        fake_win32file.CreateFile = lambda *a, **kw: FakeHandle()
        fake_win32file.DeviceIoControl = lambda *a, **kw: ioctl_calls.pop(0)

        fake_win32con = types.ModuleType("win32con")
        fake_win32con.GENERIC_READ = 1
        fake_win32con.FILE_SHARE_READ = 1
        fake_win32con.FILE_SHARE_WRITE = 2
        fake_win32con.FILE_SHARE_DELETE = 4
        fake_win32con.OPEN_EXISTING = 3

        fake_winioctlcon = types.ModuleType("winioctlcon")
        fake_winioctlcon.FSCTL_ENUM_USN_DATA = 0x000900B3

        real_os_stat = os.stat

        def forbid_per_file_stat(target_path, *args, **kwargs):
            ext = os.path.splitext(str(target_path))[1].lower()
            if ext in {".jpg", ".png"}:
                raise AssertionError(f"_scan_via_mft must not call per-file os.stat({target_path!r})")
            return real_os_stat(target_path, *args, **kwargs)

        visited_dirs: list[str] = []
        real_scan_one = scanner._scan_one_directory

        def spy_scan_one(dir_path, source_dir, emit, **kwargs):
            visited_dirs.append(os.path.normcase(os.path.abspath(dir_path)))
            return real_scan_one(dir_path, source_dir, emit, **kwargs)

        with patch.dict(
            sys.modules,
            {"win32file": fake_win32file, "win32con": fake_win32con, "winioctlcon": fake_winioctlcon},
        ), patch.object(scanner, "_is_admin", return_value=True), patch.object(
            scanner.sys, "platform", "win32"
        ), patch.object(
            scanner.os, "stat", side_effect=forbid_per_file_stat
        ), patch.object(
            scanner, "_scan_one_directory", side_effect=spy_scan_one
        ):
            rows = scanner._scan_via_mft(str(src))

        self.assertIsNotNone(rows)
        self.assertEqual(visited_dirs, sorted(visited_dirs))
        self.assertEqual(len(visited_dirs), 3)
        found_rels = {r["relative_path"] for r in rows}
        self.assertEqual(
            found_rels,
            {
                "root_img.jpg",
                os.path.normpath("A_album/a1.jpg"),
                os.path.normpath("A_album/a2.png"),
                os.path.normpath("z_album/z1.jpg"),
            },
        )


class FastImpactAndCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory(prefix="gallery-impact-fast-")))
        import config
        from services import impact, signature_store

        self.db_dir = self.tmp / "db"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.files_db = self.db_dir / "imp_files.db"
        sig_paths = {
            "thumbnail": str(self.db_dir / "imp_thumb_sig.db"),
            "tags_wd": str(self.db_dir / "imp_tag_sig.db"),
            "tags_ram": str(self.db_dir / "imp_tag_sig.db"),
            "scene": str(self.db_dir / "imp_tag_sig.db"),
            "face": str(self.db_dir / "imp_face_sig.db"),
            "search": str(self.db_dir / "imp_search_sig.db"),
            "color": str(self.db_dir / "imp_color_sig.db"),
        }
        self.enterContext(patch.object(config, "CURRENT_PROFILE", "imp"))
        self.enterContext(patch.object(config, "DATABASE_PROFILE", "imp"))
        self.enterContext(patch.object(config, "DATABASE_DIR", str(self.db_dir)))
        self.enterContext(patch.object(config, "DATABASE_PATH", str(self.files_db)))
        self.enterContext(patch.object(config, "ARTIFACT_SIG_DB_PATH", str(self.db_dir / "imp_artifact_sig.db")))
        self.enterContext(patch.object(config, "SIG_DB_PATHS", sig_paths))
        self.enterContext(patch.dict(os.environ, {"AISMART_IMPACT_CACHE_DIR": str(self.db_dir)}))
        signature_store.reset_for_tests()
        impact.clear_impact_cache()

    def _init_files_table(self, rows: list[tuple[int, str, int]]) -> set[int]:
        with closing(sqlite3.connect(str(self.files_db))) as con:
            con.execute("PRAGMA journal_mode = WAL")
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY,
                    relative_path TEXT NOT NULL UNIQUE,
                    file_type TEXT NOT NULL,
                    is_excluded INTEGER DEFAULT 0
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS ix_files_file_type ON files(file_type)")
            con.execute("CREATE INDEX IF NOT EXISTS ix_files_is_excluded ON files(is_excluded)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_files_excl_type ON files(is_excluded, file_type)")
            con.execute("DELETE FROM files")
            con.executemany(
                "INSERT INTO files(id, relative_path, file_type, is_excluded) VALUES (?, ?, ?, ?)",
                [(fid, f"f_{fid}.{ftype}", ftype, excl) for fid, ftype, excl in rows],
            )
            con.commit()
        return {fid for fid, ftype, excl in rows if ftype == "image" and excl == 0}

    def _reference_impact(self, cur: dict[str, str], deps: dict[str, str], universe: set[int]) -> dict:
        from services import impact, signature_store

        cur_thumb = signature_store.current_file_ids("thumbnail", cur["thumbnail"]) & universe
        expected = {}
        for dim, sig in cur.items():
            dep = deps.get(dim)
            dep_cur = cur_thumb if dep == "thumbnail" else None
            expected[dim] = {
                "signature": sig,
                **impact.impact_for_dimension(dim, sig, universe, dep_cur),
            }
        return expected

    def test_contiguous_large_and_mixed_match_python_reference_and_cache(self):
        from services import impact, signature_store, signatures

        n_rows = 22_000
        rows = []
        for fid in range(1, n_rows + 1):
            if fid % 500 == 0:
                rows.append((fid, "video", 0))
            elif fid % 700 == 0:
                rows.append((fid, "image", 1))
            elif fid % 1100 == 0:
                rows.append((fid, "gif", 0))
            else:
                rows.append((fid, "image", 0))
        universe = self._init_files_table(rows)

        cur = {
            "thumbnail": "SIG_THUMB_CUR",
            "tags_wd": "SIG_WD_CUR",
            "tags_ram": "SIG_RAM_CUR",
            "color": "SIG_COLOR_CUR",
            "scene": "SIG_SCENE_CUR",
            "search": "SIG_SEARCH_CUR",
            "face": "SIG_FACE_CUR",
            "llm": "SIG_LLM_CUR",
        }
        deps = {"tags_wd": "thumbnail", "tags_ram": "thumbnail", "color": "thumbnail", "scene": "thumbnail"}

        batch = []
        for fid in range(1, 21_501):
            batch.append((fid, "thumbnail", "SIG_THUMB_CUR"))
        batch.append((99_999, "thumbnail", "SIG_THUMB_CUR"))
        for fid in range(1, 21_801):
            batch.append((fid, "tags_wd", "SIG_WD_CUR"))
        for fid in range(1, 20_501):
            batch.append((fid, "face", "SIG_FACE_OLD"))
        for fid in range(1, 301):
            batch.append((fid, "search", "SIG_SEARCH_CUR"))
        for fid in range(301, 451):
            batch.append((fid, "search", "SIG_SEARCH_OLD"))
        batch.append((88_888, "search", "SIG_SEARCH_OLD"))
        for fid in (1, 2, 500, 700, 21_600):
            batch.append((fid, "color", "SIG_COLOR_CUR"))
        batch.append((3, "color", "SIG_COLOR_OLD"))
        for fid in (10, 20, 21_700):
            batch.append((fid, "tags_ram", "SIG_RAM_CUR"))
        signature_store.record_signatures_batch(batch)

        expected = self._reference_impact(cur, deps, universe)

        with patch.object(signatures, "current_signatures", return_value=cur), patch.object(
            signatures, "current_dependencies", return_value=deps
        ):
            actual = impact.compute_impact()
            self.assertEqual(actual, expected)

            cache_json = self.db_dir / "imp_impact_cache.json"
            self.assertTrue(cache_json.is_file())
            impact.clear_impact_cache()

            universe_scan_calls = []
            real_inspect = impact._inspect_files_universe_ro

            def track_inspect(p):
                universe_scan_calls.append(p)
                return real_inspect(p)

            with patch.object(impact, "_inspect_files_universe_ro", side_effect=track_inspect):
                cached_actual = impact.compute_impact()
            self.assertEqual(universe_scan_calls, [], "Persisted JSON cache hit must bypass SQLite scan")
            self.assertEqual(cached_actual, expected)

            signature_store.record_signature(301, "search", "SIG_SEARCH_CUR")
            updated_expected = self._reference_impact(cur, deps, universe)
            self.assertNotEqual(updated_expected["search"], expected["search"])
            refreshed = impact.compute_impact()
            self.assertEqual(refreshed, updated_expected)

    def test_gapped_deleted_holes_and_monkeypatch_fallback_match_python_reference(self):
        from services import impact, signature_store, signatures

        rows = [
            (5, "image", 0),
            (6, "image", 0),
            (7, "video", 0),
            (10, "image", 1),
            (11, "image", 0),
            (20, "image", 0),
        ]
        universe = self._init_files_table(rows)
        self.assertEqual(universe, {5, 6, 11, 20})

        cur = {
            "thumbnail": "T1",
            "tags_wd": "W1",
            "tags_ram": "R1",
            "color": "C1",
            "scene": "S1",
            "search": "SR1",
            "face": "F1",
            "llm": "L1",
        }
        deps = {"tags_wd": "thumbnail", "color": "thumbnail"}

        signature_store.record_signatures_batch([
            (5, "thumbnail", "T1"),
            (6, "thumbnail", "T_OLD"),
            (8, "thumbnail", "T1"),
            (99, "thumbnail", "T1"),
            (5, "tags_wd", "W1"),
            (6, "tags_wd", "W1"),
            (8, "tags_wd", "W1"),
            (11, "tags_wd", "W_OLD"),
            (20, "face", "F1"),
        ])

        expected = self._reference_impact(cur, deps, universe)
        with patch.object(signatures, "current_signatures", return_value=cur), patch.object(
            signatures, "current_dependencies", return_value=deps
        ):
            info = impact._inspect_files_universe_ro(str(self.files_db))
            self.assertEqual(info["mode"], "join_files")
            actual = impact.compute_impact()
            self.assertEqual(actual, expected)

            with patch.object(impact, "_image_ids", lambda: {5}):
                sub_out = impact.compute_impact()
                self.assertEqual(sub_out["thumbnail"]["total"], 1)
                self.assertEqual(sub_out["thumbnail"]["current"], 1)


@unittest.skipUnless(HAS_SQLALCHEMY, "SQLAlchemy integration tests run under pytest / rtx3050 env")
class InitializerAndSchemaIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory(prefix="gallery-init-int-")))
        import config
        import models.database as mdb
        from services import impact, signature_store

        self.src = self.tmp / "src"
        self.db_dir = self.tmp / "db"
        self.src.mkdir(parents=True, exist_ok=True)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        tag_dir = self.db_dir / "int_tag_stores"
        self.enterContext(patch.dict(os.environ, {
            "AISMART_SCAN_DISABLE_MFT": "1",
            "AISMART_IMPACT_CACHE_DIR": str(self.db_dir),
            "AISMART_VIEW_CACHE_DIR": str(self.db_dir),
        }))
        self.enterContext(patch.object(config, "CURRENT_PROFILE", "int_test"))
        self.enterContext(patch.object(config, "DATABASE_PROFILE", "int_test"))
        self.enterContext(patch.object(config, "SOURCE_DIR", str(self.src)))
        self.enterContext(patch.object(config, "DATABASE_DIR", str(self.db_dir)))
        self.enterContext(patch.object(config, "DELTA_LAKE_DIR", str(self.db_dir / "delta")))
        self.enterContext(patch.object(config, "DATABASE_PATH", str(self.db_dir / "int_test_files.db")))
        self.enterContext(patch.object(config, "THUMBNAIL_DB_PATH", str(self.db_dir / "int_test_thumbnails.db")))
        self.enterContext(patch.object(config, "TAGS_DB_PATH", str(self.db_dir / "int_test_tags.db")))
        self.enterContext(patch.object(config, "LEGACY_TAGS_DB_PATH", str(self.db_dir / "int_test_tags.db")))
        self.enterContext(patch.object(config, "TAG_STORES_DIR", str(tag_dir)))
        self.enterContext(patch.object(config, "TAGS_WD_DB_PATH", str(tag_dir / "int_test_tags_wd.db")))
        self.enterContext(patch.object(config, "TAGS_RAM_DB_PATH", str(tag_dir / "int_test_tags_ram.db")))
        self.enterContext(patch.object(config, "TAGS_SCENE_DB_PATH", str(tag_dir / "int_test_tags_scene.db")))
        self.enterContext(patch.object(config, "TAGS_USER_DB_PATH", str(tag_dir / "int_test_tags_user.db")))
        self.enterContext(patch.object(config, "TAGS_AGGREGATE_DB_PATH", str(tag_dir / "int_test_tags_all.db")))
        self.enterContext(patch.object(config, "FACES_DB_PATH", str(self.db_dir / "int_test_faces.db")))
        self.enterContext(patch.object(config, "DESCRIPTIONS_DB_PATH", str(self.db_dir / "int_test_desc.db")))
        self.enterContext(patch.object(config, "COLORS_DB_PATH", str(self.db_dir / "int_test_colors.db")))
        self.enterContext(patch.object(config, "SETTINGS_DB_PATH", str(self.db_dir / "int_test_settings.db")))
        self.enterContext(patch.object(config, "ARTIFACT_SIG_DB_PATH", str(self.db_dir / "int_test_sig.db")))
        self.enterContext(patch.object(config, "SIG_DB_PATHS", {
            "thumbnail": str(self.db_dir / "int_test_thumb_sig.db"),
            "tags_wd": str(self.db_dir / "int_test_tag_sig.db"),
            "tags_ram": str(self.db_dir / "int_test_tag_sig.db"),
            "scene": str(self.db_dir / "int_test_tag_sig.db"),
            "face": str(self.db_dir / "int_test_face_sig.db"),
            "search": str(self.db_dir / "int_test_search_sig.db"),
            "color": str(self.db_dir / "int_test_color_sig.db"),
        }))

        self._dispose_all_engines(mdb)
        signature_store.reset_for_tests()
        impact.clear_impact_cache()

    def tearDown(self):
        import models.database as mdb
        self._dispose_all_engines(mdb)

    @staticmethod
    def _dispose_all_engines(mdb) -> None:
        for attr in ("_files_engine", "_faces_engine", "_desc_engine", "_colors_engine"):
            eng = getattr(mdb, attr, None)
            if eng is not None:
                try:
                    eng.dispose()
                except Exception:
                    pass
                setattr(mdb, attr, None)
        for eng in list(getattr(mdb, "_tag_engines", {}).values()):
            try:
                eng.dispose()
            except Exception:
                pass
        getattr(mdb, "_tag_engines", {}).clear()
        getattr(mdb, "_tag_session_factories", {}).clear()
        for attr in (
            "_files_session_factory",
            "_faces_session_factory",
            "_desc_session_factory",
            "_colors_session_factory",
        ):
            setattr(mdb, attr, None)

    def test_init_db_creates_idx_files_excl_type_and_view_warmup_warms_impact(self):
        import config
        import models.database as mdb
        from services import impact, signatures, view_warmup

        mdb.init_db()
        with closing(sqlite3.connect(config.DATABASE_PATH)) as con:
            idxs = {
                r[0]
                for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='files'"
                ).fetchall()
            }
        self.assertIn("idx_files_excl_type", idxs)

        cur_sigs = {d: f"WARM_{d}" for d in signatures.DIMENSIONS}
        impact_calls = []
        real_compute = impact.compute_impact

        def spy_compute():
            res = real_compute()
            impact_calls.append(res)
            return res

        fake_gallery = types.ModuleType("routes.gallery")
        fake_gallery._extensions_live = lambda folder="": {}
        fake_gallery._gallery_stats_live = lambda folder="": {"total": 0, "by_type": {}}
        fake_gallery._extension_counts_live = lambda: {}

        fake_timeline = types.ModuleType("routes.timeline")
        fake_timeline._folder_timeline_live = lambda folder="": []

        fake_faces = types.ModuleType("routes.faces")
        fake_faces._face_stats_live = lambda: {"persons": 0, "faces": 0}

        fake_tags = types.ModuleType("routes.tags")
        fake_tags._tag_filter_policy = lambda *a: types.SimpleNamespace(
            wd_min_milli=750, ram_min_milli=750, scene_top_k=5
        )

        fake_tag_stats = types.ModuleType("services.tag_stats")
        fake_tag_stats.read_stats = lambda policy: {"state": "building", "items": []}

        fake_tag_agg = types.ModuleType("services.tag_aggregate")
        fake_tag_agg.read_tag_view_revision = lambda: types.SimpleNamespace(cache_identity="rev0")

        with patch.dict(
            sys.modules,
            {
                "routes.gallery": fake_gallery,
                "routes.timeline": fake_timeline,
                "routes.faces": fake_faces,
                "routes.tags": fake_tags,
                "services.tag_stats": fake_tag_stats,
                "services.tag_aggregate": fake_tag_agg,
            },
        ), patch.object(signatures, "current_signatures", return_value=cur_sigs), patch.object(
            signatures, "current_dependencies", return_value={}
        ), patch.object(impact, "compute_impact", side_effect=spy_compute):
            summary = view_warmup.warm_view_caches()

        self.assertEqual(len(impact_calls), 1)
        self.assertGreaterEqual(summary["stats"], 1)

    def test_initializer_resumable_scan_usn_fastpath_replace_and_batched_relocate(self):
        import models.database as mdb
        from services import initializer, scanner, signature_store
        from services import scan_checkpoint

        extra_mods: dict[str, types.ModuleType] = {}
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            pa_stub = types.ModuleType("pyarrow")
            pa_stub.string = lambda: "string"
            pa_stub.int64 = lambda: "int64"
            pa_stub.int32 = lambda: "int32"
            pa_stub.timestamp = lambda unit: f"ts_{unit}"
            pa_stub.field = lambda name, typ: (name, typ)
            pa_stub.schema = lambda fields: list(fields)
            pa_stub.Table = object
            pa_pq_stub = types.ModuleType("pyarrow.parquet")
            pa_stub.parquet = pa_pq_stub
            extra_mods["pyarrow"] = pa_stub
            extra_mods["pyarrow.parquet"] = pa_pq_stub

        extract_calls: list[int] = []

        def fake_extract(file_list):
            extract_calls.append(len(file_list))
            return [
                dict(row, file_sha512="SHA_NEW", width=100, height=80, resolution=8000)
                for row in file_list
            ]

        fake_metadata = types.ModuleType("services.metadata")
        fake_metadata.extract_metadata_batch = fake_extract
        extra_mods["services.metadata"] = fake_metadata

        fake_tdi = types.ModuleType("services.tag_directory_index")
        fake_tdi.ensure_index_background = lambda **kw: {"status": "ready"}
        fake_tdi.schedule_after_file_change = lambda **kw: {"status": "queued"}
        extra_mods["services.tag_directory_index"] = fake_tdi

        (self.src / "album").mkdir()
        f_a = self.src / "a.jpg"
        f_b = self.src / "album" / "b.jpg"
        f_a.write_bytes(b"img-a-v1")
        f_b.write_bytes(b"img-b-v1")

        with patch.dict(sys.modules, extra_mods):
            from models import file_info
            import services

            with patch.object(services, "metadata", fake_metadata, create=True), patch.object(
                services, "tag_directory_index", fake_tdi, create=True
            ), patch.object(initializer, "SOURCE_DIR", str(self.src)), patch.object(
                scanner, "SOURCE_DIR", str(self.src)
            ), patch.object(file_info, "write_to_delta_lake", return_value=True):
                r1 = initializer.run_incremental_update(generate_artifacts=False)
                self.assertEqual(r1, {"new_count": 2, "deleted_count": 0, "changed_count": 0})
                self.assertEqual(extract_calls, [2])

                extract_calls.clear()
                r2 = initializer.run_incremental_update(generate_artifacts=False)
                self.assertEqual(r2, {"new_count": 0, "deleted_count": 0, "changed_count": 0})
                self.assertEqual(extract_calls, [])

                with patch.object(
                    scan_checkpoint.ResumableScanSession,
                    "run",
                    return_value={
                        "run_gen": 1,
                        "total_files": 2,
                        "resumed_dirs": 0,
                        "scanned_dirs": 0,
                        "usn_zero_change": True,
                        "db_path": "dummy",
                    },
                ), patch.object(
                    scan_checkpoint,
                    "stream_diff_against_files_db",
                    side_effect=AssertionError("USN zero-change hit must skip SQL diff"),
                ):
                    r_usn = initializer.run_incremental_update(generate_artifacts=False)
                    self.assertEqual(r_usn, {"new_count": 0, "deleted_count": 0, "changed_count": 0})

                sess = mdb.get_session()
                try:
                    fid_a = sess.query(mdb.File.id).filter_by(relative_path="a.jpg").scalar()
                finally:
                    sess.close()
                signature_store.record_signature(fid_a, "tags_wd", "OLD_WD_SIG")

                f_a.write_bytes(b"img-a-v2-longer-payload")
                new_mt = f_a.stat().st_mtime + 10.0
                os.utime(f_a, (new_mt, new_mt))

                extract_calls.clear()
                r3 = initializer.run_incremental_update(generate_artifacts=False)
                self.assertEqual(r3, {"new_count": 0, "deleted_count": 0, "changed_count": 1})
                self.assertEqual(extract_calls, [1])
                self.assertIsNone(signature_store.get_signature(fid_a, "tags_wd"))

                relocated_src = self.tmp / "relocated_src"
                os.rename(self.src, relocated_src)
                extract_calls.clear()
                with patch.object(initializer, "SOURCE_DIR", str(relocated_src)), patch.object(
                    scanner, "SOURCE_DIR", str(relocated_src)
                ):
                    r4 = initializer.run_incremental_update(generate_artifacts=False)
                    self.assertEqual(r4, {"new_count": 0, "deleted_count": 0, "changed_count": 0})
                    self.assertEqual(extract_calls, [], "Drive relocation must NOT re-extract file metadata!")

                    sess = mdb.get_session()
                    try:
                        abs_paths = [r[0] for r in sess.query(mdb.File.absolute_path).all()]
                    finally:
                        sess.close()
                    for p in abs_paths:
                        self.assertTrue(
                            os.path.normcase(p).startswith(os.path.normcase(str(relocated_src))),
                            f"Expected relocated prefix on {p}",
                        )

                    swapped_case_src = str(relocated_src)[0].swapcase() + str(relocated_src)[1:]
                    extract_calls.clear()
                    with patch.dict(os.environ, {"AISMART_SCAN_CHECKPOINT": "0"}), patch.object(
                        initializer, "SOURCE_DIR", swapped_case_src
                    ), patch.object(scanner, "SOURCE_DIR", swapped_case_src):
                        r5 = initializer.run_incremental_update(generate_artifacts=False)
                        self.assertEqual(r5, {"new_count": 0, "deleted_count": 0, "changed_count": 0})
                        self.assertEqual(extract_calls, [])


if __name__ == "__main__":
    unittest.main()
