# PURPOSE: Guard disk headroom and redirect temporary files into project-local logs/tmp so SQLite sorts, PyArrow, and FFmpeg never fill C:\ or pollute the repo root.
# WHEN: Invoked before/during large scans, SQLite maintenance, or artifact batch runs.
# MAINTAIN: Keep stdlib-only and respect isolated pytest / .tmp environments.
# DO NOT: Create temp directories in the repository root or fail hard when open temp files are locked on Windows.
from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import time

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GIB = float(1024 ** 3)


def _resolve_root(root: str | os.PathLike | None = None) -> str:
    if root is not None:
        return os.path.abspath(os.fspath(root))
    return str(_REPO_ROOT)


def _is_isolated_test_temp_path(path_value: str) -> bool:
    if not path_value:
        return False
    normalized = str(path_value).replace("\\", "/")
    for part in normalized.split("/"):
        low = part.strip().lower()
        if not low:
            continue
        if low in {".tmp", ".pytest_tmp", ".pytest_cache"} or low.startswith("pytest"):
            return True
    return False


def ensure_project_temp_dir(root: str | os.PathLike | None = None) -> str:
    """Ensure `<repo_root>/logs/tmp` exists and point TEMP/TMP/TMPDIR/SQLITE_TMPDIR to it
    unless currently running inside an isolated pytest / `.tmp` directory."""
    base_root = _resolve_root(root)
    temp_dir = os.path.join(base_root, "logs", "tmp")
    os.makedirs(temp_dir, exist_ok=True)

    in_isolated_test_run = any(
        _is_isolated_test_temp_path(os.environ.get(var, ""))
        for var in ("TEMP", "TMP", "TMPDIR")
    ) or (root is None and "PYTEST_CURRENT_TEST" in os.environ)

    if not in_isolated_test_run:
        for var in ("TEMP", "TMP", "TMPDIR", "SQLITE_TMPDIR"):
            os.environ[var] = temp_dir

    return temp_dir


def prune_stale_temp_files(
    max_age_hours: float = 6.0,
    root: str | os.PathLike | None = None,
) -> dict:
    """Delete unlocked files and empty directories older than `max_age_hours` inside `<repo_root>/logs/tmp`."""
    base_root = _resolve_root(root)
    temp_dir = os.path.join(base_root, "logs", "tmp")
    if not os.path.isdir(temp_dir):
        return {"removed_files": 0, "reclaimed_bytes": 0}

    cutoff = time.time() - max(0.0, float(max_age_hours)) * 3600.0
    removed_files = 0
    reclaimed_bytes = 0

    for dirpath, dirnames, filenames in os.walk(temp_dir, topdown=False, followlinks=False):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                st = os.lstat(fpath)
                if st.st_mtime > cutoff:
                    continue
                fsize = int(st.st_size)
                os.unlink(fpath)
                removed_files += 1
                reclaimed_bytes += fsize
            except (PermissionError, OSError):
                continue

        for dname in dirnames:
            dpath = os.path.join(dirpath, dname)
            try:
                if os.path.islink(dpath):
                    continue
                dst = os.lstat(dpath)
                if dst.st_mtime <= cutoff and not os.listdir(dpath):
                    os.rmdir(dpath)
            except (PermissionError, OSError):
                continue

    return {
        "removed_files": removed_files,
        "reclaimed_bytes": reclaimed_bytes,
    }


def _existing_anchor_path(target_path: str | os.PathLike) -> str:
    probe = os.path.abspath(os.fspath(target_path))
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if not parent or parent == probe:
            break
        probe = parent
    return probe


def check_disk_headroom(
    path: str | os.PathLike,
    min_free_bytes: int,
    label: str = "operation",
) -> dict:
    """Check available free space at `path` via `shutil.disk_usage`; raise RuntimeError if below `min_free_bytes`."""
    anchor = _existing_anchor_path(path)
    usage = shutil.disk_usage(anchor)
    total = int(usage.total)
    used = int(usage.used)
    free = int(usage.free)
    required = int(min_free_bytes)

    if free < required:
        raise RuntimeError(
            f"Insufficient disk space for {label} on {anchor!r}: "
            f"{free / _GIB:.2f} GiB free < {required / _GIB:.2f} GiB required "
            f"(total {total / _GIB:.2f} GiB, used {used / _GIB:.2f} GiB)"
        )

    return {
        "total": total,
        "used": used,
        "free": free,
    }
