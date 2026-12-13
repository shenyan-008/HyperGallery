# PURPOSE: Read-only health/progress monitor for local gallery processing jobs.
# WHEN: cli.py monitor needs compact local status samples.
# MAINTAIN: Keep this service read-only; stop logic belongs in local_process_control.
# DO NOT: Read photo content, write DBs, or stop/start processes.
import glob
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROG = re.compile(r"dim=(\w*)\s+done=(\d+)/(\d+)\s+success=(\d+)\s+errors=(\d+)")


def _sh(cmd, timeout=15):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=True,
                              encoding="utf-8", errors="replace")
        return (proc.stdout or "").strip()
    except Exception as exc:
        return "ERR:%s" % exc


def _log_dir(profile=None):
    safe_profile = (profile or "local").strip() or "local"
    return os.path.join(_REPO, "logs", "%s_local" % safe_profile)


def _latest(pattern, profile=None):
    files = glob.glob(os.path.join(_log_dir(profile), pattern))
    return max(files, key=os.path.getmtime) if files else None


def _last_progress(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            tail = fh.readlines()[-400:]
    except OSError:
        return None
    for line in reversed(tail):
        match = _PROG.search(line)
        if match:
            return (match.group(1), int(match.group(2)), int(match.group(3)),
                    int(match.group(4)), int(match.group(5)))
    return None


def _gpu():
    out = _sh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits")
    match = re.search(r"(\d+)\s*,\s*(\d+)", out)
    return (int(match.group(1)), int(match.group(2))) if match else (None, None)


def _sqlite_readonly_uri(path):
    return Path(os.path.abspath(os.fspath(path))).as_uri() + "?mode=ro"


def _quarantined(threshold=3):
    try:
        import config
        if not os.path.exists(config.ARTIFACT_SIG_DB_PATH):
            return None
        conn = sqlite3.connect(
            _sqlite_readonly_uri(config.ARTIFACT_SIG_DB_PATH), uri=True, timeout=5
        )
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA query_only=ON")
            row = conn.execute("SELECT COUNT(*) FROM dim_failures WHERE n>=?", (threshold,)).fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()
    except Exception:
        return None


def sample(no_db=False, profile=None):
    log_dir = _log_dir(profile)
    attempt_log = _latest("attempt_*.log", profile=profile)
    face_log = os.path.join(log_dir, "face_worker.log")
    main_p = _last_progress(attempt_log)
    face_p = _last_progress(face_log)
    gpu_u, gpu_m = _gpu()
    return {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "main_dim": main_p[0] if main_p else "-",
        "main_success": main_p[3] if main_p else 0,
        "main_errors": main_p[4] if main_p else 0,
        "face_success": face_p[3] if face_p else 0,
        "face_errors": face_p[4] if face_p else 0,
        "gpu_util": gpu_u,
        "gpu_mem_mb": gpu_m,
        "quarantined": None if no_db else _quarantined(),
    }


def run(interval=60, once=False, no_db=False, profile=None):
    os.makedirs(_log_dir(profile), exist_ok=True)
    while True:
        cur = sample(no_db=no_db, profile=profile)
        print("%s main=%s/%s face=%s/%s gpu=%s%% vram=%sMB quar=%s" % (
            cur["ts"], cur["main_success"], cur["main_errors"],
            cur["face_success"], cur["face_errors"], cur["gpu_util"],
            cur["gpu_mem_mb"], cur["quarantined"]), flush=True)
        if once:
            return 0
        time.sleep(interval)
