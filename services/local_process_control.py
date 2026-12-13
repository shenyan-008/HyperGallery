# PURPOSE: Scoped local supervisor process control for the unified gallery CLI.
# WHEN: cli.py status/stop/supervise --detached needs local process management.
# MAINTAIN: Stop logic must remain explicit and repository-scoped.
# DO NOT: Kill by broad process name, touch photo data, or manage VR processes.
import json
import os
import re
import signal
import subprocess
import sys
import time

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200


def _repo_dir(repo_dir=None):
    return os.path.abspath(repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _normalize_path_text(text):
    return (text or "").replace("/", "\\").lower()


def _profile_log_dir(repo_dir=None, profile=None):
    safe_profile = (profile or "local").strip() or "local"
    return os.path.join(_repo_dir(repo_dir), "logs", "%s_local" % safe_profile)


def supervisor_pid_path(repo_dir=None, profile=None):
    return os.path.join(_profile_log_dir(repo_dir, profile), "supervisor.pid")


def write_supervisor_pid(repo_dir=None, pid=None, log=None, command=None, profile=None):
    path = supervisor_pid_path(repo_dir, profile)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "pid": int(pid if pid is not None else os.getpid()),
        "repo_dir": _repo_dir(repo_dir),
        "profile": profile or "local",
        "log": log or "",
        "command": command or "",
        "recorded_at": time.time(),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, sort_keys=True)
    return path


def read_supervisor_pid(repo_dir=None, profile=None):
    try:
        with open(supervisor_pid_path(repo_dir, profile), "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        payload["pid"] = int(payload["pid"])
        return payload
    except (OSError, ValueError, TypeError, json.JSONDecodeError, KeyError):
        return None


def _powershell_processes():
    ps = (
        "$ErrorActionPreference='SilentlyContinue'; "
        "Get-CimInstance Win32_Process | ? {$_.Name -eq 'python.exe'} | "
        "Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except Exception as exc:
        return [], str(exc)
    if proc.returncode != 0:
        return [], (proc.stderr or proc.stdout or "").strip()
    text = (proc.stdout or "").strip()
    if not text:
        return [], None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return [], str(exc)
    return ([data] if isinstance(data, dict) else data), None


def _posix_processes():
    try:
        proc = subprocess.run(
            ["ps", "-eo", "pid=,ppid=,comm=,args="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except Exception as exc:
        return [], str(exc)
    if proc.returncode != 0:
        return [], (proc.stderr or proc.stdout or "").strip()
    rows = []
    for line in (proc.stdout or "").splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        pid_text, ppid_text, name, cmdline = parts
        if "python" not in name.lower():
            continue
        try:
            pid_val = int(pid_text)
            ppid_val = int(ppid_text)
        except ValueError:
            continue
        rows.append({
            "ProcessId": pid_val,
            "ParentProcessId": ppid_val,
            "Name": name,
            "CommandLine": cmdline,
        })
    return rows, None


def _format_process(row, role, source="wmi"):
    return {
        "pid": int(row.get("ProcessId") or 0),
        "ppid": int(row.get("ParentProcessId") or 0),
        "name": row.get("Name") or "python.exe",
        "role": role,
        "source": source,
        "command_line": row.get("CommandLine") or "",
    }


_PROFILE_FLAG_RE = re.compile(r'(?:^|\s)--profile(?:=|\s+)["\']?([^"\'\s]+)["\']?(?=\s|$)')


def _row_profile_matches(row, profile=None):
    if not profile:
        return True
    ncmd = _normalize_path_text(row.get("CommandLine") or "")
    wanted = str(profile).strip().lower()
    matched = [m.lower() for m in _PROFILE_FLAG_RE.findall(ncmd)]
    if matched:
        return wanted in matched
    if wanted == "local" and not re.search(r'(?:^|\s)--profile(?:\s|=|$)', ncmd):
        return True
    return False


def _classify_row(row, repo, family_pids=None, profile=None):
    cmd = row.get("CommandLine") or ""
    ncmd = _normalize_path_text(cmd)
    pid = int(row.get("ProcessId") or 0)
    ppid = int(row.get("ParentProcessId") or 0)
    family = family_pids or set()
    if repo not in ncmd and pid not in family and ppid not in family:
        return None
    if not _row_profile_matches(row, profile):
        return None
    if "services.local_supervisor" in ncmd:
        return "supervisor"
    if "services.local_runner" in ncmd:
        return "face" if "thumbnail:enabled=false" in ncmd and "search:enabled=false" in ncmd else "main"
    if "\\cli.py" in ncmd or " cli.py" in ncmd:
        return "cli"
    return None


def find_local_processes(repo_dir=None, profile=None):
    repo = _normalize_path_text(_repo_dir(repo_dir))
    processes = []
    seed = read_supervisor_pid(repo_dir, profile=profile)
    family_pids = set()
    if seed and seed.get("pid"):
        family_pids.add(int(seed["pid"]))
    seen = set()
    if os.name == "nt":
        rows, error = _powershell_processes()
        source = "wmi"
    else:
        rows, error = _posix_processes()
        source = "ps"
    for row in rows:
        role = _classify_row(row, repo, family_pids | seen, profile=profile)
        if not role:
            continue
        pid = int(row.get("ProcessId") or 0)
        if pid in seen:
            continue
        processes.append(_format_process(row, role, source=source))
        seen.add(pid)
    return {"processes": processes, "error": error}


def build_supervisor_command(repo_dir=None, python_executable=None, scope="stale_missing", limit=0,
                             dim_specs=None, max_attempts=0, cooldown=None, log=None,
                             profile=None,
                             resume_key=None, change_key=None, read_order=None,
                             source_read_mode=None, source_read_workers=0):
    cmd = [python_executable or sys.executable, "-m", "services.local_supervisor"]
    if profile:
        cmd += ["--profile", profile]
    cmd += ["--scope", scope]
    if limit and limit > 0:
        cmd += ["--limit", str(limit)]
    for spec in dim_specs or []:
        cmd += ["--dim", spec]
    if max_attempts:
        cmd += ["--max-attempts", str(max_attempts)]
    if cooldown is not None:
        cmd += ["--cooldown", str(cooldown)]
    if log:
        cmd += ["--log", log]
    if resume_key:
        cmd += ["--resume-key", resume_key]
    if change_key:
        cmd += ["--change-key", change_key]
    if read_order:
        cmd += ["--read-order", read_order]
    if source_read_mode:
        cmd += ["--source-read-mode", source_read_mode]
    if source_read_workers:
        cmd += ["--source-read-workers", str(source_read_workers)]
    return cmd


def build_supervisor_env(base_env=None, workers=0, avif_effort=None, concurrent=True,
                         face_subprocess=True, source_read_mode="parallel", source_read_workers=0):
    env = dict(base_env or os.environ)
    if workers:
        env["AISMART_MAX_WORKERS"] = str(workers)
    if avif_effort is not None:
        env["AISMART_THUMB_AVIF_EFFORT"] = str(avif_effort)
    env["AISMART_SOURCE_READ_MODE"] = source_read_mode or "parallel"
    if source_read_workers:
        env["AISMART_SOURCE_READ_WORKERS"] = str(source_read_workers)
    serialized = env["AISMART_SOURCE_READ_MODE"] in ("leaf-serial", "read-once-fanout")
    env["AISMART_CONVERGE_CONCURRENT"] = "0" if serialized else ("1" if concurrent else "0")
    env["AISMART_FACE_SUBPROCESS"] = "0" if env["AISMART_SOURCE_READ_MODE"] == "read-once-fanout" else ("1" if face_subprocess else "0")
    env.pop("KMP_DUPLICATE_LIB_OK", None)
    env.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")
    return env


def default_supervisor_log(repo_dir=None, profile=None):
    log_dir = _profile_log_dir(repo_dir, profile)
    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(log_dir, "supervisor_%s.log" % time.strftime("%Y%m%d_%H%M%S"))


def launch_detached_supervisor(repo_dir=None, python_executable=None, scope="stale_missing", limit=0,
                               dim_specs=None, workers=0, avif_effort=None, concurrent=True,
                               face_subprocess=True, log=None, max_attempts=0, cooldown=None,
                               profile=None,
                               resume_key=None, change_key=None, read_order=None,
                               source_read_mode=None, source_read_workers=0):
    repo = _repo_dir(repo_dir)
    log_path = log or default_supervisor_log(repo, profile)
    cmd = build_supervisor_command(repo, python_executable, scope, limit, dim_specs, max_attempts,
                                   cooldown, log_path, profile, resume_key, change_key, read_order,
                                   source_read_mode, source_read_workers)
    env = build_supervisor_env(workers=workers, avif_effort=avif_effort, concurrent=concurrent,
                               face_subprocess=face_subprocess,
                               source_read_mode=source_read_mode or "parallel",
                               source_read_workers=source_read_workers)
    flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(cmd, cwd=repo, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=flags, close_fds=True)
    write_supervisor_pid(repo, proc.pid, log_path, " ".join(cmd), profile=profile)
    return {"return_value": 0, "pid": proc.pid, "log": log_path, "command": cmd}


def _taskkill(pid):
    target_pid = int(pid)
    if os.name == "nt":
        proc = subprocess.run(["taskkill", "/PID", str(target_pid), "/T", "/F"],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=60)
        return {"pid": target_pid, "returncode": proc.returncode,
                "stdout": proc.stdout, "stderr": proc.stderr}
    try:
        os.kill(target_pid, signal.SIGTERM)
        return {"pid": target_pid, "returncode": 0, "stdout": "", "stderr": ""}
    except OSError as exc:
        return {"pid": target_pid, "returncode": 1, "stdout": "", "stderr": str(exc)}


def stop_processes(pid=None, supervisor=False, repo_dir=None, profile=None):
    targets = []
    if pid:
        targets.append(int(pid))
    if supervisor:
        status = find_local_processes(repo_dir, profile=profile)
        targets.extend(p["pid"] for p in status["processes"] if p["role"] == "supervisor")
    results = [_taskkill(target) for target in sorted(set(targets))]
    return {
        "stopped": [r["pid"] for r in results if r["returncode"] == 0],
        "errors": [r for r in results if r["returncode"] != 0],
        "results": results,
    }
