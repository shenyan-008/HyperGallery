# PURPOSE: Foreground and truly detached thumbnail-reconcile execution.
# WHEN: Invoked by ``cli.py task thumbnail-reconcile``.
# MAINTAIN: The child owns the final exit code and durable status; the parent only reports launch.
# DO NOT: Start/stop services, touch source media, delete databases, or hide child failures.
"""Detached runner and durable status for thumbnail metadata reconciliation."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from typing import Any

from services.profile_lease import ProfileLease, ProfileLeaseBusy

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_ARGUMENT = 2
EXIT_ALREADY_RUNNING = 3
EXIT_INTERRUPTED = 4
EXIT_FAILED = 5

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$")


def validate_run_id(value: str | None) -> str:
    if value is None or str(value).strip() == "":
        return uuid.uuid4().hex
    run_id = str(value).strip()
    if not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError("run_id must contain only letters, digits, '.', '_' or '-'")
    return run_id


def exit_code_for_status(status: str) -> int:
    return {
        "ok": EXIT_OK,
        "partial": EXIT_PARTIAL,
        "interrupted": EXIT_INTERRUPTED,
        "cancelled": EXIT_INTERRUPTED,
        "already_running": EXIT_ALREADY_RUNNING,
    }.get(str(status), EXIT_FAILED)


def _repo_dir(repo_dir: str | None = None) -> str:
    return os.path.abspath(repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _profile_log_dir(repo_dir: str, profile: str) -> str:
    return os.path.join(repo_dir, "logs", "%s_local" % ((profile or "local").strip() or "local"))


def status_paths(repo_dir: str | None, profile: str, run_id: str) -> dict[str, str]:
    directory = _profile_log_dir(_repo_dir(repo_dir), profile)
    return {
        "directory": directory,
        "log": os.path.join(directory, "%s.thumbnail-reconcile.log" % run_id),
        "heartbeat": os.path.join(directory, "%s.thumbnail-reconcile.heartbeat.jsonl" % run_id),
        "status": os.path.join(directory, "%s.thumbnail-reconcile.status.json" % run_id),
        "pid": os.path.join(directory, "%s.thumbnail-reconcile.pid.json" % run_id),
        # This profile-scoped sidecar is intentionally independent of run_id:
        # a fresh invocation can discover the last batch after a hard kill.
        "replay": os.path.join(directory, "thumbnail-reconcile.replay.json"),
    }


def _safe_json(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json(item) for item in value]
    return str(value)


class ReconcileStatus:
    """Write append-only heartbeats and atomically replace the run status."""

    def __init__(self, paths: dict[str, str], *, run_id: str, profile: str):
        self.paths = dict(paths)
        self.run_id = run_id
        self.profile = profile
        self.started_at = time.time()
        self._last_payload: dict[str, Any] = {}
        os.makedirs(self.paths["directory"], exist_ok=True)
        self.paths.setdefault(
            "replay",
            os.path.join(self.paths["directory"], "thumbnail-reconcile.replay.json"),
        )

    @staticmethod
    def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
        temporary = "%s.tmp-%s" % (path, uuid.uuid4().hex)
        try:
            with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(_safe_json(payload), handle, ensure_ascii=False, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except Exception:
            try:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            except OSError:
                pass
            raise

    def _write_atomic(self, payload: dict[str, Any]) -> None:
        self._write_json_atomic(self.paths["status"], payload)

    def write_status(self, status: str, *, exit_code: int | None = None,
                     result: dict[str, Any] | None = None,
                     error_summary: Any = None) -> dict[str, Any]:
        result = dict(result or {})
        previous = self._last_payload
        payload = {
            "run_id": self.run_id,
            "profile": self.profile,
            "pid": os.getpid(),
            "status": str(status),
            "exit_code": int(exit_code if exit_code is not None else exit_code_for_status(status)),
            "total": int(result.get("total", self._last_payload.get("total", 0)) or 0),
            "processed": int(result.get("processed", self._last_payload.get("processed", 0)) or 0),
            "success": int(result.get("success", self._last_payload.get("success", 0)) or 0),
            "dimensions": int(result.get("dimensions", self._last_payload.get("dimensions", 0)) or 0),
            "unresolved": int(result.get("unresolved", self._last_payload.get("unresolved", 0)) or 0),
            "failed": int(result.get("failed", self._last_payload.get("failed", 0)) or 0),
            "last_committed_id": int(result.get(
                "last_committed_id", self._last_payload.get("last_committed_id", 0)
            ) or 0),
            "batch_index": int(result.get("batches", self._last_payload.get("batch_index", 0)) or 0),
            "started_at": self.started_at,
            "finished_at": time.time() if status not in {"running"} else None,
            "error_summary": error_summary if error_summary is not None else result.get(
                "error_summary", previous.get("error_summary", [])
            ),
            "batch_first_id": result.get("batch_first_id", previous.get("batch_first_id")),
            "batch_last_id": result.get("batch_last_id", previous.get("batch_last_id")),
            "batch_ids": result.get("batch_ids", previous.get("batch_ids", [])),
            "batch_committed": bool(result.get(
                "batch_committed", previous.get("batch_committed", True)
            )),
            "batch_phase": result.get("batch_phase", previous.get("batch_phase", "")),
        }
        self._last_payload = payload
        self._write_atomic(payload)
        return payload

    def heartbeat(self, event: dict[str, Any]) -> None:
        payload = {
            "run_id": self.run_id,
            "profile": self.profile,
            "recorded_at": time.time(),
            **dict(event or {}),
        }
        with open(self.paths["heartbeat"], "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(_safe_json(payload), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def write_replay_receipt(self, event: dict[str, Any]) -> dict[str, Any]:
        """Durably publish the exact current batch before any BLOB work."""

        ids = []
        for value in event.get("batch_ids") or []:
            try:
                file_id = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("batch_ids must contain integers") from exc
            if file_id > 0 and file_id not in ids:
                ids.append(file_id)
        if not ids or len(ids) > 10000:
            raise ValueError("replay batch must contain between 1 and 10000 IDs")
        payload = {
            "version": 1,
            "run_id": self.run_id,
            "profile": self.profile,
            "status": "uncommitted",
            "batch_committed": False,
            "batch_index": int(event.get("batch_index", 0) or 0),
            "batch_first_id": int(event.get("batch_first_id") or min(ids)),
            "batch_last_id": int(event.get("batch_last_id") or max(ids)),
            "batch_ids": ids,
            "last_committed_id": int(event.get("last_committed_id", 0) or 0),
            "recorded_at": time.time(),
        }
        self._write_json_atomic(self.paths["replay"], payload)
        return payload

    def clear_replay_receipt(self, event: dict[str, Any] | None = None) -> dict[str, Any]:
        """Mark the sidecar closed without deleting the file."""

        event = dict(event or {})
        payload = {
            "version": 1,
            "run_id": self.run_id,
            "profile": self.profile,
            "status": "committed",
            "batch_committed": True,
            "batch_index": int(event.get("batch_index", 0) or 0),
            "batch_first_id": event.get("batch_first_id"),
            "batch_last_id": event.get("batch_last_id"),
            "batch_ids": [],
            "last_committed_id": int(event.get("last_committed_id", 0) or 0),
            "recorded_at": time.time(),
        }
        self._write_json_atomic(self.paths["replay"], payload)
        return payload

    def load_replay_receipt(self) -> dict[str, Any] | None:
        """Load a valid uncommitted sidecar; reject malformed state closed-loop."""

        path = self.paths["replay"]
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise ValueError("cannot read thumbnail replay receipt") from exc
        if not isinstance(payload, dict):
            raise ValueError("thumbnail replay receipt is not an object")
        if payload.get("status") != "uncommitted" or payload.get("batch_committed") is not False:
            return None
        if payload.get("profile") not in (None, self.profile):
            raise ValueError("thumbnail replay receipt profile mismatch")
        ids = []
        for value in payload.get("batch_ids") or []:
            try:
                file_id = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("thumbnail replay receipt has invalid file_id") from exc
            if file_id <= 0 or file_id in ids:
                continue
            ids.append(file_id)
        if not ids or len(ids) > 10000:
            raise ValueError("thumbnail replay receipt has an invalid batch size")
        payload["batch_ids"] = ids
        payload["last_committed_id"] = int(payload.get("last_committed_id", 0) or 0)
        return payload


def _apply_profile(profile: str | None) -> str:
    if profile:
        os.environ["AISMART_PROFILE"] = profile
    return profile or os.environ.get("AISMART_PROFILE") or "local"


def _thumbnail_lease(database_dir: str, operation: str):
    return ProfileLease(
        database_dir, operation,
        lock_name=".thumbnail_reconcile.lock",
        label="thumbnail reconcile",
    )


def run_thumbnail_reconcile(*, profile: str | None = None, run_id: str | None = None,
                            repo_dir: str | None = None, start_id: int = 0,
                            should_cancel=None) -> dict[str, Any]:
    """Run one foreground reconciliation, replaying any unfinished batch first."""

    selected_profile = _apply_profile(profile)
    run_id = validate_run_id(run_id)
    if int(start_id or 0) < 0:
        raise ValueError("start_id must be non-negative")
    import config

    lease = _thumbnail_lease(config.DATABASE_DIR, "thumbnail-reconcile:%s" % run_id)
    try:
        lease.acquire()
    except ProfileLeaseBusy:
        return {
            "status": "already_running", "exit_code": EXIT_ALREADY_RUNNING,
            "run_id": run_id, "profile": selected_profile,
        }

    paths = status_paths(repo_dir, selected_profile, run_id)
    receipt = ReconcileStatus(paths, run_id=run_id, profile=selected_profile)
    try:
        receipt._write_json_atomic(paths["pid"], {
            "run_id": run_id, "profile": selected_profile, "pid": os.getpid(),
            "recorded_at": time.time(),
        })
    except Exception:
        lease.release()
        raise
    cancel_event = should_cancel
    if cancel_event is None:
        import threading

        cancel_event = threading.Event()

    previous_handlers = {}
    for signum in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if signum is None:
            continue
        try:
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda _signum, _frame: cancel_event.set())
        except (ValueError, OSError):
            pass

    final_result: dict[str, Any] = {}
    final_status = "failed"
    final_code = EXIT_FAILED
    try:
        replay = receipt.load_replay_receipt()
        initial_result = {"total": 0}
        if replay:
            initial_result.update({
                "batch_first_id": replay.get("batch_first_id"),
                "batch_last_id": replay.get("batch_last_id"),
                "batch_ids": replay.get("batch_ids", []),
                "batch_committed": False,
                "batch_phase": "replay_pending",
                "last_committed_id": replay.get("last_committed_id", 0),
            })
        receipt.write_status("running", exit_code=0, result=initial_result)

        def _cancelled():
            return bool(cancel_event.is_set()) if hasattr(cancel_event, "is_set") else bool(cancel_event())

        def _status_result(event):
            return {
                "total": event.get("total", event.get("processed_total", 0)),
                "processed": event.get("processed_total", 0),
                "success": event.get("success_total", 0),
                "dimensions": event.get("dimensions_total", 0),
                "failed": event.get("failed_total", 0),
                "unresolved": event.get("unresolved_total", 0),
                "last_committed_id": event.get("last_committed_id", 0),
                "batches": event.get("batch_index", 0),
                "batch_first_id": event.get("batch_first_id"),
                "batch_last_id": event.get("batch_last_id"),
                "batch_ids": event.get("batch_ids", []),
                "batch_committed": bool(event.get("committed", False)),
                "batch_phase": event.get("phase", ""),
            }

        def _batch_started(event):
            # The replay sidecar is written first.  If the process dies after
            # this point, the next invocation can recover the exact IDs.
            receipt.write_replay_receipt(event)
            receipt.write_status("running", exit_code=0, result=_status_result(event))
            receipt.heartbeat(event)

        def _heartbeat(event):
            receipt.heartbeat(event)
            receipt.write_status(
                "running", exit_code=0,
                result=_status_result(event),
            )
            if event.get("committed"):
                # Clear only after the committed heartbeat/status are durable;
                # a crash before this point intentionally causes a safe replay.
                receipt.clear_replay_receipt(event)

        from services.thumbnail import reconcile_thumbnail_metadata

        final_result = reconcile_thumbnail_metadata(
            should_cancel=_cancelled,
            batch_callback=_heartbeat,
            batch_started_callback=_batch_started,
            start_id=int(start_id or 0),
            replay_ids=(replay or {}).get("batch_ids") if replay else None,
            replay_last_id=(replay or {}).get("last_committed_id") if replay else None,
        )
        final_status = str(final_result.get("status") or "failed")
        final_code = exit_code_for_status(final_status)
        return_payload = dict(final_result)
        return_payload.update({
            "run_id": run_id, "profile": selected_profile,
            "exit_code": final_code, "paths": paths,
        })
        return return_payload
    except KeyboardInterrupt:
        final_status = "interrupted"
        final_code = EXIT_INTERRUPTED
        final_result = {"status": final_status, "cancelled": True}
        return {**final_result, "run_id": run_id, "profile": selected_profile,
                "exit_code": final_code, "paths": paths}
    except Exception as exc:
        final_status = "failed"
        final_code = EXIT_FAILED
        final_result = {
            "status": final_status,
            "error_summary": [{"stage": "runner", "error": str(exc)}],
        }
        return {**final_result, "run_id": run_id, "profile": selected_profile,
                "exit_code": final_code, "paths": paths}
    finally:
        try:
            receipt.write_status(
                final_status, exit_code=final_code,
                result=final_result,
                error_summary=final_result.get("error_summary") if final_result else None,
            )
        finally:
            for signum, handler in previous_handlers.items():
                try:
                    signal.signal(signum, handler)
                except (ValueError, OSError):
                    pass
            lease.release()


def build_detached_command(*, python_executable: str, profile: str, run_id: str,
                           start_id: int = 0) -> list[str]:
    command = [python_executable, "-m", "services.thumbnail_reconcile_runner",
               "--profile", profile, "--run-id", run_id]
    if int(start_id or 0):
        command += ["--start-id", str(int(start_id))]
    return command


def _build_windows_start_command(command: list[str], *, log_path: str | None = None) -> str:
    """Launch the worker through ``cmd start`` so it escapes the host job.

    The desktop host reaps direct ``Popen`` descendants when the invoking
    command ends, even when the child requests ``CREATE_BREAKAWAY_FROM_JOB``.
    ``start`` creates a separate Windows process tree; the worker then owns
    its normal PID/status receipt and can outlive the launcher shell.
    """
    comspec = os.environ.get("COMSPEC") or os.environ.get("ComSpec") or "cmd.exe"
    # ``cmd.exe /c`` must be passed as one complete command-line string.  If
    # the command is passed as a normal argv element, Python escapes the quotes
    # in ``start ""`` and CMD treats them as literal characters.
    comspec_text = subprocess.list2cmdline([comspec])
    child_command = subprocess.list2cmdline(list(command))
    if not log_path:
        return f'{comspec_text} /d /c start "" /b {child_command}'

    # A detached outer CMD does not reliably pass its redirected stdio to a
    # ``start`` child.  Give the child its own CMD so that this inner shell
    # opens the log handle itself; the doubled quotes are the standard CMD
    # ``/c ""program" args"`` form.
    quoted_log = '"%s"' % str(log_path).replace('"', '""')
    inner_command = f'{child_command} >> {quoted_log} 2>&1'
    inner_command_quoted = '"%s"' % inner_command
    return (
        f'{comspec_text} /d /c start "" /b {comspec_text} /d /c '
        f'{inner_command_quoted}'
    )


def launch_detached_thumbnail_reconcile(*, repo_dir: str | None = None,
                                        python_executable: str | None = None,
                                        profile: str | None = None,
                                        run_id: str | None = None,
                                        start_id: int = 0) -> dict[str, Any]:
    """Create a child that survives the parent shell and return launch receipt."""

    selected_profile = _apply_profile(profile)
    run_id = validate_run_id(run_id)
    if int(start_id or 0) < 0:
        raise ValueError("start_id must be non-negative")
    repo = _repo_dir(repo_dir)
    import config

    # Probe the profile lease before spawning.  The child acquires it again,
    # closing the small race window and making duplicate launch deterministic.
    lease = _thumbnail_lease(config.DATABASE_DIR, "thumbnail-reconcile-probe:%s" % run_id)
    try:
        lease.acquire()
    except ProfileLeaseBusy:
        return {
            "return_value": EXIT_ALREADY_RUNNING, "status": "already_running",
            "run_id": run_id, "profile": selected_profile,
            "paths": status_paths(repo, selected_profile, run_id),
        }
    else:
        lease.release()

    paths = status_paths(repo, selected_profile, run_id)
    os.makedirs(paths["directory"], exist_ok=True)
    command = build_detached_command(
        python_executable=python_executable or sys.executable,
        profile=selected_profile, run_id=run_id, start_id=start_id,
    )
    env = dict(os.environ)
    env["AISMART_PROFILE"] = selected_profile
    # The project runbook requires a clean import path; do not inherit a
    # surrounding Hermes/virtualenv PYTHONPATH into the detached child.
    env["PYTHONPATH"] = ""
    launch_command = command
    flags = 0
    popen_kwargs: dict[str, Any] = {
        "cwd": repo,
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stderr": subprocess.STDOUT,
        "creationflags": 0,
        "close_fds": True,
    }
    if os.name == "nt":
        launch_command = _build_windows_start_command(command, log_path=paths["log"])
        flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB
        popen_kwargs["creationflags"] = flags
    else:
        popen_kwargs["start_new_session"] = True

    if os.name == "nt":
        # ``start`` opens the redirected log in the child CMD.  Keeping a
        # parent handle open here prevents CMD's ``>>`` from acquiring the
        # file on Windows (and can stop the worker before it writes status).
        popen_kwargs["stdout"] = subprocess.DEVNULL
        process = subprocess.Popen(launch_command, **popen_kwargs)
    else:
        with open(paths["log"], "a", encoding="utf-8", buffering=1) as log_handle:
            popen_kwargs["stdout"] = log_handle
            process = subprocess.Popen(launch_command, **popen_kwargs)

    ReconcileStatus._write_json_atomic(paths["pid"], {
        "run_id": run_id, "profile": selected_profile, "pid": int(process.pid),
        "recorded_at": time.time(), "command": command,
    })

    return {
        "return_value": 0,
        "status": "launched",
        "pid": int(process.pid),
        "run_id": run_id,
        "profile": selected_profile,
        "command": command,
        "launcher_command": launch_command,
        "flags": flags,
        "paths": paths,
    }


def _parse_args(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Detached thumbnail metadata reconciliation runner")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--start-id", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        result = run_thumbnail_reconcile(
            profile=args.profile, run_id=args.run_id, start_id=args.start_id,
        )
    except ValueError as exc:
        print("[thumbnail-reconcile] 参数错误: %s" % exc, flush=True)
        return EXIT_ARGUMENT
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return int(result.get("exit_code", EXIT_FAILED))


if __name__ == "__main__":
    sys.exit(main())
