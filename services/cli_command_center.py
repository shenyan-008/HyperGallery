# PURPOSE: Execute web-submitted actions through the unified CLI command path.
# WHEN: Web panels need to start, poll, or cancel gallery tasks without bypassing cli.py.
# MAINTAIN: Keep task mappings explicit and side-effect ownership in cli.py/services.
# DO NOT: Put long-running gallery logic here; this is an execution bridge only.
import copy
import logging
import secrets
import threading
import time
from collections import deque

from services.task_control import CANCELLED_EXIT_CODE

logger = logging.getLogger(__name__)
_lock = threading.RLock()
_tasks = {}
_seq = 0
_latest_by_key = {}
_execution_generation_by_key = {}
# FIFO of queued task_ids per key.  Caption keeps each selected batch; tag-stats
# coalesces source requests so a burst of tag writes cannot lose the final refresh.
_queues = {}
_QUEUE_ENABLED_KEYS = frozenset({"caption", "tag-stats"})
_TAG_STATS_SOURCE_ORDER = ("wd", "ram", "scene", "user")
_process_epoch = secrets.token_hex(8)
_CANCEL_SAFE_BOUNDARY_TIMEOUT = 120.0
_MAX_COMPLETED_TASKS = 200
_CONVERGENCE_KEYS = frozenset({"thumbnail", "colors", "itoi", "face", "converge", "update_all", "tags"})


def _tag_stats_sources_from_argv(argv):
    """Return normalized tag-stat sources, or None for an invalid argv."""
    parts = [str(part) for part in (argv or ())]
    try:
        index = parts.index("--source")
    except ValueError:
        return _TAG_STATS_SOURCE_ORDER
    if index + 1 >= len(parts):
        return None
    values = tuple(value.strip() for value in parts[index + 1].split(",") if value.strip())
    if not values or "all" in values:
        return _TAG_STATS_SOURCE_ORDER
    if any(value not in _TAG_STATS_SOURCE_ORDER for value in values):
        return None
    return tuple(source for source in _TAG_STATS_SOURCE_ORDER if source in values)


def _merge_tag_stats_argv(existing, incoming):
    """Merge two valid tag-stats argv lists without dropping force semantics."""
    existing_sources = _tag_stats_sources_from_argv(existing)
    incoming_sources = _tag_stats_sources_from_argv(incoming)
    if existing_sources is None or incoming_sources is None:
        return None
    source_set = set(existing_sources) | set(incoming_sources)
    merged_sources = tuple(
        source for source in _TAG_STATS_SOURCE_ORDER if source in source_set
    )
    result = list(existing)
    try:
        index = result.index("--source")
    except ValueError:
        result.extend(("--source", ",".join(merged_sources)))
    else:
        if index + 1 >= len(result):
            result.append(",".join(merged_sources))
        else:
            result[index + 1] = ",".join(merged_sources)
    if "--force" in incoming and "--force" not in result:
        result.append("--force")
    return result


def _last_queued_task_locked(key):
    queue = _queues.get(key)
    if not queue:
        return None
    for task_id in reversed(queue):
        task = _tasks.get(task_id)
        if task and task.get("queued") and not task.get("cancel_requested"):
            return task_id, task
    return None


def start_task(key, argv):
    with _lock:
        running_id = _latest_by_key.get(key)
        running = _tasks.get(running_id) if running_id else None
        running_busy = bool(running and running.get("running"))
        queued_busy = bool(_queues.get(key))
        if key == "tag-stats" and (running_busy or queued_busy):
            queued_target = _last_queued_task_locked(key)
            if queued_target is not None:
                target_id, target = queued_target
                merged_argv = _merge_tag_stats_argv(target.get("argv"), argv)
                if merged_argv is not None:
                    target["argv"] = merged_argv
                    position = list(_queues[key]).index(target_id) + 1
                    return {
                        **snapshot(target_id),
                        "status": "queued",
                        "coalesced": True,
                        "position": position,
                        "queue_length": len(_queues[key]),
                    }
        if (running_busy or queued_busy) and key not in _QUEUE_ENABLED_KEYS:
            return {**snapshot(running_id), "status": "already_running"}
        if running_busy or queued_busy:
            task_id = _register_locked(key, argv)
            task = _tasks[task_id]
            task["queued"] = True
            queue = _queues.setdefault(key, deque())
            queue.append(task_id)
            position = len(queue)
        else:
            task_id, command_thread = _launch_locked(key, argv)
    if running_busy or queued_busy:
        return {
            **snapshot(task_id),
            "status": "queued",
            "position": position,
            "queue_length": position,
        }
    if not _start_command_thread(key, task_id, command_thread):
        _start_next_queued(key)
        return snapshot(task_id)
    return {**snapshot(task_id), "status": "started"}


def _prune_completed_tasks_locked():
    """Keep all active/latest tasks plus at most _MAX_COMPLETED_TASKS finished entries."""
    protected = set(_latest_by_key.values())
    completed = [
        (task.get("finished_at") or task.get("started_at") or 0.0, tid)
        for tid, task in _tasks.items()
        if tid not in protected
        and task.get("done")
        and not task.get("running")
        and not task.get("queued")
    ]
    overflow = len(completed) - _MAX_COMPLETED_TASKS
    if overflow <= 0:
        return
    completed.sort(key=lambda item: (item[0], item[1]))
    for _ts, tid in completed[:overflow]:
        _tasks.pop(tid, None)


def _safe_error_message(exc) -> str:
    if isinstance(exc, SystemExit):
        code = exc.code
        if isinstance(code, str) and code.strip():
            return code.strip().splitlines()[0][:300]
        return f"任务异常退出 (code={code})"
    text = str(exc).strip()
    if text:
        return text.splitlines()[0][:300]
    return type(exc).__name__


def _register_locked(key, argv):
    """Create a task record; caller holds _lock.  Not running yet."""
    global _seq
    _prune_completed_tasks_locked()
    _seq += 1
    task_id = "cli-%s-%d" % (_process_epoch, _seq)
    execution_generation = _execution_generation_by_key.get(key, 0) + 1
    _execution_generation_by_key[key] = execution_generation
    _tasks[task_id] = {
        "task_id": task_id,
        "key": key,
        "execution_generation": execution_generation,
        "argv": list(argv),
        "running": False,
        "queued": False,
        "cancelled": False,
        "done": False,
        "cancel_requested": False,
        "cancel_confirmed": False,
        "_cancel_time": None,
        "return_code": None,
        "error": "",
        "started_at": time.time(),
        "finished_at": None,
        "_cancel_event": threading.Event(),
    }
    return task_id


def _launch_locked(key, argv):
    """Create a record and its command thread; caller holds _lock and starts
    the returned thread after releasing the lock."""
    task_id = _register_locked(key, argv)
    task = _tasks[task_id]
    task["running"] = True
    _latest_by_key[key] = task_id
    command_thread = threading.Thread(target=_run_task, args=(task_id,), daemon=True)
    task["_thread"] = command_thread
    return task_id, command_thread


def _task_status(data):
    if data.get("queued"):
        return "queued"
    if data.get("cancelled"):
        return "cancelled"
    if data["running"]:
        return "cancelling" if data["cancel_requested"] else "running"
    return "error" if data["return_code"] else "done"


def has_running_tasks() -> bool:
    """Return True if any command-center task is currently running."""
    with _lock:
        return any(bool(task.get("running")) for task in _tasks.values())


def snapshot(task_id=None, key=None):
    with _lock:
        if task_id is None and key is not None:
            task_id = _latest_by_key.get(key)
        task = _tasks.get(task_id) if task_id else None
        if not task:
            return {"task_id": task_id, "running": False, "done": False, "status": "not_found"}
        data = _public_task(task)
        data["state"] = data["status"] = _task_status(data)
        if key is not None:
            data["queued_tasks"] = [
                {"task_id": queued_id, "key": key, "position": position,
                 "execution_generation": _tasks[queued_id]["execution_generation"]}
                for position, queued_id in enumerate(_queues.get(key, ()), start=1)
                if (_tasks.get(queued_id) or {}).get("queued")
            ]
            data["queue_length"] = len(data["queued_tasks"])
        return data


def get_task(key, task_id):
    if not task_id:
        raise ValueError("task_id is required")
    with _lock:
        task = _tasks.get(task_id)
        if not task or task.get("key") != key:
            return {"task_id": task_id, "running": False, "done": False, "status": "not_found"}
        data = _public_task(task)
    if data.get("running"):
        progress = _owner_progress(task_id)
        if progress is not None:
            data["progress"] = progress
    data["state"] = data["status"] = _task_status(data)
    return data


def cancel_task(key, task_id, execution_generation):
    """Request a stop for this exact command, never another key's executor."""
    if not task_id:
        raise ValueError("task_id is required")
    if type(execution_generation) is not int or execution_generation < 1:
        raise ValueError("a positive execution_generation is required")
    with _lock:
        task = _tasks.get(task_id)
        if not task or task.get("key") != key:
            return {"task_id": task_id, "running": False, "done": False, "status": "not_found"}
        if (task["execution_generation"] != execution_generation
                or (not task["queued"] and _latest_by_key.get(key) != task_id)):
            return {**_public_task(task), "status": "stale_generation"}
        if task["queued"]:
            queue = _queues.get(key)
            if queue and task_id in queue:
                queue.remove(task_id)
                if not queue:
                    _queues.pop(key, None)
            _mark_cancelled_locked(task)
            return get_task(key, task_id)
        if not task["running"]:
            # A late request must not rewrite the actual outcome of a finished command.
            return get_task(key, task_id)
        if not task["cancel_requested"]:
            task["cancel_requested"] = True
            task["_cancel_time"] = time.monotonic()
            task["_cancel_event"].set()

    if key in _CONVERGENCE_KEYS:
        from services import converge_run
        # The event fences launch/retries; signal only a worker already
        # launched with this exact owner. Never join from the HTTP request.
        converge_run.request_owner_cancel(task_id)
    return get_task(key, task_id)


def _mark_cancelled_locked(task):
    task["queued"] = False
    task["cancelled"] = True
    task["cancel_confirmed"] = True
    task["cancel_requested"] = True
    task["running"] = False
    task["done"] = True
    task["return_code"] = CANCELLED_EXIT_CODE
    task["finished_at"] = time.time()
    task["_cancel_event"].set()


def _start_next_queued(key):
    """Launch the next queued batch after a task finishes (called from _run_task
    finally, i.e. strictly after the domain singleton was released)."""
    while True:
        with _lock:
            # A new submission may already hold the key after the previous
            # command released it but before its queue kickoff.
            if (_tasks.get(_latest_by_key.get(key)) or {}).get("running"):
                return
            queue = _queues.get(key)
            task_id = None
            while queue:
                candidate_id = queue.popleft()
                candidate = _tasks.get(candidate_id)
                if candidate and candidate.get("queued") and not candidate.get("cancel_requested"):
                    task_id = candidate_id
                    break
                if candidate and candidate.get("queued"):
                    _mark_cancelled_locked(candidate)
            if task_id is None:
                _queues.pop(key, None)
                return
            task = _tasks[task_id]
            task["queued"] = False
            task["running"] = True
            _latest_by_key[key] = task_id
            command_thread = threading.Thread(target=_run_task, args=(task_id,), daemon=True)
            task["_thread"] = command_thread
        logger.info("[cli-command] queue kickoff %s (key=%s)", task_id, key)
        if _start_command_thread(key, task_id, command_thread):
            return


def _start_command_thread(key, task_id, command_thread):
    try:
        command_thread.start()
    except Exception as exc:
        with _lock:
            task = _tasks[task_id]
            task.update(running=False, done=True, return_code=1, error=str(exc), finished_at=time.time())
        logger.exception("cannot start task %s (key=%s)", task_id, key)
        return False
    return True


def _run_task(task_id):
    try:
        import cli
        with _lock:
            argv = list(_tasks[task_id]["argv"])
            cancel_event = _tasks[task_id]["_cancel_event"]
        if cancel_event.is_set():
            with _lock:
                _tasks[task_id]["cancelled_before_launch"] = True
                _tasks[task_id]["return_code"] = CANCELLED_EXIT_CODE
            return
        command = _format_cli_command(argv)
        logger.info("[cli-command] %s", command)
        rc = int(cli.main(argv, task_id=task_id, cancel_event=cancel_event) or 0)
        with _lock:
            _tasks[task_id]["return_code"] = rc
    except (Exception, SystemExit) as exc:
        logger.exception("[cli-command] task %s failed", task_id)
        with _lock:
            _tasks[task_id]["return_code"] = 1
            _tasks[task_id]["error"] = _safe_error_message(exc)
    finally:
        progress = _owner_progress(task_id)
        from services import converge_run
        converge_run.release_owner_state(task_id)
        with _lock:
            task_key = _tasks[task_id].get("key")
            if progress is not None:
                _tasks[task_id]["progress"] = progress
                fatal = progress.get('fatal_error') or {}
                if (_tasks[task_id]["return_code"] and fatal.get('message')
                        and not _tasks[task_id]['error']):
                    _tasks[task_id]['error'] = fatal['message']
            task = _tasks[task_id]
            task["running"] = False
            task["done"] = True
            task["cancelled"] = task["cancel_confirmed"] = task["return_code"] == CANCELLED_EXIT_CODE
            task["finished_at"] = time.time()
            _prune_completed_tasks_locked()
        try:
            _start_next_queued(task_key)
        except Exception:
            logger.exception("queue kickoff failed for key=%s", task_key)


def _format_cli_command(argv):
    return "python cli.py %s" % " ".join(str(part) for part in argv)


def _owner_progress(task_id):
    try:
        with _lock:
            task = _tasks.get(task_id) or {}
            task_key = task.get("key")
        if task_key == "video_itoi":
            if task.get("_progress_reported"):
                return copy.deepcopy(task["progress"])
            from services.video_search import get_video_index_task_state
            state = get_video_index_task_state().snapshot()
            return state if state.get("owner_task_id") == task_id else None
        if task.get("_progress_reported"):
            return copy.deepcopy(task["progress"])
        if task_key == "tag-stats":
            from services import tag_stats
            return copy.deepcopy(tag_stats.progress_snapshot())
        from services import converge_run
        state = converge_run.get_owner_state(task_id)
    except Exception:
        return None
    if not state or state.get("owner_task_id") != task_id:
        return None
    return copy.deepcopy({
        name: state[name]
        for name in (
            "done", "total", "success", "errors", "current_dimension", "status_text",
            "per_dimension", "already_done", "total_work", "total_files", "pending_total",
            "dimension_done", "dimension_pending", "fatal_error",
            "search_index_vectors", "search_source_exclusions",
            "dimension_progress", "faces_found", "items_per_sec", "eta_seconds",
            "active_lanes", "cluster_telemetry",
        )
        if name in state
    })


def report_progress(task_id, result):
    if task_id:
        with _lock:
            task = _tasks.get(task_id)
            if task and task["running"]:
                task["progress"] = copy.deepcopy(result)
                task["_progress_reported"] = True


def _public_task(task):
    data = copy.deepcopy({name: value for name, value in task.items() if not name.startswith("_")})
    if data["cancel_requested"]:
        since = task["_cancel_time"]
        data["cancel_receipt"] = {
            "stopped": data["done"],
            "timed_out": bool(not data["done"] and since is not None
                              and time.monotonic() - since >= _CANCEL_SAFE_BOUNDARY_TIMEOUT),
        }
    return data
