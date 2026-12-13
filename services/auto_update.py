# PURPOSE: Configurable scheduled auto-update runner allowing per-step selection (e.g. scan + integrity + thumbnail only).
# WHEN: Running the web server (started/stopped via app.py lifespan) or configuring /api/update/auto-config.
# MAINTAIN: Keep opt-in (enabled=False by default), single-flight with cli_command_center, and zero-IO skip when scan finds no changes.
# DO NOT: Collide with manual tasks or run unrequested heavy GPU steps.
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import config

logger = logging.getLogger(__name__)

# Canonical dependency order for auto-update steps
ALLOWED_STEPS: tuple[str, ...] = (
    "scan",
    "integrity",
    "thumbnail",
    "colors",
    "tags",
    "scene",
    "face",
    "itoi",
    "video_itoi",
    "description",
)

DEFAULT_STEPS: list[str] = ["scan", "integrity", "thumbnail"]

_TIME_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


def default_config() -> dict[str, Any]:
    return {
        "enabled": False,
        "mode": "interval",  # "interval" | "daily"
        "interval_minutes": 60,
        "daily_time": "03:00",
        "steps": list(DEFAULT_STEPS),
        "skip_if_no_changes": True,
    }


def config_path() -> Path:
    db_dir = Path(getattr(config, "DATABASE_DIR", "database"))
    prof = str(getattr(config, "DATABASE_PROFILE", "") or "").strip()
    name = f"{prof}_auto_update.json" if prof else "auto_update.json"
    return db_dir / name


def normalize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    base = default_config()
    if not isinstance(raw, dict):
        return base

    enabled = bool(raw.get("enabled", base["enabled"]))
    mode = str(raw.get("mode", base["mode"]) or "interval").strip().lower()
    if mode not in ("interval", "daily"):
        raise ValueError(f"invalid auto-update mode: {mode!r}")

    try:
        interval_minutes = int(raw.get("interval_minutes", base["interval_minutes"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("interval_minutes must be an integer") from exc
    if interval_minutes < 5 or interval_minutes > 10080:
        raise ValueError("interval_minutes must be between 5 and 10080")

    daily_time = str(raw.get("daily_time", base["daily_time"]) or "03:00").strip()
    m = _TIME_RE.match(daily_time)
    if not m:
        raise ValueError("daily_time must be HH:MM (24-hour format)")
    daily_time = f"{int(m.group(1)):02d}:{int(m.group(2)):02d}"

    raw_steps = raw.get("steps", base["steps"])
    if not isinstance(raw_steps, list):
        raise ValueError("steps must be a list")
    selected_set = set()
    for item in raw_steps:
        key = str(item or "").strip()
        if key not in ALLOWED_STEPS:
            raise ValueError(f"unsupported auto-update step: {key!r}")
        selected_set.add(key)
    # Preserve canonical dependency order
    steps = [s for s in ALLOWED_STEPS if s in selected_set]

    skip_if_no_changes = bool(raw.get("skip_if_no_changes", base["skip_if_no_changes"]))

    return {
        "enabled": enabled,
        "mode": mode,
        "interval_minutes": interval_minutes,
        "daily_time": daily_time,
        "steps": steps,
        "skip_if_no_changes": skip_if_no_changes,
    }


def load_config() -> dict[str, Any]:
    path = config_path()
    if not path.is_file():
        return default_config()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return normalize_config(raw)
    except Exception as exc:
        logger.warning("[auto-update] failed to read %s, using defaults: %s", path, exc)
        return default_config()


def save_config(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = normalize_config(raw)
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return cfg


def compute_next_run_timestamp(cfg: dict[str, Any], *, now_ts: float | None = None) -> float | None:
    if not cfg.get("enabled") or not cfg.get("steps"):
        return None
    now = time.time() if now_ts is None else float(now_ts)
    if cfg.get("mode") == "daily":
        dt_now = datetime.fromtimestamp(now)
        hh, mm = (int(x) for x in str(cfg.get("daily_time", "03:00")).split(":", 1))
        target = dt_now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if target <= dt_now:
            target += timedelta(days=1)
        return target.timestamp()
    interval_sec = max(5, int(cfg.get("interval_minutes", 60))) * 60
    return now + interval_sec


def _scan_found_changes(task_result: Any) -> bool | None:
    """Return True if scan added/modified files, False if 0 changes, None if unknown."""
    if not isinstance(task_result, dict):
        return None
    nested = task_result.get("progress")
    if not isinstance(nested, dict):
        nested = task_result.get("result")
    data = nested if isinstance(nested, dict) else task_result
    keys = ("new", "changed", "new_count", "changed_count", "added", "modified", "new_files", "updated")
    found_any_key = False
    total = 0
    for k in keys:
        if k in data and data[k] is not None:
            found_any_key = True
            try:
                total += int(data[k])
            except (TypeError, ValueError):
                pass
    if not found_any_key:
        return None
    return total > 0


class AutoUpdateScheduler:
    """Opt-in background scheduler for user-selected update steps."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._config: dict[str, Any] = load_config()
        self._next_run_at: float | None = compute_next_run_timestamp(self._config)
        self._status: dict[str, Any] = {
            "running": False,
            "current_step": None,
            "last_run_at": None,
            "last_finished_at": None,
            "last_status": "idle",
            "last_summary": "",
            "last_error": None,
            "completed_steps": [],
        }

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._config = load_config()
            self._next_run_at = compute_next_run_timestamp(self._config)
            self._stop.clear()
            self._wake.clear()
            self._thread = threading.Thread(
                target=self._loop, name="auto-update-scheduler", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            cfg = dict(self._config)
            st = dict(self._status)
            next_ts = self._next_run_at
        st["next_run_at"] = (
            datetime.fromtimestamp(next_ts).strftime("%Y-%m-%d %H:%M:%S")
            if next_ts is not None
            else None
        )
        return {
            "config": cfg,
            "status": st,
            "allowed_steps": list(ALLOWED_STEPS),
        }

    def update_config(self, raw: dict[str, Any]) -> dict[str, Any]:
        cfg = save_config(raw)
        with self._lock:
            self._config = cfg
            self._next_run_at = compute_next_run_timestamp(cfg)
        self._wake.set()
        return self.get_state()

    def trigger_now(self) -> dict[str, Any]:
        with self._lock:
            if self._status["running"]:
                return {"trigger": "already_running", "message": "自动更新已在运行中", **self.get_state()}
            cfg = dict(self._config)
        if not cfg.get("steps"):
            return {"trigger": "error", "message": "请至少勾选一个自动更新步骤", **self.get_state()}
        t = threading.Thread(
            target=self._run_once,
            args=(cfg, True),
            name="auto-update-manual-trigger",
            daemon=True,
        )
        t.start()
        return {"trigger": "started", **self.get_state()}

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                cfg = dict(self._config)
                next_ts = self._next_run_at
            if not cfg.get("enabled") or not cfg.get("steps") or next_ts is None:
                self._wake.wait(timeout=30.0)
                self._wake.clear()
                continue
            delay = next_ts - time.time()
            if delay > 0:
                self._wake.wait(timeout=min(delay, 30.0))
                self._wake.clear()
                continue
            self._run_once(cfg, False)
            with self._lock:
                self._next_run_at = compute_next_run_timestamp(self._config)

    def _run_once(self, cfg: dict[str, Any], manual_trigger: bool) -> None:
        from services import cli_command_center

        steps = list(cfg.get("steps") or [])
        if not steps:
            return
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Never collide with an active manual task in cli_command_center
        if cli_command_center.has_running_tasks():
            with self._lock:
                self._status.update(
                    last_run_at=now_iso,
                    last_finished_at=now_iso,
                    last_status="skipped_busy",
                    last_summary="已有手动任务运行中，本轮自动更新已自动让路跳过",
                    last_error=None,
                )
            logger.info("[auto-update] skipped: another task is currently running")
            return

        with self._lock:
            if self._status["running"]:
                return
            self._status.update(
                running=True,
                current_step=None,
                last_run_at=now_iso,
                last_error=None,
                completed_steps=[],
                last_summary="正在执行自动更新...",
            )

        completed: list[str] = []
        final_status = "ok"
        final_error = None
        summary_parts: list[str] = []

        try:
            for step in steps:
                if self._stop.is_set():
                    final_status = "cancelled"
                    break
                with self._lock:
                    self._status["current_step"] = step

                receipt = cli_command_center.start_task(step, ["task", step])
                if not isinstance(receipt, dict) or receipt.get("status") == "error":
                    final_status = "error"
                    final_error = str((receipt or {}).get("message") or f"{step} 启动失败")
                    break
                task_id = receipt.get("task_id")
                if not task_id:
                    final_status = "error"
                    final_error = f"{step} 未返回 task_id"
                    break

                # Poll task until finished or scheduler stops
                task_state = None
                while not self._stop.is_set():
                    task_state = cli_command_center.get_task(step, task_id)
                    if not isinstance(task_state, dict) or not task_state.get("running"):
                        break
                    self._stop.wait(timeout=1.0)

                if self._stop.is_set():
                    final_status = "cancelled"
                    break

                st = str((task_state or {}).get("status") or "")
                if st in ("error", "failed", "cancelled"):
                    final_status = "error" if st != "cancelled" else "cancelled"
                    final_error = str((task_state or {}).get("error") or (task_state or {}).get("message") or st)
                    break

                completed.append(step)
                summary_parts.append(step)

                # Zero-IO optimization: if scan found 0 added/modified files, skip downstream steps
                if step == "scan" and cfg.get("skip_if_no_changes", True) and len(steps) > 1:
                    has_changes = _scan_found_changes(task_state)
                    if has_changes is False:
                        final_status = "skipped_no_changes"
                        summary_parts = ["scan（无新增/变更，已跳过后续步骤）"]
                        logger.info("[auto-update] scan found 0 changes; skipping remaining steps")
                        break
        except Exception as exc:
            final_status = "error"
            final_error = str(exc)
            logger.exception("[auto-update] unexpected error: %s", exc)
        finally:
            done_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if final_status == "ok":
                summary = f"已完成：{' → '.join(summary_parts)}"
            elif final_status == "skipped_no_changes":
                summary = summary_parts[0]
            elif final_status == "cancelled":
                summary = "自动更新已取消"
            else:
                summary = f"失败 ({final_error})"
            if completed and final_status == "ok":
                try:
                    from routes.gallery import invalidate_stats_cache
                    invalidate_stats_cache()
                except Exception:
                    pass
                try:
                    from routes.file_tree import invalidate_tree_cache
                    invalidate_tree_cache()
                except Exception:
                    pass
            with self._lock:
                self._status.update(
                    running=False,
                    current_step=None,
                    last_finished_at=done_iso,
                    last_status=final_status,
                    last_summary=summary,
                    last_error=final_error,
                    completed_steps=list(completed),
                )
            logger.info(
                "[auto-update] finished (%s): status=%s summary=%s",
                "manual" if manual_trigger else "scheduled",
                final_status,
                summary,
            )


_scheduler_instance: AutoUpdateScheduler | None = None
_scheduler_lock = threading.Lock()


def get_auto_update_scheduler() -> AutoUpdateScheduler:
    global _scheduler_instance
    if _scheduler_instance is None:
        with _scheduler_lock:
            if _scheduler_instance is None:
                _scheduler_instance = AutoUpdateScheduler()
    return _scheduler_instance
