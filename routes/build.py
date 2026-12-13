# PURPOSE: Build/rebuild API routes backed by the shared Gallery build orchestrator.
# WHEN: Web clients need the same safe plan/start surface as cli.py build/rebuild.
# MAINTAIN: Keep destructive rebuild gates at least as strict as CLI gates.
# DO NOT: Read source images, scan production folders, or reset databases without confirmations.
import time

from fastapi import APIRouter, Body

build_router = APIRouter(prefix="/api", tags=["build"])


def _profile_paths():
    import config
    return {
        "profile": config.CURRENT_PROFILE,
        "source_dir": config.SOURCE_DIR,
        "database_dir": config.DATABASE_DIR,
    }


def _payload(body):
    return body or {}


def _csv_dimensions(value):
    if isinstance(value, (list, tuple)):
        raw_items = value
    else:
        raw_items = str(value or "").split(",")
    dims = []
    for item in raw_items:
        dim = str(item).strip()
        if dim:
            dims.append(dim)
    return dims


def _dimensions(data):
    if data.get("only"):
        return _csv_dimensions(data.get("only"))
    if data.get("dimensions"):
        return _csv_dimensions(data.get("dimensions"))
    stage = data.get("stage", "all")
    if stage == "original-fanout":
        return ["thumbnail", "face", "search"]
    if stage == "tags":
        return ["tags_wd", "tags_ram"]
    if stage not in ("all", None):
        raise ValueError("unknown stage: %s" % stage)
    return None


def _read_controls(data):
    read_order = data.get("read_order", "path")
    source_read_mode = data.get("source_read_mode", "parallel")
    schedule = data.get("schedule")
    if schedule == "hdd-readonce":
        read_order = "leaf-folder"
        source_read_mode = "read-once-fanout"
    elif schedule == "serial":
        source_read_mode = "leaf-serial"
    elif schedule == "parallel":
        source_read_mode = "parallel"
    elif schedule not in (None, ""):
        raise ValueError("unknown schedule: %s" % schedule)
    return read_order, source_read_mode


def _plan_kwargs(data, command):
    paths = _profile_paths()
    read_order, source_read_mode = _read_controls(data)
    return {
        "profile": paths["profile"],
        "source_dir": paths["source_dir"],
        "database_dir": paths["database_dir"],
        "command": command,
        "scan": bool(data.get("scan", False)),
        "process": bool(data.get("process", False)),
        "monitor": bool(data.get("monitor", False)),
        "scope": data.get("scope", "stale_missing" if command == "build" else "all"),
        "dimensions": _dimensions(data),
        "read_order": read_order,
        "source_read_mode": source_read_mode,
    }


def _confirmations_are_three_yes(data):
    return list(data.get("confirmations") or []) == ["yes", "yes", "yes"]


async def _run_scan_phase():
    from routes.update import trigger_scan
    return await trigger_scan()


def _launch_process_phase(plan):
    from services import converge_run
    scopes = {dim: plan["scope"] for dim in plan["dimensions"]}
    return converge_run.start(
        scopes,
        read_order=plan["read_order"],
        source_read_mode=plan["source_read_mode"],
    )


async def _run_requested_phases(plan):
    results = {}
    if "scan" in plan["phases"]:
        results["scan"] = await _run_scan_phase()
    if "process" in plan["phases"]:
        results["process"] = {"launched": _launch_process_phase(plan)}
    if "monitor" in plan["phases"]:
        from services import job_monitor
        results["monitor"] = job_monitor.sample(no_db=False, profile=plan["profile"])
    return results


@build_router.post("/build/plan")
async def build_plan(body: dict = Body(default=None)):
    from services import build_orchestrator
    data = _payload(body)
    try:
        plan = build_orchestrator.plan_build(**_plan_kwargs(data, "build"))
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    return {"status": "ok", "plan": plan}


@build_router.post("/build/start")
async def build_start(body: dict = Body(default=None)):
    from services import build_orchestrator
    data = _payload(body)
    try:
        plan = build_orchestrator.plan_build(**_plan_kwargs(data, "build"))
        results = await _run_requested_phases(plan)
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    return {"status": "ok", "plan": plan, "results": results}


@build_router.post("/rebuild/plan")
async def rebuild_plan(body: dict = Body(default=None)):
    from services import build_orchestrator
    data = _payload(body)
    try:
        plan = build_orchestrator.plan_rebuild(
            reset_db=bool(data.get("reset_db", False)),
            backup_db=bool(data.get("backup_db", False)),
            **_plan_kwargs(data, "rebuild"),
        )
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    return {"status": "ok", "plan": plan}


@build_router.post("/rebuild/start")
async def rebuild_start(body: dict = Body(default=None)):
    from services import build_orchestrator, rebuild_safety
    data = _payload(body)
    try:
        plan = build_orchestrator.plan_rebuild(
            reset_db=bool(data.get("reset_db", False)),
            backup_db=bool(data.get("backup_db", False)),
            **_plan_kwargs(data, "rebuild"),
        )
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    if plan["destructive"] and not _confirmations_are_three_yes(data):
        return {"status": "error", "message": "destructive rebuild requires three exact yes confirmations"}
    backup = None
    if plan["destructive"]:
        backup = rebuild_safety.archive_database_for_rebuild(
            database_dir=plan["database_dir"],
            run_id=time.strftime("%Y%m%d_%H%M%S"),
        )
    try:
        results = await _run_requested_phases(plan)
    except Exception as exc:
        return {"status": "error", "message": str(exc), "plan": plan, "backup": backup}
    return {"status": "ok", "plan": plan, "backup": backup, "results": results}
