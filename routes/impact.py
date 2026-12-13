# PURPOSE: HTTP for phase-1b "check impact" — GET current/stale/missing per dimension, POST backfill.
# WHEN: read/extend when adding dimensions or the convergence UI.
# MAINTAIN: thin wrappers over services/impact.py; keep responses small (counts only).
# DO NOT: do heavy per-file work here.
"""一键查询冲突 (impact / convergence) routes."""
import asyncio
import logging
from fastapi import APIRouter, Body

logger = logging.getLogger(__name__)

impact_router = APIRouter(prefix="/api", tags=["impact"])


@impact_router.get("/impact")
async def get_impact():
    """Per-dimension current/stale/missing vs the current settings (indexed counts)."""
    from services.impact import compute_impact
    try:
        data = await asyncio.to_thread(compute_impact)
        return {"status": "ok", "dimensions": data}
    except Exception as e:
        logger.error("impact 查询失败: %s", e)
        return {"status": "error", "message": str(e)}


@impact_router.post("/impact/backfill")
async def post_backfill():
    """One-time: stamp existing artifacts with the current signature (adopt current as baseline)."""
    from services.impact import backfill_signatures
    try:
        stamped = await asyncio.to_thread(backfill_signatures)
        return {"status": "ok", "stamped": stamped}
    except Exception as e:
        logger.error("impact backfill 失败: %s", e)
        return {"status": "error", "message": str(e)}


# ──────── 1d 收敛执行（选范围 → 开始 → 轮询 → 取消） ────────

@impact_router.post("/converge/start")
async def converge_start(payload: dict = Body(default=None)):
    """Start a selective convergence run. Body = {"scopes": {dimension: scope}} where
    scope ∈ stale|stale_missing|all. Only the chosen dimensions are (re)generated; the run
    records new signatures so a follow-up /impact shows the conflict cleared."""
    from services import converge_run
    scopes = (payload or {}).get("scopes") or {}
    scopes = {d: s for d, s in scopes.items() if d in converge_run.DIMENSIONS
              and s in ("stale", "stale_missing", "all")}
    if not scopes:
        return {"status": "error", "message": "no valid dimension/scope selected"}
    from routes.cli_tasks import start_cli_task
    return await start_cli_task('converge', {'scopes': scopes})


@impact_router.get("/converge/status")
async def converge_status():
    """Poll the convergence run progress."""
    from services import converge_run
    return {"status": "ok", **converge_run.get_state()}


@impact_router.post("/converge/cancel")
async def converge_cancel(task_id: str | None = None, execution_generation: int | None = None):
    from routes.cli_tasks import cancel_cli_task
    return await cancel_cli_task('converge', task_id, execution_generation)
