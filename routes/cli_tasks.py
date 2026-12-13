# PURPOSE: Web API for submitting panel actions to the CLI command center.
# WHEN: Frontend buttons need CLI-backed start/status/cancel operations.
# MAINTAIN: Keep HTTP thin; command semantics belong to cli.py task subcommands.
# DO NOT: Run gallery task logic directly in this route.
import asyncio

from fastapi import APIRouter, Body, HTTPException

cli_tasks_router = APIRouter(prefix="/api/cli/tasks", tags=["cli-tasks"])


def _validated_caption_file_ids(value):
    """None passes through (full-library run); otherwise a non-empty unique list."""
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("file_ids must be a non-empty list")
    file_ids = []
    seen = set()
    for item in value:
        if isinstance(item, bool):
            raise ValueError("file_ids must contain positive integers")
        try:
            file_id = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError("file_ids must contain positive integers") from exc
        if file_id <= 0:
            raise ValueError("file_ids must contain positive integers")
        if file_id not in seen:
            seen.add(file_id)
            file_ids.append(file_id)
    if len(file_ids) > 5000:
        raise ValueError("at most 5000 files can be selected")
    return file_ids


def _task_argv(name, data):
    if name == "tags" and any(key in data for key in ("force", "overwrite", "scopes")):
        raise ValueError("ordinary tag resume does not accept force, overwrite, or scope controls")
    argv = ["task", name]
    if data.get("force"):
        argv.append("--force")
    if data.get("overwrite"):
        argv.append("--overwrite")
    if name == "tag-stats" and data.get("source"):
        argv.extend(["--source", str(data["source"])])
    if name == "caption":
        provider_id = data.get("llm_provider") or data.get("provider_id")
        if provider_id:
            argv.extend(["--llm-provider", str(provider_id)])
        file_ids = _validated_caption_file_ids(data.get("file_ids"))
        if file_ids is not None:
            argv.extend(["--file-ids", ",".join(str(value) for value in file_ids)])
    # Older panels used the task name instead of its CLI dimension. Keep these
    # aliases task-local; all other keys must still reach CLI scope validation.
    task_dimension = {"colors": "color", "itoi": "search"}.get(name)
    for dim, scope in (data.get("scopes") or {}).items():
        if dim == name and task_dimension is not None:
            dim = task_dimension
        argv.extend(["--scope-dim", "%s:%s" % (dim, scope)])
    return argv


@cli_tasks_router.post("/{name}/start")
async def start_cli_task(name: str, body: dict = Body(default=None)):
    data = body or {}
    if name == "tag-directory-index":
        # Full index creation/backfill is an explicit maintenance operation;
        # do not expose a production database writer through the generic web
        # task endpoint.  Use the direct CLI only after a separate approval.
        return {
            "status": "error",
            "message": "tag-directory-index must be run through the direct maintenance CLI",
        }
    if name == "caption":
        # 运行中并入（I-0537）：新选择直接进当前批的共享并发队列；
        # 不可并入（视频阶段/全库任务/已排空）时回退 FIFO 排队。
        try:
            file_ids = _validated_caption_file_ids(data.get("file_ids"))
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        if file_ids:
            from services.llm_description import get_batch_generator
            generator = get_batch_generator()
            if generator.running:
                merged, added, _reason = await asyncio.to_thread(
                    generator.append_files, file_ids
                )
                if merged:
                    return {"status": "merged", "added": added, **generator.progress}
    from services import cli_command_center
    try:
        return cli_command_center.start_task(name, _task_argv(name, data))
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@cli_tasks_router.get("/{name}/status")
async def cli_task_status(name: str, task_id: str | None = None, execution_generation: int | None = None):
    from services import cli_command_center
    if task_id:
        data = cli_command_center.get_task(name, task_id)
        if (execution_generation is not None and data.get("status") != "not_found"
                and data.get("execution_generation") != execution_generation):
            return {**data, "status": "stale_generation"}
        return data
    return cli_command_center.snapshot(key=name)


@cli_tasks_router.post("/{name}/cancel")
async def cancel_cli_task(
    name: str,
    task_id: str | None = None,
    execution_generation: int | None = None,
):
    from services import cli_command_center
    if not task_id or execution_generation is None or execution_generation < 1:
        raise HTTPException(422, "task_id and positive execution_generation are required")
    return cli_command_center.cancel_task(name, task_id, execution_generation)
