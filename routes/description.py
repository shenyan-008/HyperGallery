"""文件描述路由（异步 + LLM 生成 + 批量任务）

路由顺序说明：
  固定路径（batch-generate/*）必须在动态路径（{file_id}/*）之前声明，
  否则 FastAPI 会把 "batch-generate" 当作 file_id 捕获导致 422 错误。
"""
import os
import time
import asyncio
import logging
import threading
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlalchemy import select

from models.database import get_db, File, get_desc_db, FileDescription

logger = logging.getLogger(__name__)

description_router = APIRouter(prefix="/api", tags=["description"])

# 单文件 LLM 生成进行中注册表：查看器关闭再打开时可恢复"正在生成"状态，
# 也防止对同一文件并发重复生成。生成线程由 asyncio.to_thread 托管，
# 即使客户端断开连接也会继续执行并落库。
_INFLIGHT_GENERATIONS: dict[int, float] = {}
_INFLIGHT_LOCK = threading.Lock()


def _is_generating(file_id: int) -> bool:
    with _INFLIGHT_LOCK:
        return file_id in _INFLIGHT_GENERATIONS


def _mark_generating(file_id: int) -> bool:
    """Register a generation; returns False when one is already running."""
    with _INFLIGHT_LOCK:
        if file_id in _INFLIGHT_GENERATIONS:
            return False
        _INFLIGHT_GENERATIONS[file_id] = time.time()
        return True


def _unmark_generating(file_id: int) -> None:
    with _INFLIGHT_LOCK:
        _INFLIGHT_GENERATIONS.pop(file_id, None)


class BatchGenerateRequest(BaseModel):
    overwrite: bool = False
    provider_id: str | None = None
    file_ids: list[int] | None = None


@description_router.post("/description/batch-generate")
async def start_batch_generate(req: BatchGenerateRequest):
    """Compatibility entry; return the actual task and generation."""
    from routes.cli_tasks import start_cli_task
    return await start_cli_task('caption', req.model_dump(exclude_none=True))


@description_router.get("/description/batch-generate/status")
async def get_batch_status():
    from services.llm_description import get_batch_generator
    return get_batch_generator().progress


@description_router.post("/description/batch-generate/cancel")
async def cancel_batch_generate(task_id: str | None = None, execution_generation: int | None = None):
    from routes.cli_tasks import cancel_cli_task
    return await cancel_cli_task('caption', task_id, execution_generation)


@description_router.get("/description/{file_id}")
async def get_description(file_id: int):
    """获取文件描述"""
    from services.guest_access import (
        assert_guest_can_access_file_id_sync,
        get_current_guest_policy,
    )

    policy = get_current_guest_policy()
    if policy is not None:
        if not policy.can_capability("allow_description"):
            raise HTTPException(status_code=403, detail="管理员未开放查看 AI 描述权限")
        await asyncio.to_thread(assert_guest_can_access_file_id_sync, policy, file_id)

    async with get_desc_db() as session:
        desc = (await session.execute(
            select(FileDescription).where(FileDescription.file_id == file_id)
        )).scalar_one_or_none()
        return {
            'file_id': file_id,
            'description_content': desc.content if desc else '',
            'description_file': '' if policy is not None else (desc.source_file if desc else ''),
            'has_description': bool(desc and desc.content),
            'generating': _is_generating(file_id),
        }


@description_router.delete("/description/{file_id}")
async def delete_description(file_id: int):
    """删除文件描述并清除对应的生成签名，使后续更新/续传能重新生成"""
    async with get_desc_db() as session:
        desc = (await session.execute(
            select(FileDescription).where(FileDescription.file_id == file_id)
        )).scalar_one_or_none()
        if desc:
            await session.delete(desc)
    try:
        from services import signature_store
        await asyncio.to_thread(
            signature_store.clear_signatures_for_file_ids,
            [int(file_id)],
            ("llm", "description"),
        )
    except Exception as exc:
        logger.warning("清除文件 %s 的描述签名失败: %s", file_id, exc)
    return {'status': 'ok', 'file_id': file_id}


@description_router.post("/description/{file_id}/regenerate")
async def regenerate_description(file_id: int):
    """使用 LLM 重新生成文件描述"""
    from services.llm_description import (
        generate_and_store_description,
    )
    from services.security import source_relative_path

    # 查文件信息（files.db）
    async with get_db() as file_session:
        result = await file_session.execute(select(File).where(File.id == file_id))
        file_record = result.scalar_one_or_none()
        if not file_record:
            raise HTTPException(status_code=404, detail="文件不存在")
        abs_path = source_relative_path(file_record.relative_path)
        file_type = file_record.file_type
        filename = file_record.filename
        relative_path = file_record.relative_path

    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=404, detail="源文件不存在")

    if not _mark_generating(file_id):
        raise HTTPException(status_code=409, detail="该文件正在生成描述中，请稍候")

    try:
        content, token_info, desc_path = await asyncio.to_thread(
            generate_and_store_description,
            file_id,
            filename,
            abs_path,
            file_type,
            relative_path,
        )
    finally:
        _unmark_generating(file_id)

    if content is None:
        raise HTTPException(status_code=502, detail="LLM 服务不可用或生成失败，请检查 vLLM 服务状态")

    return {
        'status': 'ok',
        'file_id': file_id,
        'description_content': content,
        'description_file': desc_path,
        'token_usage': token_info,
    }
