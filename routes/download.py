"""下载路由（异步 + 临时文件流式 ZIP + 大小上限与软删保护）"""
import asyncio
import os
import tempfile
import zipfile
import logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import List
from sqlalchemy import select

from models.database import get_db, File
from services.security import source_relative_path

logger = logging.getLogger(__name__)

download_router = APIRouter(prefix="/api", tags=["download"])

_DEFAULT_BATCH_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
_STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB


def _batch_download_max_bytes() -> int:
    raw = os.environ.get("AISMART_BATCH_DOWNLOAD_MAX_BYTES", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_BATCH_MAX_BYTES


@download_router.get("/download/{file_id}")
async def download_file(file_id: int):
    from services.guest_access import (
        assert_guest_can_access_file_record_sync,
        get_current_guest_policy,
    )

    policy = get_current_guest_policy()
    if policy is not None and not policy.can_capability("allow_download"):
        raise HTTPException(status_code=403, detail="管理员未开放下载权限")

    async with get_db() as session:
        result = await session.execute(
            select(File).where(File.id == file_id, File.is_excluded == 0)
        )
        file_record = result.scalar_one_or_none()
        if not file_record:
            raise HTTPException(status_code=404, detail="文件不存在")
        if policy is not None:
            await asyncio.to_thread(assert_guest_can_access_file_record_sync, policy, file_record)
        abs_path = source_relative_path(file_record.relative_path, resolve_symlinks=True)
        if not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail="文件不存在")
        # I-0571：下载的是原始二进制，必须 identity 跳过 GZip（见 routes/viewer.py 注释）
        return FileResponse(
            abs_path, filename=os.path.basename(file_record.filename or "download"),
            media_type="application/octet-stream",
            headers={
                "Content-Encoding": "identity",
                "X-Content-Type-Options": "nosniff",
            },
        )


class BatchDownloadRequest(BaseModel):
    file_ids: List[int]


def _build_batch_zip_tempfile(entries: list[tuple[str, str]], max_bytes: int) -> str:
    """在工作线程中打包为磁盘临时 ZIP（ZIP_STORED，避免 OOM 与事件循环阻塞）。"""
    total_bytes = 0
    resolved: list[tuple[str, str]] = []
    for abs_path, filename in entries:
        if not os.path.isfile(abs_path):
            continue
        try:
            size = os.path.getsize(abs_path)
        except OSError:
            continue
        total_bytes += size
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"所选文件总大小超出单次批量下载上限（{max_bytes // (1024 * 1024)} MB）",
            )
        resolved.append((abs_path, os.path.basename(filename or "file")))

    if not resolved:
        raise HTTPException(status_code=404, detail="未找到可下载的源文件")

    fd, tmp_path = tempfile.mkstemp(prefix="aismart_batch_", suffix=".zip")
    os.close(fd)
    try:
        used_names: dict[str, int] = {}
        # 媒体文件本身已压缩，使用 ZIP_STORED 省去无意义 CPU 压缩并提速
        with zipfile.ZipFile(tmp_path, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for abs_path, filename in resolved:
                arcname = filename
                if arcname in used_names:
                    used_names[arcname] += 1
                    base, ext = os.path.splitext(arcname)
                    arcname = f"{base}_{used_names[arcname]}{ext}"
                else:
                    used_names[arcname] = 0
                zf.write(abs_path, arcname)
        return tmp_path
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _iter_and_cleanup_zip(tmp_path: str):
    try:
        with open(tmp_path, "rb") as handle:
            while True:
                chunk = handle.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@download_router.post("/download/batch")
async def batch_download(req: BatchDownloadRequest):
    """批量下载（文件名去重 + 总大小保护 + 磁盘流式 ZIP 不阻塞事件循环）"""
    from services.guest_access import is_current_request_guest

    if is_current_request_guest():
        raise HTTPException(status_code=403, detail="访客账号不允许批量打包下载")
    if not req.file_ids:
        raise HTTPException(status_code=400, detail="未选择文件")
    if len(req.file_ids) > 500:
        raise HTTPException(status_code=400, detail="单次最多下载 500 个文件")

    unique_ids = list(dict.fromkeys(req.file_ids))
    async with get_db() as session:
        result = await session.execute(
            select(File).where(File.id.in_(unique_ids), File.is_excluded == 0)
        )
        files = result.scalars().all()
        if not files:
            raise HTTPException(status_code=404, detail="未找到文件")
        entries = [
            (source_relative_path(f.relative_path, resolve_symlinks=True), f.filename)
            for f in files
        ]

    tmp_path = await asyncio.to_thread(
        _build_batch_zip_tempfile, entries, _batch_download_max_bytes()
    )
    zip_size = os.path.getsize(tmp_path)
    return StreamingResponse(
        _iter_and_cleanup_zip(tmp_path),
        media_type="application/zip",
        headers={
            "Content-Disposition": "attachment; filename=AISmart_batch_download.zip",
            "Content-Length": str(zip_size),
            "Content-Encoding": "identity",  # I-0571：zip 已压缩，再 GZip 纯浪费 CPU
            "X-Content-Type-Options": "nosniff",
        },
    )
