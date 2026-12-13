"""以图搜图路由（安全 + 异步 + 批量查询）"""
import os
import asyncio
import hashlib
import logging
from fastapi import APIRouter, UploadFile, File as FastAPIFile, HTTPException
from sqlalchemy import or_, select

from models.database import get_db, File
from services.gallery_metadata import enrich_gallery_files_with_colors
from services.security import safe_temp_path, read_upload_limited, source_relative_path

logger = logging.getLogger(__name__)

image_search_router = APIRouter(prefix="/api", tags=["image_search"])


def _match_existing_upload(content, candidates):
    expected = hashlib.sha512(content).digest()
    for file_id, path in candidates:
        try:
            digest = hashlib.sha512()
            with open(path, "rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.digest() == expected:
                return int(file_id)
        except OSError:
            continue
    return None


async def _existing_gallery_embedding(content, filename):
    from services.image_search import feature_vector_for_file_id
    from services.signatures import current_signatures

    async with get_db() as session:
        rows = (await session.execute(
            select(File.id, File.relative_path).where(
                File.is_excluded == 0,
                File.filename == filename,
                File.size == len(content),
            )
        )).all()
    candidates = [
        (file_id, source_relative_path(relative_path))
        for file_id, relative_path in rows
    ]
    file_id = await asyncio.to_thread(_match_existing_upload, content, candidates)
    if file_id is None:
        return None
    signature = current_signatures()["search"]
    return await asyncio.to_thread(feature_vector_for_file_id, file_id, signature)


@image_search_router.post("/search/image")
async def search_by_image(image: UploadFile = FastAPIFile(...)):
    """以图搜图 API"""
    from services.guest_access import (
        check_guest_can_access_file_record_sync,
        get_current_guest_policy,
    )

    guest_policy = get_current_guest_policy()
    if guest_policy is not None and not guest_policy.can_search_mode("image"):
        raise HTTPException(status_code=403, detail="管理员未开放以图搜图功能")
    if not image.filename:
        raise HTTPException(status_code=400, detail="文件名为空")

    # 安全临时路径（UUID，不使用用户文件名）+ 大小限制
    temp_path = safe_temp_path(prefix='itoi_')
    content = await read_upload_limited(image, max_size=50 * 1024 * 1024)

    with open(temp_path, 'wb') as f:
        f.write(content)

    try:
        from services.image_search import get_search_engine
        from services import gpu_remote_inference, remote_compute as _rc
        engine = get_search_engine()

        query_embedding = await _existing_gallery_embedding(content, image.filename)
        if query_embedding is not None:
            if not engine._initialized:
                await asyncio.to_thread(engine.initialize_for_remote_search)
        elif gpu_remote_inference.enabled():
            response = gpu_remote_inference.infer_batch([content], ['search'])[0]
            query_embedding = gpu_remote_inference.decode_embedding(response['search'])
            if not engine._initialized:
                await asyncio.to_thread(engine.initialize_for_remote_search)
        elif _rc.should_try_remote("search"):
            if not engine._initialized:
                await asyncio.to_thread(engine.initialize_for_remote_search)
            if engine.index is not None and engine.index.ntotal:
                import base64
                import numpy as np
                ext = os.path.splitext(image.filename or "")[1].lower() or ".jpg"
                try:
                    remote_items = await asyncio.to_thread(
                        _rc.remote_infer_ai, [content], ["search"], extensions=[ext]
                    )
                except _rc.RemoteComputeUnavailable as exc:
                    if _rc.is_remote_only("search"):
                        raise HTTPException(
                            status_code=503,
                            detail="远程算力节点不可用（当前为仅远程模式，无法编码查询图片）",
                        ) from exc
                    await asyncio.to_thread(engine.initialize_for_encoding)
                else:
                    slot = (remote_items[0].get("search") or {}) if remote_items else {}
                    b64 = slot.get("embedding_b64") or ""
                    if not b64:
                        raise HTTPException(status_code=400, detail="上传图片无法识别或编码失败")
                    vec = np.frombuffer(base64.b64decode(b64), dtype=np.float32).copy()
                    if vec.size <= 0 or not np.isfinite(vec).all():
                        raise HTTPException(status_code=502, detail="远程算力返回了无效的图像特征向量")
                    query_embedding = vec
        else:
            # Publication releases the encoder, not the active index. An
            # arbitrary upload still needs the exact configured model.
            if not engine._initialized:
                await asyncio.to_thread(engine.initialize_for_remote_search)
            if engine.index is not None and engine.index.ntotal:
                await asyncio.to_thread(engine.initialize_for_encoding)

        if engine.index is None or engine.index.ntotal == 0:
            return {
                'files': [], 'total': 0,
                'message': '以图搜图索引为空，请先执行更新操作构建索引',
            }

        if query_embedding is None:
            results = await asyncio.to_thread(engine.search, temp_path)
        else:
            results = await asyncio.to_thread(
                engine.search, query_embedding=query_embedding
            )
        logger.info("以图搜图引擎返回 %d 条结果", len(results))
        if results:
            logger.debug("前3条结果路径: %s", [r['file_path'] for r in results[:3]])

        # 批量查询（N→1，替代逐条查询）
        async with get_db() as session:
            file_paths = [r['file_path'] for r in results]
            if not file_paths:
                return {'files': [], 'total': 0}

            # 路径归一化（统一跨系统 / 与 \ 分隔符，支持 Windows 生成库直拷 Linux NAS）
            normalized_map = {}
            slash_map = {}
            for fp in file_paths:
                norm = os.path.normpath(fp.replace('\\', os.sep).replace('/', os.sep))
                normalized_map[norm] = fp
                slash_map[norm] = fp.replace('\\', '/').rstrip('/')
            norm_paths = list(normalized_map.keys())

            basenames = [fp.replace('\\', '/').rsplit('/', 1)[-1] for fp in file_paths]
            records_by_id = {}
            for start in range(0, len(norm_paths), 250):
                chunk_paths = norm_paths[start:start + 250]
                chunk_names = basenames[start:start + 250]
                db_result = await session.execute(
                    select(File).where(
                        File.is_excluded == 0,
                        or_(
                            File.absolute_path.in_(chunk_paths),
                            File.filename.in_(chunk_names),
                        ),
                    )
                )
                for rec in db_result.scalars().all():
                    records_by_id[int(rec.id)] = rec
            records = list(records_by_id.values())
            logger.info("数据库匹配: %d / %d", len(records), len(norm_paths))

            if not records and norm_paths:
                # 调试：取第一个路径做单独查询看看
                sample = norm_paths[0]
                from sqlalchemy import func
                count = (await session.execute(
                    select(func.count()).select_from(File)
                )).scalar()
                logger.warning(
                    "路径匹配全部失败！示例路径='%s', DB总记录=%d",
                    sample, count
                )
                # 取 DB 中第一条看真实格式
                first = (await session.execute(
                    select(File.absolute_path).limit(1)
                )).scalar()
                logger.warning("DB 中第一条路径示例: '%s'", first)

            records_map = {}
            rel_records = []
            for record in records:
                records_map[os.path.normpath(record.absolute_path.replace('\\', os.sep).replace('/', os.sep))] = record
                records_map[os.path.normpath(source_relative_path(record.relative_path))] = record
                rel_slash = (record.relative_path or '').replace('\\', '/').lstrip('/')
                rel_records.append((rel_slash, record))

            # 同时用原始路径试匹配
            files = []
            sim_map = {r['file_path']: r['similarity'] for r in results}
            for norm_path, orig_path in normalized_map.items():
                record = records_map.get(norm_path)
                if not record:
                    cand_slash = slash_map.get(norm_path, '')
                    record = next(
                        (
                            rec for rel_s, rec in rel_records
                            if rel_s and (cand_slash == rel_s or cand_slash.endswith('/' + rel_s))
                        ),
                        None,
                    )
                if record:
                    if guest_policy is not None:
                        allowed = await asyncio.to_thread(
                            check_guest_can_access_file_record_sync, guest_policy, record
                        )
                        if not allowed:
                            continue
                    d = record.to_gallery_dict()
                    if guest_policy is not None and not guest_policy.can_area("favorites"):
                        d['is_favorite'] = 0
                    d['similarity'] = sim_map.get(orig_path, 0)
                    files.append(d)

            # 按相似度降序排列
            files.sort(key=lambda x: x.get('similarity', 0), reverse=True)

            return {
                'files': await enrich_gallery_files_with_colors(files),
                'total': len(files),
            }

    except HTTPException:
        raise
    except Exception as e:
        from services.memory_guard import InsufficientMemoryError
        if isinstance(e, InsufficientMemoryError):
            raise
        logger.error("以图搜图失败: %s", e)
        detail = str(e)
        if "healthy worker" in detail or "worker node" in detail:
            raise HTTPException(
                status_code=503,
                detail="该图片不在当前图库中；搜索外部图片需要启用算力节点",
            )
        raise HTTPException(status_code=500, detail=detail)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
