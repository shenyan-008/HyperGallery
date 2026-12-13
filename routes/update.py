"""更新路由（异步 + 线程池，各任务独立触发）"""
import asyncio
import os
import logging
import threading
from fastapi import APIRouter, Body, HTTPException
from services.security import source_relative_path
from services.task_control import TaskCancelled, check_cancelled

logger = logging.getLogger(__name__)

update_router = APIRouter(prefix="/api", tags=["update"])

# 缩略图生成进度（供 /update/thumbnail/status 轮询；后台任务实时更新）
_thumb_lock = threading.Lock()
_thumb_state = {
    'running': False, 'total': 0, 'done': 0, 'success': 0, 'status_text': '',
    'status': 'idle', 'dimensions': 0, 'unresolved': 0, 'failed': 0,
    'last_committed_id': 0, 'batch_index': 0,
}


@update_router.post("/update")
async def trigger_update(read_order: str = "path", source_read_mode: str = None):
    """触发全部更新：依次执行 扫描→缩略图→描述→色调→以图搜图→完整性检测"""
    results = {}
    errors = []
    try:
        from services import source_read_policy
        mode = source_read_policy.normalize_mode(source_read_mode)
        read_order = source_read_policy.validate_read_order(mode, read_order)
    except Exception as e:
        return {'status': 'error', 'message': str(e)}

    # ── 1. 扫描文件变化 ──
    try:
        scan_data = await trigger_scan()
        results['scan'] = scan_data
        if scan_data.get('status') != 'ok':
            return {'status': 'error', 'results': results, 'errors': [scan_data.get('message', '扫描失败')]}
        logger.info("全部更新 [1/6] 扫描完成: %s", scan_data)
    except Exception as e:
        logger.error("全部更新 [1/6] 扫描失败: %s", e)
        return {'status': 'error', 'results': results, 'errors': [f"扫描: {e}"]}

    # ── 2. 生成缩略图 ──
    try:
        thumb_data = await trigger_thumbnail()
        results['thumbnail'] = thumb_data
        logger.info("全部更新 [2/6] 缩略图完成: %s", thumb_data)
    except Exception as e:
        logger.error("全部更新 [2/6] 缩略图失败: %s", e)
        errors.append(f"缩略图: {e}")

    # ── 3. 加载描述 + FTS ──
    try:
        desc_data = await trigger_description()
        results['description'] = desc_data
        logger.info("全部更新 [3/6] 描述完成: %s", desc_data)
    except Exception as e:
        logger.error("全部更新 [3/6] 描述失败: %s", e)
        errors.append(f"描述: {e}")

    # ── 4. 提取色调 ──
    try:
        color_data = await trigger_color_extraction()
        results['colors'] = color_data
        logger.info("全部更新 [4/6] 色调完成: %s", color_data)
    except Exception as e:
        logger.error("全部更新 [4/6] 色调失败: %s", e)
        errors.append(f"色调: {e}")

    # ── 5. 以图搜图索引 ──
    try:
        itoi_data = await trigger_itoi()
        results['itoi'] = itoi_data
        logger.info("全部更新 [5/6] 以图搜图完成: %s", itoi_data)
    except Exception as e:
        logger.error("全部更新 [5/6] 以图搜图失败: %s", e)
        errors.append(f"以图搜图: {e}")

    # ── 6. 伪装文件检测 ──
    try:
        from services import converge_run
        converge_scopes = {
            'face': 'stale_missing',
            'tags_wd': 'stale_missing',
            'tags_ram': 'stale_missing',
            'scene': 'stale_missing',
        }
        launched = converge_run.start(converge_scopes, read_order=read_order, source_read_mode=mode)
        results['converge'] = {
            'launched': launched,
            'scopes': converge_scopes,
            'read_order': read_order,
            'source_read_mode': mode,
            'note': 'background task; poll /api/converge/status',
        }
        logger.info("Full update convergence launch: %s", results['converge'])
    except Exception as e:
        logger.error("Full update convergence launch failed: %s", e)
        errors.append(f"converge: {e}")

    try:
        integrity_data = await trigger_integrity_check()
        results['integrity'] = integrity_data
        logger.info("全部更新 [6/6] 完整性检测完成: %s", integrity_data)
    except Exception as e:
        logger.error("全部更新 [6/6] 完整性检测失败: %s", e)
        errors.append(f"完整性: {e}")

    # ── 最终失效缓存 ──
    from routes.gallery import invalidate_gallery_cache, invalidate_stats_cache
    from routes.timeline import invalidate_timeline_cache
    from routes.tags import invalidate_tags_cache
    invalidate_gallery_cache()
    invalidate_timeline_cache()
    invalidate_tags_cache()
    invalidate_stats_cache()

    if errors:
        return {'status': 'partial', 'results': results, 'errors': errors}
    return {'status': 'ok', 'results': results}


@update_router.post("/update/scan")
async def trigger_scan():
    """单独扫描文件变化（只检测新增/删除，写入数据库）"""
    try:
        def _do():
            from services.initializer import run_incremental_update
            result = run_incremental_update(generate_artifacts=False)
            return {
                'new': result.get('new_count', 0),
                'deleted': result.get('deleted_count', 0),
                'changed': result.get('changed_count', 0),
            }

        result = await asyncio.to_thread(_do)
        # 扫描后重建文件夹统计表 + 失效缓存
        from models.database import rebuild_folder_table, rebuild_timeline_stats
        from routes.file_tree import invalidate_tree_cache, set_folders_ready
        from routes.gallery import invalidate_gallery_cache, invalidate_stats_cache
        from routes.timeline import invalidate_timeline_cache
        await asyncio.to_thread(rebuild_folder_table)
        await asyncio.to_thread(rebuild_timeline_stats)
        set_folders_ready(True)
        invalidate_tree_cache()
        invalidate_gallery_cache()
        invalidate_timeline_cache()
        invalidate_stats_cache()
        return {'status': 'ok', **result}
    except Exception as e:
        logger.error("扫描失败: %s", e)
        return {'status': 'error', 'message': str(e)}


@update_router.get("/update/scan/census")
async def trigger_scan_census(source: str = None, follow_links: int = 0, include_unsupported: int = 1):
    """Metadata-only scan census within configured SOURCE_DIR. Writes nothing."""
    import config
    from services.security import safe_join

    resolved_source = None
    if source is not None and source.strip():
        base_abs = os.path.normcase(os.path.normpath(os.path.abspath(config.SOURCE_DIR)))
        cand_abs = os.path.normcase(os.path.normpath(os.path.abspath(source.strip())))
        base_prefix = base_abs if base_abs.endswith(os.sep) else base_abs + os.sep
        if cand_abs == base_abs or cand_abs.startswith(base_prefix):
            rel = os.path.relpath(os.path.abspath(source.strip()), os.path.abspath(config.SOURCE_DIR))
            resolved_source = safe_join(config.SOURCE_DIR, "" if rel == "." else rel, resolve_symlinks=True)
        elif os.path.isabs(source.strip()):
            raise HTTPException(status_code=403, detail="盘点目录必须在图库源目录之内")
        else:
            resolved_source = safe_join(config.SOURCE_DIR, source.strip(), resolve_symlinks=True)

    try:
        def _do():
            from services.scan_census import census_source_directory
            report = census_source_directory(source_dir=resolved_source, follow_links=bool(follow_links))
            if not include_unsupported:
                report["extensions"] = {
                    ext: info for ext, info in report["extensions"].items() if info["supported"]
                }
            return report

        return {'status': 'ok', **(await asyncio.to_thread(_do))}
    except Exception as e:
        logger.error("scan census failed: %s", e)
        return {'status': 'error', 'message': str(e)}


def _reset_thumbnails_force_sync():
    import sqlite3 as _sqlite3
    from config import THUMBNAIL_DB_PATH
    from models.database import get_engine
    from services.thumb_store import get_thumb_store
    from sqlalchemy import text

    logger.info("强制重新生成缩略图：清空缩略图数据库 + 重置状态")
    direct_conn = None
    try:
        direct_conn = _sqlite3.connect(THUMBNAIL_DB_PATH, timeout=60)
        direct_conn.execute("DELETE FROM thumbnails")
        direct_conn.commit()
        # VACUUM 回收磁盘空间（必须在 autocommit 模式）
        direct_conn.isolation_level = None
        direct_conn.execute("VACUUM")
    except Exception as e:
        logger.error("清空缩略图数据库失败，已停止强制重建: %s", e)
        raise RuntimeError("缩略图数据库清理失败") from e
    finally:
        if direct_conn is not None:
            direct_conn.close()

    # 清空 LRU 内存缓存
    store = get_thumb_store()
    with store._lock:
        store._cache.clear()
        store._cache_bytes = 0
    logger.info("缩略图 BLOB 数据库已清空并回收磁盘空间")

    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("UPDATE files SET has_thumbnail = 0, thumbnail_path = ''"))
        conn.commit()
    logger.info("files.db 缩略图状态已重置")


@update_router.post("/update/thumbnail")
async def trigger_thumbnail(force: int = 0):
    """单独生成缩略图（后台运行，立即返回）。force=1 时清除全部缩略图并重新生成"""
    with _thumb_lock:
        if _thumb_state['running']:
            return {
                'status': 'already_running',
                'message': '缩略图生成任务已在运行中',
                'pending': _thumb_state.get('total', 0),
            }
        _thumb_state['running'] = True

    try:
        # force 模式：在工作线程清空缩略图数据库并 VACUUM，避免阻塞事件循环
        if force:
            await asyncio.to_thread(_reset_thumbnails_force_sync)

        # 查待生成数量；与实际 keyset 查询共用同一候选谓词。
        from services.thumbnail_persistence import count_thumbnail_candidates
        count = await asyncio.to_thread(count_thumbnail_candidates)

        if count == 0:
            with _thumb_lock:
                _thumb_state.update(running=False, total=0, done=0, success=0,
                                    dimensions=0, unresolved=0, failed=0,
                                    last_committed_id=0, batch_index=0,
                                    status='ok', status_text='所有文件已有缩略图')
            return {'status': 'ok', 'message': '所有文件已有缩略图', 'pending': 0}

        # 标记任务开始（前端轮询 /update/thumbnail/status 看进度）
        with _thumb_lock:
            _thumb_state.update(running=True, total=count, done=0, success=0,
                                dimensions=0, unresolved=0, failed=0,
                                last_committed_id=0, batch_index=0, status='running',
                                status_text=f'准备生成 {count} 张缩略图')

        # 后台运行，不阻塞 HTTP 响应
        async def _bg_generate():
            def _do():
                from services import signatures
                from services.thumbnail_persistence import run_thumbnail_db_batches, thumbnail_batch_size

                def _progress(done_count, total_count, success_count):
                    with _thumb_lock:
                        _thumb_state.update(
                            done=done_count, total=total_count, success=success_count,
                            status_text=f'已提交 {done_count}/{total_count}',
                        )

                def _batch(event):
                    with _thumb_lock:
                        _thumb_state.update(
                            done=event.get('processed_total', 0),
                            success=event.get('success_total', 0),
                            dimensions=event.get('dimensions_total', 0),
                            failed=event.get('failed_total', 0),
                            unresolved=event.get('unresolved_total', 0),
                            last_committed_id=event.get('last_committed_id', 0),
                            batch_index=event.get('batch_index', 0),
                            status_text=(
                                f"已提交 {event.get('processed_total', 0)}/{count}"
                                f"（批次 {event.get('batch_index', 0)}）"
                            ),
                        )

                logger.info("开始生成缩略图: %d 张（每批 %d）", count, thumbnail_batch_size())
                return run_thumbnail_db_batches(
                    signature=signatures.thumbnail_signature(),
                    progress_callback=_progress,
                    batch_callback=_batch,
                )

            try:
                result = await asyncio.to_thread(_do)
                with _thumb_lock:
                    _thumb_state.update(
                        running=False,
                        status=result.get('status', 'failed'),
                        total=result.get('total', count),
                        done=result.get('processed', 0),
                        success=result.get('success', 0),
                        dimensions=result.get('dimensions', 0),
                        unresolved=result.get('unresolved', 0),
                        failed=result.get('failed', 0),
                        last_committed_id=result.get('last_committed_id', 0),
                        batch_index=result.get('batches', 0),
                        status_text=(
                            f"完成！状态 {result.get('status')}，成功 {result.get('success', 0)} 张，"
                            f"宽高 {result.get('dimensions', 0)} 张，失败 {result.get('failed', 0)} 张"
                        ),
                    )
                logger.info("缩略图后台任务完成: %s", result)
            except Exception as e:
                logger.error("缩略图后台任务异常: %s", e)
                with _thumb_lock:
                    _thumb_state.update(status='failed', status_text=f'异常终止: {e}')
            finally:
                with _thumb_lock:
                    _thumb_state['running'] = False

        asyncio.create_task(_bg_generate())

        msg = f'已启动后台{"重新" if force else ""}生成 {count} 张缩略图'
        return {'status': 'ok', 'message': msg, 'pending': count}
    except Exception as e:
        with _thumb_lock:
            _thumb_state['running'] = False
        logger.error("缩略图生成失败: %s", e)
        return {'status': 'error', 'message': str(e)}


@update_router.get("/update/thumbnail/status")
async def thumbnail_status():
    """缩略图生成进度（前端轮询）"""
    s = _thumb_state
    pct = round(s['done'] / s['total'] * 100, 1) if s['total'] else (0 if s['running'] else 100)
    return {
        'running': s['running'],
        'total': s['total'],
        'done': s['done'],
        'success': s['success'],
        'dimensions': s.get('dimensions', 0),
        'unresolved': s.get('unresolved', 0),
        'failed': s.get('failed', 0),
        'last_committed_id': s.get('last_committed_id', 0),
        'batch_index': s.get('batch_index', 0),
        'percent': pct,
        'status_text': s['status_text'],
        'status': s.get('status', 'idle'),
    }


def run_description_update(*, cancel_event=None):
    from models.database import update_fts_for_files
    from services.initializer import _load_descriptions_batched

    # Close each committed batch in both stores before honoring another stop.
    def on_committed(ids):
        update_fts_for_files(ids)

    logger.info("开始加载描述...")
    updated_ids = _load_descriptions_batched(cancel_event=cancel_event, on_committed=on_committed)
    logger.info("描述 + FTS 更新完成")
    return {'updated': len(updated_ids)}


@update_router.post("/update/description")
async def trigger_description():
    """单独加载描述 + 增量更新 FTS 索引"""
    try:
        result = await asyncio.to_thread(run_description_update)
        return {'status': 'ok', **result}
    except Exception as e:
        logger.error("描述加载失败: %s", e)
        return {'status': 'error', 'message': str(e)}


def _reset_colors_force_sync():
    import sqlite3 as _sqlite3
    from config import COLORS_DB_PATH

    logger.info("强制重新提取色调：清空 colors.db")
    direct_conn = None
    try:
        direct_conn = _sqlite3.connect(COLORS_DB_PATH, timeout=60)
        direct_conn.execute("DELETE FROM file_colors")
        direct_conn.commit()
        direct_conn.isolation_level = None
        direct_conn.execute("VACUUM")
        logger.info("colors.db 已清空并回收磁盘空间")
    except Exception as e:
        logger.warning("清空 colors.db 失败: %s", e)
    finally:
        if direct_conn is not None:
            direct_conn.close()


@update_router.post("/update/colors")
async def trigger_color_extraction(force: int = 0):
    """单独提取色调（多进程并行）。force=1 时清空已有色调数据并全部重新提取"""
    try:
        # force 模式：在工作线程清空 colors.db 并 VACUUM，避免阻塞事件循环
        if force:
            await asyncio.to_thread(_reset_colors_force_sync)

        def _do():
            import sys
            from services.color_extract import batch_extract_colors

            def _progress(done, total):
                pct = done * 100 // total if total else 0
                sys.stdout.write(f"\r主色调提取: {done}/{total} ({pct}%)")
                sys.stdout.flush()

            result = batch_extract_colors(progress_callback=_progress)
            sys.stdout.write("\n")  # 换行
            logger.info("主色调提取完成: %d 张", result or 0)
            return result

        result = await asyncio.to_thread(_do)
        return {'status': 'ok', 'processed': result}
    except Exception as e:
        logger.error("色调提取失败: %s", e)
        return {'status': 'error', 'message': str(e)}


@update_router.post("/update/itoi")
async def trigger_itoi(force: int = 0):
    """增量更新以图搜图索引。force=1 时清空已有特征并全量重建"""
    try:
        def _do():
            import os
            from models.database import get_session, File, get_engine as get_files_engine
            from services.image_search import get_search_engine
            from sqlalchemy import text as sql_text

            engine = get_search_engine()

            # force 模式：清空 parquet + 重置 has_itoi_feature + 清空内存索引
            if force:
                logger.info("强制重建以图搜图索引：清空特征数据")
                try:
                    if os.path.isfile(engine.parquet_path):
                        os.remove(engine.parquet_path)
                        logger.info("已删除 parquet 特征文件: %s", engine.parquet_path)
                    # 清空内存索引
                    engine.index = None
                    engine.file_mapping = []
                    engine._initialized = False
                    # 重置 files.db 的 has_itoi_feature
                    fengine = get_files_engine()
                    with fengine.connect() as conn:
                        conn.execute(sql_text("UPDATE files SET has_itoi_feature = 0"))
                        conn.commit()
                    logger.info("files.db has_itoi_feature 已重置")
                except Exception as e:
                    logger.warning("清空以图搜图数据失败: %s", e)

            if not engine._initialized:
                engine.initialize()

            session = get_session()
            try:
                # 数据库中全部图片路径
                db_image_paths = {
                    source_relative_path(row.relative_path) for row in
                    session.query(File.relative_path).filter(
                        File.file_type == 'image'
                    ).all()
                }
                db_image_paths = {p for p in db_image_paths if os.path.isfile(p)}

                if not db_image_paths:
                    logger.info("没有图片文件，跳过以图搜图索引")
                    return {'new': 0, 'deleted': 0, 'mode': 'skip'}

                # 已索引的路径（持久 ID 映射索引的 file_mapping 为空列表，需从特征表读取）
                if engine.file_mapping:
                    indexed_paths = set(engine.file_mapping)
                elif getattr(engine, '_index_returns_file_ids', False) or (
                    engine.index is not None and getattr(engine.index, 'ntotal', 0) > 0
                ):
                    from services.image_search import feature_file_paths
                    indexed_paths = feature_file_paths(engine.parquet_path)
                else:
                    indexed_paths = set()

                # ── 盘符迁移检测：路径前缀批量替换，不重算特征 ──
                if indexed_paths and not indexed_paths & db_image_paths:
                    # 没有交集 → 可能是盘符变了，检查 relative_path 是否匹配
                    sample_indexed = next(iter(indexed_paths))
                    sample_db = next(iter(db_image_paths))
                    old_drive = os.path.splitdrive(sample_indexed)[0]
                    new_drive = os.path.splitdrive(sample_db)[0]
                    old_prefix = old_drive + '\\' if old_drive else ''
                    new_prefix = new_drive + '\\' if new_drive else ''

                    if old_drive and new_drive and old_prefix != new_prefix:
                        logger.info("以图搜图: 检测到盘符变更 %s → %s，替换路径...",
                                    old_drive, new_drive)
                        # 内存中替换
                        if engine.file_mapping:
                            engine.file_mapping = [
                                p.replace(old_prefix, new_prefix, 1) for p in engine.file_mapping
                            ]
                        indexed_paths = {
                            p.replace(old_prefix, new_prefix, 1) for p in indexed_paths
                        }
                        # Parquet 文件中也替换
                        try:
                            import pandas as pd
                            if os.path.isfile(engine.parquet_path):
                                df = pd.read_parquet(engine.parquet_path)
                                df['file_path'] = df['file_path'].str.replace(
                                    old_prefix, new_prefix, n=1, regex=False
                                )
                                df.to_parquet(engine.parquet_path)
                                logger.info("以图搜图: %d 条路径已更新（零特征重算）", len(df))
                        except Exception as e:
                            logger.warning("Parquet 路径更新失败: %s", e)

                new_paths = db_image_paths - indexed_paths
                deleted_paths = indexed_paths - db_image_paths

                if not new_paths and not deleted_paths:
                    logger.info("以图搜图索引已是最新，跳过")
                    return {'new': 0, 'deleted': 0, 'mode': 'skip'}

                if deleted_paths or not indexed_paths:
                    # 有删除或索引为空 → 全量重建
                    logger.info(
                        "以图搜图索引: 全量重建 (删除=%d, 新增=%d, 总计=%d)",
                        len(deleted_paths), len(new_paths), len(db_image_paths)
                    )
                    engine.build_index(list(db_image_paths))
                    return {
                        'new': len(new_paths),
                        'deleted': len(deleted_paths),
                        'mode': 'rebuild',
                    }
                else:
                    # 仅新增 → 增量追加
                    logger.info("以图搜图索引: 增量追加 %d 张新图片", len(new_paths))
                    engine.incremental_update(list(new_paths))
                    return {
                        'new': len(new_paths),
                        'deleted': 0,
                        'mode': 'incremental',
                    }
            finally:
                session.close()

        result = await asyncio.to_thread(_do)
        return {'status': 'ok', **result}
    except Exception as e:
        logger.error("以图搜图索引失败: %s", e)
        return {'status': 'error', 'message': str(e)}


def run_video_itoi(*, force=False, owner_task_id=None, cancel_event=None):
    """Stay with the worker through decoder shutdown and atomic publication."""
    from models.database import File, get_session
    from services.video_search import (
        VideoIndexCancelledError, VideoModelUnavailable,
        get_video_index_task_state, get_video_search_engine,
    )

    state = get_video_index_task_state()
    if not state.start(owner_task_id=owner_task_id, cancel_event=cancel_event):
        return {'status': 'already_running', 'message': '以图搜视频索引任务已在运行中'}

    try:
        check_cancelled(cancel_event)
        session = get_session()
        try:
            paths = {source_relative_path(row.relative_path) for row in
                     session.query(File.relative_path).filter(File.file_type == 'video').all()}
        finally:
            session.close()
        # Keep registered but unreadable paths in the plan. They are not deletes.
        check_cancelled(cancel_event)
        engine = get_video_search_engine()
        if not paths:
            if os.path.exists(engine.parquet_path):
                raise RuntimeError('没有登记的视频，已有索引未改写')
            return state.finish({'mode': 'skip', 'reason': 'no_registered_video', 'new': 0, 'deleted': 0,
                                 'attempted': 0, 'decoded': 0, 'failed': 0, 'frames': 0, 'published': False})
        engine.initialize()
        check_cancelled(cancel_event)
        indexed_paths = {record['video_path'] for record in engine.frame_records}
        find_cross = getattr(engine, '_find_cross_os_key', None)
        load_failures = getattr(engine, '_load_failures_map', None)
        source_stamp_fn = getattr(engine, '_source_stamp', None)
        indexed_lookup = {ip: True for ip in indexed_paths}
        paths_lookup = {p: True for p in paths}
        if callable(find_cross):
            matched_indexed = {p for p in paths if find_cross(p, indexed_lookup) is not None}
            deleted_paths = {ip for ip in indexed_paths if find_cross(ip, paths_lookup) is None}
        else:
            matched_indexed = paths & indexed_paths
            deleted_paths = indexed_paths - paths
        known_corrupt = set()
        if callable(load_failures) and callable(source_stamp_fn):
            failures_map = load_failures() or {}
            if failures_map:
                for p in (paths - matched_indexed):
                    f_key = find_cross(p, failures_map) if callable(find_cross) else (p if p in failures_map else None)
                    f_entry = failures_map.get(f_key) if f_key is not None else None
                    if f_entry and source_stamp_fn(p) == (f_entry.get('size'), f_entry.get('mtime_ns')):
                        known_corrupt.add(p)
        new_paths = paths - matched_indexed - known_corrupt
        if force or deleted_paths or not indexed_paths or engine.has_changed_sources(matched_indexed):
            mode = 'rebuild'
            try:
                report = engine.build_index(sorted(paths), force=bool(force))
            except TypeError:
                report = engine.build_index(sorted(paths))
        elif new_paths:
            mode = 'incremental'
            report = engine.incremental_update(sorted(new_paths))
        else:
            check_cancelled(cancel_event)
            return state.finish({'mode': 'skip', 'reason': 'current', 'new': 0, 'deleted': 0,
                                 'attempted': 0, 'decoded': 0, 'failed': 0, 'frames': 0, 'published': False})
        valid_count = int(report.get('decoded', 0) or 0) + int(report.get('retained', 0) or 0)
        if not report.get('published') or valid_count <= 0 or (
            int(report.get('failed', 0) or 0) > 0 and not callable(load_failures)
        ):
            raise RuntimeError('未发布有效视频帧索引')
        return state.finish({**report, 'mode': mode, 'new': len(new_paths), 'deleted': len(deleted_paths)})
    except (TaskCancelled, VideoIndexCancelledError) as exc:
        logger.info("以图搜视频索引取消: %s", exc)
        return state.cancel({'mode': 'cancelled', 'message': str(exc)})
    except VideoModelUnavailable as exc:
        logger.warning("以图搜视频模型不可用: %s", exc)
        return state.fail(str(exc), error_code='video_model_unavailable')
    except Exception as exc:
        logger.error("以图搜视频索引失败: %s", exc, exc_info=True)
        return state.fail(str(exc), error_code='video_index_failed')


@update_router.post("/update/video_itoi")
async def trigger_video_itoi(force: int = 0):
    """Compatibility route; also use the exact command-center receipt."""
    from services import cli_command_center

    argv = ['task', 'video_itoi'] + (['--force'] if force else [])
    return cli_command_center.start_task('video_itoi', argv)


@update_router.get("/update/video_itoi/status")
async def get_video_itoi_status():
    from services.video_search import get_video_index_task_state

    return get_video_index_task_state().snapshot()


@update_router.post("/update/video_itoi/cancel")
async def cancel_video_itoi(task_id: str | None = None, execution_generation: int | None = None):
    from services import cli_command_center

    if not task_id or execution_generation is None or execution_generation < 1:
        raise HTTPException(422, 'task_id and positive execution_generation are required')
    return cli_command_center.cancel_task('video_itoi', task_id, execution_generation)


def run_integrity_update(*, cancel_event=None):
    from services.file_integrity import batch_check_integrity

    logger.info("开始文件完整性检测...")
    options = {"cancel_event": cancel_event} if cancel_event is not None else {}
    return batch_check_integrity(**options)


@update_router.post("/update/integrity")
async def trigger_integrity_check():
    """批量文件完整性/伪装检测"""
    try:
        result = await asyncio.to_thread(run_integrity_update)
        return {'status': 'ok' if not result.get('errors') else 'partial', **result}
    except Exception as e:
        logger.error("文件完整性检测失败: %s", e)
        return {'status': 'error', 'message': str(e)}


@update_router.get("/update/disguised")
async def get_disguised_files():
    """获取所有伪装文件列表"""
    from models.database import get_db, File
    from sqlalchemy import select

    async with get_db() as session:
        result = await session.execute(
            select(File).where(File.is_disguised == 1)
        )
        files = result.scalars().all()
        return {
            'count': len(files),
            'files': [{
                'id': f.id,
                'filename': f.filename,
                'relative_path': f.relative_path,
                'extension': f.extension,
                'reason': f.disguise_reason or '',
            } for f in files],
        }


@update_router.get("/update/auto-config")
async def get_auto_update_config():
    """获取定时自动更新配置与当前调度状态"""
    from services.auto_update import get_auto_update_scheduler
    return get_auto_update_scheduler().get_state()


@update_router.put("/update/auto-config")
async def save_auto_update_config(body: dict = Body(...)):
    """保存定时自动更新配置（支持自由勾选自动更新步骤与周期）"""
    from services.auto_update import get_auto_update_scheduler
    try:
        return get_auto_update_scheduler().update_config(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@update_router.post("/update/auto-run-now")
async def trigger_auto_update_now():
    """立即按当前自定义自动更新步骤执行一轮"""
    from services.auto_update import get_auto_update_scheduler
    return get_auto_update_scheduler().trigger_now()
