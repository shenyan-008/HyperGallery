# PURPOSE: Scan registered files and maintain dependent profile artifacts. WHEN: Initialize or incrementally update a profile. MAINTAIN: Keep cross-database cleanup transactional per authoritative store. DO NOT: Write source media or hide cleanup failures from diagnostics.
"""
初始化与增量更新服务

修复：
- _initialized 状态机：扫描成功后才置 True，异常可重试
- 删除文件时同步清理所有关联数据库（跨库）
- 新增/首次扫描后自动构建以图搜图索引
- 描述加载改为分批查询，不再全量 .all() 拉进内存

HDD 优化：
- 缩略图生成前按路径排序（HDD 磁头近似顺序扫描）
"""
import os
import logging
import threading

from config import SOURCE_DIR, DELTA_LAKE_DIR, ALL_SUPPORTED_EXTENSIONS
from services.task_control import check_cancelled

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()
_incremental_scan_lock = threading.Lock()
_initialized = False


def needs_initial_scan() -> bool:
    from models.database import get_session, File
    session = get_session()
    try:
        count = session.query(File).count()
        return count == 0
    finally:
        session.close()


def run_initial_scan(background=True):
    global _initialized

    with _init_lock:
        if _initialized:
            return

    if background:
        thread = threading.Thread(target=_do_initial_scan, daemon=True)
        thread.start()
    else:
        _do_initial_scan()


def _do_initial_scan():
    global _initialized

    try:
        logger.info("=" * 60)
        logger.info("开始首次文件扫描...")
        logger.info("源目录: %s", SOURCE_DIR)
        logger.info("=" * 60)

        from services.scanner import scan_source_directory
        file_list = scan_source_directory()

        if not file_list:
            logger.warning("未发现任何支持的文件")
            try:
                from services import tag_directory_index
                tag_directory_index.ensure_index_background(
                    reason="initial-empty-scan", scan_complete=True
                )
            except Exception:
                logger.warning("空库扫描后目录索引启动失败", exc_info=True)
            _initialized = True
            return

        logger.info("发现 %d 个文件，开始提取元数据...", len(file_list))

        from services.metadata import extract_metadata_batch
        metadata_list = extract_metadata_batch(file_list)

        logger.info("元数据提取完成: %d 条", len(metadata_list))

        from models.file_info import write_to_delta_lake
        write_to_delta_lake(metadata_list, DELTA_LAKE_DIR, mode='overwrite')

        from models.file_info import sync_metadata_to_db
        sync_metadata_to_db(metadata_list)
        from models.database import rebuild_timeline_stats
        rebuild_timeline_stats()

        logger.info("数据库同步完成")

        logger.info("开始生成缩略图...")
        thumbnail_result = _generate_thumbnails_in_batches(metadata_list)
        if thumbnail_result.get('status') == 'failed':
            raise RuntimeError(
                "首次扫描缩略图阶段失败: %s" % thumbnail_result.get('error_summary')
            )
        if thumbnail_result.get('status') == 'partial':
            logger.warning("首次扫描缩略图部分失败: %s", thumbnail_result)

        try:
            from services import tag_directory_index
            tag_directory_index.ensure_index_background(
                reason="initial-scan", scan_complete=True
            )
        except Exception:
            logger.warning("首次扫描后目录索引启动失败", exc_info=True)

        logger.info("=" * 60)
        logger.info("首次扫描完成！（扫描+元数据+缩略图）")
        logger.info("其他阶段请在网页中手动触发")
        logger.info("=" * 60)

        _initialized = True

    except Exception as e:
        logger.error("首次扫描失败: %s", e, exc_info=True)


def _update_thumbnail_paths(results):
    """兼容入口：实际写入由统一缩略图持久化协调器完成。"""
    from services.thumbnail_persistence import update_thumbnail_metadata

    return update_thumbnail_metadata(results)


def _generate_thumbnails_in_batches(metadata_records, *, overwrite=False):
    """Generate thumbnails through the shared 100-row persistence coordinator."""
    from services import signatures
    from services.thumbnail_persistence import resolve_thumbnail_records, run_thumbnail_records

    rows = resolve_thumbnail_records(metadata_records)
    return run_thumbnail_records(
        rows,
        signature=signatures.thumbnail_signature(),
        overwrite=overwrite,
    )


def _load_descriptions_batched(*, cancel_event=None, on_committed=None):
    """
    分批加载文件描述到数据库（不再全量 .all() 拉表）
    每批 1000 条，避免大表场景吃满内存。

    返回: 有变化的 file_id 列表（供增量 FTS 更新使用）
    """
    import time
    from models.database import get_session, File
    from services.description import load_descriptions_for_files, _build_description_index

    t0 = time.time()
    check_cancelled(cancel_event)
    options = {'cancel_event': cancel_event} if cancel_event is not None else {}
    desc_index = _build_description_index(**options)
    check_cancelled(cancel_event)
    logger.info("描述索引构建完成: %d 个描述文件, 耗时 %.1fs", len(desc_index), time.time() - t0)
    if not desc_index:
        return []

    session = get_session()
    try:
        batch_size = 1000
        cursor = None
        processed = 0
        total_updated = 0
        all_updated_ids = []

        total_count = session.query(File.id).count()
        logger.info("描述文件加载: 共 %d 条记录，每批 %d", total_count, batch_size)

        while True:
            check_cancelled(cancel_event)
            query = session.query(File).order_by(File.id)
            if cursor is not None:
                query = query.filter(File.id > cursor)
            batch = query.limit(batch_size).all()
            if not batch:
                break

            cursor = batch[-1].id
            updated, updated_ids = load_descriptions_for_files(session, batch, desc_index=desc_index, **options)
            if updated_ids and on_committed is not None:
                on_committed(updated_ids)
            total_updated += updated
            all_updated_ids.extend(updated_ids)
            processed += len(batch)

            progress = min(processed, total_count)
            pct = progress / total_count * 100 if total_count else 0
            print(f"\r[描述加载] {progress}/{total_count} ({pct:.1f}%) 已更新={total_updated}",
                  end='', flush=True)

        print()
        elapsed = time.time() - t0
        logger.info("描述文件加载完成: 更新 %d 个, 总耗时 %.1fs", total_updated, elapsed)
        return all_updated_ids
    finally:
        session.close()


def _build_image_search_index():
    """构建以图搜图索引"""
    try:
        from models.database import get_session, File
        from services.image_search import get_search_engine
        from services.security import source_relative_path
        from config import IMAGE_EXTENSIONS

        session = get_session()
        try:
            image_files = session.query(File.relative_path).filter(
                File.file_type == 'image'
            ).all()

            file_paths = [
                source_relative_path(row.relative_path) for row in image_files
                if os.path.isfile(source_relative_path(row.relative_path))
            ]

            if not file_paths:
                logger.info("没有图片文件，跳过以图搜图索引构建")
                return

            engine = get_search_engine()
            if not engine._initialized:
                engine.initialize()

            logger.info("开始构建以图搜图索引: %d 张图片...", len(file_paths))
            engine.build_index(file_paths)
            logger.info("以图搜图索引构建完成")

        finally:
            session.close()

    except Exception as e:
        logger.error("以图搜图索引构建失败（非致命）: %s", e)


def _extract_colors():
    """提取主色调（非致命，失败不阻塞流水线）"""
    try:
        logger.info("开始提取主色调...")
        from services.color_extract import batch_extract_colors
        batch_extract_colors()
    except Exception as e:
        logger.error("主色调提取失败（非致命）: %s", e)


_CHUNK_SIZE = 500


def _chunked(values, size: int = _CHUNK_SIZE):
    items = list(values)
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _delete_file_tags_from_source_stores(deleted_ids):
    """Delete file associations and record one complete event per changed store."""
    from models.database import FileTag, get_tag_session
    from services.tag_store import TAG_STORE_SOURCES, record_tag_store_change

    normalized = tuple(sorted({int(file_id) for file_id in deleted_ids}))
    if not normalized or any(file_id <= 0 for file_id in normalized):
        return {}
    deleted_by_source = {}
    for source in TAG_STORE_SOURCES:
        tag_session = get_tag_session(source)
        try:
            deleted = 0
            for chunk in _chunked(normalized, _CHUNK_SIZE):
                deleted += int(tag_session.query(FileTag).filter(
                    FileTag.file_id.in_(chunk)
                ).delete(synchronize_session=False) or 0)
            if deleted:
                record_tag_store_change(
                    tag_session,
                    source=source,
                    kind="delete_files",
                    file_ids=normalized,
                )
            tag_session.commit()
            deleted_by_source[source] = int(deleted)
        except Exception:
            tag_session.rollback()
            raise
        finally:
            tag_session.close()
    return deleted_by_source


def _resync_persons_after_face_delete(face_session, affected_person_ids, deleted_face_ids):
    """Resync Person.face_count and Person.cover_face_id after Face deletions."""
    from sqlalchemy import func
    from models.database import Face, Person

    person_ids = set(affected_person_ids)
    if deleted_face_ids:
        for chunk in _chunked(sorted(deleted_face_ids), _CHUNK_SIZE):
            for (pid,) in face_session.query(Person.id).filter(
                Person.cover_face_id.in_(chunk)
            ).all():
                person_ids.add(int(pid))

    if not person_ids:
        return

    for pid in sorted(person_ids):
        person = face_session.query(Person).filter(Person.id == pid).first()
        if person is None:
            continue
        remaining = int(
            face_session.query(func.count(Face.id)).filter(
                Face.person_id == pid
            ).scalar() or 0
        )
        person.face_count = remaining
        if remaining == 0:
            person.cover_face_id = None
        elif person.cover_face_id is None or int(person.cover_face_id) in deleted_face_ids:
            best = (
                face_session.query(Face.id)
                .filter(Face.person_id == pid)
                .order_by(Face.det_score.desc(), Face.id.asc())
                .first()
            )
            person.cover_face_id = int(best[0]) if best else None


def _cleanup_deleted_files(session, deleted_rel_paths):
    """清理已删除文件的全部关联数据（跨库）"""
    from sqlalchemy import text
    from models.database import File

    if not deleted_rel_paths:
        return []

    deleted_list = list(deleted_rel_paths)

    deleted_rows = []
    for chunk in _chunked(deleted_list, _CHUNK_SIZE):
        deleted_rows.extend(
            session.query(File.id, File.filename).filter(
                File.relative_path.in_(chunk)
            ).all()
        )
    deleted_ids = [int(row.id) for row in deleted_rows]

    # 1. 清理 faces.db 并同步受影响人物的计数与封面
    if deleted_ids:
        try:
            from models.database import get_faces_session, Face, FaceScan
            face_session = get_faces_session()
            try:
                affected_person_ids = set()
                deleted_face_ids = set()
                for chunk in _chunked(deleted_ids, _CHUNK_SIZE):
                    for face_id, person_id in face_session.query(
                        Face.id, Face.person_id
                    ).filter(Face.file_id.in_(chunk)).all():
                        deleted_face_ids.add(int(face_id))
                        if person_id is not None:
                            affected_person_ids.add(int(person_id))
                for chunk in _chunked(deleted_ids, _CHUNK_SIZE):
                    face_session.query(Face).filter(Face.file_id.in_(chunk)).delete(
                        synchronize_session=False
                    )
                has_face_scans = face_session.execute(text(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_scans'"
                )).scalar()
                if has_face_scans:
                    for chunk in _chunked(deleted_ids, _CHUNK_SIZE):
                        face_session.query(FaceScan).filter(
                            FaceScan.file_id.in_(chunk)
                        ).delete(synchronize_session=False)
                _resync_persons_after_face_delete(
                    face_session, affected_person_ids, deleted_face_ids
                )
                face_session.commit()
            except Exception:
                face_session.rollback()
                raise
            finally:
                face_session.close()
        except Exception as e:
            logger.warning("清理 faces.db 失败: %s", e, exc_info=True)

    # 2. 清理 tags.db
    if deleted_ids:
        try:
            _delete_file_tags_from_source_stores(deleted_ids)
        except Exception as e:
            logger.warning("清理 tags.db 失败: %s", e, exc_info=True)

    # 3. 清理 descriptions.db
    if deleted_ids:
        try:
            from models.database import get_desc_session, FileDescription
            desc_session = get_desc_session()
            try:
                for chunk in _chunked(deleted_ids, _CHUNK_SIZE):
                    desc_session.query(FileDescription).filter(
                        FileDescription.file_id.in_(chunk)
                    ).delete(synchronize_session=False)
                desc_session.commit()
            except Exception:
                desc_session.rollback()
                raise
            finally:
                desc_session.close()
        except Exception as e:
            logger.warning("清理 descriptions.db 失败: %s", e, exc_info=True)

    # 4. 清理 colors.db
    if deleted_ids:
        try:
            from models.database import get_colors_session, FileColor
            colors_session = get_colors_session()
            try:
                for chunk in _chunked(deleted_ids, _CHUNK_SIZE):
                    colors_session.query(FileColor).filter(
                        FileColor.file_id.in_(chunk)
                    ).delete(synchronize_session=False)
                colors_session.commit()
            except Exception:
                colors_session.rollback()
                raise
            finally:
                colors_session.close()
        except Exception as e:
            logger.warning("清理 colors.db 失败: %s", e, exc_info=True)

    # 5. 先清理 external-content FTS5 索引（必须在 DELETE FROM files 之前，传入旧列值）
    fts_needs_rebuild = False
    if deleted_rows:
        has_fts_docsize = session.execute(text(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='files_fts_docsize'"
        )).scalar()
        if has_fts_docsize:
            try:
                with session.begin_nested():
                    id_to_name = {int(row.id): row.filename for row in deleted_rows}
                    indexed_ids = set()
                    for chunk in _chunked(deleted_ids, _CHUNK_SIZE):
                        placeholders = ",".join(str(int(fid)) for fid in chunk)
                        for (fid,) in session.execute(text(
                            f"SELECT id FROM files_fts_docsize WHERE id IN ({placeholders})"
                        )).fetchall():
                            indexed_ids.add(int(fid))
                    if indexed_ids:
                        for chunk in _chunked(sorted(indexed_ids), _CHUNK_SIZE):
                            session.execute(
                                text(
                                    "INSERT INTO files_fts(files_fts, rowid, filename) "
                                    "VALUES ('delete', :rowid, :filename)"
                                ),
                                [
                                    {"rowid": fid, "filename": id_to_name[fid]}
                                    for fid in chunk
                                ],
                            )
                        logger.info("已清理 %d 条 FTS 索引条目", len(indexed_ids))
            except Exception as e:
                logger.warning("FTS 索引条目清理失败，将在删除后重建: %s", e)
                fts_needs_rebuild = True

    # 6. 删除 File 记录（files.db）
    for chunk in _chunked(deleted_list, _CHUNK_SIZE):
        session.query(File).filter(
            File.relative_path.in_(chunk)
        ).delete(synchronize_session=False)
    if deleted_ids:
        from services.file_directory_ledger import record_file_directory_change
        record_file_directory_change(
            session, kind="delete_files", file_ids=deleted_ids
        )
    session.commit()
    logger.info("已删除 %d 条过期数据库记录", len(deleted_rel_paths))

    if fts_needs_rebuild:
        try:
            from models.database import rebuild_fts_index
            rebuild_fts_index()
        except Exception as e:
            logger.warning("FTS 索引重建失败: %s", e, exc_info=True)

    # 7. 清理缩略图 BLOB
    try:
        _cleanup_thumbnails(deleted_rel_paths)
    except Exception as e:
        logger.warning("清理缩略图数据库失败: %s", e, exc_info=True)
    return [int(file_id) for file_id in deleted_ids]


def _cleanup_thumbnails(deleted_rel_paths):
    """清理已删除文件对应的缩略图（从 BLOB 数据库中删除）"""
    from services.thumb_store import get_thumb_store, make_thumbnail_key

    if not deleted_rel_paths:
        return

    keys = [make_thumbnail_key(rel) for rel in deleted_rel_paths]
    store = get_thumb_store()
    store.delete_many(keys)
    logger.info("已从缩略图数据库清理 %d 条记录", len(keys))


def _cleanup_delta_lake(deleted_files):
    """从 Delta Lake 中移除已删除文件的记录"""
    if not deleted_files:
        return

    try:
        import pyarrow.parquet as pq
        from deltalake import DeltaTable, write_deltalake

        if not os.path.exists(DELTA_LAKE_DIR):
            return

        dt = DeltaTable(DELTA_LAKE_DIR)
        table = dt.to_pyarrow_table()
        original_count = table.num_rows

        deleted_set = set(deleted_files)
        abs_paths = table.column('absolute_path').to_pylist()
        mask = [p not in deleted_set for p in abs_paths]

        filtered = table.filter(mask)
        if filtered.num_rows < original_count:
            write_deltalake(DELTA_LAKE_DIR, filtered, mode='overwrite')
            logger.info("Delta Lake 清理完成: 移除 %d 条残留记录",
                        original_count - filtered.num_rows)
    except Exception as e:
        logger.warning("Delta Lake 清理失败（非致命）: %s", e)


def _detect_replaced_files(session, all_files, existing_rels):
    """Detect same-path replacements by size/mtime and clear stale sha/signatures."""
    import config
    from models.database import File
    from services import resume_policy, signature_store
    from sqlalchemy import text

    change_key = resume_policy.change_policy_for(config.CURRENT_PROFILE)
    if not change_key or not existing_rels:
        return []

    scanned = {f["relative_path"]: f for f in all_files if f.get("relative_path") in existing_rels}
    changed_ids = []
    changed_entries = []
    for chunk in _chunked(existing_rels, _CHUNK_SIZE):
        for row in session.query(File).filter(File.relative_path.in_(chunk)).all():
            new = scanned.get(row.relative_path)
            if not new:
                continue
            old_signals = {"size": row.size, "mtime": row.modified_time}
            new_signals = {"size": new.get("size"), "mtime": new.get("modified_time")}
            if resume_policy.has_changed(old_signals, new_signals, change_key):
                changed_ids.append(row.id)
                changed_entries.append(new)

    if changed_ids:
        for chunk in _chunked(changed_ids, _CHUNK_SIZE):
            chunk_ints = [int(i) for i in chunk]
            session.execute(text("""UPDATE files SET
                file_sha512='', width=0, height=0, resolution=0,
                has_thumbnail=0, thumbnail_path=''
                WHERE id IN (%s)""" %
                                 ",".join(str(i) for i in chunk_ints)))
        session.commit()
        dims = ('thumbnail', 'tags_wd', 'tags_ram', 'color', 'scene', 'search', 'face', 'llm')
        signature_store.clear_signatures_for_file_ids(changed_ids, dims)
    return changed_entries


def _can_use_resumable_checkpoint_scan(scan_fn=None) -> bool:
    if os.environ.get("AISMART_SCAN_CHECKPOINT", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    if scan_fn is None:
        from services.scanner import scan_source_directory as scan_fn
    return getattr(scan_fn, "__module__", "") == "services.scanner"


def _sqlite_engine_db_file() -> str | None:
    import sys
    import models.database  # noqa: F401

    mdb = sys.modules.get("models.database")
    get_eng = getattr(mdb, "get_engine", None) if mdb is not None else None
    if not callable(get_eng):
        return None
    try:
        eng = get_eng()
    except Exception:
        return None
    url = getattr(eng, "url", None)
    if url is None or not str(getattr(url, "drivername", "")).startswith("sqlite"):
        return None
    db_file = getattr(url, "database", None)
    if not db_file or db_file == ":memory:" or str(db_file).startswith("file::memory:"):
        return None
    return os.path.abspath(str(db_file))


def _migrate_db_separator_if_cross_os(source_dir: str, *, cancel_event=None) -> int:
    """When an existing files.db scanned on Windows ('\\') is incrementally scanned on Linux NAS ('/')
    (or vice versa), normalize files.relative_path + absolute_path + folders in-place by primary key
    so zero file_ids, thumbnails, faces, tags, colors, or signatures are lost or treated as deleted.
    """
    if os.environ.get("AISMART_DISABLE_CROSS_OS_SEP_MIGRATE", "").strip() == "1":
        return 0
    from models.database import get_engine, rebuild_folder_table
    from services.security import db_path_sep, invalidate_db_path_sep_cache
    from sqlalchemy import text

    db_file = _sqlite_engine_db_file()
    if not db_file:
        return 0
    old_sep = db_path_sep(db_file)
    new_sep = os.sep
    if old_sep == new_sep:
        return 0

    eng = get_engine()
    migrated = 0
    last_id = 0
    with eng.connect() as conn:
        while True:
            check_cancelled(cancel_event)
            rows = conn.execute(
                text(
                    "SELECT id, relative_path FROM files "
                    "WHERE id > :last_id ORDER BY id ASC LIMIT 2000"
                ),
                {"last_id": last_id},
            ).fetchall()
            if not rows:
                break
            last_id = int(rows[-1][0])
            updates = []
            for fid, rel_path in rows:
                if not rel_path:
                    continue
                norm_rel = str(rel_path).replace("\\", new_sep).replace("/", new_sep).lstrip(new_sep)
                new_abs = os.path.normpath(os.path.join(source_dir, norm_rel))
                updates.append({"fid": int(fid), "rel": norm_rel, "abs": new_abs})
            if updates:
                conn.execute(
                    text("UPDATE files SET relative_path = :rel, absolute_path = :abs WHERE id = :fid"),
                    updates,
                )
                conn.commit()
                migrated += len(updates)

    invalidate_db_path_sep_cache()
    if migrated > 0:
        rebuild_folder_table()
        logger.info(
            "跨系统路径分隔符无损对齐完成 (%r -> %r): %d 条记录保留原 file_id",
            old_sep,
            new_sep,
            migrated,
        )
    return migrated


def _batch_relocate_drive_prefix(source_dir: str, *, cancel_event=None) -> int:
    """Update files.absolute_path in 2000-row primary-key chunks without re-extracting file metadata."""
    from models.database import get_engine
    from sqlalchemy import text

    eng = get_engine()
    updated_paths = 0
    last_id = 0
    with eng.connect() as conn:
        while True:
            check_cancelled(cancel_event)
            rows = conn.execute(
                text(
                    "SELECT id, absolute_path, relative_path FROM files "
                    "WHERE id > :last_id ORDER BY id ASC LIMIT 2000"
                ),
                {"last_id": last_id},
            ).fetchall()
            if not rows:
                break
            last_id = int(rows[-1][0])
            updates = []
            for fid, cur_abs, rel_path in rows:
                if not rel_path:
                    continue
                new_abs = os.path.normpath(os.path.join(source_dir, rel_path))
                if cur_abs != new_abs:
                    updates.append({"abs_path": new_abs, "fid": int(fid)})
            if updates:
                conn.execute(
                    text("UPDATE files SET absolute_path = :abs_path WHERE id = :fid"),
                    updates,
                )
                conn.commit()
                updated_paths += len(updates)
    return updated_paths


def run_incremental_update(generate_artifacts=False, *, cancel_event=None):
    # Cover the snapshot and the write phase together even if the legacy
    # update route and a command-center scan arrive concurrently.
    while not _incremental_scan_lock.acquire(timeout=0.1):
        check_cancelled(cancel_event)
    try:
        return _run_incremental_update(generate_artifacts, cancel_event)
    finally:
        _incremental_scan_lock.release()


def _run_incremental_update(generate_artifacts, cancel_event):
    """
    Incrementally register source directory changes.

    By default this is a lightweight scan: update database metadata only.
    Set generate_artifacts=True only for legacy callers that intentionally
    want thumbnail generation here; normal processing belongs to converge_run.
    """
    logger.info("开始增量更新...")

    try:
        from services import disk_guard
        disk_guard.ensure_project_temp_dir()
        disk_guard.prune_stale_temp_files()
    except Exception:
        logger.debug("disk_guard temp init skipped", exc_info=True)

    from services.scanner import scan_source_directory
    from models.database import get_session, File, init_db

    options = {'cancel_event': cancel_event} if cancel_event is not None else {}
    check_cancelled(cancel_event)

    db_file = _sqlite_engine_db_file() if _can_use_resumable_checkpoint_scan(scan_source_directory) else None
    if db_file is not None:
        import config
        from services import resume_policy, signature_store
        from services.scan_checkpoint import (
            ResumableScanSession,
            checkpoint_db_path,
            stream_diff_against_files_db,
        )
        from sqlalchemy import text

        ckpt_path = checkpoint_db_path(db_file)
        scan_res = ResumableScanSession(
            SOURCE_DIR, db_path=ckpt_path
        ).run(cancel_event=cancel_event)
        check_cancelled(cancel_event)
        init_db()
        _migrate_db_separator_if_cross_os(SOURCE_DIR, cancel_event=cancel_event)

        if scan_res.get("usn_zero_change"):
            session = get_session()
            try:
                db_count = int(session.query(File).count())
                prefix_ok = True
                if db_count > 0:
                    sample = session.query(File.absolute_path, File.relative_path).first()
                    if sample and sample[0] and sample[1]:
                        expected_abs = os.path.normpath(os.path.join(SOURCE_DIR, sample[1]))
                        if os.path.normcase(os.path.normpath(sample[0])) != os.path.normcase(expected_abs):
                            prefix_ok = False
            finally:
                session.close()
            if db_count == int(scan_res["total_files"]) and prefix_ok:
                try:
                    from services import tag_directory_index
                    tag_directory_index.ensure_index_background(
                        reason="scan-complete", scan_complete=True
                    )
                except Exception as exc:
                    logger.warning("tag directory index reconcile after scan failed: %s", exc)
                logger.info("增量更新完成（USN 零变更命中，共 %d 条）", db_count)
                return {
                    'new_count': 0,
                    'deleted_count': 0,
                    'changed_count': 0,
                }

        change_key = resume_policy.change_policy_for(config.CURRENT_PROFILE)
        diff = stream_diff_against_files_db(
            ckpt_path,
            db_file,
            SOURCE_DIR,
            int(scan_res["run_gen"]),
            change_key=change_key,
            cancel_event=cancel_event,
        )
        new_entries = diff["new_entries"]
        new_rels = {entry["relative_path"] for entry in new_entries}
        deleted_rels = diff["deleted_rels"]
        changed_ids = diff["changed_ids"]
        changed_entries = diff["changed_entries"]
        drive_prefix_mismatch = diff["drive_prefix_mismatch"]

        logger.info(
            "增量检测: 新增 %d，删除 %d，变更 %d",
            len(new_entries),
            len(deleted_rels),
            len(changed_entries),
        )

        session = get_session()
        deleted_ids = []
        changed_file_ids = []
        try:
            if deleted_rels:
                from services.scanner import confirm_missing_paths
                confirm_missing_paths(deleted_rels, cancel_event=cancel_event)
            check_cancelled(cancel_event)
            deleted_ids = _cleanup_deleted_files(session, deleted_rels) or []

            if new_entries:
                from services.metadata import extract_metadata_batch
                from models.file_info import write_to_delta_lake, sync_metadata_to_db

                metadata_list = extract_metadata_batch(new_entries)
                write_to_delta_lake(metadata_list, DELTA_LAKE_DIR, mode='append')
                sync_metadata_to_db(metadata_list)

                if generate_artifacts:
                    thumbnail_result = _generate_thumbnails_in_batches(metadata_list)
                    if thumbnail_result.get('status') == 'failed':
                        raise RuntimeError(
                            "增量新增缩略图阶段失败: %s" % thumbnail_result.get('error_summary')
                        )
                    if thumbnail_result.get('status') == 'partial':
                        logger.warning("增量新增缩略图部分失败: %s", thumbnail_result)

            if changed_ids:
                for chunk in _chunked(changed_ids, _CHUNK_SIZE):
                    chunk_ints = [int(i) for i in chunk]
                    session.execute(
                        text(
                            """UPDATE files SET
                                file_sha512='', width=0, height=0, resolution=0,
                                has_thumbnail=0, thumbnail_path=''
                                WHERE id IN (%s)"""
                            % ",".join(str(i) for i in chunk_ints)
                        )
                    )
                session.commit()
                dims = ('thumbnail', 'tags_wd', 'tags_ram', 'color', 'scene', 'search', 'face', 'llm')
                signature_store.clear_signatures_for_file_ids(changed_ids, dims)

            if changed_entries:
                from services.metadata import extract_metadata_batch
                from models.file_info import sync_metadata_to_db

                changed_meta = extract_metadata_batch(changed_entries)
                sync_metadata_to_db(changed_meta, preserve_existing_dimensions=False)
                if generate_artifacts:
                    thumbnail_result = _generate_thumbnails_in_batches(
                        changed_meta, overwrite=True,
                    )
                    if thumbnail_result.get('status') == 'failed':
                        raise RuntimeError(
                            "替换文件缩略图阶段失败: %s" % thumbnail_result.get('error_summary')
                        )
                    if thumbnail_result.get('status') == 'partial':
                        logger.warning("替换文件缩略图部分失败: %s", thumbnail_result)
                changed_file_ids = [int(fid) for fid in changed_ids]

            if drive_prefix_mismatch:
                logger.info("检测到盘符或源路径前缀变更，批量更新 absolute_path...")
                updated_paths = _batch_relocate_drive_prefix(SOURCE_DIR, cancel_event=cancel_event)
                logger.info("盘符迁移完成: %d 条 absolute_path 已更新", updated_paths)
        finally:
            session.close()
    else:
        all_files = scan_source_directory(**options)
        current_rels = {f['relative_path'] for f in all_files}
        check_cancelled(cancel_event)
        init_db()
        _migrate_db_separator_if_cross_os(SOURCE_DIR, cancel_event=cancel_event)
        session = get_session()
        deleted_ids = []
        changed_file_ids = []
        try:

            db_rels = {
                row.relative_path
                for row in session.query(File.relative_path).all()
            }

            if db_rels and not current_rels:
                raise RuntimeError(
                    "empty scan refused because the database already contains files; "
                    "verify the source mount before deleting library records"
                )

            new_rels = current_rels - db_rels
            deleted_rels = db_rels - current_rels

            logger.info("增量检测: 新增 %d，删除 %d", len(new_rels), len(deleted_rels))

            if deleted_rels:
                from services.scanner import confirm_missing_paths
                confirm_missing_paths(deleted_rels, cancel_event=cancel_event)
            # Past this point multiple stores commit. Complete that phase instead of
            # displaying a cancellation and leaving half of the cleanup committed.
            check_cancelled(cancel_event)
            deleted_ids = _cleanup_deleted_files(session, deleted_rels) or []

            new_image_paths = []
            if new_rels:
                from services.metadata import extract_metadata_batch
                from models.file_info import write_to_delta_lake, sync_metadata_to_db

                new_file_list = [f for f in all_files if f['relative_path'] in new_rels]

                if new_file_list:
                    metadata_list = extract_metadata_batch(new_file_list)
                    write_to_delta_lake(metadata_list, DELTA_LAKE_DIR, mode='append')
                    sync_metadata_to_db(metadata_list)

                    if generate_artifacts:
                        thumbnail_result = _generate_thumbnails_in_batches(metadata_list)
                        if thumbnail_result.get('status') == 'failed':
                            raise RuntimeError(
                                "增量新增缩略图阶段失败: %s" % thumbnail_result.get('error_summary')
                            )
                        if thumbnail_result.get('status') == 'partial':
                            logger.warning("增量新增缩略图部分失败: %s", thumbnail_result)

                    new_image_paths = [
                        m['absolute_path'] for m in metadata_list
                        if m.get('file_type') == 'image'
                        and os.path.isfile(m['absolute_path'])
                    ]

            # 盘符变更检测
            changed_entries = _detect_replaced_files(session, all_files, current_rels & db_rels)
            if changed_entries:
                from services.metadata import extract_metadata_batch
                from models.file_info import sync_metadata_to_db
                changed_meta = extract_metadata_batch(changed_entries)
                sync_metadata_to_db(changed_meta, preserve_existing_dimensions=False)
                if generate_artifacts:
                    thumbnail_result = _generate_thumbnails_in_batches(
                        changed_meta, overwrite=True,
                    )
                    if thumbnail_result.get('status') == 'failed':
                        raise RuntimeError(
                            "替换文件缩略图阶段失败: %s" % thumbnail_result.get('error_summary')
                        )
                    if thumbnail_result.get('status') == 'partial':
                        logger.warning("替换文件缩略图部分失败: %s", thumbnail_result)
                # sync_metadata_to_db uses its own committed connection.  The
                # long-lived scan session may still hold a pre-update SQLite
                # snapshot, so resolve IDs through a fresh read transaction.
                lookup_session = get_session()
                try:
                    changed_rels = [entry.get('relative_path') for entry in changed_entries]
                    changed_file_ids = []
                    for chunk in _chunked(changed_rels, _CHUNK_SIZE):
                        changed_file_ids.extend(
                            int(row.id)
                            for row in lookup_session.query(File.id).filter(
                                File.relative_path.in_(chunk)
                            ).all()
                        )
                finally:
                    lookup_session.close()

            existing_rels = current_rels & db_rels
            if existing_rels:
                sample = session.query(File.absolute_path).first()
                norm_source_prefix = os.path.normcase(os.path.normpath(SOURCE_DIR)).rstrip('\\/')
                if (
                    sample
                    and sample.absolute_path
                    and not os.path.normcase(os.path.normpath(sample.absolute_path)).startswith(norm_source_prefix)
                ):
                    logger.info("检测到盘符变更，更新 %d 条文件的 absolute_path...", len(existing_rels))
                    existing_file_list = [f for f in all_files if f['relative_path'] in existing_rels]
                    if existing_file_list:
                        from services.metadata import extract_metadata_batch
                        from models.file_info import sync_metadata_to_db
                        metadata_list = extract_metadata_batch(existing_file_list)
                        sync_metadata_to_db(
                            metadata_list, record_directory_changes=False
                        )
                        logger.info("盘符迁移完成: %d 条 absolute_path 已更新", len(existing_file_list))

        finally:
            session.close()

    if new_rels or changed_file_ids:
        try:
            from models.database import update_fts_for_files

            fts_ids = set(changed_file_ids)
            if new_rels:
                lookup_session = get_session()
                try:
                    for chunk in _chunked(sorted(new_rels), _CHUNK_SIZE):
                        for (fid,) in lookup_session.query(File.id).filter(
                            File.relative_path.in_(chunk)
                        ).all():
                            fts_ids.add(int(fid))
                finally:
                    lookup_session.close()
            if fts_ids:
                update_fts_for_files(sorted(fts_ids))
        except Exception as exc:
            logger.warning("扫描后增量更新 FTS5 索引失败（非致命）: %s", exc)

    if deleted_ids or changed_file_ids or new_rels:
        try:
            from services import tag_directory_index

            result = tag_directory_index.schedule_after_file_change(
                file_ids=tuple(sorted(set(deleted_ids + changed_file_ids))),
                wait=False,
            )
            logger.info(
                "tag directory index scheduled after file scan: %s",
                result.get('status', 'unknown'),
            )
        except Exception as exc:
            logger.warning("tag directory index scan notification failed: %s", exc)

    try:
        from services import tag_directory_index
        tag_directory_index.ensure_index_background(
            reason="scan-complete", scan_complete=True
        )
    except Exception as exc:
        logger.warning("tag directory index reconcile after scan failed: %s", exc)

    logger.info("增量更新完成")
    return {
        'new_count': len(new_rels),
        'deleted_count': len(deleted_rels),
        'changed_count': len(changed_entries),
    }


def _update_image_search_index(new_image_paths, has_deletions):
    """更新以图搜图索引。有删除→全量重建，仅新增→增量追加"""
    try:
        from services.image_search import get_search_engine

        engine = get_search_engine()
        if not engine._initialized:
            engine.initialize()

        if has_deletions:
            logger.info("检测到文件删除，全量重建以图搜图索引...")
            _build_image_search_index()
        elif new_image_paths:
            logger.info("增量更新以图搜图索引: %d 张新图片", len(new_image_paths))
            engine.incremental_update(new_image_paths)

    except Exception as e:
        logger.error("以图搜图索引更新失败（非致命）: %s", e)


def submit_first_scan_if_empty():
    """空库首次启动自动登记：经 CLI command center 提交与网页扫描按钮完全相同的 scan 任务。

    仅在 files 表为空时触发（新建库）；登记元数据，不生成缩略图。
    返回任务提交状态字符串：skipped / started / already_running / ...
    """
    if not needs_initial_scan():
        return "skipped"

    from services import cli_command_center

    return cli_command_center.start_task("scan", ["task", "scan"]).get("status", "unknown")
