import os
import logging
from typing import List, Dict, Optional
from datetime import datetime

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

# Delta Lake schema 定义
DELTA_SCHEMA = pa.schema([
    pa.field('absolute_path', pa.string()),
    pa.field('relative_path', pa.string()),
    pa.field('filename', pa.string()),
    pa.field('extension', pa.string()),
    pa.field('size', pa.int64()),
    pa.field('file_sha512', pa.string()),
    pa.field('width', pa.int32()),
    pa.field('height', pa.int32()),
    pa.field('resolution', pa.int64()),
    pa.field('created_time', pa.timestamp('us')),
    pa.field('modified_time', pa.timestamp('us')),
    pa.field('file_type', pa.string()),
])


def metadata_list_to_table(metadata_list: List[Dict]) -> pa.Table:
    """将元数据字典列表转换为 PyArrow Table"""
    if not metadata_list:
        return pa.table({
            'absolute_path': pa.array([], type=pa.string()),
            'relative_path': pa.array([], type=pa.string()),
            'filename': pa.array([], type=pa.string()),
            'extension': pa.array([], type=pa.string()),
            'size': pa.array([], type=pa.int64()),
            'file_sha512': pa.array([], type=pa.string()),
            'width': pa.array([], type=pa.int32()),
            'height': pa.array([], type=pa.int32()),
            'resolution': pa.array([], type=pa.int64()),
            'created_time': pa.array([], type=pa.timestamp('us')),
            'modified_time': pa.array([], type=pa.timestamp('us')),
            'file_type': pa.array([], type=pa.string()),
        })

    columns = {
        'absolute_path': [],
        'relative_path': [],
        'filename': [],
        'extension': [],
        'size': [],
        'file_sha512': [],
        'width': [],
        'height': [],
        'resolution': [],
        'created_time': [],
        'modified_time': [],
        'file_type': [],
    }

    for m in metadata_list:
        columns['absolute_path'].append(m.get('absolute_path', ''))
        columns['relative_path'].append(m.get('relative_path', ''))
        columns['filename'].append(m.get('filename', ''))
        columns['extension'].append(m.get('extension', ''))
        columns['size'].append(m.get('size', 0))
        columns['file_sha512'].append(m.get('file_sha512', ''))
        columns['width'].append(m.get('width', 0))
        columns['height'].append(m.get('height', 0))
        columns['resolution'].append(m.get('resolution', 0))
        columns['created_time'].append(m.get('created_time'))
        columns['modified_time'].append(m.get('modified_time'))
        columns['file_type'].append(m.get('file_type', ''))

    return pa.table(columns, schema=DELTA_SCHEMA)


def write_to_delta_lake(metadata_list: List[Dict], delta_path: str,
                        mode: str = 'overwrite') -> bool:
    """
    将元数据写入 Delta Lake。

    参数:
        metadata_list: 元数据字典列表
        delta_path: Delta Lake 目录路径
        mode: 'overwrite' 覆盖 / 'append' 追加
    返回:
        是否成功
    """
    try:
        from deltalake import write_deltalake

        os.makedirs(delta_path, exist_ok=True)
        table = metadata_list_to_table(metadata_list)

        write_deltalake(delta_path, table, mode=mode)
        logger.info("Delta Lake 写入成功，共 %d 条记录，模式: %s",
                     len(metadata_list), mode)
        return True
    except Exception as e:
        logger.error("Delta Lake 写入失败: %s", e)
        return False


def read_from_delta_lake(delta_path: str) -> Optional[List[Dict]]:
    """
    从 Delta Lake 读取元数据。

    返回: 元数据字典列表，失败返回 None
    """
    try:
        from deltalake import DeltaTable

        if not os.path.exists(delta_path):
            logger.info("Delta Lake 目录不存在: %s", delta_path)
            return None

        dt = DeltaTable(delta_path)
        df = dt.to_pandas()

        records = df.to_dict('records')
        logger.info("从 Delta Lake 读取 %d 条记录", len(records))
        return records
    except Exception as e:
        logger.error("Delta Lake 读取失败: %s", e)
        return None


def sync_metadata_to_db(
    metadata_list: List[Dict], *, record_directory_changes: bool = True,
    preserve_existing_dimensions: bool = True,
):
    """
    将元数据同步到 SQLite 数据库（批量 upsert）。

    优化：使用 INSERT ... ON CONFLICT DO UPDATE 批量原生 SQL，
    替代逐条 session.query().filter_by().first() + INSERT/UPDATE。

    重要：使用 ON CONFLICT(relative_path) DO UPDATE 而非 INSERT OR REPLACE，
    确保 id 不变，不破坏 file_tags、faces、files_fts 等外键关系。
    盘符变更时（G: → K:）自动更新 absolute_path，元数据完整保留。

    性能提升：百万条从逐条 ORM 操作变为批量原生 SQL，快 50-100 倍。
    """
    from models.database import get_engine
    from sqlalchemy import bindparam
    from services.file_directory_ledger import (
        ensure_schema as ensure_file_directory_schema,
        record_file_directory_change,
    )

    if not metadata_list:
        return

    engine = get_engine()
    total = len(metadata_list)
    batch_size = 2000  # 批量更大，减少 commit 频率
    inserted = 0

    # 普通扫描的 0×0 仅表示“本次没有读取尺寸”，不能覆盖已有尺寸。
    # 被替换文件由调用方显式传 preserve_existing_dimensions=False。
    if preserve_existing_dimensions:
        dimension_updates = """
                        width = CASE
                            WHEN excluded.width > 0 AND excluded.height > 0
                            THEN excluded.width ELSE files.width END,
                        height = CASE
                            WHEN excluded.width > 0 AND excluded.height > 0
                            THEN excluded.height ELSE files.height END,
                        resolution = CASE
                            WHEN excluded.width > 0 AND excluded.height > 0
                            THEN excluded.resolution ELSE files.resolution END,
        """
    else:
        dimension_updates = """
                        width = excluded.width,
                        height = excluded.height,
                        resolution = excluded.resolution,
        """

    # Every supported directory-relevant write is recorded, including the
    # first scan.  A full build seeds its cursor at the committed generation,
    # so this history does not need to be replayed after publication.
    track_directory = bool(record_directory_changes)
    # 批量导入前的临时 PRAGMA 优化
    with engine.connect() as conn:
        from sqlalchemy import text

        if track_directory:
            ensure_file_directory_schema(conn)
            conn.commit()

        # 保存旧设置
        old_sync = conn.execute(text("PRAGMA synchronous")).scalar()

        # 批量导入模式：始终使用 NORMAL 防止崩溃/断电导致库损坏（禁止 synchronous=OFF）
        from services.memory_guard import get_sqlite_memory_profile
        _sql_prof = get_sqlite_memory_profile()
        conn.execute(text("PRAGMA synchronous = NORMAL"))
        conn.execute(text("PRAGMA temp_store = MEMORY"))
        conn.execute(text(f"PRAGMA cache_size = {int(_sql_prof['file_info_cache_kb'])}"))

        try:
            for i in range(0, total, batch_size):
                batch = metadata_list[i:i + batch_size]

                relative_paths = [m['relative_path'] for m in batch]
                before_directory_rows = {}
                if track_directory:
                    before_stmt = text(
                        "SELECT id,relative_path,file_type,extension,modified_time "
                        "FROM files WHERE relative_path IN :relative_paths"
                    ).bindparams(bindparam("relative_paths", expanding=True))
                    for start in range(0, len(relative_paths), 500):
                        chunk_paths = relative_paths[start:start + 500]
                        for row in conn.execute(
                            before_stmt, {"relative_paths": chunk_paths}
                        ).fetchall():
                            before_directory_rows[str(row[1])] = tuple(row)

                params_list = []
                for m in batch:
                    params_list.append({
                        'absolute_path': m['absolute_path'],
                        'relative_path': m['relative_path'],
                        'filename': m['filename'],
                        'extension': m['extension'],
                        'size': m.get('size', 0),
                        'file_sha512': m.get('file_sha512', ''),
                        'width': m.get('width', 0),
                        'height': m.get('height', 0),
                        'resolution': m.get('resolution', 0),
                        'created_time': m.get('created_time'),
                        'modified_time': m.get('modified_time'),
                        'file_type': m['file_type'],
                    })

                # INSERT ... ON CONFLICT DO UPDATE
                # relative_path 有 UNIQUE 约束，冲突时更新其他字段（含 absolute_path）
                # 盘符变更时（G: → K:）自动更新 absolute_path，id 不变，外键关系安全
                conn.execute(text(f"""
                    INSERT INTO files (
                        absolute_path, relative_path, filename, extension,
                        size, file_sha512, width, height, resolution,
                        created_time, modified_time, file_type
                    ) VALUES (
                        :absolute_path, :relative_path, :filename, :extension,
                        :size, :file_sha512, :width, :height, :resolution,
                        :created_time, :modified_time, :file_type
                    )
                    ON CONFLICT(relative_path) DO UPDATE SET
                        absolute_path = excluded.absolute_path,
                        filename = excluded.filename,
                        extension = excluded.extension,
                        size = excluded.size,
                        file_sha512 = CASE
                            WHEN excluded.file_sha512 = '' THEN files.file_sha512
                            ELSE excluded.file_sha512
                        END,
                        {dimension_updates}
                        created_time = excluded.created_time,
                        modified_time = excluded.modified_time,
                        file_type = excluded.file_type
                """), params_list)

                if track_directory:
                    after_stmt = text(
                        "SELECT id,relative_path,file_type,extension,modified_time "
                        "FROM files WHERE relative_path IN :relative_paths"
                    ).bindparams(bindparam("relative_paths", expanding=True))
                    after_directory_rows = {}
                    for start in range(0, len(relative_paths), 500):
                        chunk_paths = relative_paths[start:start + 500]
                        for row in conn.execute(
                            after_stmt, {"relative_paths": chunk_paths}
                        ).fetchall():
                            after_directory_rows[str(row[1])] = tuple(row)
                    changed_file_ids = [
                        int(row[0])
                        for path, row in after_directory_rows.items()
                        if before_directory_rows.get(path) != row
                    ]
                    if changed_file_ids:
                        record_file_directory_change(
                            conn, kind="upsert_files", file_ids=changed_file_ids
                        )

                conn.commit()
                inserted += len(batch)

                progress = min(i + batch_size, total)
                if progress % 50000 < batch_size or progress >= total:
                    pct = progress / total * 100 if total else 0
                    print(f"\r[数据库] 同步进度: {progress}/{total} ({pct:.1f}%)",
                          end='', flush=True)

            print()  # 换行结束原地刷新

        finally:
            # 恢复正常 PRAGMA
            restore_sync = int(old_sync) if old_sync is not None else 1
            if restore_sync == 0:
                restore_sync = 1  # Never restore to unsafe synchronous=OFF
            conn.execute(text(f"PRAGMA synchronous = {restore_sync}"))
            conn.execute(text("PRAGMA temp_store = DEFAULT"))
            conn.execute(text(f"PRAGMA cache_size = {int(_sql_prof['db_cache_kb'])}"))
            conn.commit()

    logger.info("数据库同步完成: %d 条（批量 upsert）", inserted)
