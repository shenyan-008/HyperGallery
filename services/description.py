"""
描述文件管理服务

描述文件存储结构严格镜像 SOURCE_DIR 的目录结构：
    SOURCE_DIR/套图A/子目录/image.jpg
    → DESCRIPTION_DIR/套图A/子目录/image.jpg_2026_03_21_22_39_44.txt

索引 key 格式: "子目录/源文件名"（与 relative_path 的目录+文件名一致）
"""
import os
import logging
import re
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Dict, List

from config import DESCRIPTION_DIR
from services import metadata
from services.task_control import check_cancelled

logger = logging.getLogger(__name__)
_DESCRIPTION_IO_WORKERS = 8
_DESCRIPTION_IO_WINDOW = 2 * _DESCRIPTION_IO_WORKERS


def _ordered_io_futures(executor, function, items):
    """Bound read-ahead even on Python versions where executor.map is eager."""
    pending = deque()
    try:
        for key, item in items:
            pending.append((key, executor.submit(function, item)))
            if len(pending) >= _DESCRIPTION_IO_WINDOW:
                yield pending.popleft()
    except Exception:
        # A later input error must not overtake earlier submitted work.
        yield from pending
        raise
    yield from pending


def _build_description_index(*, cancel_event=None) -> Dict[str, str]:
    """
    递归扫描描述目录及其子目录，构建描述索引。

    Key = "子目录/源文件名"，与 SOURCE_DIR 的 relative_path 对齐。
    例如：DESCRIPTION_DIR/套图A/image.jpg_2026_03_21_22_39_44.txt
        → key = "套图A/image.jpg"

    不同子目录下的同名文件不会冲突。
    每个 key 只保留最新的（按修改时间）描述文件路径。
    """
    if not os.path.exists(DESCRIPTION_DIR):
        return {}

    groups: Dict[str, List[str]] = defaultdict(list)
    pattern = re.compile(r'^(.+?)_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.txt$')
    desc_dir_norm = os.path.normpath(DESCRIPTION_DIR)

    for root, _dirs, filenames in os.walk(DESCRIPTION_DIR):
        check_cancelled(cancel_event)
        rel_subdir = os.path.relpath(root, desc_dir_norm)
        if rel_subdir == '.':
            rel_subdir = ''

        for fname in filenames:
            check_cancelled(cancel_event)
            if not fname.endswith('.txt'):
                continue
            m = pattern.match(fname)
            if m:
                source_name = m.group(1)
                if rel_subdir:
                    key = os.path.join(rel_subdir, source_name).replace('\\', '/')
                else:
                    key = source_name
                groups[key].append(os.path.join(root, fname))

    index = {key: paths[0] for key, paths in groups.items()}
    duplicates = (
        ((key, path), path)
        for key, paths in groups.items() if len(paths) > 1
        for path in paths
    )
    previous_key = None
    best_mtime = None
    with ThreadPoolExecutor(max_workers=_DESCRIPTION_IO_WORKERS, thread_name_prefix="description-io") as pool:
        for (key, path), mtime_future in _ordered_io_futures(pool, os.path.getmtime, duplicates):
            check_cancelled(cancel_event)
            mtime = mtime_future.result()
            # Strict comparison preserves the first encountered path on ties, like max().
            if key != previous_key or mtime > best_mtime:
                index[key] = path
                best_mtime = mtime
            previous_key = key

    return index


def find_description_file(source_filename: str,
                          relative_path: str = '') -> Optional[str]:
    """
    单文件查找描述文件（非批量场景）。

    在 DESCRIPTION_DIR 的对应子目录中查找 源文件名_时间戳.txt。
    例：relative_path="套图A/Image.jpg"
      → 搜索 DESCRIPTION_DIR/套图A/Image.jpg_*.txt

    多个描述文件取最新的。
    """
    import glob

    if not os.path.exists(DESCRIPTION_DIR):
        return None

    if relative_path:
        rel_dir = os.path.normpath(os.path.dirname(relative_path))
        if rel_dir == '.':
            rel_dir = ''
        search_dir = os.path.join(DESCRIPTION_DIR, rel_dir) if rel_dir else DESCRIPTION_DIR
    else:
        search_dir = DESCRIPTION_DIR

    escaped_dir = glob.escape(search_dir)
    escaped_name = glob.escape(source_filename)
    matches = glob.glob(
        os.path.join(escaped_dir, f"{escaped_name}_*.txt")
    )

    if not matches:
        return None

    return max(matches, key=os.path.getmtime)


def read_description_content(description_path: str) -> str:
    """读取描述文件内容"""
    if not description_path or not os.path.exists(description_path):
        return ''

    try:
        with open(description_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except Exception as e:
        logger.debug("读取描述文件失败: %s -> %s", description_path, e)
        return ''


def _description_jobs(file_records, desc_index):
    # Only pass paths/strings to the I/O workers, never SQLAlchemy records.
    for record in file_records:
        if desc_index is None:
            yield record.id, (None, record.filename, record.relative_path or '')
            continue

        rel_dir = os.path.dirname(record.relative_path) if record.relative_path else ''
        if rel_dir:
            lookup_key = (rel_dir + '/' + record.filename).replace('\\', '/')
        else:
            lookup_key = record.filename
        desc_path = desc_index.get(lookup_key)
        if desc_path:
            yield record.id, (desc_path, None, None)


def _locate_and_hash_description(job):
    desc_path, filename, relative_path = job
    if desc_path is None:
        desc_path = find_description_file(filename, relative_path=relative_path)
    return desc_path, metadata.compute_sha512(desc_path) if desc_path else ''


def _ordered_changed_reads(pool, desc_session, description_model, hashed_sidecars):
    pending = {}
    try:
        for file_id, hashed in hashed_sidecars:
            desc_path, desc_sha = hashed.result()
            if not desc_path:
                continue

            # A repeated ID must see any earlier update for that ID before comparing SHA.
            while file_id in pending:
                yield pending.pop(next(iter(pending)))
            existing = desc_session.query(description_model).filter_by(file_id=file_id).first()
            if existing and existing.sha512 == desc_sha:
                continue

            content = pool.submit(read_description_content, desc_path)
            pending[file_id] = (file_id, desc_path, desc_sha, existing, content)
            if len(pending) >= _DESCRIPTION_IO_WINDOW:
                yield pending.pop(next(iter(pending)))
    except Exception:
        # Finish consuming the preceding records before the caller rolls back this batch.
        yield from pending.values()
        raise
    yield from pending.values()


def load_descriptions_for_files(session, file_records: list, desc_index: dict = None, *, cancel_event=None):
    """
    批量加载文件描述到 descriptions.db。

    参数:
        session: 保留的 files.db 会话参数；工作线程不接触任何会话
        file_records: 文件记录列表
        desc_index: 预构建的描述索引字典 {子目录/源文件名: 描述文件路径}
                    如果为 None，则对每个文件单独 glob 查找（慢）

    返回: (更新数量, 更新的 file_id 列表)，仍按输入顺序返回
    """
    from models.database import get_desc_session, FileDescription

    desc_session = get_desc_session()
    updated = 0
    updated_ids = []
    pool = None
    try:
        pool = ThreadPoolExecutor(max_workers=_DESCRIPTION_IO_WORKERS, thread_name_prefix="description-io")
        jobs = _description_jobs(file_records, desc_index)
        hashed_sidecars = _ordered_io_futures(pool, _locate_and_hash_description, jobs)
        for file_id, desc_path, desc_sha, existing, content_future in _ordered_changed_reads(
            pool, desc_session, FileDescription, hashed_sidecars,
        ):
            check_cancelled(cancel_event)
            content = content_future.result()
            if content:
                if not existing:
                    existing = FileDescription(file_id=file_id)
                    desc_session.add(existing)
                existing.content = content
                existing.sha512 = desc_sha
                existing.source_file = desc_path
                existing.source_filename = os.path.basename(desc_path)
                updated += 1
                updated_ids.append(file_id)

        check_cancelled(cancel_event)
        if updated > 0:
            desc_session.commit()
            logger.info("已更新 %d 个文件的描述", updated)

    except Exception:
        desc_session.rollback()
        raise
    finally:
        try:
            desc_session.close()
        finally:
            if pool is not None:
                # On failure release the transaction before waiting for already-running I/O.
                pool.shutdown(wait=True, cancel_futures=True)

    return updated, updated_ids
