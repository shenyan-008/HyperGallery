"""
文件树路由（预计算 folders 表 + 内存缓存 → 即点即有）

专业图库管理器的标准方案：
1. 扫描时预计算每个文件夹的递归文件数，存入 folders 表
2. file_tree API 直接等值查询 parent_path（有索引）→ 微秒级响应
3. 内存缓存叠加 → 连数据库都不需要查
4. folders 表为空时（首次启动），降级为 GROUP BY 查询
"""
import os
import asyncio
from collections import OrderedDict
import logging
import time
from fastapi import APIRouter, HTTPException, Query, Response
from sqlalchemy import text

from config import SOURCE_DIR
from models.database import get_db
from services.security import safe_join, db_path_sep, normalize_db_relpath
from services.guest_access import (
    canonicalize_relpath,
    folder_node_visibility,
    get_allowed_tag_file_ids,
    get_current_guest_policy,
    guest_cache_scope_prefix,
    is_tag_key_allowed_for_guest,
    raw_sql_folder_condition,
)

logger = logging.getLogger(__name__)

file_tree_router = APIRouter(prefix="/api", tags=["file_tree"])


# ──────── 内存缓存（LRU 上限；不缓存空结果避免首次扫描前永久锁空） ────────
_tree_cache: OrderedDict[str, tuple[list, float]] = OrderedDict()
_TREE_CACHE_LIMIT = 512
TREE_CACHE_TTL = 600  # 10 分钟


def _normalize_tree_path(path: str) -> str:
    return normalize_db_relpath(path)


def _escape_like(value: str) -> str:
    return value.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')


def _tree_cache_get(key: str):
    cached = _tree_cache.get(key)
    if cached is None:
        return None
    nodes, ts = cached
    if time.time() - ts < TREE_CACHE_TTL:
        _tree_cache.move_to_end(key)
        return nodes
    _tree_cache.pop(key, None)
    return None


def _tree_cache_put(key: str, nodes: list) -> None:
    if not nodes:
        # Never cache empty [] so fresh startup before first scan doesn't stick empty.
        return
    _tree_cache[key] = (nodes, time.time())
    _tree_cache.move_to_end(key)
    while len(_tree_cache) > _TREE_CACHE_LIMIT:
        _tree_cache.popitem(last=False)


def invalidate_tree_cache():
    """清除文件树缓存（扫描/更新后调用）"""
    _tree_cache.clear()
    logger.info("文件树缓存已清除")


# ──────── folders 表就绪标志 ────────
_folders_table_ready = False


def set_folders_ready(ready: bool = True):
    """标记 folders 表已构建完成"""
    global _folders_table_ready
    _folders_table_ready = ready


# ──────── 主 API ────────

async def _scoped_folder_file_count(folder_path: str, policy) -> int:
    """Compute exact file count for a folder node intersected with guest's folder & tag scope."""
    always_empty, folder_sql, folder_params = raw_sql_folder_condition(policy, folder_path)
    if always_empty:
        return 0
    tag_ids = await asyncio.to_thread(get_allowed_tag_file_ids, policy)
    if tag_ids is not None and not tag_ids:
        return 0

    where_parts = ["is_excluded = 0"]
    params: dict = {}
    if folder_sql:
        # Convert ? placeholders to named parameters for SQLAlchemy text()
        idx_box = [0]
        parts_sql = []
        for ch in folder_sql:
            if ch == "?":
                k = f"p{idx_box[0]}"
                params[k] = folder_params[idx_box[0]]
                idx_box[0] += 1
                parts_sql.append(f":{k}")
            else:
                parts_sql.append(ch)
        where_parts.append("".join(parts_sql))

    where_sql = " AND ".join(where_parts)
    async with get_db() as session:
        if tag_ids is None:
            row = await session.execute(text(f"SELECT COUNT(*) FROM files WHERE {where_sql}"), params)
            return int(row.scalar() or 0)
        total = 0
        id_list = list(tag_ids)
        for start in range(0, len(id_list), 500):
            chunk = id_list[start:start + 500]
            ph_keys = [f"id{i}" for i in range(len(chunk))]
            chunk_params = dict(params)
            for k, val in zip(ph_keys, chunk):
                chunk_params[k] = int(val)
            in_sql = ",".join(f":{k}" for k in ph_keys)
            row = await session.execute(
                text(f"SELECT COUNT(*) FROM files WHERE {where_sql} AND id IN ({in_sql})"),
                chunk_params,
            )
            total += int(row.scalar() or 0)
        return total


async def _filter_nodes_for_guest(nodes: list, policy) -> list:
    if policy is None:
        return nodes
    filtered = []
    for node in nodes:
        node_path = str((node.get("data") or {}).get("path") or node.get("id") or "")
        visible, fully_allowed = folder_node_visibility(policy, node_path)
        if not visible:
            continue
        cloned = dict(node)
        cloned["data"] = dict(node.get("data") or {})
        name = cloned["data"].get("name") or node_path.replace("\\", "/").rsplit("/", 1)[-1]
        if not fully_allowed or policy.has_tag_restriction:
            cnt = await _scoped_folder_file_count(node_path, policy)
            if policy.has_tag_restriction and cnt == 0:
                continue
            cloned["data"]["file_count"] = cnt
            cloned["text"] = f"{name} ({cnt})"
            if not fully_allowed:
                cloned["children"] = True
        filtered.append(cloned)
    return filtered


@file_tree_router.get("/file_tree")
async def get_file_tree(path: str = Query('')):
    """文件目录树 API（预计算查询 + 内存缓存 → 即点即有）"""
    # 1. 路径安全校验（在归一化前校验，阻止 .. 越权）
    if path:
        safe_join(SOURCE_DIR, path)
    norm_path = _normalize_tree_path(path)
    policy = get_current_guest_policy()

    if policy is not None and policy.has_folder_restriction:
        visible, _ = folder_node_visibility(policy, norm_path)
        if not visible:
            return []

    cache_key = guest_cache_scope_prefix(policy) + norm_path

    # 2. 内存缓存命中 → 微秒级
    cached = _tree_cache_get(cache_key)
    if cached is not None:
        return cached

    # 3. 选择查询策略
    if _folders_table_ready:
        nodes = await _query_folders_table(norm_path)
    else:
        nodes = await _query_fallback(norm_path)

    if policy is not None and (policy.has_folder_restriction or policy.has_tag_restriction):
        nodes = await _filter_nodes_for_guest(nodes, policy)

    # 4. 仅非空结果写入缓存
    _tree_cache_put(cache_key, nodes)
    return nodes


@file_tree_router.get("/tag_file_tree")
async def get_tag_file_tree(
    tag: str = Query(...),
    path: str = '',
    timeline: str = '',
    file_type: str = '',
    extensions: str = '',
    wd_min: str = '0.75',
    ram_min: str = '0.75',
    scene_top_k: str = '5',
    response: Response = None,
):
    """Return one bounded level of the directories matching a tag."""
    from routes.tags import _tag_filter_policy
    from services.tag_aggregate import TagAggregateConfigurationError, TagViewChanging
    from services.tag_query import build_tag_query_spec, get_tag_directory_children

    policy_guest = get_current_guest_policy()
    if policy_guest is not None and not is_tag_key_allowed_for_guest(policy_guest, tag):
        raise HTTPException(status_code=403, detail="访客无权访问该标签")

    db_sep = db_path_sep()
    normalized_path = normalize_db_relpath(path, sep=db_sep)
    host_norm_path = (path or '').replace('/', os.sep).replace('\\', os.sep).rstrip(os.sep)
    if policy_guest is not None and policy_guest.has_folder_restriction:
        vis, _ = folder_node_visibility(policy_guest, normalized_path)
        if not vis:
            return []
    try:
        if normalized_path:
            safe_join(SOURCE_DIR, normalized_path)
        policy = _tag_filter_policy(wd_min, ram_min, scene_top_k)
        spec = build_tag_query_spec(
            tag,
            policy,
            timeline=timeline,
            file_type=file_type,
            extensions=extensions,
            allowed_folders_restricted=bool(policy_guest and policy_guest.has_folder_restriction),
            allowed_folders=(policy_guest.allowed_folders if policy_guest and policy_guest.has_folder_restriction else ()),
        )
        rows, token, cached = await get_tag_directory_children(
            spec, parent_path=host_norm_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TagViewChanging as exc:
        raise HTTPException(status_code=503, detail="tag_view_changing") from exc
    except TagAggregateConfigurationError as exc:
        raise HTTPException(status_code=503, detail="tag_aggregate_unavailable") from exc

    if response is not None:
        response.headers["X-Tag-Directory-Source"] = (
            "index" if getattr(token, "persistent", False) else "live"
        )
        response.headers["X-Tag-Directory-Cache"] = "hit" if cached else "miss"

    nodes = []
    for name, file_count, has_children in rows:
        path_value = f"{normalized_path}{db_sep}{name}" if normalized_path else name
        if policy_guest is not None and policy_guest.has_folder_restriction:
            vis, _ = folder_node_visibility(policy_guest, path_value)
            if not vis:
                continue
        nodes.append({
            'id': path_value,
            'text': f'{name} ({file_count})',
            'children': bool(has_children),
            'icon': 'jstree-folder',
            'a_attr': {'title': path_value},
            'data': {
                'name': name,
                'path': path_value,
                'file_count': file_count,
            },
        })
    return nodes


@file_tree_router.get("/tag_directory_index/status")
async def get_tag_directory_index_status():
    """Read the optional persistent tag-directory index status.

    This endpoint never starts a backfill.  A missing or stale index is a
    normal state before the separately approved production backfill; callers
    continue to use the bounded live-query fallback in that case.
    """
    from services import tag_directory_index

    return tag_directory_index.status()


async def _query_folders_table(path: str) -> list:
    """
    快速路径：查预计算的 folders 表。
    SELECT ... WHERE parent_path = :path → 索引等值查询 → 微秒级。
    """
    async with get_db() as session:
        result = await session.execute(text("""
            SELECT path, name, file_count, has_children
            FROM folders
            WHERE parent_path = :parent
            ORDER BY name
        """), {'parent': path})
        rows = result.fetchall()

    return [{
        'id': row[0],
        'text': f'{row[1]} ({row[2]})',
        'children': bool(row[3]),
        'icon': 'jstree-folder',
        'a_attr': {'title': row[0]},
        'data': {
            'name': row[1],
            'path': row[0],
            'file_count': row[2],
        }
    } for row in rows]


async def _query_fallback(path: str) -> list:
    """
    降级路径：folders 表未就绪时使用（首次启动）。
    文件系统扫描 + GROUP BY 查询，比原始 N×SUM(CASE) 仍快很多。
    """
    norm_path = _normalize_tree_path(path)
    abs_dir = safe_join(SOURCE_DIR, norm_path) if norm_path else SOURCE_DIR
    if not os.path.isdir(abs_dir):
        return []

    child_dirs, child_has_sub = await asyncio.to_thread(_scan_dirs, abs_dir)
    if not child_dirs:
        return []

    alt_sep = '/' if os.sep == '\\' else '\\'
    async with get_db() as session:
        prefix = (norm_path + os.sep) if norm_path else ''
        pattern = f'{_escape_like(prefix)}%'
        prefix_len = len(prefix)

        result = await session.execute(text("""
            WITH norm_files AS (
                SELECT REPLACE(relative_path, :alt_sep, :sep) AS rel_path
                FROM files
                WHERE is_excluded = 0
            )
            SELECT
                SUBSTR(rel_path, :prefix_len + 1,
                    CASE
                        WHEN INSTR(SUBSTR(rel_path, :prefix_len + 1), :sep) > 0
                        THEN INSTR(SUBSTR(rel_path, :prefix_len + 1), :sep) - 1
                        ELSE LENGTH(rel_path) - :prefix_len
                    END
                ) AS child_name,
                COUNT(*) AS cnt
            FROM norm_files
            WHERE rel_path LIKE :pattern ESCAPE '\\'
            GROUP BY child_name
        """), {
            'prefix_len': prefix_len,
            'sep': os.sep,
            'alt_sep': alt_sep,
            'pattern': pattern,
        })
        counts_map = {row[0]: row[1] for row in result.fetchall()}

    nodes = []
    for entry in child_dirs:
        file_count = counts_map.get(entry, 0)
        path_val = os.path.join(norm_path, entry) if norm_path else entry
        nodes.append({
            'id': path_val,
            'text': f'{entry} ({file_count})',
            'children': child_has_sub.get(entry, False),
            'icon': 'jstree-folder',
            'a_attr': {'title': path_val},
            'data': {
                'name': entry,
                'path': path_val,
                'file_count': file_count,
            }
        })
    return nodes


def _scan_dirs(abs_dir: str):
    """文件系统扫描（线程池执行，避免 HDD 阻塞）"""
    child_dirs = []
    child_has_sub = {}
    try:
        entries = sorted(os.listdir(abs_dir))
    except PermissionError:
        return [], {}

    for entry in entries:
        entry_path = os.path.join(abs_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        child_dirs.append(entry)
        try:
            child_has_sub[entry] = any(
                os.path.isdir(os.path.join(entry_path, sub))
                for sub in os.listdir(entry_path)
            )
        except PermissionError:
            child_has_sub[entry] = False

    return child_dirs, child_has_sub


# ──────── 启动预热 ────────

async def prewarm_tree_cache():
    """
    启动时后台预热：重建 folders 表 → 缓存根目录。
    如果 folders 表已有数据（上次启动已建好），直接标记就绪并缓存。
    """
    try:
        # 检查 folders 表是否已有数据
        async with get_db() as session:
            count = (await session.execute(text("SELECT COUNT(*) FROM folders"))).scalar()

        if count > 0:
            # 上次已构建，直接可用
            set_folders_ready(True)
            logger.info("文件夹统计表已就绪 (%d 条记录)，跳过重建", count)
        else:
            # 首次启动或扫描后清空，需要重建
            logger.info("开始重建文件夹统计表...")
            from models.database import rebuild_folder_table
            await asyncio.to_thread(rebuild_folder_table)
            async with get_db() as session:
                rebuilt_count = int(
                    (await session.execute(text("SELECT COUNT(*) FROM folders"))).scalar() or 0
                )
            if rebuilt_count > 0:
                set_folders_ready(True)
                logger.info("文件夹统计表就绪 (%d 条记录)", rebuilt_count)
            else:
                set_folders_ready(False)
                logger.info("文件夹统计表为空（等待首次扫描完成），保持降级查询")

        # 预热根目录缓存（空结果不会写入缓存）
        t0 = time.time()
        await get_file_tree(path='')
        logger.info("文件树根目录缓存预热完成: %.1f 秒", time.time() - t0)

    except Exception as e:
        logger.warning("文件树预热失败（不影响正常使用，将用降级查询）: %s", e)
