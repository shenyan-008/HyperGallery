# PURPOSE: Serve and mutate source-qualified tags through fenced snapshots. WHEN: Handle tag API requests. MAINTAIN: Keep writes source-bound and reads freshness-gated. DO NOT: Read a stale aggregate or emit generation-only writes.
"""标签路由（异步 + 批量计数 + 内存缓存）"""
import time as _time
import logging
import asyncio
import json as json_mod
from decimal import Decimal, InvalidOperation
from fastapi import APIRouter, HTTPException, Response, Header
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select, func, delete as sa_delete, distinct, text

from models.database import (
    get_db, File, get_tag_db, Tag, FileTag,
    TAG_QUERY_INDEX_NAME, TAG_QUERY_INDEX_COLUMNS,
)
from services.gallery_metadata import enrich_gallery_files_with_colors
from services import tag_hidden
from services import tag_stats
from services import view_cache
from services.tag_aggregate import (
    TagAggregateConfigurationError,
    TagFilterPolicy,
    TagViewChanging,
    read_tag_files_snapshot,
    read_tag_list_snapshot,
    read_tag_view_revision,
    tag_view_token_is_current,
)
from services.tag_catalog import CatalogMismatchError
from services.tag_localization import localized_tag_fields
from services.tag_store import (
    MODEL_TAG_SOURCES,
    TAG_STORE_SOURCES,
    format_tag_key,
    parse_tag_key,
    record_tag_store_change_async,
)

logger = logging.getLogger(__name__)

tags_router = APIRouter(prefix="/api", tags=["tags"])
_CHUNK_SIZE = 500


def _chunked(values, size: int = _CHUNK_SIZE):
    items = list(values)
    for start in range(0, len(items), size):
        yield items[start:start + size]

# ──────── 内存缓存 ────────
_tags_cache: dict[str, tuple[bytes, float, tuple[int, ...]]] = {}
TAGS_CACHE_TTL = 600  # 10 分钟

# Kept solely as a compatibility seam for callers/tests that explicitly replace
# the old snapshot reader.  Normal requests always use tag_stats' fast path.
_ORIGINAL_READ_TAG_LIST_SNAPSHOT = read_tag_list_snapshot

TAG_LIST_SQL = f"""
WITH distinct_files AS (
    SELECT tag_id, file_id
    FROM file_tags INDEXED BY {TAG_QUERY_INDEX_NAME}
    GROUP BY tag_id, file_id
), tag_counts AS (
    SELECT tag_id, COUNT(*) AS file_count
    FROM distinct_files
    GROUP BY tag_id
)
SELECT
    tags.id AS id,
    tags.name AS name,
    replace(tags.created_time, ' ', 'T') AS created_time,
    COALESCE(tag_counts.file_count, 0) AS file_count
FROM tags
LEFT JOIN tag_counts ON tag_counts.tag_id = tags.id
ORDER BY tags.name
"""
MODEL_TAG_LIST_SQL = f"""
WITH tag_counts AS (
    SELECT tag_id, COUNT(*) AS file_count
    FROM file_tags INDEXED BY {TAG_QUERY_INDEX_NAME}
    GROUP BY tag_id
)
SELECT
    tags.id AS id,
    tags.name AS name,
    replace(tags.created_time, ' ', 'T') AS created_time,
    COALESCE(tag_counts.file_count, 0) AS file_count
FROM tags
LEFT JOIN tag_counts ON tag_counts.tag_id = tags.id
ORDER BY tags.name
"""
TAG_QUERY_INDEX_INFO_SQL = f"PRAGMA index_info('{TAG_QUERY_INDEX_NAME}')"


def invalidate_tags_cache():
    """清除标签缓存（标签增删改后调用）"""
    _tags_cache.clear()


def _schedule_tag_stats_after_commit(source: str) -> None:
    """Queue derived statistics only after the source transaction has closed."""
    try:
        if tag_stats.is_enabled():
            result = tag_stats.schedule_after_tag_change(source)
            logger.info(
                "tag stats scheduled after %s write: %s",
                source, result.get("status", "unknown"),
            )
    except Exception as exc:
        # A derived refresh must never turn a successful tag mutation into a
        # failed HTTP response.
        logger.warning("tag stats scheduling failed after %s write: %s", source, exc)
    try:
        from services import tag_directory_index

        result = tag_directory_index.schedule_after_tag_task((source,), wait=False)
        logger.info(
            "tag directory index scheduled after %s write: %s",
            source, result.get("status", "unknown"),
        )
    except Exception as exc:
        # The optional derived index is allowed to be missing until the
        # separately approved backfill; never fail a successful tag mutation.
        logger.warning(
            "tag directory index scheduling failed after %s write: %s",
            source, exc,
        )


def _parse_confidence_filter(value: str, detail: str) -> int:
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise HTTPException(status_code=422, detail=detail) from None
    if (
        not parsed.is_finite()
        or parsed.as_tuple().exponent < -3
        or parsed < Decimal("0.50")
        or parsed > Decimal("1.00")
    ):
        raise HTTPException(status_code=422, detail=detail)
    return int(parsed * 1000)


def _parse_scene_top_k(value: str) -> int:
    raw = str(value)
    if not raw.isdigit():
        raise HTTPException(status_code=422, detail="invalid_scene_top_k")
    parsed = int(raw)
    if not 1 <= parsed <= 25:
        raise HTTPException(status_code=422, detail="invalid_scene_top_k")
    return parsed


def _tag_filter_policy(
    wd_min: str, ram_min: str, scene_top_k: str
) -> TagFilterPolicy:
    return TagFilterPolicy(
        wd_min_milli=_parse_confidence_filter(wd_min, "invalid_wd_min"),
        ram_min_milli=_parse_confidence_filter(ram_min, "invalid_ram_min"),
        scene_top_k=_parse_scene_top_k(scene_top_k),
    )


def _tag_files_query(file_ids):
    return (
        select(File)
        .where(File.is_excluded == 0, File.id.in_(file_ids))
        .order_by(File.modified_time.desc(), File.id.desc())
    )


def _sort_files_desc(files: list) -> list:
    """Sort File rows identically to ORDER BY modified_time DESC, id DESC (NULLs last)."""
    non_null = [item for item in files if item.modified_time is not None]
    nulls = [item for item in files if item.modified_time is None]
    non_null.sort(key=lambda item: (item.modified_time, item.id), reverse=True)
    nulls.sort(key=lambda item: item.id, reverse=True)
    return non_null + nulls


def _filter_tag_items_for_guest(items: list[dict], guest_policy, *, policy=None, strip_folder_counts: bool = True) -> list[dict]:
    from services.guest_access import get_effective_allowed_tags

    if guest_policy is None:
        return items
    allowed_set, hidden_set = get_effective_allowed_tags(guest_policy)
    out = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        tkey = str(raw.get("id") or "")
        if not tkey or tkey in hidden_set:
            continue
        if allowed_set is not None and tkey not in allowed_set:
            continue
        item = dict(raw)
        if strip_folder_counts and (guest_policy.has_folder_restriction or guest_policy.is_favorites_only_file_scope):
            if "file_count" in item:
                item["file_count"] = None
        out.append(item)
    return out


async def _fill_scoped_tag_counts_if_small(items: list[dict], guest_policy, policy) -> list[dict]:
    """For guests with explicit small tag whitelist + folder scope, compute exact scoped counts."""
    if guest_policy is None or not guest_policy.has_folder_restriction or not guest_policy.has_tag_restriction:
        return items
    if not items or len(items) > 60:
        return items
    from services.tag_query import build_tag_query_spec, get_tag_total

    filled = []
    for item in items:
        cloned = dict(item)
        tkey = str(cloned.get("id") or "")
        try:
            spec = build_tag_query_spec(
                tkey,
                policy,
                allowed_folders_restricted=True,
                allowed_folders=guest_policy.allowed_folders,
            )
            total, _tok, _cached = await get_tag_total(spec)
            cloned["file_count"] = int(total)
        except Exception:
            cloned["file_count"] = None
        filled.append(cloned)
    return filled


async def _legacy_get_all_tags(
    lang: str = "zh",
    wd_min: str = "0.75",
    ram_min: str = "0.75",
    scene_top_k: str = "5",
):
    """Pre-stats compatibility implementation for explicitly patched callers."""
    from services.guest_access import get_current_guest_policy, guest_cache_scope_prefix

    if lang not in {"zh", "en"}:
        raise HTTPException(status_code=400, detail="invalid_language")
    policy = _tag_filter_policy(wd_min, ram_min, scene_top_k)
    guest_policy = get_current_guest_policy()
    cache_key = (
        f"{guest_cache_scope_prefix(guest_policy)}_all_:{lang}:{policy.wd_min_milli}:"
        f"{policy.ram_min_milli}:{policy.scene_top_k}"
    )
    cached = _tags_cache.get(cache_key)
    if isinstance(cached, tuple) and len(cached) == 3:
        body, ts, cached_files_identity = cached
        if isinstance(body, bytes) and isinstance(ts, (int, float)):
            try:
                current = await asyncio.to_thread(read_tag_view_revision)
            except TagViewChanging as exc:
                raise HTTPException(
                    status_code=503, detail="tag_view_changing"
                ) from exc
            except TagAggregateConfigurationError as exc:
                raise HTTPException(
                    status_code=503, detail="tag_aggregate_unavailable"
                ) from exc
            current_files_identity = getattr(current, "files_before", None)
            # 列表缓存身份 = files 库版本（files 变化时失效，如扫描新增文件）。
            # source generation 变化（打标写入）不失效：WAL 快照保证读到完整一致版本，
            # 列表允许旧几秒（600s TTL 内复用），否则打标期间每次请求都全量查询。
            if (
                _time.time() - ts < TAGS_CACHE_TTL
                and cached_files_identity == current_files_identity
            ):
                return Response(content=body, media_type="application/json")
    if cached is not None:
        _tags_cache.pop(cache_key, None)

    try:
        rows, view_token = await asyncio.to_thread(read_tag_list_snapshot, policy)
    except CatalogMismatchError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    except TagViewChanging as exc:
        raise HTTPException(status_code=503, detail="tag_view_changing") from exc
    except TagAggregateConfigurationError as exc:
        raise HTTPException(
            status_code=503, detail="tag_aggregate_unavailable"
        ) from exc
    data = []
    try:
        for row in rows:
            source = row["store_source"]
            name = row["name"]
            created_time = row.get("created_time")
            if hasattr(created_time, "isoformat"):
                created_time = created_time.isoformat()
            elif created_time is not None:
                created_time = str(created_time).replace(" ", "T")
            data.append({
                "id": format_tag_key(source, row["source_tag_id"]),
                "source": source,
                "name": name,
                **localized_tag_fields(source, name, lang),
                "created_time": created_time,
                "file_count": int(row["file_count"]),
                "avg_conf": float(row.get("avg_conf") or 0),
            })
    except CatalogMismatchError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    if guest_policy is not None:
        data = _filter_tag_items_for_guest(data, guest_policy, policy=policy, strip_folder_counts=True)
        data = await _fill_scoped_tag_counts_if_small(data, guest_policy, policy)
    source_order = {source: index for index, source in enumerate(TAG_STORE_SOURCES)}
    data.sort(key=lambda item: (
        source_order[item['source']],
        -(int(item['file_count']) if item.get('file_count') is not None else -1),
        item['name'],
    ))
    rendered = JSONResponse(content=data)
    body = bytes(rendered.body)
    _tags_cache[cache_key] = (
        body, _time.time(), getattr(view_token, "files_before", None)
    )
    return Response(content=body, media_type="application/json")


def _etag_for_json(payload) -> tuple[bytes, str]:
    """Serialize a response deterministically and return a strong ETag."""
    body = json_mod.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    import hashlib

    return body, '"' + hashlib.sha256(body).hexdigest() + '"'


def _json_with_etag(payload, if_none_match: str | None = None):
    body, etag = _etag_for_json(payload)
    # no-cache = 允许存储但每次必须再验证：配合上面的强 ETag，
    # 重复请求走 304（几百字节），避免每次重发 4.1MB catalog / 516KB stats。
    headers = {"ETag": etag, "Cache-Control": "no-cache"}
    if isinstance(if_none_match, str) and if_none_match.strip() == etag:
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)


def _merge_catalog_stats(catalog_items: list[dict], stats_payload: dict) -> list[dict]:
    by_id = {
        str(item.get("id")): item
        for item in stats_payload.get("items", [])
        if isinstance(item, dict) and item.get("id")
    }
    merged = []
    for original in catalog_items:
        item = dict(original)
        stat = by_id.get(str(item.get("id")))
        if stat is not None:
            item["file_count"] = stat.get("file_count")
            item["avg_conf"] = stat.get("avg_conf")
        else:
            item["file_count"] = None
            item["avg_conf"] = None
        merged.append(item)
    source_order = {source: index for index, source in enumerate(TAG_STORE_SOURCES)}
    # Missing counts sort after real counts while preserving source grouping.
    merged.sort(key=lambda item: (
        source_order.get(item.get("source"), len(source_order)),
        -(int(item["file_count"]) if item.get("file_count") is not None else -1),
        str(item.get("name") or ""),
        str(item.get("id") or ""),
    ))
    return merged


@tags_router.get("/tags/catalog")
async def get_tag_catalog(
    lang: str = "zh",
    wd_min: str = "0.75",
    ram_min: str = "0.75",
    scene_top_k: str = "5",
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
):
    """Return metadata immediately; counts are an independent background read."""
    if not tag_stats.is_enabled():
        # Roll out the new path to F first.  The frontend explicitly falls back
        # to /api/tags for older/non-enabled profiles (photos/test).
        raise HTTPException(status_code=404, detail="tag_stats_not_enabled")
    if lang not in {"zh", "en"}:
        raise HTTPException(status_code=400, detail="invalid_language")
    try:
        items, catalog_revision = await asyncio.to_thread(
            tag_stats.read_catalog, lang
        )
    except ValueError as exc:
        if str(exc) == "invalid_language":
            raise HTTPException(status_code=400, detail="invalid_language") from exc
        raise HTTPException(status_code=503, detail="tag_catalog_unavailable") from exc
    except Exception as exc:
        logger.warning("tag catalog read failed: %s", exc)
        raise HTTPException(status_code=503, detail="tag_catalog_unavailable") from exc

    from services.guest_access import get_current_guest_policy

    guest_policy = get_current_guest_policy()
    if guest_policy is not None:
        items = _filter_tag_items_for_guest(items, guest_policy, strip_folder_counts=True)

    payload = {
        "items": items,
        "catalog_revision": catalog_revision,
        # Statistics have their own endpoint and cache.  Keeping this field
        # null preserves the response shape without performing a duplicate
        # metadata read while assembling the catalog.
        "stats": None,
    }
    return _json_with_etag(payload, if_none_match)


@tags_router.get("/tags/stats")
async def get_tag_stats(
    wd_min: str = "0.75",
    ram_min: str = "0.75",
    scene_top_k: str = "5",
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
):
    """Read the persistent snapshot without ever waiting for its builder."""
    from services.guest_access import get_current_guest_policy

    if not tag_stats.is_enabled():
        raise HTTPException(status_code=404, detail="tag_stats_not_enabled")
    policy = _tag_filter_policy(wd_min, ram_min, scene_top_k)
    guest_policy = get_current_guest_policy()
    cache_key = "tag-stats|%d|%d|%d" % (
        int(policy.wd_min_milli), int(policy.ram_min_milli), int(policy.scene_top_k),
    )
    generation = await asyncio.to_thread(view_cache.tag_generation)
    entry = await asyncio.to_thread(view_cache.load, cache_key)
    payload = None
    if entry is not None and entry[2] == generation:
        cached_payload = entry[0] or {}
        state = str(cached_payload.get("state"))
        # A ready snapshot stays valid while the tag revision is unchanged.  A
        # building/stale payload is reused for a few seconds only, so polling
        # still observes progress while the endpoint stops re-reading the
        # snapshot on every poll (F 库实测每次 0.7s）。
        if entry[1] < (3600.0 if state == "ready" else 5.0):
            payload = cached_payload
    if payload is None:
        try:
            payload = await asyncio.to_thread(tag_stats.read_stats, policy)
        except Exception as exc:
            logger.warning("tag stats read failed: %s", exc)
            raise HTTPException(status_code=503, detail="tag_stats_unavailable") from exc
        if payload:
            await asyncio.to_thread(view_cache.store, cache_key, generation, payload)

    if guest_policy is not None and isinstance(payload, dict):
        items = _filter_tag_items_for_guest(
            list(payload.get("items") or []),
            guest_policy,
            policy=policy,
            strip_folder_counts=True,
        )
        items = await _fill_scoped_tag_counts_if_small(items, guest_policy, policy)
        payload = {**payload, "items": items}
    return _json_with_etag(payload, if_none_match)


@tags_router.get("/tags")
async def get_all_tags(
    lang: str = "zh",
    wd_min: str = "0.75",
    ram_min: str = "0.75",
    scene_top_k: str = "5",
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
):
    """Compatibility list backed by the fast catalog/stats split."""
    from services.guest_access import get_current_guest_policy

    if read_tag_list_snapshot is not _ORIGINAL_READ_TAG_LIST_SNAPSHOT:
        # Explicit test/legacy override only; production never enters this path.
        return await _legacy_get_all_tags(lang, wd_min, ram_min, scene_top_k)
    if not tag_stats.is_enabled():
        return await _legacy_get_all_tags(lang, wd_min, ram_min, scene_top_k)
    if lang not in {"zh", "en"}:
        raise HTTPException(status_code=400, detail="invalid_language")
    policy = _tag_filter_policy(wd_min, ram_min, scene_top_k)
    guest_policy = get_current_guest_policy()
    try:
        catalog_items, _catalog_revision = await asyncio.to_thread(
            tag_stats.read_catalog, lang
        )
        stats = await asyncio.to_thread(tag_stats.read_stats, policy)
    except ValueError as exc:
        if str(exc) == "invalid_language":
            raise HTTPException(status_code=400, detail="invalid_language") from exc
        raise HTTPException(status_code=503, detail="tag_catalog_unavailable") from exc
    except Exception as exc:
        logger.warning("tag list fast read failed: %s", exc)
        # Preserve the metadata-first contract if only the derived snapshot is
        # unavailable.  The compatibility endpoint must never invent zeros.
        try:
            catalog_items, _catalog_revision = await asyncio.to_thread(
                tag_stats.read_catalog, lang
            )
        except Exception as catalog_exc:
            raise HTTPException(
                status_code=503, detail="tag_catalog_unavailable"
            ) from catalog_exc
        stats = {"items": []}
    merged = _merge_catalog_stats(catalog_items, stats)
    if guest_policy is not None:
        merged = _filter_tag_items_for_guest(merged, guest_policy, policy=policy, strip_folder_counts=True)
        merged = await _fill_scoped_tag_counts_if_small(merged, guest_policy, policy)
    return _json_with_etag(merged, if_none_match)


async def _query_tag_store(session, source: str, lang: str = "zh") -> list[dict]:
    index_info = await session.execute(text(TAG_QUERY_INDEX_INFO_SQL))
    index_columns = tuple(row[2] for row in index_info.all())
    if index_columns == TAG_QUERY_INDEX_COLUMNS:
        sql = MODEL_TAG_LIST_SQL if source in MODEL_TAG_SOURCES else TAG_LIST_SQL
        result = await session.execute(text(sql))
        rows = result.mappings().all()
        return [{
            'id': format_tag_key(source, row['id']),
            'source': source,
            'name': row['name'],
            **localized_tag_fields(source, row['name'], lang),
            'created_time': row['created_time'],
            'file_count': row['file_count'],
        } for row in rows]
    stmt = (
        select(Tag, func.count(distinct(FileTag.file_id)).label('file_count'))
        .outerjoin(FileTag, FileTag.tag_id == Tag.id)
        .group_by(Tag.id)
        .order_by(Tag.name)
    )
    rows = (await session.execute(stmt)).all()
    return [{
        'id': format_tag_key(source, tag.id),
        'source': source,
        'name': tag.name,
        **localized_tag_fields(source, tag.name, lang),
        'created_time': tag.created_time.isoformat() if tag.created_time else None,
        'file_count': count,
    } for tag, count in rows]


class TagCreate(BaseModel):
    name: str

class TagRename(BaseModel):
    name: str

class FileTagRequest(BaseModel):
    file_id: int
    tag_name: str
    source: str | None = None

class TagHideRequest(BaseModel):
    source: str
    tag_id: int
    hidden: bool

class TagHideAllRequest(BaseModel):
    source: str
    hidden: bool


def _validate_tag_source(source: str):
    from services.tag_store import validate_tag_store_source

    try:
        validate_tag_store_source(source)
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid_tag_source")


@tags_router.get("/tags/hidden")
async def get_hidden_tags():
    """当前隐藏的标签集合（按源分组，动态读配置，不进缓存）。"""
    return tag_hidden.load()["hidden"]


@tags_router.post("/tags/hide")
async def hide_tag(body: TagHideRequest):
    """单个标签 隐藏/显示。"""
    from services.guest_access import invalidate_guest_runtime_caches
    _validate_tag_source(body.source)
    tag_hidden.set_hidden(body.source, body.tag_id, body.hidden)
    invalidate_tags_cache()
    invalidate_guest_runtime_caches()
    return {"ok": True}


@tags_router.post("/tags/hide-all")
async def hide_all_tags(body: TagHideAllRequest):
    """组级全部隐藏（hidden=True 该源全部标签标记隐藏；hidden=False 清空该源隐藏列表）。"""
    _validate_tag_source(body.source)
    if read_tag_list_snapshot is not _ORIGINAL_READ_TAG_LIST_SNAPSHOT:
        # Preserve an explicitly injected legacy reader for old callers/tests.
        policy = _tag_filter_policy("0.75", "0.75", "5")
        rows, _token = await asyncio.to_thread(read_tag_list_snapshot, policy)
        tag_ids = [
            r["source_tag_id"]
            for r in rows
            if r["store_source"] == body.source
        ]
    elif tag_stats.is_enabled():
        # Hide-all is a catalog operation: it must not scan file_tags or attach
        # the files database merely to discover tag IDs.
        rows, _revision = await asyncio.to_thread(tag_stats.read_catalog_raw)
        tag_ids = [
            int(r["source_tag_id"])
            for r in rows
            if r["source"] == body.source
        ]
    else:
        policy = _tag_filter_policy("0.75", "0.75", "5")
        rows, _token = await asyncio.to_thread(read_tag_list_snapshot, policy)
        tag_ids = [
            r["source_tag_id"]
            for r in rows
            if r["store_source"] == body.source
        ]
    from services.guest_access import invalidate_guest_runtime_caches
    tag_hidden.replace_source(body.source, tag_ids if body.hidden else [])
    invalidate_tags_cache()
    invalidate_guest_runtime_caches()
    return {"ok": True, "count": len(tag_ids)}


@tags_router.post("/tags", status_code=201)
async def create_tag(body: TagCreate):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="标签名不能为空")
    response_payload = None
    async with get_tag_db('user') as session:
        existing = (await session.execute(select(Tag).where(Tag.name == name))).scalar_one_or_none()
        if existing:
            raise HTTPException(status_code=409, detail="标签已存在")
        tag = Tag(name=name)
        session.add(tag)
        await session.flush()
        await record_tag_store_change_async(
            session,
            source="user",
            kind="sync_tags",
            tag_ids=(int(tag.id),),
        )
        invalidate_tags_cache()
        response_payload = {
            'id': format_tag_key('user', tag.id), 'source': 'user', 'name': tag.name,
            'created_time': tag.created_time.isoformat() if tag.created_time else None,
            'file_count': 0,
        }
    _schedule_tag_stats_after_commit('user')
    return response_payload


@tags_router.put("/tags/{tag_key}")
async def rename_tag(tag_key: str, body: TagRename):
    try:
        source, tag_id = parse_tag_key(tag_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    new_name = body.name.strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="标签名不能为空")
    response_payload = None
    async with get_tag_db(source) as session:
        tag = (await session.execute(select(Tag).where(Tag.id == tag_id))).scalar_one_or_none()
        if not tag:
            raise HTTPException(status_code=404, detail="标签不存在")
        dup = (await session.execute(select(Tag).where(Tag.name == new_name))).scalar_one_or_none()
        if dup and dup.id != tag_id:
            raise HTTPException(status_code=409, detail="标签名已被使用")
        tag.name = new_name
        cnt = (await session.execute(select(func.count(distinct(FileTag.file_id))).where(FileTag.tag_id == tag.id))).scalar()
        await record_tag_store_change_async(
            session,
            source=source,
            kind="sync_tags",
            tag_ids=(int(tag.id),),
        )
        invalidate_tags_cache()
        response_payload = {
            'id': format_tag_key(source, tag.id), 'source': source, 'name': tag.name,
            'created_time': tag.created_time.isoformat() if tag.created_time else None,
            'file_count': cnt,
        }
    _schedule_tag_stats_after_commit(source)
    return response_payload


@tags_router.delete("/tags/{tag_key}")
async def delete_tag(tag_key: str):
    try:
        source, tag_id = parse_tag_key(tag_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    async with get_tag_db(source) as session:
        tag = (await session.execute(select(Tag).where(Tag.id == tag_id))).scalar_one_or_none()
        if not tag:
            raise HTTPException(status_code=404, detail="标签不存在")
        await session.execute(sa_delete(FileTag).where(FileTag.tag_id == tag_id))
        await session.delete(tag)
        await record_tag_store_change_async(
            session,
            source=source,
            kind="sync_tags",
            tag_ids=(int(tag_id),),
        )
        invalidate_tags_cache()
    _schedule_tag_stats_after_commit(source)
    return {'status': 'ok'}


@tags_router.post("/file_tags")
async def add_file_tag(body: FileTagRequest):
    tag_name = body.tag_name.strip()
    if not tag_name:
        raise HTTPException(status_code=400, detail="参数不完整")
    # 先验证文件存在（files.db）
    async with get_db() as file_session:
        file_rec = (await file_session.execute(select(File).where(File.id == body.file_id))).scalar_one_or_none()
        if not file_rec:
            raise HTTPException(status_code=404, detail="文件不存在")
    # 操作标签（tags.db）
    response_payload = None
    async with get_tag_db('user') as session:
        tag = (await session.execute(select(Tag).where(Tag.name == tag_name))).scalar_one_or_none()
        if not tag:
            tag = Tag(name=tag_name)
            session.add(tag)
            await session.flush()
        existing = (await session.execute(
            select(FileTag).where(
                FileTag.file_id == body.file_id,
                FileTag.tag_id == tag.id,
                FileTag.source == 'user',
            )
        )).scalar_one_or_none()
        if existing:
            return {'status': 'already_exists'}
        session.add(FileTag(file_id=body.file_id, tag_id=tag.id, source='user', confidence=1000))
        await session.flush()
        cnt = (await session.execute(select(func.count(distinct(FileTag.file_id))).where(FileTag.tag_id == tag.id))).scalar()
        await record_tag_store_change_async(
            session,
            source="user",
            kind="replace_files",
            file_ids=(int(body.file_id),),
            tag_ids=(int(tag.id),),
        )
        invalidate_tags_cache()
        response_payload = {'status': 'ok', 'tag': {
            'id': format_tag_key('user', tag.id), 'source': 'user', 'name': tag.name,
            'created_time': tag.created_time.isoformat() if tag.created_time else None,
            'file_count': cnt,
        }}
    _schedule_tag_stats_after_commit('user')
    return response_payload


@tags_router.delete("/file_tags")
async def remove_file_tag(body: FileTagRequest):
    tag_name = body.tag_name.strip()
    if not tag_name:
        return {'status': 'ok'}
    req_source = body.source.strip().lower() if isinstance(body.source, str) and body.source.strip() else None
    if req_source is None or req_source in {'user', 'llm'}:
        store_source = 'user'
    elif req_source in MODEL_TAG_SOURCES:
        store_source = req_source
    else:
        raise HTTPException(status_code=400, detail="invalid_tag_source")

    changed = False
    async with get_tag_db(store_source) as session:
        tag = (await session.execute(select(Tag).where(Tag.name == tag_name))).scalar_one_or_none()
        if not tag:
            return {'status': 'ok'}
        delete_stmt = sa_delete(FileTag).where(
            FileTag.file_id == body.file_id,
            FileTag.tag_id == tag.id,
        )
        if req_source is not None:
            delete_stmt = delete_stmt.where(FileTag.source == req_source)
        result = await session.execute(delete_stmt)
        if result.rowcount:
            await record_tag_store_change_async(
                session,
                source=store_source,
                kind="replace_files",
                file_ids=(int(body.file_id),),
                tag_ids=(int(tag.id),),
            )
            changed = True
        invalidate_tags_cache()
    if changed:
        _schedule_tag_stats_after_commit(store_source)
    return {'status': 'ok'}


@tags_router.get("/tags/{tag_key}/files")
async def get_tag_files(
    tag_key: str,
    lang: str = "zh",
    wd_min: str = "0.75",
    ram_min: str = "0.75",
    scene_top_k: str = "5",
):
    from services.guest_access import (
        filter_file_ids_by_guest_scope_sync,
        get_current_guest_policy,
        is_tag_key_allowed_for_guest,
    )

    guest_policy = get_current_guest_policy()
    if guest_policy is not None and not is_tag_key_allowed_for_guest(guest_policy, tag_key):
        raise HTTPException(status_code=403, detail="访客无权访问该标签")
    if lang not in {"zh", "en"}:
        raise HTTPException(status_code=400, detail="invalid_language")
    policy = _tag_filter_policy(wd_min, ram_min, scene_top_k)
    try:
        source, tag_id = parse_tag_key(tag_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    for attempt in (1, 2):
        try:
            (tag, file_ids), view_token = await asyncio.to_thread(
                read_tag_files_snapshot,
                source,
                tag_id,
                policy=policy,
                max_attempts=1,
            )
        except TagViewChanging:
            if attempt == 2:
                raise HTTPException(status_code=503, detail="tag_view_changing")
            continue
        except TagAggregateConfigurationError as exc:
            raise HTTPException(
                status_code=503, detail="tag_aggregate_unavailable"
            ) from exc
        if tag is None:
            raise HTTPException(status_code=404, detail="标签不存在")
        if guest_policy is not None and file_ids:
            file_ids = await asyncio.to_thread(filter_file_ids_by_guest_scope_sync, guest_policy, list(file_ids))
        files = []
        if file_ids:
            async with get_db() as file_session:
                if len(file_ids) <= _CHUNK_SIZE:
                    files = (
                        await file_session.execute(_tag_files_query(file_ids))
                    ).scalars().all()
                else:
                    collected = []
                    for chunk in _chunked(file_ids, _CHUNK_SIZE):
                        collected.extend(
                            (await file_session.execute(
                                select(File).where(
                                    File.is_excluded == 0,
                                    File.id.in_(chunk),
                                )
                            )).scalars().all()
                        )
                    files = _sort_files_desc(collected)
        rendered_files = await enrich_gallery_files_with_colors(
            [item.to_gallery_dict() for item in files]
        )
        if guest_policy is not None and not guest_policy.can_area("favorites"):
            rendered_files = [{**item, "is_favorite": 0} for item in rendered_files]
        if await asyncio.to_thread(tag_view_token_is_current, view_token):
            try:
                localized = localized_tag_fields(source, tag["name"], lang)
            except CatalogMismatchError as exc:
                raise HTTPException(
                    status_code=409,
                    detail={"code": exc.code, "message": str(exc)},
                ) from exc
            return {
                'files': rendered_files,
                'total': len(files),
                'tag': {
                    'id': format_tag_key(source, tag["source_tag_id"]),
                    'source': source,
                    'name': tag["name"],
                    **localized,
                    'file_count': len(files),
                },
            }
    raise HTTPException(status_code=503, detail="tag_view_changing")


@tags_router.post("/tags/auto/{file_id}")
async def auto_tag_file(file_id: int):
    """使用 LLM 从文件描述中自动提取标签"""
    import asyncio
    import json as json_mod

    # 查文件描述（descriptions.db）
    from models.database import get_desc_db, FileDescription
    description = ''
    async with get_desc_db() as desc_session:
        desc_rec = (await desc_session.execute(
            select(FileDescription).where(FileDescription.file_id == file_id)
        )).scalar_one_or_none()
        if desc_rec:
            description = desc_rec.content or ''

    if not description.strip():
        raise HTTPException(status_code=400, detail="该文件没有描述，请先生成描述")

    # 查已有标签和当前文件标签（tags.db）
    async with get_tag_db('user') as session:
        all_tags = (await session.execute(select(Tag.name))).scalars().all()
        existing_tags_str = '、'.join(all_tags) if all_tags else '暂无'

        file_tag_ids = [
            ft.tag_id for ft in
            (await session.execute(select(FileTag).where(FileTag.file_id == file_id))).scalars().all()
        ]
        current_tags = []
        if file_tag_ids:
            for chunk in _chunked(file_tag_ids, _CHUNK_SIZE):
                current_tags.extend(
                    t.name for t in
                    (await session.execute(select(Tag).where(Tag.id.in_(chunk)))).scalars().all()
                )

    prompt = (
        f"根据以下图片描述，提取3-8个简短的中文标签（关键词），用于图片分类和搜索。\n"
        f"标签应该涵盖：主体内容、场景类型、风格特征等。\n"
        f"每个标签尽量简短（2-4个字）。\n\n"
        f"已有标签库（优先复用这些标签）：{existing_tags_str}\n"
    )
    if current_tags:
        prompt += f"该文件已有标签（不要重复）：{'、'.join(current_tags)}\n"
    prompt += (
        f"\n图片描述：\n{description}\n\n"
        f"请直接返回 JSON 数组格式，例如：[\"标签1\", \"标签2\", \"标签3\"]\n"
        f"只返回 JSON，不要其他文字。"
    )

    try:
        from services.llm_description import _call_llm_text
        raw_result = await asyncio.to_thread(_call_llm_text, prompt)
    except Exception as e:
        logger.error("LLM 调用失败: %s", e)
        raise HTTPException(status_code=502, detail=f"LLM 服务不可用: {e}")

    if not raw_result:
        raise HTTPException(status_code=502, detail="LLM 返回为空")

    try:
        text = raw_result.strip()
        if '```' in text:
            import re
            match = re.search(r'\[.*?\]', text, re.DOTALL)
            if match:
                text = match.group()
        tag_names = json_mod.loads(text)
        if not isinstance(tag_names, list):
            raise ValueError("不是数组")
    except (json_mod.JSONDecodeError, ValueError):
        tag_names = [t.strip().strip('"').strip("'") for t in
                     raw_result.replace('，', ',').replace('、', ',').replace('[', '').replace(']', '').split(',')
                     if t.strip()]

    tag_names = [t.strip() for t in tag_names if t.strip() and len(t.strip()) <= 20]
    tag_names = [t for t in tag_names if t not in current_tags]
    if not tag_names:
        return {'status': 'ok', 'tags': [], 'message': '未提取到新标签'}

    async with get_tag_db('user') as session:
        added_tags = []
        added_tag_ids = []
        for name in tag_names:
            tag = (await session.execute(select(Tag).where(Tag.name == name))).scalar_one_or_none()
            if not tag:
                tag = Tag(name=name)
                session.add(tag)
                await session.flush()
            existing = (await session.execute(
                select(FileTag).where(FileTag.file_id == file_id, FileTag.tag_id == tag.id)
            )).scalar_one_or_none()
            if not existing:
                session.add(FileTag(
                    file_id=file_id, tag_id=tag.id,
                    source='llm', confidence=1000,
                ))
                added_tags.append(name)
                added_tag_ids.append(int(tag.id))
        if added_tags:
            await record_tag_store_change_async(
                session,
                source="user",
                kind="replace_files",
                file_ids=(int(file_id),),
                tag_ids=tuple(sorted(set(added_tag_ids))),
            )
            invalidate_tags_cache()
    if added_tags:
        _schedule_tag_stats_after_commit("user")

    return {
        'status': 'ok',
        'tags': added_tags,
        'message': f'自动添加了 {len(added_tags)} 个标签',
    }


@tags_router.post("/tags/wd/{file_id}")
async def wd_tag_file(file_id: int):
    """Run the canonical single-file WD pipeline and return its persisted rows."""
    import os

    async with get_db() as file_session:
        file_rec = (
            await file_session.execute(select(File).where(File.id == file_id))
        ).scalar_one_or_none()
        if not file_rec:
            raise HTTPException(status_code=404, detail="文件不存在")
        from services.security import source_relative_path
        abs_path = source_relative_path(file_rec.relative_path)
        file_type = file_rec.file_type

    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=404, detail="源文件不存在")
    if file_type in ("video", "gif"):
        raise HTTPException(status_code=400, detail="WD Tagger 仅支持静态图片")

    try:
        from services.ondemand_pipeline import _run_wd_tagger
        from services.remote_compute import RemoteComputeUnavailable
        await asyncio.to_thread(_run_wd_tagger, file_id, abs_path, overwrite=True)
    except RemoteComputeUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("WD Tagger 推理失败: %s", exc)
        raise HTTPException(status_code=500, detail=f"WD Tagger 推理失败: {exc}") from exc

    async with get_tag_db("wd") as session:
        result = await session.execute(
            select(Tag.name, FileTag.confidence, FileTag.source)
            .join(FileTag, FileTag.tag_id == Tag.id)
            .where(FileTag.file_id == file_id, FileTag.source == "wd")
            .order_by(Tag.name)
        )
        rows = [
            {
                "tag_name": row.name,
                "confidence": int(row.confidence or 0),
                "source": row.source,
            }
            for row in result.all()
        ]

    from services import signature_store, signatures
    persisted_signature = await asyncio.to_thread(
        signature_store.get_signature, file_id, "tags_wd"
    )
    _schedule_tag_stats_after_commit("wd")
    return {
        "status": "ok",
        "tags": [row["tag_name"] for row in rows],
        "rows": rows,
        "signature": persisted_signature,
        "current_signature": signatures.tags_wd_signature(),
    }
