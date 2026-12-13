"""
人脸识别 API 路由
"""
import logging
import asyncio
import math
import os
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
from typing import Optional

import config
from services import settings_store, view_cache
from services.gallery_metadata import enrich_gallery_files_with_colors
from services.guest_access import (
    assert_guest_can_access_file_id_sync,
    filter_file_ids_by_guest_scope_sync,
    get_allowed_tag_file_ids,
    get_current_guest_policy,
    raw_sql_folder_condition,
)

logger = logging.getLogger(__name__)

faces_router = APIRouter(prefix="/api/faces", tags=["faces"])


class PersonUpdate(BaseModel):
    name: str

class PersonCreate(BaseModel):
    name: str

class MergeRequest(BaseModel):
    keep_id: int
    merge_id: int

class AssignRequest(BaseModel):
    person_id: int


@faces_router.post("/persons")
async def create_person(body: PersonCreate):
    """创建一个新人物（用于手动指派人脸时先建人物）"""
    from models.database import get_faces_db, Person
    from datetime import datetime

    name = body.name.strip()
    if not name:
        raise HTTPException(400, "名字不能为空")

    async with get_faces_db() as session:
        person = Person(
            name=name,
            face_count=0,
            created_time=datetime.now(),
            updated_time=datetime.now(),
        )
        session.add(person)
        await session.flush()
        return person.to_dict()


def _face_stats_live() -> dict:
    from services.face_recognition import get_face_service

    return get_face_service().get_stats()


@faces_router.get("/stats")
async def get_face_stats():
    """人脸统计（派生缓存 + 后台刷新；首次聚合后命中 <1ms）"""
    payload, _state = await asyncio.to_thread(
        view_cache.get_or_compute,
        "faces-stats",
        view_cache.path_generation(
            config.FACES_DB_PATH, config.FACES_DB_PATH + "-wal"
        ),
        _face_stats_live,
        ttl=600.0,
    )
    return payload


def _load_face_config_values() -> dict:
    cluster_thresh = config.FACE_CLUSTER_THRESH
    min_samples = config.FACE_CLUSTER_MIN_SAMPLES
    match_thresh = config.FACE_MATCH_THRESH
    try:
        stored_cluster = settings_store.get_setting("face_cluster_thresh")
        if stored_cluster is not None:
            val = float(stored_cluster)
            if math.isfinite(val) and 0.0 < val <= 1.0:
                cluster_thresh = val
                config.FACE_CLUSTER_THRESH = val
        stored_min = settings_store.get_setting("face_cluster_min_samples")
        if stored_min is not None:
            val = int(stored_min)
            if 1 <= val <= 1000:
                min_samples = val
                config.FACE_CLUSTER_MIN_SAMPLES = val
        stored_match = settings_store.get_setting("face_match_thresh")
        if stored_match is not None:
            val = float(stored_match)
            if math.isfinite(val) and 0.0 < val <= 1.0:
                match_thresh = val
                config.FACE_MATCH_THRESH = val
    except Exception as exc:
        logger.debug("读取人脸配置持久化值失败，回退默认配置: %s", exc)
    return {
        'cluster_thresh': cluster_thresh,
        'min_samples': min_samples,
        'match_thresh': match_thresh,
    }


@faces_router.get("/config")
async def get_face_config():
    return await asyncio.to_thread(_load_face_config_values)


class FaceConfigUpdate(BaseModel):
    cluster_thresh: Optional[float] = None
    min_samples: Optional[int] = None
    match_thresh: Optional[float] = None


@faces_router.put("/config")
async def update_face_config(body: FaceConfigUpdate):
    if body.cluster_thresh is not None:
        if not math.isfinite(body.cluster_thresh) or not (0.0 < body.cluster_thresh <= 1.0):
            raise HTTPException(422, "cluster_thresh 必须在 (0, 1] 范围内")
    if body.min_samples is not None:
        if body.min_samples < 1 or body.min_samples > 1000:
            raise HTTPException(422, "min_samples 必须在 1 到 1000 之间")
    if body.match_thresh is not None:
        if not math.isfinite(body.match_thresh) or not (0.0 < body.match_thresh <= 1.0):
            raise HTTPException(422, "match_thresh 必须在 (0, 1] 范围内")

    def _apply_and_persist():
        if body.cluster_thresh is not None:
            config.FACE_CLUSTER_THRESH = float(body.cluster_thresh)
            settings_store.set_setting("face_cluster_thresh", config.FACE_CLUSTER_THRESH)
        if body.min_samples is not None:
            config.FACE_CLUSTER_MIN_SAMPLES = int(body.min_samples)
            settings_store.set_setting("face_cluster_min_samples", config.FACE_CLUSTER_MIN_SAMPLES)
        if body.match_thresh is not None:
            config.FACE_MATCH_THRESH = float(body.match_thresh)
            settings_store.set_setting("face_match_thresh", config.FACE_MATCH_THRESH)
        return {
            'cluster_thresh': config.FACE_CLUSTER_THRESH,
            'min_samples': config.FACE_CLUSTER_MIN_SAMPLES,
            'match_thresh': config.FACE_MATCH_THRESH,
        }

    return await asyncio.to_thread(_apply_and_persist)


def _guest_allowed_file_ids_sync(guest_policy) -> list[int]:
    """Return allowed file_ids from files.db for a scoped guest."""
    import sqlite3
    from models.database import sqlite_readonly_uri

    always_empty, folder_sql, folder_params = raw_sql_folder_condition(guest_policy, "")
    if always_empty:
        return []
    tag_ids = get_allowed_tag_file_ids(guest_policy) if guest_policy.has_tag_restriction else None
    if tag_ids is not None and not tag_ids:
        return []

    where_clauses = ["is_excluded=0"]
    params: list = []
    if guest_policy.is_favorites_only_file_scope:
        where_clauses.append("is_favorite=1")
    if folder_sql:
        where_clauses.append(folder_sql)
        params.extend(folder_params)
    where_sql = " AND ".join(where_clauses)

    conn = sqlite3.connect(sqlite_readonly_uri(config.DATABASE_PATH), uri=True, timeout=30)
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=10000")
        if tag_ids is None:
            rows = conn.execute(f"SELECT id FROM files WHERE {where_sql}", tuple(params)).fetchall()
            return [int(r[0]) for r in rows]
        out: list[int] = []
        id_list = sorted(tag_ids)
        for start in range(0, len(id_list), 500):
            chunk = id_list[start:start + 500]
            ph = ",".join("?" * len(chunk))
            rows = conn.execute(
                f"SELECT id FROM files WHERE {where_sql} AND id IN ({ph})",
                (*params, *chunk),
            ).fetchall()
            out.extend(int(r[0]) for r in rows)
        return out
    finally:
        conn.close()


@faces_router.get("/persons")
async def list_persons(
    show_hidden: int = Query(0), page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=200), q: str = Query("", max_length=100),
    exclude_id: Optional[int] = Query(None, ge=1),
):
    from models.database import get_faces_db, Person, Face
    from sqlalchemy import select, func

    guest_policy = get_current_guest_policy()
    if guest_policy is not None:
        show_hidden = 0

    if guest_policy is not None and guest_policy.has_any_file_restriction:
        allowed_fids = await asyncio.to_thread(_guest_allowed_file_ids_sync, guest_policy)
        if not allowed_fids:
            return {'items': [], 'total': 0, 'page': page, 'page_size': page_size, 'pages': 1}
        async with get_faces_db() as session:
            # Aggregate person stats strictly from faces belonging to allowed files
            per_person_files: dict[int, set[int]] = {}
            per_person_faces: dict[int, int] = {}
            per_person_cover: dict[int, tuple[float, int]] = {}
            for start in range(0, len(allowed_fids), 500):
                chunk = allowed_fids[start:start + 500]
                res = await session.execute(
                    select(Face.id, Face.person_id, Face.file_id, Face.det_score).where(
                        Face.file_id.in_(chunk), Face.person_id.isnot(None)
                    )
                )
                for fid, pid, file_id, det_score in res.all():
                    pid_i = int(pid)
                    per_person_files.setdefault(pid_i, set()).add(int(file_id))
                    per_person_faces[pid_i] = per_person_faces.get(pid_i, 0) + 1
                    score_f = float(det_score or 0.0)
                    prev = per_person_cover.get(pid_i)
                    if prev is None or (score_f, -int(fid)) > (prev[0], -prev[1]):
                        per_person_cover[pid_i] = (score_f, int(fid))

            if not per_person_files:
                return {'items': [], 'total': 0, 'page': page, 'page_size': page_size, 'pages': 1}

            cand_pids = sorted(per_person_files.keys())
            matched_persons = []
            q_clean = q.strip()
            for start in range(0, len(cand_pids), 500):
                chunk = cand_pids[start:start + 500]
                filters = [Person.id.in_(chunk), Person.is_hidden == 0]
                if q_clean:
                    filters.append(Person.name.contains(q_clean, autoescape=True))
                if exclude_id is not None:
                    filters.append(Person.id != exclude_id)
                res = await session.execute(select(Person).where(*filters))
                matched_persons.extend(res.scalars().all())

            matched_persons.sort(key=lambda p: (-per_person_faces.get(p.id, 0), p.id))
            total = len(matched_persons)
            start_idx = (page - 1) * page_size
            page_persons = matched_persons[start_idx:start_idx + page_size]
            data = []
            for p in page_persons:
                d = p.to_dict()
                d['cover_image'] = ''
                cover_fid = per_person_cover[p.id][1] if p.id in per_person_cover else None
                d['cover_face_id'] = cover_fid
                if cover_fid:
                    d['cover_url'] = f'/api/faces/crop/{cover_fid}'
                else:
                    d.pop('cover_url', None)
                d['face_count'] = per_person_faces.get(p.id, 0)
                d['file_count'] = len(per_person_files.get(p.id, set()))
                data.append(d)
            return {
                'items': data, 'total': total, 'page': page, 'page_size': page_size,
                'pages': max(1, (total + page_size - 1) // page_size),
            }

    async with get_faces_db() as session:
        filters = []
        if not show_hidden:
            filters.append(Person.is_hidden == 0)
        if q.strip():
            filters.append(Person.name.contains(q.strip(), autoescape=True))
        if exclude_id is not None:
            filters.append(Person.id != exclude_id)
        total_stmt = select(func.count(Person.id))
        if filters:
            total_stmt = total_stmt.where(*filters)
        total = int((await session.execute(total_stmt)).scalar() or 0)
        stmt = select(Person)
        if filters:
            stmt = stmt.where(*filters)
        stmt = stmt.order_by(Person.face_count.desc(), Person.id).offset(
            (page - 1) * page_size
        ).limit(page_size)
        result = await session.execute(stmt)
        persons = result.scalars().all()
        person_ids = [person.id for person in persons]
        file_count_by_person = {}
        if person_ids:
            counts = await session.execute(select(
                Face.person_id, func.count(Face.file_id.distinct())
            ).where(Face.person_id.in_(person_ids)).group_by(Face.person_id))
            file_count_by_person = {int(person_id): int(count) for person_id, count in counts.all()}
        data = []
        for p in persons:
            d = p.to_dict()
            d['cover_image'] = ''  # BLOB 通过 /crop/{face_id} 端点访问
            if p.cover_face_id:
                d['cover_url'] = f'/api/faces/crop/{p.cover_face_id}'

            d['file_count'] = file_count_by_person.get(p.id, 0)
            data.append(d)
        return {
            'items': data, 'total': total, 'page': page, 'page_size': page_size,
            'pages': max(1, (total + page_size - 1) // page_size),
        }


@faces_router.get("/persons/{person_id}")
async def get_person_files(
    person_id: int, page: int = Query(1, ge=1),
    page_size: int = Query(200, ge=1, le=1000),
):
    from models.database import get_faces_db, get_db, Face, Person, File
    from sqlalchemy import select, func

    guest_policy = get_current_guest_policy()

    # 查人脸（faces.db）
    async with get_faces_db() as face_session:
        person = await face_session.get(Person, person_id)
        if not person:
            raise HTTPException(404, "人物不存在")
        if guest_policy is not None and person.is_hidden:
            raise HTTPException(403, "访客无权访问该人物")
        person_dict = person.to_dict()
        if guest_policy is not None and guest_policy.has_any_file_restriction:
            all_res = await face_session.execute(
                select(Face.id, Face.file_id, Face.det_score)
                .where(Face.person_id == person_id)
                .order_by(Face.file_id)
            )
            all_rows = all_res.all()
            unique_fids = list(dict.fromkeys(int(row[1]) for row in all_rows))
            scoped_fids = await asyncio.to_thread(filter_file_ids_by_guest_scope_sync, guest_policy, unique_fids)
            if not scoped_fids:
                raise HTTPException(403, "访客无权访问该人物")
            scoped_set = set(scoped_fids)
            scoped_face_rows = [row for row in all_rows if int(row[1]) in scoped_set]
            best_cover = max(scoped_face_rows, key=lambda r: (float(r[2] or 0.0), -int(r[0]))) if scoped_face_rows else None
            person_dict['face_count'] = len(scoped_face_rows)
            person_dict['cover_face_id'] = int(best_cover[0]) if best_cover else None
            person_dict['cover_image'] = ''
            if best_cover:
                person_dict['cover_url'] = f'/api/faces/crop/{int(best_cover[0])}'
            else:
                person_dict.pop('cover_url', None)
            total = len(scoped_fids)
            start_idx = (page - 1) * page_size
            file_ids = scoped_fids[start_idx:start_idx + page_size]
        else:
            total = int((await face_session.execute(
                select(func.count(Face.file_id.distinct())).where(Face.person_id == person_id)
            )).scalar() or 0)
            result = await face_session.execute(select(Face.file_id).where(
                Face.person_id == person_id
            ).distinct().order_by(Face.file_id).offset((page - 1) * page_size).limit(page_size))
            file_ids = [row[0] for row in result.all()]

    if not file_ids:
        return {'person': person_dict, 'files': [], 'total': total, 'page': page, 'pages': 1}

    # 查文件信息（files.db），分批 IN 且过滤 is_excluded=0
    files = []
    async with get_db() as file_session:
        for i in range(0, len(file_ids), 500):
            chunk = file_ids[i:i + 500]
            result = await file_session.execute(
                select(File).where(File.id.in_(chunk), File.is_excluded == 0)
            )
            files.extend(result.scalars().all())

    by_id = {item.id: item for item in files}
    ordered_files = [by_id[file_id] for file_id in file_ids if file_id in by_id]
    file_dicts = await enrich_gallery_files_with_colors(
        [item.to_gallery_dict() for item in ordered_files]
    )
    if guest_policy is not None and not guest_policy.can_area("favorites"):
        file_dicts = [{**item, "is_favorite": 0} for item in file_dicts]
    return {
        'person': person_dict,
        'files': file_dicts,
        'total': total, 'page': page, 'page_size': page_size,
        'pages': max(1, (total + page_size - 1) // page_size),
    }


@faces_router.get("/persons/{person_id}/faces")
async def get_person_faces(
    person_id: int, page: int = Query(1, ge=1),
    page_size: int = Query(200, ge=1, le=1000),
):
    from models.database import get_faces_db, Face, Person
    from sqlalchemy import select, func

    guest_policy = get_current_guest_policy()

    async with get_faces_db() as session:
        person = await session.get(Person, person_id)
        if not person:
            raise HTTPException(404, "人物不存在")
        if guest_policy is not None and person.is_hidden:
            raise HTTPException(403, "访客无权访问该人物")
        person_dict = person.to_dict()
        if guest_policy is not None and guest_policy.has_any_file_restriction:
            all_res = await session.execute(
                select(Face).where(Face.person_id == person_id).order_by(Face.det_score.desc(), Face.id)
            )
            all_faces = all_res.scalars().all()
            allowed_fids = set(await asyncio.to_thread(
                filter_file_ids_by_guest_scope_sync,
                guest_policy,
                [int(f.file_id) for f in all_faces],
            ))
            scoped_faces = [f for f in all_faces if int(f.file_id) in allowed_fids]
            if not scoped_faces:
                raise HTTPException(403, "访客无权访问该人物")
            person_dict['face_count'] = len(scoped_faces)
            person_dict['cover_face_id'] = int(scoped_faces[0].id)
            person_dict['cover_image'] = ''
            person_dict['cover_url'] = f'/api/faces/crop/{int(scoped_faces[0].id)}'
            total = len(scoped_faces)
            start_idx = (page - 1) * page_size
            faces = scoped_faces[start_idx:start_idx + page_size]
        else:
            total = int((await session.execute(
                select(func.count(Face.id)).where(Face.person_id == person_id)
            )).scalar() or 0)
            result = await session.execute(select(Face).where(
                Face.person_id == person_id
            ).order_by(Face.det_score.desc(), Face.id).offset((page - 1) * page_size).limit(page_size))
            faces = result.scalars().all()
        return {
            'person': person_dict, 'faces': [f.to_dict() for f in faces],
            'total': total, 'page': page, 'page_size': page_size,
            'pages': max(1, (total + page_size - 1) // page_size),
        }


@faces_router.post("/persons/{person_id}/toggle-hidden")
async def toggle_person_hidden(person_id: int):
    from models.database import get_faces_db, Person
    from datetime import datetime

    async with get_faces_db() as session:
        person = await session.get(Person, person_id)
        if not person:
            raise HTTPException(404, "人物不存在")
        person.is_hidden = 0 if person.is_hidden else 1
        person.updated_time = datetime.now()
        await session.flush()
        return {'id': person.id, 'is_hidden': person.is_hidden}


async def _sync_person_metadata_async(session, person):
    from models.database import Face
    from sqlalchemy import select, func
    from datetime import datetime

    count = int((await session.execute(
        select(func.count(Face.id)).where(Face.person_id == person.id)
    )).scalar() or 0)
    person.face_count = count
    if count == 0:
        person.cover_face_id = None
    else:
        cover_valid = False
        if person.cover_face_id is not None:
            cover_valid = (await session.execute(
                select(Face.id).where(
                    Face.id == person.cover_face_id,
                    Face.person_id == person.id,
                )
            )).first() is not None
        if not cover_valid:
            best_row = (await session.execute(
                select(Face.id)
                .where(Face.person_id == person.id)
                .order_by(Face.det_score.desc(), Face.id.asc())
                .limit(1)
            )).first()
            person.cover_face_id = best_row[0] if best_row else None
    person.updated_time = datetime.now()


@faces_router.put("/persons/{person_id}")
async def update_person(person_id: int, body: PersonUpdate):
    from models.database import get_faces_db, Person
    from datetime import datetime

    cleaned_name = body.name.strip()
    if not cleaned_name:
        raise HTTPException(422, "人物名称不能为空")

    async with get_faces_db() as session:
        person = await session.get(Person, person_id)
        if not person:
            raise HTTPException(404, "人物不存在")
        person.name = cleaned_name
        person.updated_time = datetime.now()
        await session.flush()
        return person.to_dict()


@faces_router.delete("/persons/{person_id}")
async def delete_person(person_id: int):
    from models.database import get_faces_db, Face, Person
    from sqlalchemy import update

    async with get_faces_db() as session:
        person = await session.get(Person, person_id)
        if not person:
            raise HTTPException(404, "人物不存在")
        await session.execute(update(Face).where(Face.person_id == person_id).values(person_id=None))
        await session.delete(person)
        return {'success': True}


@faces_router.post("/merge")
async def merge_persons(body: MergeRequest):
    if body.keep_id == body.merge_id:
        raise HTTPException(400, "不能将人物与自身合并")
    from services.face_recognition import get_face_service
    service = get_face_service()
    loop = asyncio.get_event_loop()
    try:
        success = await loop.run_in_executor(None, service.merge_persons, body.keep_id, body.merge_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not success:
        raise HTTPException(400, "合并失败")
    return {'success': True}


@faces_router.post("/scan/{file_id}")
async def scan_single(file_id: int):
    from services.face_recognition import get_face_service
    from services.remote_compute import RemoteComputeUnavailable
    service = get_face_service()
    loop = asyncio.get_event_loop()
    try:
        count = await loop.run_in_executor(None, service.scan_single_file, file_id)
    except RemoteComputeUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return {'faces_found': count}


@faces_router.post("/scan-batch")
async def scan_batch():
    raise HTTPException(410, "Legacy automatic scan-and-cluster is disabled; use the resumable CLI task")


@faces_router.post("/cluster")
async def run_cluster():
    raise HTTPException(410, "Implicit clustering is disabled; use face-cluster stage and explicit apply")


@faces_router.post("/recluster")
async def recluster():
    from models.database import get_faces_db, Face
    from sqlalchemy import select, func
    from services.face_recognition import get_face_service

    async with get_faces_db() as session:
        face_count = int((await session.execute(select(func.count(Face.id)))).scalar() or 0)
    remote_min_faces = int(os.environ.get(
        "AISMART_FACE_CLUSTER_REMOTE_MIN_FACES", "5000"
    ))
    from services import remote_compute as _rc
    remote_cluster_ready = await asyncio.to_thread(
        lambda: bool(_rc.should_try_remote("face_cluster") and _rc._candidate_targets("face_cluster"))
    )
    max_inline_faces = max(remote_min_faces, 100000) if remote_cluster_ready else remote_min_faces
    if face_count >= max_inline_faces:
        raise HTTPException(
            409,
            "Large-library recluster is blocked before destructive reset; use the staged face-cluster workflow",
        )

    service = get_face_service()
    loop = asyncio.get_event_loop()
    from services.remote_compute import RemoteComputeUnavailable
    try:
        return await loop.run_in_executor(None, service.recluster)
    except RemoteComputeUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except RuntimeError as exc:
        if "Large-library recluster is blocked" in str(exc):
            raise HTTPException(409, str(exc)) from exc
        raise


@faces_router.get("/file/{file_id}")
async def get_file_faces(file_id: int):
    from models.database import get_faces_db, Face, Person
    from sqlalchemy import select

    guest_policy = get_current_guest_policy()
    if guest_policy is not None:
        await asyncio.to_thread(assert_guest_can_access_file_id_sync, guest_policy, file_id)

    async with get_faces_db() as session:
        result = await session.execute(select(Face).where(Face.file_id == file_id))
        faces = result.scalars().all()
        data = []
        for f in faces:
            d = f.to_dict()
            if f.person_id:
                person = await session.get(Person, f.person_id)
                if guest_policy is not None and person and person.is_hidden:
                    d['person_id'] = None
                    d['person_name'] = ''
                else:
                    d['person_name'] = person.name if person else ''
            else:
                d['person_name'] = ''
            data.append(d)
        return data


@faces_router.post("/{face_id}/assign")
async def assign_face(face_id: int, body: AssignRequest):
    from models.database import get_faces_db, Face, Person

    async with get_faces_db() as session:
        face = await session.get(Face, face_id)
        if not face:
            raise HTTPException(404, "人脸不存在")
        person = await session.get(Person, body.person_id)
        if not person:
            raise HTTPException(404, "目标人物不存在")
        old_person_id = face.person_id
        face.person_id = body.person_id
        await session.flush()
        if old_person_id and old_person_id != body.person_id:
            old_person = await session.get(Person, old_person_id)
            if old_person:
                await _sync_person_metadata_async(session, old_person)
        await _sync_person_metadata_async(session, person)
        return {'success': True}


@faces_router.delete("/{face_id}")
async def delete_face(face_id: int):
    from models.database import get_faces_db, Face, Person

    async with get_faces_db() as session:
        face = await session.get(Face, face_id)
        if not face:
            raise HTTPException(404, "人脸不存在")
        old_person_id = face.person_id
        await session.delete(face)
        await session.flush()
        if old_person_id:
            person = await session.get(Person, old_person_id)
            if person:
                await _sync_person_metadata_async(session, person)
        return {'success': True}


@faces_router.get("/crop/{face_id}")
async def get_face_crop(face_id: int):
    """获取人脸裁剪图（从 BLOB 读取）"""
    from models.database import get_faces_db, Face, Person

    guest_policy = get_current_guest_policy()

    async with get_faces_db() as session:
        face = await session.get(Face, face_id)
        if not face or not face.face_image:
            raise HTTPException(404, "人脸裁剪图不存在")
        if guest_policy is not None:
            if face.person_id:
                person = await session.get(Person, face.person_id)
                if person and person.is_hidden:
                    raise HTTPException(403, "访客无权访问该人脸裁剪图")
            await asyncio.to_thread(assert_guest_can_access_file_id_sync, guest_policy, int(face.file_id))

        return Response(
            content=face.face_image,
            media_type=face.face_image_mime or 'image/jpeg',
            headers={
                "Cache-Control": "public, max-age=86400",
                "Content-Encoding": "identity",  # I-0571：裁剪图是 JPEG，禁止再 GZip
            },
        )
