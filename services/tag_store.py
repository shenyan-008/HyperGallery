# PURPOSE: Define authoritative tag-store boundaries, change records, and aggregate path identity. WHEN: Route tag reads, writes, migrations, or cache generations. MAINTAIN: Keep four source stores authoritative and the aggregate derived. DO NOT: Fall back to the legacy shared tag database or create the aggregate implicitly.
"""Source-bound tag store helpers."""

import json
import os
from pathlib import Path
import sqlite3

from sqlalchemy import text


TAG_STORE_SOURCES = ("wd", "ram", "scene", "user")
MODEL_TAG_SOURCES = frozenset(("wd", "ram", "scene"))
TAG_STORE_CHANGE_KINDS = frozenset(("replace_files", "delete_files", "sync_tags"))
TAG_STORE_CHANGE_PART_MAX_IDS = 4096
_PATH_ATTRIBUTES = {
    "wd": "TAGS_WD_DB_PATH",
    "ram": "TAGS_RAM_DB_PATH",
    "scene": "TAGS_SCENE_DB_PATH",
    "user": "TAGS_USER_DB_PATH",
}


def validate_tag_store_source(source: str) -> str:
    if not isinstance(source, str) or source not in TAG_STORE_SOURCES:
        raise ValueError(f"invalid tag store source: {source!r}")
    return source


def tag_store_path(source: str) -> str:
    import config

    source = validate_tag_store_source(source)
    return os.path.abspath(getattr(config, _PATH_ATTRIBUTES[source]))


def tag_aggregate_path() -> str:
    import config

    return os.path.abspath(config.TAGS_AGGREGATE_DB_PATH)


def format_tag_key(source: str, tag_id: int) -> str:
    source = validate_tag_store_source(source)
    tag_id = int(tag_id)
    if tag_id <= 0:
        raise ValueError("tag id must be positive")
    return f"{source}:{tag_id}"


def parse_tag_key(value: str) -> tuple[str, int]:
    if not isinstance(value, str) or value.count(":") != 1:
        raise ValueError("tag key must be <source>:<positive-id>")
    source, raw_id = value.split(":", 1)
    source = validate_tag_store_source(source)
    try:
        tag_id = int(raw_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("tag key id must be an integer") from exc
    if tag_id <= 0 or str(tag_id) != raw_id:
        raise ValueError("tag key id must be a canonical positive integer")
    return source, tag_id


def source_check_sql(source: str) -> str:
    source = validate_tag_store_source(source)
    if source in MODEL_TAG_SOURCES:
        return f"source = '{source}'"
    return "source NOT IN ('wd','ram','scene')"


def _normalized_change_parts(source, kind, file_ids, tag_ids):
    source = validate_tag_store_source(source)
    if kind not in TAG_STORE_CHANGE_KINDS:
        raise ValueError(f"invalid tag store change kind: {kind!r}")
    if not isinstance(file_ids, tuple) or not isinstance(tag_ids, tuple):
        raise ValueError("tag store change IDs must be tuples")

    def normalize(label, values):
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
               for value in values):
            raise ValueError(f"{label} must contain positive integers")
        if len(set(values)) != len(values):
            raise ValueError(f"{label} must not contain duplicates")
        return sorted(values)

    normalized_files = normalize("file_ids", file_ids)
    normalized_tags = normalize("tag_ids", tag_ids)
    if not normalized_files and not normalized_tags:
        raise ValueError("tag store change payload must not be empty")
    if kind in {"replace_files", "delete_files"} and not normalized_files:
        raise ValueError(f"{kind} requires file_ids")
    if kind == "sync_tags" and not normalized_tags:
        raise ValueError("sync_tags requires tag_ids")

    combined = [("file_ids", value) for value in normalized_files]
    combined.extend(("tag_ids", value) for value in normalized_tags)
    parts = []
    for offset in range(0, len(combined), TAG_STORE_CHANGE_PART_MAX_IDS):
        payload = {"source": source, "file_ids": [], "tag_ids": []}
        for label, value in combined[offset:offset + TAG_STORE_CHANGE_PART_MAX_IDS]:
            payload[label].append(value)
        parts.append(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return source, parts


def _assert_session_source(session, source):
    schema = session.execute(text(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='file_tags'"
    )).scalar_one_or_none()
    if not schema or source_check_sql(source) not in " ".join(str(schema).split()):
        raise RuntimeError(f"tag_store_source_mismatch: {source}")


async def _assert_async_session_source(session, source):
    result = await session.execute(text(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='file_tags'"
    ))
    schema = result.scalar_one_or_none()
    if not schema or source_check_sql(source) not in " ".join(str(schema).split()):
        raise RuntimeError(f"tag_store_source_mismatch: {source}")


def record_tag_store_change(
    session, *, source: str, kind: str,
    file_ids: tuple[int, ...] = (), tag_ids: tuple[int, ...] = (),
) -> int:
    source, parts = _normalized_change_parts(source, kind, file_ids, tag_ids)
    _assert_session_source(session, source)
    updated = session.execute(text(
        "UPDATE tag_store_meta SET generation = generation + 1 WHERE id = 1"
    ))
    if updated.rowcount != 1:
        raise RuntimeError(f"tag_store_meta_invalid: {source}")
    generation = int(session.execute(text(
        "SELECT generation FROM tag_store_meta WHERE id = 1"
    )).scalar_one())
    part_count = len(parts)
    for part_index, payload_json in enumerate(parts):
        session.execute(text(
            "INSERT INTO tag_store_changes "
            "(generation,part_index,part_count,kind,payload_json) "
            "VALUES (:generation,:part_index,:part_count,:kind,:payload_json)"
        ), {
            "generation": generation,
            "part_index": part_index,
            "part_count": part_count,
            "kind": kind,
            "payload_json": payload_json,
        })
    return generation


async def record_tag_store_change_async(
    session, *, source: str, kind: str,
    file_ids: tuple[int, ...] = (), tag_ids: tuple[int, ...] = (),
) -> int:
    source, parts = _normalized_change_parts(source, kind, file_ids, tag_ids)
    await _assert_async_session_source(session, source)
    updated = await session.execute(text(
        "UPDATE tag_store_meta SET generation = generation + 1 WHERE id = 1"
    ))
    if updated.rowcount != 1:
        raise RuntimeError(f"tag_store_meta_invalid: {source}")
    generation = int((await session.execute(text(
        "SELECT generation FROM tag_store_meta WHERE id = 1"
    ))).scalar_one())
    part_count = len(parts)
    for part_index, payload_json in enumerate(parts):
        await session.execute(text(
            "INSERT INTO tag_store_changes "
            "(generation,part_index,part_count,kind,payload_json) "
            "VALUES (:generation,:part_index,:part_count,:kind,:payload_json)"
        ), {
            "generation": generation,
            "part_index": part_index,
            "part_count": part_count,
            "kind": kind,
            "payload_json": payload_json,
        })
    return generation


def sqlite_readonly_uri(path: str | os.PathLike) -> str:
    """Build a properly percent-escaped SQLite read-only file: URI."""
    return Path(os.path.abspath(os.fspath(path))).as_uri() + "?mode=ro"


def read_tag_store_generation(source: str) -> int:
    path = tag_store_path(source)
    uri = sqlite_readonly_uri(path)
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA query_only=ON")
        row = connection.execute(
            "SELECT generation FROM tag_store_meta WHERE id = 1"
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise RuntimeError(f"tag_store_meta missing from {source} store")
    return int(row[0])


def read_all_tag_store_generations() -> tuple[int, int, int, int]:
    return tuple(read_tag_store_generation(source) for source in TAG_STORE_SOURCES)
