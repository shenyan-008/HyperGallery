"""Persistent, rebuildable tag-directory read model.

The four profile tag stores and ``files.db`` remain authoritative.  The
directory index is a disposable derived store: a complete snapshot is built
in a private SQLite file and published by an atomic JSON pointer; small
post-tag/file changes are applied transactionally to the active snapshot.
Physical SQLite file/WAL timestamps are diagnostics only; logical generations
are the freshness contract.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Iterable

from services import tag_store
from services import file_directory_ledger
from services.profile_lease import ProfileLease, ProfileLeaseBusy


logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
PATH_RULE_VERSION = 1
DEFAULT_WD_MIN_MILLI = 750
DEFAULT_RAM_MIN_MILLI = 750
DEFAULT_SCENE_TOP_K = 5
DEFAULT_CHUNK_SIZE = 10_000
MAX_SQLITE_IDS = 900
COVERING_FILTER_INDEX = "idx_tag_dir_members_filters_covering"
FILE_ORDER_INDEX = "idx_tag_dir_members_file_cover"
REQUIRED_MEMBER_INDEXES = (COVERING_FILTER_INDEX, FILE_ORDER_INDEX)


class TagDirectoryIndexError(RuntimeError):
    """The derived directory index cannot be safely used or built."""


class TagDirectoryIndexStale(TagDirectoryIndexError):
    """The source snapshot changed while the index was being updated."""


class TagDirectoryIndexLedgerGap(TagDirectoryIndexStale):
    """A logical source generation cannot be replayed continuously."""


class TagDirectoryIndexCancelled(TagDirectoryIndexError):
    """A controlled build cancellation left a resumable pending snapshot."""


@dataclass(frozen=True)
class IndexToken:
    """Small token compatible with the existing tag-directory cache contract."""

    revision: str

    @property
    def persistent(self) -> bool:
        return True

    @property
    def cache_identity(self):
        return ("tag-directory-index", self.revision)


@dataclass(frozen=True)
class IndexSnapshot:
    path: Path
    revision: str
    meta: dict[str, Any]
    schema_version: int = 2
    shard_map: dict[str, int] | None = None

    def shard_path(self, source: str, tag_id: int) -> Path:
        if self.schema_version == 3 and self.shard_map:
            from services.tag_directory_sharded import resolve_shard_path
            return resolve_shard_path(self.path, self.shard_map, source, tag_id)
        return self.path


_scheduler_lock = threading.RLock()
_scheduler_thread: threading.Thread | None = None
_pending_sources: set[str] = set()
_pending_file_ids: set[int] = set()
_last_scheduler_result: dict[str, Any] | None = None
_worker_launch_lock = threading.Lock()
_worker_process: subprocess.Popen | None = None
_worker_run_id: str | None = None
_writer_lease_tls = threading.local()


class _ReentrantWriterLease:
    """Allow nested same-thread calls (e.g. _update_index_locked -> build_full_index) to share the lease."""

    def __init__(self, inner: ProfileLease):
        self._inner = inner
        self._acquired_here = False

    def __enter__(self):
        depth = int(getattr(_writer_lease_tls, "depth", 0))
        if depth == 0:
            self._inner.__enter__()
            self._acquired_here = True
        _writer_lease_tls.depth = depth + 1
        return self

    def __exit__(self, exc_type, exc, tb):
        depth = max(0, int(getattr(_writer_lease_tls, "depth", 1)) - 1)
        _writer_lease_tls.depth = depth
        if self._acquired_here:
            self._acquired_here = False
            return self._inner.__exit__(exc_type, exc, tb)
        return False


def _writer_lease() -> _ReentrantWriterLease:
    return _ReentrantWriterLease(
        ProfileLease(
            _config().DATABASE_DIR,
            "tag-directory-index",
            lock_name=".tag_directory_index.lock",
            label="tag directory index",
        )
    )


def _ensure_logs_tmp_dir() -> Path:
    tmp_dir = Path(__file__).resolve().parents[1] / "logs" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_str = str(tmp_dir)
    os.environ["SQLITE_TMPDIR"] = tmp_str
    os.environ.setdefault("TEMP", tmp_str)
    os.environ.setdefault("TMP", tmp_str)
    return tmp_dir


def _configure_file_temp_store(connection: sqlite3.Connection) -> None:
    tmp_dir = _ensure_logs_tmp_dir()
    temp_mode = os.environ.get("AISMART_TAG_INDEX_TEMP_STORE", "FILE").strip().upper()
    if temp_mode not in {"MEMORY", "FILE"}:
        temp_mode = "FILE"
    connection.execute(f"PRAGMA temp_store = {temp_mode}")
    if temp_mode == "FILE":
        try:
            escaped = str(tmp_dir).replace("'", "''")
            connection.execute(f"PRAGMA temp_store_directory = '{escaped}'")
        except sqlite3.Error:
            pass


def _invalidate_directory_cache() -> None:
    """Evict the in-process directory cache after publishing a new revision."""
    try:
        from services import tag_query

        tag_query.invalidate_tag_directory_cache()
    except Exception:
        # The derived index must never turn a successful publication into a
        # request failure (for example while the application is shutting down).
        logger.debug("tag directory cache invalidation skipped", exc_info=True)


def _config():
    import config

    return config


def index_root() -> Path:
    """Return the profile-local derived index directory without creating it."""
    override = os.environ.get("AISMART_TAG_DIRECTORY_INDEX_DIR", "").strip()
    if override:
        return Path(override).resolve()
    config = _config()
    return (
        Path(config.DATABASE_DIR).resolve()
        / f"{config.DATABASE_PROFILE}_tag_directory_index"
    )


def pointer_path() -> Path:
    return index_root() / "current.json"


def _profile_name() -> str:
    return str(_config().DATABASE_PROFILE)


def is_enabled(profile: str | None = None) -> bool:
    """Enable every normal profile by default; allow an explicit opt-out."""
    selected = str(profile if profile is not None else _profile_name()).lower()
    raw = os.environ.get("AISMART_TAG_DIRECTORY_INDEX_PROFILES", "*").strip()
    if raw.lower() in {"", "0", "off", "false", "none", "disabled"}:
        return False
    values = {
        part.strip().lower()
        for part in raw.replace(";", ",").split(",")
        if part.strip()
    }
    return selected in values or "*" in values or "all" in values


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path_revision(path: Path) -> list[int]:
    try:
        stat = path.stat()
    except OSError:
        return [0, 0]
    return [int(stat.st_size), int(stat.st_mtime_ns)]


def _source_paths() -> dict[str, Path]:
    return {
        source: Path(tag_store.tag_store_path(source)).resolve()
        for source in tag_store.TAG_STORE_SOURCES
    }


def _db_revision(path: Path) -> dict[str, list[int]]:
    wal = Path(str(path) + "-wal")
    wal_revision = _path_revision(wal)
    # SQLite/SQLAlchemy may create or retimestamp an empty WAL while opening a
    # database.  A zero-byte WAL contains no frames and cannot represent a
    # data change, so its timestamp must not invalidate a published index.
    if wal_revision[0] == 0:
        wal_revision = [0, 0]
    return {
        "main": _path_revision(path),
        "wal": wal_revision,
    }


def _read_source_generations() -> dict[str, int]:
    values = tag_store.read_all_tag_store_generations()
    return {
        source: int(value)
        for source, value in zip(tag_store.TAG_STORE_SOURCES, values)
    }


def _physical_input_identity() -> dict[str, Any]:
    """Return physical file metadata for diagnostics only."""
    config = _config()
    return {
        "source_revisions": {
            source: _db_revision(path)
            for source, path in _source_paths().items()
        },
        "files_physical_revision": _db_revision(Path(config.DATABASE_PATH).resolve()),
    }


def _files_logical_revision() -> dict[str, Any]:
    try:
        return {
            "generation": file_directory_ledger.read_generation(_config().DATABASE_PATH),
            "path_rule_version": PATH_RULE_VERSION,
        }
    except (file_directory_ledger.FileDirectoryLedgerError, OSError, sqlite3.Error):
        # Direct unit callers can build a synthetic index before init_db.  The
        # missing marker is retained in the identity so a later real migration
        # cannot accidentally treat that snapshot as current.
        return {
            "generation": None,
            "path_rule_version": PATH_RULE_VERSION,
            "schema": "missing",
        }


def _input_stat_identity() -> dict[str, Any]:
    """Return the cheap logical identity used for freshness checks."""
    generations = _read_source_generations()
    return {
        "profile": _profile_name(),
        "schema_version": SCHEMA_VERSION,
        "source_revisions": {
            source: {"generation": int(generations.get(source, 0))}
            for source in tag_store.TAG_STORE_SOURCES
        },
        "files_revision": _files_logical_revision(),
        "source_generations": generations,
    }


def _input_identity() -> dict[str, Any]:
    return _input_stat_identity()


def _identity_key(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _canonical_path(value: str | None) -> str:
    """Normalize a relative path for portable storage and reject traversal."""
    raw = str(value or "").replace("\\", "/")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError("relative path must not be absolute")
    text = raw.strip("/")
    if not text:
        return ""
    parts = text.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("relative path contains an invalid component")
    return "/".join(parts)


def _directory_parts(relative_path: str) -> list[str]:
    parts = relative_path.split("/") if relative_path else []
    return ["/".join(parts[:depth]) for depth in range(1, len(parts))]


def _leaf_directory(relative_path: str) -> str:
    directories = _directory_parts(relative_path)
    return directories[-1] if directories else ""


def _month_key(value: Any) -> str:
    if value is None:
        return "unknown"
    text = str(value)
    # The files table stores ISO-like timestamps.  Keep only the month because
    # the public timeline filter is month-granular; unknown remains explicit.
    if len(text) >= 7 and text[4] == "-" and text[7:8] in {"", "-", " ", "T"}:
        return text[:7]
    # A non-null but malformed timestamp is neither a valid month nor the
    # live query's explicit NULL/unknown bucket.
    return "invalid"


def _is_default_spec(spec: Any) -> bool:
    policy = getattr(spec, "policy", None)
    return bool(
        getattr(policy, "wd_min_milli", None) == DEFAULT_WD_MIN_MILLI
        and getattr(policy, "ram_min_milli", None) == DEFAULT_RAM_MIN_MILLI
        and getattr(policy, "scene_top_k", None) == DEFAULT_SCENE_TOP_K
        and not getattr(spec, "timeline", "")
        and not getattr(spec, "file_type", "")
        and not getattr(spec, "extensions", ())
        and not getattr(spec, "folder", "")
    )


def _source_and_tag(spec: Any) -> tuple[str, int]:
    source = str(getattr(spec, "source", ""))
    tag_id = int(getattr(spec, "tag_id", 0))
    if source not in tag_store.TAG_STORE_SOURCES or tag_id <= 0:
        raise ValueError("invalid tag query source or id")
    return source, tag_id


def _default_eligible(source: str, confidence: int, rank: int | None, excluded: int) -> bool:
    if int(excluded or 0):
        return False
    if source in {"wd", "ram"}:
        return int(confidence or 0) >= DEFAULT_WD_MIN_MILLI
    if source == "scene":
        return rank is not None and int(rank) <= DEFAULT_SCENE_TOP_K
    return True


def _parse_timeline(value: str | None) -> set[str] | None:
    selected: set[str] = set()
    for part in str(value or "").split(","):
        item = part.strip()
        if item == "unknown":
            selected.add("unknown")
            continue
        if len(item) != 7 or item[4] != "-":
            continue
        try:
            year, month = int(item[:4]), int(item[5:])
        except ValueError:
            continue
        if 1970 <= year <= 2100 and 1 <= month <= 12:
            selected.add(f"{year:04d}-{month:02d}")
    return selected or None


def _member_filter_sql(spec: Any, alias: str = "m") -> tuple[str, list[Any]]:
    source, _tag_id = _source_and_tag(spec)
    clauses = [f"{alias}.source=?", f"{alias}.is_excluded=0"]
    params: list[Any] = [source]
    policy = getattr(spec, "policy", None)
    if source in {"wd", "ram"}:
        threshold = int(
            getattr(policy, "wd_min_milli" if source == "wd" else "ram_min_milli", 750)
        )
        clauses.append(f"{alias}.confidence>=?")
        params.append(threshold)
    elif source == "scene":
        top_k = int(getattr(policy, "scene_top_k", DEFAULT_SCENE_TOP_K))
        clauses.append(f"{alias}.rank IS NOT NULL AND {alias}.rank<=?")
        params.append(top_k)
    file_type = str(getattr(spec, "file_type", "") or "")
    if file_type in {"image", "video"}:
        clauses.append(f"{alias}.file_type=?")
        params.append(file_type)
    extensions = tuple(getattr(spec, "extensions", ()) or ())
    if extensions:
        placeholders = ",".join("?" for _ in extensions)
        clauses.append(f"{alias}.extension IN ({placeholders})")
        params.extend(str(value).lower() for value in extensions)
    timeline = _parse_timeline(getattr(spec, "timeline", ""))
    if timeline:
        placeholders = ",".join("?" for _ in timeline)
        clauses.append(f"{alias}.month_key IN ({placeholders})")
        params.extend(sorted(timeline))
    return " AND ".join(clauses), params


def _connect_index(
    path: Path,
    *,
    readonly: bool,
    timeout: float = 60,
) -> sqlite3.Connection:
    if readonly:
        connection = sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro", uri=True, timeout=float(timeout)
        )
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(
            "PRAGMA busy_timeout=%d" % max(1, int(float(timeout) * 1000))
        )
    else:
        connection = sqlite3.connect(str(path.resolve()), timeout=float(timeout))
        connection.execute("PRAGMA busy_timeout=60000")
        _configure_file_temp_store(connection)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
    connection.row_factory = sqlite3.Row
    return connection


def _configure_bulk_threads(connection: sqlite3.Connection) -> int:
    """Enable SQLite auxiliary worker threads for parallel external merge-sort and CREATE INDEX."""
    threads = min(16, max(2, (os.cpu_count() or 4) // 2))
    try:
        connection.execute(f"PRAGMA threads={threads}")
    except sqlite3.Error:
        return 0
    return threads


_INDEX_DDL_STATEMENTS = (
    (
        "idx_tag_dir_members_file",
        "CREATE INDEX IF NOT EXISTS idx_tag_dir_members_file ON members(source, file_id)",
    ),
    (
        "idx_tag_dir_members_tag_path",
        "CREATE INDEX IF NOT EXISTS idx_tag_dir_members_tag_path ON members(source, tag_id, leaf_path_id)",
    ),
    (
        "idx_tag_dir_members_filters_covering",
        "CREATE INDEX IF NOT EXISTS idx_tag_dir_members_filters_covering "
        "ON members(source, tag_id, confidence, file_type, extension, month_key, leaf_path_id, is_excluded)",
    ),
    (
        "idx_tag_dir_members_file_cover",
        "CREATE INDEX IF NOT EXISTS idx_tag_dir_members_file_cover "
        "ON members(source, tag_id, file_id, confidence, rank, file_type, extension, month_key, leaf_path_id, is_excluded)",
    ),
    (
        "idx_tag_dir_nodes_lookup",
        "CREATE INDEX IF NOT EXISTS idx_tag_dir_nodes_lookup "
        "ON nodes(source, tag_id, parent_path_id, file_count DESC, path_id)",
    ),
)


def _create_indexes(connection: sqlite3.Connection) -> None:
    """Create read-path indexes one by one with per-index commits and multithreaded sorting."""
    _configure_file_temp_store(connection)
    _configure_bulk_threads(connection)
    for idx_name, ddl in _INDEX_DDL_STATEMENTS:
        ts = time.monotonic()
        connection.execute(ddl)
        connection.commit()
        logger.debug("tag directory index ready: %s (%.2fs)", idx_name, time.monotonic() - ts)


def _index_columns(connection: sqlite3.Connection, name: str) -> list[str]:
    if not str(name).replace("_", "").isalnum():
        raise ValueError("invalid index name")
    return [str(row[2]) for row in connection.execute("PRAGMA index_info('%s')" % name)]


def _missing_member_indexes(path: Path) -> list[str]:
    """Return the required member indexes a snapshot still lacks."""
    try:
        connection = _connect_index(path, readonly=True, timeout=5)
    except sqlite3.Error:
        return list(REQUIRED_MEMBER_INDEXES)
    try:
        missing = []
        for name in REQUIRED_MEMBER_INDEXES:
            columns = _index_columns(connection, name)
            if name == COVERING_FILTER_INDEX:
                ok = "is_excluded" in columns
            else:
                ok = "file_id" in columns and "leaf_path_id" in columns
            if not ok:
                missing.append(name)
        return missing
    except sqlite3.Error:
        return list(REQUIRED_MEMBER_INDEXES)
    finally:
        connection.close()


def upgrade_index_storage() -> dict[str, Any]:
    """Add the covering member-filter index to the current snapshot in place.

    Only a missing secondary index is created; rows, meta, pointer and the
    published revision stay untouched, so a repeated call is a no-op.
    """
    with _writer_lease():
        snapshot = _snapshot(require_current=True)
        if snapshot is None:
            return {"status": "stale", "upgraded": False, "available": False}
        if not _missing_member_indexes(snapshot.path):
            return {
                "status": "ready",
                "upgraded": False,
                "available": True,
                "database": snapshot.path.name,
            }
        started = time.perf_counter()
        connection = _connect_index(snapshot.path, readonly=False, timeout=600)
        try:
            _create_indexes(connection)
            connection.commit()
        finally:
            connection.close()
        _invalidate_directory_cache()
        logger.info(
            "tag directory index storage upgraded: %s in %.1fs",
            snapshot.path.name,
            time.perf_counter() - started,
        )
        return {
            "status": "ready",
            "upgraded": True,
            "available": True,
            "database": snapshot.path.name,
            "seconds": round(time.perf_counter() - started, 3),
        }


def _schema(
    connection: sqlite3.Connection,
    *,
    create_indexes: bool = True,
) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS index_meta (
            id INTEGER PRIMARY KEY CHECK(id=1),
            schema_version INTEGER NOT NULL,
            profile TEXT NOT NULL,
            state TEXT NOT NULL,
            source_generations_json TEXT NOT NULL,
            source_revisions_json TEXT NOT NULL,
            files_revision_json TEXT NOT NULL,
            progress_json TEXT NOT NULL,
            revision TEXT NOT NULL,
            built_at TEXT,
            updated_at TEXT,
            error TEXT
        );
        CREATE TABLE IF NOT EXISTS paths (
            path_id INTEGER PRIMARY KEY,
            canonical_path TEXT NOT NULL UNIQUE,
            parent_path_id INTEGER,
            name TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS members (
            source TEXT NOT NULL,
            tag_id INTEGER NOT NULL,
            file_id INTEGER NOT NULL,
            leaf_path_id INTEGER NOT NULL,
            confidence INTEGER NOT NULL,
            rank INTEGER,
            file_type TEXT NOT NULL,
            extension TEXT NOT NULL,
            month_key TEXT NOT NULL,
            is_excluded INTEGER NOT NULL,
            PRIMARY KEY(source, tag_id, file_id)
        );
        CREATE TABLE IF NOT EXISTS nodes (
            source TEXT NOT NULL,
            tag_id INTEGER NOT NULL,
            parent_path_id INTEGER NOT NULL,
            path_id INTEGER NOT NULL,
            file_count INTEGER NOT NULL,
            has_children INTEGER NOT NULL,
            PRIMARY KEY(source, tag_id, parent_path_id, path_id)
        );
        CREATE TABLE IF NOT EXISTS tag_months (
            source TEXT NOT NULL,
            tag_id INTEGER NOT NULL,
            month_key TEXT NOT NULL,
            file_count INTEGER NOT NULL,
            PRIMARY KEY(source, tag_id, month_key)
        );
        CREATE TABLE IF NOT EXISTS applied_changes (
            source TEXT NOT NULL,
            generation INTEGER NOT NULL,
            change_id INTEGER NOT NULL,
            PRIMARY KEY(source, generation)
        );
        """
    )
    connection.execute(
        "INSERT OR IGNORE INTO paths(path_id,canonical_path,parent_path_id,name) "
        "VALUES(0,'',NULL,'')"
    )
    if create_indexes:
        _create_indexes(connection)


def _meta(connection: sqlite3.Connection) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT id,schema_version,profile,state,source_generations_json,"
        "source_revisions_json,files_revision_json,progress_json,revision,"
        "built_at,updated_at,error FROM index_meta WHERE id=1"
    ).fetchone()
    if row is None:
        return None
    result = dict(row)
    for key in (
        "source_generations_json",
        "source_revisions_json",
        "files_revision_json",
        "progress_json",
    ):
        try:
            result[key[:-5]] = json.loads(result.pop(key))
        except (TypeError, ValueError, json.JSONDecodeError):
            raise TagDirectoryIndexError("index metadata JSON is invalid")
    return result


def _write_meta(
    connection: sqlite3.Connection,
    *,
    state: str,
    identity: dict[str, Any],
    revision: str,
    progress: dict[str, Any] | None = None,
    built_at: str | None = None,
    error: str | None = None,
) -> None:
    old = _meta(connection) or {}
    progress_value = progress if progress is not None else old.get("progress", {})
    built_value = built_at if built_at is not None else old.get("built_at")
    connection.execute(
        "INSERT INTO index_meta(id,schema_version,profile,state,"
        "source_generations_json,source_revisions_json,files_revision_json,"
        "progress_json,revision,built_at,updated_at,error) VALUES(1,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET schema_version=excluded.schema_version,"
        "profile=excluded.profile,state=excluded.state,"
        "source_generations_json=excluded.source_generations_json,"
        "source_revisions_json=excluded.source_revisions_json,"
        "files_revision_json=excluded.files_revision_json,"
        "progress_json=excluded.progress_json,revision=excluded.revision,"
        "built_at=excluded.built_at,updated_at=excluded.updated_at,error=excluded.error",
        (
            SCHEMA_VERSION,
            _profile_name(),
            state,
            json.dumps(identity.get("source_generations", {}), sort_keys=True),
            json.dumps(identity.get("source_revisions", {}), sort_keys=True),
            json.dumps(identity.get("files_revision", {}), sort_keys=True),
            json.dumps(progress_value, sort_keys=True),
            str(revision),
            built_value,
            _now_iso(),
            error,
        ),
    )


def _pointer() -> dict[str, Any] | None:
    path = pointer_path()
    if path.is_symlink():
        raise TagDirectoryIndexError("directory index pointer is a symlink")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TagDirectoryIndexError("directory index pointer is invalid") from exc
    if not isinstance(payload, dict):
        raise TagDirectoryIndexError("directory index pointer is invalid")
    name = payload.get("database")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise TagDirectoryIndexError("directory index pointer path is unsafe")
    return payload


def _snapshot(*, require_current: bool = True) -> IndexSnapshot | None:
    payload = _pointer()
    if payload is None:
        return None
    root = index_root().resolve()
    candidate = root / str(payload["database"])
    if candidate.is_symlink():
        raise TagDirectoryIndexError("directory index database is a symlink")
    database = candidate.resolve()
    try:
        database.relative_to(root)
    except ValueError as exc:
        raise TagDirectoryIndexError("directory index escaped its profile directory") from exc

    # Schema v3: sharded snapshot directory containing manifest.json + shard-<source>-<k>.sqlite
    if database.is_dir():
        from services.tag_directory_sharded import SHARDED_SCHEMA_VERSION, read_manifest
        manifest = read_manifest(database)
        if (
            not manifest
            or int(manifest.get("schema_version", 0)) != SHARDED_SCHEMA_VERSION
            or str(manifest.get("profile")) != _profile_name()
            or manifest.get("state") != "ready"
            or not isinstance(manifest.get("shard_map"), dict)
        ):
            return None
        revision = str(manifest.get("revision") or payload.get("revision") or "")
        snapshot = IndexSnapshot(
            database,
            revision,
            manifest,
            schema_version=SHARDED_SCHEMA_VERSION,
            shard_map={str(k): int(v) for k, v in manifest["shard_map"].items()},
        )
        if require_current:
            current = _input_stat_identity()
            if (
                manifest.get("source_revisions") != current.get("source_revisions")
                or manifest.get("files_revision") != current.get("files_revision")
            ):
                return None
        return snapshot

    # Schema v2: legacy single-file SQLite snapshot (100% backward compatible)
    if not database.is_file():
        return None
    connection = _connect_index(database, readonly=True)
    try:
        meta = _meta(connection)
    finally:
        connection.close()
    if not meta or int(meta.get("schema_version", 0)) != SCHEMA_VERSION:
        return None
    if str(meta.get("profile")) != _profile_name() or meta.get("state") != "ready":
        return None
    revision = str(meta.get("revision") or payload.get("revision") or "")
    snapshot = IndexSnapshot(database, revision, meta, schema_version=SCHEMA_VERSION)
    if require_current:
        current = _input_stat_identity()
        if (
            meta.get("source_revisions") != current.get("source_revisions")
            or meta.get("files_revision") != current.get("files_revision")
        ):
            return None
    return snapshot


def _pending_status() -> dict[str, Any] | None:
    """Prefer the newest compatible resumable checkpoint without starting work."""
    root = index_root()
    try:
        candidates = [
            path for path in root.glob("pending-*.sqlite")
            if path.is_file() and not path.is_symlink()
        ]
    except OSError:
        return None
    try:
        candidates.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
    except OSError:
        # A concurrently finished/removed pending file is harmless; status is
        # best-effort and the next lifecycle check will read the new state.
        return None
    incompatible_fallback = None
    for path in candidates:
        try:
            connection = _connect_index(path, readonly=True, timeout=1)
            try:
                meta = _meta(connection)
            finally:
                connection.close()
            if not meta:
                continue
            name = path.name
            run_id = name[len("pending-"):-len(".sqlite")]
            result = {
                "run_id": run_id,
                "database": str(path.resolve()),
                "schema_version": int(meta.get("schema_version", 0)),
                "profile": str(meta.get("profile") or ""),
                "state": str(meta.get("state") or "unknown"),
                "source_generations": meta.get("source_generations", {}),
                "source_revisions": meta.get("source_revisions", {}),
                "files_revision": meta.get("files_revision", {}),
                "progress": meta.get("progress", {}),
                "updated_at": meta.get("updated_at"),
                "error": meta.get("error"),
            }
            compatible = (
                result["schema_version"] == SCHEMA_VERSION
                and result["profile"] == _profile_name()
            )
            if compatible:
                return result
            if incompatible_fallback is None:
                incompatible_fallback = result
        except (OSError, sqlite3.Error, TagDirectoryIndexError):
            continue
    return incompatible_fallback


def _files_row_count() -> int | None:
    path = Path(_config().DATABASE_PATH).resolve()
    if not path.is_file():
        return None
    try:
        connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)
        connection.execute("PRAGMA query_only=ON")
        try:
            row = connection.execute("SELECT COUNT(*) FROM files").fetchone()
        finally:
            connection.close()
        return int(row[0] if row else 0)
    except (OSError, sqlite3.Error):
        return None


def _automatic_run_id(identity: dict[str, Any]) -> str:
    digest = hashlib.sha256(_identity_key(identity).encode("utf-8")).hexdigest()[:20]
    return "auto-" + digest


def _watch_worker(process: subprocess.Popen) -> None:
    """Resume coalesced logical changes after the full worker releases its lease."""
    global _worker_process, _worker_run_id, _scheduler_thread
    return_code = process.wait()
    with _worker_launch_lock:
        if _worker_process is process:
            _worker_process = None
            _worker_run_id = None
    with _scheduler_lock:
        has_pending = bool(_pending_sources or _pending_file_ids)
        if has_pending and (_scheduler_thread is None or not _scheduler_thread.is_alive()):
            _scheduler_thread = threading.Thread(
                target=_scheduler_loop,
                name="tag-directory-index-update",
                daemon=True,
            )
            thread = _scheduler_thread
        else:
            thread = None
    if thread is not None:
        thread.start()
    # A successful publication can already be behind if a supported write
    # committed between its final identity check and this watcher.  Reconcile
    # that logical delta once.  A failed same-identity pending build is never
    # restarted here, which prevents a silent retry loop.
    try:
        state = status()
        pending = state.get("pending") or {}
        pending_state = str(pending.get("state") or "")
        current_identity = _input_identity()
        pending_matches = (
            pending.get("source_revisions") == current_identity.get("source_revisions")
            and pending.get("files_revision") == current_identity.get("files_revision")
            and pending.get("source_generations") == current_identity.get("source_generations")
        )
        try:
            compatible_current = _snapshot(require_current=False)
        except Exception:
            compatible_current = None
        automatic_run_id = _automatic_run_id(current_identity)
        orphan_exists = any(
            (index_root() / f"snapshot-{candidate}.sqlite").is_file()
            for candidate in (automatic_run_id, automatic_run_id + "-rebuild")
        )
        should_reconcile = (
            not state.get("available")
            and pending_state not in {"building", "cancelled", "ready"}
            and (
                (bool(pending) and not pending_matches)
                or (return_code == 0 and compatible_current is not None)
                or orphan_exists
            )
        )
        if should_reconcile:
            result = ensure_index_background(reason="worker-finished")
            logger.info(
                "tag directory index post-worker reconcile: rc=%s status=%s",
                return_code,
                result.get("status", "unknown"),
            )
        elif return_code:
            logger.error(
                "tag directory index worker stopped with rc=%s; pending_state=%s",
                return_code,
                pending_state or "none",
            )
    except Exception:
        logger.warning("tag directory index post-worker check failed", exc_info=True)


def _build_worker_pythonpath(project_root: Path, raw_pythonpath: str) -> str:
    """Keep project root and in-workspace env site-packages while dropping foreign venvs."""
    root_resolved = project_root.resolve()
    entries: list[str] = [str(root_resolved)]
    seen = {os.path.normcase(str(root_resolved))}
    for part in str(raw_pythonpath or "").split(os.pathsep):
        cleaned = part.strip()
        if not cleaned:
            continue
        try:
            candidate = Path(cleaned).resolve()
            candidate.relative_to(root_resolved)
        except (OSError, ValueError):
            continue
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            entries.append(str(candidate))
    return os.pathsep.join(entries)


def _spawn_worker(
    *, run_id: str, resume: bool = False, ensure_indexes: bool = False
) -> dict[str, Any]:
    global _worker_process, _worker_run_id
    with _worker_launch_lock:
        if _worker_process is not None and _worker_process.poll() is None:
            return {
                "status": "already_running",
                "pid": _worker_process.pid,
                "run_id": _worker_run_id or run_id,
            }
        root = index_root()
        root.mkdir(parents=True, exist_ok=True)
        output_path = root / f"worker-{run_id}.out"
        error_path = root / f"worker-{run_id}.err"
        if ensure_indexes:
            mode = "--ensure-indexes"
        elif resume:
            mode = "--resume"
        else:
            mode = "--backfill"
        project_root = Path(__file__).resolve().parents[1]
        command = [
            sys.executable,
            str(project_root / "cli.py"),
            "--profile", str(_config().CURRENT_PROFILE),
            "task", "tag-directory-index",
            mode,
            "--run-id", run_id,
        ]
        environment = os.environ.copy()
        logs_tmp = str(_ensure_logs_tmp_dir())
        environment["SQLITE_TMPDIR"] = logs_tmp
        environment["TEMP"] = logs_tmp
        environment["TMP"] = logs_tmp
        environment["PYTHONPATH"] = _build_worker_pythonpath(
            project_root, environment.get("PYTHONPATH", "")
        )
        environment["AISMART_TAG_DIRECTORY_INDEX_WORKER"] = "1"
        creationflags = 0
        start_new_session = False
        if os.name == "nt":
            creationflags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        else:
            start_new_session = True
        with output_path.open("ab") as output, error_path.open("ab") as error:
            _worker_process = subprocess.Popen(
                command,
                cwd=str(Path(__file__).resolve().parents[1]),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=error,
                creationflags=creationflags,
                start_new_session=start_new_session,
                close_fds=True,
            )
            _worker_run_id = run_id
        threading.Thread(
            target=_watch_worker,
            args=(_worker_process,),
            name="tag-directory-index-worker-watch",
            daemon=True,
        ).start()
        return {
            "status": "started",
            "pid": _worker_process.pid,
            "run_id": run_id,
            "resume": bool(resume),
            "ensure_indexes": bool(ensure_indexes),
            "output": str(output_path),
            "error": str(error_path),
        }


def ensure_index_background(
    *, reason: str = "startup", scan_complete: bool = False,
    force_full: bool = False,
) -> dict[str, Any]:
    """Ensure a profile has a current index without blocking the caller."""
    if os.environ.get("AISMART_DISABLE_TAG_DIRECTORY_AUTOBUILD", "").strip() == "1":
        return {"status": "disabled_by_environment", "available": False}
    if not is_enabled():
        return {"status": "disabled", "available": False}
    count = _files_row_count()
    if count is None:
        return {"status": "waiting_for_database", "available": False}
    if count == 0 and not scan_complete:
        return {"status": "waiting_for_scan", "available": False}
    state = status()
    if state.get("available") and state.get("state") == "ready":
        result = {"status": "ready", "available": True}
        snapshot = None
        try:
            with _writer_lease():
                snapshot = _snapshot(require_current=True)
                payload = _pointer()
                if snapshot is not None and payload is not None:
                    expected = {
                        "schema_version": SCHEMA_VERSION,
                        "profile": _profile_name(),
                        "database": snapshot.path.name,
                        "revision": snapshot.revision,
                        "source_generations": snapshot.meta.get(
                            "source_generations", {}
                        ),
                    }
                    if any(payload.get(key) != value for key, value in expected.items()):
                        _write_pointer({**expected, "published_at": _now_iso()})
                        _invalidate_directory_cache()
                        result["pointer_refreshed"] = True
        except ProfileLeaseBusy:
            pass
        if (
            snapshot is not None
            and not state.get("pending")
            and _missing_member_indexes(snapshot.path)
        ):
            upgrade = _spawn_worker(
                run_id="indexes-" + snapshot.path.stem,
                ensure_indexes=True,
            )
            upgrade["reason"] = str(reason)
            return upgrade
        return result
    # A compatible snapshot that is merely behind a logical generation should
    # catch up from the ledgers; reserve a full backfill for a missing or
    # incompatible snapshot.
    try:
        compatible = _snapshot(require_current=False)
    except Exception:
        compatible = None
    if compatible is not None and not force_full:
        return {
            "status": "sync_queued",
            "sync": schedule_after_file_change(wait=False),
            "reason": str(reason),
        }
    identity = _input_identity()
    pending = state.get("pending")
    if pending and pending.get("run_id"):
        pending_state = str(pending.get("state") or "")
        pending_matches = (
            pending.get("source_revisions") == identity.get("source_revisions")
            and pending.get("files_revision") == identity.get("files_revision")
            and pending.get("source_generations") == identity.get("source_generations")
        )
        if (
            pending_state in {"building", "cancelled", "ready"}
            and int(pending.get("schema_version", 0)) == SCHEMA_VERSION
            and str(pending.get("profile") or "") == _profile_name()
            and pending_matches
        ):
            result = _spawn_worker(run_id=str(pending["run_id"]), resume=True)
            result["reason"] = str(reason)
            return result
        if (
            int(pending.get("schema_version", 0)) == SCHEMA_VERSION
            and str(pending.get("profile") or "") == _profile_name()
            and pending_matches
        ):
            return {
                "status": "blocked_pending",
                "available": False,
                "run_id": str(pending["run_id"]),
                "pending": str(pending.get("database") or ""),
                "error": pending.get("error"),
                "reason": str(reason),
            }
    run_id = _automatic_run_id(identity)
    recovered = _recover_matching_snapshot(run_id, identity)
    if recovered is not None and recovered.get("status") == "recovered":
        recovered["reason"] = str(reason)
        return recovered
    if recovered is not None:
        # One deterministic bypass is enough to replace a corrupt/conflicting
        # orphan.  If that bypass also exists and is incompatible, stop and
        # report instead of creating an unbounded family of snapshots.
        run_id += "-rebuild"
        recovered = _recover_matching_snapshot(run_id, identity)
        if recovered is not None:
            if recovered.get("status") == "recovered":
                recovered["reason"] = str(reason)
                return recovered
            recovered["reason"] = str(reason)
            return recovered
    pending_path = _pending_path(run_id)
    if pending_path.exists():
        return {
            "status": "blocked_pending",
            "available": False,
            "run_id": run_id,
            "pending": str(pending_path),
            "reason": str(reason),
        }
    result = _spawn_worker(run_id=run_id, resume=False)
    result["reason"] = str(reason)
    return result


def status() -> dict[str, Any]:
    """Return status without starting a build or changing any database."""
    if not is_enabled():
        return {"state": "disabled", "available": False}
    try:
        payload = _pointer()
    except (OSError, sqlite3.Error, TagDirectoryIndexError) as exc:
        result = {"state": "failed", "error": str(exc), "available": False}
        pending = _pending_status()
        if pending is not None:
            result["pending"] = pending
        return result
    pending = _pending_status()
    if payload is None:
        if pending is not None:
            return {
                "state": pending.get("state", "building"),
                "available": False,
                "pending": pending,
            }
        return {"state": "missing", "available": False}
    try:
        snapshot = _snapshot(require_current=False)
    except (OSError, sqlite3.Error, TagDirectoryIndexError) as exc:
        result = {"state": "failed", "error": str(exc), "available": False}
        if pending is not None:
            result["pending"] = pending
        return result
    if snapshot is None:
        result = {
            "state": "stale",
            "available": False,
            "database": payload.get("database"),
        }
        if pending is not None:
            result["pending"] = pending
        return result
    result = {
        "state": str(snapshot.meta.get("state") or "unknown"),
        "available": True,
        "database": str(snapshot.path),
        "revision": snapshot.revision,
        "built_at": snapshot.meta.get("built_at"),
        "updated_at": snapshot.meta.get("updated_at"),
        "source_generations": snapshot.meta.get("source_generations", {}),
        "files_generation": (snapshot.meta.get("files_revision") or {}).get("generation"),
        "physical_revisions": _physical_input_identity(),
    }
    with _scheduler_lock:
        if _last_scheduler_result is not None:
            result["last_scheduler_result"] = dict(_last_scheduler_result)
    if pending is not None:
        result["pending"] = pending
    try:
        if _snapshot(require_current=True) is None:
            result["state"] = "stale"
            result["available"] = False
    except (OSError, sqlite3.Error, TagDirectoryIndexError) as exc:
        result["state"] = "failed"
        result["available"] = False
        result["error"] = str(exc)
    return result


def current_revision() -> str | None:
    """Return the current published revision without scanning tag rows."""
    if not is_enabled():
        return None
    try:
        snapshot = _snapshot(require_current=True)
    except (OSError, sqlite3.Error, TagDirectoryIndexError):
        return None
    return snapshot.revision if snapshot is not None else None


class _PathRegistry:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.ids = {
            str(row[1]): int(row[0])
            for row in connection.execute(
                "SELECT path_id,canonical_path FROM paths"
            ).fetchall()
        }
        self.rows = {
            int(row[0]): (str(row[1]), None if row[2] is None else int(row[2]), str(row[3]))
            for row in connection.execute(
                "SELECT path_id,canonical_path,parent_path_id,name FROM paths"
            ).fetchall()
        }
        self.next_id = max(self.rows, default=-1) + 1

    def ensure(self, path: str) -> int:
        normalized = _canonical_path(path)
        existing = self.ids.get(normalized)
        if existing is not None:
            return existing
        parent = "/".join(normalized.split("/")[:-1]) if normalized else ""
        parent_id = self.ensure(parent) if normalized else None
        path_id = self.next_id
        self.next_id += 1
        name = normalized.rsplit("/", 1)[-1] if normalized else ""
        self.connection.execute(
            "INSERT INTO paths(path_id,canonical_path,parent_path_id,name) VALUES(?,?,?,?)",
            (path_id, normalized, parent_id, name),
        )
        self.ids[normalized] = path_id
        self.rows[path_id] = (normalized, parent_id, name)
        return path_id

    def chain(self, path_id: int) -> list[int]:
        result: list[int] = []
        current = int(path_id)
        seen: set[int] = set()
        while current and current not in seen:
            seen.add(current)
            result.append(current)
            row = self.rows.get(current)
            if row is None or row[1] is None:
                break
            current = int(row[1])
        return result


def _iter_source_batches(
    source: str,
    *,
    after: tuple[int, int, str] | None = None,
    batch_size: int = DEFAULT_CHUNK_SIZE,
):
    """Stream one source with one read connection instead of reopening it per batch."""
    paths = _source_paths()
    source_path = paths[source]
    files_path = Path(_config().DATABASE_PATH).resolve()
    connection = sqlite3.connect(source_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    connection.execute("PRAGMA query_only=ON")
    try:
        connection.execute(
            "ATTACH DATABASE ? AS live_files",
            (files_path.resolve().as_uri() + "?mode=ro",),
        )
        params: list[Any] = []
        cursor_sql = ""
        if after is not None:
            cursor_sql = (
                " AND (ft.file_id>? OR (ft.file_id=? AND ft.tag_id>? ) "
                "OR (ft.file_id=? AND ft.tag_id=? AND COALESCE(ft.source,'')>?))"
            )
            params.extend((int(after[0]), int(after[0]), int(after[1]), int(after[0]), int(after[1]), str(after[2])))
        cursor = connection.execute(
            "SELECT ft.file_id,ft.tag_id,COALESCE(ft.confidence,0),ft.rank,"
            "COALESCE(ft.source,''),f.relative_path,f.file_type,f.extension,"
            "f.modified_time,f.is_excluded "
            "FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id "
            f"WHERE 1=1{cursor_sql} "
            "ORDER BY ft.file_id,ft.tag_id,COALESCE(ft.source,'')",
            tuple(params),
        )
        while True:
            rows = cursor.fetchmany(max(1, int(batch_size)))
            if not rows:
                break
            yield rows
    finally:
        connection.close()


def _normalize_rows(source: str, rows: Iterable[sqlite3.Row | tuple]) -> list[dict[str, Any]]:
    normalized: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        (
            file_id, tag_id, confidence, rank, _row_source, raw_path,
            file_type, extension, modified_time, excluded,
        ) = row
        relative = _canonical_path(raw_path)
        key = (int(tag_id), int(file_id))
        candidate = {
            "source": source,
            "tag_id": int(tag_id),
            "file_id": int(file_id),
            "relative_path": relative,
            "confidence": int(confidence or 0),
            "rank": None if rank is None else int(rank),
            "file_type": str(file_type or ""),
            "extension": str(extension or "").lower(),
            "month_key": _month_key(modified_time),
            # The live query uses ``f.is_excluded=0``; NULL is therefore not
            # eligible and must not be silently converted to an included row.
            "is_excluded": 1 if excluded is None else int(excluded),
        }
        old = normalized.get(key)
        if old is None:
            normalized[key] = candidate
            continue
        old["confidence"] = max(int(old["confidence"]), int(candidate["confidence"]))
        old_rank, new_rank = old.get("rank"), candidate.get("rank")
        if old_rank is None:
            old["rank"] = new_rank
        elif new_rank is not None:
            old["rank"] = min(int(old_rank), int(new_rank))
    return list(normalized.values())


def _insert_members(
    connection: sqlite3.Connection,
    registry: _PathRegistry,
    rows: Iterable[dict[str, Any]],
) -> int:
    payload = []
    count = 0
    for row in rows:
        leaf_id = registry.ensure(_leaf_directory(row["relative_path"]))
        payload.append((
            row["source"], row["tag_id"], row["file_id"], leaf_id,
            row["confidence"], row["rank"], row["file_type"], row["extension"],
            row["month_key"], row["is_excluded"],
        ))
        count += 1
    if payload:
        connection.executemany(
            "INSERT INTO members(source,tag_id,file_id,leaf_path_id,confidence,rank,"
            "file_type,extension,month_key,is_excluded) VALUES(?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(source,tag_id,file_id) DO UPDATE SET "
            "leaf_path_id=excluded.leaf_path_id,"
            "confidence=MAX(members.confidence,excluded.confidence),"
            "rank=CASE WHEN members.rank IS NULL THEN excluded.rank "
            "WHEN excluded.rank IS NULL THEN members.rank "
            "ELSE MIN(members.rank,excluded.rank) END,"
            "file_type=excluded.file_type,extension=excluded.extension,"
            "month_key=excluded.month_key,is_excluded=excluded.is_excluded",
            payload,
        )
    return count


def _build_nodes(
    connection: sqlite3.Connection,
    *,
    cancel_event: threading.Event | None = None,
) -> int:
    registry = _PathRegistry(connection)
    connection.execute("DELETE FROM nodes")
    rows = connection.execute(
        "SELECT source,tag_id,leaf_path_id,COUNT(*) AS file_count "
        "FROM members WHERE "
        "is_excluded=0 AND ("
        "(source IN ('wd','ram') AND confidence>=750) OR "
        "(source='scene' AND rank IS NOT NULL AND rank<=5) OR "
        "source='user') "
        "GROUP BY source,tag_id,leaf_path_id "
        "ORDER BY source,tag_id,leaf_path_id"
    )
    current_key: tuple[str, int] | None = None
    counts: dict[int, int] = {}
    inserted = 0

    def flush(key: tuple[str, int] | None) -> None:
        nonlocal inserted
        if key is None or not counts:
            return
        source, tag_id = key
        payload = []
        tag_parent_ids = {
            int(registry.rows[child_id][1])
            for child_id in counts
            if registry.rows[child_id][1] is not None
        }
        for path_id, file_count in counts.items():
            path, parent_id, _name = registry.rows[path_id]
            # Children must be scoped to this tag, not merely to the global
            # file tree.  A directory that has descendants in another tag
            # must not render an expandable arrow here.
            has_children = int(path_id in tag_parent_ids)
            payload.append((source, tag_id, int(parent_id or 0), path_id, int(file_count), has_children))
        connection.executemany(
            "INSERT INTO nodes(source,tag_id,parent_path_id,path_id,file_count,has_children) "
            "VALUES(?,?,?,?,?,?)",
            payload,
        )
        inserted += len(payload)

    for source, tag_id, leaf_path_id, file_count in rows:
        if cancel_event is not None and cancel_event.is_set():
            raise TagDirectoryIndexCancelled("tag directory index node build cancelled")
        key = (str(source), int(tag_id))
        if current_key is None:
            current_key = key
        elif key != current_key:
            flush(current_key)
            counts.clear()
            current_key = key
        for path_id in registry.chain(int(leaf_path_id)):
            counts[path_id] = counts.get(path_id, 0) + int(file_count)
    flush(current_key)
    return inserted


def _has_tag_months_table(connection: sqlite3.Connection) -> bool:
    return bool(connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tag_months'"
    ).fetchone())


def _build_tag_months(connection: sqlite3.Connection) -> int:
    """Pre-aggregate default-policy per-month counts so 4M+ tag totals & timelines answer in <1ms."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS tag_months (
            source TEXT NOT NULL,
            tag_id INTEGER NOT NULL,
            month_key TEXT NOT NULL,
            file_count INTEGER NOT NULL,
            PRIMARY KEY(source, tag_id, month_key)
        )
        """
    )
    connection.execute("DELETE FROM tag_months")
    cur = connection.execute(
        "INSERT INTO tag_months(source, tag_id, month_key, file_count) "
        "SELECT source, tag_id, month_key, COUNT(*) "
        "FROM members WHERE "
        "is_excluded=0 AND ("
        "(source IN ('wd','ram') AND confidence>=750) OR "
        "(source='scene' AND rank IS NOT NULL AND rank<=5) OR "
        "source='user') "
        "GROUP BY source, tag_id, month_key"
    )
    return max(0, int(cur.rowcount or 0))


def _write_pointer(payload: dict[str, Any]) -> None:
    root = index_root()
    root.mkdir(parents=True, exist_ok=True)
    target = pointer_path()
    temporary = root / f"current.json.tmp-{uuid.uuid4().hex}"
    encoded = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with temporary.open("wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def _new_run_id(prefix: str) -> str:
    return f"{prefix}-{int(time.time())}-{uuid.uuid4().hex[:10]}"


def _safe_run_id(value: str) -> str:
    text = str(value or "")
    if (
        not text
        or Path(text).name != text
        or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for ch in text)
    ):
        raise ValueError("invalid tag directory index run id")
    return text


def _pending_path(run_id: str) -> Path:
    return index_root() / f"pending-{run_id}.sqlite"


def _recover_matching_snapshot(
    run_id: str, identity: dict[str, Any],
) -> dict[str, Any] | None:
    """Recover a pointer after a crash between snapshot rename and pointer write."""
    run_id = _safe_run_id(run_id)
    root = index_root().resolve()
    snapshot = (root / f"snapshot-{run_id}.sqlite").resolve()
    if not snapshot.exists():
        return None
    if snapshot.is_symlink() or not snapshot.is_file():
        return {
            "status": "blocked_snapshot",
            "available": False,
            "run_id": run_id,
            "snapshot": str(snapshot),
            "error": "snapshot path is unsafe",
        }
    try:
        snapshot.relative_to(root)
        connection = _connect_index(snapshot, readonly=True, timeout=5)
        try:
            meta = _meta(connection)
        finally:
            connection.close()
    except (OSError, sqlite3.Error, TagDirectoryIndexError, ValueError) as exc:
        return {
            "status": "blocked_snapshot",
            "available": False,
            "run_id": run_id,
            "snapshot": str(snapshot),
            "error": str(exc),
        }
    matching = bool(
        meta
        and int(meta.get("schema_version", 0)) == SCHEMA_VERSION
        and str(meta.get("profile") or "") == _profile_name()
        and str(meta.get("state") or "") == "ready"
        and meta.get("source_revisions") == identity.get("source_revisions")
        and meta.get("files_revision") == identity.get("files_revision")
        and meta.get("source_generations") == identity.get("source_generations")
    )
    if not matching:
        return {
            "status": "blocked_snapshot",
            "available": False,
            "run_id": run_id,
            "snapshot": str(snapshot),
            "error": "snapshot logical identity is incompatible",
        }
    revision = str(meta.get("revision") or _identity_key(identity))
    _write_pointer({
        "schema_version": SCHEMA_VERSION,
        "profile": _profile_name(),
        "database": snapshot.name,
        "revision": revision,
        "source_generations": identity.get("source_generations", {}),
        "published_at": _now_iso(),
    })
    _purge_unreferenced_index_files(root, snapshot.name)
    _invalidate_directory_cache()
    return {
        "status": "recovered",
        "available": True,
        "run_id": run_id,
        "database": str(snapshot),
        "revision": revision,
    }


def _purge_unreferenced_index_files(root: Path, active_snapshot_name: str) -> list[str]:
    """Delete all superseded snapshot-*.sqlite* and stale pending-*.sqlite* files not referenced by current.json."""
    removed: list[str] = []
    keep_names = {
        active_snapshot_name,
        f"{active_snapshot_name}-wal",
        f"{active_snapshot_name}-shm",
    }
    for pattern in ("snapshot-*", "pending-*"):
        for candidate in sorted(root.glob(pattern)):
            if candidate.name in keep_names:
                continue
            if candidate.is_symlink():
                continue
            try:
                if candidate.is_dir():
                    import shutil
                    shutil.rmtree(candidate)
                    removed.append(candidate.name)
                elif candidate.is_file():
                    candidate.unlink()
                    removed.append(candidate.name)
            except OSError:
                logger.debug("deferred unlink of superseded tag index file: %s", candidate)
    return removed


def _publish_pending(pending: Path, identity: dict[str, Any], run_id: str, revision: str) -> Path:
    root = index_root().resolve()
    snapshot_name = f"snapshot-{run_id}.sqlite"
    snapshot = (root / snapshot_name).resolve()
    if snapshot.exists():
        raise FileExistsError(f"snapshot already exists: {snapshot}")
    for sidecar in (f"{pending}-wal", f"{pending}-shm"):
        try:
            Path(sidecar).unlink(missing_ok=True)
        except OSError:
            pass
    os.rename(pending, snapshot)
    _write_pointer({
        "schema_version": SCHEMA_VERSION,
        "profile": _profile_name(),
        "database": snapshot_name,
        "revision": revision,
        "source_generations": identity.get("source_generations", {}),
        "published_at": _now_iso(),
    })
    _purge_unreferenced_index_files(root, snapshot_name)
    return snapshot


def _build_bulk_cache_kb() -> int:
    """Choose a large SQLite page cache for scratch backfill builds based on host/cgroup RAM."""
    try:
        from services.memory_guard import get_sqlite_memory_profile
        tier = get_sqlite_memory_profile().get("tier", "high")
    except Exception:
        tier = "high"
    if tier == "low":
        return -131072    # 128 MiB
    if tier == "medium":
        return -262144    # 256 MiB
    return -1048576       # 1 GiB


def _bulk_load_members_sql(
    connection: sqlite3.Connection,
    *,
    identity: dict[str, Any],
    revision: str,
    progress: dict[str, Any],
    cancel_event: threading.Event | None = None,
) -> int:
    """
    Fast pure-SQL sequential member backfill for fresh full index builds.

    1. Streams ``files.db`` once (~4.58M rows) into ``temp._file_meta`` and registers
       directory ``paths`` once per file instead of once per tag row (~500M rows).
    2. For each tag store, ATTACHes read-only and executes a single C-level
       ``INSERT INTO members ... SELECT ... GROUP BY ft.tag_id, ft.file_id
       ORDER BY ft.tag_id, ft.file_id`` so inserts append sequentially to the
       ``PRIMARY KEY(source, tag_id, file_id)`` B-Tree with zero random page thrashing.
    """
    files_path = Path(_config().DATABASE_PATH).resolve()
    registry = _PathRegistry(connection)
    connection.execute(
        """
        CREATE TEMP TABLE _file_meta (
            file_id INTEGER PRIMARY KEY,
            leaf_path_id INTEGER NOT NULL,
            file_type TEXT NOT NULL,
            extension TEXT NOT NULL,
            month_key TEXT NOT NULL,
            is_excluded INTEGER NOT NULL
        )
        """
    )

    t0 = time.monotonic()
    files_conn = sqlite3.connect(files_path.as_uri() + "?mode=ro", uri=True, timeout=60)
    files_conn.execute("PRAGMA query_only=ON")
    try:
        cursor = files_conn.execute(
            "SELECT id, relative_path, file_type, extension, modified_time, is_excluded "
            "FROM files ORDER BY id"
        )
        file_rows_loaded = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise TagDirectoryIndexCancelled("tag directory index build cancelled")
            batch = cursor.fetchmany(50000)
            if not batch:
                break
            payload = []
            for fid, raw_path, file_type, extension, modified_time, excluded in batch:
                leaf_id = registry.ensure(_leaf_directory(_canonical_path(raw_path)))
                payload.append((
                    int(fid),
                    leaf_id,
                    str(file_type or ""),
                    str(extension or "").lower(),
                    _month_key(modified_time),
                    1 if excluded is None else int(excluded),
                ))
            connection.executemany(
                "INSERT INTO temp._file_meta(file_id,leaf_path_id,file_type,extension,month_key,is_excluded) "
                "VALUES(?,?,?,?,?,?)",
                payload,
            )
            file_rows_loaded += len(payload)
        connection.commit()
    finally:
        files_conn.close()
    logger.info(
        "tag directory index bulk file_meta ready: %d files in %.2fs",
        file_rows_loaded, time.monotonic() - t0,
    )

    source_paths = _source_paths()
    start_source_index = int(progress.get("source_index", 0) or 0)
    total_inserted = 0
    for source_index, source in enumerate(tag_store.TAG_STORE_SOURCES):
        if source_index < start_source_index:
            continue
        if cancel_event is not None and cancel_event.is_set():
            raise TagDirectoryIndexCancelled("tag directory index build cancelled")
        src_path = source_paths[source].resolve()
        if not src_path.is_file():
            progress["source_index"] = source_index + 1
            _write_meta(connection, state="building", identity=identity, revision=revision, progress=progress)
            connection.commit()
            continue
        ts = time.monotonic()
        connection.execute("ATTACH DATABASE ? AS _src_tag", (str(src_path),))
        try:
            has_table = connection.execute(
                "SELECT 1 FROM _src_tag.sqlite_master WHERE type='table' AND name='file_tags'"
            ).fetchone()
            inserted = 0
            if has_table:
                # If resuming an interrupted run where a partial source was never committed,
                # DELETE any stray rows for this source before the clean sequential bulk insert.
                if start_source_index > 0 and source_index == start_source_index:
                    connection.execute("DELETE FROM members WHERE source=?", (source,))
                cur = connection.execute(
                    "INSERT INTO members("
                    "source,tag_id,file_id,leaf_path_id,confidence,rank,"
                    "file_type,extension,month_key,is_excluded"
                    ") "
                    "SELECT "
                    "?, ft.tag_id, ft.file_id, fm.leaf_path_id, "
                    "MAX(COALESCE(ft.confidence, 0)), MIN(ft.rank), "
                    "fm.file_type, fm.extension, fm.month_key, fm.is_excluded "
                    "FROM _src_tag.file_tags ft "
                    "JOIN temp._file_meta fm ON fm.file_id = ft.file_id "
                    "GROUP BY ft.tag_id, ft.file_id "
                    "ORDER BY ft.tag_id, ft.file_id",
                    (source,),
                )
                inserted = max(0, int(cur.rowcount or 0))
            total_inserted += inserted
            progress["source_index"] = source_index + 1
            progress["rows_seen"] = int(progress.get("rows_seen", 0)) + inserted
            _write_meta(connection, state="building", identity=identity, revision=revision, progress=progress)
            connection.commit()
            logger.info(
                "tag directory index bulk source=%s inserted=%d in %.2fs",
                source, inserted, time.monotonic() - ts,
            )
        finally:
            try:
                connection.execute("DETACH DATABASE _src_tag")
            except sqlite3.Error:
                pass

    connection.execute("DROP TABLE IF EXISTS temp._file_meta")
    connection.commit()
    return total_inserted


_AUTO_SHARDED_MIN_BYTES = 500 * 1024 * 1024  # 500 MiB total tag store DBs -> auto v3 multi-process sharded


def _should_use_sharded_full_build(
    *,
    run_id: str | None = None,
    resume: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> bool:
    """Decide whether full rebuild should automatically use v3 multi-process sharded builder."""
    raw_override = str(os.environ.get("AISMART_TAG_INDEX_SHARDED", "")).strip().lower()
    if raw_override in {"1", "true", "yes", "on"}:
        return True
    if raw_override in {"0", "false", "no", "off"}:
        return False

    if resume and run_id:
        safe_id = _safe_run_id(run_id)
        if (index_root() / f"pending-{safe_id}").is_dir():
            return True
        if _pending_path(safe_id).is_file():
            return False

    # Preserve v2 single-file path when caller explicitly specifies a custom small chunk_size (e.g. unit tests)
    if chunk_size != DEFAULT_CHUNK_SIZE:
        return False

    try:
        min_bytes = int(os.environ.get("AISMART_TAG_INDEX_SHARDED_MIN_BYTES", str(_AUTO_SHARDED_MIN_BYTES)))
    except ValueError:
        min_bytes = _AUTO_SHARDED_MIN_BYTES

    total_bytes = 0
    for src_path in _source_paths().values():
        try:
            if src_path.is_file():
                total_bytes += src_path.stat().st_size
        except OSError:
            pass
    return total_bytes >= max(1, min_bytes)


def _build_full_index_locked(
    *,
    run_id: str | None = None,
    resume: bool = False,
    force: bool = False,
    cancel_event: threading.Event | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Build and publish a complete index in an isolated pending database."""
    if _should_use_sharded_full_build(run_id=run_id, resume=resume, chunk_size=chunk_size):
        from services.tag_directory_sharded import build_sharded_full_index
        logger.info("Tag directory index auto-selected v3 multi-process sharded builder (large library)")
        return build_sharded_full_index(
            run_id=run_id,
            resume=resume,
            force=force,
            publish_pointer=True,
        )
    file_directory_ledger.ensure_schema_path(_config().DATABASE_PATH)
    run_id = _safe_run_id(run_id or _new_run_id("backfill"))
    pending = _pending_path(run_id)
    if resume and (not pending.is_file() or pending.is_symlink()):
        raise FileNotFoundError(f"pending index does not exist: {pending}")
    if force and not resume and pending.is_file() and not pending.is_symlink():
        for suffix in ("", "-wal", "-shm"):
            try:
                Path(f"{pending}{suffix}").unlink(missing_ok=True)
            except OSError:
                pass
    if not resume and (pending.exists() or pending.is_symlink()):
        raise FileExistsError(f"pending index already exists: {pending}")
    root = index_root()
    root.mkdir(parents=True, exist_ok=True)
    identity = _input_identity()
    revision = _identity_key(identity)
    connection = None
    total_members = 0
    progress: dict[str, Any] = {}
    use_fast_bulk_sql = (not resume) and (int(chunk_size) == DEFAULT_CHUNK_SIZE)
    try:
        if resume:
            connection = _connect_index(pending, readonly=False)
            connection.execute(f"PRAGMA cache_size={_build_bulk_cache_kb()}")
            _configure_bulk_threads(connection)
            _schema(connection, create_indexes=False)
            old = _meta(connection)
            if (
                not old
                or int(old.get("schema_version", 0)) != SCHEMA_VERSION
                or str(old.get("profile")) != _profile_name()
            ):
                raise TagDirectoryIndexError("pending index profile mismatch")
            if (
                old.get("source_revisions") != identity.get("source_revisions")
                or old.get("files_revision") != identity.get("files_revision")
                or old.get("source_generations") != identity.get("source_generations")
            ):
                raise TagDirectoryIndexStale(
                    "pending index input changed; start a new backfill run"
                )
            progress = dict(old.get("progress") or {})
            phase = str(progress.get("phase") or "")
            if phase not in {"members", "nodes", "indexes", "ready"}:
                raise TagDirectoryIndexError("pending index progress is invalid")
            if progress.get("mode") == "bulk_sql" and int(chunk_size) == DEFAULT_CHUNK_SIZE:
                use_fast_bulk_sql = True
            if phase == "members":
                try:
                    source_index = int(progress.get("source_index", 0))
                except (TypeError, ValueError) as exc:
                    raise TagDirectoryIndexError(
                        "pending index source cursor is invalid"
                    ) from exc
                if not 0 <= source_index <= len(tag_store.TAG_STORE_SOURCES):
                    raise TagDirectoryIndexError(
                        "pending index source cursor is invalid"
                    )
                if not isinstance(progress.get("cursors", {}), dict):
                    raise TagDirectoryIndexError(
                        "pending index cursors are invalid"
                    )
        else:
            _ensure_logs_tmp_dir()
            connection = sqlite3.connect(str(pending), timeout=60)
            connection.row_factory = sqlite3.Row
            # Use crash-safe DELETE journal (only 1 commit per source/index -> <1% overhead)
            # so interrupted runs can cleanly resume from the last completed source or index.
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute(f"PRAGMA cache_size={_build_bulk_cache_kb()}")
            _configure_bulk_threads(connection)
            _configure_file_temp_store(connection)
            _schema(connection, create_indexes=False)
            progress = {
                "phase": "members",
                "source_index": 0,
                "cursors": {},
                **({"mode": "bulk_sql"} if use_fast_bulk_sql else {}),
            }
            _write_meta(
                connection, state="building", identity=identity,
                revision=revision, progress=progress, error=None,
            )
            connection.commit()
        if progress.get("phase") == "members":
            if use_fast_bulk_sql:
                total_members = _bulk_load_members_sql(
                    connection,
                    identity=identity,
                    revision=revision,
                    progress=progress,
                    cancel_event=cancel_event,
                )
            else:
                for source_index, source in enumerate(tag_store.TAG_STORE_SOURCES):
                    if source_index < int(progress.get("source_index", 0)):
                        continue
                    cursor_value = progress.get("cursors", {}).get(source)
                    after = None
                    if isinstance(cursor_value, list) and len(cursor_value) == 3:
                        after = (int(cursor_value[0]), int(cursor_value[1]), str(cursor_value[2]))
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise TagDirectoryIndexCancelled("tag directory index build cancelled")
                        registry = _PathRegistry(connection)
                        saw_rows = False
                        for rows in _iter_source_batches(
                            source, after=after, batch_size=max(1, int(chunk_size))
                        ):
                            if cancel_event is not None and cancel_event.is_set():
                                raise TagDirectoryIndexCancelled(
                                    "tag directory index build cancelled"
                                )
                            saw_rows = True
                            normalized = _normalize_rows(source, rows)
                            total_members += _insert_members(connection, registry, normalized)
                            last = rows[-1]
                            after = (int(last[0]), int(last[1]), str(last[4] or ""))
                            progress.setdefault("cursors", {})[source] = list(after)
                            progress["source_index"] = source_index
                            progress["rows_seen"] = int(progress.get("rows_seen", 0)) + len(rows)
                            _write_meta(connection, state="building", identity=identity,
                                         revision=revision, progress=progress)
                            connection.commit()
                        # Empty sources still advance the source cursor.
                        progress["source_index"] = source_index + 1
                        progress.setdefault("cursors", {}).pop(source, None)
                        if saw_rows or source_index + 1 <= len(tag_store.TAG_STORE_SOURCES):
                            _write_meta(connection, state="building", identity=identity,
                                        revision=revision, progress=progress)
                            connection.commit()
                        break
        if progress.get("phase") != "indexes":
            progress["phase"] = "nodes"
            _write_meta(connection, state="building", identity=identity,
                        revision=revision, progress=progress)
            connection.commit()
            node_count = _build_nodes(connection, cancel_event=cancel_event)
            _build_tag_months(connection)
            _seed_applied_changes(connection, identity.get("source_generations", {}))
            progress["phase"] = "indexes"
            _write_meta(connection, state="building", identity=identity,
                        revision=revision, progress=progress)
            connection.commit()
        else:
            node_count = int(connection.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
        # Building secondary indexes one by one with per-index commits allows
        # an interrupted build to resume and skip already-committed indexes.
        _create_indexes(connection)
        connection.commit()
        final_identity = _input_identity()
        if final_identity != identity:
            raise TagDirectoryIndexStale("tag/files input changed during full index build")
        final_revision = _identity_key(final_identity)
        _write_meta(
            connection, state="ready", identity=final_identity,
            revision=final_revision, progress={"phase": "ready", "rows_seen": progress.get("rows_seen", 0)},
            built_at=_now_iso(), error=None,
        )
        connection.commit()
        total_members = int(
            connection.execute("SELECT COUNT(*) FROM members").fetchone()[0]
        )
        # A resumed pending file is opened in WAL mode by _connect_index.  Seal
        # that local WAL before renaming the main file; otherwise the snapshot
        # rename could leave rows behind in a sidecar named after the pending
        # path.  This checkpoint touches only the disposable pending file.
        if resume:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.commit()
        elif use_fast_bulk_sql:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.commit()
        connection.close()
        connection = None
        published = _publish_pending(pending, final_identity, run_id, final_revision)
        _invalidate_directory_cache()
        return {
            "status": "ready",
            "run_id": run_id,
            "database": str(published),
            "members": int(total_members),
            "nodes": int(node_count),
            "revision": final_revision,
        }
    except TagDirectoryIndexCancelled as exc:
        if connection is not None:
            connection.rollback()
            _write_meta(connection, state="cancelled", identity=identity,
                        revision=revision, progress=progress, error=str(exc))
            connection.commit()
        return {"status": "cancelled", "run_id": run_id, "pending": str(pending), "error": str(exc)}
    except Exception as exc:
        if connection is not None:
            connection.rollback()
            try:
                _write_meta(connection, state="stale", identity=identity,
                            revision=revision, progress=progress, error=str(exc))
                connection.commit()
            except Exception:
                connection.rollback()
        raise
    finally:
        if connection is not None:
            connection.close()


def build_full_index(
    *,
    run_id: str | None = None,
    resume: bool = False,
    force: bool = False,
    cancel_event: threading.Event | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Build under the cross-process profile writer lease."""
    try:
        with _writer_lease():
            return _build_full_index_locked(
                run_id=run_id,
                resume=resume,
                force=force,
                cancel_event=cancel_event,
                chunk_size=chunk_size,
            )
    except ProfileLeaseBusy:
        return {"status": "already_running", "available": False}


def _ids_chunks(values: Iterable[int], size: int = MAX_SQLITE_IDS):
    items = list(dict.fromkeys(int(value) for value in values if int(value) > 0))
    for offset in range(0, len(items), size):
        yield items[offset:offset + size]


def _normalize_file_ids(values: Iterable[int] | str | None) -> set[int]:
    if values is None:
        return set()
    raw_values = values.split(",") if isinstance(values, str) else values
    result: set[int] = set()
    for value in raw_values:
        if isinstance(value, bool):
            raise ValueError("file ids must be positive integers")
        if isinstance(value, str) and not value.strip():
            continue
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("file ids must be positive integers") from exc
        if number <= 0:
            continue
        if isinstance(value, float) and number != value:
            raise ValueError("file ids must be positive integers")
        result.add(number)
    return result


def _read_changes(
    source: str,
    after_generation: int,
    *,
    include_cursors: bool = False,
) -> tuple[set[int], set[int], int, int] | tuple[
    set[int], set[int], int, int, dict[int, int]
]:
    path = _source_paths()[source]
    connection = _connect_index(path, readonly=True)
    try:
        current_row = connection.execute(
            "SELECT generation FROM tag_store_meta WHERE id=1"
        ).fetchone()
        rows = connection.execute(
            "SELECT generation,part_index,part_count,id,kind,payload_json "
            "FROM tag_store_changes WHERE generation>? ORDER BY generation,part_index",
            (int(after_generation),),
        ).fetchall()
        max_row = connection.execute(
            "SELECT MAX(id) FROM tag_store_changes WHERE generation<=?",
            (int(current_row[0]) if current_row is not None else 0,),
        ).fetchone()
    finally:
        connection.close()
    if current_row is None:
        raise TagDirectoryIndexLedgerGap(
            f"tag store generation missing for {source}"
        )
    current_generation = int(current_row[0])
    if current_generation < int(after_generation):
        raise TagDirectoryIndexLedgerGap(
            f"tag store generation moved backwards for {source}"
        )
    files: set[int] = set()
    tags: set[int] = set()
    max_generation = int(after_generation)
    max_change_id = int((max_row[0] if max_row else 0) or 0)
    generation_change_ids: dict[int, int] = {}
    grouped: dict[int, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        grouped[int(row[0])].append(row)
        max_generation = max(max_generation, int(row[0]))
    if grouped and max(grouped) > current_generation:
        raise TagDirectoryIndexLedgerGap(
            f"change ledger generation is ahead of metadata for {source}"
        )
    expected = int(after_generation) + 1
    for generation in sorted(grouped):
        if generation != expected:
            raise TagDirectoryIndexLedgerGap(
                f"change ledger gap for {source}: expected {expected}, got {generation}"
            )
        generation_rows = grouped[generation]
        part_counts = {int(row[2]) for row in generation_rows}
        if len(part_counts) != 1:
            raise TagDirectoryIndexLedgerGap(
                f"incomplete change generation for {source}: {generation}"
            )
        part_count = next(iter(part_counts))
        part_indexes = [int(row[1]) for row in generation_rows]
        if (
            part_count <= 0
            or len(generation_rows) != part_count
            or sorted(part_indexes) != list(range(part_count))
        ):
            raise TagDirectoryIndexLedgerGap(
                f"incomplete change generation for {source}: {generation}"
            )
        generation_kinds = {str(row[4] or "") for row in generation_rows}
        if len(generation_kinds) != 1:
            raise TagDirectoryIndexLedgerGap(
                f"mixed change kinds for {source}: {generation}"
            )
        expected += 1
        for row in generation_rows:
            kind = str(row[4] or "")
            if kind not in tag_store.TAG_STORE_CHANGE_KINDS:
                raise TagDirectoryIndexLedgerGap(
                    f"invalid change kind for {source}: {kind}"
                )
            try:
                payload = json.loads(row[5])
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise TagDirectoryIndexLedgerGap("invalid change payload") from exc
            if not isinstance(payload, dict) or payload.get("source") != source:
                raise TagDirectoryIndexLedgerGap(
                    f"change payload source mismatch for {source}"
                )
            parsed_lists: dict[str, list[int]] = {}
            for key, target in (("file_ids", files), ("tag_ids", tags)):
                values = payload.get(key, [])
                if not isinstance(values, list):
                    raise TagDirectoryIndexLedgerGap("invalid change id list")
                normalized: list[int] = []
                for value in values:
                    if type(value) is not int:
                        raise TagDirectoryIndexLedgerGap("invalid change id")
                    number = int(value)
                    if number <= 0:
                        raise TagDirectoryIndexLedgerGap("invalid change id")
                    normalized.append(number)
                if len(set(normalized)) != len(normalized):
                    raise TagDirectoryIndexLedgerGap("duplicate change id")
                parsed_lists[key] = normalized
                target.update(normalized)
            if kind in {"replace_files", "delete_files"} and not parsed_lists["file_ids"]:
                raise TagDirectoryIndexLedgerGap("file change payload is empty")
            if kind == "sync_tags" and not parsed_lists["tag_ids"]:
                raise TagDirectoryIndexLedgerGap("tag change payload is empty")
        generation_change_ids[generation] = max(int(row[3]) for row in generation_rows)
    if current_generation >= expected:
        raise TagDirectoryIndexLedgerGap(
            f"change ledger gap for {source}: expected {expected}, current {current_generation}"
        )
    result = (files, tags, max_generation, max_change_id)
    if include_cursors:
        return (*result, generation_change_ids)
    return result


def _seed_applied_changes(
    connection: sqlite3.Connection,
    generations: dict[str, int],
) -> None:
    """Record the source ledger cursors captured by a completed full build."""
    for source in tag_store.TAG_STORE_SOURCES:
        source_connection = _connect_index(_source_paths()[source], readonly=True)
        try:
            rows = source_connection.execute(
                "SELECT generation,MAX(id) FROM tag_store_changes "
                "GROUP BY generation ORDER BY generation"
            ).fetchall()
        finally:
            source_connection.close()
        payload = [(source, 0, 0)]
        payload.extend(
            (source, int(row[0]), int(row[1] or 0))
            for row in rows
            if int(row[0]) > 0
        )
        target = int(generations.get(source, 0))
        payload = [row for row in payload if int(row[1]) <= target]
        if not payload:
            payload = [(source, target, 0)]
        connection.executemany(
            "INSERT OR REPLACE INTO applied_changes(source,generation,change_id) "
            "VALUES(?,?,?)",
            payload,
        )
    files_generation = file_directory_ledger.read_generation(_config().DATABASE_PATH)
    files_connection = _connect_index(Path(_config().DATABASE_PATH), readonly=True)
    try:
        row = files_connection.execute(
            "SELECT MAX(id) FROM file_directory_changes WHERE generation<=?",
            (int(files_generation),),
        ).fetchone()
    finally:
        files_connection.close()
    connection.execute(
        "INSERT OR REPLACE INTO applied_changes(source,generation,change_id) VALUES(?,?,?)",
        ("files", int(files_generation), int((row[0] if row else 0) or 0)),
    )


def _open_incremental_source(source: str) -> sqlite3.Connection:
    """Open a read-only join for bounded incremental chunks, not full backfills."""
    source_path = _source_paths()[source]
    files_path = Path(_config().DATABASE_PATH).resolve()
    connection = sqlite3.connect(source_path.as_uri() + "?mode=ro", uri=True, timeout=60)
    try:
        connection.execute("PRAGMA query_only=ON")
        # The bounded IN/ORDER BY can otherwise spill to a process temp path.
        # Keep that workspace in memory for this connection only (including
        # the TEMP B-tree of ID parameters), with no change to source stores.
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("ATTACH DATABASE ? AS live_files", (files_path.as_uri() + "?mode=ro",))
        return connection
    except BaseException:
        connection.close()
        raise


def _fetch_current_rows(
    source: str,
    file_ids: Iterable[int],
    *,
    connection: sqlite3.Connection | None = None,
) -> list[dict[str, Any]]:
    ids = list(dict.fromkeys(int(value) for value in file_ids if int(value) > 0))
    if not ids:
        return []
    owns_connection = connection is None
    if connection is None:
        connection = _open_incremental_source(source)
    result = []
    try:
        for chunk in _ids_chunks(ids):
            placeholders = ",".join("?" for _ in chunk)
            rows = connection.execute(
                "SELECT ft.file_id,ft.tag_id,COALESCE(ft.confidence,0),ft.rank,"
                "COALESCE(ft.source,''),f.relative_path,f.file_type,f.extension,"
                "f.modified_time,f.is_excluded "
                "FROM file_tags ft JOIN live_files.files f ON f.id=ft.file_id "
                f"WHERE ft.file_id IN ({placeholders}) "
                "ORDER BY ft.file_id,ft.tag_id,COALESCE(ft.source,'')",
                tuple(chunk),
            ).fetchall()
            result.extend(_normalize_rows(source, rows))
    finally:
        if owns_connection:
            connection.close()
    return result


def _old_members(connection: sqlite3.Connection, source: str, file_ids: Iterable[int]) -> list[dict[str, Any]]:
    result = []
    for chunk in _ids_chunks(file_ids):
        placeholders = ",".join("?" for _ in chunk)
        rows = connection.execute(
            "SELECT source,tag_id,file_id,leaf_path_id,confidence,rank,file_type,"
            "extension,month_key,is_excluded FROM members "
            f"WHERE source=? AND file_id IN ({placeholders})",
            (source, *chunk),
        ).fetchall()
        result.extend(dict(row) for row in rows)
    return result


def _apply_node_delta(
    connection: sqlite3.Connection,
    registry: _PathRegistry,
    source: str,
    tag_id: int,
    path_id: int,
    delta: int,
) -> None:
    if not delta:
        return
    row = connection.execute(
        "SELECT parent_path_id,file_count,has_children FROM nodes "
        "WHERE source=? AND tag_id=? AND path_id=?",
        (source, int(tag_id), int(path_id)),
    ).fetchone()
    if row is None:
        if delta > 0:
            path, parent_id, _name = registry.rows[int(path_id)]
            connection.execute(
                "INSERT INTO nodes(source,tag_id,parent_path_id,path_id,file_count,has_children) "
                "VALUES(?,?,?,?,?,?)",
                (source, int(tag_id), int(parent_id or 0), int(path_id), int(delta), 0),
            )
        return
    new_count = int(row[1]) + int(delta)
    if new_count <= 0:
        connection.execute(
            "DELETE FROM nodes WHERE source=? AND tag_id=? AND path_id=?",
            (source, int(tag_id), int(path_id)),
        )
    else:
        connection.execute(
            "UPDATE nodes SET file_count=? WHERE source=? AND tag_id=? AND path_id=?",
            (new_count, source, int(tag_id), int(path_id)),
        )


def _apply_month_delta(
    connection: sqlite3.Connection,
    source: str,
    tag_id: int,
    month_key: str,
    delta: int,
) -> None:
    if not delta:
        return
    row = connection.execute(
        "SELECT file_count FROM tag_months WHERE source=? AND tag_id=? AND month_key=?",
        (source, int(tag_id), str(month_key or "")),
    ).fetchone()
    if row is None:
        if delta > 0:
            connection.execute(
                "INSERT INTO tag_months(source,tag_id,month_key,file_count) VALUES(?,?,?,?)",
                (source, int(tag_id), str(month_key or ""), int(delta)),
            )
        return
    new_count = int(row[0]) + int(delta)
    if new_count <= 0:
        connection.execute(
            "DELETE FROM tag_months WHERE source=? AND tag_id=? AND month_key=?",
            (source, int(tag_id), str(month_key or "")),
        )
    else:
        connection.execute(
            "UPDATE tag_months SET file_count=? WHERE source=? AND tag_id=? AND month_key=?",
            (new_count, source, int(tag_id), str(month_key or "")),
        )


def _update_members_for_files(
    connection: sqlite3.Connection,
    source: str,
    file_ids: Iterable[int],
) -> set[int]:
    ids = list(dict.fromkeys(int(value) for value in file_ids if int(value) > 0))
    if not ids:
        return set()
    registry = _PathRegistry(connection)
    has_months_tbl = _has_tag_months_table(connection)
    changed_tags: set[int] = set()
    source_connection = None
    try:
        source_connection = _open_incremental_source(source)
        # Keep memory bounded when a completed task changed millions of files.
        for chunk in _ids_chunks(ids, size=2000):
            old = _old_members(connection, source, chunk)
            new = _fetch_current_rows(source, chunk, connection=source_connection)
            deltas: dict[tuple[int, int], int] = defaultdict(int)
            month_deltas: dict[tuple[int, str], int] = defaultdict(int)
            for row in old:
                tag_id = int(row["tag_id"])
                changed_tags.add(tag_id)
                if not _default_eligible(source, row["confidence"], row.get("rank"), row["is_excluded"]):
                    continue
                for path_id in registry.chain(int(row["leaf_path_id"])):
                    deltas[(tag_id, path_id)] -= 1
                if has_months_tbl:
                    month_deltas[(tag_id, str(row.get("month_key") or ""))] -= 1
            for row in new:
                tag_id = int(row["tag_id"])
                changed_tags.add(tag_id)
                leaf_id = registry.ensure(_leaf_directory(row["relative_path"]))
                row["leaf_path_id"] = leaf_id
                if not _default_eligible(source, row["confidence"], row.get("rank"), row["is_excluded"]):
                    continue
                for path_id in registry.chain(leaf_id):
                    deltas[(tag_id, path_id)] += 1
                if has_months_tbl:
                    month_deltas[(tag_id, str(row.get("month_key") or ""))] += 1
            placeholders = ",".join("?" for _ in chunk)
            connection.execute(
                f"DELETE FROM members WHERE source=? AND file_id IN ({placeholders})",
                (source, *chunk),
            )
            if has_months_tbl and month_deltas:
                for (tag_id, mkey), mdelta in month_deltas.items():
                    _apply_month_delta(connection, source, tag_id, mkey, mdelta)
            _insert_members(connection, registry, new)
            for (tag_id, path_id), delta in deltas.items():
                _apply_node_delta(connection, registry, source, tag_id, path_id, delta)
        # Recompute the expandable flag once per touched tag, after all file
        # deltas are applied.  Doing this inside every 2,000-file chunk turns a
        # large task into repeated scans of the same node rows.
        for tag_id in changed_tags:
            connection.execute(
                "UPDATE nodes AS n SET has_children=EXISTS("
                "SELECT 1 FROM nodes AS child WHERE child.source=n.source "
                "AND child.tag_id=n.tag_id AND child.parent_path_id=n.path_id) "
                "WHERE n.source=? AND n.tag_id=?",
                (source, int(tag_id)),
            )
    finally:
        if source_connection is not None:
            source_connection.close()
    return changed_tags


def _update_index_locked(
    *,
    sources: Iterable[str] | None = None,
    file_ids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Apply committed source changes to the active snapshot transactionally."""
    snapshot = _snapshot(require_current=False)
    if snapshot is None:
        return {"status": "needs_backfill", "available": False}
    if snapshot.schema_version == 3:
        from services.tag_directory_sharded import update_sharded_index
        return update_sharded_index(
            snapshot,
            sources=tuple(sources) if sources else None,
            file_ids=_normalize_file_ids(file_ids),
        )
    if isinstance(sources, str):
        source_values = [part.strip() for part in sources.split(",") if part.strip()]
    else:
        source_values = list(sources or tag_store.TAG_STORE_SOURCES)
    selected = tuple(dict.fromkeys(str(value) for value in source_values))
    unknown = [value for value in selected if value not in tag_store.TAG_STORE_SOURCES]
    if unknown:
        raise ValueError("invalid tag directory index source: " + ",".join(unknown))
    explicit_ids = _normalize_file_ids(file_ids)
    if explicit_ids:
        # A files.db path/type/exclusion change can affect every source's
        # directory counts, so process all four stores for an explicit file
        # notification rather than publishing a mixed-source snapshot.
        selected = tag_store.TAG_STORE_SOURCES
    connection = _connect_index(snapshot.path, readonly=False)
    changed_tags: set[tuple[str, int]] = set()
    start_stat_identity = _input_stat_identity()
    try:
        meta = _meta(connection)
        if (
            not meta
            or int(meta.get("schema_version", 0)) != SCHEMA_VERSION
            or str(meta.get("profile")) != _profile_name()
        ):
            return {"status": "needs_backfill", "available": False}
        applied = {
            source: int(value)
            for source, value in (meta.get("source_generations") or {}).items()
        }
        files_revision = meta.get("files_revision") or {}
        try:
            applied_files_generation = int(files_revision.get("generation"))
        except (TypeError, ValueError):
            return {"status": "needs_backfill", "available": False,
                    "reason": "files_logical_revision_missing"}
        try:
            file_ids_from_ledger, current_files_generation, file_change_id, file_cursors = (
                file_directory_ledger.read_changes(
                    _config().DATABASE_PATH, applied_files_generation
                )
            )
        except file_directory_ledger.FileDirectoryLedgerError as exc:
            return {"status": "needs_backfill", "available": False,
                    "reason": str(exc)}
        changed_file_ids = set(file_ids_from_ledger) | explicit_ids
        if changed_file_ids:
            # A path/type/exclusion change can affect every source, so never
            # publish a mixed snapshot that updates only one tag store.
            selected = tag_store.TAG_STORE_SOURCES
        if (
            not changed_file_ids
            and set(applied) == set(tag_store.TAG_STORE_SOURCES)
            and (
                meta.get("source_revisions") == start_stat_identity.get("source_revisions")
                and meta.get("files_revision") == start_stat_identity.get("files_revision")
            )
        ):
            current_generations = _read_source_generations()
            if all(
                int(current_generations.get(source, 0)) == int(applied.get(source, 0))
                for source in tag_store.TAG_STORE_SOURCES
            ):
                return {
                    "status": "unchanged",
                    "available": True,
                    "revision": str(meta.get("revision") or ""),
                    "changed_tags": 0,
                    "generations": current_generations,
                }
        # Pre-read source changes before opening a write transaction so >50k changed
        # files automatically switch to a clean full index build instead of a 50-GB WAL update.
        source_change_plan: dict[str, tuple[set[int], set[int], int, int, dict[int, int]]] = {}
        union_changed_files: set[int] = set(changed_file_ids)
        for source in selected:
            (
                s_changed_ids,
                s_changed_tag_ids,
                s_generation,
                s_change_id,
                s_generation_cursors,
            ) = _read_changes(
                source, int(applied.get(source, 0)), include_cursors=True
            )
            merged_source_ids = set(s_changed_ids) | set(changed_file_ids)
            union_changed_files.update(merged_source_ids)
            source_change_plan[source] = (
                merged_source_ids,
                s_changed_tag_ids,
                s_generation,
                s_change_id,
                s_generation_cursors,
            )

        max_incremental_files = max(
            1, int(os.environ.get("AISMART_TAG_DIR_INCREMENTAL_MAX_FILES", "50000"))
        )
        if len(union_changed_files) > max_incremental_files:
            logger.info(
                "tag directory index changed files (%d) exceed incremental threshold (%d); "
                "switching to full index rebuild",
                len(union_changed_files),
                max_incremental_files,
            )
            connection.close()
            connection = None
            rebuilt = build_full_index(force=True)
            if isinstance(rebuilt, dict) and rebuilt.get("status") == "ready":
                return {
                    **rebuilt,
                    "available": True,
                    "switched_to_full_rebuild": True,
                    "changed_files": len(union_changed_files),
                }
            return rebuilt

        connection.execute("BEGIN IMMEDIATE")
        max_generations = dict(applied)
        max_change_ids = {}
        applied_generation_cursors: dict[str, dict[int, int]] = {}
        for source in selected:
            (
                changed_ids,
                changed_tag_ids,
                generation,
                change_id,
                generation_cursors,
            ) = source_change_plan[source]
            if changed_ids:
                tags = _update_members_for_files(connection, source, changed_ids)
                changed_tags.update((source, int(tag_id)) for tag_id in tags)
            # A sync_tags deletion must remove the now-missing tag's derived rows.
            if changed_tag_ids:
                source_connection = _connect_index(_source_paths()[source], readonly=True)
                try:
                    for chunk in _ids_chunks(changed_tag_ids):
                        placeholders = ",".join("?" for _ in chunk)
                        existing = {
                            int(row[0])
                            for row in source_connection.execute(
                                f"SELECT id FROM tags WHERE id IN ({placeholders})", tuple(chunk)
                            ).fetchall()
                        }
                        for tag_id in set(chunk) - existing:
                            connection.execute(
                                "DELETE FROM members WHERE source=? AND tag_id=?",
                                (source, int(tag_id)),
                            )
                            connection.execute(
                                "DELETE FROM nodes WHERE source=? AND tag_id=?",
                                (source, int(tag_id)),
                            )
                            changed_tags.add((source, int(tag_id)))
                finally:
                    source_connection.close()
            max_generations[source] = int(generation)
            max_change_ids[source] = int(change_id)
            applied_generation_cursors[source] = generation_cursors
        # Explicit file changes apply to every source, including a path or
        # is_excluded change that did not create a tag-store generation.
        if changed_file_ids:
            for source in tag_store.TAG_STORE_SOURCES:
                if source in selected:
                    continue
                tags = _update_members_for_files(connection, source, changed_file_ids)
                changed_tags.update((source, int(tag_id)) for tag_id in tags)
        current_stat_identity = _input_stat_identity()
        if current_stat_identity != start_stat_identity:
            raise TagDirectoryIndexStale("tag/files input changed during index update")
        current_identity = dict(current_stat_identity)
        current_identity["source_generations"] = _read_source_generations()
        for source in tag_store.TAG_STORE_SOURCES:
            if source not in selected and int(current_identity["source_generations"].get(source, 0)) != int(
                (meta.get("source_generations") or {}).get(source, 0)
            ):
                raise TagDirectoryIndexStale(
                    f"unselected tag generation changed during index update: {source}"
                )
        for source in selected:
            if int(current_identity["source_generations"].get(source, 0)) != int(
                max_generations.get(source, 0)
            ):
                raise TagDirectoryIndexStale(
                    f"tag generation advanced during index update: {source}"
                )
        revision = _identity_key(current_identity)
        _write_meta(
            connection, state="ready", identity=current_identity,
            revision=revision, progress={"phase": "ready", "last_update": _now_iso()},
            built_at=meta.get("built_at"), error=None,
        )
        for source, generation in max_generations.items():
            cursors = applied_generation_cursors.get(source, {})
            if int(generation) > int(applied.get(source, 0)) and int(generation) not in cursors:
                cursors = {int(generation): int(max_change_ids.get(source, 0))}
            for cursor_generation, cursor_id in sorted(cursors.items()):
                if int(cursor_generation) <= int(applied.get(source, 0)):
                    continue
                connection.execute(
                    "INSERT OR REPLACE INTO applied_changes(source,generation,change_id) VALUES(?,?,?)",
                    (source, int(cursor_generation), int(cursor_id)),
                )
        for cursor_generation, cursor_id in sorted(file_cursors.items()):
            if int(cursor_generation) <= int(applied_files_generation):
                continue
            connection.execute(
                "INSERT OR REPLACE INTO applied_changes(source,generation,change_id) VALUES(?,?,?)",
                ("files", int(cursor_generation), int(cursor_id)),
            )
        if not file_cursors:
            connection.execute(
                "INSERT OR REPLACE INTO applied_changes(source,generation,change_id) VALUES(?,?,?)",
                ("files", int(current_files_generation), int(file_change_id)),
            )
        connection.commit()
        _write_pointer({
            "schema_version": SCHEMA_VERSION,
            "profile": _profile_name(),
            "database": snapshot.path.name,
            "revision": revision,
            "source_generations": current_identity.get("source_generations", {}),
            "published_at": _now_iso(),
        })
        _invalidate_directory_cache()
        # The source may advance after the transaction.  The published
        # snapshot remains internally consistent; the next task-end update
        # catches up, while readers detect the logical generation and fall back.
        return {
            "status": "updated",
            "available": True,
            "revision": revision,
            "changed_tags": len(changed_tags),
            "generations": max_generations,
            "files_generation": int(current_files_generation),
        }
    except Exception:
        if connection is not None:
            connection.rollback()
        raise
    finally:
        if connection is not None:
            connection.close()


def update_index(
    *,
    sources: Iterable[str] | None = None,
    file_ids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Apply an incremental update under the cross-process writer lease."""
    try:
        with _writer_lease():
            return _update_index_locked(sources=sources, file_ids=file_ids)
    except ProfileLeaseBusy:
        return {"status": "already_running", "available": False}
    except TagDirectoryIndexLedgerGap as exc:
        return {
            "status": "needs_backfill",
            "available": False,
            "reason": str(exc),
        }


_SCHEDULER_MAX_RETRIES = 3
_SCHEDULER_RETRY_BASE_SECONDS = 0.25


def _scheduler_loop() -> None:
    global _scheduler_thread, _last_scheduler_result
    consecutive_errors = 0
    while True:
        with _scheduler_lock:
            sources = set(_pending_sources)
            file_ids = set(_pending_file_ids)
            _pending_sources.clear()
            _pending_file_ids.clear()
        if not sources and not file_ids:
            with _scheduler_lock:
                _scheduler_thread = None
            return
        try:
            result = update_index(sources=sources or None, file_ids=file_ids or None)
            consecutive_errors = 0
            if result.get("status") == "already_running":
                with _scheduler_lock:
                    _pending_sources.update(sources)
                    _pending_file_ids.update(file_ids)
                    _last_scheduler_result = dict(result)
                    _scheduler_thread = None
                return
            if result.get("status") == "needs_backfill":
                result = {
                    **result,
                    "backfill": ensure_index_background(
                        reason="incremental-update", force_full=True
                    ),
                }
        except Exception as exc:
            logger.exception("tag directory index update failed")
            consecutive_errors += 1
            result = {
                "status": "error",
                "error": str(exc),
                "retries": consecutive_errors,
            }
            with _scheduler_lock:
                _pending_sources.update(sources)
                _pending_file_ids.update(file_ids)
                _last_scheduler_result = dict(result)
                if consecutive_errors >= _SCHEDULER_MAX_RETRIES:
                    _scheduler_thread = None
                    return
            delay = min(_SCHEDULER_RETRY_BASE_SECONDS * (2 ** (consecutive_errors - 1)), 5.0)
            time.sleep(delay)
            continue
        with _scheduler_lock:
            _last_scheduler_result = dict(result)


def schedule_after_tag_task(
    sources: Iterable[str] | str,
    *,
    file_ids: Iterable[int] | None = None,
    wait: bool = False,
) -> dict[str, Any]:
    """Queue one coalesced post-task update or start missing-index recovery."""
    if not is_enabled():
        return {"status": "disabled"}
    if not pointer_path().is_file():
        return {
            "status": "backfill_queued",
            "backfill": ensure_index_background(reason="tag-task"),
        }
    if isinstance(sources, str):
        values = [part.strip() for part in sources.split(",") if part.strip()]
    else:
        values = [str(value) for value in sources]
    unknown = [value for value in values if value not in tag_store.TAG_STORE_SOURCES]
    if unknown:
        raise ValueError("invalid tag directory index source: " + ",".join(unknown))
    global _scheduler_thread
    with _scheduler_lock:
        _pending_sources.update(values)
        _pending_file_ids.update(_normalize_file_ids(file_ids))
        if _scheduler_thread is None or not _scheduler_thread.is_alive():
            _scheduler_thread = threading.Thread(
                target=_scheduler_loop,
                name="tag-directory-index-update",
                daemon=True,
            )
            _scheduler_thread.start()
        thread = _scheduler_thread
    if wait and thread is not None:
        thread.join()
        with _scheduler_lock:
            return dict(_last_scheduler_result or {"status": "unknown"})
    return {"status": "queued", "sources": sorted(set(values))}


def schedule_after_file_change(
    file_ids: Iterable[int] | None = None,
    *,
    wait: bool = False,
) -> dict[str, Any]:
    """Queue a file-directory change for all tag sources."""
    if not is_enabled():
        return {"status": "disabled"}
    if not pointer_path().is_file():
        return {
            "status": "backfill_queued",
            "backfill": ensure_index_background(reason="file-change"),
        }
    return schedule_after_tag_task(
        tag_store.TAG_STORE_SOURCES, file_ids=file_ids, wait=wait,
    )


def _direct_child(path: str, parent: str) -> tuple[str, bool] | None:
    normalized = _canonical_path(path)
    parent = _canonical_path(parent)
    if parent:
        prefix = parent + "/"
        if not normalized.startswith(prefix):
            return None
        remainder = normalized[len(prefix):]
    else:
        remainder = normalized
    if not remainder:
        return None
    parts = remainder.split("/")
    return parts[0], len(parts) > 1


def read_tag_page(
    spec: Any, *, page: int = 1, per_page: int = 200, cursor: int | None = None,
) -> tuple[dict[str, Any], str] | None:
    """Serve one tag page (file-id order) from the persisted index.

    Returns ``None`` whenever the index cannot answer the request, so the
    caller falls back to the live tag-store query.  All filter columns live
    in ``members`` and the file-id ordered covering index, so no per-row
    lookup in ``files.db`` is needed; only the returned ids are verified.
    """
    source, tag_id = _source_and_tag(spec)
    snapshot = _snapshot(require_current=True)
    if snapshot is None:
        return None
    page_size = max(1, int(per_page))
    shard_db = snapshot.shard_path(source, tag_id)
    if not shard_db.is_file():
        return None
    connection = _connect_index(shard_db, readonly=True)
    try:
        if "file_id" not in _index_columns(connection, FILE_ORDER_INDEX):
            return None
        where_sql, params = _member_filter_sql(spec, "m")
        params.append(int(tag_id))
        path_sql = ""
        path_params: list[Any] = []
        parent = _canonical_path(getattr(spec, "folder", "") or "")
        if parent:
            lower = parent + "/"
            path_sql = (
                " AND (p.canonical_path=? OR (p.canonical_path>=? AND p.canonical_path<?))"
            )
            path_params.extend((parent, lower, lower + chr(0x10FFFF)))
        cursor_sql = ""
        if cursor is not None:
            cursor_sql = " AND m.file_id>?"
        sql = (
            "SELECT m.file_id FROM members m JOIN paths p ON p.path_id=m.leaf_path_id "
            f"WHERE {where_sql} AND m.tag_id=?{path_sql}{cursor_sql} "
            "ORDER BY m.file_id LIMIT ?"
        )
        query_params: list[Any] = [*params, *path_params]
        if cursor is not None:
            query_params.append(int(cursor))
        else:
            sql += " OFFSET ?"
        query_params.append(page_size + 1)
        if cursor is None:
            query_params.append((max(1, int(page)) - 1) * page_size)
        rows = connection.execute(sql, tuple(query_params)).fetchall()
    except sqlite3.Error:
        logger.debug("derived index tag page read failed", exc_info=True)
        return None
    finally:
        connection.close()

    ids = [int(row[0]) for row in rows]
    has_more = len(ids) > page_size
    ids = ids[:page_size]
    live = _live_file_ids(ids)
    if live is not None:
        ids = [file_id for file_id in ids if file_id in live]
    return {
        "ids": ids,
        "has_more": has_more,
        "next_cursor": ids[-1] if has_more and ids else None,
    }, snapshot.revision


def read_tag_total(spec: Any) -> int | None:
    """Return the exact filtered member count from the persisted index.

    ``members`` carries every filter column (confidence/rank/file_type/
    extension/month_key/is_excluded) and the folder range maps through
    ``paths``, so the count is index-only instead of a cross-database scan.
    """
    source, tag_id = _source_and_tag(spec)
    snapshot = _snapshot(require_current=True)
    if snapshot is None:
        return None
    shard_db = snapshot.shard_path(source, tag_id)
    if not shard_db.is_file():
        return None
    connection = _connect_index(shard_db, readonly=True)
    try:
        parent = _canonical_path(getattr(spec, "folder", "") or "")
        # Fast path: default spec without folder filter reads pre-aggregated tag_months (~0.15ms vs ~600ms)
        if not parent and _is_default_spec(spec) and _has_tag_months_table(connection):
            row = connection.execute(
                "SELECT COALESCE(SUM(file_count), 0) FROM tag_months WHERE source=? AND tag_id=?",
                (source, int(tag_id)),
            ).fetchone()
            return int(row[0]) if row else 0
        columns = _index_columns(connection, FILE_ORDER_INDEX)
        if "rank" not in columns or "is_excluded" not in columns:
            return None
        where_sql, params = _member_filter_sql(spec, "m")
        params.append(int(tag_id))
        if parent:
            lower = parent + "/"
            sql = (
                "SELECT COUNT(*) FROM members m JOIN paths p ON p.path_id=m.leaf_path_id "
                f"WHERE {where_sql} AND m.tag_id=? "
                "AND (p.canonical_path=? OR (p.canonical_path>=? AND p.canonical_path<?))"
            )
            params.extend((parent, lower, lower + chr(0x10FFFF)))
        else:
            sql = f"SELECT COUNT(*) FROM members m WHERE {where_sql} AND m.tag_id=?"
        row = connection.execute(sql, tuple(params)).fetchone()
    except sqlite3.Error:
        logger.debug("derived index tag total read failed", exc_info=True)
        return None
    finally:
        connection.close()
    return int(row[0]) if row else None


def read_tag_months(spec: Any) -> tuple[list[tuple[str, int]], str] | None:
    """Return exact per-month member counts from the persisted index.

    These buckets are the timeline bar of a tag view.  One grouped read over
    the covering filter index (month_key is part of it) replaces the live
    cross-database DISTINCT join that had to touch every member row of the tag
    store and join files.db per row.
    """
    source, tag_id = _source_and_tag(spec)
    snapshot = _snapshot(require_current=True)
    if snapshot is None:
        return None
    shard_db = snapshot.shard_path(source, tag_id)
    if not shard_db.is_file():
        return None
    connection = _connect_index(shard_db, readonly=True)
    try:
        # Fast path: default spec reads pre-aggregated tag_months (~0.15ms vs ~2,200ms on 4M-hit tags)
        if _is_default_spec(spec) and _has_tag_months_table(connection):
            rows = connection.execute(
                "SELECT month_key, file_count FROM tag_months WHERE source=? AND tag_id=?",
                (source, int(tag_id)),
            ).fetchall()
            return [(str(row[0]), int(row[1])) for row in rows], snapshot.revision
        if "month_key" not in _index_columns(connection, COVERING_FILTER_INDEX):
            return None
        where_sql, params = _member_filter_sql(spec, "m")
        params.append(int(tag_id))
        rows = connection.execute(
            "SELECT m.month_key, COUNT(*) FROM members m "
            f"WHERE {where_sql} AND m.tag_id=? GROUP BY m.month_key",
            tuple(params),
        ).fetchall()
    except sqlite3.Error:
        logger.debug("derived index tag month read failed", exc_info=True)
        return None
    finally:
        connection.close()
    return [(str(row[0]), int(row[1])) for row in rows], snapshot.revision


def _live_file_ids(file_ids: list[int]) -> set[int] | None:
    """Return the subset that still exists in files.db, or None if unknown."""
    if not file_ids:
        return set()
    path = Path(_config().DATABASE_PATH)
    if not path.is_file():
        return None
    try:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
        connection.execute("PRAGMA query_only=ON")
        try:
            placeholders = ",".join("?" for _ in file_ids)
            rows = connection.execute(
                f"SELECT id FROM files WHERE id IN ({placeholders})", tuple(file_ids)
            ).fetchall()
        finally:
            connection.close()
        return {int(row[0]) for row in rows}
    except sqlite3.Error:
        return None


def read_children(spec: Any, *, parent_path: str = "") -> tuple[list[tuple[str, int, bool]], IndexToken] | None:
    """Read a directory level from the persisted index, or return ``None`` if stale."""
    source, tag_id = _source_and_tag(spec)
    parent = _canonical_path(parent_path)
    snapshot = _snapshot(require_current=True)
    if snapshot is None:
        return None
    shard_db = snapshot.shard_path(source, tag_id)
    if not shard_db.is_file():
        return None
    connection = _connect_index(shard_db, readonly=True)
    try:
        if _is_default_spec(spec):
            parent_row = connection.execute(
                "SELECT path_id FROM paths WHERE canonical_path=?", (parent,)
            ).fetchone()
            if parent and parent_row is None:
                return [], IndexToken(snapshot.revision)
            parent_id = int(parent_row[0]) if parent_row is not None else 0
            rows = connection.execute(
                "SELECT p.name,n.file_count,n.has_children FROM nodes n "
                "JOIN paths p ON p.path_id=n.path_id "
                "WHERE n.source=? AND n.tag_id=? AND n.parent_path_id=? "
                "ORDER BY n.file_count DESC,p.name ASC",
                (source, tag_id, parent_id),
            ).fetchall()
            return [
                (str(row[0]), int(row[1]), bool(row[2]))
                for row in rows
            ], IndexToken(snapshot.revision)

        where_sql, params = _member_filter_sql(spec, "m")
        params.append(int(tag_id))
        # Keep path filtering in SQL, but extract the direct child in Python so
        # separator and Unicode behavior is identical on every platform.
        path_sql = ""
        path_params: list[Any] = []
        if parent:
            lower = parent + "/"
            path_sql = " AND p.canonical_path>=? AND p.canonical_path<?"
            path_params.extend((lower, lower + chr(0x10FFFF)))
        rows = connection.execute(
            "SELECT p.canonical_path,COUNT(*) FROM members m "
            "JOIN paths p ON p.path_id=m.leaf_path_id "
            f"WHERE {where_sql} AND m.tag_id=?{path_sql} "
            "GROUP BY p.canonical_path",
            (*params, *path_params),
        ).fetchall()
    finally:
        connection.close()
    counts: dict[str, int] = defaultdict(int)
    children: dict[str, bool] = {}
    for path, count in rows:
        child = _direct_child(str(path), parent)
        if child is None:
            continue
        name, has_deeper = child
        counts[name] += int(count)
        children[name] = bool(children.get(name, False) or has_deeper)
    result = [
        (name, int(count), bool(children.get(name, False)))
        for name, count in counts.items()
    ]
    result.sort(key=lambda item: (-item[1], item[0]))
    return result, IndexToken(snapshot.revision)


async def read_children_async(spec: Any, *, parent_path: str = ""):
    import asyncio

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        lambda: read_children(spec, parent_path=parent_path),
    )


async def read_tag_months_async(spec: Any):
    import asyncio

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: read_tag_months(spec))


def reset_scheduler_for_tests() -> None:
    """Test-only hook; it never touches an index file."""
    global _scheduler_thread, _last_scheduler_result, _worker_process, _worker_run_id
    with _scheduler_lock:
        _pending_sources.clear()
        _pending_file_ids.clear()
        _scheduler_thread = None
        _last_scheduler_result = None
    with _worker_launch_lock:
        _worker_process = None
        _worker_run_id = None
