# PURPOSE: Define Gallery database models and explicit initialization contracts. WHEN: Open or create profile-local persistence. MAINTAIN: Keep source tag stores isolated; bring existing stores to the final schema only through idempotent additive DDL. DO NOT: Rewrite or drop existing tag rows, or touch protected profiles during import.
"""
数据库模型与引擎（专项专库，6 个独立数据库）

files.db        → 文件基础信息 + FTS5 索引
thumbnails.db   → 缩略图 BLOB（thumb_store 管理）
tags.db         → 标签 + 文件-标签关联
faces.db        → 人脸 + 人物 + 裁剪图 BLOB
descriptions.db → LLM 描述
colors.db       → 主色调
"""
import os
import logging
from datetime import datetime
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import (
    Column, Integer, Text, Float, LargeBinary, DateTime, UniqueConstraint,
    ForeignKey, Index, CheckConstraint, event, text, create_engine
)
from sqlalchemy.orm import (
    DeclarativeBase, relationship, Session, sessionmaker
)
from sqlalchemy.ext.asyncio import (
    create_async_engine, AsyncSession, async_sessionmaker
)

logger = logging.getLogger(__name__)

TAG_QUERY_INDEX_NAME = 'ix_file_tags_tag_id_file_id'
TAG_QUERY_INDEX_COLUMNS = ('tag_id', 'file_id')
TAG_STORE_CHANGE_TABLE_DDL = (
    "CREATE TABLE tag_store_changes ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "generation INTEGER NOT NULL, "
    "part_index INTEGER NOT NULL, "
    "part_count INTEGER NOT NULL, "
    "kind TEXT NOT NULL CHECK(kind IN "
    "('replace_files','delete_files','sync_tags')), "
    "payload_json TEXT NOT NULL, "
    "created_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, "
    "UNIQUE (generation, part_index), "
    "CHECK (part_index >= 0 AND part_index < part_count))"
)
SCENE_RANK_INDEX_DDL = (
    "CREATE INDEX ix_file_tags_scene_rank "
    "ON file_tags(rank, tag_id, file_id) "
    "WHERE source = 'scene' AND rank IS NOT NULL",
    "CREATE UNIQUE INDEX uq_file_tags_scene_file_rank "
    "ON file_tags(file_id, rank) "
    "WHERE source = 'scene' AND rank IS NOT NULL",
)
RANK_ALTER_APPLY_DDL = (
    "ALTER TABLE file_tags ADD COLUMN rank INTEGER "
    "CHECK (rank IS NULL OR (rank >= 1 AND rank <= 25))"
)
SCENE_RANK_INDEX_IF_NOT_EXISTS_DDL = (
    "CREATE INDEX IF NOT EXISTS ix_file_tags_scene_rank "
    "ON file_tags(rank, tag_id, file_id) "
    "WHERE source = 'scene' AND rank IS NOT NULL",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_file_tags_scene_file_rank "
    "ON file_tags(file_id, rank) "
    "WHERE source = 'scene' AND rank IS NOT NULL",
)


# ════════════════════════════════════════════════════
# 通用：引擎工厂（每个数据库复用同一套逻辑）
# ════════════════════════════════════════════════════

def sqlite_readonly_uri(path: str | os.PathLike) -> str:
    """Build a properly percent-escaped SQLite read-only file: URI."""
    return Path(os.path.abspath(os.fspath(path))).as_uri() + "?mode=ro"


def _create_sync_engine(db_path: str, *, connection_guard=None):
    """创建同步引擎 + SQLite 优化 PRAGMA"""
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    eng = create_engine(
        f"sqlite:///{db_path}",
        echo=False,
        pool_pre_ping=True,
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(eng, "connect")
    def _pragma(dbapi_conn, connection_record):
        if connection_guard is not None:
            connection_guard(dbapi_conn, os.path.abspath(db_path))
        from services.memory_guard import get_sqlite_memory_profile
        cache_kb = int(get_sqlite_memory_profile()["db_cache_kb"])
        c = dbapi_conn.cursor()
        c.execute("PRAGMA busy_timeout=30000")
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA temp_store=MEMORY")
        c.execute(f"PRAGMA cache_size={cache_kb}")
        c.execute("PRAGMA foreign_keys=ON")
        c.close()

    return eng


def _create_async_engine_wrapper(db_path: str):
    """创建异步引擎 + SQLite 优化 PRAGMA"""
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        echo=False,
        pool_pre_ping=True,
        connect_args={"timeout": 30},
    )

    @event.listens_for(eng.sync_engine, "connect")
    def _pragma(dbapi_conn, connection_record):
        from services.memory_guard import get_sqlite_memory_profile
        cache_kb = int(get_sqlite_memory_profile()["db_cache_kb"])
        c = dbapi_conn.cursor()
        c.execute("PRAGMA busy_timeout=30000")
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA temp_store=MEMORY")
        c.execute(f"PRAGMA cache_size={cache_kb}")
        c.execute("PRAGMA foreign_keys=ON")
        c.close()

    return eng


# ════════════════════════════════════════════════════
# Base 声明（每个数据库独立 Base）
# ════════════════════════════════════════════════════

class FilesBase(DeclarativeBase):
    pass

class TagsBase(DeclarativeBase):
    pass

class FacesBase(DeclarativeBase):
    pass

class DescBase(DeclarativeBase):
    pass

class ColorsBase(DeclarativeBase):
    pass

# 兼容：旧代码 from models.database import Base
Base = FilesBase


# ════════════════════════════════════════════════════
# files.db — 文件基础信息
# ════════════════════════════════════════════════════

_files_engine = None
_files_session_factory = None
_files_async_engine = None
_files_async_factory = None


def get_engine():
    global _files_engine
    if _files_engine is None:
        from config import DATABASE_PATH
        _files_engine = _create_sync_engine(DATABASE_PATH)
    return _files_engine


def get_session() -> Session:
    global _files_session_factory
    if _files_session_factory is None:
        _files_session_factory = sessionmaker(bind=get_engine())
    return _files_session_factory()


def get_async_engine():
    global _files_async_engine
    if _files_async_engine is None:
        from config import DATABASE_PATH
        _files_async_engine = _create_async_engine_wrapper(DATABASE_PATH)
    return _files_async_engine


def get_async_session_factory():
    global _files_async_factory
    if _files_async_factory is None:
        _files_async_factory = async_sessionmaker(
            bind=get_async_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _files_async_factory


@asynccontextmanager
async def get_db():
    factory = get_async_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ════════════════════════════════════════════════════
# tags.db — 标签
# ════════════════════════════════════════════════════

_tag_engines = {}
_tag_session_factories = {}
_tag_async_engines = {}
_tag_async_factories = {}


def get_tag_engine(source: str):
    from services.tag_store import tag_store_path, validate_tag_store_source

    source = validate_tag_store_source(source)
    if source not in _tag_engines:
        _tag_engines[source] = _create_sync_engine(tag_store_path(source))
    return _tag_engines[source]


def get_tag_session(source: str) -> Session:
    from services.tag_store import validate_tag_store_source

    source = validate_tag_store_source(source)
    if source not in _tag_session_factories:
        _tag_session_factories[source] = sessionmaker(bind=get_tag_engine(source))
    return _tag_session_factories[source]()


def get_tag_async_engine(source: str):
    from services.tag_store import tag_store_path, validate_tag_store_source

    source = validate_tag_store_source(source)
    if source not in _tag_async_engines:
        _tag_async_engines[source] = _create_async_engine_wrapper(tag_store_path(source))
    return _tag_async_engines[source]


def _get_tag_async_factory(source: str):
    from services.tag_store import validate_tag_store_source

    source = validate_tag_store_source(source)
    if source not in _tag_async_factories:
        _tag_async_factories[source] = async_sessionmaker(
            bind=get_tag_async_engine(source),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _tag_async_factories[source]


@asynccontextmanager
async def get_tag_db(source: str):
    factory = _get_tag_async_factory(source)
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# Compatibility names remain source-required so no caller can select a shared store.
def get_tags_engine(source: str):
    return get_tag_engine(source)


def get_tags_session(source: str) -> Session:
    return get_tag_session(source)


@asynccontextmanager
async def get_tags_db(source: str):
    async with get_tag_db(source) as session:
        yield session


# ════════════════════════════════════════════════════
# faces.db — 人脸 + 人物
# ════════════════════════════════════════════════════

_faces_engine = None
_faces_session_factory = None
_faces_async_engine = None
_faces_async_factory = None


def get_faces_engine():
    global _faces_engine
    if _faces_engine is None:
        from config import FACES_DB_PATH
        _faces_engine = _create_sync_engine(FACES_DB_PATH)
    return _faces_engine


def get_faces_session() -> Session:
    global _faces_session_factory
    if _faces_session_factory is None:
        _faces_session_factory = sessionmaker(bind=get_faces_engine())
    return _faces_session_factory()


def _get_faces_async_engine():
    global _faces_async_engine
    if _faces_async_engine is None:
        from config import FACES_DB_PATH
        _faces_async_engine = _create_async_engine_wrapper(FACES_DB_PATH)
    return _faces_async_engine


def _get_faces_async_factory():
    global _faces_async_factory
    if _faces_async_factory is None:
        _faces_async_factory = async_sessionmaker(
            bind=_get_faces_async_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _faces_async_factory


@asynccontextmanager
async def get_faces_db():
    factory = _get_faces_async_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ════════════════════════════════════════════════════
# descriptions.db — LLM 描述
# ════════════════════════════════════════════════════

_desc_engine = None
_desc_session_factory = None
_desc_async_engine = None
_desc_async_factory = None


def get_desc_engine():
    global _desc_engine
    if _desc_engine is None:
        from config import DESCRIPTIONS_DB_PATH
        _desc_engine = _create_sync_engine(DESCRIPTIONS_DB_PATH)
    return _desc_engine


def get_desc_session() -> Session:
    global _desc_session_factory
    if _desc_session_factory is None:
        _desc_session_factory = sessionmaker(bind=get_desc_engine())
    return _desc_session_factory()


def _get_desc_async_engine():
    global _desc_async_engine
    if _desc_async_engine is None:
        from config import DESCRIPTIONS_DB_PATH
        _desc_async_engine = _create_async_engine_wrapper(DESCRIPTIONS_DB_PATH)
    return _desc_async_engine


def _get_desc_async_factory():
    global _desc_async_factory
    if _desc_async_factory is None:
        _desc_async_factory = async_sessionmaker(
            bind=_get_desc_async_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _desc_async_factory


@asynccontextmanager
async def get_desc_db():
    factory = _get_desc_async_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ════════════════════════════════════════════════════
# colors.db — 主色调
# ════════════════════════════════════════════════════

_colors_engine = None
_colors_session_factory = None
_colors_async_engine = None
_colors_async_factory = None


def get_colors_engine():
    global _colors_engine
    if _colors_engine is None:
        from config import COLORS_DB_PATH
        _colors_engine = _create_sync_engine(COLORS_DB_PATH)
    return _colors_engine


def get_colors_session() -> Session:
    global _colors_session_factory
    if _colors_session_factory is None:
        _colors_session_factory = sessionmaker(bind=get_colors_engine())
    return _colors_session_factory()


def _get_colors_async_engine():
    global _colors_async_engine
    if _colors_async_engine is None:
        from config import COLORS_DB_PATH
        _colors_async_engine = _create_async_engine_wrapper(COLORS_DB_PATH)
    return _colors_async_engine


def _get_colors_async_factory():
    global _colors_async_factory
    if _colors_async_factory is None:
        _colors_async_factory = async_sessionmaker(
            bind=_get_colors_async_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _colors_async_factory


@asynccontextmanager
async def get_colors_db():
    factory = _get_colors_async_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ════════════════════════════════════════════════════
# 初始化全部数据库
# ════════════════════════════════════════════════════

def _migrate_file_tags_schema(engine):
    """tags.db file_tags 迁移（幂等、数据保留；从 init_db 调用，也可单独测试）：
      (1) 新增 confidence/source 列（与 is_excluded 迁移同款：SELECT 失败→ALTER）；
      (2) 唯一约束 (file_id,tag_id) → (file_id,tag_id,source) —— SQLite 不能原地改表级
          约束，故重建表（先复制后删）。仅当旧约束存在且新约束不存在时执行。"""
    from sqlalchemy import inspect as _sa_inspect
    with engine.connect() as conn:
        try:
            conn.execute(text("SELECT confidence FROM file_tags LIMIT 1"))
        except Exception:
            conn.execute(text("ALTER TABLE file_tags ADD COLUMN confidence INTEGER DEFAULT 0"))
            conn.commit()
            logger.info("已自动添加 file_tags.confidence 列")
        try:
            conn.execute(text("SELECT source FROM file_tags LIMIT 1"))
        except Exception:
            conn.execute(text("ALTER TABLE file_tags ADD COLUMN source TEXT DEFAULT ''"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_file_tags_source ON file_tags(source)"))
            conn.commit()
            logger.info("已自动添加 file_tags.source 列")

    uqs = _sa_inspect(engine).get_unique_constraints('file_tags')
    has_new = any(set(u['column_names']) == {'file_id', 'tag_id', 'source'} for u in uqs)
    has_old = any(set(u['column_names']) == {'file_id', 'tag_id'} for u in uqs)
    if has_old and not has_new:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE file_tags RENAME TO file_tags_old"))
            conn.execute(text(
                "CREATE TABLE file_tags ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "file_id INTEGER NOT NULL, "
                "tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE, "
                "confidence INTEGER DEFAULT 0, source TEXT DEFAULT '', "
                "CONSTRAINT uq_file_tag_source UNIQUE (file_id, tag_id, source))"
            ))
            conn.execute(text(
                "INSERT OR IGNORE INTO file_tags (id, file_id, tag_id, confidence, source) "
                "SELECT id, file_id, tag_id, confidence, source FROM file_tags_old"
            ))
            conn.execute(text("DROP TABLE file_tags_old"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_file_tags_file_id ON file_tags(file_id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_file_tags_tag_id ON file_tags(tag_id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_file_tags_source ON file_tags(source)"))
        logger.info("file_tags 已重建: 唯一约束 → (file_id, tag_id, source)")


def _validate_final_tag_store_schema(source: str, path: str) -> str | None:
    """Return a stable error code without mutating an existing tag store."""
    import sqlite3

    from services.tag_store import source_check_sql

    uri = sqlite_readonly_uri(path)
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA query_only=ON")
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if not {"tags", "file_tags", "tag_store_meta", "tag_store_changes"} <= tables:
            return "tag_aggregate_migration_required"
        columns = {
            row[1]: row for row in connection.execute("PRAGMA table_info('file_tags')")
        }
        if "rank" not in columns or int(columns["rank"][3]) != 0:
            return "tag_aggregate_migration_required"
        file_tags_sql = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='file_tags'"
        ).fetchone()
        normalized = " ".join(str(file_tags_sql[0] if file_tags_sql else "").split())
        if "source TEXT NOT NULL" not in normalized or source_check_sql(source) not in normalized:
            return f"tag_source_store_schema_mismatch: {source}"
        if "rank IS NULL OR (rank >= 1 AND rank <= 25)" not in normalized:
            return "tag_aggregate_migration_required"

        change_sql = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='tag_store_changes'"
        ).fetchone()
        change_normalized = " ".join(str(change_sql[0] if change_sql else "").split())
        for required in (
            "generation INTEGER NOT NULL",
            "part_index INTEGER NOT NULL",
            "part_count INTEGER NOT NULL",
            "kind TEXT NOT NULL CHECK(kind IN ('replace_files','delete_files','sync_tags'))",
            "payload_json TEXT NOT NULL",
            "UNIQUE (generation, part_index)",
            "CHECK (part_index >= 0 AND part_index < part_count)",
        ):
            if required not in change_normalized:
                return "tag_aggregate_migration_required"

        indexes = {
            row[0]: " ".join(str(row[1] or "").split())
            for row in connection.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type='index' AND tbl_name='file_tags'"
            )
        }
        required_indexes = {
            "ix_file_tags_file_id",
            "ix_file_tags_tag_id",
            "ix_file_tags_source",
            TAG_QUERY_INDEX_NAME,
        }
        if not required_indexes <= set(indexes):
            return "tag_aggregate_migration_required"
        scene_indexes = {
            "ix_file_tags_scene_rank",
            "uq_file_tags_scene_file_rank",
        }
        if source == "scene":
            if not scene_indexes <= set(indexes):
                return "tag_aggregate_migration_required"
            if any(
                "WHERE source = 'scene' AND rank IS NOT NULL" not in indexes[name]
                for name in scene_indexes
            ):
                return "tag_aggregate_migration_required"
        elif scene_indexes & set(indexes):
            return f"tag_source_store_schema_mismatch: {source}"

        meta_count = connection.execute(
            "SELECT COUNT(*) FROM tag_store_meta WHERE id=1 AND generation >= 0"
        ).fetchone()[0]
        if int(meta_count) != 1:
            return f"tag_source_store_meta_invalid: {source}"
        return None
    finally:
        connection.close()


def _ensure_tag_store_compatible_schema(source: str, path: str) -> None:
    """Idempotently bring an existing tag store to the final schema.

    Adds only missing additive elements (rank column, the
    tag_store_changes ledger table, and required indexes). Never rewrites
    or drops existing rows; PRAGMA quick_check runs only when a schema
    change was actually applied -- a full quick_check scans every row
    and costs tens of seconds on multi-million-row stores.
    """
    import sqlite3 as sqlite3_module

    connection = sqlite3_module.connect(path, timeout=60)
    try:
        connection.execute("PRAGMA busy_timeout=60000")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("BEGIN IMMEDIATE")
        columns = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info('file_tags')")
        }
        tables = {
            str(row[0]) for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        indexes = {
            str(row[0]) for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='index' AND tbl_name='file_tags'"
            )
        }
        schema_changed = False
        if "rank" not in columns:
            connection.execute(RANK_ALTER_APPLY_DDL)
            schema_changed = True
        if "tag_store_changes" not in tables:
            connection.execute(
                TAG_STORE_CHANGE_TABLE_DDL.replace(
                    "CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1
                )
            )
            schema_changed = True
        for name, statement in (
            ("ix_file_tags_file_id",
             "CREATE INDEX IF NOT EXISTS ix_file_tags_file_id ON file_tags(file_id)"),
            ("ix_file_tags_tag_id",
             "CREATE INDEX IF NOT EXISTS ix_file_tags_tag_id ON file_tags(tag_id)"),
            ("ix_file_tags_source",
             "CREATE INDEX IF NOT EXISTS ix_file_tags_source ON file_tags(source)"),
            (TAG_QUERY_INDEX_NAME,
             "CREATE INDEX IF NOT EXISTS " + TAG_QUERY_INDEX_NAME
             + " ON file_tags(tag_id, file_id)"),
            ("ix_file_tags_tag_conf",
             "CREATE INDEX IF NOT EXISTS ix_file_tags_tag_conf "
             "ON file_tags(tag_id, file_id, confidence, rank)"),
        ):
            if name not in indexes:
                connection.execute(statement)
                schema_changed = True
        if source == "scene":
            for name, statement in (
                ("ix_file_tags_scene_rank", SCENE_RANK_INDEX_IF_NOT_EXISTS_DDL[0]),
                ("uq_file_tags_scene_file_rank", SCENE_RANK_INDEX_IF_NOT_EXISTS_DDL[1]),
            ):
                if name not in indexes:
                    connection.execute(statement)
                    schema_changed = True
        connection.commit()
        if schema_changed:
            if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise RuntimeError(
                    f"tag store quick_check failed after compatibility DDL: {source}"
                )
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_tag_store(source: str, path: str) -> None:
    """Create a new final-schema store or bring an existing one to it.

    Existing non-empty stores are upgraded idempotently (only missing
    additive schema elements are created); existing rows are never
    rewritten.
    """
    from services.tag_store import source_check_sql, validate_tag_store_source

    source = validate_tag_store_source(source)
    path = os.path.abspath(path)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        # A fully compatible store needs only a read-only validation.  Opening
        # it with BEGIN IMMEDIATE on every service start can checkpoint a
        # non-empty WAL and change physical mtimes even though no tag changed.
        # That physical maintenance must not be part of normal startup.
        error = _validate_final_tag_store_schema(source, path)
        if error is None:
            return
        _ensure_tag_store_compatible_schema(source, path)
        error = _validate_final_tag_store_schema(source, path)
        if error:
            raise RuntimeError(error)
        return

    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    check_sql = source_check_sql(source)
    engine = _create_sync_engine(path)
    try:
        with engine.begin() as conn:
            conn.execute(text(
                "CREATE TABLE IF NOT EXISTS tags ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "name TEXT NOT NULL UNIQUE, "
                "created_time DATETIME DEFAULT CURRENT_TIMESTAMP)"
            ))
            conn.execute(text(
                "CREATE TABLE IF NOT EXISTS file_tags ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "file_id INTEGER NOT NULL, "
                "tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE, "
                "confidence INTEGER DEFAULT 0, "
                "source TEXT NOT NULL, "
                "rank INTEGER NULL, "
                f"CONSTRAINT ck_file_tags_source CHECK ({check_sql}), "
                "CONSTRAINT ck_file_tags_rank CHECK "
                "(rank IS NULL OR (rank >= 1 AND rank <= 25)), "
                "CONSTRAINT uq_file_tag_source UNIQUE(file_id, tag_id, source))"
            ))
            conn.execute(text(
                "CREATE TABLE IF NOT EXISTS tag_store_meta ("
                "id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL)"
            ))
            conn.execute(text(
                "INSERT OR IGNORE INTO tag_store_meta(id, generation) VALUES (1, 0)"
            ))
            conn.execute(text(TAG_STORE_CHANGE_TABLE_DDL))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_file_tags_file_id ON file_tags(file_id)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_file_tags_tag_id ON file_tags(tag_id)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_file_tags_source ON file_tags(source)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_file_tags_tag_conf "
                "ON file_tags(tag_id, file_id, confidence, rank)"
            ))
            conn.execute(text(
                f"CREATE INDEX IF NOT EXISTS {TAG_QUERY_INDEX_NAME} "
                "ON file_tags(tag_id, file_id)"
            ))
            if source == "scene":
                for statement in SCENE_RANK_INDEX_DDL:
                    conn.execute(text(statement))
    finally:
        engine.dispose()
    error = _validate_final_tag_store_schema(source, path)
    if error:
        raise RuntimeError(error)


def _legacy_tag_store_has_rows(path: str) -> bool:
    import sqlite3

    if not path or not os.path.isfile(path):
        return False
    uri = sqlite_readonly_uri(path)
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA query_only=ON")
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        for table in ("tags", "file_tags"):
            if table in tables and connection.execute(
                f"SELECT 1 FROM {table} LIMIT 1"
            ).fetchone():
                return True
        return False
    finally:
        connection.close()


def initialize_tag_stores() -> None:
    import config
    from services.tag_store import TAG_STORE_SOURCES, tag_store_path

    paths = {source: tag_store_path(source) for source in TAG_STORE_SOURCES}
    tag_stores_dir = getattr(config, "TAG_STORES_DIR", "") or ""
    directory_exists = bool(tag_stores_dir) and os.path.isdir(tag_stores_dir)
    present = [source for source, path in paths.items() if os.path.isfile(path)]
    missing = [source for source, path in paths.items() if not os.path.isfile(path)]
    if directory_exists and present and missing:
        raise RuntimeError(f"tag_source_store_set_incomplete: {','.join(missing)}")
    if not present and _legacy_tag_store_has_rows(getattr(config, "LEGACY_TAGS_DB_PATH", "")):
        raise RuntimeError("tag_source_migration_required")
    for source, path in paths.items():
        initialize_tag_store(source, path)


def init_db():
    """初始化全部数据库：建表 + 索引 + FTS5"""
    # 1. files.db
    engine = get_engine()
    FilesBase.metadata.create_all(engine)

    # Persistent logical revision for only the file fields consumed by the
    # tag-directory read model.  This is an additive two-table migration; it
    # never rewrites the existing files table.
    from services.file_directory_ledger import ensure_schema as ensure_file_directory_schema
    with engine.begin() as conn:
        ensure_file_directory_schema(conn)

    # 自动迁移：新增 is_excluded 列（如果不存在）
    with engine.connect() as conn:
        try:
            conn.execute(text("SELECT is_excluded FROM files LIMIT 1"))
        except Exception:
            conn.execute(text(
                "ALTER TABLE files ADD COLUMN is_excluded INTEGER DEFAULT 0"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_files_excluded ON files(is_excluded)"
            ))
            conn.commit()
            logger.info("已自动添加 is_excluded 列")

    with engine.connect() as conn:
        # 复合索引
        try:
            conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_files_relative_path "
                "ON files(relative_path)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_files_mtime_rp "
                "ON files(modified_time DESC, relative_path)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_files_gallery_default "
                "ON files(is_excluded, modified_time DESC, id DESC)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_folders_parent_name "
                "ON folders(parent_path, name)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_files_excl_relpath_mtime "
                "ON files(is_excluded, relative_path, modified_time DESC, id DESC)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_files_excl_type "
                "ON files(is_excluded, file_type)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_files_excl_res_id_rp "
                "ON files(is_excluded, resolution DESC, id DESC, relative_path)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_files_excl_ctime_id_rp "
                "ON files(is_excluded, created_time DESC, id DESC, relative_path)"
            ))
            conn.commit()
        except Exception:
            pass

        # FTS5（仅索引 filename，描述搜索走 descriptions.db）
        conn.execute(text("""
            CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
                filename,
                content='files', content_rowid='id',
                tokenize='trigram'
            )
        """))
        conn.commit()

        # FTS 一致性检查（external-content FTS5 的 SELECT 读的是 files 表，必须查 files_fts_docsize）
        try:
            files_count = int(conn.execute(text("SELECT COUNT(*) FROM files")).scalar() or 0)
            fts_count = int(conn.execute(text("SELECT COUNT(*) FROM files_fts_docsize")).scalar() or 0)
            if (files_count > 0 and fts_count == 0) or (files_count == 0 and fts_count > 0):
                conn.execute(text("DROP TABLE IF EXISTS files_fts"))
                conn.execute(text("""
                    CREATE VIRTUAL TABLE files_fts USING fts5(
                        filename,
                        content='files', content_rowid='id',
                        tokenize='trigram'
                    )
                """))
                if files_count > 0:
                    conn.execute(text("""
                        INSERT INTO files_fts(rowid, filename)
                        SELECT id, filename FROM files
                    """))
                conn.commit()
                logger.info("FTS5 索引已重建: %d 条", files_count)
            elif files_count != fts_count:
                has_orphans = conn.execute(text(
                    "SELECT 1 FROM files_fts_docsize d "
                    "WHERE NOT EXISTS (SELECT 1 FROM files f WHERE f.id = d.id) LIMIT 1"
                )).scalar()
                if has_orphans:
                    conn.execute(text("DROP TABLE IF EXISTS files_fts"))
                    conn.execute(text("""
                        CREATE VIRTUAL TABLE files_fts USING fts5(
                            filename,
                            content='files', content_rowid='id',
                            tokenize='trigram'
                        )
                    """))
                    conn.execute(text("""
                        INSERT INTO files_fts(rowid, filename)
                        SELECT id, filename FROM files
                    """))
                    conn.commit()
                    logger.info("FTS5 索引含孤儿条目，已重建: %d 条", files_count)
                else:
                    conn.execute(text("""
                        INSERT INTO files_fts(rowid, filename)
                        SELECT f.id, f.filename FROM files f
                        WHERE NOT EXISTS (
                            SELECT 1 FROM files_fts_docsize d WHERE d.id = f.id
                        )
                    """))
                    conn.commit()
                    logger.info("FTS5 索引已增量补充缺失条目: %d -> %d", fts_count, files_count)
        except Exception as e:
            logger.warning("FTS 一致性检查失败: %s", e)

    # 2. source-bound tag stores; startup never migrates the legacy tags.db.
    initialize_tag_stores()

    # 3. faces.db
    faces_engine = get_faces_engine()
    FacesBase.metadata.create_all(faces_engine)
    with faces_engine.connect() as conn:
        try:
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_faces_person_file "
                "ON faces(person_id, file_id DESC)"
            ))
            conn.commit()
        except Exception:
            pass

    # 4. descriptions.db
    DescBase.metadata.create_all(get_desc_engine())

    # 5. colors.db
    ColorsBase.metadata.create_all(get_colors_engine())

    logger.info("全部数据库初始化完成（6 库独立）")


def rebuild_folder_table():
    """从 files 表重建 folders 统计表"""
    import time as _time
    from services.security import db_path_sep
    engine = get_engine()
    sep = db_path_sep()

    with engine.connect() as conn:
        t0 = _time.time()
        # 与 /api/gallery 查询同口径：排除 is_excluded 的文件。
        # 原实现不过滤 → folders.file_count 虚高 → folder 视图 total/总页数偏大 →
        # 末页空页，切换 200/500/1000 每页时页数换算对不上（任务6 分页一致性缺陷）。
        total = conn.execute(text("SELECT COUNT(*) FROM files WHERE is_excluded = 0")).scalar()
        if not total:
            conn.execute(text("DELETE FROM folders"))
            conn.commit()
            logger.info("没有文件数据，已清空文件夹统计表")
            return

        folder_counts = {}
        cursor = conn.execute(text("SELECT relative_path FROM files WHERE is_excluded = 0"))
        while True:
            batch = cursor.fetchmany(50000)
            if not batch:
                break
            for (rel_path,) in batch:
                norm_rel = (rel_path or '').replace('/', sep).replace('\\', sep)
                parts = norm_rel.split(sep)
                for depth in range(1, len(parts)):
                    folder = sep.join(parts[:depth])
                    folder_counts[folder] = folder_counts.get(folder, 0) + 1

        if not folder_counts:
            conn.execute(text("DELETE FROM folders"))
            conn.commit()
            logger.info("没有子目录数据，已清空文件夹统计表")
            return

        all_folders = set(folder_counts.keys())
        parent_children = {}
        folder_meta = {}
        for folder in all_folders:
            parts = folder.split(sep)
            name = parts[-1]
            parent = sep.join(parts[:-1]) if len(parts) > 1 else ''
            folder_meta[folder] = (parent, name)
            if parent not in parent_children:
                parent_children[parent] = set()
            parent_children[parent].add(folder)

        conn.execute(text("DELETE FROM folders"))
        insert_data = []
        for folder, count in folder_counts.items():
            parent, name = folder_meta[folder]
            has_sub = 1 if folder in parent_children else 0
            insert_data.append({
                'path': folder, 'parent': parent, 'name': name,
                'count': count, 'has_sub': has_sub,
            })

        for i in range(0, len(insert_data), 1000):
            conn.execute(text("""
                INSERT INTO folders (path, parent_path, name, file_count, has_children)
                VALUES (:path, :parent, :name, :count, :has_sub)
            """), insert_data[i:i + 1000])

        conn.commit()
        logger.info("文件夹统计表重建完成: %d 个文件夹, %.1f 秒",
                     len(folder_counts), _time.time() - t0)


def rebuild_timeline_stats():
    """重建全局时间线汇总表，避免首页每次按月扫描 files 大表"""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM timeline_stats"))
        conn.execute(text("""
            INSERT INTO timeline_stats(year, month, file_count)
            SELECT
                CAST(STRFTIME('%Y', modified_time) AS INTEGER) AS year,
                CAST(STRFTIME('%m', modified_time) AS INTEGER) AS month,
                COUNT(*) AS file_count
            FROM files
            WHERE is_excluded = 0
              AND modified_time IS NOT NULL
              AND CAST(STRFTIME('%Y', modified_time) AS INTEGER) BETWEEN 1970 AND 2100
            GROUP BY 1, 2
        """))
        conn.execute(text("""
            INSERT INTO timeline_stats(year, month, file_count)
            SELECT 0, 0, COUNT(*)
            FROM files
            WHERE is_excluded = 0
              AND modified_time IS NULL
            HAVING COUNT(*) > 0
        """))
        conn.commit()


def rebuild_fts_index():
    """全量重建 FTS5 索引"""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("DROP TABLE IF EXISTS files_fts"))
        conn.execute(text("""
            CREATE VIRTUAL TABLE files_fts USING fts5(
                filename,
                content='files', content_rowid='id',
                tokenize='trigram'
            )
        """))
        conn.execute(text("""
            INSERT INTO files_fts(rowid, filename)
            SELECT id, filename FROM files
        """))
        conn.commit()
    logger.info("FTS5 索引全量重建完成")


def _fts_filename_sizes(rows):
    """Tokenize only requested filenames in scratch memory, never scan the real index.

    Use SQLite's actual trigram tokenizer instead of guessing its Unicode/token rules.
    The single-column docsize blob also catches renamed substrings with old extra tokens.
    """
    import sqlite3

    probe = sqlite3.connect(":memory:")
    try:
        probe.execute("CREATE VIRTUAL TABLE filename_probe USING fts5(filename, tokenize='trigram')")
        probe.executemany("INSERT INTO filename_probe(rowid, filename) VALUES (?, ?)", rows)
        return dict(probe.execute("SELECT id, sz FROM filename_probe_docsize"))
    finally:
        probe.close()


def update_fts_for_files(file_ids: list):
    """Ensure requested filenames are indexed without deleting absent external rows.

    files_fts is external-content: a plain SELECT reads files, NOT index membership.
    Its real docsize rows distinguish missing entries from already indexed filenames.
    Description-only changes leave the filename index untouched. Legacy rename/delete
    inconsistencies (whose original text is unavailable here) retain the rebuild fallback.
    """
    if not file_ids:
        return
    engine = get_engine()
    rebuild_required = False
    with engine.connect() as conn:
        try:
            file_ids = list(dict.fromkeys(int(fid) for fid in file_ids))
            batch_size = 500
            inserted = 0
            for i in range(0, len(file_ids), batch_size):
                batch = file_ids[i:i + batch_size]
                placeholders = ','.join(str(fid) for fid in batch)
                current = dict(conn.execute(text(
                    f"SELECT id, filename FROM files WHERE id IN ({placeholders})"
                )).fetchall())
                indexed = dict(conn.execute(text(
                    f"SELECT id, sz FROM files_fts_docsize WHERE id IN ({placeholders})"
                )).fetchall())
                if indexed.keys() - current.keys():
                    # files was already deleted; an external-content DELETE can no
                    # longer obtain old.filename and would silently leave postings.
                    raise RuntimeError("FTS contains deleted file rows")

                existing = [(fid, name) for fid, name in current.items() if fid in indexed]
                expected_sizes = _fts_filename_sizes(existing) if existing else {}
                for fid, filename in existing:
                    if indexed[fid] != expected_sizes[fid]:
                        raise RuntimeError("FTS filename tokens changed for file %s" % fid)
                    if expected_sizes[fid] == b'\x00':
                        # FTS5 trigram has no postings for empty/<3-character names.
                        continue
                    phrase = '"' + filename.replace('"', '""') + '"'
                    matches = conn.execute(text(
                        "SELECT 1 FROM files_fts WHERE rowid = :file_id "
                        "AND filename MATCH :phrase LIMIT 1"
                    ), {"file_id": fid, "phrase": phrase}).scalar()
                    if not matches:
                        raise RuntimeError("FTS filename is stale for file %s" % fid)

                missing = current.keys() - indexed.keys()
                if missing:
                    missing_ids = ','.join(str(fid) for fid in sorted(missing))
                    conn.execute(text(f"""
                        INSERT INTO files_fts(rowid, filename)
                        SELECT id, filename FROM files WHERE id IN ({missing_ids})
                    """))
                    inserted += len(missing)
            conn.commit()
            logger.info("FTS5 索引增量检查完成: %d 条，补充 %d 条", len(file_ids), inserted)
        except Exception as e:
            logger.warning("FTS 增量更新失败，回退到全量重建: %s", e)
            conn.rollback()
            rebuild_required = True
    # Release this transaction/connection before the exceptional full rebuild.
    if rebuild_required:
        rebuild_fts_index()


# ════════════════════════════════════════════════════
# 数据模型 — files.db
# ════════════════════════════════════════════════════

class Folder(FilesBase):
    __tablename__ = 'folders'

    path = Column(Text, primary_key=True)
    parent_path = Column(Text, nullable=False, default='', index=True)
    name = Column(Text, nullable=False)
    file_count = Column(Integer, default=0)
    has_children = Column(Integer, default=0)


class TimelineStat(FilesBase):
    __tablename__ = 'timeline_stats'

    year = Column(Integer, primary_key=True)
    month = Column(Integer, primary_key=True)
    file_count = Column(Integer, nullable=False, default=0)


class File(FilesBase):
    __tablename__ = 'files'

    id = Column(Integer, primary_key=True, autoincrement=True)
    absolute_path = Column(Text, unique=True, nullable=False)
    relative_path = Column(Text, nullable=False, index=True)
    filename = Column(Text, nullable=False, index=True)
    extension = Column(Text, nullable=False, index=True)
    size = Column(Integer, nullable=False, index=True)
    file_sha512 = Column(Text)
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    resolution = Column(Integer, default=0, index=True)
    created_time = Column(DateTime)
    modified_time = Column(DateTime, index=True)
    thumbnail_path = Column(Text, default='', server_default='')
    is_favorite = Column(Integer, default=0, server_default='0', index=True)
    file_type = Column(Text, nullable=False, index=True)
    has_thumbnail = Column(Integer, default=0, server_default='0')
    has_itoi_feature = Column(Integer, default=0, server_default='0')
    is_disguised = Column(Integer, default=0, server_default='0', index=True)
    disguise_reason = Column(Text, default='', server_default='')
    is_excluded = Column(Integer, default=0, server_default='0', index=True)

    def _disguise_meta(self):
        if not self.is_disguised:
            return 'none', ''
        from services.file_integrity import classify_disguise_severity
        info = classify_disguise_severity(
            self.is_disguised,
            self.disguise_reason or '',
            self.extension or '',
            self.file_type or '',
            size=self.size,
        )
        return info['level'], info['real_ext']

    def to_dict(self):
        disguise_level, disguise_real_ext = self._disguise_meta()
        return {
            'id': self.id,
            'absolute_path': self.absolute_path,
            'relative_path': self.relative_path,
            'filename': self.filename,
            'extension': self.extension,
            'size': self.size,
            'file_sha512': self.file_sha512,
            'width': self.width,
            'height': self.height,
            'resolution': self.resolution,
            'created_time': self.created_time.isoformat() if self.created_time else None,
            'modified_time': self.modified_time.isoformat() if self.modified_time else None,
            'thumbnail_path': self.thumbnail_path,
            'is_favorite': self.is_favorite,
            'file_type': self.file_type,
            'has_thumbnail': self.has_thumbnail,
            'is_disguised': self.is_disguised or 0,
            'disguise_reason': self.disguise_reason or '',
            'disguise_level': disguise_level,
            'disguise_real_ext': disguise_real_ext,
            'is_excluded': self.is_excluded or 0,
        }

    def to_gallery_dict(self):
        thumb_url = '/api/thumbnail/' + self.relative_path.replace('\\', '/')
        disguise_level, disguise_real_ext = self._disguise_meta()
        return {
            'id': self.id,
            'filename': self.filename,
            'relative_path': self.relative_path,
            'extension': self.extension,
            'file_type': self.file_type,
            'size': self.size,
            'thumbnail_path': self.thumbnail_path,
            'has_thumbnail': self.has_thumbnail,
            'thumb_url': thumb_url,
            'is_favorite': self.is_favorite,
            'width': self.width,
            'height': self.height,
            'modified_time': self.modified_time.isoformat() if self.modified_time else None,
            'is_disguised': self.is_disguised or 0,
            'disguise_reason': self.disguise_reason or '',
            'disguise_level': disguise_level,
            'disguise_real_ext': disguise_real_ext,
            'is_excluded': self.is_excluded or 0,
        }


class SearchHistory(FilesBase):
    __tablename__ = 'search_history'

    id = Column(Integer, primary_key=True, autoincrement=True)
    search_query = Column(Text, nullable=False)
    search_type = Column(Text, nullable=False)
    created_time = Column(DateTime, default=datetime.now)

    def to_dict(self):
        return {
            'id': self.id,
            'query': self.search_query,
            'search_type': self.search_type,
            'created_time': self.created_time.isoformat() if self.created_time else None,
        }


# ════════════════════════════════════════════════════
# 数据模型 — tags.db
# ════════════════════════════════════════════════════

class Tag(TagsBase):
    __tablename__ = 'tags'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(Text, unique=True, nullable=False)
    created_time = Column(DateTime, default=datetime.now)

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'created_time': self.created_time.isoformat() if self.created_time else None,
        }


class FileTag(TagsBase):
    __tablename__ = 'file_tags'

    id = Column(Integer, primary_key=True, autoincrement=True)
    file_id = Column(Integer, nullable=False, index=True)
    tag_id = Column(Integer, ForeignKey('tags.id', ondelete='CASCADE'),
                    nullable=False, index=True)
    # store-all-filter-later (spec 2026-06-19 §4): keep the tagger score so users
    # can re-threshold at query time without reprocessing; source = which tagger.
    confidence = Column(Integer, default=0)        # tagger score ×1000 (0–1000)
    source = Column(Text, default='', index=True)  # 'ram' | 'wd' | 'scene' | ...
    rank = Column(Integer, nullable=True)

    __table_args__ = (
        # same tag may legitimately come from different taggers → source is part of the key
        UniqueConstraint('file_id', 'tag_id', 'source', name='uq_file_tag_source'),
        CheckConstraint(
            'rank IS NULL OR (rank >= 1 AND rank <= 25)',
            name='ck_file_tags_rank',
        ),
        Index(TAG_QUERY_INDEX_NAME, *TAG_QUERY_INDEX_COLUMNS),
    )


# ════════════════════════════════════════════════════
# 数据模型 — faces.db
# ════════════════════════════════════════════════════

class Person(FacesBase):
    __tablename__ = 'persons'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(Text, nullable=False, default='未命名')
    cover_face_id = Column(Integer, default=None)
    face_count = Column(Integer, default=0)
    is_hidden = Column(Integer, default=0)
    created_time = Column(DateTime, default=datetime.now)
    updated_time = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    faces = relationship('Face', backref='person', lazy='select')

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'cover_face_id': self.cover_face_id,
            'face_count': self.face_count,
            'is_hidden': self.is_hidden or 0,
            'created_time': self.created_time.isoformat() if self.created_time else None,
            'updated_time': self.updated_time.isoformat() if self.updated_time else None,
        }


class Face(FacesBase):
    __tablename__ = 'faces'

    id = Column(Integer, primary_key=True, autoincrement=True)
    file_id = Column(Integer, nullable=False, index=True)
    person_id = Column(Integer, ForeignKey('persons.id', ondelete='SET NULL'),
                       nullable=True, index=True)
    bbox_x1 = Column(Integer, nullable=False)
    bbox_y1 = Column(Integer, nullable=False)
    bbox_x2 = Column(Integer, nullable=False)
    bbox_y2 = Column(Integer, nullable=False)
    det_score = Column(Float, nullable=False)
    embedding = Column(LargeBinary, nullable=False)
    face_image = Column(LargeBinary, default=None)   # 裁剪图 BLOB
    face_image_mime = Column(Text, default='image/jpeg')
    age = Column(Integer, default=0)
    gender = Column(Text, default='')
    created_time = Column(DateTime, default=datetime.now)

    __table_args__ = (
        UniqueConstraint('file_id', 'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2',
                         name='uq_face_location'),
    )

    def to_dict(self):
        return {
            'id': self.id,
            'file_id': self.file_id,
            'person_id': self.person_id,
            'bbox': [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2],
            'det_score': round(self.det_score, 3) if self.det_score else 0,
            'has_face_image': self.face_image is not None and len(self.face_image) > 0,
            'age': self.age or 0,
            'gender': self.gender or '',
            'created_time': self.created_time.isoformat() if self.created_time else None,
        }


class FaceScan(FacesBase):
    """Durable per-file face completion marker, committed with Face rows."""
    __tablename__ = 'face_scans'

    file_id = Column(Integer, primary_key=True)
    signature = Column(Text, nullable=False, default='')
    face_count = Column(Integer, nullable=False, default=0)
    updated_at = Column(Float, nullable=False)


# ════════════════════════════════════════════════════
# 数据模型 — descriptions.db
# ════════════════════════════════════════════════════

class FileDescription(DescBase):
    __tablename__ = 'file_descriptions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    file_id = Column(Integer, unique=True, nullable=False, index=True)
    content = Column(Text, default='')
    sha512 = Column(Text, default='')
    source_file = Column(Text, default='')       # 描述来源文件路径
    source_filename = Column(Text, default='')   # 描述来源文件名
    model = Column(Text, default='')             # LLM 模型名
    tokens = Column(Integer, default=0)          # token 数
    created_time = Column(DateTime, default=datetime.now)

    def to_dict(self):
        return {
            'file_id': self.file_id,
            'content': self.content or '',
            'model': self.model or '',
            'tokens': self.tokens or 0,
        }


# ════════════════════════════════════════════════════
# 数据模型 — colors.db
# ════════════════════════════════════════════════════

class FileColor(ColorsBase):
    __tablename__ = 'file_colors'

    id = Column(Integer, primary_key=True, autoincrement=True)
    file_id = Column(Integer, unique=True, nullable=False, index=True)
    dominant_colors = Column(Text, default='')    # JSON 字符串

    def to_dict(self):
        return {
            'file_id': self.file_id,
            'dominant_colors': self.dominant_colors or '',
        }


def run_sqlite_idle_maintenance() -> int:
    """对所有已初始化的同步 SQLite 引擎执行非阻塞 shrink_memory 与 PASSIVE WAL checkpoint。"""
    engines = []
    for eng in (_files_engine, _faces_engine, _desc_engine, _colors_engine):
        if eng is not None:
            engines.append(eng)
    for eng in list(_tag_engines.values()):
        if eng is not None:
            engines.append(eng)

    maintained = 0
    for eng in engines:
        try:
            with eng.connect() as conn:
                conn.execute(text("PRAGMA wal_checkpoint(PASSIVE)"))
                conn.execute(text("PRAGMA shrink_memory"))
            maintained += 1
        except Exception:
            pass
    return maintained
