"""
缩略图 BLOB 存储（独立 SQLite 数据库）

百万级缩略图统一管理在一个 thumbnails.db 文件中。
SQLite 官方测试证实：小于 100KB 的 BLOB 读取比 fread() 快 35%。

特性：
  - 独立 DB 文件，不影响主 gallery.db
  - WAL 模式，读写不互斥
  - LRU 内存缓存，热点缩略图零 IO
  - 线程安全（每线程独立连接）
"""
import os
import sqlite3
import threading
import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class ThumbnailStore:
    """缩略图 BLOB 存储"""

    def __init__(self, db_path: str, cache_size_mb: int | None = None):
        from services.memory_guard import get_sqlite_memory_profile
        profile = get_sqlite_memory_profile()
        effective_cache_mb = int(profile["thumb_lru_mb"]) if cache_size_mb is None else int(cache_size_mb)
        self.db_path = db_path
        self._sqlite_cache_kb = int(profile["thumb_cache_kb"])
        self._sqlite_mmap_bytes = int(profile["thumb_mmap_bytes"])
        self._read_pool_workers = int(profile["thumb_read_workers"])
        self._cache_max_bytes = max(16, effective_cache_mb) * 1024 * 1024
        self._cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._cache_bytes = 0
        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._local = threading.local()
        self._all_conns: set[sqlite3.Connection] = set()
        self._read_pool: ThreadPoolExecutor | None = None
        self._initialized = False

    def _get_conn(self) -> sqlite3.Connection:
        """获取当前线程的数据库连接（线程局部）"""
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=30)
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA temp_store=MEMORY")
            if not self._initialized:
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(f"PRAGMA cache_size={self._sqlite_cache_kb}")
            conn.execute(f"PRAGMA mmap_size={self._sqlite_mmap_bytes}")
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
            self._local.conn = conn
            with self._lock:
                self._all_conns.add(conn)
        return conn

    def initialize(self):
        """创建表结构（线程安全，初始化完成后才对外发布）"""
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            conn = self._get_conn()
            conn.execute("""
                CREATE TABLE IF NOT EXISTS thumbnails (
                    key TEXT PRIMARY KEY,
                    data BLOB NOT NULL,
                    mime_type TEXT NOT NULL DEFAULT 'image/avif',
                    size INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
            self._initialized = True

            logger.info("Thumbnail DB ready: %s", self.db_path)

    def save(self, key: str, data: bytes, mime_type: str = 'image/avif'):
        """存储缩略图"""
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO thumbnails (key, data, mime_type, size) "
            "VALUES (?, ?, ?, ?)",
            (key, data, mime_type, len(data))
        )
        conn.commit()

        # 更新 LRU 缓存
        with self._lock:
            if key in self._cache:
                self._cache_bytes -= len(self._cache[key][0])
                del self._cache[key]
            self._cache[key] = (data, mime_type)
            self._cache_bytes += len(data)
            self._evict()

    def save_batch(self, items: list):
        """
        批量存储缩略图（单次事务，性能最优）。
        items: [{'key': str, 'data': bytes, 'mime_type': str}, ...]
        """
        if not items:
            return
        conn = self._get_conn()
        conn.executemany(
            "INSERT OR REPLACE INTO thumbnails (key, data, mime_type, size) "
            "VALUES (?, ?, ?, ?)",
            [(it['key'], it['data'], it['mime_type'], len(it['data']))
             for it in items]
        )
        conn.commit()

        # 同步更新 LRU 缓存并保持 _cache_bytes 精确
        with self._lock:
            for it in items:
                key = it['key']
                data = it['data']
                mime_type = it['mime_type']
                existing = self._cache.get(key)
                if existing is not None:
                    self._cache_bytes -= len(existing[0])
                self._cache[key] = (data, mime_type)
                self._cache_bytes += len(data)
                self._cache.move_to_end(key)
            self._evict()

    def load(self, key: str) -> tuple:
        """
        读取缩略图。
        返回 (data: bytes, mime_type: str) 或 (None, None)。
        """
        # LRU 缓存命中
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        # 数据库读取
        conn = self._get_conn()
        row = conn.execute(
            "SELECT data, mime_type FROM thumbnails WHERE key = ?", (key,)
        ).fetchone()

        if row is None:
            return None, None

        data, mime_type = row

        # 写入 LRU 缓存
        with self._lock:
            existing = self._cache.get(key)
            if existing is not None:
                self._cache_bytes -= len(existing[0])
            self._cache[key] = (data, mime_type)
            self._cache_bytes += len(data)
            self._cache.move_to_end(key)
            self._evict()

        return data, mime_type

    def load_many(self, keys: list[str], *, populate_cache: bool = True) -> dict[str, tuple[bytes, str]]:
        """Read uncached thumbnail keys in chunked queries and optionally populate the shared LRU."""
        ordered_keys = list(dict.fromkeys(keys))
        if not ordered_keys:
            return {}

        loaded = {}
        missing = []
        if self._cache:
            with self._lock:
                for key in ordered_keys:
                    cached = self._cache.get(key)
                    if cached is None:
                        missing.append(key)
                        continue
                    if populate_cache:
                        self._cache.move_to_end(key)
                    loaded[key] = cached
        else:
            missing = list(ordered_keys)

        if missing:
            fetched = {}
            if not populate_cache and len(missing) >= 64 and self.db_path != ":memory:":
                with self._lock:
                    if self._read_pool is None:
                        self._read_pool = ThreadPoolExecutor(
                            max_workers=self._read_pool_workers, thread_name_prefix="thumb-load-many"
                        )
                    pool = self._read_pool
                sub_size = max(16, min(128, (len(missing) + self._read_pool_workers - 1) // self._read_pool_workers))
                sub_batches = [missing[i:i + sub_size] for i in range(0, len(missing), sub_size)]

                def _fetch_sub(batch: list[str]):
                    c = self._get_conn()
                    ph = ','.join('?' for _ in batch)
                    return c.execute(
                        f"SELECT key, data, mime_type FROM thumbnails WHERE key IN ({ph})",
                        batch,
                    ).fetchall()

                for rows in pool.map(_fetch_sub, sub_batches):
                    for key, data, mime_type in rows:
                        fetched[key] = (data, mime_type)
            else:
                conn = self._get_conn()
                chunk_size = 900
                for i in range(0, len(missing), chunk_size):
                    batch = missing[i:i + chunk_size]
                    placeholders = ','.join('?' for _ in batch)
                    rows = conn.execute(
                        f"SELECT key, data, mime_type FROM thumbnails WHERE key IN ({placeholders})",
                        batch,
                    ).fetchall()
                    for key, data, mime_type in rows:
                        fetched[key] = (data, mime_type)
            if populate_cache and fetched:
                with self._lock:
                    for key, value in fetched.items():
                        existing = self._cache.get(key)
                        if existing is not None:
                            self._cache_bytes -= len(existing[0])
                        self._cache[key] = value
                        self._cache_bytes += len(value[0])
                        self._cache.move_to_end(key)
                    self._evict()
            loaded.update(fetched)

        return {key: loaded[key] for key in ordered_keys if key in loaded}

    def exists(self, key: str) -> bool:
        """检查缩略图是否存在"""
        with self._lock:
            if key in self._cache:
                return True
        conn = self._get_conn()
        row = conn.execute(
            "SELECT 1 FROM thumbnails WHERE key = ?", (key,)
        ).fetchone()
        return row is not None

    def delete(self, key: str):
        """删除缩略图"""
        conn = self._get_conn()
        conn.execute("DELETE FROM thumbnails WHERE key = ?", (key,))
        conn.commit()

        with self._lock:
            if key in self._cache:
                self._cache_bytes -= len(self._cache[key][0])
                del self._cache[key]

    def delete_many(self, keys: list):
        """批量删除"""
        if not keys:
            return
        conn = self._get_conn()
        # 分批处理，避免 SQL 参数过多
        batch_size = 500
        for i in range(0, len(keys), batch_size):
            batch = keys[i:i + batch_size]
            placeholders = ','.join('?' for _ in batch)
            conn.execute(
                f"DELETE FROM thumbnails WHERE key IN ({placeholders})", batch
            )
        conn.commit()

        with self._lock:
            for key in keys:
                if key in self._cache:
                    self._cache_bytes -= len(self._cache[key][0])
                    del self._cache[key]

    def count(self) -> int:
        """返回缩略图总数"""
        conn = self._get_conn()
        return conn.execute("SELECT COUNT(*) FROM thumbnails").fetchone()[0]

    def total_size(self) -> int:
        """返回缩略图总字节数"""
        conn = self._get_conn()
        return conn.execute(
            "SELECT COALESCE(SUM(size), 0) FROM thumbnails"
        ).fetchone()[0]

    def _evict(self):
        """LRU 淘汰（内部调用，需持有 _lock）"""
        while self._cache_bytes > self._cache_max_bytes and self._cache:
            _, (data, _) = self._cache.popitem(last=False)
            self._cache_bytes -= len(data)

    def run_idle_maintenance(self) -> None:
        """Non-blocking idle shrink_memory + PASSIVE WAL checkpoint for 24/7 stability."""
        if not self._initialized or self.db_path == ":memory:" or not os.path.exists(self.db_path):
            return
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=5)
            conn.execute("PRAGMA busy_timeout=2000")
            conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            conn.execute("PRAGMA shrink_memory")
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def close(self):
        """关闭所有线程连接及并行读取池"""
        with self._lock:
            pool = self._read_pool
            self._read_pool = None
        if pool is not None:
            def _close_thread_conn():
                c = getattr(self._local, 'conn', None)
                if c is not None:
                    try:
                        c.close()
                    except Exception:
                        pass
                    self._local.conn = None
                    with self._lock:
                        self._all_conns.discard(c)
            try:
                futs = [pool.submit(_close_thread_conn) for _ in range(16)]
                for f in futs:
                    f.result(timeout=2)
            except Exception:
                pass
            pool.shutdown(wait=True)
        conn = getattr(self._local, 'conn', None)
        if conn:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None
            with self._lock:
                self._all_conns.discard(conn)


# ──────── 全局单例 ────────

_store = None
_store_lock = threading.Lock()


def get_thumb_store() -> ThumbnailStore:
    """获取全局缩略图存储实例"""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                from config import THUMBNAIL_DB_PATH
                store = ThumbnailStore(THUMBNAIL_DB_PATH)
                store.initialize()
                _store = store
    return _store


def make_thumbnail_key(relative_path: str) -> str:
    """
    从 relative_path 生成缩略图的唯一 key。
    统一使用 / 分隔，去掉扩展名。
    例如: 'pixiv\\artist\\image.jpg' → 'pixiv/artist/image'
    """
    base, _ = os.path.splitext(relative_path)
    return base.replace('\\', '/')
