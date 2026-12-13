"""
安全工具模块 — 路径验证、请求保护
"""
import os
import sqlite3
import threading
import uuid
import secrets
import logging
from pathlib import Path
from functools import wraps
from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

_DB_SEP_LOCK = threading.Lock()
_DB_SEP_CACHE: dict[str, tuple[tuple[int, int, int], str]] = {}


def invalidate_db_path_sep_cache() -> None:
    with _DB_SEP_LOCK:
        _DB_SEP_CACHE.clear()


def db_path_sep(db_path: str | None = None) -> str:
    """Return the path separator ('\\' or '/') stored in files.relative_path for zero-scan indexed queries."""
    target = db_path
    if not target:
        try:
            import config
            target = getattr(config, "DATABASE_PATH", "")
        except Exception:
            return os.sep
    if not target or target == ":memory:" or str(target).startswith("file::memory:"):
        return os.sep
    abs_db = os.path.abspath(str(target))
    try:
        st = os.stat(abs_db)
        if st.st_size <= 0:
            return os.sep
        try:
            wal_sz = int(os.stat(abs_db + "-wal").st_size)
        except OSError:
            wal_sz = 0
        stamp = (int(st.st_mtime_ns), int(st.st_size), wal_sz)
    except OSError:
        return os.sep

    with _DB_SEP_LOCK:
        cached = _DB_SEP_CACHE.get(abs_db)
        if cached is not None and cached[0] == stamp:
            return cached[1]

    detected = os.sep
    try:
        uri = Path(abs_db).as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA query_only=ON")
            row = conn.execute(
                "SELECT relative_path FROM files "
                "WHERE instr(relative_path, '\\') > 0 OR instr(relative_path, '/') > 0 LIMIT 1"
            ).fetchone()
            if row and row[0]:
                sample = str(row[0])
                has_bs = "\\" in sample
                has_fs = "/" in sample
                if has_bs and not has_fs:
                    detected = "\\"
                elif has_fs and not has_bs:
                    detected = "/"
        finally:
            conn.close()
    except Exception:
        return os.sep

    with _DB_SEP_LOCK:
        if len(_DB_SEP_CACHE) > 32:
            _DB_SEP_CACHE.clear()
        _DB_SEP_CACHE[abs_db] = (stamp, detected)
    return detected


def normalize_db_relpath(path: str | None, *, sep: str | None = None) -> str:
    """Normalize a relative folder/file path using the active database's path separator."""
    if not path:
        return ""
    s = sep or db_path_sep()
    norm = path.replace("/", s).replace("\\", s).strip(s)
    parts = [p for p in norm.split(s) if p and p != "."]
    return s.join(parts)


# ──────── 路径安全 ────────

def safe_join(base_dir: str, user_path: str, *, resolve_symlinks: bool = False) -> str:
    """
    安全路径拼接，防止 .. 路径穿越及可选的符号链接逃逸。
    解析后的路径必须在 base_dir 之内，否则返回 403。
    同时将 Windows '\\' 与 POSIX '/' 统一转换为当前宿主 os.sep，确保跨系统拷贝数据库零 404。
    """
    base = os.path.normpath(os.path.abspath(base_dir))
    # 统一将 / 和 \ 归一化为当前系统的 os.sep，并去掉开头的分隔符防止变成绝对路径
    cleaned = (user_path or '').replace('\\', os.sep).replace('/', os.sep).lstrip(os.sep)
    full = os.path.normpath(os.path.abspath(os.path.join(base, cleaned)))
    # Windows drive roots already include a trailing separator; do not append another one.
    base_cmp = os.path.normcase(base)
    full_cmp = os.path.normcase(full)
    base_prefix = base_cmp if base_cmp.endswith(os.sep) else base_cmp + os.sep
    if full_cmp != base_cmp and not full_cmp.startswith(base_prefix):
        raise HTTPException(status_code=403, detail="路径越权访问被拒绝")
    if resolve_symlinks:
        real_base = os.path.normcase(os.path.normpath(os.path.realpath(base)))
        real_full = os.path.normcase(os.path.normpath(os.path.realpath(full)))
        real_prefix = real_base if real_base.endswith(os.sep) else real_base + os.sep
        if real_full != real_base and not real_full.startswith(real_prefix):
            raise HTTPException(status_code=403, detail="路径越权访问被拒绝")
    return full


def source_relative_path(relative_path: str, *, resolve_symlinks: bool = False) -> str:
    """Resolve a DB relative_path under the current configured SOURCE_DIR."""
    import config
    return safe_join(config.SOURCE_DIR, relative_path or '', resolve_symlinks=resolve_symlinks)


def safe_temp_path(prefix: str = 'upload_') -> str:
    """生成安全的临时文件路径（UUID，不使用用户文件名）"""
    import tempfile
    return os.path.join(tempfile.gettempdir(), f'{prefix}{uuid.uuid4().hex}')


# ──────── 文件夹过滤 ────────

def folder_like_pattern(folder: str, *, sep: str | None = None) -> str:
    """
    生成文件夹的 LIKE 模式，带目录分隔符约束。
    防止 'foo' 匹配到 'foo2/bar'。
    默认自动匹配数据库中存储的路径分隔符（支持跨 Windows/Linux 无损直读索引）。
    """
    if not folder:
        return '%'
    s = sep or db_path_sep()
    normalized = folder.replace('/', s).replace('\\', s)
    if not normalized.endswith(s):
        normalized += s
    return f'{normalized}%'


def folder_range_pattern(folder: str, *, sep: str | None = None) -> tuple[str, str]:
    """
    生成目录过滤的半开区间 [lower, upper)。

    与 folder_like_pattern 语义等价（含目录分隔符边界，'foo' 不会
    匹配 'foo2/bar'），默认对齐数据库真实分隔符，让 SQLite 直接命中
    (is_excluded, relative_path, ...) B-tree 索引做范围扫描（零 REPLACE 全表扫）。
    """
    if not folder:
        return '', chr(0x10FFFF)
    s = sep or db_path_sep()
    normalized = folder.replace('/', s).replace('\\', s)
    if not normalized.endswith(s):
        normalized += s
    return normalized, normalized + chr(0x10FFFF)


# ──────── 上传限制 ────────

MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50 MB

async def read_upload_limited(upload_file, max_size: int = MAX_UPLOAD_SIZE) -> bytes:
    """读取上传文件，限制最大大小"""
    chunks = []
    total = 0
    while True:
        chunk = await upload_file.read(8192)
        if not chunk:
            break
        total += len(chunk)
        if total > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"上传文件过大，最大允许 {max_size // (1024*1024)} MB"
            )
        chunks.append(chunk)
    return b''.join(chunks)


# ──────── 内网访问保护中间件 ────────

import ipaddress

LOCALHOST_IPS = {'127.0.0.1', '::1', 'localhost'}

# RFC 1918 内网网段
_PRIVATE_NETWORKS = [
    ipaddress.ip_network('10.0.0.0/8'),
    ipaddress.ip_network('172.16.0.0/12'),
    ipaddress.ip_network('192.168.0.0/16'),
    ipaddress.ip_network('127.0.0.0/8'),
    ipaddress.ip_network('::1/128'),
    ipaddress.ip_network('fe80::/10'),  # IPv6 链路本地
]


def _is_private_ip(host: str) -> bool:
    """判断 IP 是否属于内网地址"""
    try:
        addr = ipaddress.ip_address(host)
        return any(addr in net for net in _PRIVATE_NETWORKS)
    except ValueError:
        return host in LOCALHOST_IPS


class LocalOnlyMiddleware(BaseHTTPMiddleware):
    """仅允许内网（局域网）访问的中间件；仅在已启用登录鉴权且显式允许公网直连时放行公网 IP"""

    async def dispatch(self, request: Request, call_next):
        client_host = request.client.host if request.client else None
        if client_host and not _is_private_ip(client_host):
            from services.auth import is_public_ip_allowed
            if not is_public_ip_allowed():
                logger.warning("拒绝公网 IP 访问: %s", client_host)
                return JSONResponse(
                    status_code=403,
                    content={"detail": "仅允许内网访问"}
                )
        return await call_next(request)


# ──────── CSRF 保护（写操作） ────────

class CSRFMiddleware(BaseHTTPMiddleware):
    """
    简单 CSRF 保护：写操作必须带 X-Requested-With 头。
    浏览器跨域请求无法设置自定义头（除非先通过 CORS preflight），
    因此此检查可防止基本的 CSRF 攻击。
    """
    SAFE_METHODS = {'GET', 'HEAD', 'OPTIONS'}

    async def dispatch(self, request: Request, call_next):
        if request.method not in self.SAFE_METHODS:
            if request.url.path.startswith('/api/'):
                xhr_header = request.headers.get('X-Requested-With', '')
                if xhr_header != 'XMLHttpRequest':
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "缺少 CSRF 保护头 X-Requested-With"}
                    )
        return await call_next(request)


def sanitize_for_html(text: str) -> str:
    """转义 HTML 特殊字符，防止 XSS"""
    return (text
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('"', '&quot;')
            .replace("'", '&#x27;'))
