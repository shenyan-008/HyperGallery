"""pytest 全局配置 — 自动发现本地 libvips + 派生视图缓存隔离"""
import os
from pathlib import Path

_vips_bin = Path(__file__).resolve().parents[1] / "vips-dev-x64-all-8.18.2" / "vips-dev-8.18" / "bin"
if _vips_bin.exists() and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(str(_vips_bin))
    os.environ['PATH'] = str(_vips_bin) + os.pathsep + os.environ.get('PATH', '')

# 派生视图缓存默认写在"正在使用的数据库"旁边。测试进程与正在运行的正式服务
# 共用同一 profile 时会抢同一个缓存文件（SQLite 锁等待会让整批测试变得极慢，
# 还会把线上的统计值读进临时库的断言）。这里统一把测试用的缓存重定向到工作区
# 内的独立目录，生产服务不设置该变量、行为不变。
_view_cache_dir = Path(__file__).resolve().parents[1] / "logs" / "pytest-view-cache"
try:
    _view_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AISMART_VIEW_CACHE_DIR", str(_view_cache_dir))
except OSError:
    pass
