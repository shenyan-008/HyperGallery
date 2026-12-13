# PURPOSE: Build the Gallery web application and manage process-owned services. WHEN: Start or stop an HTTP profile. MAINTAIN: Fail closed before serving when required profile state is invalid. DO NOT: Start artifact processing implicitly or bypass writer leases.
"""
AISmart Gallery — FastAPI 主入口
"""
# torch MUST load before numpy/onnxruntime/pyvips or its shm.dll fails on Windows (WinError 127).
# Importing it first here loads it process-wide for every later user (e.g. services.ram_tagger /
# RAM++ tagging). Verified: torch-first OK; numpy-then-torch or onnx-then-torch → WinError 127.
# But torch-first then loads its own OpenMP (libiomp5md.dll) before onnxruntime/sklearn pull in
# libomp.dll → "OMP Error #15" aborts startup on a clean process. KMP_DUPLICATE_LIB_OK=TRUE lets
# the duplicate OpenMP runtime coexist (same workaround the repo's scripts already use).
# See docs/known_errors.md.
import os
if os.environ.get("AISMART_APP_CPU_ONLY", "0") != "1":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        import torch
    except Exception:
        if os.environ.get('AISMART_LOCAL_GPU_REQUIRED') == '1':
            raise
    else:
        if os.environ.get('AISMART_LOCAL_GPU_REQUIRED') == '1' and not torch.cuda.is_available():
            raise RuntimeError('指定的 GPU 无法被本地 CUDA 使用；没有改用其他 GPU 或 CPU。')
elif os.environ.get('AISMART_LOCAL_GPU_REQUIRED') == '1':
    raise RuntimeError('无法同时指定 GPU 和 AISMART_APP_CPU_ONLY=1。')

import sys
import asyncio
import logging
import webbrowser
import threading
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

# 确保项目根目录在 sys.path 中
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# 自动发现本地 libvips（开箱即用，无需用户手动配 PATH）
_vips_bin = Path(__file__).parent / "vips-dev-x64-all-8.18.2" / "vips-dev-8.18" / "bin"
if _vips_bin.exists() and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(str(_vips_bin))
    os.environ['PATH'] = str(_vips_bin) + os.pathsep + os.environ.get('PATH', '')

# 添加 imagededup 本地源码路径
imagededup_path = Path(__file__).parent / "Reference" / "图片排重3" / "imagededup-master"
if imagededup_path.exists():
    sys.path.insert(0, str(imagededup_path))

import config
from services.runtime_logging import configure_runtime_logging


WEB_LOG_PATH = configure_runtime_logging(BASE_DIR, config.CURRENT_PROFILE)
logger = logging.getLogger(__name__)


class FaceWriterLeaseMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.method not in {"POST", "PUT", "PATCH", "DELETE"} or not request.url.path.startswith("/api/faces"):
            return await call_next(request)
        from services.profile_lease import ProfileLeaseBusy, acquire_face_pipeline_lease
        try:
            lease = acquire_face_pipeline_lease(config.DATABASE_DIR, "faces-web-write")
        except ProfileLeaseBusy as exc:
            return JSONResponse({"detail": str(exc)}, status_code=409)
        try:
            return await call_next(request)
        finally:
            lease.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：启动时初始化，关闭时清理"""
    # ── 启动 ──
    from services.auth import log_auth_startup_status

    log_auth_startup_status(config.HOST)

    from models.database import init_db

    init_db()
    logger.info("数据库初始化完成")
    from services.tag_aggregate_sync import start_tag_aggregate_sync_if_enabled

    tag_aggregate_sync = start_tag_aggregate_sync_if_enabled("gallery-app")
    app.state.tag_aggregate_sync = tag_aggregate_sync

    # 空库首次启动：经 command center 自动提交一次「扫描」任务——
    # 与网页扫描按钮完全同一条 CLI 管线（仅登记元数据，不生成缩略图）。
    # 非空库绝不自动扫描；缩略图等产物仍由任务管线/网页按钮显式触发。
    from services.initializer import submit_first_scan_if_empty

    _autoscan_status = submit_first_scan_if_empty()
    if _autoscan_status != "skipped":
        logger.info("检测到空库，首次扫描任务已自动提交: %s", _autoscan_status)

    # Existing non-empty profiles without a current directory index, and
    # profiles with a resumable pending build, are repaired in the background.
    # An empty profile waits for the scan task's successful completion hook.
    try:
        from services import tag_directory_index
        index_status = tag_directory_index.ensure_index_background(reason="startup")
        if index_status.get("status") not in {"ready", "disabled", "waiting_for_scan"}:
            logger.info("标签目录索引启动状态: %s", index_status)
    except Exception:
        logger.warning("标签目录索引启动检查失败", exc_info=True)

    # 后台预热文件树缓存（不阻塞启动）
    from routes.file_tree import prewarm_tree_cache
    asyncio.create_task(prewarm_tree_cache())

    # 后台预热视图派生缓存（时间线月度计数/统计/扩展名 → 首次点击即毫秒级）
    try:
        from services.view_warmup import start_view_warmup

        await start_view_warmup()
    except Exception:
        logger.warning("视图派生缓存预热调度失败", exc_info=True)

    # 定时自动更新调度器（默认关闭，仅用户显式启用后才按自定义步骤定时执行）
    auto_update_scheduler = None
    try:
        from services.auto_update import get_auto_update_scheduler
        auto_update_scheduler = get_auto_update_scheduler()
        auto_update_scheduler.start()
    except Exception:
        logger.warning("定时自动更新调度器启动失败", exc_info=True)

    # 7×24 空闲 SQLite 内存收缩与轻量 WAL PASSIVE checkpoint
    try:
        from services.memory_guard import register_idle_maintenance
        from models.database import run_sqlite_idle_maintenance
        from services.thumb_store import get_thumb_store

        register_idle_maintenance("sqlite_databases", run_sqlite_idle_maintenance)
        register_idle_maintenance(
            "sqlite_thumb_store",
            lambda: get_thumb_store().run_idle_maintenance(),
        )
        from services.media_ssd_cache import media_ssd_cache
        register_idle_maintenance(
            "media_ssd_cache",
            lambda: media_ssd_cache.evict_if_needed(force=False),
        )
    except Exception:
        logger.warning("SQLite 空闲维护钩子注册失败", exc_info=True)

    try:
        yield  # 应用运行中
    finally:
        try:
            from services.video_hls_cache import hls_manager
            hls_manager.shutdown_all()
        except Exception:
            pass
        try:
            from services.memory_guard import stop_reaper
            stop_reaper()
        except Exception:
            pass
        if auto_update_scheduler is not None:
            auto_update_scheduler.stop()
        if tag_aggregate_sync is not None:
            tag_aggregate_sync.stop()
        from services.tag_aggregate import close_tag_aggregate_resources

        close_tag_aggregate_resources()
        # Compatibility hook only: statistics are now owned by the explicit
        # command-center task and persisted in the existing tag stores.
        from services import tag_stats

        tag_stats.shutdown_tag_stats(timeout=0)
        # ── 关闭 ──
        logger.info("应用关闭")


def create_app() -> FastAPI:
    """创建并配置 FastAPI 应用"""
    app = FastAPI(
        title="AISmart Gallery",
        description="智能图库管理系统",
        version="15.0.0",
        lifespan=lifespan,
    )

    @app.get("/health", include_in_schema=False)
    async def health():
        return {"status": "ok"}

    # 安全中间件（Starlette 为 LIFO：最后注册的在最外层最先执行）
    # 期望入站顺序：LocalOnly -> Auth -> CSRF -> FaceWriterLease -> GZip -> 路由
    from services.security import LocalOnlyMiddleware, CSRFMiddleware
    from services.auth import AuthMiddleware
    app.add_middleware(GZipMiddleware, minimum_size=500)
    app.add_middleware(FaceWriterLeaseMiddleware)
    app.add_middleware(CSRFMiddleware)
    app.add_middleware(AuthMiddleware)
    app.add_middleware(LocalOnlyMiddleware)

    # 全局内存不足 OOM 护栏异常处理器（任何重型加载触发均优雅返回 HTTP 503，绝不拖垮整个容器）
    from services.memory_guard import InsufficientMemoryError

    @app.exception_handler(InsufficientMemoryError)
    async def _memory_guard_exception_handler(_request: Request, exc: InsufficientMemoryError):
        return JSONResponse(status_code=503, content=exc.to_http_detail())

    # 挂载静态文件目录
    app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

    # 缩略图数据库初始化（百万缩略图统一存储在 thumbnails.db 中，不再使用文件系统）
    from services.thumb_store import get_thumb_store
    get_thumb_store()  # 确保表结构已创建

    # 注册路由
    register_routers(app)

    # 注册主页
    register_index_route(app)

    return app


def register_routers(app: FastAPI):
    """注册所有 API 路由"""
    from routes.gallery import gallery_router
    from routes.viewer import viewer_router
    from routes.file_tree import file_tree_router
    from routes.search import search_router
    from routes.tags import tags_router
    from routes.favorites import favorites_router
    from routes.timeline import timeline_router
    from routes.description import description_router
    from routes.download import download_router
    from routes.image_search import image_search_router
    from routes.video_search import video_search_router
    from routes.update import update_router
    from routes.settings import settings_router
    from routes.llm_providers import llm_provider_router
    from routes.faces import faces_router
    from routes.impact import impact_router
    from routes.build import build_router
    from routes.cli_tasks import cli_tasks_router
    from routes.compute import compute_router
    from routes.auth import auth_router
    from routes.ssd_cache import ssd_cache_router

    app.include_router(gallery_router)
    app.include_router(viewer_router)
    app.include_router(file_tree_router)
    app.include_router(search_router)
    app.include_router(tags_router)
    app.include_router(favorites_router)
    app.include_router(timeline_router)
    app.include_router(description_router)
    app.include_router(download_router)
    app.include_router(image_search_router)
    app.include_router(video_search_router)
    app.include_router(update_router)
    app.include_router(settings_router)
    app.include_router(llm_provider_router)
    app.include_router(faces_router)
    app.include_router(impact_router)
    app.include_router(build_router)
    app.include_router(cli_tasks_router)
    app.include_router(compute_router)
    app.include_router(auth_router)
    app.include_router(ssd_cache_router)


def register_index_route(app: FastAPI):
    """注册主页路由"""
    templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        import json
        from services.auth import is_auth_enabled
        from services.guest_access import get_current_auth_context

        ctx = get_current_auth_context()
        guest_policy_dict = ctx.policy.to_public_dict() if ctx.is_guest else None
        # Prevent </script> injection via safe JSON escaping
        guest_policy_json = json.dumps(guest_policy_dict, ensure_ascii=False).replace("</", "<\\/")
        auth_user_json = json.dumps(ctx.username, ensure_ascii=False).replace("</", "<\\/")
        auth_display_json = json.dumps(ctx.display_name, ensure_ascii=False).replace("</", "<\\/")

        response = templates.TemplateResponse(request, "index.html", {
            "DEFAULT_PAGE_SIZE": config.DEFAULT_PAGE_SIZE,
            "PAGE_SIZE_OPTIONS": config.PAGE_SIZE_OPTIONS,
            "AUTH_ENABLED": is_auth_enabled(),
            "AUTH_ROLE": ctx.role,
            "AUTH_USER_JSON": auth_user_json,
            "AUTH_DISPLAY_JSON": auth_display_json,
            "GUEST_POLICY_JSON": guest_policy_json,
        })
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response


# 创建应用实例（uvicorn 入口）
app = create_app()


def open_browser():
    """延迟打开浏览器"""
    browser_host = 'localhost' if config.HOST == '0.0.0.0' else config.HOST
    webbrowser.open(f"http://{browser_host}:{config.PORT}")


if __name__ == "__main__":
    import uvicorn

    # 启动后自动打开浏览器
    threading.Timer(1.5, open_browser).start()

    _pname = config.PROFILES[config.CURRENT_PROFILE]['name']
    print("[Gallery] profile=%s name=%s source=%s" % (config.CURRENT_PROFILE, _pname, config.SOURCE_DIR), flush=True)
    print("[Gallery] web=http://%s:%d docs=http://%s:%d/docs" % (
        config.HOST, config.PORT, config.HOST, config.PORT), flush=True)
    print("[Gallery] detailed log=%s" % WEB_LOG_PATH, flush=True)
    logger.info("AISmart Gallery 启动中 [%s] %s, 端口: %d",
                config.CURRENT_PROFILE, _pname, config.PORT)
    logger.info("浏览器将自动打开: http://%s:%d", config.HOST, config.PORT)
    logger.info("API 文档: http://%s:%d/docs", config.HOST, config.PORT)

    uvicorn.run(
        "app:app",
        host=config.HOST,
        port=config.PORT,
        reload=False,
        log_level="info",
        access_log=False,
    )
