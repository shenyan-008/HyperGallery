# PURPOSE: Resolve profile-local Gallery paths and runtime settings. WHEN: Any service selects a library profile or persistent artifact. MAINTAIN: Keep every generated path profile-qualified. DO NOT: Add implicit migrations or write protected data during import.
import os
import sys
import logging
import subprocess

logger = logging.getLogger(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_env_file(path: str) -> None:
    """Load KEY=VALUE pairs from .env without overriding real environment variables."""
    if not os.path.isfile(path):
        return
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError as exc:
        logger.warning("Failed to load .env: %s", exc)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == '':
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid integer for %s=%r, using %d", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == '':
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid float for %s=%r, using %s", name, raw, default)
        return default


def _env_text(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw is None or raw == '' else raw


def _env_size_pair(name: str, default: tuple[int, int]) -> tuple[int, int]:
    raw = os.environ.get(name)
    if raw is None or raw == '':
        return default
    text = raw.lower().replace(' ', '')
    for sep in ('x', ',', '*'):
        if sep in text:
            left, right = text.split(sep, 1)
            try:
                return (int(left), int(right))
            except ValueError:
                break
    try:
        edge = int(text)
        return (edge, edge)
    except ValueError:
        logger.warning("Invalid size pair for %s=%r, using %s", name, raw, default)
        return default


_load_env_file(os.path.join(BASE_DIR, '.env'))

def _env_path(name: str, default: str) -> str:
    val = os.environ.get(name, default)
    if val and os.name != "nt" and "\\" in val and not val.startswith("\\\\"):
        val = val.replace("\\", "/")
    return val


def _env_key_suffix(profile: str) -> str:
    chars = []
    for ch in profile.strip().upper():
        chars.append(ch if ch.isalnum() else "_")
    return "".join(chars).strip("_")


def _library_profiles() -> list[str]:
    raw = os.environ.get("AISMART_LIBRARY_PROFILES", "local")
    names = []
    seen = set()
    for item in raw.split(","):
        name = item.strip()
        if not name or name in seen:
            continue
        if any(ch.isspace() for ch in name):
            raise ValueError("profile names in AISMART_LIBRARY_PROFILES must not contain whitespace: %r" % name)
        names.append(name)
        seen.add(name)
    return names or ["local"]


def _slot_exists(index: int) -> bool:
    prefix = "AISMART_LIBRARY_%d_" % index
    return any(key.startswith(prefix) for key in os.environ)


def _build_slot_profiles() -> dict:
    profiles = {}
    index = 1
    while _slot_exists(index):
        prefix = "AISMART_LIBRARY_%d_" % index
        profile = os.environ.get(prefix + "PROFILE", "").strip()
        source_dir = os.environ.get(prefix + "SOURCE_DIR", "").strip()
        if not profile:
            raise ValueError("%sPROFILE is required when %s* variables are used" % (prefix, prefix))
        if any(ch.isspace() for ch in profile):
            raise ValueError("%sPROFILE must not contain whitespace: %r" % (prefix, profile))
        if profile in profiles:
            raise ValueError("duplicate library profile: %r" % profile)
        if not source_dir:
            raise ValueError("%sSOURCE_DIR is required for profile %r" % (prefix, profile))
        profiles[profile] = {
            "name": os.environ.get(prefix + "NAME", profile),
            "source_dir": source_dir,
            "database_dir": _env_path(prefix + "DATABASE_DIR", os.path.join(BASE_DIR, "database", profile)),
            "database_profile": os.environ.get(prefix + "DATABASE_PROFILE", profile).strip() or profile,
            "port": _env_int(prefix + "PORT", 37422 + index),
            "description_dir": _env_path(prefix + "DESCRIPTION_DIR", ""),
            "convert_mp4_dir": _env_path(prefix + "CONVERT_MP4_DIR", ""),
        }
        index += 1
    return profiles


def _build_profiles() -> dict:
    force_named_profiles = os.environ.get("AISMART_LIBRARY_FORCE_NAMED_PROFILES", "").strip() == "1"
    if not force_named_profiles:
        slot_profiles = _build_slot_profiles()
        if slot_profiles:
            return slot_profiles

    profiles = {}
    for index, profile in enumerate(_library_profiles()):
        suffix = _env_key_suffix(profile)
        profiles[profile] = {
            "name": os.environ.get("AISMART_LIBRARY_%s_NAME" % suffix, profile),
            "source_dir": _env_path(
                "AISMART_LIBRARY_%s_SOURCE_DIR" % suffix,
                os.path.join(BASE_DIR, "sample_library", profile),
            ),
            "database_dir": _env_path(
                "AISMART_LIBRARY_%s_DATABASE_DIR" % suffix,
                os.path.join(BASE_DIR, "database", profile),
            ),
            "database_profile": os.environ.get(
                "AISMART_LIBRARY_%s_DATABASE_PROFILE" % suffix,
                profile,
            ).strip() or profile,
            "port": _env_int("AISMART_LIBRARY_%s_PORT" % suffix, 37423 + index),
            "description_dir": _env_path("AISMART_LIBRARY_%s_DESCRIPTION_DIR" % suffix, ""),
            "convert_mp4_dir": _env_path("AISMART_LIBRARY_%s_CONVERT_MP4_DIR" % suffix, ""),
        }
    return profiles


PROFILES = _build_profiles()
DEFAULT_PROFILE = os.environ.get("AISMART_DEFAULT_PROFILE", next(iter(PROFILES)))


def _get_current_profile() -> str:
    """从 --profile 命令行参数或 AISMART_PROFILE 环境变量获取 profile"""
    for i, arg in enumerate(sys.argv):
        if arg == '--profile' and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith('--profile='):
            return arg.split('=', 1)[1]
    return os.environ.get('AISMART_PROFILE', DEFAULT_PROFILE)


CURRENT_PROFILE = _get_current_profile()
if CURRENT_PROFILE not in PROFILES:
    print(f"[错误] 未知 profile: '{CURRENT_PROFILE}'")
    print(f"可用 profile: {', '.join(PROFILES.keys())}")
    sys.exit(1)

def _resolve_effective_database_profile(database_dir: str, configured_profile: str) -> str:
    """Adopt a single existing <prefix>_files.db when migrating a DB folder to NAS without renaming."""
    if os.environ.get("AISMART_DISABLE_DB_PROFILE_AUTODETECT", "").strip() == "1":
        return configured_profile
    abs_dir = os.path.abspath(database_dir)
    expected = os.path.join(abs_dir, f"{configured_profile}_files.db")
    if os.path.isfile(expected) or not os.path.isdir(abs_dir):
        return configured_profile
    suffix = "_files.db"
    candidates = []
    try:
        for fname in os.listdir(abs_dir):
            if not fname.endswith(suffix):
                continue
            prefix = fname[: -len(suffix)].strip()
            if not prefix or any(ch.isspace() for ch in prefix):
                continue
            if os.path.isfile(os.path.join(abs_dir, fname)):
                candidates.append(prefix)
    except OSError:
        return configured_profile
    if len(candidates) == 1:
        adopted = candidates[0]
        print(
            f"[AISmart Gallery] Auto-detected database profile '{adopted}' in {abs_dir} "
            f"(configured='{configured_profile}')"
        )
        return adopted
    return configured_profile


_prof = PROFILES[CURRENT_PROFILE]
DATABASE_DIR = os.path.abspath(_prof['database_dir'])
DATABASE_PROFILE = _resolve_effective_database_profile(
    DATABASE_DIR,
    _prof.get("database_profile", CURRENT_PROFILE),
)
print(f"[AISmart Gallery] Profile: {CURRENT_PROFILE} ({_prof['name']}) → {_prof['source_dir']}")

# 基础配置
PORT = _prof['port']
HOST = '0.0.0.0'
DEBUG = False

# 源文件路径（只读，绝对禁止写入）
SOURCE_DIR = _prof['source_dir']
DESCRIPTION_DIR = _prof.get('description_dir', '')
CONVERT_MP4_DIR = _prof.get('convert_mp4_dir', '')

# Generated database directory for the selected library.
DELTA_LAKE_DIR = os.path.join(DATABASE_DIR, "delta_lake")
THUMBNAIL_DIR = os.path.join(BASE_DIR, "thumbnails")
ITOI_PARQUET_DIR = DATABASE_DIR
MODELS_DIR = os.path.join(BASE_DIR, "models", "pretrained")

# 数据库文件路径（专项专库，文件名带 profile 前缀防混淆）
_p = DATABASE_PROFILE
DATABASE_PATH = os.path.join(DATABASE_DIR, f"{_p}_files.db")          # 文件基础信息
THUMBNAIL_DB_PATH = os.path.join(DATABASE_DIR, f"{_p}_thumbnails.db") # 缩略图 BLOB
LEGACY_TAGS_DB_PATH = os.path.join(DATABASE_DIR, f"{_p}_tags.db")     # legacy tags (migration/rollback only)
TAGS_DB_PATH = LEGACY_TAGS_DB_PATH                                    # compatibility for legacy read-only audits
TAG_STORES_DIR = os.path.join(DATABASE_DIR, f"{_p}_tag_stores")
TAGS_WD_DB_PATH = os.path.join(TAG_STORES_DIR, f"{_p}_tags_wd.db")
TAGS_RAM_DB_PATH = os.path.join(TAG_STORES_DIR, f"{_p}_tags_ram.db")
TAGS_SCENE_DB_PATH = os.path.join(TAG_STORES_DIR, f"{_p}_tags_scene.db")
TAGS_USER_DB_PATH = os.path.join(TAG_STORES_DIR, f"{_p}_tags_user.db")
TAGS_AGGREGATE_DB_PATH = os.path.join(TAG_STORES_DIR, f"{_p}_tags_all.db")
FACES_DB_PATH = os.path.join(DATABASE_DIR, f"{_p}_faces.db")          # 人脸 + 裁剪图
DESCRIPTIONS_DB_PATH = os.path.join(DATABASE_DIR, f"{_p}_descriptions.db")  # LLM 描述
COLORS_DB_PATH = os.path.join(DATABASE_DIR, f"{_p}_colors.db")        # 主色调
SETTINGS_DB_PATH = os.path.join(DATABASE_DIR, f"{_p}_settings.db")  # 用户可调设置（键值），与 6 个 ORM 库解耦
LLM_PROVIDER_CONFIG_PATH = os.path.join(DATABASE_DIR, f"{_p}_llm_providers.json")
# 全局共享的提供商配置（所有图库通用）；按库独立的旧文件仅作为一次性迁移来源
LLM_PROVIDER_GLOBAL_CONFIG_PATH = os.path.join(BASE_DIR, "llm_providers.json")
LLM_PROVIDER_CATALOG_CACHE_PATH = os.path.join(DATABASE_DIR, f"{_p}_llm_catalog.json")
LLM_PROVIDER_MODEL_CACHE_PATH = os.path.join(DATABASE_DIR, f"{_p}_llm_models.json")
LLM_PROVIDER_CATALOG_SEED_PATH = os.path.join(BASE_DIR, "api.json")
LLM_PROVIDER_CATALOG_URL = _env_text(
    "AISMART_LLM_PROVIDER_CATALOG_URL", "https://models.opencode.ai/api.json"
)
ARTIFACT_SIG_DB_PATH = os.path.join(DATABASE_DIR, f"{_p}_artifact_sig.db")  # 每文件每维度的生成签名（1b：stale/missing/current 判定）
# 按维度拆分的签名库：删除对应阶段文件 = 该阶段从 0 开始，互不干扰。
# 打标三维度（tags_wd/tags_ram/scene）共用 f_tag_sig.db（随打标一起重置）。
SIG_DB_PATHS = {
    "thumbnail": os.path.join(DATABASE_DIR, f"{_p}_thumb_sig.db"),
    "tags_wd": os.path.join(DATABASE_DIR, f"{_p}_tag_sig.db"),
    "tags_ram": os.path.join(DATABASE_DIR, f"{_p}_tag_sig.db"),
    "scene": os.path.join(DATABASE_DIR, f"{_p}_tag_sig.db"),
    "face": os.path.join(DATABASE_DIR, f"{_p}_face_sig.db"),
    "search": os.path.join(DATABASE_DIR, f"{_p}_search_sig.db"),
    "color": os.path.join(DATABASE_DIR, f"{_p}_color_sig.db"),
}
SQLALCHEMY_DATABASE_URI = f"sqlite:///{DATABASE_PATH}"

# Persistent derived JPEG thumbnail cache. Permanent AVIF thumbnails remain in
# THUMBNAIL_DB_PATH and are never modified by this cache.
JPEG_THUMBNAIL_CACHE_DIR = _env_path(
    "AISMART_JPEG_THUMBNAIL_CACHE_DIR",
    os.path.join(DATABASE_DIR, "cache", "jpeg_thumbnails"),
)
JPEG_THUMBNAIL_QUALITY = 85
JPEG_THUMBNAIL_CACHE_MAX_BYTES = 20 * 1024**3
JPEG_THUMBNAIL_CACHE_LOW_BYTES = 16 * 1024**3
JPEG_THUMBNAIL_CACHE_MIN_FREE_BYTES = 20 * 1024**3
JPEG_THUMBNAIL_CACHE_MIN_FREE_RATIO = 0.10


# ──────── HDD/SSD 自动检测 + 智能并发 ────────

def _detect_disk_type(path: str) -> str:
    """
    检测路径所在磁盘是 HDD 还是 SSD（带缓存，避免每次启动都调 PowerShell）。
    返回: 'HDD', 'SSD', 或 'Unknown'
    """
    import json

    # 缓存文件：存储在数据库目录中，与 profile 关联
    cache_file = os.path.join(BASE_DIR, "database", ".disk_type_cache.json")
    drive = os.path.splitdrive(os.path.abspath(path))[0]
    if not drive:
        return 'Unknown'

    # 尝试读取缓存
    try:
        if os.path.isfile(cache_file):
            with open(cache_file, 'r') as f:
                cache = json.load(f)
            cached = cache.get(drive)
            if cached:
                logger.info("磁盘类型 %s = %s（缓存命中，跳过 PowerShell 检测）", drive, cached)
                return cached
    except Exception:
        pass

    # 缓存未命中，执行检测
    disk_type = _detect_disk_type_uncached(drive)

    # 写入缓存
    try:
        cache = {}
        if os.path.isfile(cache_file):
            with open(cache_file, 'r') as f:
                cache = json.load(f)
        cache[drive] = disk_type
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, 'w') as f:
            json.dump(cache, f)
    except Exception:
        pass

    return disk_type


def _detect_disk_type_uncached(drive: str) -> str:
    """实际执行 PowerShell 检测磁盘类型"""
    try:
        result_media = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             f"Get-Partition -DriveLetter '{drive[0]}' | Get-Disk | Select-Object -ExpandProperty MediaType"],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=10
        )
        media_type = result_media.stdout.strip()

        if 'SSD' in media_type:
            return 'SSD'
        elif 'HDD' in media_type:
            return 'HDD'

        result_bus = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             f"Get-Partition -DriveLetter '{drive[0]}' | Get-Disk | Select-Object -ExpandProperty BusType"],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=10
        )
        bus_type = result_bus.stdout.strip()

        if bus_type == 'USB':
            logger.info("检测到 USB 外置盘（%s），按 HDD 处理", drive)
            return 'HDD'
        elif bus_type == 'NVMe':
            return 'SSD'
        elif bus_type in ('SATA', 'RAID'):
            return 'Unknown'
        else:
            return 'Unknown'
    except Exception:
        return 'Unknown'


def _get_optimal_workers(source_dir: str) -> int:
    """
    根据源目录所在磁盘类型自动计算最优并发数。

    HDD: 2 个进程（避免随机 I/O 风暴，磁头抖动）
    SSD: min(cpu_count, 16) 个进程（充分利用并行）
    Unknown: 4 个进程（保守默认）
    """
    cpu_count = os.cpu_count() or 4
    disk_type = _detect_disk_type(source_dir)

    if disk_type == 'HDD':
        workers = 2
        logger.info("检测到 HDD 磁盘，并发数设为 %d（避免随机 I/O）", workers)
    elif disk_type == 'SSD':
        workers = min(cpu_count, 16)
        logger.info("检测到 SSD 磁盘，并发数设为 %d", workers)
    else:
        workers = min(cpu_count, 4)
        logger.info("磁盘类型未知 (%s)，并发数设为 %d（保守默认）", disk_type, workers)

    return workers


# 多进程配置（自动检测磁盘类型）
MAX_WORKERS = _get_optimal_workers(SOURCE_DIR)

# 分页默认值
DEFAULT_PAGE_SIZE = 200
PAGE_SIZE_OPTIONS = [50, 100, 200, 500, 1000]

# 搜索历史
MAX_SEARCH_HISTORY = 10

# ──────── 以图搜图配置 ────────
# 模型选择: 'clip' (推荐，高精度) | 'mobilenet_v3' (轻量级备选)
ITOI_MODEL = _env_text('AISMART_ITOI_MODEL', 'clip')

# CLIP 模型配置（ViT-H-14: 1024维嵌入, 最高精度级别）
CLIP_MODEL_NAME = _env_text('AISMART_CLIP_MODEL_NAME', 'ViT-H-14')
CLIP_PRETRAINED = _env_text('AISMART_CLIP_PRETRAINED', 'laion2b_s32b_b79k')
SEARCH_GPU_PRECISION = _env_text('AISMART_SEARCH_GPU_PRECISION', 'fp16').lower()
REMOTE_SEARCH_MODEL_NAME = _env_text(
    'AISMART_REMOTE_SEARCH_MODEL_NAME', 'google/siglip2-so400m-patch16-384'
)
REMOTE_SEARCH_MODEL_SHA256 = _env_text(
    'AISMART_REMOTE_SEARCH_MODEL_SHA256',
    '422750e06216f053d85d4176fb6a9d4c5e71ded2d1b7c7e0e6c2efd909a1e427',
).lower()
REMOTE_SEARCH_PRECISION = _env_text(
    'AISMART_REMOTE_SEARCH_PRECISION', 'fp32'
).lower()
REMOTE_SCENE_MODEL_NAME = _env_text(
    'AISMART_REMOTE_SCENE_MODEL_NAME', 'rope_vit_reg4_b14_capi-places365'
)
REMOTE_SCENE_MODEL_SHA256 = _env_text(
    'AISMART_REMOTE_SCENE_MODEL_SHA256',
    '1f15b8b62947f899bf07c40b49d8b74d8154f93ebe90dd2753344cac8ed097a2',
).lower()
REMOTE_SCENE_METADATA_SHA256 = _env_text(
    'AISMART_REMOTE_SCENE_METADATA_SHA256',
    '242fe09aaafcb5f56d805cfd3cd1c5b78f8be47a153b88d275335a2383160fd8',
).lower()

# MobileNetV3 备选配置
CNN_MODEL = "mobilenet_v3"

# 相似度阈值（0-1，低于此值不显示）
# ViT-H-14 高维模型余弦相似度分布更分散，阈值适当降低
SIMILARITY_THRESHOLD = 0.35

# FAISS 索引配置
ITOI_PARQUET_PATH = os.path.join(ITOI_PARQUET_DIR, f"{DATABASE_PROFILE}_features.parquet")
HNSW_THRESHOLD = 5000     # 超过此数量自动切换为 HNSW 索引
HNSW_M = 32               # HNSW 每个节点的连接数
HNSW_EF_CONSTRUCTION = 200 # HNSW 构建质量（越大越准，越慢）
HNSW_EF_SEARCH = 64        # HNSW 搜索质量

# ──────── 人脸识别配置（基础，被下方覆盖，已删除重复）────────

# 缩略图配置（短边 640 / AVIF Q85，2026-06-20 质量测试定稿）
# 用途：前端画廊显示 + 标签(RAM++/WD)/场景/色调 三类 AI（容忍压缩）。
# SigLIP2 嵌入 与 人脸 质量敏感、锁一次 → 仍用原图（见 docs spec 2026-06-19 §5.2）。
# 短边 640 覆盖人脸检测(640) 及所有 AI 模型输入(≤448)。
# 注意：改这两个值会使旧缩略图(300/65)与新值不一致 → 需重建 thumbnails.db。
# ENV provides the DEFAULT; the web setting (settings_store) overrides at runtime via
# services.processing_settings. Precedence: web setting > ENV default > this hardcoded fallback.
THUMBNAIL_SHORT_EDGE = int(os.environ.get('AISMART_THUMB_SHORT_EDGE', '640'))
THUMBNAIL_QUALITY = int(os.environ.get('AISMART_THUMB_QUALITY', '85'))

# 支持的格式
IMAGE_EXTENSIONS = {
    '.jpeg', '.jpg', '.png', '.gif', '.bmp', '.tiff', '.tif',
    '.webp', '.avif', '.heic', '.ico', '.tga',
    '.raw', '.cr2', '.nef', '.dng', '.arw',
    '.psd', '.psb', '.exr', '.pcx', '.jp2', '.dds', '.hdr',
    '.cin', '.xcf', '.apng', '.icns', '.qoi',
    '.svg', '.ai', '.pdf', '.cdr', '.wmf',
    '.dxf', '.emf', '.plt', '.pict',
    '.dcm', '.fit', '.fits', '.pbm', '.pgm', '.ppm',
    '.blp', '.iff'
}

VIDEO_EXTENSIONS = {
    '.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm',
    '.mpeg', '.mpg', '.3gp', '.ogv', '.ts', '.f4v',
    '.vob', '.asf', '.m4v', '.mts', '.m2ts'
}

NON_MP4_VIDEO_EXTENSIONS = VIDEO_EXTENSIONS - {'.mp4'}

GIF_EXTENSION = '.gif'

ALL_SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

# Flask-Caching 配置
CACHE_TYPE = 'SimpleCache'
CACHE_DEFAULT_TIMEOUT = 300

# ──────── 人脸识别配置 ────────
FACE_MODEL_NAME = _env_text('AISMART_FACE_MODEL_NAME', 'buffalo_l')   # InsightFace model pack
FACE_DET_SIZE = _env_size_pair('AISMART_FACE_DET_SIZE', (640, 640))   # detect input size
FACE_DET_THRESH = _env_float('AISMART_FACE_DET_THRESH', 0.5)          # InsightFace legacy-effective threshold
FACE_CLUSTER_THRESH = _env_float('AISMART_FACE_CLUSTER_THRESH', 0.55) # clustering threshold
FACE_CLUSTER_MIN_SAMPLES = 1            # DBSCAN 最少样本数（1=单张人脸也建Person）
FACE_MATCH_THRESH = _env_float('AISMART_FACE_MATCH_THRESH', 0.50)     # incremental match threshold
FACE_CROP_SIZE = _env_int('AISMART_FACE_CROP_SIZE', 160)              # face crop size
FACE_CACHE_DIR = os.path.join(BASE_DIR, 'models_cache', 'insightface')
FACE_CROPS_DIR = os.path.join(DATABASE_DIR, 'face_crops')

# ──────── LLM 描述生成配置 ────────
# OpenAI-compatible endpoint. Override these in .env for public deployments.
LLM_API_BASE = os.environ.get("AISMART_LLM_API_BASE", "http://127.0.0.1:8000/v1").rstrip('/')
LLM_API_KEY = os.environ.get("AISMART_LLM_API_KEY", "")
LLM_MODEL_NAME = os.environ.get("AISMART_LLM_MODEL", "qwen3.5-27b")

# 图片预处理：发送前缩放到此尺寸（匹配视觉编码器 image_max_pixels ≈ 2048²）
# 2048px: OCR 精度显著优于 1024px，超过 2048 被模型内部缩放无意义
LLM_MAX_IMAGE_SIZE = _env_int("AISMART_LLM_MAX_IMAGE_SIZE", 2048)

# 并发请求数（匹配 vLLM --max-num-seqs 8）
LLM_CONCURRENCY = _env_int("AISMART_LLM_CONCURRENCY", 4)

# 单次请求超时（秒）
# 多模态大模型 + 2048px 大图 + 8192 max_tokens 需要较长时间
# 批量并发时 vLLM 侧排队也会加长响应时间
LLM_TIMEOUT = _env_int("AISMART_LLM_TIMEOUT", 180)

# 视频/GIF 多帧请求超时（秒）
# 几百帧的视频请求 token 量巨大，prefill + 生成需要更长时间
LLM_VIDEO_TIMEOUT = _env_int("AISMART_LLM_VIDEO_TIMEOUT", 600)

# 生成参数
LLM_MAX_TOKENS = _env_int("AISMART_LLM_MAX_TOKENS", 8192)
LLM_TEMPERATURE = _env_float("AISMART_LLM_TEMPERATURE", 0.3)

# 描述生成提示词（视觉描述 + OCR + 翻译）
LLM_DESCRIPTION_PROMPT = (
    "请分析这张图片，全程用中文，直接输出纯文本，禁止Markdown格式，禁止输出段落标题。\n"
    "\n"
    "1. 用中文简要描述画面主体、场景类型、构图风格和整体氛围。"
    "如果是证件、截图、文档、表格、聊天记录等特殊类型，请明确指出。\n"
    "\n"
    "2. 如果图中有文字，将所有可见文字原样逐字抄录，保持原始排版，不遗漏。"
    "包括标题、正文、标签、水印、按钮、表格、聊天消息、证件字段、手写文字等。"
    "表格保持行列对应。如果图中没有任何文字，什么都不要写，直接跳过。\n"
    "\n"
    "3. 如果提取的文字中有非中文内容，逐条翻译为中文，格式：原文 → 中文。"
    "如果没有非中文内容，什么都不要写，直接跳过。\n"
)

# 视频/GIF 描述生成提示词（多帧采样分析）
VIDEO_DESCRIPTION_PROMPT = (
    "请详细分析这段视频画面，全程用中文。\n"
    "【格式要求】直接输出纯文本，绝对禁止使用任何Markdown语法，"
    "包括但不限于：**加粗**、*斜体*、# 标题、- 列表、```代码块```。"
    "如需分点，直接用数字编号（1. 2. 3.）。\n"
    "\n"
    "要求尽可能详尽地描述以下内容：\n"
    "1. 场景与环境：每个场景的地点、时间、天气、室内外、布景等细节。\n"
    "2. 人物与动作：出场人物的外貌、服装、表情、动作、互动关系。\n"
    "3. 剧情与事件：按时间顺序描述发生了什么事情，前因后果，情节转折。\n"
    "4. 画面文字：所有可见文字原样逐字抄录（标题、字幕、标签、水印等），保持原始排版。\n"
    "5. 视觉风格：色调、光线、镜头运动、特效、构图特点。\n"
    "6. 情感氛围：画面传达的情绪、紧张感、喜悦、悲伤等。\n"
    "\n"
    "不要遗漏任何细节。如果有非中文文字，逐条翻译为中文。\n"
    "只描述实际看到的内容，不要编造。\n"
)
