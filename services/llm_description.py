"""
LLM 描述生成服务（生产级加固版 v2）

使用 vLLM 部署的 Qwen3.5-27B-AWQ 多模态大模型为图片/GIF/视频生成中文描述。
基于基准测试，推荐 1024px + 并发=4 配置（107.8 tok/s, 21.6 张/分）。

加固措施：
- 原子文件写入（.tmp → os.replace），防断电半截文件
- LLM 返回内容校验（拒绝空/过短/重复循环内容）
- 网络重试（指数退避，3 次重试）
- 天然断点续传（按 descriptions.db 中无内容来筛选）
- 线程池异常隔离（per-file 捕获，不中断整批）
- 临时文件必清理（UUID 命名 + finally 块）
- 文件名安全清洗（去除非法字符）
- 连接池复用（批量模式下共享 httpx.Client）
- Token 用量统计 + 超限警告
"""
import os
import re
import uuid
import base64
import logging
import time
import threading
import subprocess
import tempfile
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from io import BytesIO
from queue import Queue
from typing import Optional, Tuple, List
import math

from PIL import Image, ImageDraw

from config import (
    LLM_MODEL_NAME, LLM_API_KEY,
    LLM_DESCRIPTION_PROMPT, VIDEO_DESCRIPTION_PROMPT, DESCRIPTION_DIR,
    VIDEO_EXTENSIONS, GIF_EXTENSION,
)
from services.llm_provider_registry import (
    LLMRuntimeConfig, get_active_runtime,
    THINKING_ADAPTER_NONE, THINKING_ADAPTER_OPENAI, THINKING_ADAPTER_QWEN,
)

logger = logging.getLogger(__name__)

# 无效文件标记（写入 description content，使文件不会被再次处理）
INVALID_FILE_PREFIX = '[INVALID_FILE:'

# 重复检测阈值
MAX_CONSECUTIVE_REPEAT = 30
MIN_CHAR_DIVERSITY = 0.03

# 网络重试配置
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2

# 内容质量重试次数
CONTENT_MAX_RETRIES = 3

# Token 警告阈值
TOKEN_WARN_THRESHOLD = 250000

# Each video/GIF retains extracted frames; do not multiply this memory by the
# image request limit (up to 64). Convergence reuses the same independent-file cap.
MAX_VIDEO_DESCRIPTION_WORKERS = 4


def _retry_delay_seconds(response, attempt: int) -> float:
    """Honor a provider Retry-After value, otherwise use exponential backoff."""
    try:
        value = float(response.headers.get("Retry-After", ""))
        if value >= 0:
            return min(value, 300.0)
    except (AttributeError, TypeError, ValueError):
        pass
    return float(RETRY_BACKOFF_BASE ** attempt)


def _runtime_or_active(runtime: Optional[LLMRuntimeConfig] = None) -> LLMRuntimeConfig:
    return runtime or get_active_runtime()


def _llm_headers(runtime: Optional[LLMRuntimeConfig] = None) -> dict:
    # Keep the no-argument fallback for legacy callers and existing integration tests.
    api_key = runtime.api_key if runtime is not None else LLM_API_KEY
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


def _request_payload(
    runtime: LLMRuntimeConfig,
    messages: list[dict],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> dict:
    payload = {
        "model": runtime.model,
        "messages": messages,
        "max_tokens": runtime.max_tokens if max_tokens is None else max_tokens,
        "temperature": runtime.temperature if temperature is None else temperature,
    }
    opts = runtime.request_options()
    payload.update(opts)
    # Local/LAN FastLLM & vLLM endpoints expect chat_template_kwargs={"enable_thinking": false}
    # and reasoning_effort="none" (never "off", which FastLLM Pydantic rejects with 422);
    # cloud Qwen APIs (e.g. ModelScope) reject chat_template_kwargs, so scope it to local/LAN hosts.
    if (
        "enable_thinking" in opts
        and not bool(opts["enable_thinking"])
        and "chat_template_kwargs" not in payload
        and any(h in (runtime.base_url or "") for h in ("127.0.0.1", "localhost", "192.168.", "10.", "172."))
    ):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload.setdefault("reasoning_effort", "none")
    return payload


def _token_info(data: dict, runtime: LLMRuntimeConfig) -> dict:
    usage = data.get('usage', {}) if isinstance(data, dict) else {}
    return {
        'prompt_tokens': usage.get('prompt_tokens', 0) or usage.get('input_tokens', 0),
        'completion_tokens': usage.get('completion_tokens', 0) or usage.get('output_tokens', 0),
        'total_tokens': usage.get('total_tokens', 0),
        'model': runtime.display_model,
        'provider_id': runtime.provider_id,
    }


def _responses_payload(
    runtime: LLMRuntimeConfig,
    messages: list[dict],
    max_tokens: Optional[int] = None,
) -> dict:
    """OpenAI Responses 协议载荷（OpenCode Zen Go 等仅实现该协议的网关使用）。"""
    input_items = []
    for message in messages:
        content = message.get("content")
        role = message.get("role", "user")
        if isinstance(content, str):
            input_items.append({"role": role, "content": content})
            continue
        parts = []
        for part in content or []:
            part_type = part.get("type")
            if part_type == "text":
                parts.append({"type": "input_text", "text": part.get("text", "")})
            elif part_type == "image_url":
                parts.append({
                    "type": "input_image",
                    "image_url": (part.get("image_url") or {}).get("url", ""),
                })
        input_items.append({"role": role, "content": parts})
    payload = {
        "model": runtime.model,
        "input": input_items,
        "max_output_tokens": runtime.max_tokens if max_tokens is None else max_tokens,
    }
    if runtime.reasoning_effort != 'off':
        payload["reasoning"] = {"effort": runtime.reasoning_effort}
    return payload


def _build_request_payload(
    runtime: LLMRuntimeConfig,
    messages: list[dict],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> dict:
    if _effective_protocol(runtime) == "openai_responses":
        return _responses_payload(runtime, messages, max_tokens)
    return _request_payload(runtime, messages, max_tokens, temperature)


# ──────────────────────────────────────────────
# 请求协议自动兜底：chat/completions 500/404/405 的网关（如 OpenCode Go 订阅）
# 自动改用 /responses；/responses 404/405 的网关自动改回 chat/completions。
# 成功后按 base_url 记住（进程内），后续请求直达正确协议。
# ──────────────────────────────────────────────

_ALT_PROTOCOL = {
    "chat_completions": "openai_responses",
    "openai_responses": "chat_completions",
}
_LEARNED_PROTOCOLS: dict[str, str] = {}
_LEARNED_PROTOCOLS_LOCK = threading.Lock()


def _effective_protocol(runtime: LLMRuntimeConfig) -> str:
    key = runtime.base_url.rstrip("/")
    with _LEARNED_PROTOCOLS_LOCK:
        learned = _LEARNED_PROTOCOLS.get(key)
    if learned:
        return learned
    return getattr(runtime, "request_protocol", "chat_completions") or "chat_completions"


def _endpoint_for(runtime: LLMRuntimeConfig) -> str:
    base = runtime.base_url.rstrip("/")
    if _effective_protocol(runtime) == "openai_responses":
        return base + "/responses"
    return base + "/chat/completions"


def _should_try_alt_protocol(runtime: LLMRuntimeConfig, status_code: int) -> bool:
    current = _effective_protocol(runtime)
    if _ALT_PROTOCOL.get(current) is None:
        return False
    if current == "chat_completions":
        # chat 500：OpenCode Go 类网关对 chat/completions 确定性 500
        return status_code in (404, 405, 500)
    # /responses 不存在或方法不允许
    return status_code in (404, 405)


def _post_llm(
    client,
    runtime: LLMRuntimeConfig,
    messages: list[dict],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    file_hint: str = "",
    payload: Optional[dict] = None,
):
    """按生效协议 POST 一次；端点级失败（协议不匹配）自动换备用协议重试一次。

    Returns (response, payload, runtime) —— payload/runtime 为实际发出的协议视图，
    调用方的 400 思考兜底分支据此继续；重试时可传回修改后的 payload（如 400 思考兜底载荷）。
    """
    if payload is None:
        payload = _build_request_payload(runtime, messages, max_tokens, temperature)
    resp = client.post(_endpoint_for(runtime), json=payload, headers=_llm_headers(runtime))
    if _should_try_alt_protocol(runtime, resp.status_code):
        current = _effective_protocol(runtime)
        alt = _ALT_PROTOCOL[current]
        alt_runtime = replace(runtime, request_protocol=alt)
        alt_payload = _build_request_payload(alt_runtime, messages, max_tokens, temperature)
        logger.warning(
            "LLM 端点 %s 返回 HTTP %d，自动改用 %s 协议重试 [%s]",
            _endpoint_for(runtime), resp.status_code, alt, file_hint,
        )
        alt_resp = client.post(
            _endpoint_for(alt_runtime), json=alt_payload, headers=_llm_headers(alt_runtime),
        )
        if alt_resp.status_code < 400:
            with _LEARNED_PROTOCOLS_LOCK:
                _LEARNED_PROTOCOLS[runtime.base_url.rstrip("/")] = alt
            resp, payload, runtime = alt_resp, alt_payload, alt_runtime
    return resp, payload, runtime


# ──────────────────────────────────────────────
# 文件名安全
# ──────────────────────────────────────────────

_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _sanitize_filename(name: str) -> str:
    return _UNSAFE_CHARS.sub('_', name)

_SKIP_REPEAT_CHARS = set(' \t\n\r—–-=_.·。，、')


def _is_repetitive(text: str) -> bool:
    if not text or len(text) < 50:
        return False
    count = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1] and text[i] not in _SKIP_REPEAT_CHARS:
            count += 1
            if count > MAX_CONSECUTIVE_REPEAT:
                return True
        else:
            count = 1
    return False


# ──────────────────────────────────────────────
# 图片预处理
# ──────────────────────────────────────────────

_LLM_PIXEL_LIMIT_LOCK = threading.RLock()
_LLM_MAX_IMAGE_PIXELS = 500_000_000


@contextmanager
def _scoped_llm_pixel_limit(max_pixels: int = _LLM_MAX_IMAGE_PIXELS):
    """Temporarily raise Pillow's pixel limit without modifying global default permanently."""
    with _LLM_PIXEL_LIMIT_LOCK:
        previous = Image.MAX_IMAGE_PIXELS
        if previous is not None and (max_pixels is None or max_pixels > previous):
            Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            yield
        finally:
            Image.MAX_IMAGE_PIXELS = previous


def _interruptible_sleep(seconds: float, cancel_event=None) -> bool:
    """Sleep up to ``seconds``; return True immediately if ``cancel_event`` is triggered."""
    if seconds <= 0:
        return bool(cancel_event is not None and cancel_event.is_set())
    if cancel_event is None:
        time.sleep(seconds)
        return False
    deadline = time.monotonic() + float(seconds)
    while True:
        if cancel_event.is_set():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if cancel_event.wait(min(remaining, 0.25)):
            return True


def _safe_gif_duration_ms(img, default: float = 100.0) -> float:
    raw = img.info.get('duration')
    if raw is None:
        return default
    try:
        value = float(raw)
        return value if math.isfinite(value) and value > 0 else default
    except (TypeError, ValueError):
        return default


def _chunked(seq, size: int = 500):
    items = list(seq)
    for start in range(0, len(items), size):
        yield items[start:start + size]


class _CombinedCancelEvent:
    """Reflect either an internal generator cancel flag or an external threading.Event."""

    def __init__(self, primary: threading.Event, secondary=None):
        self._primary = primary
        self._secondary = secondary

    def is_set(self) -> bool:
        return self._primary.is_set() or (
            self._secondary is not None and self._secondary.is_set()
        )

    def wait(self, timeout: float = None) -> bool:
        if self.is_set():
            return True
        if self._secondary is None:
            return self._primary.wait(timeout)
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        while True:
            if self.is_set():
                return True
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                step = min(remaining, 0.1)
            else:
                step = 0.1
            if self._primary.wait(step):
                return True


_SMART_ORIGINAL_ASPECT_RATIO = 2.5
_SMART_ORIGINAL_TAG_NAMES = frozenset({
    'text', 'english_text', 'chinese_text', 'japanese_text', 'korean_text',
    'speech_bubble', 'comic', 'manga', '4koma', 'screenshot', 'webpage',
    'web_address', 'document', 'letter', 'poster', 'newspaper', 'book',
    'menu', 'chart', 'diagram', 'table', 'subtitle', 'text_focus',
    'computer_screen', 'computer_monitor', 'screen', 'chat', 'ui',
})


def _resolve_relative_path_for_llm(image_path: str) -> Optional[str]:
    import config
    source_dir = getattr(config, 'SOURCE_DIR', '') or ''
    if not source_dir:
        return None
    try:
        abs_img = os.path.abspath(image_path)
        abs_src = os.path.abspath(source_dir)
        if os.path.commonpath([abs_img, abs_src]) != abs_src:
            return None
        rel = os.path.relpath(abs_img, abs_src)
        if not rel or rel == '.' or rel.startswith('..'):
            return None
        return rel
    except (ValueError, OSError):
        return None


_SMART_TAG_IDS_CACHE: dict[str, tuple[int, ...]] = {}
_SMART_TAG_IDS_LOCK = threading.Lock()
_SMART_RO_LOCAL = threading.local()


def _smart_ro_conn(db_path: str):
    """Per-thread cached read-only sqlite3 connection for sub-millisecond smart-mode tag checks."""
    import sqlite3
    from services import tag_store

    conns = getattr(_SMART_RO_LOCAL, 'conns', None)
    if conns is None:
        conns = {}
        _SMART_RO_LOCAL.conns = conns
    conn = conns.get(db_path)
    if conn is not None:
        return conn
    conn = sqlite3.connect(tag_store.sqlite_readonly_uri(db_path), uri=True, timeout=5.0)
    conns[db_path] = conn
    return conn


def _smart_text_tag_ids_for_store(db_path: str) -> tuple[int, ...]:
    cached = _SMART_TAG_IDS_CACHE.get(db_path)
    if cached is not None:
        return cached
    with _SMART_TAG_IDS_LOCK:
        cached = _SMART_TAG_IDS_CACHE.get(db_path)
        if cached is not None:
            return cached
        try:
            conn = _smart_ro_conn(db_path)
            placeholders = ",".join("?" for _ in _SMART_ORIGINAL_TAG_NAMES)
            rows = conn.execute(
                f"SELECT id FROM tags WHERE lower(replace(name, ' ', '_')) IN ({placeholders})",
                tuple(_SMART_ORIGINAL_TAG_NAMES),
            ).fetchall()
            ids = tuple(int(r[0]) for r in rows)
        except Exception:
            ids = ()
        _SMART_TAG_IDS_CACHE[db_path] = ids
        return ids


def _file_has_text_or_doc_tags(rel_path: str) -> bool:
    """Sub-millisecond indexed lookup checking whether WD/RAM++ tagged this image as text/screenshot/comic."""
    try:
        import config
        from services import tag_store

        files_db = getattr(config, 'DATABASE_PATH', '') or ''
        if not files_db or not os.path.isfile(files_db):
            return False

        norm_win = rel_path.replace('/', '\\')
        norm_posix = rel_path.replace('\\', '/')
        fconn = _smart_ro_conn(files_db)
        row = fconn.execute(
            "SELECT id FROM files WHERE relative_path IN (?, ?, ?) LIMIT 1",
            (rel_path, norm_win, norm_posix),
        ).fetchone()
        if not row:
            return False
        file_id = int(row[0])

        for source in ('wd', 'ram'):
            store_path = tag_store.tag_store_path(source)
            if not store_path or not os.path.isfile(store_path):
                continue
            tag_ids = _smart_text_tag_ids_for_store(store_path)
            if not tag_ids:
                continue
            placeholders = ",".join("?" for _ in tag_ids)
            sconn = _smart_ro_conn(store_path)
            hit = sconn.execute(
                f"SELECT 1 FROM file_tags WHERE file_id = ? AND tag_id IN ({placeholders}) LIMIT 1",
                (file_id, *tag_ids),
            ).fetchone()
            if hit:
                return True
        return False
    except Exception:
        return False


def _encode_pil_image_for_llm(img: Image.Image, max_size: int) -> str:
    if img.mode in ('RGBA', 'LA', 'PA'):
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    elif img.mode != 'RGB':
        img = img.convert('RGB')

    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

    buf = BytesIO()
    img.save(buf, format='JPEG', quality=85)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def _can_use_offline_thumbnail(
    file_path: str,
    file_type: str,
    runtime: Optional[LLMRuntimeConfig] = None,
) -> bool:
    """Allow thumbnail/smart LLM runs to proceed when source HDD is offline if NVMe thumb exists."""
    if file_type in ('video', 'gif'):
        return False
    active_rt = _runtime_or_active(runtime)
    mode = str(getattr(active_rt, 'image_input_mode', 'original') or 'original').strip().lower()
    if mode not in ('thumbnail', 'smart'):
        return False
    rel_path = _resolve_relative_path_for_llm(file_path)
    if not rel_path:
        return False
    try:
        from services.thumb_store import get_thumb_store, make_thumbnail_key
        return bool(get_thumb_store().exists(make_thumbnail_key(rel_path)))
    except Exception:
        return False


def _try_encode_thumbnail_for_llm(
    image_path: str,
    mode: str,
    max_size: int,
) -> Optional[str]:
    """Load thumbnail from NVMe thumb_store when mode is 'thumbnail' or 'smart'."""
    if mode not in ('thumbnail', 'smart'):
        return None
    rel_path = _resolve_relative_path_for_llm(image_path)
    if not rel_path:
        return None
    try:
        try:
            import pillow_avif  # noqa: F401
        except Exception:
            pass
        from services.thumb_store import get_thumb_store, make_thumbnail_key

        thumb_bytes, _mime = get_thumb_store().load(make_thumbnail_key(rel_path))
        if not thumb_bytes:
            return None

        with Image.open(BytesIO(thumb_bytes)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return None
            if mode == 'smart' and os.path.isfile(image_path):
                aspect = max(w, h) / max(1, min(w, h))
                if aspect > _SMART_ORIGINAL_ASPECT_RATIO:
                    return None
                if _file_has_text_or_doc_tags(rel_path):
                    return None
            return _encode_pil_image_for_llm(img, max_size)
    except Exception as e:
        logger.debug("LLM 缩略图快路径回退原图: %s -> %s", image_path, e)
        return None


def _resize_and_encode(
    image_path: str,
    max_size: int = None,
    runtime: Optional[LLMRuntimeConfig] = None,
) -> Tuple[Optional[str], str]:
    active_rt = _runtime_or_active(runtime)
    if max_size is None:
        max_size = active_rt.max_image_size
    image_input_mode = str(getattr(active_rt, 'image_input_mode', 'original') or 'original').strip().lower()
    if image_input_mode in ('thumbnail', 'smart'):
        thumb_b64 = _try_encode_thumbnail_for_llm(image_path, image_input_mode, max_size)
        if thumb_b64:
            return thumb_b64, ''
    try:
        with _scoped_llm_pixel_limit():
            with Image.open(image_path) as img:
                return _encode_pil_image_for_llm(img, max_size), ''
    except (OSError, SyntaxError) as e:
        reason = str(e)
        logger.warning("⚠ 无效图片文件（将标记跳过）: %s -> %s", image_path, reason)
        return None, reason
    except Exception as e:
        logger.error("图片预处理失败: %s -> %s", image_path, e)
        return None, ''


def _prepare_media(
    file_path: str,
    file_type: str,
    runtime: Optional[LLMRuntimeConfig] = None,
) -> Tuple[Optional[str], str, str]:
    try:
        b64, invalid_reason = _resize_and_encode(file_path, runtime=runtime)
        return (b64, 'image', invalid_reason)
    except Exception as e:
        logger.error("媒体准备失败: %s -> %s", file_path, e)
        return None, 'image', ''


# ──────────────────────────────────────────────
# LLM 调用（带重试 + Token 统计）
# ──────────────────────────────────────────────

def _strip_think_block(text: str) -> str:
    cleaned = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL)
    if cleaned.strip() and cleaned.strip() != text.strip():
        return cleaned.strip()
    if '</think>' in text:
        after = text.split('</think>', 1)[1].strip()
        if after:
            return after
    return text.strip()


def _strip_markdown(text: str) -> str:
    text = re.sub(r'\*{1,3}([^*]+?)\*{1,3}', r'\1', text)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[\s]*[-*]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'```[^\n]*\n?', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


_EFFORT_ORDER = ["minimal", "low", "medium", "high", "xhigh", "max"]


def _cached_model_metadata(runtime):
    """读取本地模型缓存中该模型的思考元数据（读不到则返回空 dict）。"""
    try:
        from services.llm_provider_registry import (
            get_cached_provider_models, _model_id_forms,
        )
        cached = get_cached_provider_models(runtime.provider_id, runtime.base_url)
        target_full, target_base = _model_id_forms(runtime.model)
        for model in cached.get("models", []):
            full, base = _model_id_forms(str(model.get("id", "")))
            if full == target_full or base == target_base:
                return model
    except Exception:
        pass
    return {}


def _clamp_effort_to_ladder(configured: str, ladder) -> str:
    """把思考等级收敛到模型自己支持的档位表内。"""
    levels = [str(v) for v in ladder or [] if str(v) not in ("none", "default")]
    if not levels:
        return configured if configured != 'off' else 'low'
    if configured in levels:
        return configured
    def rank(value):
        return _EFFORT_ORDER.index(value) if value in _EFFORT_ORDER else -1
    configured_rank = rank(configured) if configured != 'off' else -1
    if configured_rank >= rank(levels[-1]):
        return levels[-1]
    for level in levels:
        if rank(level) >= configured_rank:
            return level
    return levels[-1]


def _reasoning_fallback_payload(runtime, messages, payload):
    """部分中转（如 sub2api）要求请求必须携带思考参数，否则一律 400。

    按模型特化自动适配：Qwen/预算控制类用 enable_thinking + thinking_budget，
    effort 档位类用 OpenAI reasoning_effort（等级收敛到模型自身梯内，
    关闭/新用户默认值取最低档）。仅当配置为"不传专用参数"时触发。
    """
    if payload.get("reasoning_effort") or payload.get("enable_thinking"):
        return None
    if getattr(runtime, "request_protocol", "chat_completions") != "chat_completions":
        return None
    model_meta = _cached_model_metadata(runtime)
    ladder = [str(v) for v in (model_meta.get("reasoning_efforts") or [])
              if str(v) not in ("none", "default")]
    native_reasoner = bool(ladder) and str(model_meta.get("reasoning_control") or "") == "effort"
    if runtime.thinking_adapter == THINKING_ADAPTER_NONE:
        control = str(model_meta.get("reasoning_control") or "")
        lowered = (runtime.model or "").lower()
        if control in ("budget_tokens", "toggle") or "qwen" in lowered:
            fallback_runtime = replace(
                runtime,
                thinking_adapter=THINKING_ADAPTER_QWEN,
                reasoning_effort='on',
                thinking_budget=max(int(runtime.thinking_budget or 0), 4096),
            )
            logger.info("上游 400：按模型自动附加 enable_thinking + thinking_budget 重试")
            return _request_payload(fallback_runtime, messages)
        effort = _clamp_effort_to_ladder(runtime.reasoning_effort, ladder)
        fallback_runtime = replace(runtime, thinking_adapter=THINKING_ADAPTER_OPENAI, reasoning_effort=effort)
        ladder_note = f"/{'/'.join(map(str, ladder))}" if ladder else ""
        logger.info("上游 400：自动附加 reasoning_effort=%s 重试%s", effort, ladder_note)
        return _request_payload(fallback_runtime, messages)
    if runtime.thinking_adapter == THINKING_ADAPTER_OPENAI and runtime.reasoning_effort == 'off':
        # 原生思考模型（如 grok 系列）没有关闭开关：配置为关闭时改发模型最低档
        if native_reasoner:
            fallback_runtime = replace(runtime, reasoning_effort=ladder[0])
            logger.info("上游 400：原生思考模型不支持关闭，自动改发最低档 reasoning_effort=%s 重试", ladder[0])
            return _request_payload(fallback_runtime, messages)
    return None


def _call_llm_sync(
    media_b64: str,
    media_type: str = 'image',
    prompt: str = None,
    client=None,
    file_hint: str = '',
    runtime: Optional[LLMRuntimeConfig] = None,
    *,
    cancel_event=None,
) -> Tuple[Optional[str], dict]:
    import httpx

    empty_usage = {}
    runtime = _runtime_or_active(runtime)

    if prompt is None:
        prompt = LLM_DESCRIPTION_PROMPT

    media_content = {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{media_b64}"
        }
    }

    # For chat_completions, put the byte-identical prompt in `system` first and the variable image
    # in `user` so KV prefix caches (FastLLM V5 SSD / vLLM APC) hit across all images.
    if runtime.request_protocol == "openai_responses":
        messages = [
            {
                "role": "user",
                "content": [
                    media_content,
                    {"type": "text", "text": prompt},
                ],
            }
        ]
    else:
        messages = [
            {
                "role": "system",
                "content": prompt,
            },
            {
                "role": "user",
                "content": [media_content],
            },
        ]
    payload = _build_request_payload(runtime, messages)

    owns_client = client is None

    for attempt in range(MAX_RETRIES):
        if cancel_event is not None and cancel_event.is_set():
            return None, empty_usage
        try:
            if owns_client:
                client = httpx.Client(
                    timeout=runtime.timeout,
                    follow_redirects=False if runtime.api_key else True,
                )

            resp, payload, runtime = _post_llm(
                client, runtime, messages, file_hint=file_hint, payload=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            content = _strip_markdown(_strip_think_block(_response_content_text(data)))

            token_info = _token_info(data, runtime)

            if token_info['prompt_tokens'] > TOKEN_WARN_THRESHOLD:
                logger.warning(
                    "Token 用量过高 [%s]: prompt=%d, completion=%d, total=%d",
                    file_hint,
                    token_info['prompt_tokens'],
                    token_info['completion_tokens'],
                    token_info['total_tokens'],
                )

            return content, token_info

        except (httpx.ConnectError, httpx.TimeoutException) as e:
            wait = RETRY_BACKOFF_BASE ** attempt
            safe_err = _safe_probe_text(str(e), runtime.api_key)
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "LLM 请求失败 (尝试 %d/%d), %ds 后重试 [%s]: %s",
                    attempt + 1, MAX_RETRIES, wait, file_hint, safe_err
                )
                if _interruptible_sleep(wait, cancel_event):
                    return None, empty_usage
            else:
                logger.error("LLM 请求失败，已用尽 %d 次重试 [%s]: %s", MAX_RETRIES, file_hint, safe_err)
                return None, empty_usage

        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            logger.error("LLM 返回 HTTP %d [%s]: %s", status_code, file_hint, _safe_probe_text(str(e), runtime.api_key))

            if status_code == 429 and attempt < MAX_RETRIES - 1:
                wait = _retry_delay_seconds(e.response, attempt)
                logger.warning(
                    "LLM 请求触发提供商限流，%.2fs 后重试 (%d/%d) [%s]",
                    wait, attempt + 1, MAX_RETRIES, file_hint,
                )
                if _interruptible_sleep(wait, cancel_event):
                    return None, empty_usage
                continue

            if status_code == 400:
                fallback = _reasoning_fallback_payload(runtime, messages, payload)
                if fallback is not None:
                    payload = fallback
                    continue
                try:
                    err_body = _safe_probe_text(str(e.response.json()), runtime.api_key)
                    logger.error("LLM 400 详情（可能 token 超限）[%s]: %s", file_hint, err_body)
                except Exception:
                    pass
                return None, empty_usage

            if status_code >= 500 and attempt < MAX_RETRIES - 1:
                if _interruptible_sleep(RETRY_BACKOFF_BASE ** attempt, cancel_event):
                    return None, empty_usage
                continue
            return None, empty_usage

        except Exception as e:
            logger.error("LLM API 调用异常 [%s]: %s", file_hint, _safe_probe_text(str(e), runtime.api_key))
            return None, empty_usage

        finally:
            if owns_client and client is not None:
                try:
                    client.close()
                except Exception:
                    pass
                client = None

    return None, empty_usage


# ──────────────────────────────────────────────
# 纯文本 LLM 调用（无图片，用于标签提取等）
# ──────────────────────────────────────────────

def _call_llm_text(
    prompt: str,
    runtime: Optional[LLMRuntimeConfig] = None,
    *,
    cancel_event=None,
) -> Optional[str]:
    import httpx
    runtime = _runtime_or_active(runtime)

    text_messages = [{"role": "user", "content": prompt}]

    for attempt in range(MAX_RETRIES):
        if cancel_event is not None and cancel_event.is_set():
            return None
        try:
            with httpx.Client(
                timeout=min(30, runtime.timeout),
                follow_redirects=False if runtime.api_key else True,
            ) as client:
                resp, _payload, _rt = _post_llm(
                    client, runtime, text_messages,
                    max_tokens=512, temperature=0.3, file_hint='纯文本调用',
                )
                resp.raise_for_status()
                data = resp.json()
                return _strip_think_block(_response_content_text(data))
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            if attempt < MAX_RETRIES - 1:
                if _interruptible_sleep(RETRY_BACKOFF_BASE ** attempt, cancel_event):
                    return None
            else:
                logger.error("纯文本 LLM 调用失败: %s", _safe_probe_text(str(e), runtime.api_key))
                return None
        except Exception as e:
            logger.error("纯文本 LLM 调用异常: %s", _safe_probe_text(str(e), runtime.api_key))
            return None

    return None


def _visual_probe_image(shape: str, color: str) -> str:
    """Build a synthetic JPEG whose answer is not present in the prompt."""
    palette = {
        "red": (220, 35, 35),
        "green": (25, 170, 70),
        "blue": (30, 90, 225),
        "yellow": (245, 195, 20),
    }
    with Image.new("RGB", (256, 160), (248, 248, 248)) as image:
        draw = ImageDraw.Draw(image)
        fill = palette[color]
        if shape == "circle":
            draw.ellipse((58, 12, 198, 152), fill=fill, outline=(20, 20, 20), width=5)
        elif shape == "triangle":
            draw.polygon(((128, 10), (24, 150), (232, 150)), fill=fill, outline=(20, 20, 20))
        else:
            draw.rectangle((48, 16, 208, 150), fill=fill, outline=(20, 20, 20), width=5)
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _response_content_text(data: dict) -> str:
    if isinstance(data, dict) and "choices" not in data and isinstance(data.get("output"), list):
        # OpenAI Responses 协议：output[] → message.content[] → output_text
        texts = []
        for item in data["output"]:
            for part in (item.get("content") or []):
                if isinstance(part, dict) and part.get("type") == "output_text":
                    texts.append(str(part.get("text") or "").strip())
        return "\n".join(t for t in texts if t).strip()
    content = data["choices"][0]["message"].get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return " ".join(
            str(item.get("text") or "").strip()
            for item in content
            if isinstance(item, dict) and item.get("text")
        ).strip()
    return str(content or "").strip()


def _safe_probe_text(value, api_key: str, limit: int = 500) -> str:
    text = str(value)
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    return text[:limit]


def _safe_remote_error(response, api_key: str) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict):
                value = error.get("message") or error.get("detail") or error
            else:
                value = data.get("detail") or data.get("message") or error or data
        else:
            value = data
        text = str(value)
    except Exception:
        text = str(getattr(response, "text", "") or "")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    return re.sub(r"\s+", " ", text).strip()[:500]


def _visual_probe_request(
    runtime: LLMRuntimeConfig,
    content: list[dict],
    expected_terms: tuple[tuple[str, ...], ...],
    mode: str,
    client,
    single_request: bool = False,
) -> dict:
    import httpx

    started = time.perf_counter()
    probe_messages = [{"role": "user", "content": content}]
    response = None
    try:
        if single_request:
            # Use the configured protocol, not the process-local learned alias.
            # No fallback, redirects, retries, or additional provider requests.
            probe_runtime = runtime
            probe_payload = (
                _responses_payload(runtime, probe_messages, max_tokens=512)
                if runtime.request_protocol == "openai_responses"
                else _request_payload(runtime, probe_messages, max_tokens=512, temperature=0)
            )
            response = client.post(
                runtime.endpoint, json=probe_payload, headers=_llm_headers(runtime),
                follow_redirects=False,
            )
        else:
            response, probe_payload, probe_runtime = _post_llm(
                client, runtime, probe_messages,
                max_tokens=512, temperature=0, file_hint='多模态探针',
            )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # 部分中转（sub2api）要求请求必须携带思考参数，探针强制关思考会被 400——
            # 与生成路径同口径自动附加思考参数重试（I-0531~I-0535 同机制）
            if single_request or exc.response.status_code != 400:
                raise
            fallback = _reasoning_fallback_payload(probe_runtime, probe_messages, probe_payload)
            if fallback is None:
                raise
            logger.warning("多模态探针 400：自动附加思考参数重试 [%s]", mode)
            response = client.post(
                _endpoint_for(probe_runtime), json=fallback, headers=_llm_headers(probe_runtime),
            )
            response.raise_for_status()
        data = response.json()
        # 双协议兼容：chat 用 choices，Responses 用 output
        if not isinstance(data, dict):
            return {
                "ok": False,
                "category": "invalid_response",
                "mode": mode,
                "http_status": response.status_code,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "message": _safe_remote_error(response, runtime.api_key) or "provider returned no choices",
            }
        has_choices = isinstance(data.get("choices"), list) and bool(data["choices"])
        has_output = isinstance(data.get("output"), list)
        if not (has_choices or has_output):
            return {
                "ok": False,
                "category": "invalid_response",
                "mode": mode,
                "http_status": response.status_code,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "message": _safe_remote_error(response, runtime.api_key) or "provider returned no choices",
            }
        raw = _response_content_text(data)
        text = _strip_markdown(_strip_think_block(raw))
        folded = text.casefold()
        visually_correct = bool(text) and all(
            any(term.casefold() in folded for term in alternatives)
            for alternatives in expected_terms
        )
        return {
            "ok": visually_correct,
            "category": "success" if visually_correct else "visual_mismatch",
            "mode": mode,
            "http_status": response.status_code,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "response_preview": _safe_probe_text(text, runtime.api_key, 200),
            "usage": _token_info(data, runtime),
        }
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        category = (
            "authentication" if status in (401, 403)
            else "rate_limit" if status == 429
            else "not_found" if status == 404
            else "invalid_request" if status == 400
            else "provider_error" if status >= 500
            else "http_error"
        )
        return {
            "ok": False,
            "category": category,
            "mode": mode,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "http_status": status,
            "message": _safe_remote_error(exc.response, runtime.api_key),
        }
    except httpx.TimeoutException as exc:
        return {
            "ok": False, "category": "timeout", "mode": mode,
            "http_status": getattr(response, "status_code", None),
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "message": _safe_probe_text(exc, runtime.api_key),
        }
    except httpx.ConnectError as exc:
        return {
            "ok": False, "category": "connection", "mode": mode,
            "http_status": getattr(response, "status_code", None),
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "message": _safe_probe_text(exc, runtime.api_key),
        }
    except Exception as exc:
        return {
            "ok": False, "category": "invalid_response", "mode": mode,
            "http_status": getattr(response, "status_code", None),
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "message": _safe_probe_text(exc, runtime.api_key),
        }


def test_llm_multimodal_capability(
    runtime: LLMRuntimeConfig,
    client=None,
    single_request: bool = False,
) -> dict:
    """Probe a synthetic image; optionally allow exactly one provider POST.

    single_request keeps configured protocol/reasoning, disables redirects and
    all fallbacks, and never reads/uploads a user media file or persists data.
    """
    import httpx

    # Keep the diagnostic inexpensive. The default suppresses reasoning; an
    # explicit single request preserves the configured reasoning/protocol rather
    # than probing compatibility with extra requests. Both keep the probe budget.
    probe_protocol = runtime.request_protocol if single_request else _effective_protocol(runtime)
    if single_request:
        probe_effort = runtime.reasoning_effort
    elif probe_protocol == "openai_responses":
        # Responses 网关不传 reasoning 时按提供商默认档思考，默认推理模型会把
        # 小预算全部烧掉（muse-spark 实测 32 Token 全为推理、正文为空）→ 显式压最低通用档。
        probe_effort = "low"
    else:
        probe_effort = "off"
    probe_runtime = replace(runtime, reasoning_effort=probe_effort)
    probe_budget = 512
    owns_client = client is None
    if owns_client:
        client = httpx.Client(
            timeout=min(60, max(5, runtime.timeout)),
            follow_redirects=False if (single_request or runtime.api_key) else True,
        )
    try:
        image_test = _visual_probe_request(
            probe_runtime,
            [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{_visual_probe_image('triangle', 'yellow')}"
                    },
                },
                {
                    "type": "text",
                    "text": "请观察图片，回答其中图形的颜色和形状。只写答案。",
                },
            ],
            (("yellow", "黄"), ("triangle", "三角")),
            "single_image",
            client,
            single_request=single_request,
        )
        return {
            "ok": bool(image_test["ok"]),
            "provider_id": runtime.provider_id,
            "model": runtime.model,
            "endpoint": _safe_probe_text(runtime.endpoint, runtime.api_key),
            "auth_used": bool(runtime.api_key),
            "probe": "image_text_to_text",
            "single_request": single_request,
            "http_status": image_test.get("http_status"),
            "reasoning_forced_off": not single_request and probe_effort == "off",
            "reasoning_effort_used": probe_effort,
            "max_tokens": probe_budget,
            "test": image_test,
        }
    finally:
        if owns_client and client is not None:
            client.close()


# ──────────────────────────────────────────────
# 视频/GIF 自适应帧采样分析
# ──────────────────────────────────────────────

MAX_VISUAL_TOKENS = 250000
MIN_FRAMES_PER_SEG = 30
MAX_SEGMENTS = 10
OVERLAP_FRAMES = 5
_TOKEN_CACHE_MAX = 256

_token_cache: OrderedDict = OrderedDict()
_token_cache_lock = threading.Lock()


def _probe_tokens_per_frame(
    frame_b64: str,
    client=None,
    runtime: Optional[LLMRuntimeConfig] = None,
) -> int:
    import httpx
    runtime = _runtime_or_active(runtime)
    owns_client = client is None
    cli = client
    try:
        if owns_client:
            cli = httpx.Client(
                timeout=runtime.timeout,
                follow_redirects=False if runtime.api_key else True,
            )
        resp, _payload, _rt = _post_llm(
            cli, runtime,
            [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}},
                {"type": "text", "text": "ok"}
            ]}],
            max_tokens=1, temperature=0, file_hint='Token 探测',
        )
        resp.raise_for_status()
        usage = resp.json().get('usage', {})
        prompt_tokens = usage.get('prompt_tokens', 0) or usage.get('input_tokens', 0)
        visual_tokens = max(prompt_tokens - 10, 1)
        logger.info("Token 探测: prompt_tokens=%d, visual_tokens≈%d", prompt_tokens, visual_tokens)
        return visual_tokens
    except Exception as e:
        logger.warning("Token 探测失败，使用估算值: %s", _safe_probe_text(str(e), runtime.api_key))
        return 520
    finally:
        if owns_client and cli is not None:
            try:
                cli.close()
            except Exception:
                pass


def _get_adaptive_params(duration_seconds: float, tokens_per_frame: int) -> dict:
    max_frames_per_seg = MAX_VISUAL_TOKENS // max(tokens_per_frame, 1)
    resolution = 0

    if max_frames_per_seg < MIN_FRAMES_PER_SEG:
        target_tpf = MAX_VISUAL_TOKENS // MIN_FRAMES_PER_SEG
        scale = math.sqrt(target_tpf / tokens_per_frame)
        resolution = scale
        tokens_per_frame = target_tpf
        max_frames_per_seg = MIN_FRAMES_PER_SEG

    if duration_seconds <= 5:
        fps = 4
    elif duration_seconds <= 60:
        fps = 2
    elif duration_seconds <= 600:
        fps = 1
    elif duration_seconds <= 3600:
        fps = 0.5
    else:
        fps = 0.2

    total_frames = max(1, int(duration_seconds * fps))

    if total_frames <= max_frames_per_seg:
        segments = 1
        need_segmented = False
    else:
        segments = math.ceil(total_frames / max_frames_per_seg)
        while segments > MAX_SEGMENTS and fps > 0.1:
            fps = fps * 0.5
            total_frames = max(1, int(duration_seconds * fps))
            segments = math.ceil(total_frames / max_frames_per_seg)
        need_segmented = segments > 1

    frames_per_seg = math.ceil(total_frames / segments)

    return {
        "fps": fps,
        "resolution": resolution,
        "total_frames": total_frames,
        "tokens_per_frame": tokens_per_frame,
        "max_frames_per_seg": max_frames_per_seg,
        "need_segmented": need_segmented,
        "segments": segments,
        "segment_frames": frames_per_seg,
    }


def _get_video_duration(file_path: str, file_type: str) -> float:
    if file_type == 'gif':
        try:
            with Image.open(file_path) as img:
                n_frames = getattr(img, 'n_frames', 1)
                duration_ms = _safe_gif_duration_ms(img, default=100.0)
                return n_frames * duration_ms / 1000.0
        except Exception:
            return 1.0
    else:
        cap = None
        try:
            import cv2
            cap = cv2.VideoCapture(file_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            return count / fps if fps > 0 else 1.0
        except Exception:
            return 1.0
        finally:
            if cap is not None:
                cap.release()


def _extract_frames(video_path: str, fps: float, resolution: int,
                    start_sec: float = 0, max_frames: int = 96,
                    runtime: Optional[LLMRuntimeConfig] = None) -> List[dict]:
    import cv2

    cap = cv2.VideoCapture(video_path)
    try:
        orig_fps = cap.get(cv2.CAP_PROP_FPS)

        if orig_fps <= 0:
            return []

        max_res = resolution if resolution > 0 else _runtime_or_active(runtime).max_image_size

        interval = max(1, int(orig_fps / fps))
        start_frame = int(start_sec * orig_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        frame_idx = start_frame
        while cap.isOpened() and len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if (frame_idx - start_frame) % interval == 0:
                h, w = frame.shape[:2]
                if max(h, w) > max_res:
                    scale = max_res / max(h, w)
                    new_w, new_h = int(w * scale), int(h * scale)
                    frame = cv2.resize(frame, (new_w, new_h))
                _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frames.append({
                    "timestamp": frame_idx / orig_fps,
                    "b64": base64.b64encode(buf).decode('utf-8'),
                })
            frame_idx += 1

        return frames
    finally:
        cap.release()


def _extract_gif_frames(gif_path: str, fps: float, resolution: int,
                        max_frames: int = 96,
                        runtime: Optional[LLMRuntimeConfig] = None) -> List[dict]:
    with Image.open(gif_path) as img:
        n_frames = getattr(img, 'n_frames', 1)
        duration_ms = _safe_gif_duration_ms(img, default=100.0)
        step = max(1, n_frames // max(1, max_frames))

        max_res = resolution if resolution > 0 else _runtime_or_active(runtime).max_image_size

        frames = []
        for i in range(0, n_frames, step):
            if len(frames) >= max_frames:
                break
            img.seek(i)
            with img.convert('RGB') as orig:
                ow, oh = orig.size
                if max(ow, oh) > max_res:
                    scale = max_res / max(ow, oh)
                    new_w, new_h = max(1, int(ow * scale)), max(1, int(oh * scale))
                    resized = orig.resize((new_w, new_h), Image.LANCZOS)
                else:
                    resized = orig
                try:
                    buf = BytesIO()
                    resized.save(buf, format='JPEG', quality=85)
                finally:
                    if resized is not orig:
                        resized.close()
                frames.append({
                    "timestamp": i * duration_ms / 1000.0,
                    "b64": base64.b64encode(buf.getvalue()).decode('utf-8'),
                })

        return frames


def _call_llm_multi_image(
    frames: List[dict],
    prompt: str,
    client=None,
    max_tokens: int = None,
    file_hint: str = '',
    runtime: Optional[LLMRuntimeConfig] = None,
    *,
    cancel_event=None,
) -> Tuple[Optional[str], dict]:
    import httpx

    empty_usage = {}
    runtime = _runtime_or_active(runtime)
    if max_tokens is None:
        max_tokens = runtime.max_tokens

    time_info = " | ".join([f"{f['timestamp']:.1f}s" for f in frames])
    content_list = [
        {"type": "text", "text": f"{prompt}\n\n以下是视频截图（共{len(frames)}帧，时间戳: {time_info}）："}
    ]
    for f in frames:
        content_list.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{f['b64']}"}
        })

    messages = [{"role": "user", "content": content_list}]
    payload = _build_request_payload(
        runtime,
        messages,
        max_tokens=max_tokens,
    )

    owns_client = client is None
    payload_size_mb = sum(len(f['b64']) for f in frames) / 1024 / 1024
    logger.info("视频LLM请求: %d帧, 载荷≈%.1fMB, 超时=%ds [%s]",
                len(frames), payload_size_mb, runtime.video_timeout, file_hint)
    video_client = client
    for attempt in range(MAX_RETRIES):
        if cancel_event is not None and cancel_event.is_set():
            return None, empty_usage
        try:
            if owns_client:
                video_client = httpx.Client(
                    timeout=runtime.video_timeout,
                    follow_redirects=False if runtime.api_key else True,
                )
            resp, payload, runtime = _post_llm(
                video_client, runtime, messages,
                max_tokens=max_tokens, file_hint=file_hint, payload=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            text = _strip_markdown(_strip_think_block(_response_content_text(data)))
            token_info = _token_info(data, runtime)
            return text, token_info
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            safe_err = _safe_probe_text(str(e), runtime.api_key)
            if attempt < MAX_RETRIES - 1:
                logger.warning("多帧LLM请求失败 (尝试 %d/%d) [%s] (%d帧, 超时%ds): %s",
                               attempt + 1, MAX_RETRIES, file_hint, len(frames), runtime.video_timeout, safe_err)
                if _interruptible_sleep(RETRY_BACKOFF_BASE ** attempt, cancel_event):
                    return None, empty_usage
            else:
                logger.error("多帧LLM请求失败，已用尽重试 [%s] (%d帧, 超时%ds): %s",
                             file_hint, len(frames), runtime.video_timeout, safe_err)
                return None, empty_usage
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            logger.error("多帧LLM返回 HTTP %d [%s]: %s", status_code, file_hint, _safe_probe_text(str(e), runtime.api_key))
            if status_code == 429 and attempt < MAX_RETRIES - 1:
                wait = _retry_delay_seconds(e.response, attempt)
                logger.warning("多帧LLM触发限流，%.2fs 后重试 (%d/%d) [%s]", wait, attempt + 1, MAX_RETRIES, file_hint)
                if _interruptible_sleep(wait, cancel_event):
                    return None, empty_usage
                continue
            if status_code == 400:
                fallback = _reasoning_fallback_payload(runtime, messages, payload)
                if fallback is not None:
                    payload = fallback
                    continue
            if status_code >= 500 and attempt < MAX_RETRIES - 1:
                if _interruptible_sleep(RETRY_BACKOFF_BASE ** attempt, cancel_event):
                    return None, empty_usage
                continue
            return None, empty_usage
        except Exception as e:
            logger.error("多帧LLM异常 [%s]: %s", file_hint, _safe_probe_text(str(e), runtime.api_key))
            return None, empty_usage
        finally:
            if owns_client and video_client is not None:
                try:
                    video_client.close()
                except Exception:
                    pass
                video_client = None
    return None, empty_usage


def _generate_video_description(
    file_path: str, file_type: str,
    prompt: str = None, client=None,
    runtime: Optional[LLMRuntimeConfig] = None,
    *,
    cancel_event=None,
) -> Tuple[Optional[str], dict]:
    import cv2
    runtime = _runtime_or_active(runtime)

    if prompt is None:
        prompt = VIDEO_DESCRIPTION_PROMPT

    if file_type == 'gif':
        try:
            with Image.open(file_path) as img:
                if getattr(img, 'n_frames', 1) <= 1:
                    return None, {}
                vid_w, vid_h = img.size
        except Exception:
            return None, {}
    else:
        cap = cv2.VideoCapture(file_path)
        try:
            vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()

    duration = _get_video_duration(file_path, file_type)

    cache_key = (runtime.provider_id, runtime.model, runtime.max_image_size, vid_w, vid_h)
    with _token_cache_lock:
        tokens_per_frame = _token_cache.get(cache_key)
        if tokens_per_frame is not None:
            _token_cache.move_to_end(cache_key)
    if tokens_per_frame is None:
        if file_type == 'gif':
            probe_frames = _extract_gif_frames(
                file_path, fps=1, resolution=0, max_frames=1, runtime=runtime
            )
        else:
            probe_frames = _extract_frames(
                file_path, fps=1, resolution=0, max_frames=1, runtime=runtime
            )
        if not probe_frames:
            logger.warning("探测帧提取失败: %s", file_path)
            return None, {}
        tpf = _probe_tokens_per_frame(probe_frames[0]['b64'], client, runtime=runtime)
        with _token_cache_lock:
            _token_cache[cache_key] = tpf
            _token_cache.move_to_end(cache_key)
            while len(_token_cache) > _TOKEN_CACHE_MAX:
                _token_cache.popitem(last=False)
        tokens_per_frame = tpf
        logger.info("缓存 token/帧: (%d×%d) = %d", vid_w, vid_h, tpf)

    params = _get_adaptive_params(duration, tokens_per_frame)

    resolution = 0
    if params['resolution'] > 0 and params['resolution'] < 1:
        scale = params['resolution']
        resolution = int(max(vid_w, vid_h) * scale)
        logger.info("高分辨率视频需缩放: %dx%d → 长边%dpx (scale=%.2f)",
                     vid_w, vid_h, resolution, scale)

    logger.info(
        "视频分析: %s | %dx%d | 时长=%.1fs | %d帧@%.1ffps | "
        "token/帧=%d | 每段≤%d帧 | 分段=%d | 缩放=%s",
        os.path.basename(file_path), vid_w, vid_h, duration,
        params['total_frames'], params['fps'],
        params['tokens_per_frame'], params['max_frames_per_seg'],
        params['segments'], f"{resolution}px" if resolution > 0 else "原分辨率"
    )

    if file_type == 'gif':
        all_frames = _extract_gif_frames(
            file_path, params['fps'], resolution,
            max_frames=params['total_frames'], runtime=runtime)
    else:
        all_frames = _extract_frames(
            file_path, params['fps'], resolution,
            max_frames=params['total_frames'], runtime=runtime)

    if not all_frames:
        logger.warning("视频抽帧失败: %s", file_path)
        return None, {}

    logger.info("实际抽到 %d 帧", len(all_frames))

    if not params['need_segmented']:
        return _call_llm_multi_image(
            all_frames, prompt, client=client, file_hint=os.path.basename(file_path),
            runtime=runtime, cancel_event=cancel_event,
        )

    seg_size = params['segment_frames']
    all_summaries = []
    total_tokens = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}

    for seg_idx in range(params['segments']):
        if cancel_event is not None and cancel_event.is_set():
            return None, total_tokens
        start = seg_idx * seg_size
        end = min(start + seg_size, len(all_frames))
        overlap_start = max(0, start - OVERLAP_FRAMES) if seg_idx > 0 else start
        seg_frames = all_frames[overlap_start:end]

        if not seg_frames:
            continue

        time_range = f"{seg_frames[0]['timestamp']:.1f}s ~ {seg_frames[-1]['timestamp']:.1f}s"
        prev = all_summaries[-1][:200] if all_summaries else "（视频开头）"
        seg_prompt = (
            f"你正在分析一个 {duration:.0f} 秒长视频的第 {seg_idx+1}/{params['segments']} 段。\n"
            f"前一段摘要: {prev}\n\n"
            f"当前片段: {time_range}（{len(seg_frames)}帧）\n"
            f"请尽可能详细地描述这个片段中的所有内容。\n{prompt}"
        )

        text, tok = _call_llm_multi_image(
            seg_frames, seg_prompt, client=client, max_tokens=runtime.max_tokens,
            file_hint=os.path.basename(file_path), runtime=runtime,
            cancel_event=cancel_event,
        )
        if text:
            all_summaries.append(text)
        for k in total_tokens:
            total_tokens[k] += tok.get(k, 0)
        logger.info("  段 %d/%d (%s, %d帧): %s",
                     seg_idx + 1, params['segments'], time_range, len(seg_frames),
                     "完成" if text else "失败")

    if not all_summaries:
        return None, total_tokens
    if len(all_summaries) == 1:
        return all_summaries[0], total_tokens

    import httpx
    final_prompt = (
        f"以下是一个 {duration:.0f} 秒视频的 {len(all_summaries)} 段详细分析。"
        f"请综合所有片段，按时间顺序给出完整详尽的视频描述。"
        f"要求：尽可能保留所有细节，包括场景、人物、动作、对话、文字、情感氛围等。"
        f"直接输出纯文本，禁止Markdown格式，不要编造。\n\n" +
        "\n\n".join([f"【片段 {i+1}】{s}" for i, s in enumerate(all_summaries)])
    )
    owns_client = client is None
    cli = client
    try:
        if owns_client:
            cli = httpx.Client(
                timeout=runtime.timeout,
                follow_redirects=False if runtime.api_key else True,
            )
        summary_messages = [{"role": "user", "content": final_prompt}]
        resp, summary_payload, runtime = _post_llm(
            cli, runtime, summary_messages, file_hint='视频汇总',
        )
        if resp.status_code == 400:
            fallback = _reasoning_fallback_payload(runtime, summary_messages, summary_payload)
            if fallback is not None:
                summary_payload = fallback
                resp = cli.post(
                    _endpoint_for(runtime),
                    json=summary_payload,
                    headers=_llm_headers(runtime),
                )
        resp.raise_for_status()
        data = resp.json()
        summary = _strip_markdown(_strip_think_block(_response_content_text(data)))
        for k in total_tokens:
            total_tokens[k] += _token_info(data, runtime).get(k, 0)
        return summary, total_tokens
    except Exception as e:
        logger.error("视频汇总失败: %s", _safe_probe_text(str(e), runtime.api_key))
        return "\n\n".join(all_summaries), total_tokens
    finally:
        if owns_client and cli is not None:
            try:
                cli.close()
            except Exception:
                pass


def generate_single_description(
    file_path: str,
    file_type: str = 'image',
    prompt: str = None,
    client=None,
    runtime: Optional[LLMRuntimeConfig] = None,
    *,
    cancel_event=None,
) -> Tuple[Optional[str], dict]:
    """Generate content and usage only, without ORM or sidecar persistence.

    Independent inputs may run in a bounded worker pool with one immutable
    runtime snapshot. Call persist_description on the session-owning thread.
    """
    empty_usage = {}
    runtime = _runtime_or_active(runtime)

    if not file_path or (
        not os.path.isfile(file_path)
        and not _can_use_offline_thumbnail(file_path, file_type, runtime)
    ):
        logger.warning("文件不存在或路径为空: %s", file_path)
        return None, empty_usage

    if prompt is None:
        # Profile 级提示词覆盖；为空时回退到 config 内置提示词
        if file_type in ('video', 'gif'):
            prompt = runtime.video_description_prompt or VIDEO_DESCRIPTION_PROMPT
        else:
            prompt = runtime.description_prompt or LLM_DESCRIPTION_PROMPT

    if file_type in ('video', 'gif'):
        result, tok = _generate_video_description(
            file_path, file_type, prompt, client, runtime=runtime,
            cancel_event=cancel_event,
        )
        if result is not None:
            stripped = result.strip()
            if _is_repetitive(stripped):
                logger.warning("视频描述重复: %s", file_path)
                return None, tok
            return result, tok
        if file_type == 'video':
            return None, tok

    media_b64, media_type, invalid_reason = _prepare_media(file_path, file_type, runtime=runtime)
    if not media_b64:
        if invalid_reason:
            marker = f"{INVALID_FILE_PREFIX}{invalid_reason}]"
            return marker, empty_usage
        return None, empty_usage

    last_token_info = empty_usage

    for attempt in range(CONTENT_MAX_RETRIES):
        if cancel_event is not None and cancel_event.is_set():
            return None, last_token_info
        content, token_info = _call_llm_sync(
            media_b64, media_type, prompt, client=client,
            file_hint=os.path.basename(file_path), runtime=runtime,
            cancel_event=cancel_event,
        )
        last_token_info = token_info

        if content is None:
            return None, last_token_info

        stripped = content.strip()

        if _is_repetitive(stripped):
            logger.warning(
                "[质量重试 %d/%d] 检测到重复循环 (len=%d, unique=%d): %s\n  预览: %s",
                attempt + 1, CONTENT_MAX_RETRIES,
                len(stripped), len(set(stripped)), file_path,
                stripped[:150].replace('\n', '↵')
            )
            if _interruptible_sleep(1.0, cancel_event):
                return None, last_token_info
            continue

        return content, last_token_info

    logger.error(
        "内容质量检测失败，已用尽 %d 次重试: %s", CONTENT_MAX_RETRIES, file_path
    )
    return None, last_token_info


# ──────────────────────────────────────────────
# 描述持久化（原子写入）
# ──────────────────────────────────────────────

def save_description_to_file(source_filename: str, content: str,
                             relative_path: str = '') -> str:
    # The descriptions database is the canonical store.  A sidecar directory
    # is optional for profiles such as the isolated test library; an empty
    # configuration must not become os.makedirs('') or write into SOURCE_DIR.
    if not str(DESCRIPTION_DIR or '').strip():
        return ''

    if relative_path:
        rel_dir = os.path.normpath(os.path.dirname(relative_path))
        if rel_dir == '.':
            rel_dir = ''
    else:
        rel_dir = ''

    desc_dir = os.path.join(DESCRIPTION_DIR, rel_dir) if rel_dir else DESCRIPTION_DIR
    os.makedirs(desc_dir, exist_ok=True)

    safe_name = _sanitize_filename(source_filename)
    ts = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    desc_name = f"{safe_name}_{ts}.txt"
    desc_path = os.path.join(desc_dir, desc_name)
    tmp_path = f"{desc_path}.{os.getpid()}.{threading.get_ident()}.tmp"

    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp_path, desc_path)
        logger.info("描述文件已保存: %s", desc_path)
        return desc_path

    except Exception as e:
        logger.error("描述文件写入失败: %s -> %s", desc_path, e)
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def update_db_description(desc_session, file_id: int, content: str, desc_path: str,
                          model_name: str = '', token_info: dict = None,
                          runtime: Optional[LLMRuntimeConfig] = None):
    """更新 descriptions.db 中的描述（不 commit，由调用方统一提交）"""
    from models.database import FileDescription

    desc = desc_session.query(FileDescription).filter_by(file_id=file_id).first()
    if not desc:
        desc = FileDescription(file_id=file_id)
        desc_session.add(desc)
    desc.content = content
    desc.source_file = desc_path or ''
    desc.source_filename = os.path.basename(desc_path) if desc_path else ''
    desc.model = (
        model_name
        or (token_info or {}).get('model', '')
        or (runtime.display_model if runtime is not None else '')
        or LLM_MODEL_NAME
    )
    desc.tokens = (token_info or {}).get('total_tokens', 0)


def persist_description(
    desc_session,
    file_id: int,
    source_filename: str,
    relative_path: str,
    content: str,
    token_info: Optional[dict] = None,
    runtime: Optional[LLMRuntimeConfig] = None,
    commit: bool = False,
) -> str:
    """Persist DB + sidecar content on the thread that owns desc_session.

    Parallel callers should generate_single_description in workers, then call
    this function from one coordinator which also commits/rolls back/closes.
    """
    runtime = _runtime_or_active(runtime)
    is_invalid = isinstance(content, str) and content.startswith(INVALID_FILE_PREFIX)
    desc_path = '' if is_invalid else save_description_to_file(
        source_filename, content, relative_path=relative_path
    )
    update_db_description(
        desc_session,
        file_id,
        content,
        desc_path,
        token_info=token_info,
        runtime=runtime,
    )
    if commit:
        desc_session.commit()
    return desc_path


def generate_and_store_description(
    file_id: int,
    source_filename: str,
    absolute_path: str,
    file_type: str,
    relative_path: str,
    runtime: Optional[LLMRuntimeConfig] = None,
    client=None,
) -> Tuple[Optional[str], dict, str]:
    """The one-shot entry used by viewer and internal explicit task paths."""
    runtime = _runtime_or_active(runtime)
    content, token_info = generate_single_description(
        absolute_path, file_type, client=client, runtime=runtime
    )
    if content is None:
        return None, token_info, ''
    from models.database import get_desc_session
    session = get_desc_session()
    try:
        desc_path = persist_description(
            session,
            file_id,
            source_filename,
            relative_path,
            content,
            token_info=token_info,
            runtime=runtime,
            commit=True,
        )
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
    return content, token_info, desc_path


# ──────────────────────────────────────────────
# 批量生成（断点续传 + 异常隔离 + Token 统计）
# ──────────────────────────────────────────────

class BatchDescriptionGenerator:

    @staticmethod
    def _stats_file() -> str:
        import config
        return os.path.join(config.DATABASE_DIR, 'batch_description_stats.json')

    def __init__(self):
        self.running = False
        self.cancelled = False
        self._cancel_event = None
        self._internal_stop_event = threading.Event()
        self.total = 0
        self.done = 0
        self.success = 0
        self.failed = 0
        self.skipped = 0
        self.current_file = ''
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0
        self.high_token_files = []
        self.total_files = 0
        self.already_done = 0
        self.provider_snapshot = {}
        self._selected_scope = False
        self.status_text = '尚未开始'
        self._lock = threading.Lock()
        # 运行中并入（I-0537）：共享待处理队列，仅图片阶段接受追加
        self._phase = 'idle'          # idle / images / videos / finalizing
        self._image_pending = deque()
        self._video_pending = deque()
        self._pending_ids = set()
        self._processed_ids = set()
        self._image_workers_alive = 0
        self._overwrite = False
        # 实时在途请求（I-0538）：worker 领取后+1、处理完-1；面板显示 X/并发
        self._inflight_files = 0
        self._concurrency = 0
        self._load_stats()

    def _save_stats(self):
        import json
        try:
            stats_file = self._stats_file()
            os.makedirs(os.path.dirname(stats_file), exist_ok=True)
            data = {
                'success': self.success, 'failed': self.failed,
                'skipped': self.skipped, 'total_tokens': self.total_tokens,
                'total_prompt_tokens': self.total_prompt_tokens,
                'total_completion_tokens': self.total_completion_tokens,
                'timestamp': datetime.now().isoformat(),
                'status_text': self.status_text,
            }
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.debug("保存批量统计失败: %s", e)

    def _load_stats(self):
        import json
        try:
            stats_file = self._stats_file()
            if os.path.exists(stats_file):
                with open(stats_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                ts = data.get('timestamp', '')[:19].replace('T', ' ')
                self.status_text = data.get('status_text', f'上次运行: {ts}')
                logger.info("已加载上次批量统计: 成功%d 失败%d 总token%d",
                           data.get('success', 0), data.get('failed', 0), data.get('total_tokens', 0))
        except Exception as e:
            logger.warning("加载批量统计失败: %s", e)

    def _get_db_counts(self):
        """从数据库查询实时文件/描述统计"""
        try:
            from sqlalchemy import func
            from models.database import get_session, File
            from models.database import get_desc_session, FileDescription

            session = get_session()
            try:
                total = session.query(File.id).count()
            finally:
                session.close()

            desc_session = get_desc_session()
            try:
                done = desc_session.query(FileDescription.id).filter(
                    FileDescription.content != '',
                    FileDescription.content.isnot(None)
                ).count()
                total_tok = desc_session.query(
                    func.coalesce(func.sum(FileDescription.tokens), 0)
                ).scalar()
            finally:
                desc_session.close()

            return total, done, total_tok or 0
        except Exception as e:
            logger.error("_get_db_counts 查询失败: %s", e, exc_info=True)
            return 0, 0, 0

    @property
    def progress(self) -> dict:
        with self._lock:
            tf, ad, db_tok = self._get_db_counts()
            if not self._selected_scope:
                self.total_files = tf
                self.already_done = ad

            return {
                'running': self.running,
                'cancelled': self.cancelled and not self.running,
                'cancel_requested': self.running and self._stop_requested(),
                'total': self.total,
                'done': self.done,
                'success': self.success,
                'failed': self.failed,
                'skipped': self.skipped,
                'current_file': self.current_file,
                'percent': round(self.done / self.total * 100, 1) if self.total > 0 else 0,
                'total_prompt_tokens': self.total_prompt_tokens,
                'total_completion_tokens': self.total_completion_tokens,
                'total_tokens': self.total_tokens,
                'db_total_tokens': db_tok,
                'high_token_files': list(self.high_token_files),
                'total_files': self.total_files,
                'already_done': self.already_done,
                'scope': 'selected' if self._selected_scope else 'all',
                'provider': dict(self.provider_snapshot),
                'inflight': self._inflight_files,
                'concurrency': self._concurrency,
                'status_text': self.status_text,
            }

    def cancel(self):
        with self._lock:
            self.cancelled = True
            self._internal_stop_event.set()
            self.status_text = '正在取消...'
        self._save_stats()

    def _stop_requested(self):
        return self.cancelled or (self._cancel_event is not None and self._cancel_event.is_set())

    def _prepare_start(self, file_ids: Optional[List[int]] = None, overwrite: bool = False,
                       *, cancel_event=None):
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.cancelled = False
            self._internal_stop_event.clear()
            self._cancel_event = cancel_event
            self.total = self.done = self.success = self.failed = self.skipped = 0
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0
            self.total_tokens = 0
            self.high_token_files = []
            self.total_files = 0
            self.already_done = 0
            self.provider_snapshot = {}
            self._selected_scope = file_ids is not None
            self.status_text = '启动中...'
            self.current_file = ''
            self._phase = 'idle'
            self._image_pending = deque()
            self._video_pending = deque()
            self._pending_ids = set()
            self._processed_ids = set()
            self._image_workers_alive = 0
            self._overwrite = bool(overwrite)
            self._inflight_files = 0
            self._concurrency = 0

        return True

    def start(
        self,
        overwrite: bool = False,
        daemon: bool = True,
        provider_id: Optional[str] = None,
        file_ids: Optional[List[int]] = None,
    ):
        if not self._prepare_start(file_ids, overwrite):
            return False
        thread = threading.Thread(
            target=self._run, args=(overwrite, provider_id, file_ids), daemon=daemon
        )
        thread.start()
        return True

    def run_foreground(
        self,
        overwrite: bool = False,
        provider_id: Optional[str] = None,
        file_ids: Optional[List[int]] = None,
        *, cancel_event=None,
    ):
        if not self._prepare_start(file_ids, overwrite, cancel_event=cancel_event):
            return False
        self._run(overwrite, provider_id, file_ids)
        return True

    def append_files(self, file_ids: Optional[List[int]] = None):
        """运行批次图片阶段并入新提交的选择（I-0537）。

        并入的文件直接进入共享待处理队列，由在岗 worker 立即领取——
        批次尾部不再让并发空转等收尾。返回 (merged, added, reason)。
        """
        if not file_ids:
            return False, 0, 'empty'
        try:
            items = self._resolve_items(file_ids)
        except Exception as e:
            logger.error("并入解析失败: %s", e)
            return False, 0, 'resolve_error'

        added = 0
        with self._lock:
            if not self.running or self._stop_requested() or self._phase != 'images':
                return False, 0, 'phase'
            if not self._selected_scope:
                return False, 0, 'scope'
            if self._image_workers_alive <= 0:
                return False, 0, 'no_worker'
            for item in items:
                fid = item[0]
                if fid in self._processed_ids or fid in self._pending_ids:
                    continue
                self._pending_ids.add(fid)
                if item[3] in ('video', 'gif'):
                    self._video_pending.append(item)
                else:
                    self._image_pending.append(item)
                added += 1
            if added:
                self.total += added
                self.total_files += added
        if added:
            logger.info("运行中并入 %d 个文件（total=%d）", added, self.total)
        return added > 0, added, '' if added else 'duplicate'

    def _drain_image_queue(self, process_item, deliver_result, stop_event=None):
        """Drain images with append/retire under the same lock (I-0537).

        deliver_result is a result sink, not a database writer. The actual batch
        path passes a bounded Queue.put so no worker touches the ORM session.
        """
        self._drain_pending_queue(
            self._image_pending, process_item, deliver_result,
            appendable=True, stop_event=stop_event,
        )

    def _drain_pending_queue(
        self, pending, process_item, deliver_result, appendable=False, stop_event=None,
    ):
        retired = False
        try:
            while True:
                with self._lock:
                    if (self._stop_requested() or not pending
                            or (stop_event is not None and stop_event.is_set())):
                        if appendable:
                            self._image_workers_alive -= 1
                            retired = True
                        return
                    item = pending.popleft()
                    self._inflight_files += 1
                try:
                    result = process_item(item)
                except Exception as e:
                    logger.error("线程池 worker 未捕获异常: %s", e)
                    fid, filename, _path, _kind, rel_path = item
                    result = ('error', fid, filename, rel_path, None, {})
                finally:
                    with self._lock:
                        self._inflight_files -= 1
                deliver_result(result)
        finally:
            if appendable and not retired:
                with self._lock:
                    self._image_workers_alive -= 1

    def _run_parallel_queue(
        self, pending, process_item, handle_result, concurrency, appendable=False,
    ):
        """Compute concurrently; consume/persist only on the calling coordinator.

        At most N workers and N queued results exist. A slow writer therefore
        backpressures generation instead of retaining unbounded LLM responses.
        """
        worker_count = min(max(1, min(64, int(concurrency))), len(pending))
        if not worker_count:
            return
        results = Queue(maxsize=worker_count)
        finished = object()
        stop_event = threading.Event()
        if appendable:
            with self._lock:
                self._image_workers_alive = worker_count

        def _worker():
            try:
                if appendable:
                    self._drain_image_queue(process_item, results.put, stop_event)
                else:
                    self._drain_pending_queue(
                        pending, process_item, results.put, stop_event=stop_event,
                    )
            finally:
                results.put(finished)

        workers = []
        failure = None
        try:
            for _ in range(worker_count):
                worker = threading.Thread(target=_worker, daemon=True)
                worker.start()
                workers.append(worker)
        except BaseException as exc:
            failure = exc
            stop_event.set()
            if appendable:
                with self._lock:
                    self._image_workers_alive -= worker_count - len(workers)
                    self._phase = 'finalizing'

        remaining = len(workers)
        while remaining:
            try:
                result = results.get()
                if result is finished:
                    remaining -= 1
                elif failure is None:
                    handle_result(result)
            except BaseException as exc:
                # Keep draining until every started worker has exited, even if
                # the coordinator fails, otherwise bounded puts could deadlock.
                failure = failure or exc
                stop_event.set()
                if appendable:
                    with self._lock:
                        self._phase = 'finalizing'
        for worker in workers:
            worker.join()
        if failure is not None:
            raise failure

    def _resolve_items(self, file_ids):
        """把 file_ids 解析为与 _run 相同结构的待处理条目（跳过已有描述）。

        与 _run 的 file_list 构建保持同一过滤口径：overwrite=False 时
        排除已有描述（含 INVALID_FILE 标记）的文件。
        """
        from models.database import get_session, File
        from models.database import get_desc_session, FileDescription
        from services.security import source_relative_path

        ids = list(dict.fromkeys(int(value) for value in file_ids))
        rows = []
        session = get_session()
        try:
            for chunk in _chunked(ids):
                rows.extend(
                    session.query(
                        File.id, File.filename, File.file_type, File.relative_path
                    ).filter(File.id.in_(chunk)).all()
                )
        finally:
            session.close()
        items = {
            row.id: (
                row.id,
                row.filename,
                source_relative_path(row.relative_path),
                row.file_type,
                row.relative_path,
            )
            for row in rows
        }
        if not self._overwrite and items:
            described = set()
            desc_session = get_desc_session()
            try:
                for chunk in _chunked(list(items)):
                    described.update(
                        row[0] for row in desc_session.query(FileDescription.file_id).filter(
                            FileDescription.file_id.in_(chunk),
                            FileDescription.content != '',
                            FileDescription.content.isnot(None),
                        ).all()
                    )
            finally:
                desc_session.close()
            for fid in described:
                items.pop(fid, None)
        return [items[fid] for fid in ids if fid in items]

    def _run(
        self,
        overwrite: bool,
        provider_id: Optional[str] = None,
        file_ids: Optional[List[int]] = None,
    ):
        import httpx

        shared_client = None
        try:
            runtime = get_active_runtime(provider_id)
        except (KeyError, ValueError):
            with self._lock:
                self.status_text = f'未找到 LLM 提供商: {provider_id}'
                self.failed = 1
                self.running = False
            return
        with self._lock:
            self.provider_snapshot = {
                'id': runtime.provider_id,
                'name': runtime.provider_name,
                'model': runtime.model,
            }
            self._concurrency = runtime.concurrency
        try:
            from models.database import get_session, File
            from models.database import get_desc_session, FileDescription

            session = get_session()
            desc_session = get_desc_session()
            pending_writes = []

            def _rollback_pending_writes():
                # A flush/store failure invalidates all earlier uncommitted rows,
                # not just the row whose operation raised. Never publish them.
                rolled_back = list(pending_writes)
                pending_writes.clear()
                try:
                    desc_session.rollback()
                finally:
                    with self._lock:
                        self.failed += len(rolled_back)
                        for fid, _invalid in rolled_back:
                            self._pending_ids.discard(fid)

            def _commit_pending_writes():
                if not pending_writes:
                    return
                try:
                    desc_session.commit()
                except Exception as exc:
                    logger.error("DB commit 失败，回滚 %d 个描述: %s", len(pending_writes), exc)
                    _rollback_pending_writes()
                    return
                committed = list(pending_writes)
                pending_writes.clear()
                with self._lock:
                    # Counts and deduplication become durable only after commit.
                    for fid, is_invalid in committed:
                        self._processed_ids.add(fid)
                        self._pending_ids.discard(fid)
                        if is_invalid:
                            self.skipped += 1
                        else:
                            self.success += 1

            try:
                from sqlalchemy import func
                selected_ids = tuple(dict.fromkeys(int(value) for value in (file_ids or [])))
                if file_ids is not None:
                    file_list_raw = []
                    for chunk in _chunked(selected_ids):
                        file_list_raw.extend(
                            session.query(
                                File.id, File.filename, File.file_type, File.relative_path
                            ).filter(File.id.in_(chunk)).all()
                        )
                else:
                    file_list_raw = session.query(
                        File.id, File.filename, File.file_type, File.relative_path
                    ).all()
                target_ids = {row.id for row in file_list_raw}
                total_count = len(file_list_raw)

                # 查已有描述（descriptions.db），分块避免超过 SQLite IN 参数上限
                if file_ids is not None:
                    done_count = 0
                    invalid_count = 0
                    for chunk in _chunked(sorted(target_ids)):
                        done_count += desc_session.query(FileDescription.id).filter(
                            FileDescription.file_id.in_(chunk),
                            FileDescription.content != '',
                            FileDescription.content.isnot(None),
                            ~func.coalesce(FileDescription.content, '').startswith(INVALID_FILE_PREFIX),
                        ).count()
                        invalid_count += desc_session.query(FileDescription.id).filter(
                            FileDescription.file_id.in_(chunk),
                            func.coalesce(FileDescription.content, '').startswith(INVALID_FILE_PREFIX),
                        ).count()
                else:
                    done_count = desc_session.query(FileDescription.id).filter(
                        FileDescription.content != '',
                        FileDescription.content.isnot(None),
                        ~func.coalesce(FileDescription.content, '').startswith(INVALID_FILE_PREFIX),
                    ).count()
                    invalid_count = desc_session.query(FileDescription.id).filter(
                        func.coalesce(FileDescription.content, '').startswith(INVALID_FILE_PREFIX),
                    ).count()

                with self._lock:
                    self.total_files = total_count
                    self.already_done = done_count if not overwrite else 0

                if invalid_count > 0:
                    logger.info("已标记的无效文件: %d 个（将自动跳过）", invalid_count)

                # 查已有描述的 file_ids
                if not overwrite:
                    if file_ids is not None:
                        described_ids = set()
                        for chunk in _chunked(sorted(target_ids)):
                            described_ids.update(
                                row[0] for row in desc_session.query(FileDescription.file_id).filter(
                                    FileDescription.file_id.in_(chunk),
                                    FileDescription.content != '',
                                    FileDescription.content.isnot(None),
                                ).all()
                            )
                    else:
                        described_ids = {
                            row[0] for row in desc_session.query(FileDescription.file_id).filter(
                                FileDescription.content != '',
                                FileDescription.content.isnot(None),
                            ).all()
                        }
                else:
                    described_ids = set()

                # 全库任务使用全部文件；多选任务仅使用 CLI 指定的 file_ids。
                from services.security import source_relative_path
                file_list = [
                    (
                        f.id,
                        f.filename,
                        source_relative_path(f.relative_path),
                        f.file_type,
                        f.relative_path,
                    )
                    for f in file_list_raw
                    if f.id not in described_ids
                ]

                with self._lock:
                    self.total = len(file_list)

                if not file_list:
                    with self._lock:
                        self.status_text = f'全部已完成 ({done_count}/{total_count})'
                    logger.info("没有需要生成描述的文件")
                    return

                with self._lock:
                    self.status_text = f'处理中... (已有{self.already_done}张, 待处理{self.total}张)'

                logger.info(
                    "开始批量生成描述: 总%d, 已有%d, 待处理%d, 并发=%d",
                    total_count, self.already_done, len(file_list), runtime.concurrency
                )

                image_list = [
                    item for item in file_list
                    if item[3] not in ('video', 'gif')
                ]
                video_list = [
                    item for item in file_list
                    if item[3] in ('video', 'gif')
                ]

                video_concurrency = min(runtime.concurrency, MAX_VIDEO_DESCRIPTION_WORKERS)
                logger.info(
                    "待处理: 图片 %d 张（并发=%d）, 视频/GIF %d 个（并发=%d）",
                    len(image_list), runtime.concurrency, len(video_list), video_concurrency
                )

                shared_client = httpx.Client(
                    timeout=runtime.timeout,
                    follow_redirects=False if runtime.api_key else True,
                )
                combined_cancel = _CombinedCancelEvent(
                    self._internal_stop_event, self._cancel_event
                )

                def _process_one(item, client=None):
                    file_id, filename, abs_path, file_type, rel_path = item

                    if self._stop_requested():
                        return ('cancelled', file_id, filename, rel_path, None, {})

                    with self._lock:
                        if file_id in self._processed_ids:
                            return ('skipped', file_id, filename, rel_path, None, {})

                    if not abs_path or (
                        not os.path.isfile(abs_path)
                        and not _can_use_offline_thumbnail(abs_path, file_type, runtime)
                    ):
                        return ('skipped', file_id, filename, rel_path, None, {})

                    with self._lock:
                        self.current_file = filename

                    try:
                        content, token_info = generate_single_description(
                            abs_path, file_type, client=client, runtime=runtime,
                            cancel_event=combined_cancel,
                        )
                        return ('ok', file_id, filename, rel_path, content, token_info)
                    except Exception as e:
                        logger.error("生成描述异常 [%s]: %s", filename, e)
                        return ('error', file_id, filename, rel_path, None, {})

                COMMIT_INTERVAL = 10
                STATS_SAVE_INTERVAL = 50

                def _handle_result(result):
                    status, file_id, filename, rel_path, content, token_info = result

                    if token_info:
                        pt = token_info.get('prompt_tokens', 0)
                        with self._lock:
                            self.total_prompt_tokens += pt
                            self.total_completion_tokens += token_info.get('completion_tokens', 0)
                            self.total_tokens += token_info.get('total_tokens', 0)
                            if pt > TOKEN_WARN_THRESHOLD:
                                self.high_token_files.append({
                                    'file_id': file_id,
                                    'filename': filename,
                                    'prompt_tokens': pt,
                                })

                    with self._lock:
                        self.done += 1

                    if status == 'cancelled':
                        return
                    if status == 'skipped':
                        with self._lock:
                            self.skipped += 1
                        return
                    if status == 'error' or content is None:
                        with self._lock:
                            self.failed += 1
                        return

                    try:
                        content.encode('utf-8')
                    except (UnicodeEncodeError, AttributeError) as e:
                        logger.error("内容编码异常 [%s]: %s", filename, e)
                        with self._lock:
                            self.failed += 1
                            self._pending_ids.discard(file_id)
                        return

                    is_invalid = content.startswith(INVALID_FILE_PREFIX)
                    # Journal before persistence: this operation may flush earlier
                    # rows before raising, so the whole transaction must fail.
                    pending_writes.append((file_id, is_invalid))
                    try:
                        persist_description(
                            desc_session,
                            file_id,
                            filename,
                            rel_path,
                            content,
                            token_info=token_info,
                            runtime=runtime,
                        )
                    except Exception as e:
                        logger.error("保存描述失败 [%s]: %s", filename, e, exc_info=True)
                        _rollback_pending_writes()
                        return
                    if len(pending_writes) >= COMMIT_INTERVAL:
                        _commit_pending_writes()
                    if self.done % STATS_SAVE_INTERVAL == 0:
                        self._save_stats()

                # 阶段一：图片（并发；共享待处理队列，运行中新选择可并入 I-0537）
                if image_list and not self._stop_requested():
                    with self._lock:
                        self.status_text = f'处理图片中... ({len(image_list)}张, 并发={runtime.concurrency})'
                    logger.info("── 阶段一：处理图片 (%d 张, 并发=%d) ──", len(image_list), runtime.concurrency)

                    with self._lock:
                        self._phase = 'images'
                        self._image_pending = deque(image_list)
                        self._video_pending = deque(video_list)
                        self._pending_ids = {item[0] for item in image_list} | {
                            item[0] for item in video_list
                        }

                    self._run_parallel_queue(
                        self._image_pending,
                        lambda item: _process_one(item, shared_client),
                        _handle_result, runtime.concurrency, appendable=True,
                    )

                try:
                    shared_client.close()
                except Exception:
                    pass
                shared_client = None

                # 阶段二：独立视频/GIF 并行；单文件分段依赖仍在生成函数内串行。
                with self._lock:
                    if self._phase != 'images':
                        self._video_pending = deque(video_list)
                    self._phase = 'videos'
                if not self._stop_requested():
                    merged_videos = len(self._video_pending)
                    if merged_videos:
                        with self._lock:
                            self.status_text = f'处理视频中... ({merged_videos}个, 并发={video_concurrency})'
                        logger.info("── 阶段二：处理视频/GIF (%d 个, 并发=%d) ──", merged_videos, video_concurrency)

                    self._run_parallel_queue(
                        self._video_pending,
                        # A video owns its request clients, preserving the longer
                        # video_timeout instead of reusing the image timeout.
                        lambda item: _process_one(item, client=None),
                        _handle_result, video_concurrency,
                    )

                with self._lock:
                    self._phase = 'finalizing'

                # Commit the tail even after cancellation: completed in-flight
                # results retain the existing finish-and-persist semantics.
                _commit_pending_writes()

                # 增量更新 FTS 索引（files.db 的 FTS 不含描述了，可跳过）
                # 如果仍需 FTS 索引描述内容，需要在 descriptions.db 中建 FTS

                logger.info(
                    "批量描述生成完成: 成功 %d, 失败 %d, 跳过 %d, 总计 %d | "
                    "Token: prompt=%d, completion=%d, total=%d",
                    self.success, self.failed, self.skipped, self.total,
                    self.total_prompt_tokens, self.total_completion_tokens,
                    self.total_tokens,
                )
                with self._lock:
                    if self._stop_requested():
                        self.cancelled = True
                        self.status_text = f'已取消 (成功{self.success}, 失败{self.failed})'
                    elif self.failed:
                        self.status_text = f'已结束 (成功{self.success}, 失败{self.failed})'
                    else:
                        self.status_text = f'✅ 已完成 (成功{self.success}, 失败{self.failed})'
                self._save_stats()

                if self.high_token_files:
                    logger.warning(
                        "以下 %d 个文件 prompt_tokens 超过 %d，可能需要更大上下文模型:",
                        len(self.high_token_files), TOKEN_WARN_THRESHOLD
                    )
                    for hf in self.high_token_files:
                        logger.warning(
                            "  [%d] %s → prompt_tokens=%d",
                            hf['file_id'], hf['filename'], hf['prompt_tokens']
                        )

            finally:
                try:
                    if pending_writes:
                        _rollback_pending_writes()
                finally:
                    session.close()
                    desc_session.close()

        except Exception as e:
            logger.error("批量描述生成异常: %s", e, exc_info=True)
            with self._lock:
                # Infrastructure/setup failures also need a nonzero caption CLI
                # result, even if no description reached the transaction journal.
                self.failed = max(1, self.failed)
                self.status_text = f'生成失败 (成功{self.success}, 失败{self.failed})'
        finally:
            if shared_client is not None:
                try:
                    shared_client.close()
                except Exception:
                    pass
            with self._lock:
                self.running = False
                self._cancel_event = None
                self._phase = 'idle'
                self._image_workers_alive = 0


# ──────── 全局单例 ────────
_batch_generator = None


def get_batch_generator() -> BatchDescriptionGenerator:
    global _batch_generator
    if _batch_generator is None:
        _batch_generator = BatchDescriptionGenerator()
    return _batch_generator
