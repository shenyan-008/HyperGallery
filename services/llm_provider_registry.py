"""Profile-scoped LLM provider profiles and the OpenCode model catalog.

The Gallery has one active provider profile for every explicit description task.
Every library keeps its own fully independent configuration document (providers,
parameters, active selection and prompts) as a private JSON file under the
library's data directory — nothing is shared between libraries (I-0541).

A library without its own document is seeded once from the historical global
``llm_providers.json``; a ``.seeded`` sentinel beside the document guarantees
the seed never overwrites later user edits.  Libraries can also pull a complete
configuration from another library through ``import_from_profile``.

The official OpenCode catalog is read from an optional root ``api.json`` seed and
can be refreshed explicitly by the web UI.  A refresh is cached per library so
the settings page remains useful while offline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Any
from urllib.parse import urlparse


logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
LEGACY_PROVIDER_ID = "legacy-env"
API_TYPE_OPENAI_COMPATIBLE = "openai_compatible"
THINKING_ADAPTER_NONE = "none"
THINKING_ADAPTER_OPENAI = "openai_reasoning_effort"
THINKING_ADAPTER_QWEN = "qwen_enable_thinking"
THINKING_ADAPTERS = (
    THINKING_ADAPTER_NONE,
    THINKING_ADAPTER_OPENAI,
    THINKING_ADAPTER_QWEN,
)
REASONING_EFFORTS = ("off", "on", "minimal", "low", "medium", "high", "xhigh", "max")
REQUEST_PROTOCOLS = ("chat_completions", "openai_responses")
REQUEST_PROTOCOL_CHAT = "chat_completions"
REQUEST_PROTOCOL_RESPONSES = "openai_responses"
IMAGE_INPUT_MODES = ("original", "smart", "thumbnail")
IMAGE_INPUT_MODE_ORIGINAL = "original"
IMAGE_INPUT_MODE_SMART = "smart"
IMAGE_INPUT_MODE_THUMBNAIL = "thumbnail"
# Profile-scoped prompt overrides; an empty string keeps the built-in prompt.
PROMPT_KEYS = ("description_prompt", "video_description_prompt")
PROMPT_MAX_LENGTH = 20000
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_LOCK = threading.RLock()
_DOC_CACHE: dict[str, tuple[float | None, dict[str, Any]]] = {}
_CATALOG_CACHE: dict[str, tuple[float | None, dict[str, Any]]] = {}
_CATALOG_BASE_URL_DEFAULTS = {
    "openai": "https://api.openai.com/v1",
}
# OpenCode publishes some model IDs with a publisher namespace while another
# provider exposes the same checkpoint without that namespace.  These entries
# identify the model publisher's default catalog provider when a model is not
# listed by the provider selected by the user.  We do not use fuzzy matching,
# so a Thinking/Instruct/quantised variant can never be copied into a different
# model.
_CATALOG_OWNER_PROVIDERS_BY_PUBLISHER = {
    "qwen": ("alibaba",),
    "alibaba": ("alibaba",),
}
# Gateways commonly return bare model IDs without the maker namespace (a local
# proxy may list "grok-4.6" instead of "xai/grok-4.6").  These curated,
# verified keywords resolve such IDs to the maker's own catalog provider so a
# maker record always wins over unrelated reseller entries.  Longest prefix
# wins; no substring/fuzzy matching beyond the prefix.
_PUBLISHER_KEYWORD_OWNER_PROVIDERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deepseek", ("deepseek",)),
    ("codestral", ("mistral",)),
    ("mistral", ("mistral",)),
    ("mixtral", ("mistral",)),
    ("claude", ("anthropic",)),
    ("gemini", ("google",)),
    ("gemma", ("google",)),
    ("llama", ("meta",)),
    ("grok", ("xai",)),
    ("qwen", ("alibaba",)),
    ("kimi", ("moonshotai",)),
    ("gpt", ("openai",)),
)
# When locally known catalogs cannot identify a live model at all, refresh the
# official OpenCode catalog online at most this often; the refreshed snapshot
# is persisted locally for subsequent matching.
_CATALOG_AUTO_REFRESH_MIN_AGE_MINUTES = 60
# Qwen's public release name and its API name are different for Flash-Next.
# This is an explicit identity alias, not a substring/fuzzy match.  Keys are
# normalised model bases (case/separator-insensitive, see _model_id_forms).
_CATALOG_MODEL_BASE_ALIASES = {
    "qwen3.8flashnext": ("qwen3.8flash",),
}
# OpenCode's lab page is the publisher-default source for the two Qwen3.8
# identities whose current provider records may be absent from api.json.  Keep
# these records explicit and auditable; they are not used when a selected
# provider publishes its own record.  Keys are normalised model bases.
_CATALOG_PUBLISHER_DEFAULT_MODELS = {
    "qwen3.827b": {
        "id": "qwen3.8-27b",
        "name": "Qwen3.8 27B",
        "family": "qwen",
        "reasoning": True,
        "reasoning_options": [{"type": "budget_tokens"}],
        "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
        "limit": {"context": 262144, "output": 32768},
        "open_weights": True,
        "_source_url": "https://opencode.ai/data/alibaba/qwen3.8-27b",
    },
    "qwen3.8flashnext": {
        "id": "qwen3.8-flash",
        "name": "Qwen3.8 Flash",
        "family": "qwen",
        "reasoning": True,
        "reasoning_options": [{"type": "budget_tokens"}],
        "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
        "limit": {"context": 1000000, "output": 131072},
        "open_weights": False,
        "_source_url": "https://opencode.ai/data/alibaba/qwen3.8-flash",
    },
}


@dataclass(frozen=True)
class LLMRuntimeConfig:
    """Immutable provider snapshot used for one description operation."""

    provider_id: str
    provider_name: str
    api_type: str
    base_url: str
    api_key: str = field(repr=False)
    model: str = ""
    reasoning_effort: str = "off"
    thinking_adapter: str = THINKING_ADAPTER_NONE
    thinking_budget: int = 4096
    max_tokens: int = 8192
    temperature: float = 0.3
    max_image_size: int = 2048
    image_input_mode: str = IMAGE_INPUT_MODE_ORIGINAL
    concurrency: int = 4
    timeout: int = 180
    video_timeout: int = 600
    description_prompt: str = ""
    video_description_prompt: str = ""
    request_protocol: str = "chat_completions"

    @property
    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if self.request_protocol == "openai_responses":
            return base + "/responses"
        return base + "/chat/completions"

    @property
    def display_model(self) -> str:
        return f"{self.provider_id}/{self.model}"

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.model)

    def request_options(self) -> dict[str, Any]:
        """Return only options understood by the selected compatibility adapter."""
        if self.thinking_adapter == THINKING_ADAPTER_OPENAI:
            if self.reasoning_effort != "off":
                return {"reasoning_effort": self.reasoning_effort}
            return {}
        if self.thinking_adapter == THINKING_ADAPTER_QWEN:
            enabled = self.reasoning_effort != "off"
            options: dict[str, Any] = {"enable_thinking": enabled}
            if enabled:
                options["thinking_budget"] = self.thinking_budget
            return options
        return {}


def _paths() -> tuple[str, str, str, str]:
    import config

    return (
        config.LLM_PROVIDER_CONFIG_PATH,
        config.LLM_PROVIDER_CATALOG_CACHE_PATH,
        config.LLM_PROVIDER_CATALOG_SEED_PATH,
        config.LLM_PROVIDER_CATALOG_URL,
    )


_DOC_MIGRATED = False


def _doc_path() -> str:
    """每库独立的提供商配置文件：提供商/参数/当前模型/提示词全部按图库隔离（I-0541）。"""
    import config

    return config.LLM_PROVIDER_CONFIG_PATH


def _global_seed_path() -> str:
    """历史全局配置文件，仅作为每库首次初始化的种子来源，运行时不再读写。"""
    import config

    return config.LLM_PROVIDER_GLOBAL_CONFIG_PATH


_SEED_MARKER_SUFFIX = ".seeded"


def _seed_marker_path() -> str:
    return _doc_path() + _SEED_MARKER_SUFFIX


def _write_seed_marker() -> None:
    marker = _seed_marker_path()
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    with open(marker, "w", encoding="utf-8") as handle:
        handle.write(datetime.now(timezone.utc).isoformat() + "\n")


def _normalise_document(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalise a raw document into the canonical on-disk shape."""
    providers: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw.get("providers", []) or []:
        if not isinstance(item, dict):
            continue
        try:
            provider = _normalise_provider(item)
        except ValueError as exc:
            logger.warning("Skipping invalid LLM provider profile: %s", exc)
            continue
        if provider["id"] in seen:
            continue
        seen.add(provider["id"])
        providers.append(provider)
    active_id = str(raw.get("active_provider_id") or "")
    if providers and active_id not in seen:
        active_id = providers[0]["id"]
    return {
        "schema_version": SCHEMA_VERSION,
        "active_provider_id": active_id,
        "providers": providers,
        "prompts": _normalise_prompts(raw.get("prompts"), strict=False),
    }


def _seed_profile_config_if_needed() -> None:
    """一次性迁移（I-0541）：用历史全局配置初始化本库的独立配置。

    哨兵文件存在 = 本库配置已初始化且可能已被用户修改，永不覆盖。
    哨兵不存在（全新库，或 I-0532 时代遗留的过期每库副本）→ 用当前全局
    内容覆盖写入并建哨兵。注意不能用文档内字段做标记：_write_document
    只写 4 个标准字段，标记会在首次保存后丢失，导致重启后被全局内容
    意外回滚——所以用侧车哨兵文件。全局缺失且本库也无配置时不种子
    （运行时走 legacy .env 兜底），但仍建哨兵，防止全局文件日后出现时
    覆盖本库配置。
    """
    global _DOC_MIGRATED
    if _DOC_MIGRATED:
        return
    _DOC_MIGRATED = True
    if os.path.exists(_seed_marker_path()):
        return
    doc_path = _doc_path()
    raw = _read_json(_global_seed_path())
    if isinstance(raw, dict):
        document = _normalise_document(raw)
        if document["providers"]:
            _write_document(document)
            logger.info(
                "LLM 配置已按图库独立：从全局 %s 种子到 %s", _global_seed_path(), doc_path
            )
    _write_seed_marker()


def _model_cache_path() -> str:
    import config

    return config.LLM_PROVIDER_MODEL_CACHE_PATH


def _empty_document() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "active_provider_id": "",
        "providers": [],
        "prompts": {key: "" for key in PROMPT_KEYS},
    }


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else None
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("LLM JSON configuration is unreadable: %s", exc)
        return None


def _mtime(path: str) -> float | None:
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _clean_id(value: str) -> str:
    candidate = (value or "").strip()
    if not _ID_RE.fullmatch(candidate):
        raise ValueError("provider id must contain only letters, digits, '.', '_' or '-'")
    return candidate


_BLOCKED_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "169.254.170.2",
    "100.100.100.200",
    "fd00:ec2::254",
    "metadata.google.internal",
    "metadata.goog",
})


def _url_origin(value: str) -> tuple[str, str, int]:
    parsed = urlparse(value)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, port


def _same_origin(url_a: str, url_b: str) -> bool:
    if not url_a or not url_b:
        return False
    try:
        return _url_origin(url_a) == _url_origin(url_b)
    except ValueError:
        return False


def _clean_url(value: str) -> str:
    candidate = (value or "").strip().rstrip("/")
    parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("base_url must be an http(s) URL")
    host = (parsed.hostname or "").lower()
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError("base_url host is not allowed")
    return candidate


def _int(value: Any, fallback: int, lower: int, upper: int) -> int:
    try:
        return max(lower, min(upper, int(value)))
    except (TypeError, ValueError):
        return fallback


def _float(value: Any, fallback: float, lower: float, upper: float) -> float:
    try:
        return max(lower, min(upper, float(value)))
    except (TypeError, ValueError):
        return fallback


def _default_thinking_adapter(provider_id: str, model: str) -> str:
    """新建提供商时按模型厂家给出思考兼容方式默认值（用户可改）。"""
    lowered = (model or "").lower()
    if "qwen" in lowered:
        return THINKING_ADAPTER_QWEN
    if provider_id == "openai" or any(
        keyword in lowered
        for keyword in ("grok", "gpt", "gemini", "deepseek", "kimi", "mistral", "llama")
    ):
        return THINKING_ADAPTER_OPENAI
    return THINKING_ADAPTER_NONE


def _default_request_protocol(provider_id: str) -> str:
    """Responses-only 目录预设（OpenCode Go 订阅网关）默认走 Responses 协议。"""
    return REQUEST_PROTOCOL_RESPONSES if provider_id == "opencode-go" else REQUEST_PROTOCOL_CHAT


def _legacy_provider() -> dict[str, Any]:
    import config

    model = config.LLM_MODEL_NAME
    return {
        "id": LEGACY_PROVIDER_ID,
        "name": "Default (.env)",
        "api_type": API_TYPE_OPENAI_COMPATIBLE,
        "base_url": config.LLM_API_BASE,
        "api_key": config.LLM_API_KEY,
        "model": model,
        "catalog_provider_id": "",
        "reasoning_effort": "off",
        "thinking_adapter": _default_thinking_adapter(LEGACY_PROVIDER_ID, model),
        "thinking_budget": 4096,
        "max_tokens": config.LLM_MAX_TOKENS,
        "temperature": config.LLM_TEMPERATURE,
        "max_image_size": config.LLM_MAX_IMAGE_SIZE,
        "image_input_mode": IMAGE_INPUT_MODE_ORIGINAL,
        "concurrency": config.LLM_CONCURRENCY,
        "timeout": config.LLM_TIMEOUT,
        "video_timeout": config.LLM_VIDEO_TIMEOUT,
        "request_protocol": "chat_completions",
        "source": "environment",
    }


def _normalise_provider(raw: dict[str, Any], fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    fallback = fallback or _legacy_provider()
    provider_id = _clean_id(str(raw.get("id") or fallback["id"]))
    model = str(raw.get("model") if raw.get("model") is not None else fallback["model"]).strip()
    if not model:
        raise ValueError("model is required")
    base_url = _clean_url(str(raw.get("base_url") if raw.get("base_url") is not None else fallback["base_url"]))
    api_type = str(raw.get("api_type") or fallback.get("api_type") or API_TYPE_OPENAI_COMPATIBLE)
    if api_type != API_TYPE_OPENAI_COMPATIBLE:
        raise ValueError("only openai_compatible providers are currently executable")
    adapter = str(raw.get("thinking_adapter") or _default_thinking_adapter(provider_id, model))
    if adapter not in THINKING_ADAPTERS:
        raise ValueError("unsupported thinking_adapter")
    effort = str(raw.get("reasoning_effort") or "off")
    if effort not in REASONING_EFFORTS:
        raise ValueError("unsupported reasoning_effort")
    protocol = str(raw.get("request_protocol") or fallback.get("request_protocol") or "chat_completions").strip()
    if protocol not in REQUEST_PROTOCOLS:
        raise ValueError("unsupported request_protocol")
    image_input_mode = str(
        raw.get("image_input_mode")
        or fallback.get("image_input_mode")
        or IMAGE_INPUT_MODE_ORIGINAL
    ).strip().lower()
    if image_input_mode not in IMAGE_INPUT_MODES:
        raise ValueError("unsupported image_input_mode")
    return {
        "id": provider_id,
        "name": str(raw.get("name") or provider_id).strip() or provider_id,
        "api_type": api_type,
        "base_url": base_url,
        "api_key": str(raw.get("api_key") if raw.get("api_key") is not None else fallback.get("api_key", "")),
        "model": model,
        "catalog_provider_id": str(raw.get("catalog_provider_id") or "").strip(),
        "reasoning_effort": effort,
        "thinking_adapter": adapter,
        "thinking_budget": _int(
            raw.get("thinking_budget"),
            _int(fallback.get("thinking_budget"), 4096, 1, 1048576),
            1,
            1048576,
        ),
        "max_tokens": _int(raw.get("max_tokens"), _int(fallback.get("max_tokens"), 8192, 1, 131072), 1, 131072),
        "temperature": _float(raw.get("temperature"), _float(fallback.get("temperature"), 0.3, 0, 2), 0, 2),
        "max_image_size": _int(raw.get("max_image_size"), _int(fallback.get("max_image_size"), 2048, 256, 8192), 256, 8192),
        "image_input_mode": image_input_mode,
        "concurrency": _int(raw.get("concurrency"), _int(fallback.get("concurrency"), 4, 1, 64), 1, 64),
        "timeout": _int(raw.get("timeout"), _int(fallback.get("timeout"), 180, 5, 3600), 5, 3600),
        "video_timeout": _int(raw.get("video_timeout"), _int(fallback.get("video_timeout"), 600, 5, 7200), 5, 7200),
        "request_protocol": protocol,
    }


def _normalise_prompts(raw: Any, strict: bool = True) -> dict[str, str]:
    """Validate a prompt override document.  An empty string keeps the built-in."""
    raw = raw if isinstance(raw, dict) else {}
    prompts: dict[str, str] = {}
    for key in PROMPT_KEYS:
        value = raw.get(key)
        if value is None:
            prompts[key] = ""
        elif isinstance(value, str) and len(value) <= PROMPT_MAX_LENGTH:
            prompts[key] = value
        elif strict:
            raise ValueError(
                f"prompt must be a string of at most {PROMPT_MAX_LENGTH} characters"
            )
        else:
            logger.warning("Ignoring invalid LLM prompt override %s", key)
            prompts[key] = ""
    return prompts


def _load_document() -> dict[str, Any]:
    _seed_profile_config_if_needed()
    path = _doc_path()
    stamp = _mtime(path)
    with _LOCK:
        cached = _DOC_CACHE.get(path)
        if cached and cached[0] == stamp:
            return json.loads(json.dumps(cached[1]))
        raw = _read_json(path) or _empty_document()
        document = _normalise_document(raw)
        _DOC_CACHE[path] = (stamp, document)
        return json.loads(json.dumps(document))


def _write_document(document: dict[str, Any]) -> None:
    path = _doc_path()
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "active_provider_id": str(document.get("active_provider_id") or ""),
        "providers": document.get("providers", []),
        "prompts": _normalise_prompts(document.get("prompts")),
    }
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError:
            pass
    with _LOCK:
        _DOC_CACHE.pop(path, None)


def _runtime(provider: dict[str, Any], prompts: dict[str, str] | None = None) -> LLMRuntimeConfig:
    prompts = prompts or {key: "" for key in PROMPT_KEYS}
    return LLMRuntimeConfig(
        provider_id=provider["id"],
        provider_name=provider["name"],
        api_type=provider["api_type"],
        base_url=provider["base_url"],
        api_key=provider.get("api_key", ""),
        model=provider["model"],
        reasoning_effort=provider["reasoning_effort"],
        thinking_adapter=provider["thinking_adapter"],
        thinking_budget=provider["thinking_budget"],
        max_tokens=provider["max_tokens"],
        temperature=provider["temperature"],
        max_image_size=provider["max_image_size"],
        image_input_mode=provider.get("image_input_mode", IMAGE_INPUT_MODE_ORIGINAL),
        concurrency=provider["concurrency"],
        timeout=provider["timeout"],
        video_timeout=provider["video_timeout"],
        request_protocol=provider.get("request_protocol", "chat_completions"),
        description_prompt=prompts["description_prompt"],
        video_description_prompt=prompts["video_description_prompt"],
    )


def get_active_runtime(provider_id: str | None = None) -> LLMRuntimeConfig:
    """Return the selected profile snapshot for a newly started operation."""
    document = _load_document()
    active_id = _clean_id(provider_id) if provider_id else document["active_provider_id"]
    for provider in document["providers"]:
        if provider["id"] == active_id:
            return _runtime(provider, document["prompts"])
    if provider_id:
        if provider_id == LEGACY_PROVIDER_ID and not document["providers"]:
            return _runtime(_legacy_provider(), document["prompts"])
        raise KeyError(provider_id)
    if document["providers"]:
        return _runtime(document["providers"][0], document["prompts"])
    return _runtime(_legacy_provider(), document["prompts"])


def preview_runtime(values: dict[str, Any]) -> LLMRuntimeConfig:
    """Validate unsaved form values and resolve its Key without writing JSON."""
    document = _load_document()
    requested_id = _clean_id(str(values.get("id") or ""))
    existing = next(
        (item for item in document["providers"] if item["id"] == requested_id),
        None,
    )
    legacy = _legacy_provider()
    fallback = existing or legacy
    merged = dict(fallback)
    merged.update({
        key: value
        for key, value in values.items()
        if key not in ("api_key", "clear_api_key") and value is not None
    })
    merged["id"] = requested_id
    target_base_url = _clean_url(str(merged.get("base_url") or ""))
    if values.get("clear_api_key"):
        merged["api_key"] = ""
    elif values.get("api_key") not in (None, ""):
        merged["api_key"] = str(values["api_key"])
    elif existing is not None and _same_origin(target_base_url, str(existing.get("base_url") or "")):
        # Never forward a saved credential to a different host/origin during preview.
        merged["api_key"] = str(existing.get("api_key") or "")
    else:
        merged["api_key"] = ""
    return _runtime(_normalise_provider(merged, fallback=fallback), document["prompts"])


def _key_hint(value: str) -> str:
    value = value or ""
    if not value:
        return ""
    return "••••" + value[-4:] if len(value) >= 4 else "••••"


def _public(provider: dict[str, Any], active_id: str, source: str = "json") -> dict[str, Any]:
    return {
        key: provider[key]
        for key in (
            "id", "name", "api_type", "base_url", "model", "catalog_provider_id",
            "reasoning_effort", "thinking_adapter", "thinking_budget", "max_tokens", "temperature",
            "max_image_size", "image_input_mode", "concurrency", "timeout", "video_timeout", "request_protocol",
        )
    } | {
        "active": provider["id"] == active_id,
        "source": source,
        "has_api_key": bool(provider.get("api_key")),
        "api_key_hint": _key_hint(provider.get("api_key", "")),
    }


def get_public_configuration() -> dict[str, Any]:
    document = _load_document()
    active = get_active_runtime().provider_id
    providers = [_public(provider, active) for provider in document["providers"]]
    if not providers:
        providers = [_public(_legacy_provider(), active, source="environment")]
    return {
        "schema_version": SCHEMA_VERSION,
        "active_provider_id": active,
        "providers": providers,
        "config_path": _doc_path(),
        "legacy_environment_fallback": not bool(document["providers"]),
        "supported_api_types": [API_TYPE_OPENAI_COMPATIBLE],
        "reasoning_efforts": list(REASONING_EFFORTS),
        "thinking_adapters": list(THINKING_ADAPTERS),
    }


def prompt_defaults() -> dict[str, str]:
    """Built-in prompts from config, used when no profile override is saved."""
    import config

    return {
        "description_prompt": config.LLM_DESCRIPTION_PROMPT,
        "video_description_prompt": config.VIDEO_DESCRIPTION_PROMPT,
    }


def get_prompts() -> dict[str, Any]:
    """Saved profile prompt overrides plus the built-in defaults for the UI."""
    document = _load_document()
    return {
        "prompts": dict(document["prompts"]),
        "defaults": prompt_defaults(),
    }


def set_prompts(values: dict[str, Any]) -> dict[str, str]:
    """Persist prompt overrides.  Keys absent/None keep their saved value."""
    document = _load_document()
    merged = dict(document["prompts"])
    for key in PROMPT_KEYS:
        if key in values and values[key] is not None:
            merged[key] = values[key]
    document["prompts"] = _normalise_prompts(merged)
    _write_document(document)
    return dict(document["prompts"])


RUNNING_LOCKED_SAFE_FIELDS = frozenset({"name", "concurrency", "timeout", "video_timeout"})


def _description_task_running() -> bool:
    """True while a batch caption or the converge LLM dimension is executing.

    Both capture a full runtime snapshot at start, so saving execution-only
    fields (concurrency/timeouts) is safe mid-task; they apply to the next
    batch.  Signature-bearing fields stay locked (llm_signature would change).
    """
    try:
        from services.llm_description import get_batch_generator
        if get_batch_generator().running:
            return True
    except Exception:
        pass
    try:
        from services import converge_run
        state = converge_run.get_state()
        if state.get("running") and state.get("current_dimension") == "llm":
            return True
    except Exception:
        pass
    return False


def _assert_update_allowed_while_running(provider: dict[str, Any], existing: dict[str, Any]) -> None:
    locked = sorted(
        key for key, value in provider.items()
        if key not in RUNNING_LOCKED_SAFE_FIELDS and value != existing.get(key)
    )
    if locked:
        raise ValueError(
            "描述任务运行中仅可修改 并发/超时/视频超时/显示名称；以下字段已锁定: "
            + ", ".join(locked)
            + " (only concurrency/timeout/video_timeout/name can change while a description task is running)"
        )


def upsert_provider(values: dict[str, Any], provider_id: str | None = None) -> dict[str, Any]:
    """Create or update a provider.  A blank key preserves an existing key."""
    document = _load_document()
    requested_id = _clean_id(provider_id or str(values.get("id") or ""))
    providers = document["providers"]
    index = next((i for i, item in enumerate(providers) if item["id"] == requested_id), None)
    legacy = _legacy_provider()
    existing = providers[index] if index is not None else (legacy if requested_id == LEGACY_PROVIDER_ID else None)
    merged = dict(existing or legacy)
    merged.update({key: value for key, value in values.items() if key != "api_key" and value is not None})
    merged["id"] = requested_id
    if values.get("clear_api_key"):
        merged["api_key"] = ""
    elif values.get("api_key") not in (None, ""):
        merged["api_key"] = str(values["api_key"])
    elif existing is not None:
        merged["api_key"] = existing.get("api_key", "")
    provider = _normalise_provider(merged, fallback=existing or legacy)
    if existing is not None and _description_task_running():
        _assert_update_allowed_while_running(provider, existing)
    if index is None:
        providers.append(provider)
    else:
        providers[index] = provider
    if not document["active_provider_id"]:
        document["active_provider_id"] = provider["id"]
    _write_document(document)
    active = get_active_runtime().provider_id
    return _public(provider, active)


def set_active_provider(provider_id: str) -> dict[str, Any]:
    provider_id = _clean_id(provider_id)
    document = _load_document()
    if not any(provider["id"] == provider_id for provider in document["providers"]):
        if provider_id != LEGACY_PROVIDER_ID or document["providers"]:
            raise KeyError(provider_id)
    document["active_provider_id"] = provider_id
    _write_document(document)
    return get_public_configuration()


def delete_provider(provider_id: str) -> dict[str, Any]:
    provider_id = _clean_id(provider_id)
    document = _load_document()
    original = len(document["providers"])
    document["providers"] = [p for p in document["providers"] if p["id"] != provider_id]
    if len(document["providers"]) == original:
        raise KeyError(provider_id)
    if document["active_provider_id"] == provider_id:
        document["active_provider_id"] = document["providers"][0]["id"] if document["providers"] else ""
    _write_document(document)
    return get_public_configuration()


def _saved_api_key(provider_id: str, base_url: str | None = None) -> str:
    document = _load_document()
    for provider in document["providers"]:
        if provider["id"] == provider_id:
            if base_url is not None and not _same_origin(base_url, str(provider.get("base_url") or "")):
                return ""
            return str(provider.get("api_key") or "")
    if provider_id == LEGACY_PROVIDER_ID and not document["providers"]:
        legacy = _legacy_provider()
        if base_url is not None and not _same_origin(base_url, str(legacy.get("base_url") or "")):
            return ""
        return str(legacy.get("api_key") or "")
    return ""


def _profiles_base_dir() -> str:
    """所有图库配置文件的共同父目录（database/）。"""
    import config

    return os.path.normpath(
        os.path.join(os.path.dirname(config.LLM_PROVIDER_CONFIG_PATH), os.pardir)
    )


def _source_profile_path(source_profile: str) -> str:
    return os.path.join(_profiles_base_dir(), source_profile, f"{source_profile}_llm_providers.json")


def list_importable_profiles() -> list[dict[str, str]]:
    """发现磁盘上拥有独立 LLM 配置的其他图库（供导入下拉框使用）。"""
    import glob as _glob

    own = os.path.normpath(_doc_path())
    results: list[dict[str, str]] = []
    pattern = os.path.join(_profiles_base_dir(), "*", "*_llm_providers.json")
    for path in sorted(_glob.glob(pattern)):
        normalised = os.path.normpath(path)
        if normalised == own:
            continue
        filename = os.path.basename(normalised)
        profile = filename[: -len("_llm_providers.json")]
        if not profile:
            continue
        raw = _read_json(normalised)
        has_providers = bool(isinstance(raw, dict) and raw.get("providers"))
        results.append({"profile": profile, "path": normalised, "has_providers": has_providers})
    return results


def import_from_profile(source_profile: str) -> dict[str, Any]:
    """用另一个图库的独立配置整体覆盖本库配置（提供商+参数+Key+当前+提示词）。

    整份覆盖而非按字段合并：半同步会造成"提供商在而当前模型指向不存在"
    之类的中间状态。导入同时补建种子哨兵，防止日后的首次初始化把导入
    结果覆盖回全局内容。
    """
    source_profile = str(source_profile or "").strip()
    if not _ID_RE.fullmatch(source_profile):
        raise ValueError("invalid profile name")
    raw = _read_json(_source_profile_path(source_profile))
    if not isinstance(raw, dict):
        raise KeyError(source_profile)
    document = _normalise_document(raw)
    if not document["providers"]:
        raise KeyError(source_profile)
    _write_document(document)
    if not os.path.exists(_seed_marker_path()):
        _write_seed_marker()
    return get_public_configuration()


def _looks_like_catalog(value: dict[str, Any]) -> bool:
    return bool(value) and all(isinstance(item, dict) for item in value.values())


def _load_catalog() -> tuple[dict[str, Any], str, str | None]:
    _config_path, cache_path, seed_path, _url = _paths()
    for source, path in (("cache", cache_path), ("seed", seed_path)):
        stamp = _mtime(path)
        if stamp is None:
            continue
        with _LOCK:
            cached = _CATALOG_CACHE.get(path)
            if cached and cached[0] == stamp:
                return json.loads(json.dumps(cached[1])), source, datetime.fromtimestamp(stamp, timezone.utc).isoformat()
        catalog = _read_json(path)
        if catalog and _looks_like_catalog(catalog):
            with _LOCK:
                _CATALOG_CACHE[path] = (stamp, catalog)
            return catalog, source, datetime.fromtimestamp(stamp, timezone.utc).isoformat()
    return {}, "empty", None


def _model_supports_image(model: dict[str, Any]) -> bool:
    modalities = model.get("modalities") if isinstance(model, dict) else {}
    inputs = modalities.get("input", []) if isinstance(modalities, dict) else []
    return "image" in inputs


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item or "").strip().lower()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _positive_int(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, bool) or value in (None, ""):
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return None


def _reasoning_metadata(model: dict[str, Any]) -> tuple[bool | None, list[str], str]:
    raw_support = model.get("supports_reasoning")
    if not isinstance(raw_support, bool):
        raw_support = model.get("reasoning")
    supports = raw_support if isinstance(raw_support, bool) else None
    levels = _string_list(
        model.get("supported_reasoning_efforts")
        or model.get("reasoning_efforts")
        or model.get("supported_reasoning_levels")
    )
    control = str(model.get("reasoning_control") or "").strip().lower()
    options = model.get("reasoning_options")
    if isinstance(options, list):
        for option in options:
            if not isinstance(option, dict):
                continue
            option_type = str(option.get("type") or "").strip().lower()
            if option_type == "effort":
                control = control or "effort"
                for value in _string_list(option.get("values")):
                    normalised = "off" if value == "none" else value
                    if normalised not in ("default", "none") and normalised not in levels:
                        levels.append(normalised)
            elif option_type == "toggle":
                control = control or "toggle"
                for value in ("off", "on"):
                    if value not in levels:
                        levels.append(value)
            elif option_type == "budget_tokens":
                control = control or "budget_tokens"
    if levels or control:
        supports = True
    return supports, levels, control


def _model_capabilities(model: dict[str, Any]) -> dict[str, Any]:
    limit = model.get("limit") if isinstance(model.get("limit"), dict) else {}
    limits = model.get("limits") if isinstance(model.get("limits"), dict) else {}
    modalities = model.get("modalities") if isinstance(model.get("modalities"), dict) else {}
    inputs = _string_list(model.get("input_modalities") or modalities.get("input"))
    outputs = _string_list(model.get("output_modalities") or modalities.get("output"))
    supports_reasoning, reasoning_efforts, reasoning_control = _reasoning_metadata(model)
    supports_image = ("image" in inputs) if inputs else None
    supports_multimodal = (len(inputs) > 1) if inputs else None
    return {
        "supports_image": supports_image,
        "supports_multimodal": supports_multimodal,
        "supports_reasoning": supports_reasoning,
        "reasoning_efforts": reasoning_efforts,
        "reasoning_control": reasoning_control,
        "input_modalities": inputs,
        "output_modalities": outputs,
        "max_context_tokens": _positive_int(
            model.get("max_context_tokens"), model.get("context_window"),
            model.get("context_length"), model.get("max_context_length"),
            limit.get("context"), limits.get("context"),
        ),
        "max_output_tokens": _positive_int(
            model.get("max_output_tokens"), model.get("output_token_limit"),
            model.get("max_completion_tokens"), limit.get("output"), limits.get("output"),
        ),
    }


def _catalog_model_id(model_key: str, model: Any) -> str:
    """Return the effective ID stored in one OpenCode catalog model entry."""
    if isinstance(model, dict):
        value = str(model.get("id") or model_key or "").strip()
    else:
        value = str(model_key or "").strip()
    return value


_SEPARATOR_RE = re.compile(r"[\s_-]+")


def _model_id_forms(model_id: str) -> tuple[str, str]:
    """Case/separator-insensitive full ID and publisher-free tail for matching.

    "GROK 4.6", "grok4.6" and "grok-4.6" normalise to the same key.  The
    namespace prefix survives in the full form (for publisher resolution) and
    is stripped in the tail form (for owner matching).  Dots are kept so
    "grok-4.6" can never collide with a differently-versioned "grok-46".
    """
    full = _SEPARATOR_RE.sub("", str(model_id or "").casefold())
    return full, full.rsplit("/", 1)[-1]


def _catalog_model_base_candidates(target_base: str) -> tuple[str, ...]:
    """Return exact model bases accepted for one known model identity."""
    aliases = _CATALOG_MODEL_BASE_ALIASES.get(target_base, ())
    return (target_base, *aliases)


def _publisher_default_model(target_base: str) -> tuple[dict[str, Any] | None, str]:
    """Return an explicit publisher default and its canonical lookup key."""
    direct = _CATALOG_PUBLISHER_DEFAULT_MODELS.get(target_base)
    if direct is not None:
        return dict(direct), target_base
    for canonical, aliases in _CATALOG_MODEL_BASE_ALIASES.items():
        if target_base in aliases and canonical in _CATALOG_PUBLISHER_DEFAULT_MODELS:
            return dict(_CATALOG_PUBLISHER_DEFAULT_MODELS[canonical]), canonical
    return None, ""


def _ordered_owner_provider_ids(publisher: str, target_base: str) -> tuple[str, ...]:
    """Build a stable, de-duplicated provider preference sequence.

    The namespace prefix maps through the explicit publisher table; a bare ID
    falls back to the curated maker-keyword table (grok -> xai etc.).
    """
    values = list(_CATALOG_OWNER_PROVIDERS_BY_PUBLISHER.get(publisher.casefold(), ()))
    for keyword, owner_ids in _PUBLISHER_KEYWORD_OWNER_PROVIDERS:
        if target_base.startswith(keyword):
            values.extend(owner_ids)
            break
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        folded = value.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        ordered.append(value)
    return tuple(ordered)


def _official_catalog_match(
    catalog: dict[str, Any], provider_id: str, model_id: str,
    allow_fallback: bool = True,
) -> tuple[dict[str, Any] | None, str, str, str]:
    """Find a safe official record for a live provider model ID.

    Matching is exact within the selected provider first.  If that provider
    does not publish capabilities, a publisher-free ID may be resolved through
    a known owner catalog (Qwen owner records plus explicit release aliases).
    A publisher-free match in an unrelated provider is only accepted when it
    is unique; ambiguous gateway limits remain unknown instead of being guessed.
    """
    target_full, target_base = _model_id_forms(model_id)
    if not target_full:
        return None, "", "", ""
    target_bases = _catalog_model_base_candidates(target_base)

    entries: list[tuple[str, str, str, dict[str, Any]]] = []
    for catalog_provider_id, provider in catalog.items():
        if not isinstance(provider, dict):
            continue
        models = provider.get("models") if isinstance(provider.get("models"), dict) else {}
        for model_key, raw_model in models.items():
            if not isinstance(raw_model, dict):
                continue
            effective_id = _catalog_model_id(str(model_key), raw_model)
            full, base = _model_id_forms(effective_id)
            if full:
                entries.append((str(catalog_provider_id), effective_id, full, raw_model))

    def _pick(candidates: list[tuple[str, str, str, dict[str, Any]]], match: str):
        if not candidates:
            return None, "", "", ""
        provider, effective_id, _full, raw_model = candidates[0]
        return raw_model, provider, effective_id, match

    # The selected provider's own record is the strongest source, including a
    # case-only spelling difference or a publisher prefix difference.
    same_provider = [item for item in entries if item[0].casefold() == provider_id.casefold()]
    exact = [item for item in same_provider if item[2] == target_full]
    if exact:
        return _pick(exact, "exact")
    same_base = [item for item in same_provider if item[2].rsplit("/", 1)[-1] == target_base]
    if len(same_base) == 1:
        return _pick(same_base, "publisher_alias")
    for alias_base in target_bases[1:]:
        same_alias = [
            item for item in same_provider
            if item[2].rsplit("/", 1)[-1] == alias_base
        ]
        if len(same_alias) == 1:
            return _pick(same_alias, "model_alias")

    # Callers that have more than one possible catalog provider use this mode
    # to test every provider's own record before allowing a publisher fallback.
    if not allow_fallback:
        return None, "", "", ""

    publisher = target_full.split("/", 1)[0] if "/" in target_full else ""
    owner_provider_ids = _ordered_owner_provider_ids(publisher, target_base)
    for owner_provider_id in owner_provider_ids:
        for candidate_base in target_bases:
            owner = [
                item for item in entries
                if item[0].casefold() == owner_provider_id.casefold()
                and item[2].rsplit("/", 1)[-1] == candidate_base
            ]
            if len(owner) == 1:
                match = "publisher_alias" if candidate_base == target_base else "model_alias"
                return _pick(owner, match)

    # Some OpenCode snapshots expose the model on the publisher's lab page but
    # do not yet include it in that publisher's executable provider block.  Use
    # the explicit publisher default only for the exact known identity.
    for candidate_base in target_bases:
        default_model, default_key = _publisher_default_model(candidate_base)
        if default_model is not None:
            return (
                default_model,
                "alibaba" if target_base.startswith("qwen") else publisher,
                str(default_model.get("id") or default_key or candidate_base),
                "publisher_default",
            )

    # For publishers without a configured owner, only a unique global alias is
    # safe.  Multiple providers may expose different gateway limits for the
    # same checkpoint, so do not choose one arbitrarily.
    global_exact = [item for item in entries if item[2] == target_full]
    if len(global_exact) == 1:
        return _pick(global_exact, "publisher_alias")
    global_alias = [item for item in entries if item[2].rsplit("/", 1)[-1] == target_base]
    if len(global_alias) == 1:
        return _pick(global_alias, "publisher_alias")
    return None, "", "", ""


def _catalog_base_url(provider_id: str, provider: dict[str, Any]) -> str:
    value = str(provider.get("api") or _CATALOG_BASE_URL_DEFAULTS.get(provider_id, "")).strip()
    if not value:
        return ""
    try:
        return _clean_url(value)
    except ValueError:
        return ""


def _catalog_transport(provider_id: str, provider: dict[str, Any]) -> str:
    npm = str(provider.get("npm") or "")
    if provider_id == "openai" or npm in ("@ai-sdk/openai", "@ai-sdk/openai-compatible"):
        return API_TYPE_OPENAI_COMPATIBLE
    return "custom_endpoint_required"


def get_catalog_summary() -> dict[str, Any]:
    catalog, source, updated_at = _load_catalog()
    providers = []
    for provider_id, provider in catalog.items():
        if not isinstance(provider, dict):
            continue
        models = provider.get("models") if isinstance(provider.get("models"), dict) else {}
        vision_count = sum(1 for model in models.values() if isinstance(model, dict) and _model_supports_image(model))
        providers.append({
            "id": str(provider.get("id") or provider_id),
            "name": str(provider.get("name") or provider_id),
            "npm": str(provider.get("npm") or ""),
            "documentation": str(provider.get("doc") or ""),
            "base_url": _catalog_base_url(provider_id, provider),
            "api_key_names": list(provider.get("env") or []),
            "model_count": len(models),
            "vision_model_count": vision_count,
            "transport": _catalog_transport(provider_id, provider),
        })
    providers.sort(key=lambda item: item["name"].casefold())
    _config_path, _cache_path, _seed_path, url = _paths()
    return {
        "source": source,
        "updated_at": updated_at,
        "catalog_url": url,
        "providers": providers,
    }


def get_catalog_models(provider_id: str, vision_only: bool = True) -> dict[str, Any]:
    catalog, source, updated_at = _load_catalog()
    provider = catalog.get(provider_id)
    if not isinstance(provider, dict):
        raise KeyError(provider_id)
    models = provider.get("models") if isinstance(provider.get("models"), dict) else {}
    items = []
    for model_id, model in models.items():
        if not isinstance(model, dict):
            continue
        supports_image = _model_supports_image(model)
        if vision_only and not supports_image:
            continue
        capabilities = _model_capabilities(model)
        items.append({
            "id": str(model.get("id") or model_id),
            "name": str(model.get("name") or model_id),
            "description": str(model.get("description") or ""),
            **capabilities,
            "metadata_source": "official_catalog",
        })
    items.sort(key=lambda item: item["name"].casefold())
    return {
        "provider": {
            "id": str(provider.get("id") or provider_id),
            "name": str(provider.get("name") or provider_id),
            "transport": _catalog_transport(provider_id, provider),
            "base_url": _catalog_base_url(provider_id, provider),
            "api_key_names": list(provider.get("env") or []),
        },
        "source": source,
        "updated_at": updated_at,
        "models": items,
    }


def catalog_provider_template(provider_id: str) -> dict[str, Any]:
    details = get_catalog_models(provider_id, vision_only=True)
    models = details["models"]
    model = models[0]["id"] if models else ""
    provider = details["provider"]
    return {
        "id": provider["id"],
        "name": provider["name"],
        "catalog_provider_id": provider["id"],
        "api_type": API_TYPE_OPENAI_COMPATIBLE,
        "base_url": provider["base_url"],
        "model": model,
        "reasoning_effort": "off",
        "thinking_adapter": _default_thinking_adapter(provider["id"], model),
        "thinking_budget": 4096,
        "request_protocol": _default_request_protocol(provider["id"]),
        "transport": provider["transport"],
        "api_key_names": provider["api_key_names"],
    }


def _empty_model_cache() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "providers": {}}


def _load_model_cache() -> dict[str, Any]:
    raw = _read_json(_model_cache_path()) or _empty_model_cache()
    providers = raw.get("providers") if isinstance(raw.get("providers"), dict) else {}
    return {"schema_version": SCHEMA_VERSION, "providers": providers}


def _write_model_cache(document: dict[str, Any]) -> None:
    path = _model_cache_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "providers": document.get("providers", {}),
    }
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError:
            pass


def get_cached_provider_models(provider_id: str, base_url: str) -> dict[str, Any]:
    provider_id = _clean_id(provider_id)
    base_url = _clean_url(base_url)
    with _LOCK:
        entry = _load_model_cache()["providers"].get(provider_id)
    if not isinstance(entry, dict) or entry.get("base_url") != base_url:
        return {
            "provider_id": provider_id,
            "base_url": base_url,
            "source": "empty",
            "updated_at": None,
            "models": [],
        }
    models = entry.get("models") if isinstance(entry.get("models"), list) else []
    return {
        "provider_id": provider_id,
        "base_url": base_url,
        "source": "local_cache",
        "updated_at": entry.get("updated_at"),
        "models": models,
    }


def _profile_catalog_provider_id(provider_id: str) -> str:
    """Return the OpenCode catalog ID attached to a saved profile, if any."""
    try:
        for provider in _load_document().get("providers", []):
            if provider.get("id") == provider_id:
                return str(provider.get("catalog_provider_id") or "").strip()
    except Exception:
        # A model refresh for an unsaved/custom provider must remain usable.
        return ""
    return ""


def _parse_live_models(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return payload["data"]
    if isinstance(payload, dict) and isinstance(payload.get("models"), list):
        return payload["models"]
    raise RuntimeError("provider model endpoint returned an unsupported JSON shape")


def _catalog_auto_refresh_due() -> bool:
    """True when the local catalog snapshot is old enough to justify a refresh."""
    _config_path, cache_path, _seed_path, _url = _paths()
    stamp = _mtime(cache_path)
    if stamp is None:
        return True
    return (time.time() - stamp) >= _CATALOG_AUTO_REFRESH_MIN_AGE_MINUTES * 60


def _merge_live_models(
    catalog: dict[str, Any],
    catalog_provider_ids: list[str],
    raw_models: list[Any],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_models:
        if isinstance(raw, str):
            model_id = raw.strip()
            name = model_id
            live_capabilities = _model_capabilities({})
        elif isinstance(raw, dict):
            model_id = str(raw.get("id") or raw.get("model") or raw.get("model_id") or raw.get("name") or "").strip()
            name = str(raw.get("display_name") or raw.get("name") or model_id).strip()
            live_capabilities = _model_capabilities(raw)
        else:
            continue
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        official = None
        official_provider_id = official_model_id = official_match = ""
        # First pass: an exact/explicit alias in the provider selected by the
        # user always wins, even when an owner fallback is also available.
        for catalog_id in catalog_provider_ids:
            official, official_provider_id, official_model_id, official_match = _official_catalog_match(
                catalog, catalog_id, model_id, allow_fallback=False,
            )
            if official is not None:
                break
        # Second pass: if the selected provider does not publish this model,
        # resolve the maker's own record (grok -> xai, Qwen -> Alibaba and the
        # explicit Qwen3.8 aliases), then a unique global record.
        if official is None and catalog_provider_ids:
            official, official_provider_id, official_model_id, official_match = _official_catalog_match(
                catalog, catalog_provider_ids[0], model_id, allow_fallback=True,
            )
        official_capabilities = _model_capabilities(official or {})
        capabilities: dict[str, Any] = {}
        for key in (
            "supports_image", "supports_multimodal", "supports_reasoning",
            "reasoning_efforts", "reasoning_control", "input_modalities",
            "output_modalities", "max_context_tokens", "max_output_tokens",
        ):
            live_value = live_capabilities.get(key)
            official_value = official_capabilities.get(key)
            capabilities[key] = live_value if live_value not in (None, "", []) else official_value
        has_live_metadata = any(
            live_capabilities.get(key) not in (None, "", [])
            for key in capabilities
        )
        items.append({
            "id": model_id,
            "name": name or model_id,
            **capabilities,
            "metadata_provider_id": official_provider_id,
            "metadata_model_id": official_model_id,
            "metadata_match": official_match,
            "metadata_source_url": str((official or {}).get("_source_url") or ""),
            "metadata_source": (
                "provider+official" if has_live_metadata and official is not None
                else "provider" if has_live_metadata
                else "official_publisher_default" if official_match == "publisher_default"
                else "official_catalog" if official is not None
                else "unknown"
            ),
        })
    return items


def _normalise_live_models(
    payload: Any, provider_id: str, catalog_provider_id: str = "",
) -> list[dict[str, Any]]:
    raw_models = _parse_live_models(payload)
    catalog, _source, _updated_at = _load_catalog()
    # A profile ID is user-defined and may differ from the selected OpenCode
    # provider ID.  Prefer the explicit catalog ID, then the saved profile's
    # association, then the profile ID itself.  The matcher still falls back to
    # the publisher owner for models not listed by that provider.
    catalog_provider_ids: list[str] = []
    for value in (catalog_provider_id, _profile_catalog_provider_id(provider_id), provider_id):
        value = str(value or "").strip()
        if value and value.casefold() not in {item.casefold() for item in catalog_provider_ids}:
            catalog_provider_ids.append(value)
    items = _merge_live_models(catalog, catalog_provider_ids, raw_models)
    # A live model that the provider API describes by ID only and that no
    # locally known catalog recognises may already have a maker record online:
    # refresh the official snapshot once, persist it locally, and retry so the
    # next match succeeds without another download.
    if any(item["metadata_source"] == "unknown" for item in items) and _catalog_auto_refresh_due():
        try:
            refresh_catalog()
        except Exception as exc:
            logger.warning("LLM catalog auto refresh failed: %s", exc)
        else:
            catalog, _source, _updated_at = _load_catalog()
            items = _merge_live_models(catalog, catalog_provider_ids, raw_models)
    items.sort(key=lambda item: (item["name"].casefold(), item["id"].casefold()))
    return items


def refresh_provider_models(
    provider_id: str,
    base_url: str,
    api_key: str = "",
    use_saved_api_key: bool = True,
    timeout: int = 30,
    catalog_provider_id: str = "",
) -> dict[str, Any]:
    """Fetch an OpenAI-compatible /models list and persist it per profile."""
    provider_id = _clean_id(provider_id)
    base_url = _clean_url(base_url)
    key = str(api_key or "")
    if not key and use_saved_api_key:
        key = _saved_api_key(provider_id, base_url=base_url)
    endpoint = base_url + "/models"
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    import httpx

    try:
        response = httpx.get(
            endpoint,
            headers=headers,
            timeout=_int(timeout, 30, 5, 120),
            # Never follow cross-host redirects while carrying Bearer credentials.
            follow_redirects=not bool(key),
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as live_exc:
        # Step 1 failed (provider unreachable or HTTP error).  Fall back to the
        # locally cached model list so capabilities still resolve from the
        # official catalog while the provider API is offline; only a provider
        # we know nothing about is a hard error.
        with _LOCK:
            entry = _load_model_cache()["providers"].get(provider_id)
        if not isinstance(entry, dict) or entry.get("base_url") != base_url:
            cached = []
        else:
            cached = entry.get("models") if isinstance(entry.get("models"), list) else []
        cached_ids = [
            str(item.get("id")).strip()
            for item in cached
            if isinstance(item, dict) and str(item.get("id") or "").strip()
        ]
        if not cached_ids:
            if isinstance(live_exc, httpx.HTTPStatusError):
                status = live_exc.response.status_code
                hint = "; a valid API Key may be required" if status in (401, 403) else ""
                raise RuntimeError(f"provider model refresh failed: HTTP {status}{hint}") from live_exc
            raise RuntimeError(f"provider model refresh failed: {live_exc}") from live_exc
        payload = {"data": [{"id": model_id} for model_id in cached_ids]}
        models = _normalise_live_models(payload, provider_id, catalog_provider_id)
        updated_at = datetime.now(timezone.utc).isoformat()
        with _LOCK:
            document = _load_model_cache()
            document["providers"][provider_id] = {
                "base_url": base_url,
                "updated_at": updated_at,
                "models": models,
            }
            _write_model_cache(document)
        return {
            "provider_id": provider_id,
            "base_url": base_url,
            "models_url": endpoint,
            "source": "offline_cache",
            "live_error": str(live_exc),
            "updated_at": updated_at,
            "auth_used": bool(key),
            "cached": True,
            "models": models,
        }

    models = _normalise_live_models(payload, provider_id, catalog_provider_id)
    updated_at = datetime.now(timezone.utc).isoformat()
    with _LOCK:
        document = _load_model_cache()
        document["providers"][provider_id] = {
            "base_url": base_url,
            "updated_at": updated_at,
            "models": models,
        }
        _write_model_cache(document)
    return {
        "provider_id": provider_id,
        "base_url": base_url,
        "models_url": endpoint,
        "source": "live",
        "updated_at": updated_at,
        "auth_used": bool(key),
        "cached": True,
        "models": models,
    }


def refresh_catalog() -> dict[str, Any]:
    """Download the official catalog only when an explicit UI request asks for it."""
    _config_path, cache_path, _seed_path, url = _paths()
    import httpx

    try:
        response = httpx.get(url, timeout=30, follow_redirects=True)
        response.raise_for_status()
        catalog = response.json()
    except Exception as exc:
        raise RuntimeError(f"official catalog refresh failed: {exc}") from exc
    if not isinstance(catalog, dict) or not _looks_like_catalog(catalog):
        raise RuntimeError("official catalog has an unsupported JSON shape")
    parent = os.path.dirname(cache_path)
    os.makedirs(parent, exist_ok=True)
    temporary = f"{cache_path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(catalog, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, cache_path)
    finally:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError:
            pass
    with _LOCK:
        _CATALOG_CACHE.pop(cache_path, None)
    return get_catalog_summary()


def reset_caches_for_tests() -> None:
    """Clear file metadata caches after tests monkeypatch config paths."""
    global _DOC_MIGRATED
    with _LOCK:
        _DOC_CACHE.clear()
        _CATALOG_CACHE.clear()
    _DOC_MIGRATED = False
