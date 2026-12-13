"""Regression coverage for unified LLM provider profiles and catalog handling."""
import json
import asyncio
from pathlib import Path


def _configure_paths(tmp_path, monkeypatch):
    import config
    from services import llm_provider_registry as registry

    monkeypatch.setattr(config, "LLM_PROVIDER_CONFIG_PATH", str(tmp_path / "providers.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_GLOBAL_CONFIG_PATH", str(tmp_path / "providers.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_CATALOG_CACHE_PATH", str(tmp_path / "catalog-cache.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_MODEL_CACHE_PATH", str(tmp_path / "models-cache.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_CATALOG_SEED_PATH", str(tmp_path / "api.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_CATALOG_URL", "https://catalog.example/api.json")
    registry.reset_caches_for_tests()
    return config, registry


def _provider(provider_id, model="vision-model"):
    return {
        "id": provider_id,
        "name": provider_id.upper(),
        "api_type": "openai_compatible",
        "base_url": "https://provider.example/v1",
        "api_key": "secret-key-1234",
        "model": model,
        "reasoning_effort": "high",
        "thinking_adapter": "openai_reasoning_effort",
        "thinking_budget": 4096,
        "max_tokens": 4096,
        "temperature": 0.2,
        "max_image_size": 1024,
        "concurrency": 2,
        "timeout": 45,
        "video_timeout": 90,
    }


def test_private_profiles_select_active_runtime_and_redact_keys(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)

    created = registry.upsert_provider(_provider("provider-a"))
    assert created["id"] == "provider-a"
    assert "api_key" not in created
    assert created["api_key_hint"] == "••••1234"

    registry.upsert_provider(_provider("provider-b", model="vision-b"))
    registry.set_active_provider("provider-b")
    runtime = registry.get_active_runtime()
    assert (runtime.provider_id, runtime.model, runtime.max_image_size) == (
        "provider-b", "vision-b", 1024,
    )
    assert runtime.request_options() == {"reasoning_effort": "high"}
    assert runtime.thinking_budget == 4096

    public = registry.get_public_configuration()
    assert public["active_provider_id"] == "provider-b"
    assert all("api_key" not in item for item in public["providers"])
    private_json = json.loads((tmp_path / "providers.json").read_text(encoding="utf-8"))
    assert private_json["providers"][0]["api_key"] == "secret-key-1234"

    after_delete = registry.delete_provider("provider-b")
    assert after_delete["active_provider_id"] == "provider-a"


def test_legacy_environment_fallback_is_public_and_redacted(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)

    public = registry.get_public_configuration()

    assert public["active_provider_id"] == "legacy-env"
    assert public["legacy_environment_fallback"] is True
    assert len(public["providers"]) == 1
    provider = public["providers"][0]
    assert provider["id"] == "legacy-env"
    assert provider["catalog_provider_id"] == ""
    assert provider["source"] == "environment"
    assert "api_key" not in provider


def test_catalog_seed_filters_to_vision_models(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    seed = {
        "openai": {
            "id": "openai",
            "name": "OpenAI",
            "npm": "@ai-sdk/openai",
            "api": "https://catalog-openai.example/v1",
            "env": ["OPENAI_API_KEY"],
            "models": {
                "vision": {
                    "id": "vision",
                    "name": "Vision",
                    "reasoning": True,
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                    "limit": {"context": 1000, "output": 100},
                },
                "text": {
                    "id": "text",
                    "name": "Text",
                    "reasoning": False,
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
            },
        }
    }
    Path(_config.LLM_PROVIDER_CATALOG_SEED_PATH).write_text(
        json.dumps(seed), encoding="utf-8"
    )
    registry.reset_caches_for_tests()

    summary = registry.get_catalog_summary()
    assert summary["source"] == "seed"
    assert summary["providers"] == [{
        "id": "openai", "name": "OpenAI", "npm": "@ai-sdk/openai",
        "documentation": "", "base_url": "https://catalog-openai.example/v1",
        "api_key_names": ["OPENAI_API_KEY"], "model_count": 2, "vision_model_count": 1,
        "transport": "openai_compatible",
    }]
    models = registry.get_catalog_models("openai")
    assert [model["id"] for model in models["models"]] == ["vision"]
    assert models["models"][0]["supports_reasoning"] is True
    template = registry.catalog_provider_template("openai")
    assert template["base_url"] == "https://catalog-openai.example/v1"
    assert template["model"] == "vision"


def test_live_model_refresh_without_key_is_persisted_locally(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"id": "vision-public", "name": "Vision Public"}, "text-public"]}

    import httpx
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, headers, timeout, follow_redirects: calls.append(
            (url, headers, timeout, follow_redirects)
        ) or Response(),
    )

    result = registry.refresh_provider_models(
        "public-provider", "http://127.0.0.1:8765/v1", use_saved_api_key=False
    )

    assert result["auth_used"] is False
    assert result["cached"] is True
    assert [item["id"] for item in result["models"]] == ["text-public", "vision-public"]
    assert calls[0][0] == "http://127.0.0.1:8765/v1/models"
    assert "Authorization" not in calls[0][1]
    cached = registry.get_cached_provider_models(
        "public-provider", "http://127.0.0.1:8765/v1"
    )
    assert cached["source"] == "local_cache"
    assert len(cached["models"]) == 2
    assert Path(config.LLM_PROVIDER_MODEL_CACHE_PATH).is_file()


def test_live_model_refresh_uses_typed_or_saved_key_without_caching_secret(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("secure-provider"))
    authorizations = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"id": "secure-vision", "input_modalities": ["text", "image"]}]}

    import httpx

    def fake_get(url, headers, timeout, follow_redirects):
        authorizations.append(headers.get("Authorization"))
        return Response()

    monkeypatch.setattr(httpx, "get", fake_get)
    saved = registry.refresh_provider_models(
        "secure-provider", "https://provider.example/v1", use_saved_api_key=True
    )
    typed = registry.refresh_provider_models(
        "secure-provider", "https://provider.example/v1", api_key="typed-key-5678"
    )

    assert saved["auth_used"] is True and typed["auth_used"] is True
    assert authorizations == ["Bearer secret-key-1234", "Bearer typed-key-5678"]
    assert typed["models"][0]["supports_image"] is True
    cache_text = Path(config.LLM_PROVIDER_MODEL_CACHE_PATH).read_text(encoding="utf-8")
    assert "secret-key-1234" not in cache_text
    assert "typed-key-5678" not in cache_text


def test_live_model_capabilities_merge_provider_and_official_metadata(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    Path(config.LLM_PROVIDER_CATALOG_SEED_PATH).write_text(json.dumps({
        "cap-provider": {
            "id": "cap-provider",
            "name": "Capability Provider",
            "models": {
                "merged-model": {
                    "id": "merged-model",
                    "name": "Merged Model",
                    "reasoning": True,
                    "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high"]}],
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                    "limit": {"context": 128000, "output": 16000},
                },
                "official-only": {
                    "id": "official-only",
                    "name": "Official Only",
                    "reasoning": True,
                    "reasoning_options": [{"type": "toggle"}],
                    "modalities": {"input": ["text"], "output": ["text"]},
                    "limit": {"context": 64000, "output": 8000},
                },
            },
        }
    }), encoding="utf-8")
    registry.reset_caches_for_tests()

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [
                {
                    "id": "merged-model",
                    "input_modalities": ["text", "image", "audio"],
                    "output_modalities": ["text", "audio"],
                    "context_window": 256000,
                    "max_output_tokens": 32000,
                    "supports_reasoning": True,
                    "supported_reasoning_efforts": ["minimal", "high"],
                },
                {"id": "official-only"},
                {"id": "unknown-model"},
            ]}

    import httpx
    monkeypatch.setattr(
        httpx, "get", lambda url, headers, timeout, follow_redirects: Response()
    )

    result = registry.refresh_provider_models(
        "cap-provider", "https://capability.example/v1", use_saved_api_key=False
    )
    models = {item["id"]: item for item in result["models"]}

    merged = models["merged-model"]
    assert merged["max_context_tokens"] == 256000
    assert merged["max_output_tokens"] == 32000
    assert merged["input_modalities"] == ["text", "image", "audio"]
    assert merged["output_modalities"] == ["text", "audio"]
    assert merged["supports_image"] is True
    assert merged["supports_multimodal"] is True
    assert merged["supports_reasoning"] is True
    assert merged["reasoning_efforts"] == ["minimal", "high"]
    assert merged["metadata_source"] == "provider+official"

    official = models["official-only"]
    assert official["max_context_tokens"] == 64000
    assert official["max_output_tokens"] == 8000
    assert official["supports_multimodal"] is False
    assert official["reasoning_efforts"] == ["off", "on"]
    assert official["reasoning_control"] == "toggle"
    assert official["metadata_source"] == "official_catalog"

    unknown = models["unknown-model"]
    assert unknown["supports_image"] is None
    assert unknown["max_context_tokens"] is None
    assert unknown["metadata_source"] == "unknown"

    cached = json.loads(Path(config.LLM_PROVIDER_MODEL_CACHE_PATH).read_text(encoding="utf-8"))
    assert cached["providers"]["cap-provider"]["models"] == result["models"]


def test_live_qwen_model_matches_owner_catalog_without_publisher_prefix(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    Path(config.LLM_PROVIDER_CATALOG_SEED_PATH).write_text(json.dumps({
        "modelscope": {
            "id": "modelscope",
            "name": "ModelScope",
            "models": {},
        },
        "alibaba": {
            "id": "alibaba",
            "name": "Alibaba",
            "models": {
                "qwen3.5-35b-a3b": {
                    "id": "qwen3.5-35b-a3b",
                    "family": "qwen",
                    "reasoning": True,
                    "reasoning_options": [
                        {"type": "toggle"},
                        {"type": "budget_tokens"},
                    ],
                    "modalities": {
                        "input": ["text", "image", "video", "audio"],
                        "output": ["text"],
                    },
                    "limit": {"context": 262144, "output": 65536},
                },
                "qwen3.5-35b-a3b-thinking": {
                    "id": "qwen3.5-35b-a3b-thinking",
                    "limit": {"context": 1, "output": 1},
                },
            },
        },
        "gateway": {
            "id": "gateway",
            "models": {
                "Qwen/Qwen3.5-35B-A3B": {
                    "id": "Qwen/Qwen3.5-35B-A3B",
                    "modalities": {"input": ["text"], "output": ["text"]},
                    "limit": {"context": 131072, "output": 32768},
                },
            },
        },
    }), encoding="utf-8")
    registry.reset_caches_for_tests()

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [
                {"id": "Qwen/Qwen3.5-35B-A3B"},
                {"id": "Qwen/Qwen3.5-35B-A3B-Experimental"},
            ]}

    import httpx
    monkeypatch.setattr(
        httpx, "get", lambda url, headers, timeout, follow_redirects: Response()
    )

    result = registry.refresh_provider_models(
        "modelscope", "https://api-inference.modelscope.cn/v1",
        use_saved_api_key=False,
    )
    models = {item["id"]: item for item in result["models"]}

    matched = models["Qwen/Qwen3.5-35B-A3B"]
    assert matched["max_context_tokens"] == 262144
    assert matched["max_output_tokens"] == 65536
    assert matched["input_modalities"] == ["text", "image", "video", "audio"]
    assert matched["output_modalities"] == ["text"]
    assert matched["supports_multimodal"] is True
    assert matched["supports_reasoning"] is True
    assert matched["reasoning_control"] == "toggle"
    assert matched["metadata_source"] == "official_catalog"
    assert matched["metadata_provider_id"] == "alibaba"
    assert matched["metadata_model_id"] == "qwen3.5-35b-a3b"
    assert matched["metadata_match"] == "publisher_alias"

    near_name = models["Qwen/Qwen3.5-35B-A3B-Experimental"]
    assert near_name["metadata_source"] == "unknown"
    assert near_name["max_context_tokens"] is None


def test_qwen38_canonical_identity_resolves_duplicate_gateway_records_and_flash_alias(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    Path(config.LLM_PROVIDER_CATALOG_SEED_PATH).write_text(json.dumps({
        "modelscope": {"id": "modelscope", "name": "ModelScope", "models": {}},
        # Other gateways intentionally publish different serving limits for the
        # same checkpoint.  The selected ModelScope provider has no record, so
        # the resolver must use the explicit Alibaba publisher default rather
        # than picking one of these gateways.
        "huggingface": {
            "id": "huggingface", "name": "Hugging Face", "models": {
                "Qwen/Qwen3.8-27B": {
                    "id": "Qwen/Qwen3.8-27B", "family": "qwen", "reasoning": True,
                    "reasoning_options": [{"type": "effort", "values": ["none", "low", "medium", "xhigh"]}],
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                    "limit": {"context": 262144, "output": 32768},
                },
            },
        },
        "gateway-a": {"id": "gateway-a", "models": {
            "qwen/qwen3.8-27b": {
                "id": "qwen/qwen3.8-27b", "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": 1000000, "output": 131072},
            },
        }},
        # Qwen's public Flash-Next name is served as qwen3.8-flash.
        "nano-gpt": {"id": "nano-gpt", "models": {
            "alibaba/qwen3.8-flash": {
                "id": "alibaba/qwen3.8-flash", "family": "qwen", "reasoning": True,
                "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
                "limit": {"context": 991808, "output": 131072},
            },
        }},
        "gateway-b": {"id": "gateway-b", "models": {
            "qwen/qwen3.8-flash": {
                "id": "qwen/qwen3.8-flash", "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": 1000000, "output": 131072},
            },
        }},
    }), encoding="utf-8")
    registry.reset_caches_for_tests()

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [
                {"id": "Qwen/Qwen3.8-27B"},
                {"id": "Qwen/Qwen3.8-Flash-Next"},
                {"id": "Qwen/Qwen3.8-27B-TEE"},
            ]}

    import httpx
    monkeypatch.setattr(
        httpx, "get", lambda url, headers, timeout, follow_redirects: Response()
    )

    result = registry.refresh_provider_models(
        "modelscope", "https://api-inference.modelscope.cn/v1", use_saved_api_key=False,
    )
    models = {item["id"]: item for item in result["models"]}

    base = models["Qwen/Qwen3.8-27B"]
    assert base["metadata_provider_id"] == "alibaba"
    assert base["metadata_model_id"] == "qwen3.8-27b"
    assert base["metadata_match"] == "publisher_default"
    assert base["max_context_tokens"] == 262144
    assert base["max_output_tokens"] == 32768
    assert base["supports_multimodal"] is True
    assert base["supports_reasoning"] is True
    assert base["input_modalities"] == ["text", "image", "video"]
    assert base["metadata_source"] == "official_publisher_default"

    flash = models["Qwen/Qwen3.8-Flash-Next"]
    assert flash["metadata_provider_id"] == "alibaba"
    assert flash["metadata_model_id"] == "qwen3.8-flash"
    assert flash["metadata_match"] == "publisher_default"
    assert flash["input_modalities"] == ["text", "image", "video"]
    assert flash["metadata_source"] == "official_publisher_default"

    # A suffix variant is a different model and must not inherit the base
    # model's limits merely because it starts with the same string.
    assert models["Qwen/Qwen3.8-27B-TEE"]["metadata_source"] == "unknown"


def test_refresh_uses_saved_catalog_provider_before_publisher_fallback(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    Path(config.LLM_PROVIDER_CATALOG_SEED_PATH).write_text(json.dumps({
        "profile-alias": {"id": "profile-alias", "models": {}},
        # The user-facing profile ID can itself be a catalog provider when a
        # custom display/alias ID was supplied.  This record must win before
        # the publisher fallback below.
        "local-modelscope": {"id": "local-modelscope", "models": {
            "qwen3.8-27b": {
                "id": "qwen3.8-27b", "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": 123456, "output": 12345},
            },
        }},
        "alibaba": {"id": "alibaba", "models": {
            "qwen3.8-27b": {
                "id": "qwen3.8-27b", "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
                "limit": {"context": 262144, "output": 32768},
            },
        }},
    }), encoding="utf-8")
    registry.reset_caches_for_tests()
    registry.upsert_provider({
        **_provider("local-modelscope", model="Qwen/Qwen3.8-27B"),
        "catalog_provider_id": "profile-alias",
    })

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"id": "Qwen/Qwen3.8-27B"}]}

    import httpx
    monkeypatch.setattr(
        httpx, "get", lambda url, headers, timeout, follow_redirects: Response()
    )
    result = registry.refresh_provider_models(
        "local-modelscope", "https://provider.example/v1", use_saved_api_key=False,
    )
    model = result["models"][0]
    assert model["metadata_provider_id"] == "local-modelscope"
    assert model["max_context_tokens"] == 123456
    assert model["max_output_tokens"] == 12345


def test_explicit_catalog_refresh_replaces_cache(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    catalog = {
        "custom": {
            "id": "custom", "name": "Custom", "npm": "@ai-sdk/openai-compatible",
            "models": {},
        }
    }

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return catalog

    import httpx
    monkeypatch.setattr(httpx, "get", lambda url, timeout, follow_redirects: Response())

    result = registry.refresh_catalog()
    assert result["source"] == "cache"
    assert result["providers"][0]["id"] == "custom"
    assert Path(config.LLM_PROVIDER_CATALOG_CACHE_PATH).is_file()


def test_runtime_payload_uses_profile_not_module_globals():
    from services.llm_description import _call_llm_sync
    from services.llm_provider_registry import LLMRuntimeConfig

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{"message": {"content": "这是一段足够长的图片描述。"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15},
            }

    class Client:
        def __init__(self):
            self.calls = []

        def post(self, url, json, headers):
            self.calls.append((url, json, headers))
            return Response()

    runtime = LLMRuntimeConfig(
        provider_id="profile-a", provider_name="Profile A", api_type="openai_compatible",
        base_url="https://provider.example/v1", api_key="key-1234", model="vision-a",
        reasoning_effort="high", thinking_adapter="openai_reasoning_effort",
        max_tokens=123, temperature=0.1, max_image_size=1024, concurrency=1,
        timeout=20, video_timeout=30,
    )
    client = Client()
    content, usage = _call_llm_sync("ZmFrZQ==", client=client, runtime=runtime)
    url, payload, headers = client.calls[0]
    assert content.startswith("这是一段")
    assert url == "https://provider.example/v1/chat/completions"
    assert payload["model"] == "vision-a"
    assert payload["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in payload
    assert headers == {"Authorization": "Bearer key-1234"}
    assert usage["model"] == "profile-a/vision-a"


def test_multimodal_request_retries_provider_rate_limit(monkeypatch):
    import httpx
    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
    responses = [
        httpx.Response(429, headers={"Retry-After": "0.25"}, request=request),
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "这是一段重试成功后的有效图片描述。"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15},
            },
            request=request,
        ),
    ]

    class Client:
        def __init__(self):
            self.calls = 0

        def post(self, *_args, **_kwargs):
            response = responses[self.calls]
            self.calls += 1
            return response

    sleeps = []
    monkeypatch.setattr(llm_description.time, "sleep", sleeps.append)
    runtime = LLMRuntimeConfig(
        provider_id="rate-limited", provider_name="Rate Limited",
        api_type="openai_compatible", base_url="https://provider.example/v1",
        api_key="secret", model="vision-model", reasoning_effort="off",
        thinking_adapter="none", max_tokens=64, temperature=0.1,
        max_image_size=1024, concurrency=4, timeout=20, video_timeout=30,
    )
    client = Client()

    content, usage = llm_description._call_llm_sync(
        "ZmFrZQ==", client=client, runtime=runtime,
    )

    assert content.startswith("这是一段重试成功")
    assert usage["total_tokens"] == 15
    assert client.calls == 2
    assert sleeps == [0.25]


def test_selected_batch_progress_keeps_selected_scope(monkeypatch):
    from services.llm_description import BatchDescriptionGenerator

    generator = BatchDescriptionGenerator()
    monkeypatch.setattr(generator, "_get_db_counts", lambda: (3977, 7, 19517))
    assert generator._prepare_start([3281, 3280]) is True
    generator.total_files = 2
    generator.already_done = 0
    generator.total = 2

    progress = generator.progress

    assert progress["total_files"] == 2
    assert progress["already_done"] == 0
    assert progress["total"] == 2
    assert progress["db_total_tokens"] == 19517


def test_qwen_runtime_uses_top_level_thinking_budget_and_off_switch():
    from services.llm_description import _request_payload
    from services.llm_provider_registry import LLMRuntimeConfig

    runtime = LLMRuntimeConfig(
        provider_id="modelscope", provider_name="ModelScope",
        api_type="openai_compatible", base_url="https://provider.example/v1",
        api_key="secret", model="Qwen/Qwen3-30B-A3B-Thinking-2507",
        reasoning_effort="on", thinking_adapter="qwen_enable_thinking",
        thinking_budget=8192,
    )
    payload = _request_payload(runtime, [{"role": "user", "content": "test"}])

    assert payload["enable_thinking"] is True
    assert payload["thinking_budget"] == 8192
    assert "chat_template_kwargs" not in payload

    disabled = LLMRuntimeConfig(
        **{**runtime.__dict__, "reasoning_effort": "off"}
    )
    assert disabled.request_options() == {"enable_thinking": False}


def test_multimodal_probe_preview_uses_saved_key_without_writing_profile(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("secure-provider"))
    before = Path(config.LLM_PROVIDER_CONFIG_PATH).read_bytes()

    runtime = registry.preview_runtime({
        **_provider("secure-provider", model="new-vision"),
        "api_key": "",
        "reasoning_effort": "off",
    })

    assert runtime.model == "new-vision"
    assert runtime.api_key == "secret-key-1234"
    assert Path(config.LLM_PROVIDER_CONFIG_PATH).read_bytes() == before


def test_multimodal_probe_sends_one_image_and_requires_a_visually_correct_answer():
    from services.llm_description import test_llm_multimodal_capability
    from services.llm_provider_registry import LLMRuntimeConfig

    class Response:
        status_code = 200

        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{"message": {"content": self.content}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
            }

    class Client:
        def __init__(self):
            self.calls = []

        def post(self, url, json, headers):
            self.calls.append((url, json, headers))
            return Response("yellow triangle")

    runtime = LLMRuntimeConfig(
        provider_id="modelscope", provider_name="ModelScope",
        api_type="openai_compatible", base_url="https://provider.example/v1",
        api_key="secret-key", model="Qwen/Qwen3.5-VL",
        reasoning_effort="on", thinking_adapter="qwen_enable_thinking",
        thinking_budget=8192,
    )
    client = Client()
    result = test_llm_multimodal_capability(runtime, client=client)

    assert result["ok"] is True
    assert result["test"]["ok"] is True
    assert result["reasoning_forced_off"] is True
    assert result["max_tokens"] == 512
    assert "api_key" not in result
    assert len(client.calls) == 1

    first_url, first_payload, first_headers = client.calls[0]
    assert first_url == "https://provider.example/v1/chat/completions"
    assert first_payload["model"] == "Qwen/Qwen3.5-VL"
    assert first_payload["enable_thinking"] is False
    assert "thinking_budget" not in first_payload
    assert first_payload["max_tokens"] == 512
    first_content = first_payload["messages"][0]["content"]
    assert [item["type"] for item in first_content] == ["image_url", "text"]
    assert first_content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert first_headers == {"Authorization": "Bearer secret-key"}


def test_description_persistence_skips_optional_sidecar_when_directory_is_empty(monkeypatch):
    from services import llm_description

    monkeypatch.setattr(llm_description, "DESCRIPTION_DIR", "")
    monkeypatch.setattr(
        llm_description.os,
        "makedirs",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("empty sidecar path must not be created")
        ),
    )

    assert llm_description.save_description_to_file(
        "sample.jpg", "有效描述内容", relative_path="folder/sample.jpg"
    ) == ""


def test_provider_route_creates_and_redacts_profile(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    from routes.llm_providers import ProviderRequest, create_provider, get_providers

    result = asyncio.run(create_provider(ProviderRequest(**_provider("route-provider"))))
    assert result["id"] == "route-provider"
    public = asyncio.run(get_providers())
    assert public["active_provider_id"] == "route-provider"
    assert public["providers"][0]["has_api_key"] is True
    assert "api_key" not in public["providers"][0]
    registry.reset_caches_for_tests()


def test_multimodal_probe_route_uses_saved_key_without_returning_it(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("route-visual"))
    from services import llm_description
    from routes.llm_providers import ProviderRequest, test_provider_multimodal_capability

    captured = {}

    def fake_probe(runtime):
        captured["runtime"] = runtime
        return {
            "ok": True,
            "provider_id": runtime.provider_id,
            "model": runtime.model,
            "test": {"ok": True},
        }

    monkeypatch.setattr(llm_description, "test_llm_multimodal_capability", fake_probe)
    values = {**_provider("route-visual"), "api_key": ""}
    result = asyncio.run(test_provider_multimodal_capability(ProviderRequest(**values)))

    assert captured["runtime"].api_key == "secret-key-1234"
    assert result["credential_source"] == "saved"
    assert "api_key" not in result


def test_cli_and_web_batch_forward_configured_provider():
    import cli
    from routes.cli_tasks import _task_argv

    args = cli.build_parser().parse_args([
        "task", "caption", "--llm-provider", "provider-a",
    ])
    assert args.llm_provider == "provider-a"
    assert _task_argv("caption", {"provider_id": "provider-a"}) == [
        "task", "caption", "--llm-provider", "provider-a",
    ]


def test_ondemand_pipeline_does_not_queue_llm_work():
    from services import ondemand_pipeline

    status = ondemand_pipeline.get_queue_status()
    assert status["llm_mode"] == "explicit_only"


def test_all_explicit_description_paths_use_the_shared_core():
    route = Path("routes/description.py").read_text(encoding="utf-8")
    convergence = Path("services/converge_run.py").read_text(encoding="utf-8")
    batch = Path("services/llm_description.py").read_text(encoding="utf-8")
    assert "generate_and_store_description" in route
    assert "generate_single_description" in convergence
    assert "persist_description" in convergence
    assert "persist_description(" in batch


def _seed_maker_catalog(config, registry):
    """xAI owns grok-4.6; a reseller also lists it under a namespaced ID."""
    Path(config.LLM_PROVIDER_CATALOG_SEED_PATH).write_text(json.dumps({
        "xai": {
            "id": "xai",
            "name": "xAI",
            "models": {
                "grok-4.6": {
                    "id": "grok-4.6",
                    "name": "Grok 4.6",
                    "reasoning": True,
                    "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high", "xhigh"]}],
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                    "limit": {"context": 275000, "output": 32000},
                },
            },
        },
        "nano-gpt": {
            "id": "nano-gpt",
            "name": "NanoGPT",
            "models": {
                "x-ai/grok-4.6": {
                    "id": "x-ai/grok-4.6",
                    "name": "Grok 4.6 (reseller)",
                    "limit": {"context": 1000, "output": 100},
                },
            },
        },
    }), encoding="utf-8")
    registry.reset_caches_for_tests()


def _fake_models_response(payload):
    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return payload

    return Response()


def test_live_bare_model_ids_match_maker_catalog_case_insensitively(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    _seed_maker_catalog(config, registry)

    import httpx
    monkeypatch.setattr(httpx, "get", lambda url, headers, timeout, follow_redirects: _fake_models_response(
        {"data": [{"id": "GROK 4.6"}, {"id": "grok4.6"}, {"id": "xai/GROK-4.6"}]}
    ))

    result = registry.refresh_provider_models(
        "custom-provider", "https://gateway.example/v1", use_saved_api_key=False
    )
    models = {item["id"]: item for item in result["models"]}
    assert set(models) == {"GROK 4.6", "grok4.6", "xai/GROK-4.6"}
    for model in models.values():
        # The maker's own xAI record wins over the reseller entry.
        assert model["metadata_provider_id"] == "xai"
        assert model["metadata_model_id"] == "grok-4.6"
        assert model["max_context_tokens"] == 275000
        assert model["max_output_tokens"] == 32000
        assert model["supports_image"] is True
        assert model["supports_multimodal"] is True
        assert model["reasoning_efforts"] == ["low", "medium", "high", "xhigh"]
        assert model["metadata_source"] == "official_catalog"


def test_near_miss_model_ids_stay_unknown_and_offline_refresh_fails_soft(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    _seed_maker_catalog(config, registry)

    refreshed = []
    def _offline_refresh():
        refreshed.append(1)
        raise RuntimeError("catalog endpoint unreachable")

    monkeypatch.setattr(registry, "refresh_catalog", _offline_refresh)
    import httpx
    monkeypatch.setattr(httpx, "get", lambda url, headers, timeout, follow_redirects: _fake_models_response(
        {"data": [{"id": "grok-46"}, {"id": "grok-4"}]}
    ))

    result = registry.refresh_provider_models(
        "custom-provider", "https://gateway.example/v1", use_saved_api_key=False
    )
    models = {item["id"]: item for item in result["models"]}
    # Dots are significant: grok-46/grok-4 are different identities, never
    # matched onto grok-4.6.
    for model in models.values():
        assert model["metadata_source"] == "unknown"
        assert model["max_context_tokens"] is None
    assert refreshed == [1]


def test_unmatched_models_trigger_one_catalog_auto_refresh(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)
    Path(config.LLM_PROVIDER_CATALOG_SEED_PATH).write_text(json.dumps({
        "cap-provider": {
            "id": "cap-provider",
            "name": "Capability Provider",
            "models": {"other-model": {"id": "other-model"}},
        },
    }), encoding="utf-8")
    registry.reset_caches_for_tests()

    refreshed = []
    def _fake_refresh():
        refreshed.append(1)
        Path(config.LLM_PROVIDER_CATALOG_CACHE_PATH).write_text(json.dumps({
            "xai": {
                "id": "xai",
                "name": "xAI",
                "models": {
                    "grok-5": {
                        "id": "grok-5",
                        "name": "Grok 5",
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 1000000, "output": 64000},
                    },
                },
            },
        }), encoding="utf-8")
        registry.reset_caches_for_tests()
        return registry.get_catalog_summary()

    monkeypatch.setattr(registry, "refresh_catalog", _fake_refresh)
    import httpx
    monkeypatch.setattr(httpx, "get", lambda url, headers, timeout, follow_redirects: _fake_models_response(
        {"data": [{"id": "grok-5"}]}
    ))

    result = registry.refresh_provider_models(
        "custom-provider", "https://gateway.example/v1", use_saved_api_key=False
    )
    assert refreshed == [1]
    model = result["models"][0]
    assert model["metadata_provider_id"] == "xai"
    assert model["max_context_tokens"] == 1000000
    assert model["supports_image"] is True
    assert model["metadata_source"] == "official_catalog"

    # The refreshed snapshot is persisted locally: a second run matches from
    # cache and does not download the catalog again within the TTL window.
    result2 = registry.refresh_provider_models(
        "custom-provider", "https://gateway.example/v1", use_saved_api_key=False
    )
    assert refreshed == [1]
    assert result2["models"][0]["metadata_provider_id"] == "xai"


def test_any_provider_api_failure_falls_back_to_cached_models(tmp_path, monkeypatch):
    """Step-1 failure of ANY kind (refused/timeout/HTTP) must not abort: the
    cached model list is re-matched against the official catalog instead."""
    config, registry = _configure_paths(tmp_path, monkeypatch)
    _seed_maker_catalog(config, registry)
    Path(config.LLM_PROVIDER_MODEL_CACHE_PATH).write_text(json.dumps({
        "schema_version": 1,
        "providers": {"custom-provider": {
            "base_url": "https://gateway.example/v1",
            "updated_at": "2026-08-29T00:00:00+00:00",
            "models": [{"id": "grok-4.6"}],
        }},
    }), encoding="utf-8")
    registry.reset_caches_for_tests()

    import httpx
    monkeypatch.setattr(httpx, "get", lambda url, headers, timeout, follow_redirects: (
        (_ for _ in ()).throw(httpx.ConnectError("connection refused"))
    ))

    result = registry.refresh_provider_models(
        "custom-provider", "https://gateway.example/v1", use_saved_api_key=False
    )
    assert result["source"] == "offline_cache"
    model = result["models"][0]
    assert model["id"] == "grok-4.6"
    assert model["metadata_provider_id"] == "xai"
    assert model["max_context_tokens"] == 275000
    assert model["metadata_source"] == "official_catalog"
    cached = json.loads(Path(config.LLM_PROVIDER_MODEL_CACHE_PATH).read_text(encoding="utf-8"))
    assert cached["providers"]["custom-provider"]["models"][0]["max_context_tokens"] == 275000


def test_offline_provider_without_any_cached_models_reports_error(tmp_path, monkeypatch):
    import httpx
    import pytest

    config, registry = _configure_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(httpx, "get", lambda url, headers, timeout, follow_redirects: (
        (_ for _ in ()).throw(httpx.ConnectError("connection refused"))
    ))
    with pytest.raises(RuntimeError):
        registry.refresh_provider_models(
            "custom-provider", "https://gateway.example/v1", use_saved_api_key=False
        )


def test_concurrency_supports_up_to_64(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    provider = _provider("provider-a")
    provider["concurrency"] = 64
    created = registry.upsert_provider(provider)
    assert created["concurrency"] == 64
    provider["concurrency"] = 999
    clamped = registry.upsert_provider(provider)
    assert clamped["concurrency"] == 64


def test_provider_config_is_independent_across_libraries(tmp_path, monkeypatch):
    """I-0541: 配置按图库完全独立——提供商/当前模型/提示词互不影响。"""
    config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("lib-a-provider"))
    registry.set_active_provider("lib-a-provider")
    registry.set_prompts({"description_prompt": "库A提示词"})

    # 模拟另一个已初始化的图库：每库路径独立（哨兵已建）→ 看不到库A的任何配置
    other = tmp_path / "other-library.json"
    other.write_text("{}", encoding="utf-8")
    Path(str(other) + ".seeded").write_text("seeded\n", encoding="utf-8")
    monkeypatch.setattr(config, "LLM_PROVIDER_CONFIG_PATH", str(other))
    registry.reset_caches_for_tests()
    runtime = registry.get_active_runtime()
    assert runtime.provider_id != "lib-a-provider"
    assert runtime.description_prompt == ""
    assert registry.get_public_configuration()["config_path"] == config.LLM_PROVIDER_CONFIG_PATH


def test_stale_profile_config_seeded_once_from_global(tmp_path, monkeypatch):
    """I-0541: 首次加载用全局文件种子覆盖过期副本并建哨兵；此后用户编辑永不回滚。"""
    import config
    from services import llm_provider_registry as registry

    global_path = tmp_path / "global-providers.json"
    monkeypatch.setattr(config, "LLM_PROVIDER_GLOBAL_CONFIG_PATH", str(global_path))
    profile_path = tmp_path / "stale-library.json"
    profile_path.write_text(json.dumps({
        "schema_version": 1,
        "active_provider_id": "old-provider",
        "providers": [_provider("old-provider")],
    }), encoding="utf-8")
    global_path.write_text(json.dumps({
        "schema_version": 1,
        "active_provider_id": "fresh-provider",
        "providers": [_provider("fresh-provider")],
        "prompts": {"description_prompt": "种子提示词", "video_description_prompt": ""},
    }), encoding="utf-8")
    monkeypatch.setattr(config, "LLM_PROVIDER_CONFIG_PATH", str(profile_path))
    registry.reset_caches_for_tests()

    runtime = registry.get_active_runtime()
    # 过期的每库旧副本被当前全局内容覆盖
    assert runtime.provider_id == "fresh-provider"
    assert runtime.description_prompt == "种子提示词"
    assert Path(str(profile_path) + ".seeded").exists()

    # 用户此后修改本库配置；模拟进程重启（缓存+标记复位）也不被全局覆盖
    registry.upsert_provider(_provider("user-provider"))
    registry.set_active_provider("user-provider")
    registry.set_prompts({"description_prompt": "用户改过"})
    registry.reset_caches_for_tests()
    runtime = registry.get_active_runtime()
    assert runtime.provider_id == "user-provider"
    assert runtime.description_prompt == "用户改过"


def test_fresh_library_seeded_from_global(tmp_path, monkeypatch):
    """I-0541: 全新库（无每库文件）首次加载从全局种子；全局缺失时走 legacy 兜底且仍建哨兵。"""
    import config
    from services import llm_provider_registry as registry

    config, registry = _configure_paths(tmp_path, monkeypatch)
    seed_path = tmp_path / "global-seed.json"
    monkeypatch.setattr(config, "LLM_PROVIDER_GLOBAL_CONFIG_PATH", str(seed_path))
    seed_path.write_text(json.dumps({
        "schema_version": 1,
        "active_provider_id": "seeded-provider",
        "providers": [_provider("seeded-provider")],
    }), encoding="utf-8")
    registry.reset_caches_for_tests()

    runtime = registry.get_active_runtime()
    assert runtime.provider_id == "seeded-provider"
    assert Path(str(tmp_path / "providers.json") + ".seeded").exists()

    # 全局缺失 → 不种子（legacy env 兜底），但哨兵仍创建，防日后意外覆盖
    empty_dir = tmp_path / "empty-case"
    empty_dir.mkdir()
    monkeypatch.setattr(config, "LLM_PROVIDER_CONFIG_PATH", str(empty_dir / "providers.json"))
    monkeypatch.setattr(config, "LLM_PROVIDER_GLOBAL_CONFIG_PATH", str(tmp_path / "missing-global.json"))
    registry.reset_caches_for_tests()
    runtime = registry.get_active_runtime()
    assert runtime.provider_id == registry.LEGACY_PROVIDER_ID
    assert Path(str(empty_dir / "providers.json") + ".seeded").exists()


def test_import_from_profile_copies_full_document(tmp_path, monkeypatch):
    """I-0541: 从其他图库导入 = 整份覆盖（提供商+参数+Key+当前+提示词），并补建哨兵。"""
    import config
    from services import llm_provider_registry as registry

    config, registry = _configure_paths(tmp_path, monkeypatch)
    # 镜像真实布局 database/{库}/{库}_llm_providers.json
    own_dir = tmp_path / "database" / "mylib"
    own_dir.mkdir(parents=True)
    own_path = own_dir / "mylib_llm_providers.json"
    monkeypatch.setattr(config, "LLM_PROVIDER_CONFIG_PATH", str(own_path))
    registry.reset_caches_for_tests()
    src_dir = tmp_path / "database" / "photos"
    src_dir.mkdir(parents=True)
    source_doc = {
        "schema_version": 1,
        "active_provider_id": "src-provider",
        "providers": [_provider("src-provider")],
        "prompts": {"description_prompt": "源库提示词", "video_description_prompt": "源库视频提示词"},
    }
    (src_dir / "photos_llm_providers.json").write_text(json.dumps(source_doc), encoding="utf-8")
    # 本库先有自己的配置，导入后应被整体替换
    registry.upsert_provider(_provider("own-provider"))
    registry.set_prompts({"description_prompt": "本库提示词"})

    registry.import_from_profile("photos")
    runtime = registry.get_active_runtime()
    assert runtime.provider_id == "src-provider"
    assert runtime.description_prompt == "源库提示词"
    assert runtime.video_description_prompt == "源库视频提示词"
    public = registry.get_public_configuration()
    assert [item["id"] for item in public["providers"]] == ["src-provider"]
    assert Path(str(own_path) + ".seeded").exists()

    # 导入后本库继续独立演化，不受源库/全局影响
    registry.set_prompts({"description_prompt": "导入后再改"})
    registry.reset_caches_for_tests()
    assert registry.get_active_runtime().description_prompt == "导入后再改"

    # 源库不存在 / 源库没有提供商 → KeyError（路由层转 404）
    import pytest
    with pytest.raises(KeyError):
        registry.import_from_profile("does-not-exist")
    empty_src = tmp_path / "database" / "blank"
    empty_src.mkdir()
    (empty_src / "blank_llm_providers.json").write_text("{}", encoding="utf-8")
    with pytest.raises(KeyError):
        registry.import_from_profile("blank")


def test_list_importable_profiles_excludes_own(tmp_path, monkeypatch):
    import config
    from services import llm_provider_registry as registry

    config, registry = _configure_paths(tmp_path, monkeypatch)
    own_dir = tmp_path / "database" / "mylib"
    own_dir.mkdir(parents=True)
    monkeypatch.setattr(config, "LLM_PROVIDER_CONFIG_PATH", str(own_dir / "mylib_llm_providers.json"))
    registry.reset_caches_for_tests()
    registry.upsert_provider(_provider("own-provider"))
    for name, with_providers in (("f", True), ("test", False)):
        directory = tmp_path / "database" / name
        directory.mkdir(parents=True)
        body = {
            "schema_version": 1,
            "active_provider_id": f"{name}-provider" if with_providers else "",
            "providers": [_provider(f"{name}-provider")] if with_providers else [],
        }
        (directory / f"{name}_llm_providers.json").write_text(json.dumps(body), encoding="utf-8")

    items = {item["profile"]: item for item in registry.list_importable_profiles()}
    assert set(items) == {"f", "test"}
    assert items["f"]["has_providers"] is True
    assert items["test"]["has_providers"] is False


def test_relay_400_falls_back_to_reasoning_effort_retry(monkeypatch):
    import httpx
    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    request = httpx.Request("POST", "https://relay.example/v1/chat/completions")
    responses = [
        httpx.Response(400, json={"error": {"message": "Upstream error: 400"}}, request=request),
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "这是回退重试后返回的有效图片描述内容。"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16},
            },
            request=request,
        ),
    ]
    payloads = []

    class Client:
        def __init__(self):
            self.calls = 0

        def post(self, *_args, **kwargs):
            payloads.append(kwargs.get("json") or {})
            response = responses[self.calls]
            self.calls += 1
            return response

    monkeypatch.setattr(llm_description.time, "sleep", lambda *_: None)
    runtime = LLMRuntimeConfig(
        provider_id="relay", provider_name="Relay",
        api_type="openai_compatible", base_url="https://relay.example/v1",
        api_key="secret", model="grok-4.6", reasoning_effort="xhigh",
        thinking_adapter="none", max_tokens=32000, temperature=0.3,
        max_image_size=1024, concurrency=4, timeout=20, video_timeout=30,
    )

    content, _usage = llm_description._call_llm_sync(
        "ZmFrZQ==", client=Client(), runtime=runtime,
    )

    assert content.startswith("这是回退重试后")
    assert len(payloads) == 2
    assert "reasoning_effort" not in payloads[0]
    assert payloads[1]["reasoning_effort"] == "xhigh"


def test_relay_400_fallback_covers_brand_new_user_defaults(monkeypatch):
    """全新用户默认配置（不传专用参数 + 思考关闭）也必须能通过此类中转。"""
    import httpx
    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    request = httpx.Request("POST", "https://relay.example/v1/chat/completions")
    responses = [
        httpx.Response(400, json={"error": {"message": "Upstream error: 400"}}, request=request),
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "全新用户默认配置经自动适配后生成的有效描述。"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16},
            },
            request=request,
        ),
    ]
    payloads = []

    class Client:
        def __init__(self):
            self.calls = 0

        def post(self, *_args, **kwargs):
            payloads.append(kwargs.get("json") or {})
            response = responses[self.calls]
            self.calls += 1
            return response

    monkeypatch.setattr(llm_description.time, "sleep", lambda *_: None)
    runtime = LLMRuntimeConfig(
        provider_id="fresh", provider_name="Fresh Install",
        api_type="openai_compatible", base_url="https://relay.example/v1",
        api_key="secret", model="grok-4.6", reasoning_effort="off",
        thinking_adapter="none", max_tokens=32000, temperature=0.3,
        max_image_size=1024, concurrency=4, timeout=20, video_timeout=30,
    )

    content, _usage = llm_description._call_llm_sync(
        "ZmFrZQ==", client=Client(), runtime=runtime,
    )

    assert content.startswith("全新用户默认配置")
    assert len(payloads) == 2
    assert payloads[1]["reasoning_effort"] == "low"


def test_reasoning_fallback_is_model_specific(tmp_path, monkeypatch):
    """自动适配按模型特化：预算类走 Qwen 方言、effort 类按模型档位收敛。"""
    import httpx
    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    def base_runtime(model):
        return LLMRuntimeConfig(
            provider_id="relay", provider_name="Relay",
            api_type="openai_compatible", base_url="https://relay.example/v1",
            api_key="secret", model=model, reasoning_effort="xhigh",
            thinking_adapter="none", max_tokens=32000, temperature=0.3,
            thinking_budget=4096,
            max_image_size=1024, concurrency=4, timeout=20, video_timeout=30,
        )

    def run(payloads, meta_by_model):
        request = httpx.Request("POST", "https://relay.example/v1/chat/completions")

        class Client:
            def __init__(self):
                self.calls = 0

            def post(self, *_args, **kwargs):
                payloads.append(kwargs.get("json") or {})
                if self.calls == 0:
                    self.calls += 1
                    return httpx.Response(400, json={"error": {"message": "Upstream error: 400"}}, request=request)
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "模型特化自动适配后的有效描述内容。"}}],
                          "usage": {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16}},
                    request=request,
                )

        monkeypatch.setattr(
            llm_description, "_cached_model_metadata",
            lambda runtime: meta_by_model.get(runtime.model, {}),
        )
        monkeypatch.setattr(llm_description.time, "sleep", lambda *_: None)
        return Client()

    # Qwen/预算控制类：回退必须走 enable_thinking + thinking_budget 方言
    payloads = []
    client = run(payloads, {"Qwen/Qwen3.5-122B-A10B": {"reasoning_control": "budget_tokens"}})
    content, _ = llm_description._call_llm_sync(
        "ZmFrZQ==", client=client, runtime=base_runtime("Qwen/Qwen3.5-122B-A10B"))
    assert content.startswith("模型特化")
    assert payloads[1].get("enable_thinking") is True
    assert payloads[1].get("thinking_budget") == 4096
    assert "reasoning_effort" not in payloads[1]

    # effort 类：档位超出模型梯时收敛（xhigh → high）
    payloads = []
    client = run(payloads, {"grok-4.5": {"reasoning_control": "effort", "reasoning_efforts": ["low", "medium", "high"]}})
    content, _ = llm_description._call_llm_sync(
        "ZmFrZQ==", client=client, runtime=base_runtime("grok-4.5"))
    assert payloads[1].get("reasoning_effort") == "high"

    # 元数据缺失：保持 xhigh 原样
    payloads = []
    client = run(payloads, {})
    content, _ = llm_description._call_llm_sync(
        "ZmFrZQ==", client=client, runtime=base_runtime("mystery-model"))
    assert payloads[1].get("reasoning_effort") == "xhigh"


def test_default_thinking_adapter_by_maker():
    from services.llm_provider_registry import (
        _default_thinking_adapter, THINKING_ADAPTER_NONE,
        THINKING_ADAPTER_OPENAI, THINKING_ADAPTER_QWEN,
    )
    assert _default_thinking_adapter("custom", "grok-4.6") == THINKING_ADAPTER_OPENAI
    assert _default_thinking_adapter("custom", "Qwen/Qwen3.5-122B-A10B") == THINKING_ADAPTER_QWEN
    assert _default_thinking_adapter("openai", "gpt-5.2") == THINKING_ADAPTER_OPENAI
    assert _default_thinking_adapter("custom", "unknown-model-x") == THINKING_ADAPTER_NONE


def test_native_reasoner_off_falls_back_to_lowest_level(monkeypatch):
    """原生思考模型（grok 等）配置"关闭"时：OpenAI 适配下自动改发最低档。"""
    import httpx
    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    def runtime_for():
        return LLMRuntimeConfig(
            provider_id="relay", provider_name="Relay",
            api_type="openai_compatible", base_url="https://relay.example/v1",
            api_key="secret", model="grok-4.5", reasoning_effort="off",
            thinking_adapter="openai_reasoning_effort", max_tokens=32000,
            temperature=0.3, max_image_size=1024, concurrency=4, timeout=20,
            video_timeout=30,
        )

    request = httpx.Request("POST", "https://relay.example/v1/chat/completions")
    payloads = []

    class Client:
        def __init__(self, responses):
            self.responses = responses
            self.calls = 0

        def post(self, *_args, **kwargs):
            payloads.append(kwargs.get("json") or {})
            response = self.responses[min(self.calls, len(self.responses) - 1)]
            self.calls += 1
            return response

    meta = {"reasoning_control": "effort", "reasoning_efforts": ["low", "medium", "high"]}
    monkeypatch.setattr(llm_description, "_cached_model_metadata", lambda runtime: meta)
    monkeypatch.setattr(llm_description.time, "sleep", lambda *_: None)

    client = Client([
        httpx.Response(400, json={"error": {"message": "Upstream error: 400"}}, request=request),
        httpx.Response(200, json={"choices": [{"message": {"content": "原生思考模型最低档重试后的有效描述内容。"}}],
                                  "usage": {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16}},
                       request=request),
    ])
    content, _ = llm_description._call_llm_sync("ZmFrZQ==", client=client, runtime=runtime_for())
    assert content.startswith("原生思考模型最低档")
    assert payloads[1]["reasoning_effort"] == "low"

    # 无元数据的未知模型：不知道是否原生思考，不做关闭→最低档的猜测
    payloads.clear()
    monkeypatch.setattr(llm_description, "_cached_model_metadata", lambda runtime: {})
    client = Client([
        httpx.Response(400, json={"error": {"message": "Upstream error: 400"}}, request=request),
    ])
    content, _ = llm_description._call_llm_sync("ZmFrZQ==", client=client, runtime=runtime_for())
    assert content is None
    assert len(payloads) == 1


def test_request_protocol_roundtrip_and_validation(tmp_path, monkeypatch):
    import pytest

    _config, registry = _configure_paths(tmp_path, monkeypatch)
    provider = _provider("zen-go")
    provider["request_protocol"] = "openai_responses"
    created = registry.upsert_provider(provider)
    assert created["request_protocol"] == "openai_responses"
    assert registry.get_active_runtime().request_protocol == "openai_responses"
    provider["request_protocol"] = "bogus"
    with pytest.raises(ValueError):
        registry.upsert_provider(provider)


def test_responses_protocol_payload_and_parsing(tmp_path, monkeypatch):
    import httpx

    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    runtime = LLMRuntimeConfig(
        provider_id="zen-go", provider_name="OpenCode Go",
        api_type="openai_compatible", base_url="https://opencode.ai/zen/go/v1",
        api_key="secret", model="gpt-5.6-luna", reasoning_effort="max",
        thinking_adapter="openai_reasoning_effort", request_protocol="openai_responses",
        max_tokens=32000, temperature=0.3,
    )

    class Client:
        def __init__(self):
            self.payloads = []

        def post(self, *_args, **kwargs):
            self.payloads.append(kwargs.get("json") or {})
            return httpx.Response(
                200,
                json={
                    "output": [{"type": "message", "content": [
                        {"type": "output_text", "text": "Responses 协议生成的有效图片描述内容，长度充足。"}]}],
                    "usage": {"input_tokens": 11, "output_tokens": 12, "total_tokens": 23},
                },
                request=httpx.Request("POST", "https://opencode.ai/zen/go/v1/responses"),
            )

    client = Client()
    content, usage = llm_description._call_llm_sync("ZmFrZQ==", client=client, runtime=runtime)

    payload = client.payloads[0]
    assert "messages" not in payload and "temperature" not in payload
    assert payload["max_output_tokens"] == 32000
    assert payload["reasoning"] == {"effort": "max"}
    part_types = [part["type"] for part in payload["input"][0]["content"]]
    assert part_types == ["input_image", "input_text"]
    assert content.startswith("Responses 协议")
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (11, 12, 23)


def test_reasoning_fallback_skipped_for_responses_protocol(tmp_path, monkeypatch):
    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    runtime = LLMRuntimeConfig(
        provider_id="zen-go", provider_name="OpenCode Go",
        api_type="openai_compatible", base_url="https://opencode.ai/zen/go/v1",
        api_key="secret", model="gpt-5.6-luna", reasoning_effort="xhigh",
        thinking_adapter="none", request_protocol="openai_responses",
    )
    assert llm_description._reasoning_fallback_payload(runtime, [], {"model": "m"}) is None


def test_runtime_endpoint_follows_request_protocol(tmp_path):
    from services.llm_provider_registry import LLMRuntimeConfig

    def _runtime(protocol):
        return LLMRuntimeConfig(
            provider_id="p", provider_name="P", api_type="openai_compatible",
            base_url="https://gw.example/v1/", api_key="secret", model="m",
            request_protocol=protocol,
        )

    assert _runtime("chat_completions").endpoint == "https://gw.example/v1/chat/completions"
    assert _runtime("openai_responses").endpoint == "https://gw.example/v1/responses"


def test_catalog_template_default_request_protocol(tmp_path, monkeypatch):
    import services.llm_provider_registry as registry

    monkeypatch.setattr(
        registry, "get_catalog_models",
        lambda provider_id, vision_only=True: {
            "provider": {"id": provider_id, "name": provider_id.title(),
                         "base_url": "https://gw.example/v1", "transport": "openai_compatible",
                         "api_key_names": ["KEY"]},
            "models": [{"id": "model-a"}],
        },
    )
    go = registry.catalog_provider_template("opencode-go")
    zen = registry.catalog_provider_template("opencode")
    assert go["request_protocol"] == "openai_responses"
    assert zen["request_protocol"] == "chat_completions"


def test_protocol_fallback_chat500_to_responses_with_learning(tmp_path, monkeypatch):
    import httpx
    from dataclasses import replace as dc_replace

    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    base_url = "https://gw-chat-broken.example/v1"
    runtime = LLMRuntimeConfig(
        provider_id="p", provider_name="P",
        api_type="openai_compatible", base_url=base_url,
        api_key="secret", model="m", reasoning_effort="xhigh",
        thinking_adapter="openai_reasoning_effort", request_protocol="chat_completions",
    )

    class Client:
        def __init__(self):
            self.calls = []

        def post(self, url, json=None, headers=None):
            self.calls.append(url)
            if url.endswith("/chat/completions"):
                return httpx.Response(500, json={"error": {"message": "chat broken"}},
                                      request=httpx.Request("POST", url))
            return httpx.Response(
                200,
                json={
                    "output": [{"type": "message", "content": [
                        {"type": "output_text", "text": "Responses 兜底返回的有效图片描述内容。"}]}],
                    "usage": {"input_tokens": 5, "output_tokens": 6, "total_tokens": 11},
                },
                request=httpx.Request("POST", url),
            )

    llm_description._LEARNED_PROTOCOLS.pop(base_url, None)
    try:
        client = Client()
        content, usage = llm_description._call_llm_sync("ZmFrZQ==", client=client, runtime=runtime)
        assert content.startswith("Responses 兜底返回")
        assert (usage["prompt_tokens"], usage["completion_tokens"]) == (5, 6)
        assert client.calls == [base_url + "/chat/completions", base_url + "/responses"]
        assert llm_description._LEARNED_PROTOCOLS[base_url] == "openai_responses"

        # 学习生效：同一网关新快照直达 /responses，不再先撞 500
        client2 = Client()
        llm_description._call_llm_sync("ZmFrZQ==", client=client2, runtime=dc_replace(runtime))
        assert client2.calls == [base_url + "/responses"]
    finally:
        llm_description._LEARNED_PROTOCOLS.pop(base_url, None)


def test_protocol_fallback_responses404_to_chat(tmp_path, monkeypatch):
    import httpx

    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    base_url = "https://gw-no-responses.example/v1"
    runtime = LLMRuntimeConfig(
        provider_id="p", provider_name="P",
        api_type="openai_compatible", base_url=base_url,
        api_key="secret", model="m", request_protocol="openai_responses",
    )

    class Client:
        def __init__(self):
            self.calls = []

        def post(self, url, json=None, headers=None):
            self.calls.append(url)
            if url.endswith("/responses"):
                return httpx.Response(404, json={"error": "not found"},
                                      request=httpx.Request("POST", url))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "chat 兜底返回的有效图片描述内容。"}}],
                      "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15}},
                request=httpx.Request("POST", url),
            )

    llm_description._LEARNED_PROTOCOLS.pop(base_url, None)
    try:
        client = Client()
        content, usage = llm_description._call_llm_sync("ZmFrZQ==", client=client, runtime=runtime)
        assert content.startswith("chat 兜底返回")
        assert client.calls == [base_url + "/responses", base_url + "/chat/completions"]
        assert llm_description._LEARNED_PROTOCOLS[base_url] == "chat_completions"
    finally:
        llm_description._LEARNED_PROTOCOLS.pop(base_url, None)


def test_multimodal_probe_accepts_responses_output_and_suppresses_reasoning(tmp_path, monkeypatch):
    import httpx

    from services import llm_description
    from services.llm_description import test_llm_multimodal_capability
    from services.llm_provider_registry import LLMRuntimeConfig

    runtime = LLMRuntimeConfig(
        provider_id="zen-go", provider_name="OpenCode Go",
        api_type="openai_compatible", base_url="https://opencode.ai/zen/go/v1",
        api_key="secret", model="gpt-5.6-luna", reasoning_effort="max",
        thinking_adapter="openai_reasoning_effort", request_protocol="openai_responses",
    )

    class Client:
        def __init__(self):
            self.calls = []

        def post(self, url, json=None, headers=None):
            self.calls.append((url, json))
            return httpx.Response(
                200,
                json={
                    "output": [{"type": "message", "content": [
                        {"type": "output_text", "text": "黄色 三角形"}]}],
                    "usage": {"input_tokens": 84, "output_tokens": 9, "total_tokens": 93},
                },
                request=httpx.Request("POST", url),
            )

    client = Client()
    result = test_llm_multimodal_capability(runtime, client=client)
    assert result["ok"] is True
    assert result["test"]["ok"] is True
    assert result["reasoning_forced_off"] is False
    assert result["reasoning_effort_used"] == "low"
    assert result["max_tokens"] == 512
    url, payload = client.calls[0]
    assert url.endswith("/responses")
    assert payload["max_output_tokens"] == 512
    assert payload["reasoning"] == {"effort": "low"}
    assert "temperature" not in payload


def test_multimodal_probe_still_reports_empty_output_as_mismatch(tmp_path, monkeypatch):
    """默认推理模型烧光预算（output=[]，incomplete=max_output_tokens）→ 视觉不匹配而非 invalid_response。"""
    import httpx

    from services.llm_description import test_llm_multimodal_capability
    from services.llm_provider_registry import LLMRuntimeConfig

    runtime = LLMRuntimeConfig(
        provider_id="zen-go", provider_name="OpenCode Go",
        api_type="openai_compatible", base_url="https://opencode.ai/zen/go/v1",
        api_key="secret", model="muse-spark-1.2-contributor", reasoning_effort="xhigh",
        thinking_adapter="openai_reasoning_effort", request_protocol="openai_responses",
    )

    class Client:
        def post(self, url, json=None, headers=None):
            return httpx.Response(
                200,
                json={
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [],
                    "usage": {"input_tokens": 84, "output_tokens": 512, "total_tokens": 596},
                },
                request=httpx.Request("POST", url),
            )

    result = test_llm_multimodal_capability(runtime, client=Client())
    assert result["ok"] is False
    assert result["test"]["category"] == "visual_mismatch"


def test_multimodal_probe_400_auto_attaches_reasoning_for_sub2api(tmp_path, monkeypatch):
    """sub2api 类中转要求请求必须带思考参数：探针强制关思考被 400 → 同生成路径口径自动附加重试。"""
    import httpx

    from services import llm_description
    from services.llm_description import test_llm_multimodal_capability
    from services.llm_provider_registry import LLMRuntimeConfig

    runtime = LLMRuntimeConfig(
        provider_id="sub2api", provider_name="sub2api 中转",
        api_type="openai_compatible", base_url="http://localhost:33780/v1",
        api_key="secret", model="grok-4.5",
        reasoning_effort="high", thinking_adapter="openai_reasoning_effort",
        request_protocol="chat_completions",
    )
    monkeypatch.setattr(
        llm_description, "_cached_model_metadata",
        lambda rt: {"reasoning_control": "effort", "reasoning_efforts": ["low", "medium", "high"]},
    )

    class Client:
        def __init__(self):
            self.payloads = []

        def post(self, url, json=None, headers=None):
            self.payloads.append(json)
            if len(self.payloads) == 1:
                return httpx.Response(400, json={"error": {"message": "Upstream error: 400"}},
                                      request=httpx.Request("POST", url))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "yellow triangle"}}],
                      "usage": {"prompt_tokens": 40, "completion_tokens": 3, "total_tokens": 43}},
                request=httpx.Request("POST", url),
            )

    client = Client()
    result = test_llm_multimodal_capability(runtime, client=client)
    assert result["ok"] is True, result
    assert len(client.payloads) == 2
    assert "reasoning_effort" not in client.payloads[0]
    assert client.payloads[1]["reasoning_effort"] == "low"
