"""Field-level provider update lock while a description task is running.

执行类字段（并发/超时/视频超时/显示名称）在批量描述任务运行期间允许保存，
下一批生效；签名相关字段仍拒绝，直到任务结束（I-0535/I-0536）。
"""
import asyncio

import pytest


def _configure_paths(tmp_path, monkeypatch):
    from test_llm_provider_registry import _configure_paths as base

    return base(tmp_path, monkeypatch)


def _provider(provider_id, model="vision-model"):
    from test_llm_provider_registry import _provider as base

    return base(provider_id, model=model)


def _set_running(monkeypatch, running):
    import services.llm_description as ld

    class _FakeGenerator:
        def __init__(self):
            self.running = running

    monkeypatch.setattr(ld, "get_batch_generator", lambda: _FakeGenerator())


def test_safe_fields_save_while_task_running(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("provider-a"))
    _set_running(monkeypatch, True)

    updated = registry.upsert_provider({
        **_provider("provider-a"),
        "concurrency": 32,
        "timeout": 120,
        "video_timeout": 900,
        "name": "RENAMED",
    })

    assert updated["concurrency"] == 32
    saved = registry.get_public_configuration()["providers"][0]
    assert (saved["concurrency"], saved["timeout"], saved["video_timeout"], saved["name"]) == (
        32, 120, 900, "RENAMED",
    )


def test_signature_fields_rejected_while_task_running(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("provider-a"))
    _set_running(monkeypatch, True)

    for field, value in (
        ("model", "other-model"),
        ("temperature", 0.9),
        ("max_image_size", 512),
        ("reasoning_effort", "low"),
        ("thinking_adapter", "none"),
        ("max_tokens", 1024),
    ):
        with pytest.raises(ValueError) as exc:
            registry.upsert_provider({**_provider("provider-a"), field: value})
        assert field in str(exc.value)

    saved = registry.get_public_configuration()["providers"][0]
    assert saved["model"] == "vision-model"
    assert saved["temperature"] == 0.2


def test_identical_values_still_save_while_task_running(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("provider-a"))
    _set_running(monkeypatch, True)

    updated = registry.upsert_provider(_provider("provider-a"))
    assert updated["id"] == "provider-a"


def test_blank_key_preserves_clear_key_locked_while_running(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("provider-a"))
    _set_running(monkeypatch, True)

    preserved = registry.upsert_provider({**_provider("provider-a"), "api_key": ""})
    assert preserved["has_api_key"] is True

    with pytest.raises(ValueError) as exc:
        registry.upsert_provider({**_provider("provider-a"), "clear_api_key": True})
    assert "api_key" in str(exc.value)


def test_lock_releases_after_task_finishes(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("provider-a"))
    _set_running(monkeypatch, True)
    with pytest.raises(ValueError):
        registry.upsert_provider({**_provider("provider-a"), "model": "after-model"})

    _set_running(monkeypatch, False)
    updated = registry.upsert_provider({**_provider("provider-a"), "model": "after-model"})
    assert updated["model"] == "after-model"


def test_update_route_uses_field_level_lock(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("route-provider"))
    _set_running(monkeypatch, True)
    from fastapi import HTTPException
    from routes.llm_providers import ProviderRequest, update_provider

    result = asyncio.run(update_provider(
        "route-provider",
        ProviderRequest(**{**_provider("route-provider"), "concurrency": 16}),
    ))
    assert result["concurrency"] == 16

    with pytest.raises(HTTPException) as exc:
        asyncio.run(update_provider(
            "route-provider",
            ProviderRequest(**{**_provider("route-provider"), "model": "blocked-model"}),
        ))
    assert exc.value.status_code == 422
    assert "model" in exc.value.detail


def test_create_route_still_blocked_while_running(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    _set_running(monkeypatch, True)
    from fastapi import HTTPException
    from routes.llm_providers import ProviderRequest, create_provider

    with pytest.raises(HTTPException) as exc:
        asyncio.run(create_provider(ProviderRequest(**_provider("brand-new"))))
    assert exc.value.status_code == 409


def test_prompts_route_saves_while_task_running(tmp_path, monkeypatch):
    """I-0539: prompt overrides are saveable mid-batch; the next batch picks them up."""
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("prompt-provider"))
    _set_running(monkeypatch, True)
    from routes.llm_providers import PromptsRequest, update_prompts

    result = asyncio.run(update_prompts(PromptsRequest(
        description_prompt="新图片提示词",
    )))
    assert result["prompts"]["description_prompt"] == "新图片提示词"
    assert result["defaults"]["description_prompt"]

    saved = registry.get_prompts()["prompts"]
    assert saved["description_prompt"] == "新图片提示词"

    # Each batch re-snapshots via get_active_runtime, so the next batch
    # (and its generation signature) already uses the new prompt.
    runtime = registry.get_active_runtime()
    assert runtime.description_prompt == "新图片提示词"


def test_prompts_blank_value_still_restores_builtin_while_running(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)
    registry.upsert_provider(_provider("prompt-provider"))
    registry.set_prompts({"description_prompt": "旧提示词"})
    _set_running(monkeypatch, True)
    from routes.llm_providers import PromptsRequest, update_prompts

    asyncio.run(update_prompts(PromptsRequest(description_prompt="")))

    runtime = registry.get_active_runtime()
    assert runtime.description_prompt == ""  # blank override -> built-in default applies


def test_import_route_rejects_while_task_running(tmp_path, monkeypatch):
    """I-0541: 批量任务运行中拒绝导入其他图库配置（与 create/delete 同一把 409 锁）。"""
    from fastapi import HTTPException
    from routes.llm_providers import ImportFromProfileRequest
    from routes.llm_providers import import_from_profile as route

    _config, registry = _configure_paths(tmp_path, monkeypatch)
    _set_running(monkeypatch, True)
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(route(ImportFromProfileRequest(source_profile="photos")))
    assert excinfo.value.status_code == 409
