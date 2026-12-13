"""Regression coverage for profile-scoped LLM description prompt overrides."""
import hashlib
import json

import pytest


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


def test_runtime_snapshot_carries_prompt_overrides(tmp_path, monkeypatch):
    config, registry = _configure_paths(tmp_path, monkeypatch)

    runtime = registry.get_active_runtime()
    assert runtime.description_prompt == ""
    assert runtime.video_description_prompt == ""

    saved = registry.set_prompts({
        "description_prompt": "自定义图片提示词",
        "video_description_prompt": "",
    })
    assert saved == {"description_prompt": "自定义图片提示词", "video_description_prompt": ""}

    runtime = registry.get_active_runtime()
    assert runtime.description_prompt == "自定义图片提示词"
    assert runtime.video_description_prompt == ""

    persisted = json.loads((tmp_path / "providers.json").read_text(encoding="utf-8"))
    assert persisted["prompts"]["description_prompt"] == "自定义图片提示词"

    public = registry.get_prompts()
    assert public["prompts"]["description_prompt"] == "自定义图片提示词"
    assert public["defaults"]["description_prompt"] == config.LLM_DESCRIPTION_PROMPT
    assert public["defaults"]["video_description_prompt"] == config.VIDEO_DESCRIPTION_PROMPT


def test_prompt_validation_and_partial_updates(tmp_path, monkeypatch):
    _config, registry = _configure_paths(tmp_path, monkeypatch)

    registry.set_prompts({"description_prompt": "A", "video_description_prompt": "B"})
    registry.set_prompts({"video_description_prompt": "B2"})
    prompts = registry.get_prompts()["prompts"]
    assert prompts == {"description_prompt": "A", "video_description_prompt": "B2"}

    registry.set_prompts({"description_prompt": ""})
    assert registry.get_prompts()["prompts"]["description_prompt"] == ""

    with pytest.raises(ValueError):
        registry.set_prompts({"description_prompt": 123})
    with pytest.raises(ValueError):
        registry.set_prompts({"description_prompt": "x" * 20001})

    # Failed writes must not persist anything.
    assert registry.get_prompts()["prompts"]["video_description_prompt"] == "B2"

    # Invalid JSON on disk degrades per key instead of crashing loads.
    path = tmp_path / "providers.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["prompts"] = {"description_prompt": 42, "video_description_prompt": "B2"}
    path.write_text(json.dumps(document), encoding="utf-8")
    registry.reset_caches_for_tests()
    assert registry.get_prompts()["prompts"] == {"description_prompt": "", "video_description_prompt": "B2"}


def test_llm_signature_stable_by_default_and_hashes_effective_prompts(tmp_path, monkeypatch):
    import config
    from services import llm_provider_registry as registry
    from services.signatures import llm_signature

    _configure_paths(tmp_path, monkeypatch)

    default_signature = llm_signature()
    expected_hash = hashlib.sha1(config.LLM_DESCRIPTION_PROMPT.encode("utf-8")).hexdigest()[:12]
    assert f"|prompt={expected_hash}|" in default_signature
    assert "|video_prompt=" not in default_signature

    registry.set_prompts({"description_prompt": "全新图片提示词"})
    custom_signature = llm_signature()
    custom_hash = hashlib.sha1("全新图片提示词".encode("utf-8")).hexdigest()[:12]
    assert f"|prompt={custom_hash}|" in custom_signature
    assert "|video_prompt=" not in custom_signature

    registry.set_prompts({"video_description_prompt": "全新视频提示词"})
    both_signature = llm_signature()
    video_hash = hashlib.sha1("全新视频提示词".encode("utf-8")).hexdigest()[:12]
    assert f"|prompt={custom_hash}|video_prompt={video_hash}|" in both_signature

    # Pre-filled default text saved as an explicit override must NOT extend the
    # signature: it is byte-identical to the built-in prompt.
    registry.set_prompts({"video_description_prompt": config.VIDEO_DESCRIPTION_PROMPT})
    prefilled_signature = llm_signature()
    assert "|video_prompt=" not in prefilled_signature
    assert f"|prompt={custom_hash}|" in prefilled_signature


def test_generate_single_description_resolves_profile_prompts(tmp_path, monkeypatch):
    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    media_file = tmp_path / "sample.jpg"
    media_file.write_bytes(b"fake")
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake")

    captured = {}

    def _fake_prepare_media(file_path, file_type, runtime=None):
        return "ZmFrZQ==", "image", None

    def _fake_call_llm_sync(media_b64, media_type, prompt, client=None, file_hint="", runtime=None):
        captured["image"] = prompt
        return "这是一段足够长的有效描述内容，确保通过最小长度与重复检测。", {}

    def _fake_generate_video(file_path, file_type, prompt, client=None, runtime=None):
        captured["video"] = prompt
        return "这是一段足够长的有效视频描述内容，确保通过质量检测。", {}

    monkeypatch.setattr(llm_description, "_prepare_media", _fake_prepare_media)
    monkeypatch.setattr(llm_description, "_call_llm_sync", _fake_call_llm_sync)
    monkeypatch.setattr(llm_description, "_generate_video_description", _fake_generate_video)

    runtime = LLMRuntimeConfig(
        provider_id="p", provider_name="p", api_type="openai_compatible",
        base_url="https://provider.example/v1", api_key="key", model="m",
        description_prompt="自定义图片提示词",
        video_description_prompt="自定义视频提示词",
    )
    content, _ = llm_description.generate_single_description(
        str(media_file), "image", runtime=runtime)
    assert content and captured["image"] == "自定义图片提示词"

    content, _ = llm_description.generate_single_description(
        str(video_file), "video", runtime=runtime)
    assert content and captured["video"] == "自定义视频提示词"

    # Empty overrides fall back to the built-in config prompts.
    runtime = LLMRuntimeConfig(
        provider_id="p", provider_name="p", api_type="openai_compatible",
        base_url="https://provider.example/v1", api_key="key", model="m",
    )
    llm_description.generate_single_description(str(media_file), "image", runtime=runtime)
    assert captured["image"] == llm_description.LLM_DESCRIPTION_PROMPT
    llm_description.generate_single_description(str(video_file), "video", runtime=runtime)
    assert captured["video"] == llm_description.VIDEO_DESCRIPTION_PROMPT


def test_short_llm_reply_is_kept_without_retry(tmp_path, monkeypatch):
    """I-0540: no minimum-length quality gate — a 2-char reply is stored as-is."""
    from services import llm_description
    from services.llm_provider_registry import LLMRuntimeConfig

    media_file = tmp_path / "short.jpg"
    media_file.write_bytes(b"fake")
    video_file = tmp_path / "short.mp4"
    video_file.write_bytes(b"fake")

    calls = {"image": 0, "video": 0}

    def _fake_prepare_media(file_path, file_type, runtime=None):
        return "ZmFrZQ==", "image", None

    def _fake_call_llm_sync(media_b64, media_type, prompt, client=None, file_hint="", runtime=None):
        calls["image"] += 1
        return "色情", {}

    def _fake_generate_video(file_path, file_type, prompt, client=None, runtime=None):
        calls["video"] += 1
        return "拒绝", {}

    monkeypatch.setattr(llm_description, "_prepare_media", _fake_prepare_media)
    monkeypatch.setattr(llm_description, "_call_llm_sync", _fake_call_llm_sync)
    monkeypatch.setattr(llm_description, "_generate_video_description", _fake_generate_video)

    runtime = LLMRuntimeConfig(
        provider_id="p", provider_name="p", api_type="openai_compatible",
        base_url="https://provider.example/v1", api_key="key", model="m",
    )

    content, _ = llm_description.generate_single_description(str(media_file), "image", runtime=runtime)
    assert content == "色情"
    assert calls["image"] == 1  # no quality retry loop on short content

    content, _ = llm_description.generate_single_description(str(video_file), "video", runtime=runtime)
    assert content == "拒绝"
