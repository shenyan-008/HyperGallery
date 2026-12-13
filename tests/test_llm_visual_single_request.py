"""Synthetic visual probes only; MockTransport makes no provider/network calls.

Private-load config/registry/service/route modules so tests never read .env,
seed provider documents, inspect secrets, or import the production web app.
"""
import asyncio
import base64
import importlib.util
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sys
import types

import httpx
from PIL import Image
import pytest


_ROOT = Path(__file__).resolve().parents[1]
_SECRET = "fake-test-key-do-not-leak"


def _load(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, _ROOT / path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def isolated(monkeypatch):
    import services

    config = types.ModuleType("config")
    for key, value in {
        "LLM_MODEL_NAME": "offline-model", "LLM_API_KEY": "",
        "LLM_DESCRIPTION_PROMPT": "offline image prompt",
        "VIDEO_DESCRIPTION_PROMPT": "offline video prompt", "DESCRIPTION_DIR": "",
        "VIDEO_EXTENSIONS": {".mp4"}, "GIF_EXTENSION": ".gif",
    }.items():
        setattr(config, key, value)
    monkeypatch.setitem(sys.modules, "config", config)

    registry = _load(monkeypatch, "_visual_single_registry", "services/llm_provider_registry.py")
    monkeypatch.setitem(sys.modules, "services.llm_provider_registry", registry)
    monkeypatch.setattr(services, "llm_provider_registry", registry, raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("production configuration/provider access is forbidden")

    for name in ("_load_document", "_write_document", "get_active_runtime"):
        monkeypatch.setattr(registry, name, forbidden)
    service = _load(monkeypatch, "_visual_single_service", "services/llm_description.py")
    monkeypatch.setitem(sys.modules, "services.llm_description", service)
    monkeypatch.setattr(services, "llm_description", service, raising=False)
    route = _load(monkeypatch, "_visual_single_route", "routes/llm_providers.py")
    runtime = registry.LLMRuntimeConfig(
        provider_id="offline", provider_name="Offline provider",
        api_type="openai_compatible", base_url="https://provider.invalid/v1",
        api_key=_SECRET, model="offline-vision", request_protocol="chat_completions",
        reasoning_effort="high", thinking_adapter="openai_reasoning_effort",
    )
    return types.SimpleNamespace(service=service, registry=registry, route=route, runtime=runtime)


def _answer(protocol, text="黄色三角形"):
    if protocol == "openai_responses":
        return {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
        }
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    }


def _forbid_fallbacks(monkeypatch, service):
    def forbidden(*args, **kwargs):
        raise AssertionError("single_request invoked a retry/fallback")

    monkeypatch.setattr(service, "_post_llm", forbidden)
    monkeypatch.setattr(service, "_reasoning_fallback_payload", forbidden)
    monkeypatch.setattr(service, "_cached_model_metadata", forbidden)


@pytest.mark.parametrize("protocol", ["chat_completions", "openai_responses"])
@pytest.mark.parametrize(
    "status,category",
    [(200, "success"), (400, "invalid_request"), (302, "http_error"), (500, "provider_error")],
)
def test_single_request_exactly_one_post_for_every_status(isolated, monkeypatch, protocol, status, category):
    env = isolated
    runtime = replace(env.runtime, request_protocol=protocol)
    learned = "chat_completions" if protocol == "openai_responses" else "openai_responses"
    env.service._LEARNED_PROTOCOLS[runtime.base_url] = learned
    _forbid_fallbacks(monkeypatch, env.service)
    requests = []

    def transport(request):
        requests.append(request)
        assert len(requests) == 1, "more than one provider request"
        assert request.method == "POST"
        assert str(request.url) == runtime.endpoint
        assert request.headers["Authorization"] == "Bearer " + _SECRET
        payload = json.loads(request.content)
        assert "files" not in payload
        if protocol == "openai_responses":
            content = payload["input"][0]["content"]
            image_uri = content[0]["image_url"]
            prompt = content[1]["text"]
            expected = env.service._responses_payload(runtime, [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_uri}},
                {"type": "text", "text": prompt},
            ]}], max_tokens=512)
            assert payload["reasoning"] == {"effort": "high"}
        else:
            messages = payload["messages"]
            image_uri = messages[0]["content"][0]["image_url"]["url"]
            prompt = messages[0]["content"][1]["text"]
            expected = env.service._request_payload(runtime, messages, max_tokens=512, temperature=0)
            assert payload["reasoning_effort"] == "high"
        assert payload == expected
        assert "黄" not in prompt and "三角" not in prompt
        assert "yellow" not in prompt and "triangle" not in prompt
        assert image_uri.startswith("data:image/jpeg;base64,")
        image = Image.open(BytesIO(base64.b64decode(image_uri.split(",", 1)[1])))
        assert image.format == "JPEG" and image.size == (256, 160)
        r, g, b = image.getpixel((128, 80))
        assert r > 200 and g > 150 and b < 90  # the existing synthetic yellow triangle
        data = _answer(protocol, "黄色三角形 " + _SECRET) if status == 200 else {
            "error": {"message": "provider echoed " + _SECRET},
        }
        return httpx.Response(status, json=data, headers={"Location": "https://redirect.invalid/leak"})

    # Even an injected redirect-following client must be overridden per request.
    with httpx.Client(transport=httpx.MockTransport(transport), follow_redirects=True) as client:
        result = env.service.test_llm_multimodal_capability(runtime, client=client, single_request=True)
        assert not client.is_closed
    assert len(requests) == 1
    assert result["single_request"] is True
    assert result["http_status"] == result["test"]["http_status"] == status
    assert result["test"]["category"] == category
    assert result["ok"] is (status == 200)
    assert result["reasoning_effort_used"] == "high"
    assert result["reasoning_forced_off"] is False
    assert _SECRET not in json.dumps(result, ensure_ascii=False)
    assert "[REDACTED]" in json.dumps(result, ensure_ascii=False)
    assert env.service._LEARNED_PROTOCOLS == {runtime.base_url: learned}


def test_single_request_owned_client_disables_redirects_and_closes(isolated, monkeypatch):
    env = isolated
    original_client = httpx.Client
    clients = []
    options = []
    requests = []

    def transport(request):
        requests.append(request)
        return httpx.Response(302, headers={"Location": "https://redirect.invalid"})

    def client_factory(**kwargs):
        options.append(kwargs)
        client = original_client(transport=httpx.MockTransport(transport), **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "Client", client_factory)
    result = env.service.test_llm_multimodal_capability(env.runtime, single_request=True)
    assert len(requests) == len(clients) == 1
    assert options[0]["follow_redirects"] is False
    assert clients[0].is_closed
    assert result["http_status"] == 302


@pytest.mark.parametrize("error_cls,category", [(httpx.ReadTimeout, "timeout"), (httpx.ConnectError, "connection")])
def test_single_request_network_exception_has_no_retry_or_key_leak(isolated, monkeypatch, error_cls, category):
    env = isolated
    _forbid_fallbacks(monkeypatch, env.service)
    requests = []

    def transport(request):
        requests.append(request)
        raise error_cls("failed using " + _SECRET, request=request)

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        result = env.service.test_llm_multimodal_capability(env.runtime, client=client, single_request=True)
    assert len(requests) == 1
    assert result["test"]["category"] == category
    assert result["http_status"] is None
    assert _SECRET not in json.dumps(result)
    assert "[REDACTED]" in result["test"]["message"]


def test_single_request_invalid_json_still_reports_http_status(isolated):
    env = isolated
    requests = []

    def transport(request):
        requests.append(request)
        return httpx.Response(200, text="not json")

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        result = env.service.test_llm_multimodal_capability(env.runtime, client=client, single_request=True)
    assert len(requests) == 1
    assert result["test"]["category"] == "invalid_response"
    assert result["http_status"] == 200


def test_default_probe_keeps_400_reasoning_retry(isolated, monkeypatch):
    env = isolated
    requests = []
    fallback_calls = []

    def fallback(runtime, messages, payload):
        fallback_calls.append(runtime)
        return {**payload, "reasoning_effort": "low"}

    def transport(request):
        requests.append(request)
        payload = json.loads(request.content)
        if len(requests) == 1:
            assert "reasoning_effort" not in payload
            return httpx.Response(400, json={"error": "reasoning required"})
        assert payload["reasoning_effort"] == "low"
        return httpx.Response(200, json=_answer("chat_completions"))

    monkeypatch.setattr(env.service, "_reasoning_fallback_payload", fallback)
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        result = env.service.test_llm_multimodal_capability(env.runtime, client=client)
    assert result["ok"] and result["single_request"] is False
    assert len(requests) == 2 and len(fallback_calls) == 1
    assert result["reasoning_effort_used"] == "off"


def test_default_probe_keeps_protocol_fallback(isolated):
    env = isolated
    requests = []

    def transport(request):
        requests.append(request)
        if len(requests) == 1:
            assert request.url.path == "/v1/chat/completions"
            return httpx.Response(500, json={"error": "use responses"})
        assert request.url.path == "/v1/responses"
        return httpx.Response(200, json=_answer("openai_responses"))

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        result = env.service.test_llm_multimodal_capability(env.runtime, client=client)
    assert result["ok"] and len(requests) == 2
    assert env.service._LEARNED_PROTOCOLS[env.runtime.base_url] == "openai_responses"


def test_default_responses_probe_still_uses_low_effort(isolated):
    env = isolated
    runtime = replace(env.runtime, request_protocol="openai_responses")
    requests = []

    def transport(request):
        requests.append(request)
        assert json.loads(request.content)["reasoning"] == {"effort": "low"}
        return httpx.Response(200, json=_answer("openai_responses"))

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        result = env.service.test_llm_multimodal_capability(runtime, client=client)
    assert result["ok"] and result["reasoning_effort_used"] == "low"
    assert len(requests) == 1


@pytest.mark.parametrize("query,expected", [("", False), ("?single_request=false", False), ("?single_request=true", True)])
def test_route_exposes_boolean_query_flag_without_persistence(isolated, monkeypatch, query, expected):
    from fastapi import FastAPI

    env = isolated
    calls = []
    previews = []

    def preview(values):
        previews.append(values)
        return env.runtime

    def probe(runtime, **kwargs):
        assert runtime is env.runtime
        calls.append(kwargs)
        return {"ok": True, "http_status": 200}

    monkeypatch.setattr(env.registry, "preview_runtime", preview)
    monkeypatch.setattr(env.service, "test_llm_multimodal_capability", probe)
    app = FastAPI()
    app.include_router(env.route.llm_provider_router)

    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            return await client.post("/api/llm/test-multimodal" + query, json={
                "id": "offline", "name": "Offline", "base_url": env.runtime.base_url,
                "model": env.runtime.model, "api_key": "",
            })

    response = asyncio.run(request())
    assert response.status_code == 200
    assert response.json() == {"ok": True, "http_status": 200, "credential_source": "saved"}
    assert calls == ([{"single_request": True}] if expected else [{}])
    assert len(previews) == 1
    assert _SECRET not in response.text


def test_route_single_request_runs_one_mock_provider_post(isolated, monkeypatch):
    from fastapi import FastAPI

    env = isolated
    monkeypatch.setattr(env.registry, "preview_runtime", lambda values: env.runtime)
    _forbid_fallbacks(monkeypatch, env.service)
    original_client = httpx.Client
    requests = []

    def transport(request):
        requests.append(request)
        return httpx.Response(400, json={"error": {"message": "echo " + _SECRET}})

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: original_client(
        transport=httpx.MockTransport(transport), **kwargs,
    ))
    app = FastAPI()
    app.include_router(env.route.llm_provider_router)

    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            return await client.post("/api/llm/test-multimodal?single_request=true", json={
                "name": "Offline", "base_url": env.runtime.base_url, "model": env.runtime.model,
            })

    response = asyncio.run(request())
    assert response.status_code == 200 and len(requests) == 1
    assert response.json()["http_status"] == response.json()["test"]["http_status"] == 400
    assert response.json()["credential_source"] == "saved"
    assert _SECRET not in response.text
