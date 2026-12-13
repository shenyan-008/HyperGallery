"""Web API for the unified, profile-scoped LLM provider settings."""
from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from services import llm_provider_registry as registry


llm_provider_router = APIRouter(prefix="/api/llm", tags=["llm-providers"])


class ProviderRequest(BaseModel):
    id: Optional[str] = None
    name: str
    api_type: str = registry.API_TYPE_OPENAI_COMPATIBLE
    base_url: str
    api_key: Optional[str] = None
    clear_api_key: bool = False
    model: str
    catalog_provider_id: str = ""
    reasoning_effort: str = "off"
    thinking_adapter: str = registry.THINKING_ADAPTER_NONE
    thinking_budget: int = 4096
    max_tokens: int = 8192
    temperature: float = 0.3
    max_image_size: int = 2048
    image_input_mode: str = registry.IMAGE_INPUT_MODE_ORIGINAL
    concurrency: int = 4
    timeout: int = 180
    video_timeout: int = 600
    request_protocol: str = "chat_completions"


class ProviderModelRefreshRequest(BaseModel):
    base_url: str
    api_key: Optional[str] = None
    use_saved_api_key: bool = True
    timeout: int = 30
    catalog_provider_id: str = ""


class PromptsRequest(BaseModel):
    description_prompt: Optional[str] = None
    video_description_prompt: Optional[str] = None


class ImportFromProfileRequest(BaseModel):
    source_profile: str


def _ensure_not_running() -> None:
    """A task captures its provider at start; do not change profiles mid-batch."""
    try:
        from services.llm_description import get_batch_generator
        if get_batch_generator().running:
            raise HTTPException(
                status_code=409,
                detail="LLM provider settings cannot change while a batch description task is running",
            )
    except HTTPException:
        raise
    except Exception:
        # Settings remain usable if an optional task subsystem is not initialized.
        return
    try:
        from services import converge_run
        state = converge_run.get_state()
        if state.get("running") and state.get("current_dimension") == "llm":
            raise HTTPException(
                status_code=409,
                detail="LLM provider settings cannot change while LLM convergence is running",
            )
    except HTTPException:
        raise
    except Exception:
        return


def _value_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@llm_provider_router.get("/providers")
async def get_providers():
    return await asyncio.to_thread(registry.get_public_configuration)


@llm_provider_router.post("/test-multimodal")
async def test_provider_multimodal_capability(
    body: ProviderRequest, single_request: bool = False,
):
    """Probe a synthetic image; single_request forbids retries and redirects."""
    try:
        runtime = registry.preview_runtime(body.model_dump())
    except ValueError as exc:
        raise _value_error(exc) from exc
    from services.llm_description import test_llm_multimodal_capability

    if single_request:
        result = await asyncio.to_thread(
            test_llm_multimodal_capability, runtime, single_request=True,
        )
    else:
        # Preserve the default call contract for existing integrations.
        result = await asyncio.to_thread(test_llm_multimodal_capability, runtime)
    result["credential_source"] = (
        "form" if body.api_key
        else "saved" if runtime.api_key and not body.clear_api_key
        else "none"
    )
    return result


@llm_provider_router.post("/providers")
async def create_provider(body: ProviderRequest):
    _ensure_not_running()
    try:
        return await asyncio.to_thread(registry.upsert_provider, body.model_dump())
    except ValueError as exc:
        raise _value_error(exc) from exc


@llm_provider_router.put("/providers/{provider_id}")
async def update_provider(provider_id: str, body: ProviderRequest):
    # Field-level lock lives in registry.upsert_provider: execution-only fields
    # (concurrency/timeouts/name) save immediately and apply to the next batch,
    # while signature-bearing fields stay rejected until the task finishes.
    try:
        return await asyncio.to_thread(registry.upsert_provider, body.model_dump(), provider_id)
    except ValueError as exc:
        raise _value_error(exc) from exc


@llm_provider_router.delete("/providers/{provider_id}")
async def remove_provider(provider_id: str):
    _ensure_not_running()
    try:
        return await asyncio.to_thread(registry.delete_provider, provider_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="provider not found") from exc
    except ValueError as exc:
        raise _value_error(exc) from exc


@llm_provider_router.post("/providers/{provider_id}/activate")
async def activate_provider(provider_id: str):
    _ensure_not_running()
    try:
        return await asyncio.to_thread(registry.set_active_provider, provider_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="provider not found") from exc
    except ValueError as exc:
        raise _value_error(exc) from exc


@llm_provider_router.get("/providers/importable")
async def list_importable_profiles():
    """Other libraries that keep their own independent LLM config on disk."""
    return await asyncio.to_thread(registry.list_importable_profiles)


@llm_provider_router.post("/providers/import-from")
async def import_from_profile(body: ImportFromProfileRequest):
    """Overwrite this library's whole LLM config with another library's copy."""
    _ensure_not_running()
    try:
        return await asyncio.to_thread(registry.import_from_profile, body.source_profile)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"source profile has no importable LLM configuration: {body.source_profile}",
        ) from exc
    except ValueError as exc:
        raise _value_error(exc) from exc


@llm_provider_router.get("/prompts")
async def get_prompts():
    return await asyncio.to_thread(registry.get_prompts)


@llm_provider_router.put("/prompts")
async def update_prompts(body: PromptsRequest):
    """Persist profile prompt overrides; a blank value restores the built-in prompt.

    Safe to save mid-batch: each batch snapshots the runtime at start
    (llm_description._run), so the running batch keeps the old prompt and any
    batch started afterwards picks up the new one.  The resulting generation-
    signature change only re-marks old descriptions stale for the CLI
    convergence path — the documented semantics of editing a prompt.
    """
    try:
        saved = await asyncio.to_thread(registry.set_prompts, body.model_dump())
    except ValueError as exc:
        raise _value_error(exc) from exc
    return {"prompts": saved, "defaults": registry.prompt_defaults()}


@llm_provider_router.get("/catalog")
async def get_catalog():
    return await asyncio.to_thread(registry.get_catalog_summary)


@llm_provider_router.post("/catalog/refresh")
async def refresh_catalog():
    try:
        return await asyncio.to_thread(registry.refresh_catalog)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@llm_provider_router.get("/catalog/{provider_id}/models")
async def get_catalog_models(provider_id: str, vision_only: bool = True):
    try:
        return await asyncio.to_thread(registry.get_catalog_models, provider_id, vision_only)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="catalog provider not found") from exc


@llm_provider_router.get("/catalog/{provider_id}/template")
async def get_catalog_template(provider_id: str):
    try:
        return await asyncio.to_thread(registry.catalog_provider_template, provider_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="catalog provider not found") from exc


@llm_provider_router.get("/model-cache/{provider_id}")
async def get_provider_model_cache(provider_id: str, base_url: str):
    try:
        return await asyncio.to_thread(registry.get_cached_provider_models, provider_id, base_url)
    except ValueError as exc:
        raise _value_error(exc) from exc


@llm_provider_router.post("/model-cache/{provider_id}/refresh")
async def refresh_provider_model_cache(provider_id: str, body: ProviderModelRefreshRequest):
    try:
        return await asyncio.to_thread(
            registry.refresh_provider_models,
            provider_id,
            body.base_url,
            body.api_key or "",
            body.use_saved_api_key,
            body.timeout,
            body.catalog_provider_id,
        )
    except ValueError as exc:
        raise _value_error(exc) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
