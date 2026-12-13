"""Settings routes - read effective processing settings, set processing params."""
from fastapi import APIRouter
from pydantic import BaseModel

settings_router = APIRouter(prefix="/api", tags=["settings"])


class ThumbnailSettings(BaseModel):
    short_edge: int
    quality: int


class DimensionInputSettings(BaseModel):
    dimension: str
    source: str


@settings_router.get("/settings")
async def get_settings():
    from services.processing_settings import (
        get_thumbnail_short_edge,
        get_thumbnail_quality,
        get_all_dimension_input_sources,
    )
    return {
        "thumbnail_short_edge": get_thumbnail_short_edge(),
        "thumbnail_quality": get_thumbnail_quality(),
        "dimension_inputs": get_all_dimension_input_sources(),
    }


@settings_router.post("/settings/thumbnail")
async def set_thumbnail_settings(body: ThumbnailSettings):
    if not (64 <= body.short_edge <= 4096):
        return {"status": "error", "message": "short_edge must be in 64..4096"}
    if not (1 <= body.quality <= 100):
        return {"status": "error", "message": "quality must be in 1..100"}
    from services.settings_store import set_setting
    set_setting("thumbnail_short_edge", body.short_edge)
    set_setting("thumbnail_quality", body.quality)
    return {
        "status": "ok",
        "thumbnail_short_edge": body.short_edge,
        "thumbnail_quality": body.quality,
    }


@settings_router.post("/settings/dimension-input")
async def set_dimension_input(body: DimensionInputSettings):
    from services.processing_settings import (
        DIMENSION_INPUT_DEFAULTS,
        dimension_input_key,
        is_valid_dimension_input_source,
    )
    if body.dimension not in DIMENSION_INPUT_DEFAULTS:
        return {"status": "error", "message": "unknown dimension"}
    if not is_valid_dimension_input_source(body.source):
        return {"status": "error", "message": "source must be original or thumbnail"}
    from services.settings_store import set_setting
    set_setting(dimension_input_key(body.dimension), body.source)
    return {"status": "ok", "dimension": body.dimension, "source": body.source}
