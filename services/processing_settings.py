# PURPOSE: Effective processing parameters with DB settings plus scoped CLI runtime overrides.
# WHEN: Use from generation/signature code that needs current thumbnail or dimension input settings.
# MAINTAIN: Runtime overrides must stay scoped to one processing run and must not write settings DB.
# DO NOT: Read source images, start jobs, or persist CLI-only overrides here.
"""Effective processing parameters with precedence: runtime override > web setting > ENV default > hardcoded.

The ENV-or-hardcoded default lives in config (config.THUMBNAIL_SHORT_EDGE / _QUALITY,
which already read AISMART_THUMB_* env vars). This module layers the persisted web
setting on top, and clamps to safe bounds so a bad stored value can never break generation.
"""
import contextvars

from services.settings_store import get_setting

INPUT_ORIGINAL = "original"
INPUT_THUMBNAIL = "thumbnail"
VALID_INPUT_SOURCES = (INPUT_ORIGINAL, INPUT_THUMBNAIL)

DIMENSION_INPUT_DEFAULTS = {
    "tags_wd": INPUT_THUMBNAIL,
    "tags_ram": INPUT_THUMBNAIL,
    "color": INPUT_THUMBNAIL,
    "scene": INPUT_THUMBNAIL,
    "search": INPUT_ORIGINAL,
    "face": INPUT_ORIGINAL,
    "llm": INPUT_ORIGINAL,
}

_runtime_dimension_input_sources = contextvars.ContextVar(
    "runtime_dimension_input_sources",
    default={},
)


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _int_setting_or(key, fallback):
    raw = get_setting(key)
    if raw is not None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    return fallback


def get_thumbnail_short_edge():
    import config
    return _clamp(_int_setting_or("thumbnail_short_edge", config.THUMBNAIL_SHORT_EDGE), 64, 4096)


def get_thumbnail_quality():
    import config
    return _clamp(_int_setting_or("thumbnail_quality", config.THUMBNAIL_QUALITY), 1, 100)


def dimension_input_key(dimension):
    return f"dimension_input_{dimension}"


def get_dimension_input_source(dimension):
    runtime = _runtime_dimension_input_sources.get()
    override = runtime.get(dimension)
    if override in VALID_INPUT_SOURCES:
        return override
    default = DIMENSION_INPUT_DEFAULTS.get(dimension, INPUT_ORIGINAL)
    raw = get_setting(dimension_input_key(dimension))
    if raw in VALID_INPUT_SOURCES:
        return raw
    return default


def set_runtime_dimension_input_sources(overrides):
    clean = {}
    for dimension, source in (overrides or {}).items():
        if dimension in DIMENSION_INPUT_DEFAULTS and source in VALID_INPUT_SOURCES:
            clean[dimension] = source
    return _runtime_dimension_input_sources.set(clean)


def reset_runtime_dimension_input_sources(token):
    _runtime_dimension_input_sources.reset(token)


def get_all_dimension_input_sources():
    return {dim: get_dimension_input_source(dim) for dim in DIMENSION_INPUT_DEFAULTS}


def is_valid_dimension_input_source(source):
    return source in VALID_INPUT_SOURCES
