# PURPOSE: Runtime capability validation for CLI-exposed gallery pipeline knobs.
# WHEN: Validate --dim overrides before starting expensive processing.
# MAINTAIN: Only mark a knob supported when the executor consumes it.
# DO NOT: Accept a control here just because the parser can parse it.
from services import pipeline_config


_SOURCE_DIMS = {"search", "face", "tags_wd", "tags_ram", "scene", "color", "llm"}
_BATCH_DIMS = {"search", "scene"}


def validate_explicit_overrides(overrides):
    for dim, values in (overrides or {}).items():
        if dim not in pipeline_config.DIMENSIONS:
            raise ValueError("unknown dimension %r" % dim)
        for knob, value in values.items():
            _validate_knob(dim, knob, value)


def _validate_knob(dim, knob, value):
    if knob == "enabled":
        return
    if knob == "source":
        if dim not in _SOURCE_DIMS:
            raise ValueError("dimension %r source is not executor-bound" % dim)
        if value not in pipeline_config.SOURCES:
            raise ValueError("dimension %r has source=%r" % (dim, value))
        return
    if knob == "where":
        if value != "local":
            raise ValueError("dimension %r where=%r is not executor-bound" % (dim, value))
        return
    if knob == "batch":
        if dim not in _BATCH_DIMS:
            raise ValueError("dimension %r batch is not executor-bound" % dim)
        if value is not None and int(value) < 1:
            raise ValueError("dimension %r batch must be >= 1" % dim)
        return
    if knob == "device":
        raise ValueError("dimension %r device is not executor-bound" % dim)
    raise ValueError("unknown knob %r for dimension %r" % (knob, dim))
