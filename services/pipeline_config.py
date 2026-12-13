# PURPOSE: Unified, CLI-controllable gallery pipeline configuration.
# WHEN: CLI/process/supervisor code needs per-dimension and global run controls.
# MAINTAIN: Defaults mirror current behavior; explicit CLI overrides change behavior.
# DO NOT: Perform I/O or start jobs here.
from services import resume_policy, source_read_policy

DIMENSIONS = ("thumbnail", "search", "face", "tags_wd", "tags_ram", "scene", "color", "llm")
LOCATIONS = ("local", "remote")
SOURCES = ("original", "thumbnail")
READ_ORDERS = source_read_policy.READ_ORDERS
SOURCE_READ_MODES = source_read_policy.MODES

_BASE_DEFAULTS = {
    "thumbnail": dict(enabled=True, where="local", source="original", device="cpu", batch=None),
    "search": dict(enabled=True, where="local", source="original", device=None, batch=8),
    "face": dict(enabled=True, where="local", source="original", device=None, batch=None),
    "tags_wd": dict(enabled=True, where="local", source="thumbnail", device=None, batch=None),
    "tags_ram": dict(enabled=True, where="local", source="thumbnail", device=None, batch=None),
    "scene": dict(enabled=True, where="local", source="thumbnail", device=None, batch=32),
    "color": dict(enabled=True, where="local", source="thumbnail", device="cpu", batch=None),
    "llm": dict(enabled=False, where="local", source="original", device=None, batch=None),
}


class DimensionConfig:
    __slots__ = ("name", "enabled", "where", "source", "device", "batch")

    def __init__(self, name, enabled, where, source, device=None, batch=None):
        self.name = name
        self.enabled = bool(enabled)
        self.where = where
        self.source = source
        self.device = device
        self.batch = batch

    def as_dict(self):
        return dict(enabled=self.enabled, where=self.where, source=self.source,
                    device=self.device, batch=self.batch)


class PipelineConfig:
    def __init__(self, profile, dims, resume_key, change_key, compute_sha, read_order, source_read_mode):
        self.profile = profile
        self.dims = dims
        self.resume_key = resume_key
        self.change_key = change_key
        self.compute_sha = bool(compute_sha)
        self.read_order = read_order
        self.source_read_mode = source_read_mode

    def enabled_dimensions(self):
        return [dim for dim in DIMENSIONS if self.dims[dim].enabled]


def default_pipeline(profile=None, resume_key_override=None, change_key_override=None,
                     compute_sha=None, read_order="path",
                     source_read_mode=source_read_policy.MODE_PARALLEL):
    if read_order not in READ_ORDERS:
        raise ValueError("read_order %r not in %r" % (read_order, READ_ORDERS))
    mode = source_read_policy.normalize_mode(source_read_mode)
    source_read_policy.validate_read_order(mode, read_order)
    dims = {dim: DimensionConfig(dim, **_BASE_DEFAULTS[dim]) for dim in DIMENSIONS}
    return PipelineConfig(
        profile=profile,
        dims=dims,
        resume_key=resume_policy.resume_policy_for(profile, resume_key_override),
        change_key=resume_policy.change_policy_for(profile, change_key_override),
        compute_sha=False if compute_sha is None else bool(compute_sha),
        read_order=read_order,
        source_read_mode=mode,
    )


def _coerce_knob(knob, value):
    raw = value.strip()
    if knob == "enabled":
        return raw.lower() in ("1", "true", "yes", "on")
    if knob == "batch":
        return None if raw.lower() in ("", "none") else int(raw)
    if knob == "device":
        return None if raw.lower() == "none" else raw
    return raw


def parse_dim_overrides(specs):
    overrides = {}
    for spec in specs or []:
        if ":" not in spec:
            raise ValueError("bad --dim spec %r" % spec)
        name, items = spec.split(":", 1)
        name = name.strip()
        values = {}
        for item in items.split(","):
            if not item.strip():
                continue
            if "=" not in item:
                raise ValueError("bad knob %r in --dim %r" % (item, spec))
            knob, value = item.split("=", 1)
            values[knob.strip()] = _coerce_knob(knob.strip(), value)
        overrides.setdefault(name, {}).update(values)
    return overrides


def explicit_dimension_overrides(specs):
    return parse_dim_overrides(specs)


def explicit_source_overrides(overrides):
    sources = {}
    for dim, values in (overrides or {}).items():
        if "source" in values:
            sources[dim] = values["source"]
    return sources


def apply_overrides(pc, overrides):
    from services import pipeline_capabilities
    pipeline_capabilities.validate_explicit_overrides(overrides)
    for dim, values in overrides.items():
        if dim not in DIMENSIONS:
            raise ValueError("unknown dimension %r" % dim)
        dc = pc.dims[dim]
        for knob, value in values.items():
            if knob not in dc.__slots__ or knob == "name":
                raise ValueError("unknown knob %r for dimension %r" % (knob, dim))
            setattr(dc, knob, value)
    validate(pc)
    return pc


def resolve_pipeline(profile, dim_specs=None, resume_key=None, change_key=None,
                     compute_sha=None, read_order="path",
                     source_read_mode=source_read_policy.MODE_PARALLEL):
    pc = default_pipeline(profile, resume_key, change_key, compute_sha, read_order, source_read_mode)
    if dim_specs:
        apply_overrides(pc, parse_dim_overrides(dim_specs))
    else:
        validate(pc)
    return pc


def validate(pc):
    if pc.read_order not in READ_ORDERS:
        raise ValueError("read_order %r not in %r" % (pc.read_order, READ_ORDERS))
    if pc.source_read_mode not in SOURCE_READ_MODES:
        raise ValueError("source_read_mode %r not in %r" % (pc.source_read_mode, SOURCE_READ_MODES))
    source_read_policy.validate_read_order(pc.source_read_mode, pc.read_order)
    for dim in DIMENSIONS:
        dc = pc.dims[dim]
        if dc.where not in LOCATIONS:
            raise ValueError("dimension %r has where=%r" % (dim, dc.where))
        if dc.source not in SOURCES:
            raise ValueError("dimension %r has source=%r" % (dim, dc.source))
