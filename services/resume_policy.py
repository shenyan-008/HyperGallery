# PURPOSE: Pure resume/change-detection policy used by the unified gallery CLI.
# WHEN: Resolve --resume-key and --change-key controls.
# MAINTAIN: Keep pure; callers handle all I/O.
# DO NOT: Read files, DBs, or hashes here.
SIGNALS = ("sha", "path", "name", "size", "mtime")
FREE_SIGNALS = frozenset({"path", "name", "size", "mtime"})

_DEFAULT_RESUME_KEY = {
    None: ("sha",),
    "local": ("sha",),
    "photos": ("sha",),
    "photos_test": ("sha",),
    "pictures": ("sha",),
}

_DEFAULT_CHANGE_KEY = {
    None: ("size", "mtime"),
    "local": ("size", "mtime"),
    "photos": ("size", "mtime"),
    "photos_test": ("size", "mtime"),
    "pictures": ("size", "mtime"),
}


def parse_policy(spec):
    parts = tuple(p.strip() for p in str(spec).split("+") if p.strip())
    if not parts:
        raise ValueError("empty policy spec")
    bad = [p for p in parts if p not in SIGNALS]
    if bad:
        raise ValueError("unknown signal(s) %r; valid signals are %r" % (bad, SIGNALS))
    return parts


def resume_policy_for(profile, override=None):
    return parse_policy(override) if override else _DEFAULT_RESUME_KEY.get(profile, _DEFAULT_RESUME_KEY[None])


def change_policy_for(profile, override=None):
    if override is not None:
        if str(override).strip().lower() == "none":
            return tuple()
        return parse_policy(override)
    return _DEFAULT_CHANGE_KEY.get(profile, _DEFAULT_CHANGE_KEY[None])


def _is_empty(value):
    return value is None or value == ""


def validate_policy(policy, sample_signals):
    missing = [signal for signal in policy if _is_empty(sample_signals.get(signal))]
    if missing:
        raise ValueError("policy %r requires missing signal(s) %r" % (tuple(policy), missing))


def resume_key(signals, policy):
    values = []
    for signal in policy:
        value = signals.get(signal)
        if _is_empty(value):
            return None
        values.append(value)
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def has_changed(old, new, change_policy):
    return any(old.get(signal) != new.get(signal) for signal in change_policy)


def signals_from_row(row):
    return {
        "sha": row.get("file_sha512", row.get("sha", "")) or "",
        "path": row.get("relative_path", row.get("path", "")) or "",
        "name": row.get("filename", row.get("name", "")) or "",
        "size": row.get("size", row.get("file_size")),
        "mtime": row.get("modified_time", row.get("mtime")),
    }
