# PURPOSE: Pure source-read policy helpers for CLI-controlled gallery processing.
# WHEN: Import before a long run needs HDD-friendly original-file read scheduling.
# MAINTAIN: Keep this module pure and environment-friendly.
# DO NOT: Read photo content, mutate DBs, or start processes here.
import os

MODE_PARALLEL = "parallel"
MODE_LEAF_SERIAL = "leaf-serial"
MODE_READ_ONCE_FANOUT = "read-once-fanout"
MODES = (MODE_PARALLEL, MODE_LEAF_SERIAL, MODE_READ_ONCE_FANOUT)
READ_ORDERS = ("path", "leaf-folder", "name", "mtime", "size")
LEAF_READ_ORDERS = ("path", "leaf-folder")

_ALIASES = {
    "parallel": MODE_PARALLEL,
    "hdd": MODE_LEAF_SERIAL,
    "hdd-sequential": MODE_LEAF_SERIAL,
    "sequential": MODE_LEAF_SERIAL,
    "leaf": MODE_LEAF_SERIAL,
    "leaf_serial": MODE_LEAF_SERIAL,
    "leaf-serial": MODE_LEAF_SERIAL,
    "read-once": MODE_READ_ONCE_FANOUT,
    "read_once": MODE_READ_ONCE_FANOUT,
    "read-once-fanout": MODE_READ_ONCE_FANOUT,
    "fanout": MODE_READ_ONCE_FANOUT,
}


def normalize_mode(value=None):
    raw = (value or os.environ.get("AISMART_SOURCE_READ_MODE") or MODE_PARALLEL).strip().lower()
    mode = _ALIASES.get(raw, raw)
    if mode not in MODES:
        raise ValueError("source_read_mode %r not in %r" % (value or raw, MODES))
    return mode


def normalize_read_order(value=None):
    order = (value or "path").strip().lower()
    if order not in READ_ORDERS:
        raise ValueError("read_order %r not in %r" % (value or order, READ_ORDERS))
    return order


def validate_read_order(source_read_mode, read_order):
    mode = normalize_mode(source_read_mode)
    order = normalize_read_order(read_order)
    if mode in (MODE_LEAF_SERIAL, MODE_READ_ONCE_FANOUT) and order not in LEAF_READ_ORDERS:
        raise ValueError("source-read-mode %s requires read_order path or leaf-folder, got %r" % (mode, read_order))
    return order


def worker_count(default_workers):
    if normalize_mode() == MODE_PARALLEL:
        return max(1, int(default_workers or 1))
    raw = os.environ.get("AISMART_SOURCE_READ_WORKERS")
    if not raw:
        return 1
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 1


def effective_concurrent(requested):
    return normalize_mode() == MODE_PARALLEL and bool(requested)
