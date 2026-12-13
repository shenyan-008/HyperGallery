# PURPOSE: Load and validate immutable source-local WD/RAM/Scene display catalogs.
# WHEN: Resolve model tag names and categories for API or UI presentation.
# MAINTAIN: Keep raw keys canonical and reject incomplete or unclassified catalog data.
# DO NOT: Translate user tags, mutate persistence, or silently fall back for model keys.
"""Load the immutable, source-local WD/RAM/Scene tag catalog."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import RLock
from typing import Any


MODEL_TAG_SOURCES = ("wd", "ram", "scene")
REQUIRED_ENTRY_FIELDS = (
    "source",
    "raw_name",
    "name_en",
    "name_zh",
    "category_key",
    "category_en",
    "category_zh",
)
_FORBIDDEN_CATEGORY_EN = {"other", "__other__"}
_FORBIDDEN_CATEGORY_ZH = {"其他", "未知", "未分类"}
_cache: dict[
    tuple[str, int, tuple[str, ...]],
    dict[str, dict[str, dict[str, Any]]],
] = {}
_cache_lock = RLock()


class CatalogMismatchError(RuntimeError):
    """Raised when a catalog is incomplete or does not match its manifest."""

    code = "tag_catalog_mismatch"

    def __init__(self, message: str):
        super().__init__(f"{self.code}: {message}")


def catalog_dir() -> Path:
    configured = os.environ.get("AISMART_TAG_CATALOG_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "config" / "tag_catalog"


def clear_catalog_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CatalogMismatchError(f"cannot read {path}") from exc
    if not isinstance(value, dict):
        raise CatalogMismatchError(f"expected object in {path}")
    return value


def _manifest_stamp(root: Path) -> tuple[Path, int]:
    manifest = root / "manifest.json"
    try:
        stamp = manifest.stat().st_mtime_ns
    except OSError as exc:
        raise CatalogMismatchError(f"manifest missing: {manifest}") from exc
    return manifest, stamp


def _validate_entry(entry: Any, source: str, seen: set[str]) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise CatalogMismatchError(f"{source} entry is not an object")
    missing = [field for field in REQUIRED_ENTRY_FIELDS if not isinstance(entry.get(field), str)]
    if missing:
        raise CatalogMismatchError(f"{source} entry missing fields: {','.join(missing)}")
    if entry["source"] != source:
        raise CatalogMismatchError(f"source mismatch for {entry['raw_name']!r}")
    raw_name = entry["raw_name"].strip()
    if not raw_name or raw_name in seen:
        raise CatalogMismatchError(f"duplicate or empty raw key: {raw_name!r}")
    if entry["name_en"] != raw_name:
        raise CatalogMismatchError(f"English key is not canonical: {raw_name!r}")
    if not entry["name_zh"].strip():
        raise CatalogMismatchError(f"missing Chinese name: {raw_name!r}")
    category_en = entry["category_en"].strip()
    category_zh = entry["category_zh"].strip()
    category_key = entry["category_key"].strip()
    if not category_key or not category_en or not category_zh:
        raise CatalogMismatchError(f"missing category: {raw_name!r}")
    if (
        category_key.lower() in _FORBIDDEN_CATEGORY_EN
        or category_en.lower() in _FORBIDDEN_CATEGORY_EN
        or category_zh in _FORBIDDEN_CATEGORY_ZH
    ):
        raise CatalogMismatchError(f"unclassified category: {raw_name!r}")
    seen.add(raw_name)
    normalized = dict(entry)
    normalized["raw_name"] = raw_name
    normalized["category_key"] = category_key
    normalized["category_en"] = category_en
    normalized["category_zh"] = category_zh
    return normalized


def _load_from_disk(
    root: Path, requested_sources: tuple[str, ...]
) -> dict[str, dict[str, dict[str, Any]]]:
    manifest_path, _ = _manifest_stamp(root)
    manifest = _read_json(manifest_path)
    source_specs = manifest.get("sources")
    if not isinstance(source_specs, dict):
        raise CatalogMismatchError("manifest sources missing")

    result: dict[str, dict[str, dict[str, Any]]] = {}
    for source in requested_sources:
        spec = source_specs.get(source)
        if not isinstance(spec, dict):
            raise CatalogMismatchError(f"manifest source missing: {source}")
        shards = spec.get("shards")
        count = spec.get("count")
        if not isinstance(shards, list) or not isinstance(count, int) or count < 0:
            raise CatalogMismatchError(f"invalid manifest contract: {source}")
        if not isinstance(spec.get("model_id"), str) or not spec["model_id"].strip():
            raise CatalogMismatchError(f"model metadata missing: {source}")
        if not isinstance(spec.get("model_sha256"), str) or len(spec["model_sha256"]) != 64:
            raise CatalogMismatchError(f"model hash missing: {source}")
        entries: dict[str, dict[str, Any]] = {}
        for shard_name in shards:
            if not isinstance(shard_name, str):
                raise CatalogMismatchError(f"invalid shard name: {source}")
            shard_path = (root / shard_name).resolve()
            if root.resolve() not in shard_path.parents:
                raise CatalogMismatchError(f"shard outside catalog: {shard_name}")
            try:
                lines = shard_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as exc:
                raise CatalogMismatchError(f"cannot read shard: {shard_name}") from exc
            if len(lines) > 900:
                raise CatalogMismatchError(f"shard exceeds 900 entries: {shard_name}")
            seen = set(entries)
            for line_number, line in enumerate(lines, 1):
                try:
                    raw_entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise CatalogMismatchError(f"invalid JSON at {shard_name}:{line_number}") from exc
                normalized = _validate_entry(raw_entry, source, seen)
                entries[normalized["raw_name"]] = normalized
        if len(entries) != count:
            raise CatalogMismatchError(
                f"count mismatch for {source}: manifest={count}, actual={len(entries)}"
            )
        result[source] = entries
    return result


def load_catalog(source: str | None = None) -> dict[str, Any]:
    """Return validated catalog data, optionally limited to one model source."""
    if source is not None and source not in MODEL_TAG_SOURCES:
        raise ValueError(f"invalid catalog source: {source!r}")
    root = catalog_dir()
    manifest_path, stamp = _manifest_stamp(root)
    requested_sources = MODEL_TAG_SOURCES if source is None else (source,)
    key = (str(root), stamp, requested_sources)
    with _cache_lock:
        catalog = _cache.get(key)
    if catalog is None:
        catalog = _load_from_disk(root, requested_sources)
        with _cache_lock:
            _cache[key] = catalog
    if source is None:
        return catalog
    return catalog[source]


def lookup_catalog_entry(source: str, raw_name: str) -> dict[str, Any]:
    """Resolve a persisted model key; unknown keys fail closed."""
    entry = load_catalog(source).get(str(raw_name))
    if entry is None:
        raise CatalogMismatchError(f"unknown {source} model key: {raw_name!r}")
    return entry


def category_definitions() -> dict[str, list[dict[str, str]]]:
    path = catalog_dir() / "category_definitions.json"
    data = _read_json(path)
    result = data.get("sources")
    if not isinstance(result, dict):
        raise CatalogMismatchError("category definitions missing sources")
    return result
