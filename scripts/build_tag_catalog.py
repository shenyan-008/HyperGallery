# PURPOSE: Build complete immutable WD/RAM/Scene display catalogs from pinned metadata.
# WHEN: Publish a new model-versioned tag vocabulary after translation and classification review.
# MAINTAIN: Refuse overwrite and require exact key coverage for every model source.
# DO NOT: Read media, call inference, mutate databases, or publish partial catalogs.
"""Build complete, immutable WD/RAM/Scene display catalogs from pinned metadata."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


WD_CATEGORY = {"0": "general", "4": "character", "9": "rating"}
MAX_SHARD_ENTRIES = 900
MODEL_SOURCES = ("wd", "ram", "scene")
CANONICAL_NAME_REASON = "user_approved_canonical_name"
CANONICAL_SHARD_HEADER = (
    "<!-- PURPOSE: Record the exact user-approved canonical names that remain untranslated; "
    "WHEN: Build or audit the immutable tag catalog; MAINTAIN: Keep keys source-qualified and "
    "deterministically sharded; DO NOT: Add inferred translations or remove approved names. -->"
)
EXPECTED_SOURCE_COUNTS = {"wd": 10861, "ram": 4585, "scene": 365}
EXPECTED_PASSTHROUGH_COUNTS = {"wd": 2751, "ram": 3, "scene": 0}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def load_jsonl(paths: list[Path], source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("source") != source:
                    raise ValueError(f"invalid {source} row: {path}:{line_number}")
                raw_name = row.get("raw_name")
                if not isinstance(raw_name, str) or not raw_name or raw_name in result:
                    raise ValueError(f"duplicate or empty {source} key: {raw_name!r}")
                result[raw_name] = row
    return result


def canonical_name_key_set_sha256(approved: set[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for source, raw_name in sorted(approved):
        digest.update(source.encode("utf-8"))
        digest.update(b"\0")
        digest.update(raw_name.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _canonical_name_paths(path: Path) -> tuple[list[Path], bool]:
    if path.is_file():
        return [path], False
    if not path.is_dir():
        raise ValueError(f"canonical-name path does not exist: {path}")
    children = sorted(path.iterdir(), key=lambda item: item.name)
    if any(not child.is_file() for child in children):
        raise ValueError(f"canonical-name directory contains a non-file entry: {path}")
    expected_names = [f"part-{index:03d}.jsonl" for index in range(len(children))]
    if [child.name for child in children] != expected_names:
        raise ValueError(f"canonical-name shard sequence is invalid: {path}")
    if not children:
        raise ValueError(f"canonical-name directory is empty: {path}")
    return children, True


def load_canonical_name_passthrough(path: Path) -> set[tuple[str, str]]:
    approved: set[tuple[str, str]] = set()
    paths, sharded = _canonical_name_paths(path)
    for shard_path in paths:
        row_count = 0
        with shard_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if line_number == 1 and line.rstrip("\r\n") == CANONICAL_SHARD_HEADER:
                    continue
                row_count += 1
                if sharded and row_count > MAX_SHARD_ENTRIES:
                    raise ValueError(f"canonical-name shard exceeds limit: {shard_path}")
                row = json.loads(line)
                if not isinstance(row, dict) or set(row) != {"source", "raw_name", "reason"}:
                    raise ValueError(f"invalid canonical-name row: {shard_path}:{line_number}")
                source = row.get("source")
                raw_name = row.get("raw_name")
                reason = row.get("reason")
                if (
                    source not in MODEL_SOURCES
                    or not isinstance(raw_name, str)
                    or not raw_name
                    or reason != CANONICAL_NAME_REASON
                ):
                    raise ValueError(f"invalid canonical-name value: {shard_path}:{line_number}")
                key = (source, raw_name)
                if key in approved:
                    raise ValueError(f"duplicate canonical-name key: {source}:{raw_name}")
                approved.add(key)
    return approved


def write_canonical_name_passthrough(
    output_dir: Path,
    approved: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=False)
    ordered = sorted(approved)
    shards = []
    for offset in range(0, len(ordered), MAX_SHARD_ENTRIES):
        shard_keys = ordered[offset:offset + MAX_SHARD_ENTRIES]
        shard_path = output_dir / f"part-{offset // MAX_SHARD_ENTRIES:03d}.jsonl"
        with shard_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(CANONICAL_SHARD_HEADER + "\n")
            for source, raw_name in shard_keys:
                row = {
                    "source": source,
                    "raw_name": raw_name,
                    "reason": CANONICAL_NAME_REASON,
                }
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        shards.append({
            "path": shard_path.relative_to(output_dir.parent).as_posix(),
            "count": len(shard_keys),
            "sha256": sha256(shard_path),
        })
    return shards


def validate_translation_policy(
    entries: dict[str, list[dict[str, str]]],
    approved: set[tuple[str, str]],
) -> None:
    entries_by_key = {
        (source, entry["raw_name"]): entry
        for source, source_entries in entries.items()
        for entry in source_entries
    }
    missing = approved - set(entries_by_key)
    if missing:
        source, raw_name = sorted(missing)[0]
        raise ValueError(f"canonical-name key is absent from the catalog: {source}:{raw_name}")

    for key, entry in entries_by_key.items():
        name_zh = entry["name_zh"]
        ascii_only = name_zh.isascii()
        same_as_en = name_zh == entry["name_en"]
        if key in approved:
            if not ascii_only:
                raise ValueError(
                    f"approved canonical display name must remain ASCII: {key[0]}:{key[1]}"
                )
        elif ascii_only or same_as_en:
            raise ValueError(f"unapproved untranslated value: {key[0]}:{key[1]}")


def load_category_definitions(path: Path) -> dict[str, dict[str, dict[str, str]]]:
    sources = load_json(path).get("sources")
    if not isinstance(sources, dict):
        raise ValueError("category definitions missing sources")
    result: dict[str, dict[str, dict[str, str]]] = {}
    for source in MODEL_SOURCES:
        definitions = sources.get(source)
        if not isinstance(definitions, list):
            raise ValueError(f"category definitions missing {source}")
        result[source] = {}
        for definition in definitions:
            key = definition.get("key") if isinstance(definition, dict) else None
            if not isinstance(key, str) or not key or key in result[source]:
                raise ValueError(f"invalid category key for {source}: {key!r}")
            if key.lower() in {"other", "__other__"}:
                raise ValueError(f"Other is forbidden for {source}")
            result[source][key] = {
                "name_en": str(definition.get("name_en", "")).strip(),
                "name_zh": str(definition.get("name_zh", "")).strip(),
            }
            if not all(result[source][key].values()):
                raise ValueError(f"category label missing for {source}:{key}")
    return result


def make_entry(
    source: str,
    raw_name: str,
    name_zh: str,
    category_key: str,
    categories: dict[str, dict[str, dict[str, str]]],
) -> dict[str, str]:
    name_zh = name_zh.strip()
    if not name_zh or "\ufffd" in name_zh:
        raise ValueError(f"missing or corrupt Chinese name: {source}:{raw_name}")
    category = categories[source].get(category_key)
    if category is None:
        raise ValueError(f"invalid category: {source}:{raw_name}:{category_key}")
    return {
        "source": source,
        "raw_name": raw_name,
        "name_en": raw_name,
        "name_zh": name_zh,
        "category_key": category_key,
        "category_en": category["name_en"],
        "category_zh": category["name_zh"],
    }


def build_wd(
    csv_path: Path,
    translation_paths: list[Path],
    categories: dict[str, dict[str, dict[str, str]]],
) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    translations = load_jsonl(translation_paths, "wd")
    source_names = [row["name"] for row in source_rows]
    if len(source_names) != len(set(source_names)) or set(source_names) != set(translations):
        raise ValueError("WD translation key set does not match selected_tags.csv")
    result = []
    for row in source_rows:
        raw_name = row["name"]
        declared_category = translations[raw_name].get("category_key")
        expected_category = WD_CATEGORY[row["category"]]
        if declared_category is not None and declared_category != expected_category:
            raise ValueError(f"WD category mismatch: {raw_name}")
        result.append(make_entry(
            "wd",
            raw_name,
            str(translations[raw_name].get("name_zh", "")),
            expected_category,
            categories,
        ))
    return result


def build_ram(
    labels_path: Path,
    classification_path: Path,
    categories: dict[str, dict[str, dict[str, str]]],
) -> list[dict[str, str]]:
    labels = load_json(labels_path)
    english = labels.get("tag_list")
    chinese = labels.get("tag_list_chinese")
    deleted = labels.get("delete_tag_index")
    if not isinstance(english, list) or not isinstance(chinese, list) or len(english) != len(chinese):
        raise ValueError("RAM English/Chinese label lists do not align")
    if not isinstance(deleted, list) or any(not isinstance(index, int) for index in deleted):
        raise ValueError("RAM delete_tag_index is invalid")
    active = [
        (str(raw_name), str(chinese[index]))
        for index, raw_name in enumerate(english)
        if index not in set(deleted)
    ]
    classifications = load_jsonl([classification_path], "ram")
    if len({raw_name for raw_name, _ in active}) != len(active):
        raise ValueError("RAM active labels contain duplicates")
    if {raw_name for raw_name, _ in active} != set(classifications):
        raise ValueError("RAM classification key set does not match active labels")
    return [
        make_entry(
            "ram",
            raw_name,
            name_zh,
            str(classifications[raw_name].get("category_key", "")),
            categories,
        )
        for raw_name, name_zh in active
    ]


def build_scene(
    metadata_path: Path,
    classified_path: Path,
    categories: dict[str, dict[str, dict[str, str]]],
) -> list[dict[str, str]]:
    class_to_idx = load_json(metadata_path).get("class_to_idx")
    if not isinstance(class_to_idx, dict):
        raise ValueError("Scene class_to_idx missing")
    source_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    classified = load_jsonl([classified_path], "scene")
    if len(source_names) != 365 or len(set(source_names)) != 365 or set(source_names) != set(classified):
        raise ValueError("Scene classification key set does not match 365 classes")
    return [
        make_entry(
            "scene",
            raw_name,
            str(classified[raw_name].get("name_zh", "")),
            str(classified[raw_name].get("category_key", classified[raw_name].get("category_en", ""))),
            categories,
        )
        for raw_name in source_names
    ]


def write_source(output_dir: Path, source: str, entries: list[dict[str, str]]) -> list[dict[str, Any]]:
    source_dir = output_dir / source
    source_dir.mkdir(parents=True, exist_ok=False)
    shards = []
    ordered = sorted(entries, key=lambda item: item["raw_name"])
    for offset in range(0, len(ordered), MAX_SHARD_ENTRIES):
        shard_entries = ordered[offset:offset + MAX_SHARD_ENTRIES]
        shard_path = source_dir / f"part-{offset // MAX_SHARD_ENTRIES:03d}.jsonl"
        with shard_path.open("x", encoding="utf-8", newline="\n") as handle:
            for entry in shard_entries:
                handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        shards.append({
            "path": shard_path.relative_to(output_dir).as_posix(),
            "count": len(shard_entries),
            "sha256": sha256(shard_path),
        })
    return shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-version", required=True)
    parser.add_argument("--canonical-name-passthrough", type=Path, required=True)
    parser.add_argument("--wd-tags-csv", type=Path, required=True)
    parser.add_argument("--wd-translation-jsonl", type=Path, action="append", required=True)
    parser.add_argument("--wd-model-sha256", required=True)
    parser.add_argument("--ram-label-json", type=Path, required=True)
    parser.add_argument("--ram-classification-jsonl", type=Path, required=True)
    parser.add_argument("--scene-metadata", type=Path, required=True)
    parser.add_argument("--scene-classified-jsonl", type=Path, required=True)
    parser.add_argument("--scene-model-sha256", required=True)
    parser.add_argument("--category-definitions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog_version = args.catalog_version.strip()
    if not catalog_version or catalog_version != args.catalog_version:
        raise ValueError("catalog version must be a non-empty exact value")
    if args.output_dir.exists():
        raise FileExistsError("catalog output already exists; refusing to overwrite")
    if len(args.wd_model_sha256) != 64 or len(args.scene_model_sha256) != 64:
        raise ValueError("model hashes must be SHA-256 values")
    approved = load_canonical_name_passthrough(args.canonical_name_passthrough)
    approved_counts = {
        source: sum(1 for item_source, _ in approved if item_source == source)
        for source in MODEL_SOURCES
    }
    if approved_counts != EXPECTED_PASSTHROUGH_COUNTS:
        raise ValueError(
            f"canonical-name counts drifted: expected={EXPECTED_PASSTHROUGH_COUNTS}, "
            f"actual={approved_counts}"
        )
    categories = load_category_definitions(args.category_definitions)
    entries = {
        "wd": build_wd(args.wd_tags_csv, args.wd_translation_jsonl, categories),
        "ram": build_ram(args.ram_label_json, args.ram_classification_jsonl, categories),
        "scene": build_scene(args.scene_metadata, args.scene_classified_jsonl, categories),
    }
    actual_counts = {source: len(value) for source, value in entries.items()}
    if actual_counts != EXPECTED_SOURCE_COUNTS:
        raise ValueError(
            f"catalog source counts drifted: expected={EXPECTED_SOURCE_COUNTS}, "
            f"actual={actual_counts}"
        )
    validate_translation_policy(entries, approved)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "manifest.json"
    passthrough_output = args.output_dir / "canonical_name_passthrough"
    passthrough_shards = write_canonical_name_passthrough(passthrough_output, approved)

    ram_labels = load_json(args.ram_label_json)
    source_specs = {
        "wd": {
            "model_id": "wd-eva02-large-tagger-v3",
            "model_sha256": args.wd_model_sha256,
            "vocabulary_sha256": sha256(args.wd_tags_csv),
        },
        "ram": {
            "model_id": str(ram_labels.get("model", "ram-plus")),
            "model_sha256": str(ram_labels.get("checkpoint_sha256", "")),
            "vocabulary_sha256": str(ram_labels.get("tag_list_sha256", "")),
        },
        "scene": {
            "model_id": "Places365-rope-vit-reg4-b14",
            "model_sha256": args.scene_model_sha256,
            "vocabulary_sha256": sha256(args.scene_metadata),
        },
    }
    for source in MODEL_SOURCES:
        ordered_entries = sorted(entries[source], key=lambda item: item["raw_name"])
        source_specs[source]["count"] = len(entries[source])
        source_specs[source]["raw_key_order_sha256"] = stable_json_sha256(
            [entry["raw_name"] for entry in ordered_entries]
        )
        source_specs[source]["category_assignment_sha256"] = stable_json_sha256(
            [
                [entry["raw_name"], entry["category_key"]]
                for entry in ordered_entries
            ]
        )
        shard_specs = write_source(args.output_dir, source, entries[source])
        source_specs[source]["shards"] = [item["path"] for item in shard_specs]
        source_specs[source]["shard_evidence"] = shard_specs

    manifest = {
        "catalog_version": catalog_version,
        "category_definitions_sha256": sha256(args.category_definitions),
        "canonical_name_passthrough": {
            "count": len(approved),
            "key_set_sha256": canonical_name_key_set_sha256(approved),
            "shards": [item["path"] for item in passthrough_shards],
            "shard_evidence": passthrough_shards,
        },
        "sources": source_specs,
    }
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({source: len(value) for source, value in entries.items()}))


if __name__ == "__main__":
    main()
