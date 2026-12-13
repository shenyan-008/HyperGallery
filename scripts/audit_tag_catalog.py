# PURPOSE: Audit immutable WD/RAM/Scene catalog coverage without reading media or databases.
# WHEN: Run after building catalog shards and before API/UI acceptance.
# MAINTAIN: Fail closed on count, hash, locale, category, or shard drift.
# DO NOT: Modify catalog files, model assets, databases, or source media.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from services.tag_catalog import clear_catalog_cache, load_catalog
from scripts.build_tag_catalog import (
    EXPECTED_PASSTHROUGH_COUNTS,
    EXPECTED_SOURCE_COUNTS,
    MODEL_SOURCES,
    canonical_name_key_set_sha256,
    load_canonical_name_passthrough,
    stable_json_sha256,
    validate_translation_policy,
)


FORBIDDEN_CATEGORY_EN = {"other", "__other__"}
FORBIDDEN_CATEGORY_ZH = {"其他", "未知", "未分类"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def load_catalog_from(root: Path) -> dict:
    previous = os.environ.get("AISMART_TAG_CATALOG_DIR")
    try:
        os.environ["AISMART_TAG_CATALOG_DIR"] = str(root)
        clear_catalog_cache()
        return load_catalog()
    finally:
        if previous is None:
            os.environ.pop("AISMART_TAG_CATALOG_DIR", None)
        else:
            os.environ["AISMART_TAG_CATALOG_DIR"] = previous
        clear_catalog_cache()


def load_manifest_passthrough(
    catalog_dir: Path,
    manifest: dict,
) -> tuple[set[tuple[str, str]], dict]:
    spec = manifest.get("canonical_name_passthrough")
    if not isinstance(spec, dict):
        raise RuntimeError("manifest canonical-name passthrough is missing")
    relative_paths = spec.get("shards")
    if not isinstance(relative_paths, list) or not relative_paths:
        raise RuntimeError("manifest canonical-name passthrough shards are invalid")
    expected_paths = [
        f"canonical_name_passthrough/part-{index:03d}.jsonl"
        for index in range(len(relative_paths))
    ]
    if relative_paths != expected_paths:
        raise RuntimeError("manifest canonical-name passthrough shard sequence is invalid")
    catalog_root = catalog_dir.resolve()
    paths = [(catalog_root / relative_path).resolve() for relative_path in relative_paths]
    if any(catalog_root not in path.parents for path in paths):
        raise RuntimeError("canonical-name passthrough is outside catalog-dir")
    passthrough_root = catalog_root / "canonical_name_passthrough"
    approved = load_canonical_name_passthrough(passthrough_root)
    shard_evidence = [
        {
            "path": relative_path,
            "count": sum(
                1
                for line in path.read_text(encoding="utf-8").splitlines()
                if not line.startswith("<!-- PURPOSE:")
            ),
            "sha256": sha256(path),
        }
        for relative_path, path in zip(relative_paths, paths)
    ]
    actual = {
        "count": len(approved),
        "key_set_sha256": canonical_name_key_set_sha256(approved),
        "shards": relative_paths,
        "shard_evidence": shard_evidence,
    }
    if actual != spec:
        raise RuntimeError(
            f"canonical-name passthrough evidence mismatch: expected={spec}, actual={actual}"
        )
    return approved, actual


def summarize_source(
    source: str,
    entries: list[dict],
    approved: set[tuple[str, str]],
) -> dict:
    raw_names = [str(entry.get("raw_name", "")) for entry in entries]
    duplicate_key = len(raw_names) - len(set(raw_names))
    category_counts: dict[str, int] = {}
    missing_translation = 0
    ascii_only_name_zh = 0
    same_as_en = 0
    approved_passthrough = 0
    unapproved_ascii_only = 0
    unapproved_same_as_en = 0
    missing_category = 0
    other_category = 0

    for entry in entries:
        raw_name = str(entry.get("raw_name", ""))
        name_en = str(entry.get("name_en", ""))
        name_zh = str(entry.get("name_zh", ""))
        category_key = str(entry.get("category_key", "")).strip()
        category_en = str(entry.get("category_en", "")).strip()
        category_zh = str(entry.get("category_zh", "")).strip()
        key = (source, raw_name)
        is_approved = key in approved
        is_ascii = bool(name_zh) and name_zh.isascii()
        is_same = bool(name_zh) and name_zh == name_en

        missing_translation += int(not name_zh.strip())
        ascii_only_name_zh += int(is_ascii)
        same_as_en += int(is_same)
        approved_passthrough += int(is_approved)
        unapproved_ascii_only += int(is_ascii and not is_approved)
        unapproved_same_as_en += int(is_same and not is_approved)
        missing_category += int(not category_key or not category_en or not category_zh)
        other_category += int(
            category_key.lower() in FORBIDDEN_CATEGORY_EN
            or category_en.lower() in FORBIDDEN_CATEGORY_EN
            or category_zh in FORBIDDEN_CATEGORY_ZH
        )
        if category_key:
            category_counts[category_key] = category_counts.get(category_key, 0) + 1

    return {
        "total": len(entries),
        "missing_translation": missing_translation,
        "ascii_only_name_zh": ascii_only_name_zh,
        "same_as_en": same_as_en,
        "approved_passthrough": approved_passthrough,
        "unapproved_ascii_only": unapproved_ascii_only,
        "unapproved_same_as_en": unapproved_same_as_en,
        "missing_category": missing_category,
        "other_category": other_category,
        "duplicate_key": duplicate_key,
        "raw_key_order_sha256": stable_json_sha256(raw_names),
        "category_assignment_sha256": stable_json_sha256(
            [[raw_names[index], str(entry.get("category_key", ""))] for index, entry in enumerate(entries)]
        ),
        "category_counts": dict(sorted(category_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-dir", type=Path, required=True)
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--evidence-json", type=Path, required=True)
    args = parser.parse_args()

    catalog_dir = args.catalog_dir.resolve()
    manifest_path = args.manifest_json.resolve()
    evidence_path = args.evidence_json.resolve()
    if manifest_path != catalog_dir / "manifest.json":
        raise ValueError("manifest must be catalog-dir/manifest.json")
    if evidence_path.exists():
        raise FileExistsError(f"evidence already exists: {evidence_path}")

    manifest = load_json(manifest_path)
    if manifest.get("catalog_version") != "offline-general-zh-v2":
        raise RuntimeError("unexpected catalog version")
    catalogs = load_catalog_from(catalog_dir)
    approved, passthrough_evidence = load_manifest_passthrough(catalog_dir, manifest)
    approved_counts = {
        source: sum(1 for item_source, _ in approved if item_source == source)
        for source in MODEL_SOURCES
    }
    if approved_counts != EXPECTED_PASSTHROUGH_COUNTS:
        raise RuntimeError(
            f"canonical-name counts drifted: expected={EXPECTED_PASSTHROUGH_COUNTS}, "
            f"actual={approved_counts}"
        )

    baseline_dir = (REPOSITORY_ROOT / "config" / "tag_catalog").resolve()
    baseline_manifest = load_json(baseline_dir / "manifest.json")
    baseline_catalogs = catalogs if catalog_dir == baseline_dir else load_catalog_from(baseline_dir)
    if manifest.get("category_definitions_sha256") != baseline_manifest.get(
        "category_definitions_sha256"
    ):
        raise RuntimeError("category definitions hash drifted")

    entries_by_source = {
        source: list(catalogs[source].values())
        for source in MODEL_SOURCES
    }
    validate_translation_policy(entries_by_source, approved)

    source_evidence = {}
    strict_zero_fields = (
        "missing_translation",
        "unapproved_ascii_only",
        "unapproved_same_as_en",
        "missing_category",
        "other_category",
        "duplicate_key",
    )
    for source in MODEL_SOURCES:
        entries = entries_by_source[source]
        spec = manifest["sources"][source]
        baseline_spec = baseline_manifest["sources"][source]
        for field in ("count", "model_id", "model_sha256", "vocabulary_sha256"):
            if spec.get(field) != baseline_spec.get(field):
                raise RuntimeError(f"{source} {field} drifted from the committed baseline")
        shards = []
        for expected in spec["shard_evidence"]:
            path = catalog_dir / expected["path"]
            lines = path.read_text(encoding="utf-8").splitlines()
            actual_hash = sha256(path)
            if len(lines) != expected["count"] or actual_hash != expected["sha256"]:
                raise RuntimeError(f"shard evidence mismatch: {expected['path']}")
            if len(lines) > 900:
                raise RuntimeError(f"shard too large: {expected['path']}")
            shards.append({
                "path": expected["path"],
                "count": len(lines),
                "sha256": actual_hash,
            })
        if spec.get("shards") != [item["path"] for item in shards]:
            raise RuntimeError(f"{source} shard path list drifted")

        metrics = summarize_source(source, entries, approved)
        baseline_metrics = summarize_source(
            source,
            list(baseline_catalogs[source].values()),
            set(),
        )
        if metrics["total"] != EXPECTED_SOURCE_COUNTS[source]:
            raise RuntimeError(f"{source} source count drifted")
        if any(metrics[field] for field in strict_zero_fields):
            raise RuntimeError(
                f"{source} strict localization gate failed: "
                + ", ".join(f"{field}={metrics[field]}" for field in strict_zero_fields)
            )
        if metrics["approved_passthrough"] != EXPECTED_PASSTHROUGH_COUNTS[source]:
            raise RuntimeError(f"{source} approved canonical-name count drifted")
        if metrics["raw_key_order_sha256"] != baseline_metrics["raw_key_order_sha256"]:
            raise RuntimeError(f"{source} raw key order drifted")
        if metrics["category_assignment_sha256"] != baseline_metrics["category_assignment_sha256"]:
            raise RuntimeError(f"{source} category assignments drifted")
        if spec.get("raw_key_order_sha256") != metrics["raw_key_order_sha256"]:
            raise RuntimeError(f"{source} manifest raw key order hash mismatch")
        if spec.get("category_assignment_sha256") != metrics["category_assignment_sha256"]:
            raise RuntimeError(f"{source} manifest category assignment hash mismatch")

        source_evidence[source] = {
            **metrics,
            "model_id": spec["model_id"],
            "model_sha256": spec["model_sha256"],
            "vocabulary_sha256": spec["vocabulary_sha256"],
            "baseline_raw_key_order_sha256": baseline_metrics["raw_key_order_sha256"],
            "baseline_category_assignment_sha256": baseline_metrics[
                "category_assignment_sha256"
            ],
            "shards": shards,
        }

    evidence = {
        "status": "ok",
        "catalog_dir": str(catalog_dir),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "baseline_manifest": str(baseline_dir / "manifest.json"),
        "baseline_manifest_sha256": sha256(baseline_dir / "manifest.json"),
        "canonical_name_passthrough": passthrough_evidence,
        "sources": source_evidence,
    }
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    with evidence_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(evidence, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(evidence, ensure_ascii=False))


if __name__ == "__main__":
    main()
