# PURPOSE: Lock fail-closed model tag catalog loading and lookup behavior.
# WHEN: Catalog schema, validation, or model tag resolution changes.
# MAINTAIN: Cover incomplete locales, categories, duplicates, counts, and unknown keys.
# DO NOT: Read media or use production databases.
from collections import Counter
import json
from pathlib import Path

import pytest


def _write_catalog(root: Path, entries, *, count=None):
    source_dir = root / "wd"
    source_dir.mkdir(parents=True)
    shard = source_dir / "part-000.jsonl"
    with shard.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    manifest = {
        "catalog_version": "test",
        "sources": {
            "wd": {
                "count": len(entries) if count is None else count,
                "model_id": "test-model",
                "model_sha256": "a" * 64,
                "shards": ["wd/part-000.jsonl"],
            }
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def _entry(**overrides):
    value = {
        "source": "wd",
        "raw_name": "blue_hair",
        "name_en": "blue_hair",
        "name_zh": "蓝发",
        "category_key": "general",
        "category_en": "General",
        "category_zh": "通用",
    }
    value.update(overrides)
    return value


def test_catalog_loads_complete_localized_entry(monkeypatch, tmp_path):
    _write_catalog(tmp_path, [_entry()])
    monkeypatch.setenv("AISMART_TAG_CATALOG_DIR", str(tmp_path))

    from services.tag_catalog import load_catalog, lookup_catalog_entry

    catalog = load_catalog("wd")
    assert catalog["blue_hair"]["name_zh"] == "蓝发"
    assert lookup_catalog_entry("wd", "blue_hair")["category_key"] == "general"


@pytest.mark.parametrize(
    "field,value",
    [
        ("name_en", ""),
        ("name_zh", ""),
        ("category_key", ""),
        ("category_en", ""),
        ("category_zh", ""),
    ],
)
def test_catalog_rejects_missing_required_locale_or_category(
    monkeypatch, tmp_path, field, value
):
    _write_catalog(tmp_path, [_entry(**{field: value})])
    monkeypatch.setenv("AISMART_TAG_CATALOG_DIR", str(tmp_path))

    from services.tag_catalog import CatalogMismatchError, load_catalog

    with pytest.raises(CatalogMismatchError):
        load_catalog("wd")


def test_catalog_rejects_duplicate_keys(monkeypatch, tmp_path):
    _write_catalog(tmp_path, [_entry(), _entry(name_zh="蓝色头发")])
    monkeypatch.setenv("AISMART_TAG_CATALOG_DIR", str(tmp_path))

    from services.tag_catalog import CatalogMismatchError, load_catalog

    with pytest.raises(CatalogMismatchError):
        load_catalog("wd")


def test_catalog_rejects_manifest_count_drift(monkeypatch, tmp_path):
    _write_catalog(tmp_path, [_entry()], count=2)
    monkeypatch.setenv("AISMART_TAG_CATALOG_DIR", str(tmp_path))

    from services.tag_catalog import CatalogMismatchError, load_catalog

    with pytest.raises(CatalogMismatchError):
        load_catalog("wd")


def test_catalog_unknown_model_key_is_a_mismatch(monkeypatch, tmp_path):
    _write_catalog(tmp_path, [_entry()])
    monkeypatch.setenv("AISMART_TAG_CATALOG_DIR", str(tmp_path))

    from services.tag_catalog import CatalogMismatchError, lookup_catalog_entry

    with pytest.raises(CatalogMismatchError, match="tag_catalog_mismatch"):
        lookup_catalog_entry("wd", "not_in_catalog")


def test_published_catalog_has_complete_three_source_coverage(monkeypatch):
    monkeypatch.delenv("AISMART_TAG_CATALOG_DIR", raising=False)

    from services.tag_catalog import load_catalog

    catalog = load_catalog()
    assert {source: len(entries) for source, entries in catalog.items()} == {
        "wd": 10861,
        "ram": 4585,
        "scene": 365,
    }
    assert all(
        entry["category_key"].lower() not in {"other", "__other__"}
        for entries in catalog.values()
        for entry in entries.values()
    )


def test_source_scoped_cache_loads_all_sources_sequentially(monkeypatch):
    monkeypatch.delenv("AISMART_TAG_CATALOG_DIR", raising=False)

    from services.tag_catalog import clear_catalog_cache, load_catalog

    clear_catalog_cache()
    try:
        assert len(load_catalog("wd")) == 10861
        assert len(load_catalog("ram")) == 4585
        assert len(load_catalog("scene")) == 365
    finally:
        clear_catalog_cache()


def test_canonical_name_passthrough_has_exact_approved_scope():
    from scripts.build_tag_catalog import (
        canonical_name_key_set_sha256,
        load_canonical_name_passthrough,
    )

    root = Path(__file__).resolve().parents[1]
    catalog_root = root / "config" / "tag_catalog"
    passthrough_root = catalog_root / "canonical_name_passthrough"
    approved = load_canonical_name_passthrough(passthrough_root)
    manifest = json.loads((catalog_root / "manifest.json").read_text(encoding="utf-8"))
    spec = manifest["canonical_name_passthrough"]

    assert len(approved) == 2754
    assert Counter(source for source, _ in approved) == {
        "wd": 2751,
        "ram": 3,
    }
    assert canonical_name_key_set_sha256(approved) == (
        "f6f5be317696ffc40c296496b5c516f193e0670dd2ffd4994ec63da7d9601b53"
    )
    assert spec["count"] == 2754
    assert spec["key_set_sha256"] == canonical_name_key_set_sha256(approved)
    assert spec["shards"] == [
        f"canonical_name_passthrough/part-{index:03d}.jsonl"
        for index in range(4)
    ]
    assert [item["count"] for item in spec["shard_evidence"]] == [900, 900, 900, 54]
    for item in spec["shard_evidence"]:
        shard = catalog_root / item["path"]
        lines = shard.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("<!-- PURPOSE:")
        assert len(lines) <= 901


def test_canonical_name_passthrough_rejects_cross_shard_duplicates(tmp_path):
    from scripts.build_tag_catalog import load_canonical_name_passthrough

    passthrough_root = tmp_path / "canonical_name_passthrough"
    passthrough_root.mkdir()
    row = {
        "source": "wd",
        "raw_name": "canonical_name",
        "reason": "user_approved_canonical_name",
    }
    payload = json.dumps(row, ensure_ascii=False) + "\n"
    (passthrough_root / "part-000.jsonl").write_text(payload, encoding="utf-8")
    (passthrough_root / "part-001.jsonl").write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate canonical-name key"):
        load_canonical_name_passthrough(passthrough_root)


def test_translation_policy_allows_only_exact_approved_english_values():
    from scripts.build_tag_catalog import validate_translation_policy

    approved = {("wd", "canonical_name")}
    valid_entries = {
        "wd": [
            _entry(
                raw_name="canonical_name",
                name_en="canonical_name",
                name_zh="Canonical Name",
                category_key="character",
            ),
            _entry(raw_name="policeman", name_en="policeman", name_zh="警察"),
        ]
    }
    validate_translation_policy(valid_entries, approved)

    invalid_entries = {
        "wd": valid_entries["wd"]
        + [_entry(raw_name="porch", name_en="porch", name_zh="porch")]
    }
    with pytest.raises(ValueError, match="unapproved untranslated value"):
        validate_translation_policy(invalid_entries, approved)


def test_catalog_audit_reports_approved_and_unapproved_english_separately():
    from scripts.audit_tag_catalog import summarize_source

    approved = {("wd", "canonical_name")}
    metrics = summarize_source(
        "wd",
        [
            _entry(
                raw_name="canonical_name",
                name_en="canonical_name",
                name_zh="canonical_name",
                category_key="character",
            ),
            _entry(raw_name="policeman", name_en="policeman", name_zh="警察"),
            _entry(raw_name="porch", name_en="porch", name_zh="porch"),
        ],
        approved,
    )

    assert metrics["total"] == 3
    assert metrics["ascii_only_name_zh"] == 2
    assert metrics["same_as_en"] == 2
    assert metrics["approved_passthrough"] == 1
    assert metrics["unapproved_ascii_only"] == 1
    assert metrics["unapproved_same_as_en"] == 1
    assert metrics["missing_translation"] == 0
    assert metrics["missing_category"] == 0
    assert metrics["other_category"] == 0
    assert metrics["duplicate_key"] == 0
