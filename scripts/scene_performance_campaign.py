# PURPOSE: Build and verify immutable Scene performance campaign v3 manifests.
# WHEN: Bind one campaign before any authorized isolated Scene measurement run.
# MAINTAIN: Recompute fixed scratch, six seeds, protected refs, contracts, target math, and digests.
# DO NOT: Accept legacy schemas, start runtimes, inspect media, mutate databases, or issue authorization.
"""Fail-closed Scene performance campaign v3 artifacts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from scripts.audit_tag_policy import has_reparse_component, sha256_file
from scripts.scene_pipeline_performance import (
    MAX_INFLIGHT_ITEMS,
    RESOURCE_KEYS,
    build_scene_cycle_file_ids,
)


CAMPAIGN_SCHEMA = "scene_performance_campaign.v3"
CAMPAIGN_SEED_DATABASES = (
    "wd", "ram", "scene", "user", "signatures", "aggregate",
)
CAMPAIGN_SOURCES = ("wd", "ram", "user")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True)
class VerifiedSceneCampaign:
    path: Path
    campaign_id: str
    migration_run_id: str
    campaign_digest: str
    source_files_digest: str
    source_files_database: Path
    available_file_ids_digest: str
    worker_model_digest: str
    measurement_contract_digest: str
    scratch_contract_digest: str
    authorization_contract_digest: str
    seed_digest: str
    seed_databases_digest: str
    required_protected_digest: str
    target_digest: str
    seed_file_ids: tuple[int, ...]
    target_file_ids: tuple[int, ...]
    target_count: int
    repository_root: Path
    repository_identity: tuple[int, int]
    approved_scratch_root: Path
    seed_databases: tuple[tuple[str, Path], ...]
    document: Mapping

    def source_store_map(self) -> dict[str, Path]:
        databases = self.seed_database_map()
        return {source: databases[source] for source in CAMPAIGN_SOURCES}

    def seed_database_map(self) -> dict[str, Path]:
        return dict(self.seed_databases)


def _duplicate_rejecting_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON value: {value}")


def _canonical_bytes(value) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ValueError("campaign contains a non-canonical JSON value") from exc


def _digest(value) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _digest_without(document: Mapping, field: str) -> str:
    payload = dict(document)
    payload.pop(field, None)
    return _digest(payload)


def _digest_text(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _strict_json(payload: bytes, label: str):
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_duplicate_rejecting_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not strict UTF-8 JSON") from exc


def _safe_id(value, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{label} must be one safe identifier")
    return value


def _positive_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _absolute_path(value, label: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{label} must be a path")
    raw = Path(value)
    if not raw.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    if has_reparse_component(raw):
        raise ValueError(f"{label} contains a reparse point")
    try:
        return raw.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"{label} does not exist: {raw}") from exc


def _directory(value, label: str) -> Path:
    path = _absolute_path(value, label)
    if not path.is_dir():
        raise FileNotFoundError(f"{label} is not a directory: {path}")
    return path


def _file(value, label: str) -> Path:
    path = _absolute_path(value, label)
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a regular file: {path}")
    return path


def _inside(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes the seed profile root") from exc


def _directory_reference(value, label: str) -> dict:
    path = _directory(value, label)
    details = path.stat()
    return {
        "path": str(path),
        "device": int(details.st_dev),
        "inode": int(details.st_ino),
    }


def _verify_directory_reference(value, label: str) -> Path:
    if not isinstance(value, Mapping) or set(value) != {
        "path", "device", "inode",
    }:
        raise ValueError(f"{label} identity fields are incomplete")
    path = _directory(value["path"], label)
    details = path.stat()
    actual = (int(details.st_dev), int(details.st_ino))
    expected = (value["device"], value["inode"])
    if (
        any(isinstance(item, bool) or not isinstance(item, int) for item in expected)
        or actual != expected
    ):
        raise ValueError(f"{label} physical identity mismatch")
    return path


def _path_reference(value, label: str) -> dict:
    path = _absolute_path(value, label)
    details = path.stat()
    return {
        "path": str(path),
        "device": int(details.st_dev),
        "inode": int(details.st_ino),
        "nlink": int(details.st_nlink),
    }


def _verify_path_reference(value, label: str) -> Path:
    if not isinstance(value, Mapping) or set(value) != {
        "path", "device", "inode", "nlink",
    }:
        raise ValueError(f"{label} identity fields are incomplete")
    path = _absolute_path(value["path"], label)
    details = path.stat()
    actual = (int(details.st_dev), int(details.st_ino), int(details.st_nlink))
    expected = (value["device"], value["inode"], value["nlink"])
    if (
        any(isinstance(item, bool) or not isinstance(item, int) for item in expected)
        or actual != expected
    ):
        raise ValueError(f"{label} physical identity mismatch")
    return path


def _json_reference(value, label: str) -> dict:
    path = _file(value, label)
    payload = path.read_bytes()
    document = _strict_json(payload, label)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "canonical_digest": _digest(document),
    }


def _verify_json_reference(value, label: str):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "sha256", "canonical_digest",
    }:
        raise ValueError(f"{label} reference fields are incomplete")
    path = _file(value["path"], label)
    payload = path.read_bytes()
    document = _strict_json(payload, label)
    raw = _digest_text(value["sha256"], f"{label} sha256")
    canonical = _digest_text(
        value["canonical_digest"], f"{label} canonical digest"
    )
    if hashlib.sha256(payload).hexdigest() != raw:
        raise ValueError(f"{label} sha256 mismatch")
    if _digest(document) != canonical:
        raise ValueError(f"{label} canonical digest mismatch")
    return path, document, raw, canonical


def _binary_reference(value, label: str) -> dict:
    path = _file(value, label)
    return {"path": str(path), "sha256": sha256_file(path)}


def _verify_binary_reference(value, label: str):
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{label} reference fields are incomplete")
    path = _file(value["path"], label)
    expected = _digest_text(value["sha256"], f"{label} sha256")
    if sha256_file(path) != expected:
        raise ValueError(f"{label} sha256 mismatch")
    return path, expected


def _seed_reference(value, label: str) -> dict:
    path = _file(value, label)
    details = path.stat()
    return {
        "path": str(path),
        "device": int(details.st_dev),
        "inode": int(details.st_ino),
        "nlink": int(details.st_nlink),
        "size_bytes": int(details.st_size),
        "sha256": sha256_file(path),
    }


def _verify_seed_reference(value, label: str):
    if not isinstance(value, Mapping) or set(value) != {
        "path", "device", "inode", "nlink", "size_bytes", "sha256",
    }:
        raise ValueError(f"{label} reference fields are incomplete")
    path = _file(value["path"], label)
    details = path.stat()
    actual = (
        int(details.st_dev), int(details.st_ino), int(details.st_nlink),
        int(details.st_size),
    )
    expected = tuple(
        value[key] for key in ("device", "inode", "nlink", "size_bytes")
    )
    if (
        any(isinstance(item, bool) or not isinstance(item, int) for item in expected)
        or actual != expected
    ):
        raise ValueError(f"{label} physical identity mismatch")
    expected_sha = _digest_text(value["sha256"], f"{label} sha256")
    if sha256_file(path) != expected_sha:
        raise ValueError(f"{label} sha256 mismatch")
    return path, expected_sha


def _available_file_ids(path: Path) -> tuple[int, ...]:
    """Read the complete files universe through SQLite query-only mode."""
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute(
            "SELECT id FROM files "
            "WHERE is_excluded=0 AND file_type='image' ORDER BY id"
        ).fetchall()
    finally:
        connection.close()
    values = tuple(_positive_int(row[0], "available file id") for row in rows)
    if not values or len(values) != len(set(values)):
        raise ValueError("files database IDs must be nonempty and unique")
    return values


def _json_pointer(document, pointer: str):
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("throughput evidence JSON pointer is invalid")
    current = document
    for encoded in pointer[1:].split("/"):
        token = encoded.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping) and token in current:
            current = current[token]
        elif isinstance(current, list) and token.isdigit():
            index = int(token)
            if index >= len(current):
                raise ValueError("throughput evidence JSON pointer is missing")
            current = current[index]
        else:
            raise ValueError("throughput evidence JSON pointer is missing")
    return current


def _positive_rate(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("throughput evidence value must be numeric")
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("throughput evidence value must be positive and finite")
    return rate


def build_scene_performance_campaign(
    *,
    campaign_id,
    migration_run_id,
    repository_root: Path,
    throughput_evidence_path: Path,
    throughput_json_pointer,
    seed_profile_root: Path,
    seed_profile_manifest: Path,
    source_files_manifest: Path,
    source_files_database: Path,
    seed_databases: Mapping[str, Path],
    required_protected_paths: Sequence[Path],
    worker_model: Path,
    measurement_contract: Path,
    scratch_contract: Path,
    authorization_contract: Path,
    seed_file_ids,
    gpu_warmup_items,
) -> dict:
    """Build, but do not write, one fully bound v3 campaign."""
    campaign_id = _safe_id(campaign_id, "campaign_id")
    migration_run_id = _safe_id(migration_run_id, "migration_run_id")
    repository = _directory(repository_root, "repository root")
    approved_root = _directory(
        repository / ".codex-runtime" / "tag-policy-scene-aggregate"
        / migration_run_id / "scratch",
        "approved scratch root",
    )
    throughput_ref = _json_reference(
        throughput_evidence_path, "throughput evidence"
    )
    _, throughput_doc, _, _ = _verify_json_reference(
        throughput_ref, "throughput evidence"
    )
    rate = _positive_rate(_json_pointer(throughput_doc, throughput_json_pointer))
    source_files_ref = _json_reference(
        source_files_manifest, "source files manifest"
    )
    _, source_files_doc, _, _ = _verify_json_reference(
        source_files_ref, "source files manifest"
    )
    available_ids = source_files_doc.get("file_ids")
    if not isinstance(available_ids, list):
        raise ValueError("source files manifest must declare file_ids")
    declared_available = tuple(
        _positive_int(value, "source file id") for value in available_ids
    )
    files_database_ref = _seed_reference(
        source_files_database, "source files database"
    )
    exact_available = _available_file_ids(
        Path(files_database_ref["path"])
    )
    if declared_available != exact_available:
        raise ValueError(
            "source files manifest does not match the files database"
        )
    available_digest = _digest(exact_available)
    available = set(exact_available)
    seed = tuple(_positive_int(value, "seed file id") for value in seed_file_ids)
    if not seed or len(seed) != len(set(seed)) or not set(seed) <= available:
        raise ValueError("seed file IDs are invalid or unavailable")
    if not isinstance(seed_databases, Mapping) or set(seed_databases) != set(
        CAMPAIGN_SEED_DATABASES
    ):
        raise ValueError("seed databases must contain exactly six required roles")
    seed_refs = {
        role: _seed_reference(seed_databases[role], f"{role} seed database")
        for role in CAMPAIGN_SEED_DATABASES
    }
    if not isinstance(required_protected_paths, Sequence) or isinstance(
        required_protected_paths, (str, bytes)
    ):
        raise TypeError("required protected paths must be a sequence")
    protected_by_path = {
        reference["path"]: reference
        for reference in (
            *(
                _path_reference(
                    Path(seed_refs[role]["path"]), f"{role} protected seed"
                )
                for role in CAMPAIGN_SEED_DATABASES
            ),
            _path_reference(
                Path(files_database_ref["path"]),
                "source files protected database",
            ),
            *(
                _path_reference(path, "required protected path")
                for path in required_protected_paths
            ),
        )
    }
    protected_refs = [
        protected_by_path[path] for path in sorted(protected_by_path)
    ]
    warmup = _positive_int(gpu_warmup_items, "gpu_warmup_items")
    ceiling = math.ceil(max(1.0, rate) * 8)
    target_count = warmup + math.ceil(ceiling * 300) + MAX_INFLIGHT_ITEMS
    target = build_scene_cycle_file_ids(seed, target_items=target_count)
    document = {
        "schema": CAMPAIGN_SCHEMA,
        "campaign_id": campaign_id,
        "migration_run_id": migration_run_id,
        "repository_root": _directory_reference(
            repository, "repository root"
        ),
        "approved_scratch_root": _directory_reference(
            approved_root, "approved scratch root"
        ),
        "throughput_evidence": {
            **throughput_ref,
            "json_pointer": throughput_json_pointer,
            "value": rate,
        },
        "seed_profile_root": _directory_reference(
            seed_profile_root, "seed profile root"
        ),
        "seed_profile_manifest": _json_reference(
            seed_profile_manifest, "seed profile manifest"
        ),
        "source_files_manifest": source_files_ref,
        "source_files_database": files_database_ref,
        "available_file_ids_digest": available_digest,
        "seed_databases": seed_refs,
        "seed_databases_digest": _digest(seed_refs),
        "required_protected_references": protected_refs,
        "required_protected_digest": _digest(protected_refs),
        "worker_model": _binary_reference(worker_model, "worker model"),
        "measurement_contract": _json_reference(
            measurement_contract, "measurement contract"
        ),
        "scratch_contract": _json_reference(
            scratch_contract, "scratch contract"
        ),
        "authorization_contract": _json_reference(
            authorization_contract, "authorization contract"
        ),
        "gpu_warmup_items": warmup,
        "verified_items_per_second": rate,
        "campaign_throughput_ceiling": ceiling,
        "max_inflight_items": MAX_INFLIGHT_ITEMS,
        "target_count": target_count,
        "seed_file_ids": list(seed),
        "target_file_ids": list(target),
        "seed_digest": _digest(seed),
        "target_digest": _digest(target),
        "ordered_resource_keys": list(RESOURCE_KEYS),
        "ordered_resource_digest": _digest(RESOURCE_KEYS),
    }
    document["campaign_digest"] = _digest(document)
    return document


def _validate_scene_performance_campaign(
    path: Path,
    document,
) -> VerifiedSceneCampaign:
    if not isinstance(path, Path):
        raise TypeError("campaign manifest must be a Path")
    expected_keys = {
        "schema", "campaign_id", "migration_run_id", "repository_root",
        "approved_scratch_root",
        "throughput_evidence", "seed_profile_root", "seed_profile_manifest",
        "source_files_manifest", "source_files_database",
        "available_file_ids_digest",
        "seed_databases", "seed_databases_digest",
        "required_protected_references", "required_protected_digest",
        "worker_model", "measurement_contract", "scratch_contract",
        "authorization_contract", "gpu_warmup_items",
        "verified_items_per_second", "campaign_throughput_ceiling",
        "max_inflight_items", "target_count", "seed_file_ids",
        "target_file_ids", "seed_digest", "target_digest",
        "ordered_resource_keys", "ordered_resource_digest", "campaign_digest",
    }
    if not isinstance(document, Mapping) or set(document) != expected_keys:
        raise ValueError("campaign manifest fields are incomplete")
    if document["schema"] != CAMPAIGN_SCHEMA:
        raise ValueError("campaign schema is unsupported")
    campaign_digest = _digest_text(document["campaign_digest"], "campaign digest")
    if _digest_without(document, "campaign_digest") != campaign_digest:
        raise ValueError("campaign digest mismatch")
    campaign_id = _safe_id(document["campaign_id"], "campaign_id")
    migration_run_id = _safe_id(
        document["migration_run_id"], "migration_run_id"
    )
    repository_root = _verify_directory_reference(
        document["repository_root"], "repository root"
    )
    approved_root = _verify_directory_reference(
        document["approved_scratch_root"], "approved scratch root"
    )
    expected_scratch_root = (
        repository_root
        / ".codex-runtime"
        / "tag-policy-scene-aggregate"
        / migration_run_id
        / "scratch"
    )
    if approved_root != expected_scratch_root:
        raise ValueError("approved scratch root is not the fixed campaign path")
    throughput = document["throughput_evidence"]
    if not isinstance(throughput, Mapping) or set(throughput) != {
        "path", "sha256", "canonical_digest", "json_pointer", "value",
    }:
        raise ValueError("throughput evidence fields are incomplete")
    _, throughput_doc, _, _ = _verify_json_reference(
        {key: throughput[key] for key in ("path", "sha256", "canonical_digest")},
        "throughput evidence",
    )
    rate = _positive_rate(
        _json_pointer(throughput_doc, throughput["json_pointer"])
    )
    if rate != _positive_rate(throughput["value"]) or rate != _positive_rate(
        document["verified_items_per_second"]
    ):
        raise ValueError("throughput evidence value mismatch")
    seed_profile_root = _verify_directory_reference(
        document["seed_profile_root"], "seed profile root"
    )
    profile_path, _, _, _ = _verify_json_reference(
        document["seed_profile_manifest"], "seed profile manifest"
    )
    _inside(profile_path, seed_profile_root, "seed profile manifest")
    _, source_files_doc, source_files_digest, _ = _verify_json_reference(
        document["source_files_manifest"], "source files manifest"
    )
    available_ids = source_files_doc.get("file_ids")
    if not isinstance(available_ids, list):
        raise ValueError("source files manifest must declare file_ids")
    declared_available = tuple(
        _positive_int(value, "source file id") for value in available_ids
    )
    source_files_database, _source_files_database_sha = _verify_seed_reference(
        document["source_files_database"], "source files database"
    )
    exact_available = _available_file_ids(source_files_database)
    available_file_ids_digest = _digest(exact_available)
    if (
        declared_available != exact_available
        or _digest_text(
            document["available_file_ids_digest"],
            "available file IDs digest",
        )
        != available_file_ids_digest
    ):
        raise ValueError(
            "source files manifest does not match the files database"
        )
    available = set(exact_available)
    databases = document["seed_databases"]
    if not isinstance(databases, Mapping) or set(databases) != set(
        CAMPAIGN_SEED_DATABASES
    ):
        raise ValueError("seed database references are incomplete")
    verified_databases = tuple(
        (
            role,
            _verify_seed_reference(
                databases[role], f"{role} seed database"
            )[0],
        )
        for role in CAMPAIGN_SEED_DATABASES
    )
    seed_databases_digest = _digest(databases)
    if _digest_text(
        document["seed_databases_digest"], "seed databases digest"
    ) != seed_databases_digest:
        raise ValueError("seed databases digest mismatch")
    protected = document["required_protected_references"]
    if not isinstance(protected, list) or not protected:
        raise ValueError("required protected references are incomplete")
    protected_paths = [
        _verify_path_reference(value, "required protected reference")
        for value in protected
    ]
    if (
        len(protected_paths) != len(set(protected_paths))
        or [str(value) for value in protected_paths]
        != sorted(str(value) for value in protected_paths)
    ):
        raise ValueError("required protected references are not unique and sorted")
    required_protected_digest = _digest(protected)
    if _digest_text(
        document["required_protected_digest"], "required protected digest"
    ) != required_protected_digest:
        raise ValueError("required protected digest mismatch")
    required_database_paths = {
        path for _, path in verified_databases
    } | {source_files_database}
    if not required_database_paths <= set(protected_paths):
        raise ValueError(
            "required protected references omit seed or files databases"
        )
    _, worker_digest = _verify_binary_reference(
        document["worker_model"], "worker model"
    )
    _, _, _, measurement_digest = _verify_json_reference(
        document["measurement_contract"], "measurement contract"
    )
    _, _, _, scratch_digest = _verify_json_reference(
        document["scratch_contract"], "scratch contract"
    )
    _, _, _, authorization_digest = _verify_json_reference(
        document["authorization_contract"], "authorization contract"
    )
    seed = tuple(
        _positive_int(value, "seed file id") for value in document["seed_file_ids"]
    )
    if not seed or len(seed) != len(set(seed)) or not set(seed) <= available:
        raise ValueError("campaign seed file IDs are invalid")
    warmup = _positive_int(document["gpu_warmup_items"], "gpu_warmup_items")
    ceiling = math.ceil(max(1.0, rate) * 8)
    target_count = warmup + math.ceil(ceiling * 300) + MAX_INFLIGHT_ITEMS
    target = build_scene_cycle_file_ids(seed, target_items=target_count)
    if (
        document["campaign_throughput_ceiling"] != ceiling
        or document["max_inflight_items"] != MAX_INFLIGHT_ITEMS
        or document["target_count"] != target_count
        or tuple(document["target_file_ids"]) != target
    ):
        raise ValueError("campaign target math mismatch")
    seed_digest = _digest(seed)
    target_digest = _digest(target)
    if (
        document["seed_digest"] != seed_digest
        or document["target_digest"] != target_digest
        or tuple(document["ordered_resource_keys"]) != RESOURCE_KEYS
        or document["ordered_resource_digest"] != _digest(RESOURCE_KEYS)
    ):
        raise ValueError("campaign fixed digest mismatch")
    return VerifiedSceneCampaign(
        path=path,
        campaign_id=campaign_id,
        migration_run_id=migration_run_id,
        campaign_digest=campaign_digest,
        source_files_digest=source_files_digest,
        source_files_database=source_files_database,
        available_file_ids_digest=available_file_ids_digest,
        worker_model_digest=worker_digest,
        measurement_contract_digest=measurement_digest,
        scratch_contract_digest=scratch_digest,
        authorization_contract_digest=authorization_digest,
        seed_digest=seed_digest,
        seed_databases_digest=seed_databases_digest,
        required_protected_digest=required_protected_digest,
        target_digest=target_digest,
        seed_file_ids=seed,
        target_file_ids=target,
        target_count=target_count,
        repository_root=repository_root,
        repository_identity=(
            int(document["repository_root"]["device"]),
            int(document["repository_root"]["inode"]),
        ),
        approved_scratch_root=approved_root,
        seed_databases=verified_databases,
        document=document,
    )


def load_scene_performance_campaign(path: Path) -> VerifiedSceneCampaign:
    """Reload v3 and independently verify every campaign binding."""
    if not isinstance(path, Path):
        raise TypeError("campaign manifest must be a Path")
    path = _file(path, "campaign manifest")
    return _validate_scene_performance_campaign(
        path,
        _strict_json(path.read_bytes(), "campaign manifest"),
    )


def load_scene_performance_campaign_held(held) -> VerifiedSceneCampaign:
    """Validate one campaign only from bytes already held by the caller."""
    path = getattr(held, "path", None)
    payload = getattr(held, "payload", None)
    document = getattr(held, "document", None)
    if (
        not isinstance(path, Path)
        or not isinstance(payload, bytes)
        or not isinstance(document, Mapping)
    ):
        raise TypeError("held campaign evidence is malformed")
    if _strict_json(payload, "campaign manifest") != document:
        raise ValueError("held campaign document does not match held bytes")
    return _validate_scene_performance_campaign(path, document)
