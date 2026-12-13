# PURPOSE: Build a verified, non-overwriting old-format candidate from four authoritative tag stores.
# WHEN: Plan or apply an explicit split-to-legacy rollback with every database user stopped.
# MAINTAIN: Preserve all inputs, source semantics, generations, and failed pending candidates.
# DO NOT: Replace the canonical legacy database, activate a candidate, delete output, or retry failures.
"""Create a lossless legacy-format tag database candidate without activating it."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import uuid


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from services.tag_store import TAG_STORE_SOURCES


MODEL_SOURCES = ("wd", "ram", "scene")
COPY_BATCH_SIZE = 10_000


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _connect_read_only(path):
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=60.0)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _write_evidence(path, result):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _digest_rows(rows):
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        encoded = json.dumps(
            list(row), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        count += 1
    return count, digest.hexdigest()


def _source_where(source, alias="f"):
    if source in MODEL_SOURCES:
        return f"{alias}.source=?", (source,)
    return f"{alias}.source NOT IN ('wd','ram','scene')", ()


def _semantic_summary(connection, source):
    where, parameters = _source_where(source)
    rows = connection.execute(
        "SELECT f.source,f.file_id,t.name,f.confidence "
        "FROM file_tags f JOIN tags t ON t.id=f.tag_id WHERE "
        f"{where} ORDER BY f.source,f.file_id,t.name,f.confidence",
        parameters,
    )
    association_count, semantic_sha256 = _digest_rows(rows)
    counts = connection.execute(
        "SELECT COUNT(DISTINCT f.file_id),MIN(f.confidence),MAX(f.confidence) "
        f"FROM file_tags f WHERE {where}",
        parameters,
    ).fetchone()
    return {
        "association_count": association_count,
        "distinct_files": int(counts[0] or 0),
        "max_confidence": None if counts[2] is None else int(counts[2]),
        "min_confidence": None if counts[1] is None else int(counts[1]),
        "semantic_sha256": semantic_sha256,
    }


def _validate_tables(connection, label, *, require_generation):
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    required = {"tags", "file_tags"}
    if require_generation:
        required.add("tag_store_meta")
    missing = required - tables
    if missing:
        raise RuntimeError(f"{label} tables are missing: {sorted(missing)}")
    quick_check = connection.execute("PRAGMA quick_check").fetchone()
    if quick_check != ("ok",):
        raise RuntimeError(f"{label} quick_check failed: {quick_check}")


def _store_paths(split_directory, profile):
    return {
        source: split_directory / f"{profile}_tags_{source}.db"
        for source in TAG_STORE_SOURCES
    }


def _read_all_generations(paths):
    generations = {}
    for source in TAG_STORE_SOURCES:
        connection = _connect_read_only(paths[source])
        try:
            row = connection.execute(
                "SELECT generation FROM tag_store_meta WHERE id=1"
            ).fetchone()
        finally:
            connection.close()
        if row is None or int(row[0]) < 0:
            raise RuntimeError(f"{source} generation is invalid")
        generations[source] = int(row[0])
    return generations


def _input_hashes(legacy, paths):
    return {
        "legacy": _sha256(legacy),
        **{source: _sha256(paths[source]) for source in TAG_STORE_SOURCES},
    }


def _inspect_inputs(legacy, paths):
    legacy_connection = _connect_read_only(legacy)
    try:
        _validate_tables(legacy_connection, "legacy", require_generation=False)
        legacy_catalog = {
            str(row[0])
            for row in legacy_connection.execute("SELECT name FROM tags")
        }
        legacy_zero = {
            str(row[0])
            for row in legacy_connection.execute(
                "SELECT t.name FROM tags t LEFT JOIN file_tags f ON f.tag_id=t.id "
                "WHERE f.id IS NULL"
            )
        }
    finally:
        legacy_connection.close()

    expected = {}
    for source in TAG_STORE_SOURCES:
        connection = _connect_read_only(paths[source])
        try:
            _validate_tables(connection, source, require_generation=True)
            wrong_where = (
                "source<>?" if source in MODEL_SOURCES
                else "source IN ('wd','ram','scene')"
            )
            parameters = (source,) if source in MODEL_SOURCES else ()
            wrong_rows = int(connection.execute(
                f"SELECT COUNT(*) FROM file_tags WHERE {wrong_where}", parameters
            ).fetchone()[0])
            if wrong_rows:
                raise RuntimeError(f"{source} contains {wrong_rows} wrong-source rows")
            expected[source] = _semantic_summary(connection, source)
        finally:
            connection.close()
    return legacy_catalog, legacy_zero, expected


def _copy_legacy_database(legacy, pending):
    source = _connect_read_only(legacy)
    destination = sqlite3.connect(pending, timeout=60.0)
    try:
        source.backup(destination)
        destination.commit()
    finally:
        destination.close()
        source.close()


def _replace_associations(pending, paths):
    candidate = sqlite3.connect(pending, timeout=60.0)
    stores = {}
    try:
        candidate.execute("PRAGMA foreign_keys=ON")
        candidate.execute("BEGIN IMMEDIATE")
        candidate.execute("DELETE FROM file_tags")
        name_to_id = {
            str(name): int(tag_id)
            for tag_id, name in candidate.execute("SELECT id,name FROM tags")
        }
        for source in TAG_STORE_SOURCES:
            store = _connect_read_only(paths[source])
            stores[source] = store
            local_to_global = {}
            for local_id, name, created_time in store.execute(
                "SELECT id,name,created_time FROM tags ORDER BY id"
            ):
                name = str(name)
                global_id = name_to_id.get(name)
                if global_id is None:
                    cursor = candidate.execute(
                        "INSERT INTO tags(name,created_time) VALUES (?,?)",
                        (name, created_time),
                    )
                    global_id = int(cursor.lastrowid)
                    name_to_id[name] = global_id
                local_to_global[int(local_id)] = global_id

            cursor = store.execute(
                "SELECT file_id,tag_id,confidence,source "
                "FROM file_tags ORDER BY id"
            )
            while True:
                rows = cursor.fetchmany(COPY_BATCH_SIZE)
                if not rows:
                    break
                converted = []
                for file_id, local_tag_id, confidence, actual_source in rows:
                    try:
                        global_tag_id = local_to_global[int(local_tag_id)]
                    except KeyError as exc:
                        raise RuntimeError(
                            f"{source} association references missing tag {local_tag_id}"
                        ) from exc
                    converted.append((
                        int(file_id), global_tag_id, confidence, actual_source
                    ))
                candidate.executemany(
                    "INSERT INTO file_tags(file_id,tag_id,confidence,source) "
                    "VALUES (?,?,?,?)",
                    converted,
                )
        candidate.commit()
    except Exception:
        candidate.rollback()
        raise
    finally:
        for store in stores.values():
            store.close()
        candidate.close()


def _validate_candidate(connection, expected, legacy_catalog, legacy_zero):
    _validate_tables(connection, "candidate", require_generation=False)
    orphan_count = int(connection.execute(
        "SELECT COUNT(*) FROM file_tags f LEFT JOIN tags t ON t.id=f.tag_id "
        "WHERE t.id IS NULL"
    ).fetchone()[0])
    if orphan_count:
        raise RuntimeError(f"candidate contains {orphan_count} orphan associations")
    candidate_catalog = {
        str(row[0]) for row in connection.execute("SELECT name FROM tags")
    }
    missing_catalog = legacy_catalog - candidate_catalog
    if missing_catalog:
        raise RuntimeError("candidate lost legacy catalog tags")
    missing_zero = legacy_zero - candidate_catalog
    if missing_zero:
        raise RuntimeError("candidate lost zero-association legacy tags")

    sources = {
        source: _semantic_summary(connection, source)
        for source in TAG_STORE_SOURCES
    }
    for source in TAG_STORE_SOURCES:
        if sources[source] != expected[source]:
            raise RuntimeError(f"{source} rollback candidate semantic mismatch")

    tag_count = int(connection.execute("SELECT COUNT(*) FROM tags").fetchone()[0])
    visible_rows = connection.execute(
        "SELECT t.name,COUNT(DISTINCT f.file_id) "
        "FROM tags t LEFT JOIN file_tags f ON f.tag_id=t.id "
        "GROUP BY t.id ORDER BY t.name"
    )
    visible_count, visible_sha256 = _digest_rows(visible_rows)
    return {
        "legacy_catalog_tags_retained": len(legacy_catalog),
        "legacy_zero_association_tags_retained": len(legacy_zero),
        "orphan_count": 0,
        "quick_check": "ok",
        "tag_count": tag_count,
        "visible_tag_count": visible_count,
        "visible_tag_counts_sha256": visible_sha256,
    }, sources


def _validate_arguments(
    legacy_database, split_directory, profile, output_database, evidence_json
):
    raw_paths = (
        Path(legacy_database), Path(split_directory),
        Path(output_database), Path(evidence_json),
    )
    if not all(path.is_absolute() for path in raw_paths):
        raise ValueError("all database, directory, output, and evidence paths must be absolute")
    legacy = raw_paths[0].resolve()
    split = raw_paths[1].resolve()
    output = raw_paths[2].resolve()
    evidence = raw_paths[3].resolve()
    if not profile or any(character in profile for character in "\\/:"):
        raise ValueError("profile must be a non-empty filename component")
    if not legacy.is_file():
        raise FileNotFoundError(f"legacy database does not exist: {legacy}")
    if not split.is_dir():
        raise FileNotFoundError(f"split directory does not exist: {split}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {output.parent}")
    if not evidence.parent.is_dir():
        raise FileNotFoundError(f"evidence directory does not exist: {evidence.parent}")
    if output == legacy:
        raise ValueError("output database must not be the canonical legacy database")
    if output.exists():
        raise FileExistsError(f"output database already exists: {output}")
    if evidence.exists():
        raise FileExistsError(f"evidence already exists: {evidence}")
    if output == evidence:
        raise ValueError("output database and evidence path must differ")
    paths = _store_paths(split, profile)
    for source, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{source} split database does not exist: {path}")
        if output == path:
            raise ValueError("output database must not replace a split database")
    return legacy, split, output, evidence, paths


def build_legacy_tag_rollback_candidate(
    legacy_database,
    split_directory,
    profile,
    output_database,
    evidence_json,
    *,
    apply=False,
):
    legacy, split, output, evidence, paths = _validate_arguments(
        legacy_database, split_directory, profile, output_database, evidence_json
    )
    pending = output.parent / f".{output.name}.pending-{uuid.uuid4().hex}"
    input_hashes_before = _input_hashes(legacy, paths)
    result = {
        "apply": bool(apply),
        "candidate_database": str(output),
        "evidence": str(evidence),
        "input_sha256_before": input_hashes_before,
        "legacy_database": str(legacy),
        "pending_database": None,
        "profile": profile,
        "split_directory": str(split),
        "started_at": _utc_now(),
        "status": "running",
    }
    try:
        generations_before = _read_all_generations(paths)
        legacy_catalog, legacy_zero, expected = _inspect_inputs(legacy, paths)
        result["generations_before"] = generations_before
        result["expected_sources"] = expected
        if not apply:
            generations_after = _read_all_generations(paths)
            if generations_after != generations_before:
                raise RuntimeError("tag store generation changed during dry-run")
            input_hashes_after = _input_hashes(legacy, paths)
            if input_hashes_after != input_hashes_before:
                raise RuntimeError("input database changed during dry-run")
            result.update({
                "ended_at": _utc_now(),
                "generations_after": generations_after,
                "input_sha256_after": input_hashes_after,
                "status": "planned",
            })
            _write_evidence(evidence, result)
            return result

        result["pending_database"] = str(pending)
        _copy_legacy_database(legacy, pending)
        _replace_associations(pending, paths)
        candidate_connection = _connect_read_only(pending)
        try:
            candidate_summary, sources = _validate_candidate(
                candidate_connection, expected, legacy_catalog, legacy_zero
            )
        finally:
            candidate_connection.close()
        result["candidate"] = candidate_summary
        result["sources"] = sources

        generations_after = _read_all_generations(paths)
        result["generations_after"] = generations_after
        if generations_after != generations_before:
            raise RuntimeError("tag store generation changed during candidate construction")
        input_hashes_after = _input_hashes(legacy, paths)
        result["input_sha256_after"] = input_hashes_after
        if input_hashes_after != input_hashes_before:
            raise RuntimeError("input database changed during candidate construction")
        if output.exists():
            raise FileExistsError(f"output database appeared before publication: {output}")
        os.rename(pending, output)
        result.update({
            "candidate_sha256": _sha256(output),
            "ended_at": _utc_now(),
            "pending_database": None,
            "status": "published",
        })
        _write_evidence(evidence, result)
        return result
    except Exception as exc:
        result.update({
            "ended_at": _utc_now(),
            "error": str(exc),
            "error_type": type(exc).__name__,
            "status": "failed",
        })
        if pending.exists():
            result["pending_database"] = str(pending)
        try:
            result["input_sha256_after_failure"] = _input_hashes(legacy, paths)
        except Exception as hash_error:
            result["input_hash_error"] = f"{type(hash_error).__name__}: {hash_error}"
        _write_evidence(evidence, result)
        raise


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Plan or build a non-overwriting legacy tag rollback candidate."
    )
    parser.add_argument("--legacy-database", required=True, type=Path)
    parser.add_argument("--split-directory", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output-database", required=True, type=Path)
    parser.add_argument("--evidence-json", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    try:
        result = build_legacy_tag_rollback_candidate(
            args.legacy_database,
            args.split_directory,
            args.profile,
            args.output_database,
            args.evidence_json,
            apply=args.apply,
        )
    except Exception as exc:
        print(f"legacy tag rollback candidate failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
