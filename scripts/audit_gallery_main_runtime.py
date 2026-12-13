# PURPOSE: Collect path-free numeric evidence for Gallery App search, people, tags, and persisted indexes.
# WHEN: Diagnose the real Photos_TEST main Docker without reading or rendering media.
# MAINTAIN: Use read-only SQLite and HTTP requests; emit one compact JSON object.
# DO NOT: Read media bytes, expose names or paths, mutate databases, retry, or contact external hosts.
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from urllib.request import urlopen


def _connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _tag_store_path(database_dir: Path, profile: str, source: str) -> Path:
    return database_dir / f"{profile}_tag_stores" / f"{profile}_tags_{source}.db"


def _http(base_url: str, path: str):
    with urlopen(base_url.rstrip("/") + path, timeout=15) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {path}")
        return json.loads(response.read().decode("utf-8"))


def _faces(database_dir: Path, profile: str) -> dict:
    with closing(_connection(database_dir / f"{profile}_faces.db")) as connection:
        tables = [
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        table_rows = {
            table: int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table in tables
        }
        person_counts = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(face_count),0), "
            "SUM(CASE WHEN face_count > 0 THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN cover_face_id IS NOT NULL THEN 1 ELSE 0 END) FROM persons"
        ).fetchone()
    return {
        "table_rows": table_rows,
        "persons": {
            "total": int(person_counts[0] or 0),
            "declared_faces": int(person_counts[1] or 0),
            "with_faces": int(person_counts[2] or 0),
            "with_cover": int(person_counts[3] or 0),
        },
    }


def _tags(database_dir: Path, profile: str) -> dict:
    rows = []
    names = []
    for store_source in ("wd", "ram", "scene", "user"):
        path = _tag_store_path(database_dir, profile, store_source)
        with closing(_connection(path)) as connection:
            rows.extend(connection.execute(
                "SELECT ft.source, COUNT(*), COUNT(DISTINCT ft.file_id), "
                "COUNT(DISTINCT t.id) FROM file_tags ft "
                "JOIN tags t ON t.id=ft.tag_id GROUP BY ft.source ORDER BY ft.source"
            ).fetchall())
            names.extend(
                str(row[0] or "") for row in connection.execute("SELECT name FROM tags")
            )
    return {
        "sources": {
            str(source): {
                "rows": int(count),
                "files": int(files),
                "tags": int(tags),
            }
            for source, count, files, tags in rows
        },
        "total_tags": len(names),
        "ascii_only_tags": sum(name.isascii() for name in names),
        "non_ascii_tags": sum(not name.isascii() for name in names),
    }


def _search(database_dir: Path, profile: str) -> dict:
    index_root = database_dir / f"{profile}_features.parquet.index"
    pointer = json.loads((index_root / "current.json").read_text(encoding="utf-8"))
    manifest = json.loads((index_root / pointer["manifest"]).read_text(encoding="utf-8"))
    return {
        "vector_count": int(manifest.get("vector_count", -1)),
        "dimension": int(manifest.get("dimension", -1)),
        "indexed_parts": len(manifest.get("indexed_parts") or []),
        "index_present": (index_root / manifest["index"]).is_file(),
    }


def _profile_compatibility(database_dir: Path, profile: str) -> dict:
    digest = hashlib.sha256()
    with closing(_connection(database_dir / f"{profile}_files.db")) as connection:
        for file_id, relative_path in connection.execute(
            "SELECT id, relative_path FROM files ORDER BY id"
        ):
            digest.update(f"{int(file_id)}\0{relative_path}\n".encode("utf-8"))
        files = int(connection.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        hashed_files = int(connection.execute(
            "SELECT COUNT(*) FROM files WHERE file_sha512 IS NOT NULL AND file_sha512 != ''"
        ).fetchone()[0])
    signatures = {}
    # Split-store routing: each dimension lives in its own signature db.
    dim_paths = {
        "face": database_dir / f"{profile}_face_sig.db",
        "tags_wd": database_dir / f"{profile}_tag_sig.db",
        "tags_ram": database_dir / f"{profile}_tag_sig.db",
    }
    for dimension, signature_path in dim_paths.items():
        if signature_path.is_file():
            with closing(_connection(signature_path)) as connection:
                rows = connection.execute(
                    "SELECT signature, COUNT(DISTINCT file_id) FROM artifact_sig "
                    "WHERE dimension=? GROUP BY signature ORDER BY signature",
                    (dimension,),
                ).fetchall()
                signatures[dimension] = [
                    {"signature_sha256": hashlib.sha256(str(value).encode()).hexdigest(),
                     "files": int(count)}
                    for value, count in rows
                ]
    return {
        "files": files,
        "hashed_files": hashed_files,
        "file_id_path_sha256": digest.hexdigest(),
        "signatures": signatures,
    }


def audit(database_dir: Path, profile: str, base_url: str) -> dict:
    people = _http(base_url, "/api/faces/persons?page=1&page_size=100")
    tags = _http(base_url, "/api/tags")
    impact = _http(base_url, "/api/impact")
    items = people.get("items") or []
    return {
        "faces": _faces(database_dir, profile),
        "people_api": {
            "total": int(people.get("total", -1)),
            "returned": len(items),
            "face_count_sum": sum(int(item.get("face_count", 0) or 0) for item in items),
            "file_count_sum": sum(int(item.get("file_count", 0) or 0) for item in items),
            "with_nonzero_file_count": sum(int(item.get("file_count", 0) or 0) > 0 for item in items),
        },
        "tags": _tags(database_dir, profile),
        "tags_api": {
            "returned": len(tags),
            "localized_display": sum(
                str(item.get("display_name", item.get("name", "")))
                != str(item.get("name", ""))
                and not str(item.get("display_name", "")).isascii()
                for item in tags
            ),
            "untranslated_display": sum(
                str(item.get("display_name", item.get("name", "")))
                == str(item.get("name", ""))
                and str(item.get("name", "")).isascii()
                for item in tags
            ),
        },
        "search": _search(database_dir, profile),
        "impact": {
            name: {
                key: int(value.get(key, -1))
                for key in ("total", "current", "stale", "missing")
            }
            for name, value in (impact.get("dimensions") or {}).items()
        },
    }


def audit_recovery_candidates(root: Path, profile: str) -> dict:
    candidates = {}
    for faces_path in sorted(root.rglob(f"{profile}_faces.db")):
        database_dir = faces_path.parent
        tag_stores = database_dir / f"{profile}_tag_stores"
        if not all(
            _tag_store_path(database_dir, profile, source).is_file()
            for source in ("wd", "ram", "scene", "user")
        ):
            continue
        relative = database_dir.relative_to(root).as_posix() or "."
        candidates[relative] = {
            "faces": _faces(database_dir, profile),
            "tags": _tags(database_dir, profile),
        }
    return {"candidate_count": len(candidates), "candidates": candidates}


def audit_offline_profile(database_dir: Path, profile: str) -> dict:
    result = {
        "compatibility": _profile_compatibility(database_dir, profile),
        "faces": _faces(database_dir, profile),
        "tags": _tags(database_dir, profile),
    }
    index_root = database_dir / f"{profile}_features.parquet.index"
    if index_root.is_dir():
        result["search"] = _search(database_dir, profile)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--database-dir", type=Path)
    target.add_argument("--offline-database-dir", type=Path)
    target.add_argument("--candidate-root", type=Path)
    parser.add_argument("--profile", default="test")
    parser.add_argument("--base-url")
    args = parser.parse_args(argv)
    if args.candidate_root:
        result = audit_recovery_candidates(args.candidate_root, args.profile)
    elif args.offline_database_dir:
        result = audit_offline_profile(args.offline_database_dir, args.profile)
    else:
        if not args.base_url:
            parser.error("--base-url is required with --database-dir")
        result = audit(args.database_dir, args.profile, args.base_url)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
