# PURPOSE: Restore compatible Gallery face and tag artifacts into a new isolated profile copy.
# WHEN: A scan incident removed derived rows while compatible checkpoint copies still exist.
# MAINTAIN: Fail closed on identity/signature/count drift and refuse destination overwrite.
# DO NOT: Modify source profiles, overwrite destinations, restore unrelated data, or read media.
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3


def _ro(path: Path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _profile_identity(root: Path, profile: str):
    digest = hashlib.sha256()
    with closing(_ro(root / f"{profile}_files.db")) as connection:
        rows = connection.execute("SELECT id,relative_path FROM files ORDER BY id").fetchall()
    for file_id, relative_path in rows:
        digest.update(f"{int(file_id)}\0{relative_path}\n".encode("utf-8"))
    return len(rows), digest.hexdigest()


def _columns(connection, schema: str, table: str):
    return [row[1] for row in connection.execute(f"PRAGMA {schema}.table_info({table})")]


def _restore_faces(destination: Path, source: Path, profile: str, source_profile: str):
    target = destination / f"{profile}_faces.db"
    source_db = source / f"{source_profile}_faces.db"
    with sqlite3.connect(target) as connection:
        connection.execute("ATTACH DATABASE ? AS recovery", (str(source_db.resolve()),))
        main_columns = _columns(connection, "main", "faces")
        source_columns = _columns(connection, "recovery", "faces")
        if main_columns != source_columns:
            raise RuntimeError("face schema mismatch")
        columns = ",".join(f'"{name}"' for name in main_columns)
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM main.faces")
        connection.execute(
            f"INSERT INTO main.faces ({columns}) SELECT {columns} FROM recovery.faces"
        )
        connection.commit()
        face_rows = int(connection.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
        declared = int(connection.execute(
            "SELECT COALESCE(SUM(face_count),0) FROM face_scans"
        ).fetchone()[0])
        unlinked = int(connection.execute(
            "SELECT COUNT(*) FROM persons p WHERE p.face_count>0 AND NOT EXISTS "
            "(SELECT 1 FROM faces f WHERE f.person_id=p.id)"
        ).fetchone()[0])
        connection.execute("DETACH DATABASE recovery")
    if face_rows != declared or unlinked:
        raise RuntimeError("restored face rows do not match scans or persons")
    return face_rows


def _restore_tag_source(destination: Path, source: Path, profile: str,
                        source_profile: str, tag_source: str):
    if tag_source not in {"wd", "ram"}:
        raise ValueError(f"unsupported recovery tag source: {tag_source}")
    target = (
        destination / f"{profile}_tag_stores" / f"{profile}_tags_{tag_source}.db"
    )
    source_db = (
        source / f"{source_profile}_tag_stores"
        / f"{source_profile}_tags_{tag_source}.db"
    )
    with sqlite3.connect(target) as connection:
        connection.execute("ATTACH DATABASE ? AS recovery", (str(source_db.resolve()),))
        if _columns(connection, "main", "tags") != _columns(connection, "recovery", "tags"):
            raise RuntimeError("tag catalog schema mismatch")
        if _columns(connection, "main", "file_tags") != _columns(connection, "recovery", "file_tags"):
            raise RuntimeError("tag association schema mismatch")
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM main.file_tags")
        connection.execute("DELETE FROM main.tags")
        connection.execute(
            "INSERT INTO main.tags (id,name,created_time) "
            "SELECT id,name,created_time FROM recovery.tags"
        )
        connection.execute(
            "INSERT INTO main.file_tags (id,file_id,tag_id,confidence,source) "
            "SELECT id,file_id,tag_id,confidence,source FROM recovery.file_tags"
        )
        connection.execute(
            "UPDATE tag_store_meta SET generation=generation+1 WHERE id=1"
        )
        connection.commit()
        files = int(connection.execute(
            "SELECT COUNT(DISTINCT file_id) FROM file_tags"
        ).fetchone()[0])
        connection.execute("DETACH DATABASE recovery")
    return files


def _expected_dimension_files(destination: Path, profile: str, dimension: str):
    # Split-store routing: tag dimensions live in their own signature db since
    # the per-dimension signature split; unknown dimensions fall back to legacy.
    sig_name = {"tags_wd": "tag_sig", "tags_ram": "tag_sig"}.get(
        dimension, "artifact_sig"
    )
    with closing(_ro(destination / f"{profile}_{sig_name}.db")) as connection:
        return int(connection.execute(
            "SELECT COUNT(DISTINCT file_id) FROM artifact_sig WHERE dimension=?",
            (dimension,),
        ).fetchone()[0])


def recover_profile(base, face_source, wd_source, ram_source, destination, profile="test", *,
                    face_profile=None, wd_profile=None, ram_profile=None):
    roots = [Path(value).resolve() for value in (base, face_source, wd_source, ram_source)]
    source_profiles = [
        profile,
        face_profile or profile,
        wd_profile or profile,
        ram_profile or profile,
    ]
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite recovery destination: {destination}")
    identities = [
        _profile_identity(root, source_profile)
        for root, source_profile in zip(roots, source_profiles)
    ]
    if len(set(identities)) != 1:
        raise RuntimeError("recovery profiles do not have identical file IDs and relative paths")

    shutil.copytree(roots[0], destination)
    faces = _restore_faces(destination, roots[1], profile, source_profiles[1])
    wd_files = _restore_tag_source(destination, roots[2], profile, source_profiles[2], "wd")
    ram_files = _restore_tag_source(destination, roots[3], profile, source_profiles[3], "ram")
    if wd_files != _expected_dimension_files(destination, profile, "tags_wd"):
        raise RuntimeError("restored WD coverage does not match signatures")
    if ram_files != _expected_dimension_files(destination, profile, "tags_ram"):
        raise RuntimeError("restored RAM coverage does not match signatures")

    for database in sorted(destination.glob(f"{profile}_*.db")):
        with closing(_ro(database)) as connection:
            if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError(f"SQLite quick_check failed: {database.name}")
    return {
        "status": "recovered",
        "profile": profile,
        "files": identities[0][0],
        "identity_sha256": identities[0][1],
        "faces": faces,
        "wd_files": wd_files,
        "ram_files": ram_files,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--face-source", type=Path, required=True)
    parser.add_argument("--wd-source", type=Path, required=True)
    parser.add_argument("--ram-source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--profile", default="test")
    parser.add_argument("--face-profile")
    parser.add_argument("--wd-profile")
    parser.add_argument("--ram-profile")
    args = parser.parse_args(argv)
    result = recover_profile(
        args.base, args.face_source, args.wd_source, args.ram_source,
        args.destination, args.profile,
        face_profile=args.face_profile,
        wd_profile=args.wd_profile,
        ram_profile=args.ram_profile,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
