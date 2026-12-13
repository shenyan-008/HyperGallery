# PURPOSE: Capture and compare one path-free numeric oracle for CLI, Docker, and restart acceptance.
# WHEN: Validate the final Gallery App against a complete sealed profile and its real local web API.
# MAINTAIN: Keep output deterministic, numeric or hashed, and enforce every locked Photos_TEST gate.
# DO NOT: Read media bytes, expose paths or labels, mutate databases, retry failures, or weaken counts.
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path, PurePosixPath
import sqlite3
from urllib.request import Request, urlopen

SCHEMA = "gallery-app-oracle"
SCHEMA_VERSION = 3
REQUIRED_DIMENSIONS = ("face", "scene", "search", "tags_ram", "tags_wd", "thumbnail")
TAG_STORE_SOURCES = ("wd", "ram", "scene", "user")
SCENE_TAGS_PER_IMAGE = 25


class GalleryAppAcceptanceError(RuntimeError):
    pass


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _connection(path: Path) -> sqlite3.Connection:
    if path.is_symlink() or not path.is_file():
        raise GalleryAppAcceptanceError(f"required database is missing: {path.name}")
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _tag_store_path(database_dir: Path, profile: str, source: str) -> Path:
    return database_dir / f"{profile}_tag_stores" / f"{profile}_tags_{source}.db"


def _live_profile_summary(database_dir: Path, library_dir: Path, profile: str, *,
                          expected_files: int, expected_images: int,
                          expected_databases: int) -> dict:
    if database_dir.is_symlink() or not database_dir.is_dir():
        raise GalleryAppAcceptanceError("profile directory is unavailable")
    if library_dir.is_symlink() or not library_dir.is_dir():
        raise GalleryAppAcceptanceError("library directory is unavailable")
    source_store_paths = [
        _tag_store_path(database_dir, profile, source)
        for source in TAG_STORE_SOURCES
    ]
    databases = (
        sorted(database_dir.glob(f"{profile}_*.db"))
        + source_store_paths
        + [_tag_store_path(database_dir, profile, "all")]
    )
    if len(databases) != expected_databases or any(
        path.is_symlink() or not path.is_file() for path in databases
    ):
        raise GalleryAppAcceptanceError("database count does not match the required profile")
    for path in databases:
        try:
            with closing(_connection(path)) as connection:
                result = connection.execute("PRAGMA quick_check").fetchone()
        except sqlite3.Error as error:
            raise GalleryAppAcceptanceError(f"SQLite validation failed: {path.name}") from error
        if not result or result[0] != "ok":
            raise GalleryAppAcceptanceError(f"SQLite quick_check failed: {path.name}")
    for source, path in zip(TAG_STORE_SOURCES, source_store_paths):
        with closing(_connection(path)) as connection:
            if source == "user":
                wrong = _scalar(
                    connection,
                    "SELECT COUNT(*) FROM file_tags WHERE source IN ('wd','ram','scene')",
                )
            else:
                wrong = _scalar(
                    connection,
                    "SELECT COUNT(*) FROM file_tags WHERE source<>?",
                    (source,),
                )
        if wrong:
            raise GalleryAppAcceptanceError(f"wrong-source rows in {source} tag store")
    with closing(_connection(database_dir / f"{profile}_files.db")) as connection:
        rows = connection.execute(
            "SELECT relative_path, file_type FROM files ORDER BY id"
        ).fetchall()
    images = 0
    seen = set()
    missing = 0
    for raw_relative, file_type in rows:
        relative = PurePosixPath(str(raw_relative or "").replace("\\", "/"))
        if (
            not relative.parts
            or relative.is_absolute()
            or ".." in relative.parts
            or any(part in {"", "."} for part in relative.parts)
        ):
            raise GalleryAppAcceptanceError("database contains an unsafe relative path")
        normalized = relative.as_posix()
        if normalized in seen:
            raise GalleryAppAcceptanceError("database contains duplicate relative paths")
        seen.add(normalized)
        images += int(str(file_type) == "image")
        if not library_dir.joinpath(*relative.parts).is_file():
            missing += 1
    if len(rows) != expected_files or images != expected_images or missing:
        raise GalleryAppAcceptanceError("live profile counts or source mount do not match")
    return {"database_count": len(databases)}


def _scalar(connection: sqlite3.Connection, query: str, parameters=()) -> int:
    return int(connection.execute(query, parameters).fetchone()[0] or 0)


def _json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise GalleryAppAcceptanceError(f"required JSON is missing: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GalleryAppAcceptanceError(f"invalid JSON: {path.name}") from error
    if not isinstance(value, dict):
        raise GalleryAppAcceptanceError(f"JSON object is required: {path.name}")
    return value


def _tag_association_summary(connection: sqlite3.Connection, source: str) -> dict:
    rows = connection.execute(
        "SELECT COUNT(*), COUNT(DISTINCT file_id) FROM file_tags WHERE source=?",
        (source,),
    ).fetchone()
    association_digest = hashlib.sha256()
    for file_id, name, confidence in connection.execute(
        "SELECT ft.file_id,t.name,ft.confidence "
        "FROM file_tags ft JOIN tags t ON t.id=ft.tag_id "
        "WHERE ft.source=? ORDER BY ft.file_id,t.name,ft.confidence",
        (source,),
    ):
        encoded = _canonical([
            int(file_id), source, str(name), int(confidence or 0)
        ])
        association_digest.update(len(encoded).to_bytes(8, "big"))
        association_digest.update(encoded)
    return {
        "rows": int(rows[0] or 0),
        "files": int(rows[1] or 0),
        "association_sha256": association_digest.hexdigest(),
    }


def tag_association_summaries(database_dir, profile: str) -> dict:
    database_dir = Path(database_dir).resolve()
    summaries = {}
    for source, key in (("wd", "tags_wd"), ("ram", "tags_ram")):
        with closing(_connection(_tag_store_path(database_dir, profile, source))) as connection:
            summaries[key] = _tag_association_summary(connection, source)
    return summaries


def _http_json(base_url: str, path: str, opener, timeout: float) -> object:
    request = Request(base_url.rstrip("/") + path, headers={"Accept": "application/json"})
    try:
        with opener(request, timeout=timeout) as response:
            if int(response.status) != 200:
                raise GalleryAppAcceptanceError(f"HTTP acceptance failed: {path}")
            return json.loads(response.read().decode("utf-8"))
    except GalleryAppAcceptanceError:
        raise
    except Exception as error:
        raise GalleryAppAcceptanceError(f"HTTP acceptance failed: {path}") from error


def _persistence(database_dir: Path, profile: str, *, expected_images: int,
                 expected_faces: int, expected_persons: int,
                 expected_search_dimension: int) -> dict:
    files_path = database_dir / f"{profile}_files.db"
    with closing(_connection(files_path)) as connection:
        files = {
            "total": _scalar(connection, "SELECT COUNT(*) FROM files"),
            "images": _scalar(connection, "SELECT COUNT(*) FROM files WHERE file_type='image'"),
            "excluded": _scalar(connection, "SELECT COUNT(*) FROM files WHERE is_excluded=1"),
        }
        search_paths = {
            int(file_id): str(relative_path)
            for file_id, relative_path in connection.execute(
                "SELECT id, relative_path FROM files WHERE file_type='image'"
            )
        }

    with closing(_connection(database_dir / f"{profile}_thumbnails.db")) as connection:
        thumbnails = _scalar(connection, "SELECT COUNT(*) FROM thumbnails")

    # Split-store routing: aggregate across per-dimension signature dbs + legacy.
    signature_paths = [
        database_dir / f"{profile}_{name}.db"
        for name in ("thumb_sig", "tag_sig", "face_sig", "search_sig", "color_sig")
    ]
    signature_paths.append(database_dir / f"{profile}_artifact_sig.db")
    signatures = {}
    failures = 0
    for signature_path in signature_paths:
        if not signature_path.is_file():
            continue
        with closing(_connection(signature_path)) as connection:
            for dimension, count in connection.execute(
                "SELECT dimension, COUNT(DISTINCT file_id) FROM artifact_sig GROUP BY dimension"
            ):
                signatures[str(dimension)] = int(signatures.get(str(dimension), 0)) + int(count)
            failures += _scalar(connection, "SELECT COUNT(*) FROM artifact_failure")

    with closing(_connection(database_dir / f"{profile}_faces.db")) as connection:
        face_scans = {
            "rows": _scalar(connection, "SELECT COUNT(*) FROM face_scans"),
            "declared_faces": _scalar(connection, "SELECT COALESCE(SUM(face_count),0) FROM face_scans"),
            "persons": _scalar(connection, "SELECT COUNT(*) FROM persons"),
            "face_rows": _scalar(connection, "SELECT COUNT(*) FROM faces"),
        }

    with closing(_connection(_tag_store_path(database_dir, profile, "scene"))) as connection:
        scene_file_ids = {
            int(row[0])
            for row in connection.execute(
                "SELECT DISTINCT file_id FROM file_tags WHERE source='scene'"
            )
        }
        rows = connection.execute(
            "SELECT COUNT(*), COUNT(DISTINCT file_id), "
            "SUM(CASE WHEN rank IS NULL THEN 1 ELSE 0 END), MIN(rank), MAX(rank) "
            "FROM file_tags WHERE source='scene'"
        ).fetchone()
        per_file = connection.execute(
            "SELECT MIN(amount), MAX(amount), MIN(distinct_ranks), MAX(distinct_ranks), "
            "SUM(CASE WHEN null_ranks<>0 OR min_rank<>1 OR max_rank<>25 "
            "OR distinct_ranks<>25 THEN 1 ELSE 0 END) FROM ("
            "SELECT COUNT(*) AS amount, COUNT(DISTINCT rank) AS distinct_ranks, "
            "SUM(CASE WHEN rank IS NULL THEN 1 ELSE 0 END) AS null_ranks, "
            "MIN(rank) AS min_rank, MAX(rank) AS max_rank "
            "FROM file_tags WHERE source='scene' GROUP BY file_id)"
        ).fetchone()
        scene = {
            "rows": int(rows[0] or 0),
            "files": int(rows[1] or 0),
            "min_per_file": int(per_file[0] or 0),
            "max_per_file": int(per_file[1] or 0),
            "null_ranks": int(rows[2] or 0),
            "min_rank": int(rows[3] or 0),
            "max_rank": int(rows[4] or 0),
            "min_distinct_ranks_per_file": int(per_file[2] or 0),
            "max_distinct_ranks_per_file": int(per_file[3] or 0),
            "invalid_rank_range_files": int(per_file[4] or 0),
            "current_image_ids_equal": scene_file_ids == set(search_paths),
        }
    ai_tags = tag_association_summaries(database_dir, profile)

    index_root = database_dir / f"{profile}_features.parquet.index"
    pointer = _json(index_root / "current.json")
    manifest_name = str(pointer.get("manifest") or "")
    relative = PurePosixPath(manifest_name)
    if not manifest_name or relative.is_absolute() or ".." in relative.parts:
        raise GalleryAppAcceptanceError("search pointer manifest is invalid")
    manifest = _json(index_root.joinpath(*relative.parts))
    if str(pointer.get("generation_signature")) != str(manifest.get("generation_signature")):
        raise GalleryAppAcceptanceError("search pointer and manifest signatures differ")
    index_name = str(manifest.get("index") or "")
    index_relative = PurePosixPath(index_name)
    if not index_name or index_relative.is_absolute() or ".." in index_relative.parts:
        raise GalleryAppAcceptanceError("search index path is invalid")
    if not index_root.joinpath(*index_relative.parts).is_file():
        raise GalleryAppAcceptanceError("search index file is missing")
    vector_name = str(manifest.get("vector_store") or "")
    vector_relative = PurePosixPath(vector_name)
    if (
        not vector_name
        or vector_relative.is_absolute()
        or ".." in vector_relative.parts
        or len(vector_relative.parts) != 1
    ):
        raise GalleryAppAcceptanceError("search vector store path is invalid")
    vector_store = database_dir.joinpath(*vector_relative.parts)
    if not vector_store.is_file():
        raise GalleryAppAcceptanceError("search vector store is missing")
    try:
        from services.search_artifact_publish import audit_current_generation

        search_audit = audit_current_generation(
            database_dir / f"{profile}_features.parquet",
            str(pointer.get("generation_signature")),
            expected_paths=search_paths,
        )
    except Exception as error:
        raise GalleryAppAcceptanceError("search Parquet/FAISS audit failed") from error
    search = {
        "vectors": int(search_audit["id_count"]),
        "dimension": int(search_audit["dimension"]),
        "active_vector_store": True,
        "id_sets_equal": True,
    }

    if files["images"] != expected_images or thumbnails != expected_images:
        raise GalleryAppAcceptanceError("image or thumbnail counts are incomplete")
    missing_dimensions = [
        dimension for dimension in REQUIRED_DIMENSIONS
        if signatures.get(dimension) != expected_images
    ]
    if missing_dimensions:
        raise GalleryAppAcceptanceError("signature counts are incomplete: " + ",".join(missing_dimensions))
    if failures:
        raise GalleryAppAcceptanceError("artifact failure table is not empty")
    if face_scans != {
        "rows": expected_images,
        "declared_faces": expected_faces,
        "persons": expected_persons,
        "face_rows": face_scans["face_rows"],
    }:
        raise GalleryAppAcceptanceError("face scan baseline does not match")
    if face_scans["face_rows"] != expected_faces:
        raise GalleryAppAcceptanceError("face rows do not match declared face detections")
    if scene != {
        "rows": expected_images * SCENE_TAGS_PER_IMAGE,
        "files": expected_images,
        "min_per_file": SCENE_TAGS_PER_IMAGE,
        "max_per_file": SCENE_TAGS_PER_IMAGE,
        "null_ranks": 0,
        "min_rank": 1,
        "max_rank": SCENE_TAGS_PER_IMAGE,
        "min_distinct_ranks_per_file": SCENE_TAGS_PER_IMAGE,
        "max_distinct_ranks_per_file": SCENE_TAGS_PER_IMAGE,
        "invalid_rank_range_files": 0,
        "current_image_ids_equal": True,
    }:
        raise GalleryAppAcceptanceError(
            "scene tags are not exactly ranks 1 through 25 for current images"
        )
    if any(value["files"] != expected_images or value["rows"] < expected_images
           for value in ai_tags.values()):
        raise GalleryAppAcceptanceError("WD/RAM tag associations are incomplete")
    if search["vectors"] != expected_images or search["dimension"] != expected_search_dimension:
        raise GalleryAppAcceptanceError("search manifest does not match the required profile")
    return {
        "files": files,
        "thumbnails": thumbnails,
        "signatures": signatures,
        "failures": failures,
        "face_scans": face_scans,
        "scene": scene,
        **ai_tags,
        "search": search,
    }


def _api(base_url: str, *, expected_files: int, expected_images: int,
         expected_persons: int, opener, timeout: float) -> dict:
    health = _http_json(base_url, "/health", opener, timeout)
    stats = _http_json(base_url, "/api/gallery/stats", opener, timeout)
    gallery = _http_json(
        base_url,
        "/api/gallery?page=1&per_page=50&sort_by=filename&sort_order=asc",
        opener,
        timeout,
    )
    impact = _http_json(base_url, "/api/impact", opener, timeout)
    persons = _http_json(base_url, "/api/faces/persons?page=1&page_size=100", opener, timeout)
    tags = _http_json(base_url, "/api/tags", opener, timeout)
    tree = _http_json(base_url, "/api/file_tree", opener, timeout)
    if health != {"status": "ok"}:
        raise GalleryAppAcceptanceError("health response is invalid")
    if int(stats.get("total", -1)) != expected_files or int((stats.get("by_type") or {}).get("image", -1)) != expected_images:
        raise GalleryAppAcceptanceError("gallery stats do not match the required profile")
    if int(gallery.get("total", -1)) != expected_files:
        raise GalleryAppAcceptanceError("gallery page is not backed by the required profile")
    dimensions = impact.get("dimensions") or {}
    for name in REQUIRED_DIMENSIONS:
        value = dimensions.get(name) or {}
        if (
            int(value.get("current", -1)) != expected_images
            or int(value.get("stale", -1)) != 0
            or int(value.get("missing", -1)) != 0
        ):
            raise GalleryAppAcceptanceError(f"impact dimension is incomplete: {name}")
    if int(persons.get("total", -1)) != expected_persons:
        raise GalleryAppAcceptanceError("people API does not match the required profile")
    person_items = persons.get("items") or []
    if expected_persons and (
        len(person_items) != expected_persons
        or any(int(item.get("file_count", 0) or 0) < 1 for item in person_items)
    ):
        raise GalleryAppAcceptanceError("people API has persons without linked files")
    gallery_numeric = [
        {
            "id": int(item.get("id", 0)),
            "relative_path_hash": _digest(str(item.get("relative_path", ""))),
            "file_type": str(item.get("file_type", "")),
        }
        for item in gallery.get("files") or []
    ]
    person_numeric = [
        {
            key: int(item.get(key, 0) or 0)
            for key in ("id", "face_count", "file_count", "is_hidden")
        }
        for item in persons.get("items") or []
    ]
    return {
        "gallery_total": int(gallery["total"]),
        "gallery_stats": stats,
        "gallery_page_digest": _digest(gallery_numeric),
        "impact": {
            name: {
                key: int((dimensions[name]).get(key, 0))
                for key in ("total", "current", "stale", "missing")
            }
            for name in REQUIRED_DIMENSIONS
        },
        "persons_total": int(persons["total"]),
        "persons_digest": _digest(person_numeric),
        "tags_digest": _digest(tags),
        "file_tree_digest": _digest(tree),
    }


def capture_oracle(database_dir, library_dir, profile: str, base_url: str, *,
                   expected_files=3977, expected_images=3967, expected_databases=13,
                   expected_faces=920, expected_persons=51,
                   expected_search_dimension=1152, opener=urlopen, timeout=30.0) -> dict:
    database_dir = Path(database_dir).resolve()
    library_dir = Path(library_dir).resolve()
    validation = _live_profile_summary(
        database_dir,
        library_dir,
        profile,
        expected_files=int(expected_files),
        expected_images=int(expected_images),
        expected_databases=int(expected_databases),
    )
    persistence = _persistence(
        database_dir,
        profile,
        expected_images=int(expected_images),
        expected_faces=int(expected_faces),
        expected_persons=int(expected_persons),
        expected_search_dimension=int(expected_search_dimension),
    )
    api = _api(
        base_url,
        expected_files=int(expected_files),
        expected_images=int(expected_images),
        expected_persons=int(expected_persons),
        opener=opener,
        timeout=float(timeout),
    )
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "profile": str(profile),
        "database_count": int(validation["database_count"]),
        "persistence": persistence,
        "api": api,
    }


def compare_oracles(expected: dict, actual: dict) -> dict:
    differing = [key for key in sorted(set(expected) | set(actual)) if expected.get(key) != actual.get(key)]
    if differing:
        raise GalleryAppAcceptanceError("oracle drift: " + ",".join(differing))
    return {"status": "passed", "oracle_sha256": _digest(expected)}


def _write_new(path: Path, payload: dict) -> None:
    if path.exists() or path.is_symlink():
        raise GalleryAppAcceptanceError(f"refusing to overwrite acceptance evidence: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--database-dir", type=Path, required=True)
    capture.add_argument("--library-dir", type=Path, required=True)
    capture.add_argument("--profile", default="test")
    capture.add_argument("--base-url", required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--expected-files", type=int, default=3977)
    capture.add_argument("--expected-images", type=int, default=3967)
    capture.add_argument("--expected-databases", type=int, default=13)
    capture.add_argument("--expected-faces", type=int, default=920)
    capture.add_argument("--expected-persons", type=int, default=51)
    capture.add_argument("--expected-search-dimension", type=int, default=1152)
    compare = commands.add_parser("compare")
    compare.add_argument("--expected", type=Path, required=True)
    compare.add_argument("--actual", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "capture":
        result = capture_oracle(
            args.database_dir, args.library_dir, args.profile, args.base_url,
            expected_files=args.expected_files,
            expected_images=args.expected_images,
            expected_databases=args.expected_databases,
            expected_faces=args.expected_faces,
            expected_persons=args.expected_persons,
            expected_search_dimension=args.expected_search_dimension,
        )
    else:
        result = compare_oracles(
            json.loads(args.expected.read_text(encoding="utf-8")),
            json.loads(args.actual.read_text(encoding="utf-8")),
        )
    _write_new(args.output, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
