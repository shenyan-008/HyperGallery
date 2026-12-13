# PURPOSE: Diagnose thumbnail-source failures without exposing media or source paths.
# WHEN: A resumable thumbnail pass has systemic source/decode failures.
# MAINTAIN: Keep this read-only against business databases and report only numeric/classified evidence.
# DO NOT: Display images, emit source paths, write production tables, or mutate source libraries.
"""Read-only thumbnail source diagnosis for one Gallery profile."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _readonly_connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    connection.execute("PRAGMA query_only = ON")
    return connection


def _magic_kind(head: bytes) -> str:
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "webp"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "isobmff"
    if not head:
        return "empty"
    return "other"


def _sample_rows(files_db: Path, signature_db: Path, sample_size: int):
    connection = _readonly_connection(files_db)
    try:
        connection.execute(
            "ATTACH DATABASE ? AS sigdb",
            (signature_db.resolve().as_uri() + "?mode=ro",),
        )
        rows = connection.execute(
            """
            SELECT file.id, file.relative_path, file.absolute_path, file.extension, file.size
            FROM files AS file
            LEFT JOIN sigdb.artifact_sig AS sig
              ON sig.file_id=file.id AND sig.dimension='thumbnail'
            WHERE file.file_type='image' AND sig.file_id IS NULL
            ORDER BY file.id
            """
        ).fetchall()
    finally:
        connection.close()
    if not rows:
        return 0, []
    wanted = min(max(1, int(sample_size)), len(rows))
    indexes = sorted({index * (len(rows) - 1) // max(1, wanted - 1) for index in range(wanted)})
    return len(rows), [rows[index] for index in indexes]


def diagnose(database_dir: Path, profile: str, sample_size: int) -> dict:
    os.environ["AISMART_PROFILE"] = profile
    import config
    from PIL import Image
    from services.security import source_relative_path

    files_db = database_dir / f"{profile}_files.db"
    signature_db = database_dir / f"{profile}_thumb_sig.db"
    target_count, rows = _sample_rows(files_db, signature_db, sample_size)
    report = {
        "created_at": time.time(),
        "profile": profile,
        "read_only": True,
        "target_count": target_count,
        "sample_count": len(rows),
        "source_dir_exists": os.path.isdir(config.SOURCE_DIR),
        "extension_counts": {},
        "source_path_state": {},
        "file_size_state": {},
        "magic_counts": {},
        "pillow_verify": {},
        "sample_file_ids": [],
    }
    extensions = Counter()
    source_state = Counter()
    size_state = Counter()
    magic = Counter()
    pillow = Counter()
    for file_id, relative_path, absolute_path, extension, db_size in rows:
        resolved = source_relative_path(relative_path or "")
        report["sample_file_ids"].append(int(file_id))
        extensions[str(extension or "").lower()] += 1
        source_exists = os.path.isfile(resolved)
        absolute_matches = bool(absolute_path) and os.path.normcase(
            os.path.normpath(absolute_path)
        ) == os.path.normcase(os.path.normpath(resolved))
        source_state[
            "exists_and_db_path_matches" if source_exists and absolute_matches
            else "exists_but_db_path_differs" if source_exists
            else "source_missing"
        ] += 1
        if not source_exists:
            size_state["unavailable"] += 1
            magic["unavailable"] += 1
            pillow["unavailable"] += 1
            continue
        actual_size = os.path.getsize(resolved)
        size_state["matches_db" if int(db_size or 0) == actual_size else "differs_from_db"] += 1
        try:
            with open(resolved, "rb") as source:
                head = source.read(32)
            magic[_magic_kind(head)] += 1
        except OSError:
            magic["read_failed"] += 1
            pillow["read_failed"] += 1
            continue
        try:
            with Image.open(resolved) as image:
                image.verify()
            pillow["verified"] += 1
        except Exception as exc:
            pillow[exc.__class__.__name__] += 1
    report["extension_counts"] = dict(sorted(extensions.items()))
    report["source_path_state"] = dict(sorted(source_state.items()))
    report["file_size_state"] = dict(sorted(size_state.items()))
    report["magic_counts"] = dict(sorted(magic.items()))
    report["pillow_verify"] = dict(sorted(pillow.items()))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-dir", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.output}")
    report = diagnose(args.database_dir, args.profile, args.sample_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
