"""Export a read-only, evenly distributed face-embedding sample from SQLite.

The script deliberately never selects ``face_image`` or any source-media path.
It is useful for validating a remote face-clustering worker before a full run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np


def _readonly_connection(database: Path) -> sqlite3.Connection:
    uri = database.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def _read_sample(database: Path, sample_size: int) -> tuple[np.ndarray, np.ndarray, dict]:
    connection = _readonly_connection(database)
    try:
        count, first_id, last_id, embedding_bytes = connection.execute(
            """
            SELECT COUNT(*), MIN(id), MAX(id), length(embedding)
            FROM faces
            WHERE person_id IS NULL AND embedding IS NOT NULL
            """
        ).fetchone()
        if not count or first_id is None or last_id is None or not embedding_bytes:
            raise RuntimeError("no unassigned face embeddings are available")
        if embedding_bytes % 4:
            raise RuntimeError("face embedding bytes are not float32-aligned")
        target_count = min(int(count), sample_size)
        span = max(1, int(last_id) - int(first_id))
        rows: list[tuple[int, bytes]] = []
        seen_ids: set[int] = set()
        for position in range(target_count):
            target_id = int(first_id) + (span * position // target_count)
            row = connection.execute(
                """
                SELECT id, embedding
                FROM faces
                WHERE person_id IS NULL AND embedding IS NOT NULL AND id >= ?
                ORDER BY id
                LIMIT 1
                """,
                (target_id,),
            ).fetchone()
            if row and row[0] not in seen_ids and len(row[1]) == embedding_bytes:
                seen_ids.add(row[0])
                rows.append(row)
        if len(rows) < target_count:
            for row in connection.execute(
                """
                SELECT id, embedding
                FROM faces
                WHERE person_id IS NULL AND embedding IS NOT NULL
                ORDER BY id
                """
            ):
                if row[0] not in seen_ids and len(row[1]) == embedding_bytes:
                    seen_ids.add(row[0])
                    rows.append(row)
                if len(rows) == target_count:
                    break
        if len(rows) != target_count:
            raise RuntimeError(f"expected {target_count} usable embeddings, got {len(rows)}")
    finally:
        connection.close()

    ids = np.asarray([row[0] for row in rows], dtype=np.int64)
    embeddings = np.vstack([np.frombuffer(row[1], dtype=np.float32) for row in rows])
    digest = hashlib.sha256()
    for face_id, embedding in zip(ids, embeddings):
        digest.update(int(face_id).to_bytes(8, "little", signed=False))
        digest.update(embedding.tobytes())
    summary = {
        "database": str(database.resolve()),
        "selection": "evenly-spaced unassigned face ids; embedding columns only",
        "source_unassigned_count": int(count),
        "sample_count": int(len(ids)),
        "dimension": int(embeddings.shape[1]),
        "first_sample_id": int(ids.min()),
        "last_sample_id": int(ids.max()),
        "input_hash": digest.hexdigest(),
    }
    return ids, embeddings, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=1000)
    args = parser.parse_args()
    if args.sample_size < 1:
        raise ValueError("sample-size must be positive")
    if not args.database.is_file():
        raise FileNotFoundError(args.database)
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {args.output_dir}")

    ids, embeddings, summary = _read_sample(args.database, args.sample_size)
    args.output_dir.mkdir(parents=True)
    np.save(args.output_dir / "face_ids.npy", ids)
    np.save(args.output_dir / "embeddings.npy", embeddings)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
