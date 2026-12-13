# PURPOSE: Compare two face-scan databases without exposing source paths or media.
# WHEN: Validate hardware-specific face detection against an accepted numeric baseline.
# MAINTAIN: Keep both SQLite connections read-only and output only counts and file IDs.
# DO NOT: Read face BLOBs, file paths, or modify either database.
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3


def _counts(path: Path) -> dict[int, int]:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        return {
            int(file_id): int(face_count)
            for file_id, face_count in connection.execute(
                "SELECT file_id, face_count FROM face_scans ORDER BY file_id"
            )
        }
    finally:
        connection.close()


def compare_databases(baseline: Path, candidate: Path) -> dict:
    baseline_counts = _counts(Path(baseline))
    candidate_counts = _counts(Path(candidate))
    shared_ids = sorted(set(baseline_counts) & set(candidate_counts))
    return {
        "baseline_rows": len(baseline_counts),
        "baseline_faces": sum(baseline_counts.values()),
        "candidate_rows": len(candidate_counts),
        "candidate_faces": sum(candidate_counts.values()),
        "missing_candidate_ids": sorted(set(baseline_counts) - set(candidate_counts)),
        "extra_candidate_ids": sorted(set(candidate_counts) - set(baseline_counts)),
        "count_differences": [
            {
                "file_id": file_id,
                "baseline": baseline_counts[file_id],
                "candidate": candidate_counts[file_id],
                "delta": candidate_counts[file_id] - baseline_counts[file_id],
            }
            for file_id in shared_ids
            if baseline_counts[file_id] != candidate_counts[file_id]
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare_databases(args.baseline, args.candidate), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
