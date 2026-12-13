# PURPOSE: Audit numeric Places365 ranked top-25 persistence, failures, and SQLite health.
# WHEN: Monitor or close a test-profile scene run without inspecting media or source names.
# MAINTAIN: Bind counts to the current remote scene signature and eligible image IDs.
# DO NOT: Print file IDs, paths, labels, credentials, or media content; never write databases.
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _read_only(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30)


def audit_databases(files_path, tags_path, signatures_path, current_signature):
    files = _read_only(files_path)
    tags = _read_only(tags_path)
    signatures = _read_only(signatures_path)
    try:
        eligible_ids = {
            int(row[0]) for row in files.execute(
                "SELECT id FROM files WHERE is_excluded=0 AND file_type='image'"
            )
        }
        grouped = {
            int(file_id): tuple(int(value or 0) for value in values)
            for file_id, *values in tags.execute(
                "SELECT file_id,COUNT(*),COUNT(rank),MIN(rank),MAX(rank),"
                "COUNT(DISTINCT rank) FROM file_tags "
                "WHERE source='scene' GROUP BY file_id"
            )
        }
        sample_scene_tag = tags.execute(
            "SELECT tag_id, COUNT(DISTINCT file_id) AS file_count "
            "FROM file_tags WHERE source='scene' GROUP BY tag_id "
            "ORDER BY file_count DESC, tag_id LIMIT 1"
        ).fetchone()
        signed_ids = {
            int(row[0]) for row in signatures.execute(
                "SELECT file_id FROM artifact_sig WHERE dimension='scene' AND signature=?",
                (current_signature,),
            )
        }
        current_failures = int(signatures.execute(
            "SELECT COUNT(*) FROM artifact_failure "
            "WHERE dimension='scene' AND signature=?",
            (current_signature,),
        ).fetchone()[0])
        ranked_top25 = {
            file_id for file_id, values in grouped.items()
            if values == (25, 25, 1, 25, 25)
        }
        quick_checks = {
            "files": files.execute("PRAGMA quick_check").fetchone()[0],
            "tags": tags.execute("PRAGMA quick_check").fetchone()[0],
            "signatures": signatures.execute("PRAGMA quick_check").fetchone()[0],
        }
        return {
            "eligible_files": len(eligible_ids),
            "scene_tagged_files": len(set(grouped) & eligible_ids),
            "ranked_top25_files": len(ranked_top25 & eligible_ids),
            "current_signatures": len(signed_ids & eligible_ids),
            "signed_with_ranked_top25": len(
                signed_ids & ranked_top25 & eligible_ids
            ),
            "current_failures": current_failures,
            "min_scene_labels": min(values[0] for values in grouped.values()) if grouped else 0,
            "max_scene_labels": max(values[0] for values in grouped.values()) if grouped else 0,
            "sample_scene_tag_id": int(sample_scene_tag[0]) if sample_scene_tag else 0,
            "sample_scene_tag_file_count": int(sample_scene_tag[1]) if sample_scene_tag else 0,
            "quick_check": quick_checks,
        }
    finally:
        signatures.close()
        tags.close()
        files.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="test")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--database-dir", required=True)
    args = parser.parse_args(argv)

    from scripts.run_named_profile import build_environment

    os.environ.update(build_environment(args.profile, args.source_dir, args.database_dir))
    os.environ["AISMART_GPU_PROCESS_TRANSPORT"] = "worker-api"
    import config
    from services.signatures import scene_signature

    print(json.dumps(audit_databases(
        config.DATABASE_PATH,
        config.TAGS_SCENE_DB_PATH,
        config.SIG_DB_PATHS['scene'],
        scene_signature(),
    ), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
