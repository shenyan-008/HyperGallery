# PURPOSE: Audit numeric WD and RAM completion, failures, and SQLite health.
# WHEN: Close a test-profile tag run without inspecting media, paths, or tag names.
# MAINTAIN: Bind source-specific tag counts to current signatures and eligible image IDs.
# DO NOT: Print file IDs, paths, labels, credentials, or media content; never write databases.
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SOURCES = {"tags_wd": "wd", "tags_ram": "ram"}


def _read_only(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30)


def audit_databases(files_path, tags_path, signatures_path, current_signatures):
    files = _read_only(files_path)
    tags = _read_only(tags_path)
    signatures = _read_only(signatures_path)
    try:
        eligible_ids = {
            int(row[0]) for row in files.execute(
                "SELECT id FROM files WHERE is_excluded=0 AND file_type='image'"
            )
        }
        report = {"eligible_files": len(eligible_ids)}
        for dimension, source in SOURCES.items():
            grouped = {
                int(file_id): int(count)
                for file_id, count in tags.execute(
                    "SELECT file_id, COUNT(*) FROM file_tags "
                    "WHERE source=? GROUP BY file_id",
                    (source,),
                )
                if int(file_id) in eligible_ids
            }
            signed_ids = {
                int(row[0]) for row in signatures.execute(
                    "SELECT file_id FROM artifact_sig "
                    "WHERE dimension=? AND signature=?",
                    (dimension, current_signatures[dimension]),
                )
                if int(row[0]) in eligible_ids
            }
            label_counts = list(grouped.values())
            report[dimension] = {
                "current_signatures": len(signed_ids),
                "tagged_files": len(grouped),
                "signed_with_tags": len(signed_ids & set(grouped)),
                "current_failures": int(signatures.execute(
                    "SELECT COUNT(*) FROM artifact_failure "
                    "WHERE dimension=? AND signature=?",
                    (dimension, current_signatures[dimension]),
                ).fetchone()[0]),
                "min_labels": min(label_counts) if label_counts else 0,
                "max_labels": max(label_counts) if label_counts else 0,
            }
        report["quick_check"] = {
            "files": files.execute("PRAGMA quick_check").fetchone()[0],
            "tags": tags.execute("PRAGMA quick_check").fetchone()[0],
            "signatures": signatures.execute("PRAGMA quick_check").fetchone()[0],
        }
        return report
    finally:
        signatures.close()
        tags.close()
        files.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--database-dir", required=True)
    args = parser.parse_args(argv)

    from scripts.run_named_profile import build_environment

    os.environ.update(build_environment(args.profile, args.source_dir, args.database_dir))
    import config
    from services.signatures import current_signatures

    print(json.dumps(audit_databases(
        config.DATABASE_PATH,
        config.TAGS_DB_PATH,
        config.ARTIFACT_SIG_DB_PATH,
        current_signatures(),
    ), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
