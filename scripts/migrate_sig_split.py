# PURPOSE: One-time migration that splits per-dimension signature rows from the
#   legacy consolidated f_artifact_sig.db into per-dimension signature dbs
#   (config.SIG_DB_PATHS). Idempotent (INSERT OR REPLACE), dry-run capable,
#   hard-verified (per-dimension counts + sampled row equality) before any
#   --legacy-rename.
# WHEN: Run once per profile when introducing the per-dimension signature split.
# DO NOT: Run while any Gallery service/task is writing signatures; rename the
#   legacy db before verification passes; delete the legacy db automatically.
import argparse
import json
import os
import random
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MIGRATED_TABLES = ("artifact_sig", "artifact_failure")


def _readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    conn.execute("PRAGMA query_only=ON")
    return conn


_SPLIT_NAMES = {
    "thumbnail": "thumb_sig",
    "tags_wd": "tag_sig",
    "tags_ram": "tag_sig",
    "scene": "tag_sig",
    "face": "face_sig",
    "search": "search_sig",
    "color": "color_sig",
}


def _target_paths(profile: str, database_dir: Path) -> dict:
    """dimension -> target path derived from the database dir (mirrors config.SIG_DB_PATHS)."""
    return {
        dimension: database_dir / f"{profile}_{name}.db"
        for dimension, name in _SPLIT_NAMES.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Split per-dimension signatures out of the legacy signature db")
    parser.add_argument("--profile", required=True, help="gallery profile (sets AISMART_PROFILE)")
    parser.add_argument("--database-dir", required=True, help="profile database directory")
    parser.add_argument("--dry-run", action="store_true", help="report the plan without writing")
    parser.add_argument("--legacy-rename", action="store_true", help="rename legacy db to .legacy after verification")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--sample-size", type=int, default=100)
    args = parser.parse_args()

    os.environ["AISMART_PROFILE"] = args.profile
    database_dir = Path(args.database_dir).resolve()
    legacy = database_dir / f"{args.profile}_artifact_sig.db"
    if not legacy.is_file():
        print(json.dumps({"error": f"legacy signature db not found: {legacy}"}))
        return 2

    targets = _target_paths(args.profile, database_dir)
    unique_targets = sorted({str(p) for p in targets.values()})

    legacy_conn = _readonly(legacy)
    dimensions = sorted(
        {r[0] for r in legacy_conn.execute("SELECT DISTINCT dimension FROM artifact_sig")}
    )
    before = {}
    for dim in dimensions:
        before[dim] = {
            "sig": legacy_conn.execute(
                "SELECT COUNT(*) FROM artifact_sig WHERE dimension=?", (dim,)
            ).fetchone()[0],
            "failure": legacy_conn.execute(
                "SELECT COUNT(*) FROM artifact_failure WHERE dimension=?", (dim,)
            ).fetchone()[0],
        }
    plan = {
        "dimension": dim,
        "target": str(targets.get(dim, legacy)),
        "sig_rows": before[dim]["sig"],
        "failure_rows": before[dim]["failure"],
    }
    plan_rows = []
    for dim in dimensions:
        plan_rows.append({
            "dimension": dim,
            "target": str(targets.get(dim, legacy)),
            "sig_rows": before[dim]["sig"],
            "failure_rows": before[dim]["failure"],
        })
    report = {
        "legacy_db": str(legacy),
        "target_dbs": unique_targets,
        "started_at": time.time(),
        "dry_run": args.dry_run,
        "plan": plan_rows,
        "dimensions_migrated": dimensions,
        "dimensions_left_in_legacy": [],
    }

    if args.dry_run:
        print(json.dumps(report, indent=2))
        return 0

    # Migrate each dimension in batches (INSERT OR REPLACE = idempotent).
    migrated = {}
    for dim in dimensions:
        target = targets.get(dim, legacy)
        if target == legacy:
            report["dimensions_left_in_legacy"].append(dim)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        dest = sqlite3.connect(str(target), timeout=60)
        dest.execute("PRAGMA journal_mode=WAL")
        # Reuse the canonical schema (idempotent per path).
        from services.signature_store import _initialize_schema
        _initialize_schema(dest, str(target))
        total_sig = before[dim]["sig"]
        total_fail = before[dim]["failure"]
        moved_sig = moved_fail = 0
        if total_sig:
            cur = legacy_conn.execute(
                "SELECT file_id, dimension, signature, updated_at FROM artifact_sig "
                "WHERE dimension=? ORDER BY file_id",
                (dim,),
            )
            batch = []
            for row in cur:
                batch.append(row)
                if len(batch) >= args.batch_size:
                    dest.executemany(
                        "INSERT OR REPLACE INTO artifact_sig (file_id, dimension, signature, updated_at) VALUES (?,?,?,?)",
                        batch,
                    )
                    moved_sig += len(batch)
                    batch = []
            if batch:
                dest.executemany(
                    "INSERT OR REPLACE INTO artifact_sig (file_id, dimension, signature, updated_at) VALUES (?,?,?,?)",
                    batch,
                )
                moved_sig += len(batch)
        if total_fail:
            cur = legacy_conn.execute(
                "SELECT * FROM artifact_failure WHERE dimension=? ORDER BY file_id",
                (dim,),
            )
            cols = [c[0] for c in cur.description]
            placeholders = ",".join("?" for _ in cols)
            batch = []
            for row in cur:
                batch.append(row)
                if len(batch) >= args.batch_size:
                    dest.executemany(
                        f"INSERT OR REPLACE INTO artifact_failure ({','.join(cols)}) VALUES ({placeholders})",
                        batch,
                    )
                    moved_fail += len(batch)
                    batch = []
            if batch:
                dest.executemany(
                    f"INSERT OR REPLACE INTO artifact_failure ({','.join(cols)}) VALUES ({placeholders})",
                    batch,
                )
                moved_fail += len(batch)
        dest.commit()
        dest.close()
        migrated[dim] = {"target": str(target), "sig": moved_sig, "failure": moved_fail}

    # Hard verification: per-dimension counts + sampled row equality.
    errors = []
    for dim in dimensions:
        target = targets.get(dim, legacy)
        if target == legacy:
            continue
        dest = _readonly(target)
        got_sig = dest.execute(
            "SELECT COUNT(*) FROM artifact_sig WHERE dimension=?", (dim,)
        ).fetchone()[0]
        got_fail = dest.execute(
            "SELECT COUNT(*) FROM artifact_failure WHERE dimension=?", (dim,)
        ).fetchone()[0]
        dest.close()
        if got_sig != before[dim]["sig"]:
            errors.append(f"{dim} artifact_sig count mismatch: {got_sig} != {before[dim]['sig']}")
        if got_fail != before[dim]["failure"]:
            errors.append(f"{dim} artifact_failure count mismatch: {got_fail} != {before[dim]['failure']}")
        # Sampled equality on artifact_sig.
        sample_ids = random.sample(range(before[dim]["sig"]), min(args.sample_size, before[dim]["sig"])) if before[dim]["sig"] else []
        for offset in sample_ids:
            legacy_row = legacy_conn.execute(
                "SELECT file_id, dimension, signature, updated_at FROM artifact_sig "
                "WHERE dimension=? ORDER BY file_id LIMIT 1 OFFSET ?",
                (dim, offset),
            ).fetchone()
            if legacy_row is None:
                continue
            dest = _readonly(target)
            dest_row = dest.execute(
                "SELECT file_id, dimension, signature, updated_at FROM artifact_sig "
                "WHERE file_id=? AND dimension=?",
                (legacy_row[0], legacy_row[1]),
            ).fetchone()
            dest.close()
            if dest_row != legacy_row:
                errors.append(f"{dim} sampled row mismatch at file_id={legacy_row[0]}")
                break
    report["errors"] = errors
    report["verification"] = "PASS" if not errors else "FAIL"

    if errors:
        print(json.dumps(report, indent=2))
        return 1

    if args.legacy_rename:
        legacy_conn.close()
        renamed = legacy.with_name(legacy.name + ".legacy")
        if renamed.exists():
            report["legacy_rename"] = f"skipped: {renamed} already exists"
        else:
            legacy.rename(renamed)
            report["legacy_rename"] = str(renamed)
    else:
        report["legacy_rename"] = "not requested (--legacy-rename to rename)"

    report["finished_at"] = time.time()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
