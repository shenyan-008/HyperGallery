# PURPOSE: Safety gates for destructive Gallery database rebuild operations.
# WHEN: build_orchestrator or CLI needs to reset a generated database directory.
# MAINTAIN: Require explicit backup and three exact yes confirmations.
# DO NOT: Touch source photo libraries or silently delete database contents.
import json
import os
import time


def confirm_triple_yes(input_fn=input, output_fn=print):
    prompts = [
        "Type yes to confirm database rebuild: ",
        "Type yes to confirm the backup path is correct: ",
        "Type yes to confirm the profile and source path are correct: ",
    ]
    for prompt in prompts:
        try:
            answer = input_fn(prompt)
        except (EOFError, StopIteration):
            output_fn("rebuild refused: interactive yes confirmation is required")
            return False
        if answer != "yes":
            output_fn("rebuild refused: expected lowercase yes")
            return False
    return True


def archive_database_for_rebuild(database_dir, run_id):
    db_dir = os.path.abspath(database_dir)
    if not run_id:
        raise ValueError("run_id is required")
    if os.path.splitdrive(db_dir)[1] in ("\\", "/"):
        raise ValueError("refusing to archive a filesystem root")
    parent = os.path.dirname(db_dir)
    backup_dir = os.path.join(parent, "%s.rebuild-backup.%s" % (os.path.basename(db_dir), run_id))
    if os.path.exists(backup_dir):
        raise FileExistsError(backup_dir)
    os.makedirs(parent, exist_ok=True)
    if os.path.exists(db_dir):
        os.replace(db_dir, backup_dir)
    else:
        os.makedirs(backup_dir, exist_ok=True)
    os.makedirs(db_dir, exist_ok=True)
    manifest_path = os.path.join(backup_dir, "rebuild_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump({
            "run_id": run_id,
            "database_dir": db_dir,
            "backup_dir": backup_dir,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, fh, ensure_ascii=False, sort_keys=True, indent=2)
    return {"database_dir": db_dir, "backup_dir": backup_dir, "manifest_path": manifest_path}
