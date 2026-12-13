# PURPOSE: Product-level Gallery build/rebuild planning shared by CLI and web routes.
# WHEN: cli.py build/rebuild or build routes need a safe execution plan.
# MAINTAIN: Keep destructive work behind rebuild_safety; keep source libraries read-only.
# DO NOT: Read image bytes, scan production libraries, or reset databases while planning.
import os

from services import source_read_policy


DEFAULT_BUILD_DIMENSIONS = ["thumbnail", "face", "search", "tags_wd", "tags_ram", "color", "scene"]


def plan_build(profile, source_dir, database_dir, command="build", scan=False, process=False,
               monitor=False, scope="stale_missing", dimensions=None, read_order="path",
               source_read_mode="parallel"):
    mode = source_read_policy.normalize_mode(source_read_mode)
    read_order = source_read_policy.validate_read_order(mode, read_order)
    dims = _clean_dimensions(dimensions)
    phases = []
    if scan:
        phases.append("scan")
    if process:
        phases.append("process")
    if monitor:
        phases.append("monitor")
    return {
        "command": command,
        "profile": profile,
        "source_dir": _norm(source_dir),
        "database_dir": _norm(database_dir),
        "destructive": False,
        "writes_source_dir": False,
        "scope": scope,
        "dimensions": dims,
        "phases": phases,
        "read_order": read_order,
        "source_read_mode": mode,
    }


def plan_rebuild(profile, source_dir, database_dir, command="rebuild", reset_db=False, backup_db=False,
                 scan=False, process=False, monitor=False, scope="all", dimensions=None,
                 read_order="path", source_read_mode="parallel"):
    if reset_db and not backup_db:
        raise ValueError("rebuild --reset-db requires --backup-db")
    plan = plan_build(
        profile=profile,
        source_dir=source_dir,
        database_dir=database_dir,
        command=command,
        scan=scan,
        process=process,
        monitor=monitor,
        scope=scope,
        dimensions=dimensions,
        read_order=read_order,
        source_read_mode=source_read_mode,
    )
    phases = []
    if backup_db:
        phases.append("backup-db")
    if reset_db:
        phases.append("reset-db")
    phases.extend(plan["phases"])
    plan.update({
        "destructive": bool(reset_db),
        "requires_backup": bool(backup_db),
        "required_yes_count": 3 if reset_db else 0,
        "phases": phases,
    })
    return plan


def _clean_dimensions(dimensions):
    dims = list(dimensions or DEFAULT_BUILD_DIMENSIONS)
    allowed = set(DEFAULT_BUILD_DIMENSIONS + ["llm"])
    unknown = [dim for dim in dims if dim not in allowed]
    if unknown:
        raise ValueError("unknown dimensions: %s" % ",".join(unknown))
    return dims


def _norm(path):
    return os.path.normpath(str(path))
