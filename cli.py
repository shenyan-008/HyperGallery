# PURPOSE: Unified command-line entry for AISmart Gallery gallery operations.
# WHEN: Use python cli.py <command> --help for scan/process/supervise/status/stop/monitor/serve.
# MAINTAIN: Keep business logic in services/* and routes/*.
# DO NOT: Read photo content here, duplicate processing logic, or make dangerous actions implicit.
import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from services import source_read_policy
from services.task_control import CANCELLED_EXIT_CODE, TaskCancelled, check_cancelled

_DIMENSIONS = ("thumbnail", "tags_wd", "tags_ram", "color", "scene", "search", "face", "llm")
_READ_ORDERS = source_read_policy.READ_ORDERS
_SOURCE_READ_MODES = source_read_policy.MODES
_STAGES = ("all", "original-fanout", "tags")
_SCHEDULES = ("hdd-readonce", "serial", "parallel")


def _apply_profile(profile):
    if profile:
        os.environ["AISMART_PROFILE"] = profile


def _search_runtime_is_safe(dimensions):
    """Reject search before its native model imports can terminate the CLI."""
    if "search" not in dimensions:
        return True
    try:
        from services import remote_compute as _rc
        if _rc.should_try_remote("search"):
            if _rc.is_remote_only("search") or bool(_rc._candidate_targets("search")):
                return True
    except Exception:
        pass
    try:
        from services import gpu_remote_inference
        if gpu_remote_inference.enabled():
            return True
    except Exception:
        pass
    probe_env = os.environ.copy()
    probe_env.pop("KMP_DUPLICATE_LIB_OK", None)
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.__version__)"],
            capture_output=True,
            text=True,
            timeout=30,
            env=probe_env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print("[process] blocked: unable to verify the PyTorch runtime: %s" % exc, flush=True)
        return False
    if result.returncode == 0:
        return True
    detail = (result.stderr or result.stdout or "unknown PyTorch import failure").strip().splitlines()[0]
    print("[process] blocked: current Python cannot safely import PyTorch: %s" % detail, flush=True)
    print("[process] use an isolated Python environment with one OpenMP runtime, then rerun the same command.",
          flush=True)
    print("[process] refusing KMP_DUPLICATE_LIB_OK because it can crash or silently corrupt results.", flush=True)
    return False


def _configure_search_cpu_budget(dimensions):
    """Apply search-only CPU limits before the PyTorch runtime probe imports torch."""
    if "search" not in dimensions:
        return None
    from services import search_cpu_runtime
    result = search_cpu_runtime.configure_process()
    print("[process] search CPU budget logical_cpus=%d torch_threads=%d affinity=%s" % (
        result["logical_cpus"], result["torch_threads"], result["affinity_applied"]), flush=True)
    return result


def _dim_specs(args):
    specs = list(getattr(args, "dim", None) or [])
    if getattr(args, "search_batch", None) is not None:
        specs.append("search:batch=%s" % int(args.search_batch))
    for dim in getattr(args, "disable", None) or []:
        specs.append("%s:enabled=false" % dim)
    has_llm = any(s.split(":", 1)[0].strip() == "llm" for s in specs if ":" in s)
    if not getattr(args, "include_llm", False) and not has_llm:
        specs.append("llm:enabled=false")
    return specs


def _csv_dimensions(value):
    dims = []
    for item in (value or "").split(","):
        dim = item.strip()
        if dim:
            if dim not in _DIMENSIONS:
                raise ValueError("unknown dimension %r" % dim)
            dims.append(dim)
    return dims


def _apply_schedule_args(args):
    schedule = getattr(args, "schedule", None)
    if schedule == "hdd-readonce":
        args.read_order = "leaf-folder"
        args.source_read_mode = "read-once-fanout"
        if not getattr(args, "source_read_workers", 0):
            args.source_read_workers = 1
    elif schedule == "serial":
        args.source_read_mode = "leaf-serial"
    elif schedule == "parallel":
        args.source_read_mode = "parallel"


def _reject_explicit_concurrent(args, command):
    if getattr(args, "concurrent", None) is not None:
        print("[%s] --concurrent/--no-concurrent is not executor-bound; use --schedule instead." % command,
              flush=True)
        return True
    return False


def _selected_dimensions(args, pc):
    only = getattr(args, "only", None)
    if only:
        return _csv_dimensions(only)
    stage = getattr(args, "stage", "all") or "all"
    if stage == "original-fanout":
        return ["thumbnail", "face", "search"]
    if stage == "tags":
        return ["tags_wd", "tags_ram"]
    return [dim for dim in _DIMENSIONS if pc.dims[dim].enabled]


def _control_env(args):
    from services import local_process_control
    _apply_runtime_generation_args(args)
    concurrent = True if getattr(args, "concurrent", None) is None else args.concurrent
    return local_process_control.build_supervisor_env(
        workers=getattr(args, "workers", 0),
        avif_effort=getattr(args, "avif_effort", None),
        concurrent=concurrent,
        face_subprocess=getattr(args, "face_subprocess", True),
        source_read_mode=getattr(args, "source_read_mode", "parallel"),
        source_read_workers=getattr(args, "source_read_workers", 0),
    )


def _supervisor_dim_specs(args):
    """Encode CLI-only dimension selection for the supervisor child process."""
    specs = _dim_specs(args)
    only = getattr(args, "only", None)
    stage = getattr(args, "stage", "all") or "all"
    selected = None
    if only:
        selected = set(_csv_dimensions(only))
    elif stage == "original-fanout":
        selected = {"thumbnail", "face", "search"}
    elif stage == "tags":
        selected = {"tags_wd", "tags_ram"}
    if selected is not None:
        specs.extend(
            "%s:enabled=false" % dimension
            for dimension in _DIMENSIONS
            if dimension not in selected
        )
    return specs


def _build_supervisor_cmd(args, dim_specs=None):
    from services import local_process_control
    return local_process_control.build_supervisor_command(
        repo_dir=os.path.dirname(os.path.abspath(__file__)),
        python_executable=sys.executable,
        profile=args.profile,
        scope=args.scope,
        limit=args.limit,
        dim_specs=dim_specs if dim_specs is not None else _supervisor_dim_specs(args),
        max_attempts=args.max_attempts,
        cooldown=args.cooldown,
        log=args.log,
        resume_key=args.resume_key,
        change_key=args.change_key,
        read_order=args.read_order,
        source_read_mode=args.source_read_mode,
        source_read_workers=args.source_read_workers,
    )


def _set_env_if_present(name, value):
    if value is None or value == "":
        return
    os.environ[name] = str(value)


def _apply_runtime_generation_args(args):
    _set_env_if_present("AISMART_THUMB_SHORT_EDGE", getattr(args, "thumb_short_edge", None))
    _set_env_if_present("AISMART_THUMB_QUALITY", getattr(args, "thumb_quality", None))
    _set_env_if_present("AISMART_THUMB_SIG_CHUNK", getattr(args, "thumb_chunk", None))
    _set_env_if_present("AISMART_THUMB_WORKERS", getattr(args, "thumb_workers", None))
    _set_env_if_present("AISMART_FACE_MODEL_NAME", getattr(args, "face_model", None))
    _set_env_if_present("AISMART_FACE_DET_SIZE", getattr(args, "face_det_size", None))
    _set_env_if_present("AISMART_FACE_DET_THRESH", getattr(args, "face_det_thresh", None))
    _set_env_if_present("AISMART_FACE_CROP_SIZE", getattr(args, "face_crop_size", None))
    _set_env_if_present("AISMART_FACE_CLUSTER_THRESH", getattr(args, "face_cluster_thresh", None))
    _set_env_if_present("AISMART_FACE_MATCH_THRESH", getattr(args, "face_match_thresh", None))
    _set_env_if_present("AISMART_ITOI_MODEL", getattr(args, "search_model", None))
    _set_env_if_present("AISMART_CLIP_MODEL_NAME", getattr(args, "clip_model", None))
    _set_env_if_present("AISMART_CLIP_PRETRAINED", getattr(args, "clip_pretrained", None))
    _set_env_if_present("AISMART_TAG_TARGET_LIMIT", getattr(args, "tag_target_limit", None))
    _set_env_if_present("AISMART_TAG_RERUN_STARTED_AT", getattr(args, "tag_rerun_started_at", None))
    _set_env_if_present("AISMART_SCENE_BATCH", getattr(args, "scene_batch", None))
    _set_env_if_present("AISMART_SEARCH_BATCH", getattr(args, "search_batch", None))
    _set_env_if_present("AISMART_FANOUT_WORKERS", getattr(args, "fanout_workers", None))
    _set_env_if_present("AISMART_FANOUT_FAILURE_THRESHOLD", getattr(args, "fanout_failure_threshold", None))
    _set_env_if_present("AISMART_SOURCE_PREFETCH_FILES", getattr(args, "prefetch_files", None))
    _set_env_if_present("AISMART_SOURCE_PREFETCH_MB", getattr(args, "prefetch_mb", None))
    _set_env_if_present("AISMART_SEARCH_VRAM_LIMIT_MB", getattr(args, "search_vram_limit", None))
    _set_env_if_present("AISMART_SEARCH_INDEX_CHECKPOINT_ROWS", getattr(args, "search_checkpoint_rows", None))
    _set_env_if_present("AISMART_FACE_CLUSTER_TOP_K", getattr(args, "face_cluster_top_k", None))
    _set_env_if_present("AISMART_FACE_CLUSTER_MIN_SAMPLES", getattr(args, "face_cluster_min_samples", None))
    _set_env_if_present("AISMART_FACE_CLUSTER_NLIST", getattr(args, "face_cluster_nlist", None))
    _set_env_if_present("AISMART_FACE_CLUSTER_NPROBE", getattr(args, "face_cluster_nprobe", None))
    _set_env_if_present("AISMART_LLM_API_BASE", getattr(args, "llm_api_base", None))
    _set_env_if_present("AISMART_LLM_API_KEY", getattr(args, "llm_api_key", None))
    _set_env_if_present("AISMART_LLM_MODEL", getattr(args, "llm_model", None))
    _set_env_if_present("AISMART_LLM_MAX_IMAGE_SIZE", getattr(args, "llm_max_image_size", None))
    _set_env_if_present("AISMART_LLM_CONCURRENCY", getattr(args, "llm_concurrency", None))
    _set_env_if_present("AISMART_LLM_TIMEOUT", getattr(args, "llm_timeout", None))
    _set_env_if_present("AISMART_GPU_MODEL_ROOT", getattr(args, "gpu_model_root", None))


def _run_supervisor_foreground(cmd, env=None):
    import subprocess
    return subprocess.call(cmd, env=env)


def _launch_supervisor_detached(**kwargs):
    from services import local_process_control
    return local_process_control.launch_detached_supervisor(**kwargs)


def cmd_scan(args):
    _apply_profile(args.profile)
    import config
    print("[scan] profile=%s source=%s" % (config.CURRENT_PROFILE, config.SOURCE_DIR), flush=True)

    if args.register_only and args.dry_run:
        print("[scan] cannot combine --register-only with --dry-run.", flush=True)
        return 2
    if args.register_only and args.census:
        print("[scan] cannot combine --register-only with --census.", flush=True)
        return 2
    if (args.compute_sha or args.allow_existing) and not args.register_only:
        print("[scan] --compute-sha/--allow-existing are only valid with --register-only.", flush=True)
        return 2

    if args.census:
        from services.scan_census import census_source_directory
        report = census_source_directory(source_dir=args.source, follow_links=args.follow_links)
        print("[scan --census] source=%s follow_links=%s" % (report["source_dir"], report["follow_links"]),
              flush=True)
        print("  total=%d supported=%d unsupported=%d link_dirs=%d errors=%d" % (
            report["total_files"], report["supported_files"], report["unsupported_files"],
            report["link_dirs_count"], report["error_dirs_count"]), flush=True)
        for ext, info in sorted(report["extensions"].items(), key=lambda kv: (-kv[1]["count"], kv[0])):
            if info["supported"] or args.include_unsupported:
                label = "supported" if info["supported"] else "unsupported"
                print("  %-10s %9d %s" % (ext, info["count"], label), flush=True)
        print("  census only: no DB writes, no image bytes opened.", flush=True)
        return 0

    if args.source or args.include_unsupported or args.follow_links:
        print("[scan] --source/--include-unsupported/--follow-links are only valid with --census.", flush=True)
        return 2

    if args.register_only:
        from services.metadata_register import register_metadata_only
        max_attempts = int(getattr(args, "max_attempts", 0) or 3)
        cooldown = int(getattr(args, "cooldown", 0) or 15)
        result = None
        for attempt in range(1, max_attempts + 1):
            try:
                result = register_metadata_only(args.allow_existing, args.compute_sha, args.sha_workers)
                break
            except RuntimeError as exc:
                print("[scan --register-only] refused: %s" % exc, flush=True)
                return 2
            except Exception as exc:
                if attempt >= max_attempts:
                    raise
                print("[scan --register-only] failed (attempt %d/%d), retrying in %ds: %s" % (
                    attempt, max_attempts, cooldown, exc), flush=True)
                time.sleep(cooldown)
        print("[scan --register-only] files=%d profile=%s source=%s (%.1fs)" % (
            result["files"], result["profile"], result["source_dir"], result["elapsed_sec"]), flush=True)
        return 0

    if args.dry_run:
        import sqlite3
        from services.scanner import scan_source_directory
        files = scan_source_directory()
        current = {item["relative_path"]: item for item in files}
        con = sqlite3.connect(Path(config.DATABASE_PATH).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            db = {row[0]: row[1] for row in con.execute("SELECT relative_path, size FROM files")}
        finally:
            con.close()
        print("[scan --dry-run] disk=%d db=%d" % (len(current), len(db)), flush=True)
        print("  NEW: %d" % len(set(current) - set(db)), flush=True)
        print("  DELETED: %d" % len(set(db) - set(current)), flush=True)
        print("  dry-run: nothing written.", flush=True)
        return 0

    from services.initializer import run_incremental_update
    from services.scanner import IncompleteScan
    cancel_event = getattr(args, "cancel_event", None)
    max_attempts = int(getattr(args, "max_attempts", 0) or 3)
    cooldown = int(getattr(args, "cooldown", 0) or 15)
    result = None
    for attempt in range(1, max_attempts + 1):
        try:
            check_cancelled(cancel_event)
            options = {"cancel_event": cancel_event} if cancel_event is not None else {}
            result = run_incremental_update(generate_artifacts=False, **options)
            break
        except TaskCancelled:
            raise
        except IncompleteScan as exc:
            print("[scan] %s" % exc, flush=True)
            if getattr(args, "task_id", None):
                from services.cli_command_center import report_progress
                report_progress(args.task_id, {"message": str(exc)})
            return 1
        except Exception as exc:
            if attempt >= max_attempts:
                raise
            print("[scan] incremental update failed (attempt %d/%d), retrying in %ds: %s" % (
                attempt, max_attempts, cooldown, exc), flush=True)
            _wait_before_retry(cooldown, cancel_event)
    try:
        if os.path.isfile(config.DATABASE_PATH):
            from models.database import rebuild_folder_table
            rebuild_folder_table()
    except Exception as exc:
        print("[scan] rebuild_folder_table skipped: %s" % exc, flush=True)
    task_id = getattr(args, "task_id", None)
    if task_id:
        from services.cli_command_center import report_progress
        report_progress(task_id, {
            "new": result.get("new_count", 0), "changed": result.get("changed_count", 0),
            "deleted": result.get("deleted_count", 0),
        })
    print("[scan] new=%d replaced=%d deleted=%d" % (
        result.get("new_count", 0), result.get("changed_count", 0), result.get("deleted_count", 0)), flush=True)
    return 0


def cmd_process(args):
    _apply_profile(args.profile)
    if _reject_explicit_concurrent(args, "process"):
        return 2
    _apply_schedule_args(args)
    _apply_runtime_generation_args(args)
    if args.workers:
        os.environ["AISMART_MAX_WORKERS"] = str(args.workers)
    if args.avif_effort is not None:
        os.environ["AISMART_THUMB_AVIF_EFFORT"] = str(args.avif_effort)
    os.environ["AISMART_SOURCE_READ_MODE"] = args.source_read_mode
    if args.source_read_workers:
        os.environ["AISMART_SOURCE_READ_WORKERS"] = str(args.source_read_workers)
    serialized = args.source_read_mode in ("leaf-serial", "read-once-fanout")
    requested_concurrent = True if getattr(args, "concurrent", None) is None else args.concurrent
    os.environ["AISMART_CONVERGE_CONCURRENT"] = "0" if serialized else ("1" if requested_concurrent else "0")
    if args.limit and args.limit > 0:
        os.environ["AISMART_CONVERGE_LIMIT"] = str(args.limit)

    import config
    from services import converge_run, pipeline_config

    dim_specs = _dim_specs(args)
    try:
        pc = pipeline_config.resolve_pipeline(
            config.CURRENT_PROFILE, dim_specs=dim_specs, resume_key=args.resume_key,
            change_key=args.change_key, read_order=args.read_order, source_read_mode=args.source_read_mode)
    except ValueError as exc:
        print("[process] bad pipeline controls: %s" % exc, flush=True)
        return 2

    try:
        dims = _selected_dimensions(args, pc)
    except ValueError as exc:
        print("[process] bad dimension selection: %s" % exc, flush=True)
        return 2
    dims = [dim for dim in dims if pc.dims[dim].enabled]
    pipeline_overrides = pipeline_config.explicit_dimension_overrides(dim_specs)
    if not dims:
        print("[process] no dimensions enabled; nothing to do.", flush=True)
        return 2
    try:
        _configure_search_cpu_budget(dims)
    except RuntimeError as exc:
        print("[process] blocked: unable to apply search CPU budget: %s" % exc, flush=True)
        return 4
    if not _search_runtime_is_safe(dims):
        return 4
    scopes = {dim: args.scope for dim in dims}
    print("[process] profile=%s scope=%s dims=%s read_order=%s source_read_mode=%s" % (
        config.CURRENT_PROFILE, args.scope, dims, pc.read_order, pc.source_read_mode), flush=True)
    max_attempts = int(getattr(args, "max_attempts", 0) or 0)  # 0 = 无限续传（默认）
    cooldown = int(getattr(args, "cooldown", 0) or 15)
    attempt = 0
    while True:
        attempt += 1
        if max_attempts > 0 and attempt > max_attempts:
            print("[process] attempt budget %d exhausted; exiting" % max_attempts, flush=True)
            return 1
        if not converge_run.start(scopes, read_order=pc.read_order, source_read_mode=pc.source_read_mode,
                                  pipeline_overrides=pipeline_overrides):
            print("[process] a convergence run is already in progress; refusing to start a second.", flush=True)
            return 3
        if args.no_wait:
            print("[process] launched in background.", flush=True)
            return 0
        last = None
        while True:
            state = converge_run.get_state()
            if state.get("running") and not state.get("total") and not state.get("total_work") and not state.get("total_files"):
                time.sleep(args.poll_interval)
                continue
            if state.get("total_work") or state.get("total_files"):
                line = "  %s already_done=%s total_work=%s total_files=%s pending_done=%s/%s success=%s errors=%s" % (
                    state.get("current_dimension", ""), state.get("already_done"),
                    state.get("total_work"), state.get("total_files"),
                    state.get("done"), state.get("total"),
                    state.get("success"), state.get("errors"))
            else:
                line = "  %s done=%s/%s success=%s errors=%s" % (
                    state.get("current_dimension", ""), state.get("done"), state.get("total"),
                    state.get("success"), state.get("errors"))
            if line != last:
                print(line, flush=True)
                last = line
            if not state.get("running"):
                break
            time.sleep(args.poll_interval)
        print("[process] %s" % state.get("status_text", "finished"), flush=True)
        if state.get("audit_report"):
            print("[process] audit_report=%s" % state["audit_report"], flush=True)
        fatal = state.get("fatal_error") or {}
        if fatal.get('recoverable') is False:
            return 1  # a new attempt cannot change a deterministic failure
        if not state.get("errors") and not fatal and state.get("consistency_ok") is not False:
            # A direct CLI process must wait for the derived directory update
            # before exiting; daemon convergence threads cannot outlive it.
            _schedule_tag_directory_index_for_dimensions(dims, wait=True)
            return 0
        backoff = min(cooldown * (2 ** min(attempt - 1, 10)), 300)
        print("[process] resuming from checkpoint in %ds (attempt %d): %s" % (
            backoff, attempt + 1, state.get("status_text", "")), flush=True)
        time.sleep(backoff)
    return 1


def cmd_repair_persistence(args):
    """Preview or apply conservative, idempotent persistence repair."""
    _apply_profile(args.profile)
    import config
    from services import local_process_control, signatures
    from services.converge_run import _image_universe
    from services.persistence_repair import (
        repair_proven_face_state,
        write_audit_report,
    )

    if args.apply:
        status = local_process_control.find_local_processes(profile=config.CURRENT_PROFILE)
        if status.get("error"):
            print("[repair-persistence] refused: process query failed: %s" % status["error"], flush=True)
            return 3
        active = [
            process for process in status.get("processes", [])
            if int(process.get("pid", 0)) != os.getpid()
            and process.get("role") in ("supervisor", "main", "face")
        ]
        if active:
            print("[repair-persistence] refused: processing is still running: %s" % (
                ", ".join("%s:%s" % (p["role"], p["pid"]) for p in active)
            ), flush=True)
            return 3

    universe_ids = set(_image_universe())
    current_face_signature = signatures.face_signature()
    repair = repair_proven_face_state(
        faces_db=config.FACES_DB_PATH,
        signature_db=config.SIG_DB_PATHS['face'],
        files_db=config.DATABASE_PATH,
        apply=bool(args.apply),
        universe_ids=universe_ids,
        current_signature=current_face_signature,
    )
    audit = repair.pop("audit")
    report = {
        "profile": config.CURRENT_PROFILE,
        "created_at": time.time(),
        "repair": repair,
        "audit": audit,
    }
    output = args.output
    if not output:
        output = os.path.join(
            config.DATABASE_DIR,
            "persistence_audits",
            "repair_face_%s_%d.json" % (
                time.strftime("%Y%m%d_%H%M%S"), time.time_ns() % 1_000_000
            ),
        )
    path = write_audit_report(report, output)
    print("[repair-persistence] mode=%s eligible=%d inserted=%d ambiguous=%d persons_updated=%d" % (
        "apply" if args.apply else "preview",
        repair["eligible_face_scans"],
        repair["inserted_face_scans"],
        repair["ambiguous_reprocess_required"],
        repair["updated_person_counts"],
    ), flush=True)
    print("[repair-persistence] missing_current_scans=%d report=%s" % (
        audit.get("current_universe", {}).get("missing_current_scans", 0), path
    ), flush=True)
    return 0


def cmd_face_cluster_smoke(args):
    """Run a non-applying GPU smoke test with real stored embeddings."""
    _apply_profile(args.profile)
    import config
    from services.face_cluster_p100 import smoke_test_real_embeddings

    overrides = {
        "AISMART_FACE_CLUSTER_SSH": args.ssh,
        "AISMART_FACE_CLUSTER_REMOTE_DIR": args.remote_dir,
        "AISMART_FACE_CLUSTER_CONDA": args.conda,
        "AISMART_FACE_CLUSTER_CONDA_ENV": args.conda_env,
        "AISMART_FACE_CLUSTER_GPU_IDS": args.gpu_ids,
        "AISMART_FACE_CLUSTER_LOCAL_PYTHON": args.local_python,
        "AISMART_FACE_CLUSTER_ENGINE": args.engine,
    }
    for name, value in overrides.items():
        if value:
            os.environ[name] = value
    result = smoke_test_real_embeddings(
        config.FACES_DB_PATH, sample_size=args.sample_size
    )
    snapshot = result["snapshot"]
    summary = result["summary"]
    print(
        "[face-cluster-smoke] real_sample=%d source_embeddings=%d dimension=%d "
        "groups=%d assigned=%d unassigned=%d"
        % (
            snapshot["count"],
            snapshot["source_count"],
            snapshot["dimension"],
            summary["group_count"],
            summary["assigned_count"],
            summary["unassigned_count"],
        ),
        flush=True,
    )
    print("[face-cluster-smoke] production_write=false run_dir=%s" % result["run_dir"], flush=True)
    return 0


def cmd_face_cluster(args):
    """Plan, stage, inspect, or explicitly apply a portable face clustering run."""
    _apply_profile(args.profile)
    import config
    from models.database import Face, Person, get_faces_session
    from services.face_cluster_p100 import (
        FaceClusterApprovalRequired,
        apply_staged_cluster,
        cluster_unassigned_faces,
        plan_unassigned_faces,
        resume_staged_cluster,
        verify_staged_cluster,
    )

    overrides = {
        "AISMART_FACE_CLUSTER_SSH": args.ssh,
        "AISMART_FACE_CLUSTER_REMOTE_DIR": args.remote_dir,
        "AISMART_FACE_CLUSTER_CONDA": args.conda,
        "AISMART_FACE_CLUSTER_CONDA_ENV": args.conda_env,
        "AISMART_FACE_CLUSTER_GPU_IDS": args.gpu_ids,
        "AISMART_FACE_CLUSTER_LOCAL_PYTHON": args.local_python,
        "AISMART_FACE_CLUSTER_ENGINE": args.engine,
        "AISMART_FACE_CLUSTER_NLIST": args.nlist,
        "AISMART_FACE_CLUSTER_NPROBE": args.nprobe,
        "AISMART_FACE_CLUSTER_BACKEND": args.backend,
        "AISMART_FACE_CLUSTER_TRANSPORT": args.transport,
        "AISMART_FACE_CLUSTER_WORKER_URL": getattr(args, "worker_url", None),
        "AISMART_FACE_CLUSTER_WORKER_TOKEN": getattr(args, "worker_token", None),
    }
    for name, value in overrides.items():
        if value is not None:
            os.environ[name] = str(value)
    action = "apply" if args.apply else args.action
    if action == "status":
        if not args.run_dir:
            print("[face-cluster] refused: status requires --run-dir", flush=True)
            return 3
        run_root = os.path.realpath(os.path.join(config.DATABASE_DIR, "face_cluster_runs"))
        candidate = os.path.realpath(args.run_dir)
        if os.path.commonpath((run_root, candidate)) != run_root:
            print("[face-cluster] refused: run directory is outside this profile", flush=True)
            return 3
        payload = {}
        for filename in ("manifest.json", "run.json"):
            path = os.path.join(candidate, filename)
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as handle:
                    payload[filename[:-5]] = json.load(handle)
        if not payload:
            print("[face-cluster] refused: no staged run metadata found", flush=True)
            return 3
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)
        return 0

    os.environ["AISMART_FACE_CLUSTER_APPLY"] = "0"
    session = get_faces_session()
    lease = None
    try:
        if action == "plan":
            print(json.dumps(plan_unassigned_faces(session, Face), sort_keys=True), flush=True)
            return 0
        if action in ("stage", "resume", "verify", "apply"):
            from services.profile_lease import acquire_face_pipeline_lease

            lease = acquire_face_pipeline_lease(config.DATABASE_DIR, "face-cluster-%s" % action)
        if action in ("stage", "resume", "verify", "apply"):
            current = _face_audit_report()["current_universe"]
            if not current["cluster_eligible"]:
                print(
                    "[face-cluster] refused: scan closure incomplete actionable=%d manual=%d"
                    % (current["actionable_missing"], current["manual_review_required"]),
                    flush=True,
                )
                return 3
        if action == "resume":
            if not args.run_dir:
                print("[face-cluster] refused: resume requires --run-dir", flush=True)
                return 3
            try:
                resume_staged_cluster(session, Face, args.run_dir)
            except FaceClusterApprovalRequired as exc:
                print("[face-cluster] staged production_write=false %s" % exc, flush=True)
                return 0
        if action == "verify":
            if not args.run_dir:
                print("[face-cluster] refused: verify requires --run-dir", flush=True)
                return 3
            result = verify_staged_cluster(session, Face, args.run_dir)
            print("[face-cluster] verified production_write=false %s" % json.dumps(result, sort_keys=True), flush=True)
            return 0
        if action == "apply":
            if not args.run_dir:
                print("[face-cluster] refused: apply requires --run-dir from a completed staged run", flush=True)
                return 3
            from services.sqlite_integrity import run_sqlite_integrity_check
            pre_integrity = run_sqlite_integrity_check(config.FACES_DB_PATH)
            if not pre_integrity["healthy"]:
                raise RuntimeError("face cluster apply preflight SQLite integrity check failed")
            groups = apply_staged_cluster(session, Face, Person, args.run_dir)
            post = _face_audit_report()
            post_integrity = run_sqlite_integrity_check(config.FACES_DB_PATH)
            if not post.get("healthy"):
                raise RuntimeError("face cluster apply committed but post-apply persistence audit failed")
            if not post_integrity["healthy"]:
                raise RuntimeError("face cluster apply committed but post-apply SQLite integrity check failed")
            print("[face-cluster] applied=true new_person_groups=%d" % groups, flush=True)
            print("[face-cluster] post_audit=%s" % json.dumps(post, sort_keys=True), flush=True)
            print("[face-cluster] post_integrity=%s" % json.dumps(post_integrity, sort_keys=True), flush=True)
            return 0
        try:
            groups = cluster_unassigned_faces(session, Face, Person)
        except FaceClusterApprovalRequired as exc:
            print("[face-cluster] staged production_write=false %s" % exc, flush=True)
            return 0
        print("[face-cluster] applied=true new_person_groups=%d" % groups, flush=True)
        return 0
    finally:
        if lease is not None:
            lease.release()
        session.close()


def cmd_worker_node(args):
    """Register or inspect worker nodes without persisting token values."""
    _apply_profile(args.profile)
    import config
    from services.worker_registry import list_nodes, register_node

    if args.action == "list":
        print(json.dumps(list_nodes(config.DATABASE_DIR), ensure_ascii=False, sort_keys=True), flush=True)
        return 0
    if not all((args.node_id, args.endpoint, args.token_env)):
        print("[worker-node] register requires --node-id, --endpoint, and --token-env", flush=True)
        return 3
    result = register_node(
        config.DATABASE_DIR,
        args.node_id,
        args.endpoint,
        args.token_env,
        args.priority,
        allow_lan_http=getattr(args, "allow_lan_http", None),
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


def _face_audit_report():
    import config
    from services import signatures
    from services.persistence_repair import audit_face_persistence

    return audit_face_persistence(
        faces_db=config.FACES_DB_PATH,
        signature_db=config.SIG_DB_PATHS['face'],
        files_db=config.DATABASE_PATH,
        current_signature=signatures.face_signature(),
        database_universe=True,
    )


def cmd_face_status(args):
    """Print numeric face scan closure without reading source images or face crops."""
    _apply_profile(args.profile)
    import config

    report = _face_audit_report()
    run_root = os.path.join(config.DATABASE_DIR, "face_cluster_runs")
    cluster = {"state": "not_started", "sealed": False}
    if os.path.isdir(run_root):
        candidates = sorted(
            (os.path.join(run_root, name) for name in os.listdir(run_root)), reverse=True
        )
        for candidate in candidates:
            run_path = os.path.join(candidate, "run.json")
            if not os.path.isfile(run_path):
                continue
            with open(run_path, "r", encoding="utf-8") as handle:
                cluster = json.load(handle)
            summary_name = cluster.get("summary_file")
            if summary_name:
                summary_path = os.path.join(candidate, summary_name)
                if os.path.isfile(summary_path):
                    with open(summary_path, "r", encoding="utf-8") as handle:
                        summary = json.load(handle)
                    cluster["groups"] = summary.get("group_count")
                    cluster["assigned"] = summary.get("assigned_count")
                    cluster["unassigned"] = summary.get("unassigned_count")
            break
    pipeline_complete = bool(
        report["healthy"] and report["current_universe"]["processing_complete"]
        and cluster.get("state") == "applied"
    )
    payload = {
        "profile": config.CURRENT_PROFILE, **report, "cluster": cluster,
        "pipeline_complete": pipeline_complete,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)
    else:
        current = report["current_universe"]
        print(
            "[face-status] profile=%s files=%d scans=%d zero_face=%d missing=%d "
            "terminal=%d retryable=%d manual=%d actionable=%d complete=%s cluster_eligible=%s"
            % (
                config.CURRENT_PROFILE, current["files"], current["current_scans"],
                current["zero_face_scans"], current["missing_current_scans"],
                current["terminal_failures"], current["retryable_failures"],
                current["manual_review_required"], current["actionable_missing"],
                str(current["processing_complete"]).lower(),
                str(current["cluster_eligible"]).lower(),
            ),
            flush=True,
        )
        print(
            "[face-status] cluster_state=%s sealed=%s groups=%s assigned=%s unassigned=%s pipeline_complete=%s"
            % (
                cluster.get("state"), str(bool(cluster.get("sealed"))).lower(),
                cluster.get("groups", 0), cluster.get("assigned", 0), cluster.get("unassigned", 0),
                str(pipeline_complete).lower(),
            ), flush=True,
        )
    return 0 if report["healthy"] else 2


def cmd_face_deep_audit(args):
    """Run the intentionally slow, read-only full SQLite integrity check."""
    _apply_profile(args.profile)
    import config
    from services.sqlite_integrity import run_sqlite_integrity_check

    result = run_sqlite_integrity_check(config.FACES_DB_PATH)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if result["healthy"] else 2


def _build_plan_kwargs(args, command):
    _apply_schedule_args(args)
    import config
    dim_specs = _dim_specs(args)
    from services import pipeline_config
    pc = pipeline_config.resolve_pipeline(
        config.CURRENT_PROFILE, dim_specs=dim_specs, resume_key=args.resume_key,
        change_key=args.change_key, read_order=args.read_order, source_read_mode=args.source_read_mode)
    dims = _selected_dimensions(args, pc)
    return {
        "profile": config.CURRENT_PROFILE,
        "source_dir": config.SOURCE_DIR,
        "database_dir": config.DATABASE_DIR,
        "command": command,
        "scan": args.scan,
        "process": args.process,
        "monitor": args.monitor,
        "scope": args.scope,
        "dimensions": dims,
        "read_order": pc.read_order,
        "source_read_mode": pc.source_read_mode,
    }


def _print_build_plan(plan):
    print("[%s --plan] profile=%s" % (plan["command"], plan["profile"]), flush=True)
    print("  source_dir=%s" % plan["source_dir"], flush=True)
    print("  database_dir=%s" % plan["database_dir"], flush=True)
    print("  phases=%s" % ",".join(plan["phases"]), flush=True)
    print("  dimensions=%s" % ",".join(plan["dimensions"]), flush=True)
    print("  read_order=%s source_read_mode=%s" % (plan["read_order"], plan["source_read_mode"]), flush=True)
    print("  destructive=%s writes_source_dir=%s" % (plan["destructive"], plan["writes_source_dir"]), flush=True)


def _namespace_for_scan(args):
    return argparse.Namespace(
        profile=args.profile, dry_run=False, census=False, source=None,
        include_unsupported=False, follow_links=False, register_only=False,
        allow_existing=False, compute_sha=False, sha_workers=16,
    )


def _namespace_for_process(args):
    return argparse.Namespace(
        profile=args.profile, scope=args.scope, limit=args.limit, disable=args.disable,
        dim=args.dim, include_llm=args.include_llm, only=args.only, stage=args.stage,
        schedule=args.schedule, resume_key=args.resume_key, change_key=args.change_key,
        read_order=args.read_order, source_read_mode=args.source_read_mode,
        source_read_workers=args.source_read_workers, workers=args.workers,
        avif_effort=args.avif_effort, concurrent=args.concurrent,
        thumb_short_edge=getattr(args, "thumb_short_edge", None),
        thumb_quality=getattr(args, "thumb_quality", None),
        face_model=getattr(args, "face_model", None),
        face_det_size=getattr(args, "face_det_size", None),
        face_det_thresh=getattr(args, "face_det_thresh", None),
        face_crop_size=getattr(args, "face_crop_size", None),
        face_cluster_thresh=getattr(args, "face_cluster_thresh", None),
        face_match_thresh=getattr(args, "face_match_thresh", None),
        search_model=getattr(args, "search_model", None),
        clip_model=getattr(args, "clip_model", None),
        clip_pretrained=getattr(args, "clip_pretrained", None),
        search_batch=getattr(args, "search_batch", None),
        no_wait=not args.monitor, poll_interval=args.poll_interval,
    )


def _namespace_for_monitor(args):
    return argparse.Namespace(
        profile=args.profile,
        interval=args.poll_interval,
        once=True,
        no_db=False,
    )


def cmd_build(args):
    _apply_profile(args.profile)
    if _reject_explicit_concurrent(args, "build"):
        return 2
    from services import build_orchestrator
    try:
        kwargs = _build_plan_kwargs(args, "build")
        plan = build_orchestrator.plan_build(**kwargs)
    except ValueError as exc:
        print("[build] bad controls: %s" % exc, flush=True)
        return 2
    _print_build_plan(plan)
    if args.plan:
        return 0
    if args.scan:
        rc = cmd_scan(_namespace_for_scan(args))
        if rc:
            return rc
    if args.process:
        rc = cmd_process(_namespace_for_process(args))
        if rc:
            return rc
    if args.monitor:
        return cmd_monitor(_namespace_for_monitor(args))
    return 0


def cmd_rebuild(args):
    _apply_profile(args.profile)
    if _reject_explicit_concurrent(args, "rebuild"):
        return 2
    from services import build_orchestrator, rebuild_safety
    try:
        kwargs = _build_plan_kwargs(args, "rebuild")
        plan = build_orchestrator.plan_rebuild(
            reset_db=args.reset_db,
            backup_db=args.backup_db,
            **kwargs,
        )
    except ValueError as exc:
        print("[rebuild] bad controls: %s" % exc, flush=True)
        return 2
    _print_build_plan(plan)
    if args.plan:
        return 0
    if args.reset_db:
        print("[rebuild] destructive database rebuild requires three lowercase yes confirmations.", flush=True)
        if not rebuild_safety.confirm_triple_yes():
            return 2
        import time as _time
        result = rebuild_safety.archive_database_for_rebuild(
            database_dir=plan["database_dir"],
            run_id=_time.strftime("%Y%m%d_%H%M%S"),
        )
        print("[rebuild] database archived to %s" % result["backup_dir"], flush=True)
    if args.scan:
        rc = cmd_scan(_namespace_for_scan(args))
        if rc:
            return rc
    if args.process:
        rc = cmd_process(_namespace_for_process(args))
        if rc:
            return rc
    if args.monitor:
        return cmd_monitor(_namespace_for_monitor(args))
    return 0


def cmd_supervise(args):
    _apply_profile(args.profile)
    if _reject_explicit_concurrent(args, "supervise"):
        return 2
    _apply_schedule_args(args)
    if args.source_read_mode in ("leaf-serial", "read-once-fanout") and args.read_order not in ("path", "leaf-folder"):
        print("[supervise] source-read-mode %s requires --read-order path or leaf-folder." % args.source_read_mode,
              flush=True)
        return 2
    if args.source_read_mode == "read-once-fanout":
        args.face_subprocess = False
    try:
        dim_specs = _supervisor_dim_specs(args)
    except ValueError as exc:
        print("[supervise] bad dimension selection: %s" % exc, flush=True)
        return 2
    env = _control_env(args)
    cmd = _build_supervisor_cmd(args, dim_specs=dim_specs)
    if args.detached:
        result = _launch_supervisor_detached(
            repo_dir=os.path.dirname(os.path.abspath(__file__)),
            python_executable=sys.executable,
            profile=args.profile,
            scope=args.scope,
            limit=args.limit,
            dim_specs=dim_specs,
            workers=args.workers,
            avif_effort=args.avif_effort,
            concurrent=True if args.concurrent is None else args.concurrent,
            face_subprocess=args.face_subprocess,
            log=args.log,
            max_attempts=args.max_attempts,
            cooldown=args.cooldown,
            resume_key=args.resume_key,
            change_key=args.change_key,
            read_order=args.read_order,
            source_read_mode=args.source_read_mode,
            source_read_workers=args.source_read_workers,
        )
        print("[supervise] detached supervisor pid=%s log=%s" % (result.get("pid"), result.get("log")), flush=True)
        return result.get("return_value", 0)
    print("[supervise] launching: %s" % " ".join(cmd), flush=True)
    return _run_supervisor_foreground(cmd, env=env)


def cmd_status(args):
    _apply_profile(args.profile)
    from services import local_process_control
    status = local_process_control.find_local_processes(profile=args.profile)
    if status.get("error"):
        print("[status] process query warning: %s" % status["error"], flush=True)
    if not status["processes"]:
        print("[status] no local %s supervisor/main/face processes found." % (args.profile or "current"),
              flush=True)
        return 0
    for proc in status["processes"]:
        print("pid=%s ppid=%s role=%s name=%s" % (
            proc["pid"], proc["ppid"], proc["role"], proc["name"]), flush=True)
    return 0


def cmd_stop(args):
    _apply_profile(getattr(args, "profile", None))
    if not args.yes:
        print("[stop] refused: pass --yes after selecting --pid or --supervisor.", flush=True)
        return 2
    if not args.pid and not args.supervisor:
        print("[stop] refused: specify --pid <pid> or --supervisor.", flush=True)
        return 2
    from services import local_process_control
    result = local_process_control.stop_processes(
        pid=args.pid,
        supervisor=args.supervisor,
        profile=getattr(args, "profile", None),
    )
    print("[stop] stopped=%s errors=%d" % (result["stopped"], len(result["errors"])), flush=True)
    return 1 if result["errors"] else 0


def cmd_monitor(args):
    _apply_profile(args.profile)
    from services import job_monitor
    return job_monitor.run(interval=args.interval, once=args.once, no_db=args.no_db, profile=args.profile)


def _open_browser_when_ready(url, webbrowser, *, timeout=30.0, interval=0.1):
    """Open the local Gallery page only after its lightweight health route is ready."""
    import ssl
    import urllib.error
    import urllib.request

    health_url = url.rstrip("/") + "/health"
    deadline = time.monotonic() + max(0.0, float(timeout))
    ssl_context = (
        ssl._create_unverified_context()
        if health_url.startswith("https://") else None
    )
    while time.monotonic() < deadline:
        try:
            remaining = max(0.0, deadline - time.monotonic())
            kwargs = {"timeout": min(1.0, max(0.01, remaining))}
            if ssl_context is not None:
                kwargs["context"] = ssl_context
            with urllib.request.urlopen(health_url, **kwargs) as response:
                status = getattr(response, "status", None)
                if status is None:
                    status = response.getcode()
                if int(status) == 200:
                    if webbrowser.open(url):
                        return True
                    print("[serve] browser open returned false: %s" % url, flush=True)
                    return False
        except (OSError, urllib.error.URLError, TimeoutError, ValueError):
            pass
        time.sleep(min(max(0.01, float(interval)), max(0.0, deadline - time.monotonic())))

    print("[serve] browser open skipped: health did not become ready within %.1fs" % timeout,
          flush=True)
    return False


def _detect_lan_ip() -> str:
    """Return the preferred LAN IPv4 address without sending network traffic."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127.") and ip != "0.0.0.0":
                return ip
    except OSError:
        pass
    return ""


class _UvicornDisplayHostFilter(logging.Filter):
    """Rewrite unclickable 0.0.0.0 / :: URLs in Uvicorn startup logs to 127.0.0.1."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.args, tuple) and ("0.0.0.0" in record.args or "::" in record.args):
                record.args = tuple(
                    "127.0.0.1" if a in ("0.0.0.0", "::") else a
                    for a in record.args
                )
            elif isinstance(record.msg, str) and ("://0.0.0.0:" in record.msg or "://[::]:" in record.msg):
                record.msg = (
                    record.msg
                    .replace("://0.0.0.0:", "://127.0.0.1:")
                    .replace("://[::]:", "://127.0.0.1:")
                )
        except Exception:
            pass
        return True


def cmd_serve(args):
    _apply_profile(args.profile)
    import config
    import threading
    import uvicorn
    import webbrowser
    host = args.host or config.HOST
    port = args.port or config.PORT
    tls_cert = os.environ.get("AISMART_APP_TLS_CERT_FILE", "").strip()
    tls_key = os.environ.get("AISMART_APP_TLS_KEY_FILE", "").strip()
    if bool(tls_cert) != bool(tls_key):
        raise RuntimeError("TLS certificate and key must be configured together")
    if tls_cert and (not os.path.isfile(tls_cert) or not os.path.isfile(tls_key)):
        raise RuntimeError("TLS certificate and key files are unavailable")
    scheme = "https" if tls_cert else "http"
    is_wildcard = host in ("0.0.0.0", "::")
    display_host = "127.0.0.1" if is_wildcard else host
    browser_url = "%s://%s:%d" % (scheme, display_host, port)
    if getattr(args, "open_browser", True):
        threading.Thread(
            target=lambda: _open_browser_when_ready(browser_url, webbrowser),
            name="gallery-browser-open",
            daemon=True,
        ).start()
    print("[serve] profile=%s %s" % (config.CURRENT_PROFILE, browser_url), flush=True)
    if is_wildcard:
        lan_ip = _detect_lan_ip()
        if lan_ip:
            print("[serve] LAN: %s://%s:%d" % (scheme, lan_ip, port), flush=True)
        uvicorn_logger = logging.getLogger("uvicorn.error")
        if not any(isinstance(f, _UvicornDisplayHostFilter) for f in uvicorn_logger.filters):
            uvicorn_logger.addFilter(_UvicornDisplayHostFilter())
    uvicorn.run(
        "app:app", host=host, port=port, reload=False, log_level="info", access_log=False,
        ssl_certfile=tls_cert or None, ssl_keyfile=tls_key or None,
    )
    return 0


def _run_async(coro):
    import asyncio
    return asyncio.run(coro)


def _tag_stats_sources_for_dimensions(dimensions):
    mapping = {
        "tags_wd": "wd",
        "tags_ram": "ram",
        "scene": "scene",
    }
    return tuple(dict.fromkeys(
        mapping[dimension] for dimension in dimensions if dimension in mapping
    ))


def _schedule_tag_stats_for_dimensions(dimensions, *, wait=False):
    """Queue one coalesced stats task after a successful tag run.

    The F-first rollout gate prevents unrelated profiles/tests from acquiring
    a writer task.  The task itself is never started from an HTTP GET path.
    """
    sources = _tag_stats_sources_for_dimensions(dimensions)
    if not sources:
        return None
    try:
        from services import tag_stats
        if not tag_stats.is_enabled():
            return None
        result = tag_stats.schedule_after_tag_change(sources, wait=wait)
        print("[tag-stats] post-tag task: %s sources=%s" % (
            result.get("status") or result.get("state", "unknown"),
            ",".join(sources),
        ), flush=True)
        return result
    except Exception as exc:
        # Tagging is already complete; a stats scheduling failure must be
        # visible but must not turn a successful tag task into a failure.
        print("[tag-stats] post-tag scheduling failed: %s" % exc, flush=True)
        return {"status": "error", "message": str(exc)}


def _schedule_tag_directory_index_for_dimensions(dimensions, *, wait=False):
    """Queue one post-tag directory-index update or missing-index recovery."""
    mapping = {
        "tags_wd": "wd",
        "tags_ram": "ram",
        "scene": "scene",
    }
    sources = tuple(dict.fromkeys(
        mapping[dimension] for dimension in dimensions if dimension in mapping
    ))
    if not sources:
        return None
    try:
        from services import tag_directory_index

        result = tag_directory_index.schedule_after_tag_task(sources, wait=wait)
        print("[tag-directory-index] post-tag task: %s sources=%s" % (
            result.get("status", "unknown"), ",".join(sources),
        ), flush=True)
        return result
    except Exception as exc:
        # A derived index must never turn a successful tag task into a failed
        # tagging result; missing indexes are recovered in the background.
        print("[tag-directory-index] post-tag scheduling failed: %s" % exc, flush=True)
        return {"status": "error", "message": str(exc)}


def _task_scope_map(args, default_dims=None, default_scope="stale_missing"):
    scopes = {dim: default_scope for dim in (default_dims or [])}
    for item in getattr(args, "scope_dim", None) or []:
        if ":" not in item:
            raise ValueError("bad --scope-dim %r" % item)
        dim, scope = item.split(":", 1)
        dim = dim.strip()
        scope = scope.strip()
        if dim not in _DIMENSIONS:
            raise ValueError("unknown dimension %r" % dim)
        if scope not in ("skip", "stale", "stale_missing", "all"):
            raise ValueError("bad scope %r" % scope)
        scopes[dim] = scope
    return {dim: scope for dim, scope in scopes.items() if scope != "skip"}


def _wait_before_retry(seconds, cancel_event):
    if cancel_event is None:
        time.sleep(seconds)
    elif cancel_event.wait(seconds):
        check_cancelled(cancel_event)


def _wait_convergence(task_id=None):
    from services import converge_run
    if task_id is not None:
        converge_run.wait_for_owner_stop(task_id)
        state = converge_run.get_owner_state(task_id) or {}
    else:
        # running clears before executor shutdown/final checkpoint publication.
        converge_run.wait_for_stop()
        state = converge_run.get_state()
    if state.get("status_text") == "cancelled":
        return CANCELLED_EXIT_CODE
    if state.get("search_index_vectors") and state.get("search_source_exclusions") and not state.get("fatal_error"):
        print("[search] published %d vectors; %d source files excluded from this index" % (
            state["search_index_vectors"], state["search_source_exclusions"]), flush=True)
        if state.get('errors', 0) <= state['search_source_exclusions']:
            return 0  # usable index; the durable manifest and progress record the exceptions
    return 1 if state.get("errors", 0) or state.get("fatal_error") else 0


def _wait_caption_task(get_status, poll_interval=1.0):
    import inspect
    last = None
    while True:
        status = get_status()
        state = _run_async(status) if inspect.isawaitable(status) else status
        line = "  caption already_done=%s total_files=%s pending_done=%s/%s success=%s failed=%s skipped=%s" % (
            state.get("already_done"), state.get("total_files"),
            state.get("done"), state.get("total"), state.get("success"),
            state.get("failed"), state.get("skipped"))
        if line != last:
            print(line, flush=True)
            last = line
        if not state.get("running"):
            return 1 if state.get("failed", 0) else 0
        time.sleep(poll_interval)


def _caption_file_ids(value):
    if not value:
        return None
    result = []
    seen = set()
    for item in str(value).split(","):
        try:
            file_id = int(item.strip())
        except (TypeError, ValueError) as exc:
            raise ValueError("--file-ids must be comma-separated positive integers") from exc
        if file_id <= 0:
            raise ValueError("--file-ids must be comma-separated positive integers")
        if file_id not in seen:
            seen.add(file_id)
            result.append(file_id)
    if len(result) > 5000:
        raise ValueError("--file-ids accepts at most 5000 selected files")
    return result


def cmd_task(args):
    _apply_profile(args.profile)
    name = args.task_name
    task_id = getattr(args, "task_id", None)
    cancel_event = getattr(args, "cancel_event", None)
    check_cancelled(cancel_event)
    if name == "thumbnail-reconcile":
        if args.force or args.overwrite or args.scope_dim:
            print("[thumbnail-reconcile] force/overwrite/scope controls are not allowed.", flush=True)
            return 2
        try:
            from services.thumbnail_reconcile_runner import (
                launch_detached_thumbnail_reconcile,
                run_thumbnail_reconcile,
            )
            if getattr(args, "detached", False):
                result = launch_detached_thumbnail_reconcile(
                    repo_dir=os.path.dirname(os.path.abspath(__file__)),
                    python_executable=sys.executable,
                    profile=args.profile,
                    run_id=getattr(args, "run_id", None),
                    start_id=getattr(args, "start_id", 0),
                )
                print(
                    "[thumbnail-reconcile] detached status=%s pid=%s run_id=%s "
                    "status_file=%s heartbeat=%s log=%s" % (
                        result.get("status"), result.get("pid", "-"), result.get("run_id"),
                        (result.get("paths") or {}).get("status", ""),
                        (result.get("paths") or {}).get("heartbeat", ""),
                        (result.get("paths") or {}).get("log", ""),
                    ),
                    flush=True,
                )
                return int(result.get("return_value", 5))
            result = run_thumbnail_reconcile(
                profile=args.profile,
                run_id=getattr(args, "run_id", None),
                start_id=getattr(args, "start_id", 0),
                should_cancel=getattr(args, "cancel_event", None),
            )
        except ValueError as exc:
            print("[thumbnail-reconcile] 参数错误: %s" % exc, flush=True)
            return 2
        except Exception as exc:
            print("[thumbnail-reconcile] 启动/执行失败: %s" % exc, flush=True)
            return 5
        print(
            "[thumbnail-reconcile] status=%s total=%s processed=%s success=%s "
            "dimensions=%s unresolved=%s failed=%s cancelled=%s rc=%s" % (
                result.get("status"), result.get("total", 0), result.get("processed", 0),
                result.get("success", 0), result.get("dimensions", 0),
                result.get("unresolved", 0), result.get("failed", 0),
                result.get("cancelled", False), result.get("exit_code", 5),
            ),
            flush=True,
        )
        return CANCELLED_EXIT_CODE if result.get("status") == "cancelled" else int(result.get("exit_code", 5))
    if name == "tag-stats":
        from services import tag_stats

        try:
            result = tag_stats.build_tag_stats(
                source=getattr(args, "source", None),
                force=bool(getattr(args, "force", False)),
                cancel_event=getattr(args, "cancel_event", None),
            )
        except ValueError as exc:
            print("[tag-stats] invalid arguments: %s" % exc, flush=True)
            return 2
        except Exception as exc:
            print("[tag-stats] failed: %s" % exc, flush=True)
            return 1
        for source, source_result in (result.get("sources") or {}).items():
            print("[tag-stats] %s state=%s rows=%s skipped=%s" % (
                source,
                source_result.get("state"),
                source_result.get("row_count", 0),
                source_result.get("skipped", False),
            ), flush=True)
        print("[tag-stats] state=%s published=%s" % (
            result.get("state"), result.get("published", False)), flush=True)
        return 0 if result.get("published") else 1
    if name == "tag-directory-index":
        from services import tag_directory_index

        try:
            resume = bool(getattr(args, "resume", False))
            run_id = getattr(args, "run_id", None)
            if resume and not run_id:
                raise ValueError("--resume requires --run-id")
            if bool(getattr(args, "ensure_indexes", False)):
                result = tag_directory_index.upgrade_index_storage()
            elif bool(getattr(args, "backfill", False)) or resume:
                if bool(getattr(args, "sharded", False)):
                    from services.tag_directory_sharded import build_sharded_full_index
                    result = build_sharded_full_index(
                        run_id=run_id,
                        resume=resume,
                        force=bool(getattr(args, "force", False)),
                        workers=getattr(args, "workers", None),
                    )
                else:
                    result = tag_directory_index.build_full_index(
                        run_id=run_id,
                        resume=resume,
                        cancel_event=getattr(args, "cancel_event", None),
                    )
            else:
                sources = getattr(args, "source", "all")
                if str(sources).strip().lower() in {"", "all"}:
                    source_values = None
                else:
                    source_values = tuple(
                        value.strip() for value in str(sources).split(",") if value.strip()
                    )
                result = tag_directory_index.update_index(sources=source_values)
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            print("[tag-directory-index] invalid/blocked: %s" % exc, flush=True)
            return 2
        except Exception as exc:
            print("[tag-directory-index] failed: %s" % exc, flush=True)
            return 1
        print("[tag-directory-index] status=%s" % result.get("status", "unknown"), flush=True)
        return 0 if result.get("status") in {
            "ready", "updated", "unchanged", "already_running"
        } else 1
    if name == "tags" and (args.force or args.overwrite or args.scope_dim):
        print("[task] ordinary tag resume rejects force, overwrite, and scope controls.", flush=True)
        return 2
    if name == "scan":
        return cmd_scan(argparse.Namespace(
            profile=args.profile, dry_run=False, census=False, source=None,
            include_unsupported=False, follow_links=False, register_only=False,
            allow_existing=False, compute_sha=False, sha_workers=16,
            task_id=task_id, cancel_event=cancel_event,
        ))
    if name in ("description", "integrity"):
        from routes.update import run_description_update, run_integrity_update
        run = run_description_update if name == "description" else run_integrity_update
        result = run(cancel_event=cancel_event)
        if task_id:
            from services.cli_command_center import report_progress
            report_progress(task_id, result)
        return 1 if result.get("errors") else 0
    if name == "video_itoi":
        from routes.update import run_video_itoi
        result = run_video_itoi(force=bool(args.force), owner_task_id=task_id, cancel_event=cancel_event)
        if task_id:
            from services.cli_command_center import report_progress
            report_progress(task_id, result)
        if result.get("status") == "cancelled":
            return CANCELLED_EXIT_CODE
        if result.get("status") != "done":
            print(result.get("error") or result.get("message") or "[task] video index failed", flush=True)
            return 1
        return 0
    if name == "caption":
        from services.llm_description import get_batch_generator
        try:
            selected_file_ids = _caption_file_ids(getattr(args, "file_ids", None))
        except ValueError as exc:
            print("[task] %s" % exc, flush=True)
            return 2
        generator = get_batch_generator()
        options = {"cancel_event": cancel_event} if cancel_event is not None else {}
        if not generator.run_foreground(
            overwrite=bool(args.overwrite),
            provider_id=getattr(args, "llm_provider", None),
            file_ids=selected_file_ids,
            **options,
        ):
            print("[task] caption already running in another executor.", flush=True)
            return 3
        result = generator.progress
        if result.get("failed", 0):
            return 1
        return CANCELLED_EXIT_CODE if result.get("cancelled") else 0
    if name == "cluster":
        from services.face_recognition import get_face_service
        new_persons = get_face_service().cluster_faces()
        if task_id:
            from services.cli_command_center import report_progress
            report_progress(task_id, {"new_persons": new_persons})
        return 0
    if name == "recluster":
        from services.face_recognition import get_face_service
        result = get_face_service().recluster()
        if task_id:
            from services.cli_command_center import report_progress
            report_progress(task_id, result)
        return 0
    if name == "impact":
        from services.impact import compute_impact
        max_attempts = int(getattr(args, "max_attempts", 0) or 3)
        cooldown = int(getattr(args, "cooldown", 0) or 15)
        for attempt in range(1, max_attempts + 1):
            try:
                compute_impact()
                return 0
            except Exception as exc:
                if attempt >= max_attempts:
                    raise
                print("[task] impact failed (attempt %d/%d), retrying in %ds: %s" % (
                    attempt, max_attempts, cooldown, exc), flush=True)
                time.sleep(cooldown)
        return 1

    dim_map = {
        "thumbnail": ["thumbnail"],
        "colors": ["color"],
        "itoi": ["search"],
        "tags": ["tags_wd", "tags_ram"],
        "scene": ["scene"],
        "face": ["face"],
        "converge": [],
        "update_all": ["thumbnail", "color", "search", "face", "tags_wd", "tags_ram", "scene"],
    }
    if name not in dim_map:
        print("[task] unknown task: %s" % name, flush=True)
        return 2
    scopes = _task_scope_map(args, dim_map[name], "all" if args.force else "stale_missing")
    if not scopes:
        print("[task] no dimensions selected.", flush=True)
        return 2
    from services import converge_run
    source_read_mode = (
        "read-once-fanout"
        if ("search" in scopes or (name == "update_all" and bool({"thumbnail", "face", "search"} & set(scopes))))
        else None
    )
    start_kwargs = {"source_read_mode": source_read_mode}
    if task_id:
        start_kwargs["owner_task_id"] = task_id
    if cancel_event is not None:
        start_kwargs["cancel_event"] = cancel_event
    max_attempts = int(getattr(args, "max_attempts", 0) or 0)  # 0 = 无限续传（默认）
    cooldown = int(getattr(args, "cooldown", 0) or 15)
    attempt = 0
    rc = 3
    while True:
        attempt += 1
        if max_attempts > 0 and attempt > max_attempts:
            print("[task] attempt budget %d exhausted; exiting" % max_attempts, flush=True)
            return rc
        check_cancelled(cancel_event)
        if not converge_run.start(scopes, **start_kwargs):
            check_cancelled(cancel_event)
            print("[task] convergence already running.", flush=True)
            return 3
        rc = _wait_convergence(task_id)
        if rc == CANCELLED_EXIT_CODE:
            return rc
        if rc == 0:
            _schedule_tag_stats_for_dimensions(
                scopes.keys(), wait=getattr(args, "task_id", None) is None
            )
            # Keep the derived directory update attached to the successful
            # task end.  A standalone CLI waits; a command-center-owned task
            # leaves the coalesced updater running in the service process.
            _schedule_tag_directory_index_for_dimensions(
                scopes.keys(), wait=getattr(args, "task_id", None) is None
            )
            return 0
        if task_id:
            state = converge_run.get_owner_state(task_id) or {}
        else:
            state = converge_run.get_state() or {}
        fatal = state.get('fatal_error') or {}
        if fatal.get('recoverable') is False or fatal.get('error_code') == 'search_model_unavailable':
            print(fatal.get('message') or fatal['error_code'], flush=True)
            return rc
        backoff = min(cooldown * (2 ** min(attempt - 1, 10)), 300)
        print("[task] resuming from checkpoint in %ds (attempt %d): %s" % (
            backoff, attempt + 1, state.get("status_text", "")), flush=True)
        _wait_before_retry(backoff, cancel_event)
    return rc


def build_parser():
    parser = argparse.ArgumentParser(prog="aismart", description="AISmart Gallery unified gallery CLI")
    parser.add_argument("--profile", default=None, help="profile name, or env AISMART_PROFILE")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="incremental scan or metadata-only census")
    scan.add_argument("--dry-run", action="store_true")
    scan.add_argument("--census", action="store_true")
    scan.add_argument("--source", default=None)
    scan.add_argument("--include-unsupported", action="store_true")
    scan.add_argument("--follow-links", action="store_true")
    scan.add_argument("--register-only", action="store_true")
    scan.add_argument("--allow-existing", action="store_true")
    scan.add_argument("--compute-sha", action="store_true")
    scan.add_argument("--sha-workers", type=int, default=16)
    scan.set_defaults(func=cmd_scan)

    process = sub.add_parser("process", help="run convergence over the library")
    _add_processing_args(process)
    process.add_argument("--no-wait", action="store_true")
    process.add_argument("--poll-interval", type=float, default=5.0)
    process.set_defaults(func=cmd_process)

    repair_persistence = sub.add_parser(
        "repair-persistence",
        help="preview or apply conservative face-persistence metadata repair",
    )
    repair_persistence.add_argument(
        "--apply", action="store_true", help="write only provable metadata repairs"
    )
    repair_persistence.add_argument("--output", default=None, help="new JSON report path")
    repair_persistence.set_defaults(func=cmd_repair_persistence)

    face_cluster_smoke = sub.add_parser(
        "face-cluster-smoke",
        help="validate GPU clustering with real stored embeddings without applying labels",
    )
    face_cluster_smoke.add_argument("--sample-size", type=int, default=1000)
    face_cluster_smoke.add_argument("--ssh", default=None)
    face_cluster_smoke.add_argument("--remote-dir", default=None)
    face_cluster_smoke.add_argument("--conda", default=None)
    face_cluster_smoke.add_argument("--conda-env", default=None)
    face_cluster_smoke.add_argument("--gpu-ids", default=None)
    face_cluster_smoke.add_argument("--local-python", default=None)
    face_cluster_smoke.add_argument("--engine", choices=("faiss_ivfflat", "exact_topk"), default=None)
    face_cluster_smoke.set_defaults(func=cmd_face_cluster_smoke)

    face_cluster = sub.add_parser(
        "face-cluster",
        help="plan, stage, inspect, or explicitly apply face clustering",
    )
    face_cluster.add_argument(
        "--action", choices=("plan", "stage", "resume", "verify", "status", "apply"), default="stage"
    )
    face_cluster.add_argument("--apply", action="store_true")
    face_cluster.add_argument("--run-dir", default=None)
    face_cluster.add_argument("--ssh", default=None)
    face_cluster.add_argument("--remote-dir", default=None)
    face_cluster.add_argument("--conda", default=None)
    face_cluster.add_argument("--conda-env", default=None)
    face_cluster.add_argument("--gpu-ids", default=None)
    face_cluster.add_argument("--local-python", default=None)
    face_cluster.add_argument("--engine", choices=("faiss_ivfflat", "exact_topk"), default=None)
    face_cluster.add_argument("--nlist", type=int, default=None)
    face_cluster.add_argument("--nprobe", type=int, default=None)
    face_cluster.add_argument(
        "--backend", choices=("auto", "cpu-small", "faiss-cpu", "faiss-gpu"), default=None
    )
    face_cluster.add_argument(
        "--transport",
        choices=("local", "ssh", "worker-api", "remote-compute"),
        default=None,
    )
    face_cluster.add_argument("--worker-url", default=None)
    face_cluster.add_argument("--worker-token", default=None)
    face_cluster.set_defaults(func=cmd_face_cluster)

    face_status = sub.add_parser(
        "face-status", help="show numeric face scan closure and clustering eligibility"
    )
    face_status.add_argument("--json", action="store_true")
    face_status.set_defaults(func=cmd_face_status)

    face_deep_audit = sub.add_parser(
        "face-deep-audit", help="run a slow read-only full SQLite integrity check"
    )
    face_deep_audit.set_defaults(func=cmd_face_deep_audit)

    worker_node = sub.add_parser("worker-node", help="register or list persistent worker nodes")
    worker_node.add_argument("--action", choices=("register", "list"), default="list")
    worker_node.add_argument("--node-id", default=None)
    worker_node.add_argument("--endpoint", default=None)
    worker_node.add_argument("--token-env", default=None)
    worker_node.add_argument("--priority", type=int, default=100)
    worker_node.add_argument(
        "--allow-lan-http",
        action="store_true",
        default=None,
        help="allow plain HTTP for private LAN worker endpoints",
    )
    worker_node.set_defaults(func=cmd_worker_node)

    build = sub.add_parser("build", help="plan or run a safe resumable gallery build")
    _add_processing_args(build)
    _add_build_args(build)
    build.set_defaults(func=cmd_build)

    rebuild = sub.add_parser("rebuild", help="plan or run an explicit database rebuild")
    _add_processing_args(rebuild)
    _add_build_args(rebuild)
    rebuild.add_argument("--reset-db", action="store_true")
    rebuild.add_argument("--backup-db", action="store_true")
    rebuild.set_defaults(func=cmd_rebuild)

    supervise = sub.add_parser("supervise", help="crash-resilient supervised local processing")
    _add_processing_args(supervise)
    supervise.add_argument("--log", default=None)
    supervise.add_argument("--max-attempts", type=int, default=0,
                           help="0 = unlimited resume (default); the supervisor never stops "
                                "on its own until the run completes")
    supervise.add_argument("--cooldown", type=int, default=None)
    supervise.add_argument("--detached", action="store_true")
    supervise.add_argument("--face-subprocess", dest="face_subprocess", action="store_true", default=True)
    supervise.add_argument("--no-face-subprocess", dest="face_subprocess", action="store_false")
    supervise.set_defaults(func=cmd_supervise)

    status = sub.add_parser("status", help="read-only list of local supervisor/main/face PIDs")
    status.set_defaults(func=cmd_status)

    stop = sub.add_parser("stop", help="explicitly stop selected local supervisor/PID tree")
    stop.add_argument("--pid", type=int, default=None)
    stop.add_argument("--supervisor", action="store_true")
    stop.add_argument("--yes", action="store_true")
    stop.set_defaults(func=cmd_stop)

    monitor = sub.add_parser("monitor", help="read-only health/progress monitor")
    monitor.add_argument("--interval", type=int, default=60)
    monitor.add_argument("--once", action="store_true")
    monitor.add_argument("--no-db", action="store_true")
    monitor.set_defaults(func=cmd_monitor)

    serve = sub.add_parser("serve", help="launch the web app")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--no-open", dest="open_browser", action="store_false")
    serve.set_defaults(open_browser=True)
    serve.set_defaults(func=cmd_serve)

    task = sub.add_parser("task", help="run a web-panel task through the CLI command center")
    task.add_argument("task_name", choices=[
        "scan", "thumbnail", "thumbnail-reconcile", "description", "colors", "itoi", "video_itoi",
        "integrity", "tags", "scene", "caption", "face", "cluster", "recluster",
        "impact", "converge", "update_all", "tag-stats", "tag-directory-index",
    ])
    task.add_argument("--force", action="store_true")
    task.add_argument("--overwrite", action="store_true")
    task.add_argument("--scope-dim", action="append", default=[])
    task.add_argument("--detached", action="store_true",
                      help="thumbnail-reconcile only: launch a detached child and return launch status")
    task.add_argument("--run-id", default=None,
                      help="run id: thumbnail-reconcile status/heartbeat files, or the "
                           "pending tag-directory index build used with --resume")
    task.add_argument("--start-id", type=int, default=0,
                      help="thumbnail-reconcile only: resume after this files.db id")
    task.add_argument(
        "--source", default="all",
        help="tag-stats source: all, wd, ram, scene, user (comma-separated allowed)",
    )
    task.add_argument("--backfill", action="store_true",
                      help="build and publish a complete persistent tag-directory index")
    task.add_argument("--sharded", action="store_true",
                      help="build a v3 multi-process sharded tag-directory index (much faster for 1M-10M libraries)")
    task.add_argument("--workers", type=int, default=None,
                      help="optional worker process count for --sharded backfill")
    task.add_argument("--resume", action="store_true",
                      help="resume the named pending tag-directory index build")
    task.add_argument("--ensure-indexes", action="store_true",
                      help="add the covering member-filter index to the current snapshot in place")
    task.add_argument("--llm-provider", default=None,
                      help="configured provider id for task caption (defaults to the active profile)")
    task.add_argument("--file-ids", default=None,
                      help="comma-separated file ids for task caption (maximum 5000)")
    task.set_defaults(func=cmd_task)

    hp = sub.add_parser("hash-password", help="generate a scrypt password hash for AISMART_AUTH_PASSWORD_HASH")
    hp.add_argument("--password", default=None, help="plaintext password (prefer interactive prompt or --stdin)")
    hp.add_argument("--stdin", action="store_true", help="read password from stdin")
    hp.set_defaults(func=cmd_hash_password)
    return parser


def cmd_hash_password(args):
    import getpass
    from services.auth import hash_password

    if args.password is not None:
        password = args.password
    elif args.stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    else:
        first = getpass.getpass("Password: ")
        second = getpass.getpass("Confirm password: ")
        if first != second:
            print("Passwords do not match.", file=sys.stderr)
            return 1
        password = first
    if not password:
        print("Password must not be empty.", file=sys.stderr)
        return 1
    print(hash_password(password))
    return 0


def _add_processing_args(parser):
    parser.add_argument("--scope", default="stale_missing", choices=["stale_missing", "stale", "all"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--disable", action="append", default=[], metavar="DIM")
    parser.add_argument("--dim", action="append", default=[])
    parser.add_argument("--include-llm", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--avif-effort", type=int, default=None)
    parser.add_argument("--concurrent", dest="concurrent", action="store_true",
                        default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-concurrent", dest="concurrent", action="store_false",
                        help=argparse.SUPPRESS)
    parser.add_argument("--resume-key", default=None)
    parser.add_argument("--change-key", default=None)
    parser.add_argument("--read-order", default="path", choices=_READ_ORDERS)
    parser.add_argument("--source-read-mode", default="parallel", choices=_SOURCE_READ_MODES)
    parser.add_argument("--source-read-workers", type=int, default=0)
    parser.add_argument("--only", default=None, help="comma-separated dimensions to run")
    parser.add_argument("--stage", default="all", choices=_STAGES)
    parser.add_argument("--schedule", default=None, choices=_SCHEDULES)
    parser.add_argument("--thumb-short-edge", type=int, default=None)
    parser.add_argument("--thumb-quality", type=int, default=None)
    parser.add_argument("--thumb-chunk", type=int, default=None, help="thumbnail persistence chunk size (AISMART_THUMB_SIG_CHUNK, 1..10000, default 100)")
    parser.add_argument("--thumb-workers", type=int, default=None, help="concurrent thumbnail generation workers (AISMART_THUMB_WORKERS, 1..64, default min(cpu,8))")
    parser.add_argument("--face-model", default=None)
    parser.add_argument("--face-det-size", default=None, help="e.g. 640x640 or 640")
    parser.add_argument("--face-det-thresh", type=float, default=None)
    parser.add_argument("--face-crop-size", type=int, default=None)
    parser.add_argument("--face-cluster-thresh", type=float, default=None)
    parser.add_argument("--face-match-thresh", type=float, default=None)
    parser.add_argument("--face-cluster-top-k", type=int, default=None, help="AISMART_FACE_CLUSTER_TOP_K")
    parser.add_argument("--face-cluster-min-samples", type=int, default=None, help="AISMART_FACE_CLUSTER_MIN_SAMPLES")
    parser.add_argument("--face-cluster-nlist", type=int, default=None, help="AISMART_FACE_CLUSTER_NLIST")
    parser.add_argument("--face-cluster-nprobe", type=int, default=None, help="AISMART_FACE_CLUSTER_NPROBE")
    parser.add_argument("--search-model", default=None, help="e.g. clip or mobilenet_v3")
    parser.add_argument("--clip-model", default=None)
    parser.add_argument("--clip-pretrained", default=None)
    parser.add_argument("--search-batch", type=int, default=None)
    parser.add_argument("--scene-batch", type=int, default=None, help="AISMART_SCENE_BATCH (1..64)")
    parser.add_argument("--fanout-workers", type=int, default=None, help="AISMART_FANOUT_WORKERS (alias AISMART_MAX_WORKERS)")
    parser.add_argument("--fanout-failure-threshold", type=int, default=None, help="AISMART_FANOUT_FAILURE_THRESHOLD")
    parser.add_argument("--prefetch-files", type=int, default=None, help="AISMART_SOURCE_PREFETCH_FILES")
    parser.add_argument("--prefetch-mb", type=int, default=None, help="AISMART_SOURCE_PREFETCH_MB")
    parser.add_argument("--search-vram-limit", type=int, default=None, help="AISMART_SEARCH_VRAM_LIMIT_MB")
    parser.add_argument("--search-checkpoint-rows", type=int, default=None, help="AISMART_SEARCH_INDEX_CHECKPOINT_ROWS")
    parser.add_argument("--tag-target-limit", type=int, default=None, help="AISMART_TAG_TARGET_LIMIT")
    parser.add_argument("--tag-rerun-started-at", default=None, help="AISMART_TAG_RERUN_STARTED_AT timestamp")
    parser.add_argument("--llm-api-base", default=None, help="AISMART_LLM_API_BASE")
    parser.add_argument("--llm-api-key", default=None, help="AISMART_LLM_API_KEY")
    parser.add_argument("--llm-model", default=None, help="AISMART_LLM_MODEL")
    parser.add_argument("--llm-max-image-size", type=int, default=None, help="AISMART_LLM_MAX_IMAGE_SIZE")
    parser.add_argument("--llm-concurrency", type=int, default=None, help="AISMART_LLM_CONCURRENCY")
    parser.add_argument("--llm-timeout", type=int, default=None, help="AISMART_LLM_TIMEOUT")
    parser.add_argument("--gpu-model-root", default=None, help="AISMART_GPU_MODEL_ROOT")


def _add_build_args(parser):
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--process", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=5.0)


def main(argv=None, task_id=None, cancel_event=None):
    args = build_parser().parse_args(argv)
    args.task_id = task_id
    args.cancel_event = cancel_event
    try:
        return args.func(args) or 0
    except TaskCancelled:
        return CANCELLED_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
