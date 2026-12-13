# PURPOSE: Crash-resilient local profile supervisor used by the unified CLI.
# WHEN: Run via python -m services.local_supervisor.
# MAINTAIN: Keep this scoped to services.local_runner and this repository.
# DO NOT: Kill broad process names or write source libraries.
import argparse
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Crash-resilient local supervisor.")
    parser.add_argument("--profile", default="local")
    parser.add_argument("--scope", default="stale_missing", choices=["stale_missing", "stale", "all"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dim", action="append", default=[])
    parser.add_argument("--max-attempts", type=int, default=0,
                        help="0 = unlimited (default); supervisor never stops on its own "
                             "until the run completes or the user cancels")
    parser.add_argument("--cooldown", type=int, default=15)
    parser.add_argument("--resume-key", default=None)
    parser.add_argument("--change-key", default=None)
    parser.add_argument("--read-order", default="path")
    parser.add_argument("--source-read-mode", default=None)
    parser.add_argument("--source-read-workers", type=int, default=0)
    parser.add_argument("--target-limit", type=int, default=0)
    parser.add_argument("--gpu-monitor-ssh", default=None)
    parser.add_argument("--gpu-window-seconds", type=int, default=15)
    parser.add_argument("--gpu-warmup-items", type=int, default=0)
    parser.add_argument("--measurement-seconds", type=int, default=0)
    parser.add_argument("--max-both-idle-samples", type=int, default=300)
    parser.add_argument("--evidence-jsonl", default=None)
    parser.add_argument("--full-rerun-manifest", default=None)
    parser.add_argument("--log", default=None)
    return parser.parse_args(argv)


def _child_args(args):
    cmd = [sys.executable, "-m", "services.local_runner", "--profile", args.profile, "--scope", args.scope]
    if args.limit and args.limit > 0:
        cmd += ["--limit", str(args.limit)]
    for dim in args.dim or ["llm:enabled=false"]:
        cmd += ["--dim", dim]
    for flag, value in (("--resume-key", args.resume_key), ("--change-key", args.change_key),
                        ("--read-order", args.read_order), ("--source-read-mode", args.source_read_mode)):
        if value:
            cmd += [flag, value]
    if args.source_read_workers:
        cmd += ["--source-read-workers", str(args.source_read_workers)]
    if args.target_limit > 0:
        cmd += ["--target-limit", str(args.target_limit)]
    if args.full_rerun_manifest:
        cmd += ["--full-rerun-manifest", args.full_rerun_manifest]
    if args.gpu_monitor_ssh:
        cmd += ["--gpu-monitor-ssh", args.gpu_monitor_ssh]
        for flag, value in (
            ("--gpu-window-seconds", args.gpu_window_seconds),
            ("--gpu-warmup-items", args.gpu_warmup_items),
            ("--measurement-seconds", args.measurement_seconds),
            ("--max-both-idle-samples", args.max_both_idle_samples),
        ):
            cmd += [flag, str(value)]
        if args.evidence_jsonl:
            cmd += ["--evidence-jsonl", args.evidence_jsonl]
    return cmd


def _is_terminal_exit_code(return_code):
    # 仅完成(0)与已有实例在跑(1)为终态；其余（2/20/30/75 等）一律自动续传重试。
    # 退出条件只有两个：任务完成，或用户手动取消（外部进程停止）。
    return int(return_code) in (0, 1)


def _log_dir(args):
    safe_profile = (args.profile or "local").strip() or "local"
    return os.path.join(REPO, "logs", "%s_local" % safe_profile)


def _redirect(log_path):
    if not log_path:
        return None
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    handle = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")
    sys.stdout = handle
    sys.stderr = handle
    return handle


def main(argv=None):
    args = _parse_args(argv)
    log_dir = _log_dir(args)
    os.makedirs(log_dir, exist_ok=True)
    _redirect(args.log)
    from services import local_process_control
    local_process_control.write_supervisor_pid(
        REPO, os.getpid(), args.log or "", " ".join(sys.argv), profile=args.profile)

    cmd = _child_args(args)
    print("=== %s local supervisor ===" % args.profile, flush=True)
    print("  child:", " ".join(cmd), flush=True)
    attempt = 0
    while True:
        attempt += 1
        if args.max_attempts > 0 and attempt > args.max_attempts:
            print("[loop] attempt budget %d exhausted; exiting rc=5" % args.max_attempts, flush=True)
            return 5
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(log_dir, "attempt_%03d_%s.log" % (attempt, stamp))
        print("[loop] attempt %d log=%s" % (attempt, log_path), flush=True)
        with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=REPO)
            rc = proc.wait()
        print("[loop] attempt %d ended rc=%s" % (attempt, rc), flush=True)
        if _is_terminal_exit_code(rc):
            return rc
        backoff = min(max(0, args.cooldown) * (2 ** min(attempt - 1, 10)), 300)
        print("[loop] recoverable rc=%s; auto-resuming from checkpoint in %ds (attempt %d)"
              % (rc, backoff, attempt + 1), flush=True)
        time.sleep(backoff)
    return 5


if __name__ == "__main__":
    sys.exit(main())
