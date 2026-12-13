# PURPOSE: Run product validation, acceptance, and the one authorized P100 build with durable evidence.
# WHEN: A stable Gallery stage should execute without AI polling or normal-log ingestion.
# MAINTAIN: Keep commands argv-only, non-retrying, event-oriented, and free of secret values.
# DO NOT: Add semantic retries, shell command strings, implicit network fallback, or destructive cleanup.
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import tomllib
import uuid


SCHEMA_VERSION = 1
MAX_EXCERPT = 2048
TRUNCATION_THRESHOLD = 4096


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_json_atomic(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.pending")
    with pending.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        check=False,
    )


def _changed_files(root: Path) -> list[str]:
    result = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    if result.returncode:
        return []
    changed = []
    for line in result.stdout.decode("utf-8", "replace").splitlines():
        value = line[3:].strip()
        if " -> " in value:
            value = value.split(" -> ", 1)[1]
        if value:
            changed.append(value.replace("\\", "/"))
    return sorted(dict.fromkeys(changed))


def _git_state(root: Path, changed_files: list[str]) -> dict:
    branch = _git(root, "branch", "--show-current")
    head = _git(root, "rev-parse", "HEAD")
    diff = _git(root, "diff", "--binary", "HEAD")
    digest = hashlib.sha256()
    digest.update(diff.stdout if diff.returncode == 0 else b"")
    for relative in changed_files:
        digest.update(relative.encode("utf-8"))
        target = root / relative
        if target.is_symlink():
            digest.update(b"symlink\0" + os.readlink(target).encode("utf-8", "replace"))
        elif target.is_file():
            with target.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
    return {
        "branch": branch.stdout.decode("utf-8", "replace").strip() if branch.returncode == 0 else "unavailable",
        "head": head.stdout.decode("ascii", "replace").strip() if head.returncode == 0 else "unavailable",
        "dirty_diff_hash": digest.hexdigest(),
    }


def _environment_fingerprint() -> str:
    safe = {
        "executable": sys.executable,
        "platform": platform.platform(),
        "python": sys.version,
    }
    return hashlib.sha256(_json_bytes(safe)).hexdigest()


def _validate_manifest(manifest: dict) -> dict:
    if not isinstance(manifest, dict) or int(manifest.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError("product execution manifest schema is unsupported")
    if not isinstance(manifest.get("stage"), str) or not manifest["stage"].strip():
        raise ValueError("product execution stage is required")
    commands = manifest.get("commands")
    if not isinstance(commands, dict) or not commands:
        raise ValueError("product execution commands are required")
    for command_id, spec in commands.items():
        if not isinstance(command_id, str) or not isinstance(spec, dict):
            raise ValueError("product execution command is invalid")
        argv = spec.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(value, str) and value for value in argv):
            raise ValueError(f"product execution argv is invalid: {command_id}")
        if "retries" in spec:
            raise ValueError(f"product execution retries are forbidden: {command_id}")
    return manifest


def load_manifest(path) -> dict:
    with Path(path).open("rb") as handle:
        return _validate_manifest(tomllib.load(handle))


def _expand(value: str, root: Path) -> str:
    return value.replace("{python}", sys.executable).replace("{root}", str(root))


def _select_commands(manifest: dict, changed_files: list[str], full: bool) -> list[str]:
    selected = list(manifest.get("full" if full else "always") or [])
    if not full:
        for rule in manifest.get("impact_rules") or []:
            patterns = rule.get("patterns") or []
            if any(fnmatch.fnmatch(path, pattern) for path in changed_files for pattern in patterns):
                selected.extend(rule.get("checks") or [])
    commands = manifest["commands"]
    ordered = []

    def include(command_id: str) -> None:
        if command_id not in commands:
            raise ValueError(f"unknown product execution command: {command_id}")
        for dependency in commands[command_id].get("requires") or []:
            include(dependency)
        if command_id not in ordered:
            ordered.append(command_id)

    for command_id in selected:
        include(command_id)
    return ordered


def _normalise_failure(text: str, root: Path) -> str:
    line = next((value.strip() for value in text.splitlines() if value.strip()), "command failed")
    line = line.replace(str(root), "<ROOT>").replace(str(root).replace("\\", "/"), "<ROOT>")
    line = re.sub(r"\b[0-9]+\b", "<N>", line)
    line = re.sub(r"\s+", " ", line)
    return line[:512]


def _safe_cwd(root: Path, value: str | None) -> Path:
    target = (root / (value or ".")).resolve()
    if target != root and root not in target.parents:
        raise ValueError("product execution cwd escapes repository root")
    return target


def _run_command(root: Path, run_dir: Path, command_id: str, spec: dict) -> dict:
    argv = [_expand(value, root) for value in spec["argv"]]
    stdout_path = run_dir / f"{command_id}.stdout.log"
    stderr_path = run_dir / f"{command_id}.stderr.log"
    environment = os.environ.copy()
    environment.update({key: _expand(str(value), root) for key, value in (spec.get("env") or {}).items()})
    started_at = _utc_now()
    started = time.monotonic()
    try:
        completed = subprocess.run(
            argv,
            cwd=_safe_cwd(root, spec.get("cwd")),
            env=environment,
            capture_output=True,
            check=False,
            timeout=float(spec.get("timeout_seconds", 600)),
        )
        stdout = completed.stdout or b""
        stderr = completed.stderr or b""
        returncode = int(completed.returncode)
        failure_kind = None
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or b""
        stderr = (exc.stderr or b"") + b"\ncommand timed out"
        returncode = 124
        failure_kind = "timeout"
    except OSError as exc:
        stdout = b""
        stderr = str(exc).encode("utf-8", "replace")
        returncode = 127
        failure_kind = "process_start"
    stdout_path.write_bytes(stdout)
    stderr_path.write_bytes(stderr)
    combined = (stderr or stdout).decode("utf-8", "replace")
    return {
        "argv": argv,
        "status": "passed" if returncode == 0 else "failed",
        "returncode": returncode,
        "failure_kind": failure_kind,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "duration_seconds": round(time.monotonic() - started, 6),
        "stdout_path": str(stdout_path.resolve()),
        "stderr_path": str(stderr_path.resolve()),
        "output_truncated": len(stdout) > TRUNCATION_THRESHOLD or len(stderr) > TRUNCATION_THRESHOLD,
        "failure_signature": None if returncode == 0 else _normalise_failure(combined, root),
        "excerpt": "" if returncode == 0 else combined[:MAX_EXCERPT],
    }


def _summary_from_state(state: dict) -> dict:
    return {
        "run_id": state["run_id"],
        "stage": state["stage"],
        "status": state["status"],
        "exit_code": state["exit_code"],
        "failure_count": sum(group["count"] for group in state["failure_groups"]),
        "failure_groups": state["failure_groups"],
        "first_deviation": state["first_deviation"],
        "evidence_index": state["evidence_index"],
        "needs_judgment": state["needs_judgment"],
        "needs_human": state["needs_human"],
    }


def summarize_state(path) -> dict:
    return _summary_from_state(json.loads(Path(path).read_text(encoding="utf-8")))


def _stage_cache_key(manifest: dict, selected: list[str], git_state: dict,
                     environment_fingerprint: str, full: bool) -> str:
    return hashlib.sha256(_json_bytes({
        "schema_version": SCHEMA_VERSION,
        "manifest": manifest,
        "selected_commands": selected,
        "git": git_state,
        "environment_fingerprint": environment_fingerprint,
        "full": bool(full),
    })).hexdigest()


def _cached_stage(cache_path: Path, cache_key: str) -> dict | None:
    if cache_path.is_symlink() or not cache_path.is_file():
        return None
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache.get("cache_key") != cache_key:
            return None
        state_path = Path(cache["state_path"])
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if state.get("status") != "passed" or state.get("cache_key") != cache_key:
        return None
    if not Path(state.get("evidence_index", "")).is_file():
        return None
    state["cache_hit"] = True
    return state


def run_manifest(root, manifest, evidence_root, *, run_id=None, changed_files=None,
                 full=False, cache_path=None) -> dict:
    root = Path(root).resolve()
    manifest = _validate_manifest(dict(manifest))
    changed = sorted(dict.fromkeys(changed_files if changed_files is not None else _changed_files(root)))
    selected = _select_commands(manifest, changed, full)
    git_state = _git_state(root, changed)
    environment_fingerprint = _environment_fingerprint()
    cache_key = _stage_cache_key(
        manifest, selected, git_state, environment_fingerprint, full
    )
    cache_path = Path(cache_path).resolve() if cache_path is not None else None
    if cache_path is not None:
        cached = _cached_stage(cache_path, cache_key)
        if cached is not None:
            return cached
    run_id = str(run_id or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:12]}")
    run_dir = Path(evidence_root).resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    command_results = {}
    not_executed = []
    started_at = _utc_now()
    for command_id in selected:
        spec = manifest["commands"][command_id]
        blocked_by = [
            value for value in spec.get("requires") or []
            if command_results.get(value, {}).get("status") != "passed"
        ]
        if blocked_by:
            command_results[command_id] = {
                "status": "not_executed",
                "blocked_by": blocked_by,
                "returncode": None,
            }
            not_executed.append(command_id)
            continue
        command_results[command_id] = _run_command(root, run_dir, command_id, spec)

    groups = {}
    first_deviation = None
    for command_id in selected:
        result = command_results[command_id]
        if result["status"] != "failed":
            continue
        signature = result["failure_signature"]
        groups.setdefault(signature, []).append(command_id)
        if first_deviation is None:
            first_deviation = {
                "command_id": command_id,
                "expected": "exit code 0",
                "actual": f"exit code {result['returncode']}",
                "excerpt": result["excerpt"],
            }
    failure_groups = [
        {"signature": signature, "commands": commands, "count": len(commands)}
        for signature, commands in groups.items()
    ]
    status = "failed" if failure_groups or not_executed else "passed"
    state_path = run_dir / "state.json"
    evidence_index_path = run_dir / "evidence-index.json"
    evidence_index = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "state_path": str(state_path.resolve()),
        "commands": {
            command_id: {
                key: value for key, value in result.items()
                if key in {"status", "returncode", "stdout_path", "stderr_path", "output_truncated", "blocked_by"}
            }
            for command_id, result in command_results.items()
        },
    }
    evidence_index_path.write_text(json.dumps(evidence_index, indent=2, sort_keys=True), encoding="utf-8")
    state = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "stage": manifest["stage"],
        "status": status,
        "exit_code": 0 if status == "passed" else 1,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "git": git_state,
        "environment_fingerprint": environment_fingerprint,
        "cache_key": cache_key,
        "cache_hit": False,
        "changed_files": changed,
        "selected_commands": selected,
        "completed_gates": [key for key, value in command_results.items() if value["status"] == "passed"],
        "unverified_gates": not_executed,
        "commands": command_results,
        "failure_groups": failure_groups,
        "tests_not_executed": not_executed,
        "first_deviation": first_deviation,
        "evidence_index": str(evidence_index_path.resolve()),
        "state_path": str(state_path.resolve()),
        "needs_judgment": status == "failed",
        "needs_human": False,
        "metrics": {
            "ai_activations": 0,
            "ai_facing_evidence_bytes": 0,
            "repeated_file_reads": 0,
            "equivalent_command_attempts": 0,
            "full_regression_count": int(bool(full)),
            "repair_rounds": 0,
            "subagent_count": 0,
            "nonessential_user_interruptions": 0,
        },
    }
    state["metrics"]["ai_facing_evidence_bytes"] = len(_json_bytes(_summary_from_state(state)))
    _write_json_atomic(state_path, state)
    if cache_path is not None and status == "passed":
        _write_json_atomic(cache_path, {
            "schema_version": SCHEMA_VERSION,
            "cache_key": cache_key,
            "state_path": str(state_path.resolve()),
        })
    return state


def run_stage_machine(root, manifests, evidence_root, state_root, *, full=False) -> dict:
    root = Path(root).resolve()
    evidence_root = Path(evidence_root).resolve()
    state_root = Path(state_root).resolve()
    stages = {}
    completed = []
    seen = set()
    failed_stage = None
    for raw_manifest in manifests:
        manifest = _validate_manifest(dict(raw_manifest))
        stage = manifest["stage"]
        if stage in seen:
            raise ValueError(f"duplicate product stage: {stage}")
        seen.add(stage)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", stage).strip("-")
        if not safe_name:
            raise ValueError("product stage name is invalid")
        state = run_manifest(
            root,
            manifest,
            evidence_root,
            full=full,
            cache_path=state_root / "stages" / f"{safe_name}.json",
        )
        stages[stage] = {
            "status": state["status"],
            "run_id": state["run_id"],
            "state_path": state["state_path"],
            "cache_hit": bool(state.get("cache_hit")),
            "cache_key": state["cache_key"],
        }
        if state["status"] != "passed":
            failed_stage = stage
            break
        completed.append(stage)
    pipeline = {
        "schema_version": SCHEMA_VERSION,
        "status": "failed" if failed_stage else "passed",
        "completed_stages": completed,
        "failed_stage": failed_stage,
        "stages": stages,
        "needs_judgment": failed_stage is not None,
        "needs_human": False,
        "updated_at": _utc_now(),
    }
    pipeline_path = state_root / "pipeline-state.json"
    pipeline["state_path"] = str(pipeline_path.resolve())
    _write_json_atomic(pipeline_path, pipeline)
    return pipeline


def p100_build_manifest(source_dir, version: str) -> dict:
    source = Path(source_dir).resolve()
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "p100-product-build",
        "commands": {
            "p100-product-build": {
                "argv": [
                    "bash",
                    str(source / "scripts" / "build_product_images_p100.sh"),
                    str(source),
                    str(version),
                ],
                "timeout_seconds": 86400,
            },
        },
        "always": ["p100-product-build"],
        "full": ["p100-product-build"],
        "impact_rules": [],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("validate-product", "accept-product-numeric"):
        command = subparsers.add_parser(action)
        command.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--evidence-root", type=Path, required=True)
        command.add_argument("--full", action="store_true")
        command.add_argument("--cache-state", type=Path)
    pipeline = subparsers.add_parser("run-product-pipeline")
    pipeline.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    pipeline.add_argument("--config", type=Path, action="append", required=True)
    pipeline.add_argument("--evidence-root", type=Path, required=True)
    pipeline.add_argument("--state-root", type=Path, required=True)
    pipeline.add_argument("--full", action="store_true")
    build = subparsers.add_parser("build-product-images-p100")
    build.add_argument("--source-dir", type=Path, required=True)
    build.add_argument("--version", required=True)
    build.add_argument("--evidence-root", type=Path, required=True)
    summary = subparsers.add_parser("summarize-product-run")
    summary.add_argument("--state", type=Path, required=True)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.action == "summarize-product-run":
        print(json.dumps(summarize_state(args.state), sort_keys=True))
        return 0
    if args.action == "build-product-images-p100":
        root = args.source_dir.resolve()
        manifest = p100_build_manifest(root, args.version)
    elif args.action == "run-product-pipeline":
        root = args.root.resolve()
        manifests = [load_manifest(path) for path in args.config]
        state = run_stage_machine(
            root, manifests, args.evidence_root, args.state_root, full=args.full
        )
        print(json.dumps(state, sort_keys=True))
        return 0 if state["status"] == "passed" else 1
    else:
        root = args.root.resolve()
        manifest = load_manifest(args.config)
    state = run_manifest(
        root,
        manifest,
        args.evidence_root,
        full=getattr(args, "full", False),
        cache_path=getattr(args, "cache_state", None),
    )
    print(json.dumps(_summary_from_state(state), sort_keys=True))
    return state["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
