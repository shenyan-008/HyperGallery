# PURPOSE: Seal existing Gallery App evidence into one machine-readable ready-for-NAS state.
# WHEN: All local Photos_TEST, image, restart, package, and package-replay gates already passed.
# MAINTAIN: Revalidate hashes and runtime invariants without repeating builds or expensive acceptance.
# DO NOT: Contact a NAS, mutate databases, rebuild images, accept NAS, or delete prior evidence.
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

from scripts.gallery_app_oracle import compare_oracles
from scripts.package_gallery_app_nas import verify_nas_bundle
from services.profile_snapshot import verify_profile_snapshot


LOCAL_STAGES = [
    "preflight",
    "source_baseline",
    "profile_snapshot",
    "focused_validation",
    "full_validation",
    "image_build",
    "cli_oracle",
    "docker_acceptance",
    "restart_acceptance",
    "package",
    "package_replay",
    "final_verify",
    "committed",
    "ready_for_nas",
]


class GalleryAppReleaseStateError(RuntimeError):
    pass


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise GalleryAppReleaseStateError(f"required evidence is missing: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GalleryAppReleaseStateError(f"invalid JSON evidence: {path.name}") from error
    if not isinstance(value, dict):
        raise GalleryAppReleaseStateError(f"JSON evidence must be an object: {path.name}")
    return value


def _run(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        errors="strict",
        check=False,
    )


def _git(root: Path, *args: str) -> str:
    result = _run(["git", *args], cwd=root)
    if result.returncode:
        raise GalleryAppReleaseStateError("Git state inspection failed")
    return result.stdout.strip()


def _evidence(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": _hash(path), "size": path.stat().st_size}


def _verify_source(snapshot: Path, source: Path) -> int:
    manifest = _json(snapshot / "profile-manifest.json")
    mismatches = []
    for record in manifest.get("files") or []:
        relative = Path(*str(record.get("path", "")).split("/"))
        candidate = source / relative
        if (
            candidate.is_symlink()
            or not candidate.is_file()
            or candidate.stat().st_size != int(record.get("size", -1))
            or _hash(candidate) != record.get("sha256")
        ):
            mismatches.append(relative.as_posix())
    if mismatches:
        raise GalleryAppReleaseStateError("protected profile differs from the sealed snapshot")
    return len(manifest.get("files") or [])


def _verify_browser(path: Path) -> dict:
    result = _json(path)
    expected = {
        "registered_files": 3977,
        "images": 3967,
        "people": 51,
        "successful_media_responses": 0,
        "page_errors": 0,
    }
    if any(int(result.get(key, -1)) != value for key, value in expected.items()):
        raise GalleryAppReleaseStateError(f"browser evidence failed: {path.name}")
    if int(result.get("visible_items", 0)) <= 0 or int(result.get("blocked_media_requests", 0)) <= 0:
        raise GalleryAppReleaseStateError(f"browser evidence is incomplete: {path.name}")
    return result


def _docker_state(root: Path, container: str, image_id: str) -> dict:
    inspected = _run(["docker", "inspect", container], cwd=root)
    if inspected.returncode:
        raise GalleryAppReleaseStateError("accepted package-replay container is unavailable")
    records = json.loads(inspected.stdout)
    record = records[0]
    health = (record.get("State", {}).get("Health") or {}).get("Status")
    if record.get("Image") != image_id or record.get("State", {}).get("Status") != "running" or health != "healthy":
        raise GalleryAppReleaseStateError("package-replay container is not the accepted healthy image")
    requests = record.get("HostConfig", {}).get("DeviceRequests")
    if requests:
        raise GalleryAppReleaseStateError("Gallery App container requests GPU access")
    mounts = {item.get("Destination"): bool(item.get("RW")) for item in record.get("Mounts") or []}
    if mounts.get("/library") is not False or mounts.get("/data") is not True:
        raise GalleryAppReleaseStateError("Gallery App mount isolation is invalid")
    top = _run(["docker", "top", container, "-eo", "user,pid,ppid,comm"], cwd=root)
    if top.returncode or not any(line.split() and line.split()[0] == "10001" for line in top.stdout.splitlines()[1:]):
        raise GalleryAppReleaseStateError("Gallery App PID 1 is not running as UID 10001")
    return {"container": container, "health": health, "image_id": image_id, "mounts": mounts, "uid": 10001}


def assemble_release_state(*, branch: str, head: str, image_id: str,
                           package_manifest_sha256: str, snapshot_manifest_sha256: str,
                           oracle_sha256: str, browser_sha256: str,
                           evidence: dict) -> dict:
    return {
        "schema": "gallery-app-release-state",
        "schema_version": 1,
        "status": "ready_for_nas",
        "completed_stages": list(LOCAL_STAGES),
        "pending_stage": "nas_accepted",
        "nas_accepted": False,
        "needs_judgment": False,
        "needs_human": True,
        "branch": branch,
        "head": head,
        "inputs": {
            "image_id": image_id,
            "package_manifest_sha256": package_manifest_sha256,
            "snapshot_manifest_sha256": snapshot_manifest_sha256,
            "oracle_sha256": oracle_sha256,
            "browser_sha256": browser_sha256,
        },
        "evidence": evidence,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def finalize_release(*, root: Path, package: Path, snapshot: Path, source_profile: Path,
                     library: Path, runtime: Path, full_state: Path, build_log: Path,
                     container: str, image_id: str, output: Path) -> dict:
    root = root.resolve()
    if _git(root, "status", "--porcelain"):
        raise GalleryAppReleaseStateError("product worktree must be clean")
    branch = _git(root, "branch", "--show-current")
    head = _git(root, "rev-parse", "HEAD")
    if branch != "codex/gallery-docker-product":
        raise GalleryAppReleaseStateError("unexpected product branch")

    snapshot_manifest = verify_profile_snapshot(snapshot.resolve(), library.resolve())
    source_files = _verify_source(snapshot.resolve(), source_profile.resolve())
    package_manifest = verify_nas_bundle(package.resolve())
    if package_manifest.get("image", {}).get("id") != image_id:
        raise GalleryAppReleaseStateError("package image ID differs from the accepted image")

    static_state = _json(full_state.resolve())
    if static_state.get("status") != "passed" or static_state.get("failed_stage") is not None:
        raise GalleryAppReleaseStateError("full static validation is not passed")
    if not build_log.is_file() or "DONE" not in build_log.read_text(encoding="utf-8", errors="replace"):
        raise GalleryAppReleaseStateError("final image build evidence is incomplete")

    accepted = runtime / "gallery-app-acceptance" / "evidence"
    replay = runtime / "gallery-app-package-replay"
    cli = _json(accepted / "cli-oracle.json")
    docker = _json(accepted / "docker-acceptance.json")
    restart = _json(accepted / "restart-acceptance.json")
    replay_oracle = _json(replay / "package-replay-oracle.json")
    oracle_hash = compare_oracles(cli, docker)["oracle_sha256"]
    for actual in (restart, replay_oracle):
        if compare_oracles(cli, actual)["oracle_sha256"] != oracle_hash:
            raise GalleryAppReleaseStateError("acceptance oracles differ")

    browser_paths = [
        accepted / "cli-browser.json",
        accepted / "docker-browser.json",
        accepted / "restart-browser.json",
        replay / "package-replay-browser.json",
    ]
    browsers = [_verify_browser(path) for path in browser_paths]
    browser_hashes = {_hash(path) for path in browser_paths}
    if len(browser_hashes) != 1 or any(browser != browsers[0] for browser in browsers[1:]):
        raise GalleryAppReleaseStateError("browser acceptance evidence differs")

    package_compose = package / "docker-compose.yml"
    source_compose = root / "Gallery-App" / "docker-compose.yml"
    if _hash(package_compose) != _hash(source_compose):
        raise GalleryAppReleaseStateError("packaged Compose differs from the accepted source")
    runtime_state = _docker_state(root, container, image_id)

    evidence_paths = {
        "full_validation": full_state,
        "image_build": build_log,
        "cli_oracle": accepted / "cli-oracle.json",
        "cli_browser": browser_paths[0],
        "docker_acceptance": accepted / "docker-acceptance.json",
        "docker_browser": browser_paths[1],
        "restart_acceptance": accepted / "restart-acceptance.json",
        "restart_browser": browser_paths[2],
        "package": package / "manifest.json",
        "package_replay": replay / "package-replay-oracle.json",
        "package_replay_browser": browser_paths[3],
    }
    evidence = {name: _evidence(path.resolve()) for name, path in evidence_paths.items()}
    evidence["source_baseline"] = {"file_count": source_files, "content_mismatches": 0}
    evidence["profile_snapshot"] = {
        "profile": snapshot_manifest.get("profile"),
        "file_count": len(snapshot_manifest.get("files") or []),
        "manifest": _evidence((snapshot / "profile-manifest.json").resolve()),
    }
    evidence["package_replay_runtime"] = runtime_state

    state = assemble_release_state(
        branch=branch,
        head=head,
        image_id=image_id,
        package_manifest_sha256=_hash((package / "manifest.json").resolve()),
        snapshot_manifest_sha256=_hash((snapshot / "profile-manifest.json").resolve()),
        oracle_sha256=oracle_hash,
        browser_sha256=next(iter(browser_hashes)),
        evidence=evidence,
    )
    if output.exists() or output.is_symlink():
        raise GalleryAppReleaseStateError("release state output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(f".{output.name}.{os.getpid()}.{uuid.uuid4().hex}.pending")
    pending.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(pending, output)
    return state


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--source-profile", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--full-state", type=Path, required=True)
    parser.add_argument("--build-log", type=Path, required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    state = finalize_release(
        root=args.root,
        package=args.package,
        snapshot=args.snapshot,
        source_profile=args.source_profile,
        library=args.library,
        runtime=args.runtime,
        full_state=args.full_state,
        build_log=args.build_log,
        container=args.container,
        image_id=args.image_id,
        output=args.output,
    )
    print(json.dumps({
        "status": state["status"],
        "head": state["head"],
        "completed_stages": len(state["completed_stages"]),
        "pending_stage": state["pending_stage"],
        "needs_human": state["needs_human"],
        "state_path": str(args.output.resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
