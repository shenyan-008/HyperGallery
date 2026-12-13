# PURPOSE: Provide the offline galleryctl command line interface.
# WHEN: Invoke python -m galleryctl or the bundled executable.
# MAINTAIN: Dispatch public commands to run_* state-machine functions and emit JSON.
# DO NOT: Put secret values in command arrays or bypass confirmation state.
from __future__ import annotations

import argparse
import json
import os
import sys

from .installer import (
    SubprocessRunner,
    resume_controller_install,
    resume_worker_install,
    run_controller_install,
    run_rollback,
    run_status,
    run_upgrade,
    run_worker_install_from_gallerypair,
    run_worker_install_from_pair,
)
from services.profile_snapshot import create_profile_snapshot, verify_profile_snapshot


def _profile_summary(result, action):
    return {
        "action": action,
        "database_count": len(result.get("sqlite") or []),
        "database_summary": result.get("database_summary") or {},
        "file_count": len(result.get("files") or []),
        "profile": result.get("profile"),
        "status": "passed",
    }


def _host_flags(parser):
    parser.add_argument("--platform", choices=("windows", "ubuntu"), default=("windows" if os.name == "nt" else "ubuntu"))
    parser.add_argument("--confirmed", action="store_true")
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--admin-approved", action="store_true")
    parser.add_argument("--sudo-approved", action="store_true")
    parser.add_argument("--resume", action="store_true")


def _parser():
    parser = argparse.ArgumentParser(prog="galleryctl")
    commands = parser.add_subparsers(dest="command", required=True)
    controller = commands.add_parser("controller")
    controller_commands = controller.add_subparsers(dest="controller_command", required=True)
    controller_install = controller_commands.add_parser("install")
    controller_install.add_argument("--root", required=True)
    controller_install.add_argument("--version")
    controller_install.add_argument("--image-id")
    controller_install.add_argument("--secret-ref")
    controller_install.add_argument("--controller-url")
    controller_install.add_argument("--worker-image-id")
    controller_install.add_argument("--model-version")
    controller_install.add_argument("--library")
    controller_install.add_argument("--data")
    _host_flags(controller_install)
    worker = commands.add_parser("worker")
    worker_commands = worker.add_subparsers(dest="worker_command", required=True)
    worker_install = worker_commands.add_parser("install-from-pair")
    worker_install.add_argument("--root", required=True)
    worker_install.add_argument("--pair")
    worker_install.add_argument("--worker-image-id")
    worker_install.add_argument("--endpoint-host")
    worker_install.add_argument("--gpu", type=int, action="append")
    _host_flags(worker_install)
    profile_parser = commands.add_parser("profile")
    profile_commands = profile_parser.add_subparsers(dest="profile_command", required=True)
    profile_snapshot = profile_commands.add_parser("snapshot")
    profile_snapshot.add_argument("--source", required=True)
    profile_snapshot.add_argument("--library", required=True)
    profile_snapshot.add_argument("--output", required=True)
    profile_snapshot.add_argument("--profile", required=True)
    profile_snapshot.add_argument("--expected-files", type=int)
    profile_snapshot.add_argument("--expected-images", type=int)
    profile_verify = profile_commands.add_parser("verify")
    profile_verify.add_argument("--bundle", required=True)
    profile_verify.add_argument("--library")
    upgrade_parser = commands.add_parser("upgrade")
    upgrade_parser.add_argument("--root", required=True)
    upgrade_parser.add_argument("--version", required=True)
    upgrade_parser.add_argument("--image-id", required=True)
    upgrade_parser.add_argument("--database")
    upgrade_parser.add_argument("--confirmed", action="store_true")
    rollback_parser = commands.add_parser("rollback")
    rollback_parser.add_argument("--root", required=True)
    rollback_parser.add_argument("--to-version", required=True)
    rollback_parser.add_argument("--confirmed", action="store_true")
    status_parser = commands.add_parser("status")
    status_parser.add_argument("--root", required=True)
    return parser


def _require(args, names):
    missing = [name for name in names if not getattr(args, name)]
    if missing:
        raise ValueError("missing required options: " + ",".join(missing))


def main(argv=None, *, runner=None):
    args = _parser().parse_args(argv)
    runner = runner or SubprocessRunner()
    if args.command == "profile":
        if args.profile_command == "snapshot":
            result = create_profile_snapshot(
                args.source,
                args.library,
                args.output,
                args.profile,
                expected_files=args.expected_files,
                expected_images=args.expected_images,
            )
        else:
            result = verify_profile_snapshot(args.bundle, args.library)
        result = _profile_summary(result, args.profile_command)
    elif args.command == "controller":
        if args.resume:
            result = resume_controller_install(args.root, runner=runner)
        else:
            _require(args, (
                "version", "image_id", "secret_ref", "controller_url",
                "library", "data",
            ))
            result = run_controller_install(
                args.root,
                version=args.version,
                image_id=args.image_id,
                secret_ref=args.secret_ref,
                library_dir=args.library,
                data_dir=args.data,
                runner=runner,
                confirmed=args.confirmed,
                platform=args.platform,
                accept_license=args.accept_license,
                admin_approved=args.admin_approved,
                sudo_approved=args.sudo_approved,
                controller_url=args.controller_url,
                worker_image_id=args.worker_image_id or args.image_id,
                model_version=args.model_version or "legacy",
            )
    elif args.command == "worker":
        if args.resume:
            result = resume_worker_install(args.root, runner=runner)
            print(json.dumps(result, sort_keys=True))
            return 0
        _require(args, ("pair", "worker_image_id", "gpu"))
        if not args.endpoint_host:
            raise ValueError("endpoint host is required")
        result = run_worker_install_from_gallerypair(
            args.root,
            args.pair,
            worker_image_id=args.worker_image_id,
            gpu_ids=args.gpu,
            endpoint_host=args.endpoint_host,
            runner=runner,
            confirmed=args.confirmed,
            platform=args.platform,
            accept_license=args.accept_license,
            admin_approved=args.admin_approved,
            sudo_approved=args.sudo_approved,
        )
    elif args.command == "upgrade":
        result = run_upgrade(
            args.root,
            version=args.version,
            image_id=args.image_id,
            database=args.database,
            runner=runner,
            confirmed=args.confirmed,
        )
    elif args.command == "rollback":
        result = run_rollback(
            args.root,
            to_version=args.to_version,
            runner=runner,
            confirmed=args.confirmed,
        )
    else:
        result = run_status(args.root, runner=runner)
    print(json.dumps(result, sort_keys=True))
    return 0


def run_cli(argv=None, *, runner=None) -> int:
    try:
        return main(argv, runner=runner)
    except SystemExit:
        raise
    except Exception as exc:
        print(
            json.dumps(
                {"error": str(exc), "error_type": type(exc).__name__},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
