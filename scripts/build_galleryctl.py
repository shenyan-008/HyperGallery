# PURPOSE: Report the reproducible PyInstaller build contract for galleryctl.
# WHEN: Prepare an approved Windows GUI confirmation wrapper or Ubuntu CLI bundle.
# MAINTAIN: Keep planning offline unless --execute explicitly invokes PyInstaller.
# DO NOT: Install PyInstaller, download dependencies, or ignore its return code.
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re


IMAGE_PATTERN = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")


def _validated_release_config(path) -> dict:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"release configuration does not exist: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "version", "controller_image_id", "worker_image_id", "secret_ref",
        "model_refs", "root_default", "controller_url",
    }
    if frozenset(config) not in {frozenset(required), frozenset(required | {"model_version"})} or not isinstance(config["model_refs"], dict):
        raise ValueError("release configuration fields are invalid")
    for name in ("controller_image_id", "worker_image_id"):
        if not IMAGE_PATTERN.fullmatch(str(config[name])):
            raise ValueError(f"{name} must be an exact image digest")
    if "model_version" in config and not str(config["model_version"]).strip():
        raise ValueError("model_version is required")
    return {"path": str(path), "config": config}


def host_detection_plan(platform: str) -> dict:
    platform = platform.lower()
    if platform not in {"windows", "ubuntu"}:
        raise ValueError("platform must be windows or ubuntu")
    confirmations = (
        ("winget", "license", "admin", "reboot", "RunOnce")
        if platform == "windows" else ("sudo", "Docker", "NVIDIA toolkit")
    )
    return {
        "platform": platform,
        "probes": {
            "docker": {"display": "Docker availability", "execute": False},
            "resources": {"display": "CPU, memory, and disk facts", "execute": False},
            "gpu": {"display": "GPU facts", "execute": False},
        },
        "confirmations": [
            {"action": action, "requires_explicit_confirmation": True, "execute": False}
            for action in confirmations
        ],
        "external_actions": "not_executed",
    }


def summarize_host_facts(facts: dict) -> dict:
    facts = dict(facts)
    return {
        "docker": dict(facts.get("docker", {})),
        "resources": dict(facts.get("resources", {})),
        "gpus": list(facts.get("gpus", [])),
        "external_actions": "not_executed",
    }


def build_plan(platform: str, *, runner=None, execute=False, release_config=None) -> dict:
    platform = platform.lower()
    if platform not in {"windows", "ubuntu"}:
        raise ValueError("platform must be windows or ubuntu")
    root = Path(__file__).resolve().parents[1]
    spec = root / "galleryctl" / "galleryctl.spec"
    plan = {
        "platform": platform,
        "spec": str(spec),
        "command": ["pyinstaller", "--noconfirm", str(spec)],
        "windows_gui_confirmation": True,
        "windows_gui_entry": str(root / "galleryctl" / "windows_gui.py"),
        "windows_gui_contract": "Show a user confirmation surface before winget, service, or restart actions.",
        "ubuntu_cli_only": True,
        "ubuntu_cli_contract": "Print planned commands and require explicit confirmation before sudo or Docker actions.",
        "execute_external_actions": False,
        "host_detection": host_detection_plan(platform),
    }
    if execute:
        if runner is None:
            raise ValueError("an explicit PyInstaller runner is required")
        release = _validated_release_config(release_config)
        plan["release_config"] = release["path"]
        previous = os.environ.get("GALLERYCTL_RELEASE_CONFIG")
        os.environ["GALLERYCTL_RELEASE_CONFIG"] = release["path"]
        try:
            if runner.run(plan["command"]) != 0:
                raise RuntimeError("PyInstaller build failed")
        finally:
            if previous is None:
                os.environ.pop("GALLERYCTL_RELEASE_CONFIG", None)
            else:
                os.environ["GALLERYCTL_RELEASE_CONFIG"] = previous
        plan["executed"] = True
    else:
        plan["executed"] = False
    return plan


def main(argv=None, *, runner=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=("windows", "ubuntu"), required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--release-config")
    args = parser.parse_args(argv)
    if args.execute and runner is None:
        from galleryctl.installer import SubprocessRunner

        runner = SubprocessRunner()
    print(json.dumps(
        build_plan(
            args.platform, runner=runner, execute=args.execute,
            release_config=args.release_config,
        ), sort_keys=True
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
