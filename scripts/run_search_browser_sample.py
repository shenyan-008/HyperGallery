# PURPOSE: Run a browser command with one current test search sample supplied through hidden environment values.
# WHEN: Real UI image-search acceptance needs a committed self-match without printing source metadata.
# MAINTAIN: Select only a current search signature and preserve child argument boundaries.
# DO NOT: Print source paths, inspect media, mutate profile data, or use a non-test profile.
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


TEST_PROFILES = frozenset({"test", "rtx3050"})


def _validate_test_profile(requested_profile, current_profile):
    if requested_profile not in TEST_PROFILES:
        raise ValueError("browser image-search acceptance is restricted to test profiles")
    if requested_profile != current_profile:
        raise ValueError("requested browser profile does not match the active profile")


def _run_playwright_cli_search(npx, source_path, file_id, runner=subprocess.run):
    base = [npx, "--yes", "--package", "@playwright/cli", "playwright-cli"]

    def run_stage(name, arguments):
        completed = runner(
            base + list(arguments), capture_output=True, text=True, timeout=180,
            check=False,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        if completed.returncode or "### Error" in output:
            raise RuntimeError(f"Playwright image-search {name} failed")
        return output

    run_stage("prepare", [
        "run-code", "--filename", "scripts/playwright_image_search_prepare.js",
    ])
    run_stage("expectation", [
        "run-code",
        "(page) => page.evaluate((id) => { window.__SEARCH_EXPECTED_ID = id; }, "
        f"{int(file_id)})",
    ])
    run_stage("chooser", ["click", "#image-search-file"])
    run_stage("upload", ["upload", str(Path(source_path).resolve())])
    output = run_stage("verification", [
        "run-code", "--filename", "scripts/playwright_image_search_verify.js",
    ])
    match = re.search(r"### Result\s*\r?\n(\{[^\r\n]+\})", output)
    if not match:
        raise RuntimeError("Playwright image-search verification returned no numeric result")
    return json.loads(match.group(1))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="test")
    parser.add_argument("--playwright-cli-search", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command and not args.playwright_cli_search:
        parser.error("a child command is required after --")

    import config
    _validate_test_profile(args.profile, config.CURRENT_PROFILE)

    from models.database import File, get_session
    from services import signature_store, signatures
    from services.security import source_relative_path

    signature = signatures.current_signatures()["search"]
    current_ids = sorted(signature_store.current_file_ids("search", signature))
    if not current_ids:
        raise RuntimeError("no current test search signature exists")
    file_id = current_ids[0]
    session = get_session()
    try:
        relative_path = session.query(File.relative_path).filter(File.id == file_id).scalar()
    finally:
        session.close()
    source_path = source_relative_path(relative_path) if relative_path else ""
    if not source_path or not os.path.isfile(source_path):
        raise RuntimeError("selected test search source is unavailable")

    if args.playwright_cli_search:
        npx = shutil.which("npx.cmd") or shutil.which("npx")
        if not npx:
            raise RuntimeError("npx is unavailable for browser image-search acceptance")
        print(json.dumps(
            _run_playwright_cli_search(npx, source_path, file_id), sort_keys=True
        ))
        return 0

    env = dict(os.environ)
    env["AISMART_BROWSER_QUERY_PATH"] = source_path
    env["AISMART_BROWSER_QUERY_FILE_ID"] = str(file_id)
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
