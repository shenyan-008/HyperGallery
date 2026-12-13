# PURPOSE: Run one Gallery command with explicit process-local named profile paths.
# WHEN: Test or production processing must not inherit stale profile paths from .env.
# MAINTAIN: Set only profile selection variables and preserve child argument boundaries.
# DO NOT: Modify .env, print paths or credentials, or write profile data directly.
from __future__ import annotations

import argparse
import os
import subprocess
import sys


def build_environment(profile, source_dir, database_dir, base=None):
    profile = str(profile).strip()
    suffix = "".join(ch if ch.isalnum() else "_" for ch in profile).upper()
    if not profile or not suffix:
        raise ValueError("profile name is required")
    env = dict(os.environ if base is None else base)
    env.update({
        "AISMART_LIBRARY_FORCE_NAMED_PROFILES": "1",
        "AISMART_LIBRARY_PROFILES": profile,
        "AISMART_DEFAULT_PROFILE": profile,
        f"AISMART_LIBRARY_{suffix}_SOURCE_DIR": os.path.abspath(source_dir),
        f"AISMART_LIBRARY_{suffix}_DATABASE_DIR": os.path.abspath(database_dir),
    })
    return env


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--database-dir", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a child command is required after --")
    env = build_environment(
        args.profile, args.source_dir, args.database_dir
    )
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
