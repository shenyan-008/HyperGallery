# PURPOSE: Parse every supplied release shell script with a real Bash without invoking the script.
# WHEN: The product validation runner executes the consolidated static gate.
# MAINTAIN: Prefer Git Bash on Windows and the system Bash on POSIX hosts.
# DO NOT: Execute script bodies, install WSL, modify files, or hide parser failures.
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess


WINDOWS_GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")


def find_bash() -> str:
    if os.name == "nt" and WINDOWS_GIT_BASH.is_file():
        return str(WINDOWS_GIT_BASH)
    candidate = shutil.which("bash")
    if not candidate:
        raise RuntimeError("Bash is required for shell syntax validation")
    if os.name == "nt" and Path(candidate).resolve().parent == Path(os.environ["WINDIR"]) / "System32":
        raise RuntimeError("WSL bash is not an accepted shell syntax validator on Windows")
    return candidate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("scripts", nargs="+")
    args = parser.parse_args(argv)
    scripts = [str(Path(value).resolve()) for value in args.scripts]
    missing = [value for value in scripts if not Path(value).is_file()]
    if missing:
        raise FileNotFoundError("shell script is unavailable: " + missing[0])
    return subprocess.run([find_bash(), "-n", *scripts], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
