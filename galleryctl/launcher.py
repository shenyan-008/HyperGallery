# PURPOSE: Start galleryctl with a package-aware import for PyInstaller.
# WHEN: Run the bundled galleryctl executable.
# MAINTAIN: Delegate directly to the CLI entry point.
# DO NOT: Add host actions, secret handling, or alternate command behavior.
from galleryctl.__main__ import main, run_cli


if __name__ == "__main__":
    raise SystemExit(run_cli())
