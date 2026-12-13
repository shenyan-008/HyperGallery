# PURPOSE: Start galleryctl as a Linux console executable.
# WHEN: Run the Linux PyInstaller bundle.
# MAINTAIN: Delegate directly to the common CLI entry point.
# DO NOT: Add elevation, Docker, package-install, or restart behavior.
from galleryctl.__main__ import main, run_cli


if __name__ == "__main__":
    raise SystemExit(run_cli())
