# PURPOSE: Define separate PyInstaller console, Windows GUI, and Linux CLI executables.
# WHEN: Build galleryctl only through an explicit injected PyInstaller runner.
# MAINTAIN: Keep each entrypoint package-aware and free of host-install side effects.
# DO NOT: Download, install, register services, elevate, or restart during specification evaluation.
from pathlib import Path
import os

ROOT = Path(SPECPATH)
RELEASE_CONFIG = Path(os.environ["GALLERYCTL_RELEASE_CONFIG"]).resolve()


def build_executable(entrypoint, name, console, datas=None):
    analysis = Analysis(
        [str(ROOT / entrypoint)], pathex=[str(ROOT.parent)], binaries=[], datas=list(datas or []),
        hiddenimports=[
            "galleryctl.installer",
            "galleryctl.worker_enrollment",
            "services.compute_pairing",
            "services.worker_registry",
            "services.profile_snapshot",
            "cryptography.x509",
        ], hookspath=[], hooksconfig={}, runtime_hooks=[],
        excludes=[], noarchive=False,
    )
    return EXE(
        PYZ(analysis.pure), analysis.scripts, analysis.binaries, analysis.zipfiles, analysis.datas, [],
        name=name, console=console,
    )


console = build_executable("launcher.py", "galleryctl", console=True)
windows_gui = build_executable(
    "windows_gui.py", "galleryctl-gui", console=False,
    datas=[(str(RELEASE_CONFIG), ".")],
)
linux_cli = build_executable("linux_launcher.py", "galleryctl-linux", console=True)
