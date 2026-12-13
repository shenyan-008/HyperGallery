#!/bin/sh
# PURPOSE: Build the real Linux AMD64 galleryctl binary with stable shell argument boundaries.
# WHEN: Run inside an approved Linux Python container with /src read-only and /build writable.
# MAINTAIN: Pin PyInstaller and keep all generated output under the supplied build directory.
# DO NOT: Build an image, delete prior output, install host packages, or embed release credentials.
set -eu

source_root="${1:-/src}"
build_root="${2:-/build}"

if ! command -v objdump >/dev/null 2>&1; then
    apt-get update
    apt-get install -y --no-install-recommends binutils
fi
python -m pip install --no-cache-dir pyinstaller==6.19.0
python -m PyInstaller \
    --noconfirm \
    --onefile \
    --name galleryctl \
    --paths "$source_root" \
    --hidden-import galleryctl.installer \
    --hidden-import services.compute_pairing \
    --hidden-import services.worker_registry \
    --hidden-import services.profile_snapshot \
    --hidden-import cryptography.x509 \
    --distpath "$build_root/dist" \
    --workpath "$build_root/work" \
    --specpath "$build_root/spec" \
    "$source_root/galleryctl/linux_launcher.py"
