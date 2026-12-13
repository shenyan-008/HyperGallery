#!/usr/bin/env bash
# PURPOSE: One-command Linux launcher for AISmart Gallery Universal Compute Worker (CPU + multi-GPU, e.g. 5x/10x T10).
# WHEN: Run directly on a Linux GPU/CPU server serving a Synology NAS or Gallery Controller over LAN/TLS.
# MAINTAIN: Preserve PCI-bus CUDA ordering, expose conda FFmpeg + pip NVIDIA libs, keep secrets out of logs.
# DO NOT: Modify system Python environments or store plaintext keys in shell history.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="${REPO_ROOT}"

if [[ -n "${AISMART_WORKER_PYTHON:-}" && -x "${AISMART_WORKER_PYTHON}" ]]; then
    PYTHON_BIN="${AISMART_WORKER_PYTHON}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
elif [[ -x "${HOME}/miniconda3/envs/gallery-worker/bin/python" ]]; then
    PYTHON_BIN="${HOME}/miniconda3/envs/gallery-worker/bin/python"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
else
    echo "[worker-launcher] ERROR: No python3/python interpreter found. Set AISMART_WORKER_PYTHON or activate your conda/venv." >&2
    exit 1
fi

ENV_BIN="$(dirname -- "${PYTHON_BIN}")"
export PATH="${ENV_BIN}:${PATH}"

# Expose pip-installed NVIDIA CUDA/cuDNN shared libraries (nvidia/*/lib) for onnxruntime-gpu on Linux
NV_LIBS="$("${PYTHON_BIN}" -c "import glob, os, site; dirs=[d for sp in site.getsitepackages() for d in glob.glob(os.path.join(sp, 'nvidia', '*', 'lib')) if os.path.isdir(d)]; print(':'.join(dirs))" 2>/dev/null || true)"
if [[ -n "${NV_LIBS}" ]]; then
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

exec "${PYTHON_BIN}" -s -B -X utf8 "${REPO_ROOT}/scripts/local_worker_launcher.py" --_in-runtime "$@"
