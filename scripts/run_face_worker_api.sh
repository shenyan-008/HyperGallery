#!/usr/bin/env bash
# PURPOSE: Run the authenticated Gallery worker API in the active Linux Python environment.
# WHEN: Validate or operate a worker without Docker after dependencies are installed.
# MAINTAIN: Keep one API process and one fixed worker implementation path.
# DO NOT: Generate credentials, accept a missing token, or daemonize itself.
set -euo pipefail

if [[ -z "${AISMART_WORKER_TOKEN:-}" && -z "${AISMART_WORKER_TOKEN_FILE:-}" ]]; then
  echo "AISMART_WORKER_TOKEN or AISMART_WORKER_TOKEN_FILE is required" >&2
  exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AISMART_WORKER_DATA_DIR="${AISMART_WORKER_DATA_DIR:-${root}/jobs}"
export AISMART_WORKER_ID="${AISMART_WORKER_ID:-gallery-worker}"
export AISMART_WORKER_MAX_CONCURRENT="${AISMART_WORKER_MAX_CONCURRENT:-1}"
if [[ -n "${AISMART_CUDNN_LIBRARY_DIR:-}" ]]; then
  export LD_LIBRARY_PATH="${AISMART_CUDNN_LIBRARY_DIR}:${LD_LIBRARY_PATH:-}"
fi
mkdir -p "${AISMART_WORKER_DATA_DIR}"
cd "${root}"
exec python -m uvicorn worker_app:app \
  --host "${AISMART_WORKER_HOST:-0.0.0.0}" \
  --port "${AISMART_WORKER_PORT:-8787}" \
  --workers 1
