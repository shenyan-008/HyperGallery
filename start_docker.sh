#!/usr/bin/env bash
# PURPOSE: Zero-argument interactive Docker console & CLI wrapper for AISmart Gallery.
# Usage:
#   bash start_docker.sh                 -> Opens numbered Chinese interactive menu
#   bash start_docker.sh up / status ... -> Runs CLI action directly
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 ]]; then
  exec bash "${ROOT_DIR}/deploy/docker/deploy.sh" menu
else
  exec bash "${ROOT_DIR}/deploy/docker/deploy.sh" "$@"
fi
