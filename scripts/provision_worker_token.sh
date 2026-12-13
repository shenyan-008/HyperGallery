#!/usr/bin/env bash
# PURPOSE: Create one permission-restricted Worker token file without printing its value.
# WHEN: Provision a Linux Worker before its first authenticated start.
# MAINTAIN: Preserve an existing non-empty token and enforce mode 0600.
# DO NOT: Print, rotate, copy, or delete an existing token.
set -euo pipefail

target="${1:?token file path is required}"
umask 077
mkdir -p "$(dirname "${target}")"
if [[ ! -s "${target}" ]]; then
  openssl rand -hex 32 >"${target}"
fi
chmod 0600 "${target}"
echo "worker token file is ready"
