#!/usr/bin/env bash
# PURPOSE: Install prerequisites when needed and deploy one GPU-only Gallery Worker on Ubuntu.
# WHEN: Run as root on a remote NVIDIA node for beginner-friendly one-command deployment.
# MAINTAIN: Detect every GPU ID automatically and require a real Docker GPU probe.
# DO NOT: Fall back to CPU, overwrite an existing token, print secrets, or start Gallery jobs.
set -euo pipefail

proxy=""
token_path=""
certificate_path=""
key_path=""
ca_path=""
release=""
model_version=""
model_dir=""
worker_image_id=""
require_arg_value() {
  if (($# < 2)); then
    echo "missing value for $1" >&2
    exit 2
  fi
}

while (($#)); do
  case "$1" in
    --proxy)
      require_arg_value "$@"
      proxy="$2"
      shift 2
      ;;
    --token-file)
      require_arg_value "$@"
      token_path="$2"
      shift 2
      ;;
    --model-dir)
      require_arg_value "$@"
      model_dir="$2"
      shift 2
      ;;
    --certificate-file)
      require_arg_value "$@"
      certificate_path="$2"
      shift 2
      ;;
    --key-file)
      require_arg_value "$@"
      key_path="$2"
      shift 2
      ;;
    --ca-file)
      require_arg_value "$@"
      ca_path="$2"
      shift 2
      ;;
    --release)
      require_arg_value "$@"
      release="$2"
      shift 2
      ;;
    --model-version)
      require_arg_value "$@"
      model_version="$2"
      shift 2
      ;;
    --worker-image-id)
      require_arg_value "$@"
      worker_image_id="$2"
      shift 2
      ;;
    *)
      echo "unsupported argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "${EUID}" -ne 0 ]]; then
  echo "run as root: sudo bash scripts/deploy_gpu_worker_ubuntu.sh [--proxy http://host:port]" >&2
  exit 2
fi
if [[ -n "${token_path}" && "${token_path}" != /* ]]; then
  echo "--token-file must be an absolute path" >&2
  exit 2
fi
if [[ -n "${model_dir}" && "${model_dir}" != /* ]]; then
  echo "--model-dir must be an absolute path" >&2
  exit 2
fi
for credential_path in "${certificate_path}" "${key_path}" "${ca_path}"; do
  if [[ -z "${credential_path}" || "${credential_path}" != /* || ! -f "${credential_path}" ]]; then
    echo "GPU-only Worker refused: paired TLS credential files are required" >&2
    exit 6
  fi
done
if [[ -z "${token_path}" || ! -f "${token_path}" || -z "${release}" || -z "${model_version}" ]]; then
  echo "GPU-only Worker refused: paired token, release, and model version are required" >&2
  exit 6
fi
if [[ ! "${worker_image_id}" =~ ^[^[:space:]@]+@sha256:[0-9a-f]{64}$ ]]; then
  echo "--worker-image-id must be an exact image digest" >&2
  exit 2
fi
if [[ -n "${proxy}" && ! "${proxy}" =~ ^https?://[A-Za-z0-9._:-]+/?$ ]]; then
  echo "invalid proxy URL" >&2
  exit 2
fi
if [[ -n "${proxy}" ]]; then
  export HTTP_PROXY="${proxy}" HTTPS_PROXY="${proxy}"
  export http_proxy="${proxy}" https_proxy="${proxy}"
fi
if [[ ! "${worker_image_id}" =~ @sha256:[0-9a-f]{64}$ ]]; then
  echo "GPU-only Worker refused: set --worker-image-id (GALLERY_GPU_WORKER_IMAGE) to an approved pinned image digest" >&2
  exit 2
fi

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repository_root}"

if [[ -z "${model_dir}" ]]; then
  echo "GPU-only Worker refused: pass --model-dir with an authorized universal model root" >&2
  exit 6
fi
if ! python3 scripts/verify_universal_model_layout.py --model-root "${model_dir}"; then
  echo "GPU-only Worker refused: authorized universal model root is incomplete" >&2
  exit 6
fi

if [[ -n "${proxy}" ]]; then
  proxy_dropin=/etc/systemd/system/docker.service.d/gallery-proxy.conf
  expected_proxy="Environment=\"HTTP_PROXY=${proxy}\" \"HTTPS_PROXY=${proxy}\""
  if [[ -e "${proxy_dropin}" ]] && ! grep -Fqx "${expected_proxy}" "${proxy_dropin}"; then
    echo "refusing to overwrite existing Docker proxy file: ${proxy_dropin}" >&2
    exit 4
  fi
  if [[ ! -e "${proxy_dropin}" ]]; then
    install -d -m 0755 "$(dirname "${proxy_dropin}")"
    printf '[Service]\n%s\n' "${expected_proxy}" >"${proxy_dropin}"
  fi
  systemctl daemon-reload
  if systemctl is-active --quiet docker; then
    systemctl restart docker
  fi
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU-only Worker refused: NVIDIA driver and nvidia-smi are required" >&2
  exit 3
fi
mapfile -t gpu_ids < <(nvidia-smi --query-gpu=index --format=csv,noheader,nounits | tr -d ' ')
if ((${#gpu_ids[@]} == 0)); then
  echo "GPU-only Worker refused: no NVIDIA GPU was detected" >&2
  exit 3
fi
for gpu_id in "${gpu_ids[@]}"; do
  if [[ ! "${gpu_id}" =~ ^[0-9]+$ ]]; then
    echo "GPU-only Worker refused: invalid GPU inventory" >&2
    exit 3
  fi
done

docker_ready=0
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  docker_ready=1
fi
gpu_runtime_ready=0
if ((docker_ready)) && docker run --rm --gpus all nvidia/cuda:12.0.1-base-ubuntu22.04 nvidia-smi -L >/dev/null 2>&1; then
  gpu_runtime_ready=1
fi

if ((!docker_ready || !gpu_runtime_ready)); then
  bash scripts/install_gpu_worker_runtime_ubuntu.sh
fi

if ! docker info >/dev/null 2>&1; then
  echo "GPU-only Worker refused: Docker Engine is unavailable" >&2
  exit 5
fi
if ! docker run --rm --gpus all nvidia/cuda:12.0.1-base-ubuntu22.04 nvidia-smi -L >/dev/null; then
  echo "GPU-only Worker refused: Docker NVIDIA runtime probe failed" >&2
  exit 5
fi

if [[ ! -s "${token_path}" ]]; then
  echo "refusing to overwrite an existing empty Worker token file" >&2
  exit 6
fi
# The legacy provision_worker_token.sh path is intentionally disabled: pairing supplies this token.
for gpu_id in "${gpu_ids[@]}"; do
  project_name="gallery-worker-${gpu_id}"
  port=$((8787 + gpu_id))
  python3 scripts/run_gpu_worker_compose.py \
    --token-path "${token_path}" \
    --certificate-path "${certificate_path}" \
    --key-path "${key_path}" \
    --ca-path "${ca_path}" \
    --release "${release}" \
    --model-version "${model_version}" \
    --model-dir "${model_dir}" \
    --compose-file "${repository_root}/compose.worker.yaml" \
    --worker-image-id "${worker_image_id}" \
    --project-name "${project_name}" \
    --gpu-id "${gpu_id}" \
    --port "${port}"
done

echo "Gallery GPU-only Worker is ready on every detected NVIDIA GPU"
