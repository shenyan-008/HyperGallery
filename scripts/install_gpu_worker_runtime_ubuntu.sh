#!/usr/bin/env bash
# PURPOSE: Install the official Docker Engine and NVIDIA Container Toolkit for a Gallery GPU worker.
# WHEN: Run once as root on a supported Ubuntu GPU node before starting compose.worker.yaml.
# MAINTAIN: Follow current official Docker and NVIDIA apt repository layouts.
# DO NOT: Remove conflicting packages, alter GPU drivers, or start Gallery jobs.
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "run as root: sudo bash scripts/install_gpu_worker_runtime_ubuntu.sh" >&2
  exit 2
fi

. /etc/os-release
if [[ "${ID:-}" != "ubuntu" ]]; then
  echo "unsupported host: this installer requires Ubuntu" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA driver is required before installing the container runtime" >&2
  exit 2
fi

conflicts=()
for package in docker.io docker-compose docker-compose-v2 docker-doc podman-docker containerd runc; do
  if dpkg-query -W -f='${db:Status-Abbrev}' "${package}" 2>/dev/null | grep -q '^ii'; then
    conflicts+=("${package}")
  fi
done
if ((${#conflicts[@]})); then
  echo "refusing to remove conflicting packages: ${conflicts[*]}" >&2
  exit 3
fi

install -m 0755 -d /etc/apt/keyrings
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg

curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  | gpg --dearmor --yes -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg
printf 'deb [arch=%s signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu %s stable\n' \
  "$(dpkg --print-architecture)" "${VERSION_CODENAME}" \
  > /etc/apt/sources.list.d/docker.list

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
toolkit_version="${NVIDIA_CONTAINER_TOOLKIT_VERSION:-1.19.1-1}"
apt-get install -y \
  "nvidia-container-toolkit=${toolkit_version}" \
  "nvidia-container-toolkit-base=${toolkit_version}" \
  "libnvidia-container-tools=${toolkit_version}" \
  "libnvidia-container1=${toolkit_version}"
nvidia-ctk runtime configure --runtime=docker
systemctl enable --now docker
systemctl restart docker

docker version
docker info --format '{{json .Runtimes}}'
docker run --rm --gpus all nvidia/cuda:12.0.1-base-ubuntu22.04 nvidia-smi
