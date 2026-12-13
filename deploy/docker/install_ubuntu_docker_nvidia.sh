#!/usr/bin/env bash
# PURPOSE: Safely install Docker Engine + Compose v2 + NVIDIA Container Toolkit on Ubuntu 22.04/24.04.
# GUARANTEE: NEVER modifies existing conda environments, ~/.bashrc, ~/.condarc, or pre-existing auto-start services.
# Usage:
#   sudo bash deploy/docker/install_ubuntu_docker_nvidia.sh [--china-mirror] [--proxy http://192.168.1.100:7890]
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] 请使用 sudo 运行此脚本：sudo bash $0 $*" >&2
  exit 1
fi

CHINA_MIRROR=0
PROXY_URL=""
TARGET_USER="${SUDO_USER:-$(logname 2>/dev/null || echo "")}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --china-mirror) CHINA_MIRROR=1; shift ;;
    --proxy) PROXY_URL="${2:-}"; shift 2 ;;
    --user) TARGET_USER="${2:-}"; shift 2 ;;
    -h|--help)
      echo "用法: sudo bash $0 [--china-mirror] [--proxy http://host:port] [--user <username>]"
      exit 0
      ;;
    *) echo "[ERROR] 未知参数: $1" >&2; exit 2 ;;
  esac
done

NO_PROXY_LIST="localhost,127.0.0.1,10.0.0.0/8,192.168.0.0/16,172.16.0.0/12,.edu.cn,mirrors.tuna.tsinghua.edu.cn,mirrors.ustc.edu.cn,pypi.tuna.tsinghua.edu.cn"
if [[ -n "$PROXY_URL" ]]; then
  export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL" HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL"
  export no_proxy="$NO_PROXY_LIST" NO_PROXY="$NO_PROXY_LIST"
  echo "[install] 使用代理: ${PROXY_URL}（国内高校镜像直连）"
else
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true
fi

# shellcheck disable=SC1091
source /etc/os-release
[[ "${ID:-}" == "ubuntu" || "${ID:-}" == "debian" ]] || { echo "[ERROR] 仅支持 Ubuntu/Debian"; exit 1; }
ARCH="$(dpkg --print-architecture)"
CODENAME="${VERSION_CODENAME}"

APT_OPTS=(
  -o Acquire::http::Proxy::nvidia.github.io=DIRECT
  -o Acquire::https::Proxy::nvidia.github.io=DIRECT
)
if [[ "$CHINA_MIRROR" -eq 1 ]]; then
  APT_OPTS+=(
    -o Acquire::http::Proxy::mirrors.tuna.tsinghua.edu.cn=DIRECT
    -o Acquire::https::Proxy::mirrors.tuna.tsinghua.edu.cn=DIRECT
    -o Acquire::http::Proxy::mirrors.ustc.edu.cn=DIRECT
    -o Acquire::https::Proxy::mirrors.ustc.edu.cn=DIRECT
    -o Acquire::http::Proxy::mirrors.aliyun.com=DIRECT
    -o Acquire::https::Proxy::mirrors.aliyun.com=DIRECT
  )
fi

echo "[install] 1/4 安装基础工具与 GPG 密钥目录..."
export DEBIAN_FRONTEND=noninteractive
apt-get "${APT_OPTS[@]}" update -y
apt-get "${APT_OPTS[@]}" install -y ca-certificates curl gnupg lsb-release
install -m 0755 -d /etc/apt/keyrings

echo "[install] 2/4 配置 Docker CE 源并安装 Docker Engine + Compose v2..."
DOCKER_BASE="https://download.docker.com/linux/${ID}"
if [[ "$CHINA_MIRROR" -eq 1 ]]; then
  DOCKER_BASE="https://mirrors.tuna.tsinghua.edu.cn/docker-ce/linux/${ID}"
fi
CURL_MIRROR_OPTS=()
if [[ "$CHINA_MIRROR" -eq 1 ]]; then
  CURL_MIRROR_OPTS+=(--noproxy '*')
fi
curl "${CURL_MIRROR_OPTS[@]}" -fsSL "${DOCKER_BASE}/gpg" -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
cat > /etc/apt/sources.list.d/docker.list <<EOF
deb [arch=${ARCH} signed-by=/etc/apt/keyrings/docker.asc] ${DOCKER_BASE} ${CODENAME} stable
EOF

echo "[install] 3/4 配置 NVIDIA Container Toolkit 源..."
NVIDIA_KEY_URL="https://nvidia.github.io/libnvidia-container/gpgkey"
NVIDIA_LIST_URL="https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list"
if [[ "$CHINA_MIRROR" -eq 1 ]]; then
  NVIDIA_KEY_URL="https://mirrors.ustc.edu.cn/libnvidia-container/gpgkey"
  NVIDIA_LIST_URL="https://mirrors.ustc.edu.cn/libnvidia-container/stable/deb/nvidia-container-toolkit.list"
fi
curl "${CURL_MIRROR_OPTS[@]}" -fsSL "$NVIDIA_KEY_URL" | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
if [[ "$CHINA_MIRROR" -eq 1 ]]; then
  curl "${CURL_MIRROR_OPTS[@]}" -fsSL "$NVIDIA_LIST_URL" \
    | sed 's#https://nvidia.github.io/libnvidia-container#https://mirrors.ustc.edu.cn/libnvidia-container#g' \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
else
  curl "${CURL_MIRROR_OPTS[@]}" -fsSL "$NVIDIA_LIST_URL" \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
fi

apt-get "${APT_OPTS[@]}" update -y
apt-get "${APT_OPTS[@]}" install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin nvidia-container-toolkit

echo "[install] 4/4 配置 NVIDIA Docker Runtime（不动系统其他自启服务）..."
nvidia-ctk runtime configure --runtime=docker

if [[ -n "$PROXY_URL" ]]; then
  mkdir -p /etc/systemd/system/docker.service.d
  cat > /etc/systemd/system/docker.service.d/http-proxy.conf <<EOF
[Service]
Environment="HTTP_PROXY=${PROXY_URL}"
Environment="HTTPS_PROXY=${PROXY_URL}"
Environment="NO_PROXY=${NO_PROXY_LIST}"
EOF
fi

systemctl daemon-reload
systemctl enable docker
systemctl restart docker

if [[ -n "$TARGET_USER" && "$TARGET_USER" != "root" ]]; then
  usermod -aG docker "$TARGET_USER"
  echo "[install] 已将用户 ${TARGET_USER} 加入 docker 组（重登 SSH 或执行 newgrp docker 即可免 sudo 使用 docker）。"
fi

docker --version
docker compose version
nvidia-ctk --version
echo "[install] 完成！未改动任何 conda 环境或原有开机自启项目。"
