#!/usr/bin/env bash
# PURPOSE: One-click builder & verifier for overwrite-ready Synology NAS offline package (dist/Gallery-App-NAS-<sha>/) on Linux/macOS.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
NAS_PHOTOS_PATH="${GALLERY_SOURCE_DIR:-/volume1/photo}"
PORT="${GALLERY_NAS_PORT:-37424}"
PUID_VAL="${PUID:-1026}"
PGID_VAL="${PGID:-100}"
SUP_GIDS="${SUPPLEMENTARY_GIDS:-101}"
CHINA_MIRROR=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --china-mirror) CHINA_MIRROR=1; shift ;;
    --photos) NAS_PHOTOS_PATH="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    *) echo "[nas-export] 未知参数: $1" >&2; exit 2 ;;
  esac
done

cd "$REPO_ROOT"
SHA="$(git rev-parse --short HEAD 2>/dev/null || echo release)"
IMG="aismart-gallery-nas:${SHA}"
DIST_ROOT="${REPO_ROOT}/dist"
BUNDLE_DIR="${DIST_ROOT}/Gallery-App-NAS-${SHA}"
TAR_PATH="${BUNDLE_DIR}/gallery-app-amd64.tar"

echo "[nas-export] 1/4 构建精简零 PyTorch Linux/AMD64 镜像 (${IMG}) ..."
BUILD_ARGS=(build --platform linux/amd64 -f docker/nas-app.Dockerfile --build-arg "GALLERY_APP_REVISION=${SHA}")
if [[ "$CHINA_MIRROR" -eq 1 ]]; then
  BUILD_ARGS+=(--build-arg "PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple")
fi
BUILD_ARGS+=(-t "$IMG" .)
docker "${BUILD_ARGS[@]}"

echo "[nas-export] 2/4 校验镜像纯净度 ..."
docker run --rm --platform linux/amd64 --entrypoint python "$IMG" -c "import importlib.util as u; bad=[m for m in ('torch','torchvision','onnxruntime','cv2','insightface','open_clip','timm','transformers') if u.find_spec(m)]; assert not bad, bad"

echo "[nas-export] 3/4 写入无 BOM 配置并导出 ${TAR_PATH} ..."
mkdir -p "${BUNDLE_DIR}/data"

cat > "${BUNDLE_DIR}/docker-compose.yml" <<EOF
# AISmart Gallery 群晖 NAS 离线部署 Compose（仅加载已导入的本地镜像，不含 build）
services:
  gallery-nas:
    image: \${GALLERY_NAS_IMAGE:-${IMG}}
    pull_policy: missing
    container_name: aismart-gallery-nas
    user: "0:0"
    restart: unless-stopped
    environment:
      TZ: \${TZ:-Asia/Shanghai}
      PUID: "\${PUID:-${PUID_VAL}}"
      PGID: "\${PGID:-${PGID_VAL}}"
      SUPPLEMENTARY_GIDS: "\${SUPPLEMENTARY_GIDS:-${SUP_GIDS}}"
      AISMART_APP_CPU_ONLY: "1"
      AISMART_DEFAULT_PROFILE: \${GALLERY_DATABASE_PROFILE:-nas}
      AISMART_LIBRARY_1_PROFILE: \${GALLERY_DATABASE_PROFILE:-nas}
      AISMART_LIBRARY_1_DATABASE_PROFILE: \${GALLERY_DATABASE_PROFILE:-nas}
      AISMART_LIBRARY_1_NAME: \${GALLERY_LIBRARY_NAME:-Synology Photos}
      AISMART_LIBRARY_1_SOURCE_DIR: /library
      AISMART_LIBRARY_1_DATABASE_DIR: /data
      AISMART_LIBRARY_1_PORT: "37424"
      AISMART_REMOTE_COMPUTE_MODE: \${GALLERY_REMOTE_COMPUTE_MODE:-remote_only}
      AISMART_ALLOW_LAN_HTTP_WORKERS: \${GALLERY_ALLOW_LAN_HTTP_WORKERS:-1}
      AISMART_LOCAL_SCENE_BACKEND: \${AISMART_LOCAL_SCENE_BACKEND:-onnx}
      ITOI_MODEL: \${ITOI_MODEL:-clip}
      CLIP_MODEL_NAME: \${CLIP_MODEL_NAME:-ViT-H-14}
      CLIP_PRETRAINED: \${CLIP_PRETRAINED:-laion2b_s32b_b79k}
    ports:
      - "\${GALLERY_NAS_PORT:-${PORT}}:37424"
    volumes:
      - \${GALLERY_SOURCE_DIR:-${NAS_PHOTOS_PATH}}:/library:ro
      - \${GALLERY_DATA_DIR:-./data}:/data:rw
    tmpfs:
      - /run/gallery-secrets:uid=0,gid=0,mode=0700
      - /app/logs:uid=\${PUID:-${PUID_VAL}},gid=\${PGID:-${PGID_VAL}},mode=0700
    security_opt:
      - no-new-privileges:true
EOF

cat > "${BUNDLE_DIR}/.env" <<EOF
GALLERY_NAS_IMAGE=${IMG}
GALLERY_NAS_PORT=${PORT}
GALLERY_LIBRARY_NAME=Synology Photos
GALLERY_DATABASE_PROFILE=nas
GALLERY_SOURCE_DIR=${NAS_PHOTOS_PATH}
GALLERY_DATA_DIR=./data
GALLERY_REMOTE_COMPUTE_MODE=remote_only
GALLERY_ALLOW_LAN_HTTP_WORKERS=1
PUID=${PUID_VAL}
PGID=${PGID_VAL}
SUPPLEMENTARY_GIDS=${SUP_GIDS}
TZ=Asia/Shanghai
EOF

cat > "${BUNDLE_DIR}/README-NAS.txt" <<EOF
AISmart Gallery 群晖 NAS 傻瓜覆盖离线包 (${IMG})
================================================================

3 步无脑安装 / 升级指南：
1. 打开群晖【Container Manager】→【映像】→【新增】→【从文件添加】，上传并导入 gallery-app-amd64.tar。
2. 首次安装：把整个文件夹上传到群晖；升级旧版：保留原目录 data 不动，把本目录除 data 外的文件拖进去覆盖。
3. 打开【Container Manager】→【项目】→ 右上角【操作】→ 点【构建】，访问 http://<群晖IP>:${PORT}/ 即可。
EOF

rm -f "$TAR_PATH"
docker save -o "$TAR_PATH" "$IMG"
HASH="$(sha256sum "$TAR_PATH" | awk '{print $1}')"
printf '%s  gallery-app-amd64.tar\n' "$HASH" > "${BUNDLE_DIR}/SHA256SUMS.txt"

echo "[nas-export] 4/4 验证 docker load 回环并清理旧包 ..."
docker rmi -f "$IMG" >/dev/null
docker load -i "$TAR_PATH" >/dev/null

for d in "${DIST_ROOT}"/Gallery-App-NAS-*; do
  [[ -d "$d" && "$d" != "$BUNDLE_DIR" ]] && rm -rf "$d"
done

echo "=================================================================="
echo "  群晖 NAS 离线包生成完毕: ${BUNDLE_DIR}"
echo "  SHA-256: ${HASH}"
echo "=================================================================="
