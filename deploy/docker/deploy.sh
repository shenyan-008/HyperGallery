#!/usr/bin/env bash
# PURPOSE: Zero-thought interactive wizard & CLI deployer for AISmart Gallery Docker (Linux / macOS / Synology SSH).
# Supports 3 modes:
#   --mode all-in-one  : Controller + Multi-GPU Worker together with automatic pairing
#   --mode worker      : Universal Multi-GPU (1-10 GPUs) + CPU Media Worker (11/11 workloads, NVENC)
#   --mode nas         : Ultra-lightweight CPU-only Web/NAS Controller (zero PyTorch, /library:ro)
#
# Subcommands: menu | up | status | token | models | pull-models | logs | restart | down | toggle-autostart | export-nas | check-env
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/compose.unified.yaml"
ENV_FILE="${SCRIPT_DIR}/.env"
ENV_TEMPLATE="${SCRIPT_DIR}/.env.example"

ACTION="up"
MODE=""
CHINA_MIRROR=0
AUTO_MIRROR=1
PROXY_URL=""
GPUS_ARG=""
WORKER_ID_ARG=""
NAS_PORT_ARG=""
WORKER_PORT_ARG=""
SOURCE_DIR_ARG=""
DATA_DIR_ARG=""
MODELS_ROOT_ARG=""
FROM_MODELS_DIR=""
MODEL_SUITES="all"
RESTART_POLICY_ARG=""
NO_BUILD=0
BUILD_ONLY=0
NON_INTERACTIVE=0

usage() {
  cat <<'EOF'
AISmart Gallery Docker 傻瓜化一键部署控制台 (Linux / macOS / NAS SSH)

零参数交互菜单（推荐新手直接运行）:
  bash start_docker.sh

命令行直达用法:
  bash deploy/docker/deploy.sh [动作] [选项]

动作:
  menu              打开数字菜单向导（傻瓜式一步步引导）
  up                检查环境、准备配置与模型、构建并启动容器（默认动作）
  status            查看容器运行状态、GPU 识别与 11 项负载健康巡检
  models            检查 5 套 AI 模型权重（8.9 GB）就绪状态
  pull-models       一键从国内高速镜像断点续传下载并 SHA-256 验签缺失模型
  token             打印本机局域网 Worker 地址与访问密钥（复制填到群晖 NAS）
  toggle-autostart  一键切换「手动启动 (no)」↔「开机自启 (unless-stopped)」
  export-nas        一键生成群晖 NAS 精简离线覆盖包 (dist/Gallery-App-NAS-*/)
  logs              查看实时日志 (Ctrl+C 退出)
  restart           重启当前模式的容器
  down              停止并移除容器（保留数据库与模型文件）
  check-env         仅检查 Docker / Compose / NVIDIA GPU 容器环境

常用选项:
  --mode <all-in-one|worker|nas>   指定部署模式
  --china-mirror                   强制启用国内清华/中科大/HF-Mirror 镜像加速
  --proxy <http://host:port>       构建与拉取镜像时使用 HTTP/HTTPS 代理
  --gpus <all|0,1,2...>            透传给 Worker 的 GPU 列表（默认 all）
  --worker-id <name>               指定 Worker 节点名称（如 gpu-worker-1）
  --source <path>                  指定照片库只读源目录（nas / all-in-one）
  --data <path>                    指定数据库与缩略图目录（nas / all-in-one）
  --models-root <path>             指定 AI 模型与 Worker 状态根目录
  --from-dir <path>                pull-models 时优先从本地/共享目录秒拷模型
  --suites <all|clip,wd,ram,...>   pull-models 时指定模型子集（默认 all）
  --restart <no|unless-stopped>    指定容器是否随开机自动拉起（no=纯手动）
  --no-build                       跳过构建，直接用本地已有镜像启动
  --build-only                     仅构建镜像，不启动容器
  --non-interactive                静默模式（不弹交互提问）
  -h, --help                       显示此帮助
EOF
}

if [[ $# -gt 0 ]]; then
  case "$1" in
    menu|up|status|token|models|pull-models|logs|restart|down|toggle-autostart|export-nas|check-env)
      ACTION="$1"
      shift
      ;;
  esac
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2 ;;
    --china-mirror) CHINA_MIRROR=1; AUTO_MIRROR=0; shift ;;
    --proxy) PROXY_URL="${2:-}"; shift 2 ;;
    --gpus) GPUS_ARG="${2:-}"; shift 2 ;;
    --worker-id) WORKER_ID_ARG="${2:-}"; shift 2 ;;
    --nas-port) NAS_PORT_ARG="${2:-}"; shift 2 ;;
    --worker-port) WORKER_PORT_ARG="${2:-}"; shift 2 ;;
    --source) SOURCE_DIR_ARG="${2:-}"; shift 2 ;;
    --data) DATA_DIR_ARG="${2:-}"; shift 2 ;;
    --models-root) MODELS_ROOT_ARG="${2:-}"; shift 2 ;;
    --from-dir) FROM_MODELS_DIR="${2:-}"; shift 2 ;;
    --suites) MODEL_SUITES="${2:-all}"; shift 2 ;;
    --restart) RESTART_POLICY_ARG="${2:-}"; shift 2 ;;
    --no-build) NO_BUILD=1; shift ;;
    --build-only) BUILD_ONLY=1; shift ;;
    --non-interactive) NON_INTERACTIVE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] 未知参数: $1" >&2; usage; exit 2 ;;
  esac
done

log() { echo "[gallery-docker] $*"; }
warn() { echo "[gallery-docker] 提示: $*" >&2; }
die() { echo "[gallery-docker] 错误: $*" >&2; exit 1; }

# Pure POSIX awk key=value updater (zero host Python dependency!)
set_env_kv() {
  local key="$1"
  local val="$2"
  local file="$3"
  local tmp="${file}.tmp.$$"
  if [[ -f "$file" ]]; then
    awk -v k="$key" -v v="$val" '
      BEGIN { found = 0 }
      index($0, k "=") == 1 { print k "=" v; found = 1; next }
      { print }
      END { if (!found) print k "=" v }
    ' "$file" > "$tmp"
    mv "$tmp" "$file"
  else
    printf '%s=%s\n' "$key" "$val" > "$file"
  fi
}

load_env_file() {
  if [[ -f "$ENV_FILE" ]]; then
    local line key val
    while IFS= read -r line || [[ -n "$line" ]]; do
      line="${line%$'\r'}"
      [[ -z "$line" || "$line" =~ ^[[:space:]]*# || "$line" != *"="* ]] && continue
      key="${line%%=*}"
      val="${line#*=}"
      key="${key#"${key%%[![:space:]]*}"}"
      key="${key%"${key##*[![:space:]]}"}"
      if [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
        export "${key}=${val}"
      fi
    done < "$ENV_FILE"
  fi
}

detect_lan_ip() {
  local ip=""
  if command -v hostname >/dev/null 2>&1; then
    ip="$(hostname -I 2>/dev/null | awk '{for(i=1;i<=NF;i++) if ($i !~ /^127\./ && $i !~ /^172\.(1[6-9]|2[0-9]|3[0-1])\./) {print $i; exit}}' || true)"
  fi
  echo "${ip:-127.0.0.1}"
}

auto_probe_china_mirror() {
  if [[ "$CHINA_MIRROR" -eq 1 || "$AUTO_MIRROR" -eq 0 ]]; then
    return
  fi
  if command -v curl >/dev/null 2>&1; then
    if curl --noproxy '*' -fsSL -I --max-time 3 "https://mirrors.tuna.tsinghua.edu.cn" >/dev/null 2>&1; then
      CHINA_MIRROR=1
      log "网络自检：自动启用国内高速镜像源（清华 TUNA + HF-Mirror）。"
    fi
  fi
}

ensure_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    if [[ "$NON_INTERACTIVE" -eq 0 && -t 0 && -f /etc/os-release ]] && grep -qiE 'ubuntu|debian' /etc/os-release; then
      echo ""
      warn "当前机器尚未安装 Docker Engine 与 NVIDIA Container Toolkit。"
      read -r -p "是否现在一键自动安装 Docker + NVIDIA GPU 支持（不动原有环境）？[Y/n]: " ans
      if [[ "${ans:-Y}" =~ ^[Yy]$ ]]; then
        read -r -p "如需使用内网代理拉取镜像请输入（如 http://192.168.1.100:7890，无则直接回车）: " pxy
        local inst_args=(--china-mirror)
        [[ -n "${pxy:-}" ]] && inst_args+=(--proxy "$pxy")
        sudo bash "${SCRIPT_DIR}/install_ubuntu_docker_nvidia.sh" "${inst_args[@]}"
        log "Docker 安装完成！如提示权限不足，请重新登录 SSH 或执行 newgrp docker 后再运行本脚本。"
      else
        die "已取消安装 Docker。"
      fi
    else
      die "未检测到 docker。Ubuntu/Debian 服务器可执行: sudo bash deploy/docker/install_ubuntu_docker_nvidia.sh --china-mirror"
    fi
  fi
  docker info >/dev/null 2>&1 || die "Docker 守护进程未运行或当前用户无权限（请运行 sudo systemctl start docker 或重新登录使 docker 组生效）。"
  docker compose version >/dev/null 2>&1 || die "未检测到 Docker Compose v2 插件（docker compose）。"
}

effective_models_root() {
  load_env_file
  if [[ -n "$MODELS_ROOT_ARG" ]]; then
    echo "${MODELS_ROOT_ARG%/}"
  elif [[ -n "${GALLERY_MODELS_CACHE_DIR:-}" && "${GALLERY_MODELS_CACHE_DIR}" != "./models_cache" ]]; then
    dirname "${GALLERY_MODELS_CACHE_DIR}"
  else
    echo "$REPO_ROOT"
  fi
}

run_model_tool() {
  local mroot
  mroot="$(effective_models_root)"
  if command -v python3 >/dev/null 2>&1 && [[ "${1:-}" == "--status" ]]; then
    python3 "${REPO_ROOT}/scripts/pull_worker_models.py" --models-root "$mroot" "$@"
    return $?
  fi
  # Prefer running inside the GPU Worker container image when available (has torch + birder export capability + zero host Python requirement!)
  load_env_file
  local wimg="${GALLERY_WORKER_IMAGE:-aismart-gallery-worker-gpu:latest}"
  if docker image inspect "$wimg" >/dev/null 2>&1; then
    mkdir -p "${mroot}/models/scene" "${mroot}/models/tagging" "${mroot}/models_cache" "${mroot}/.envs/clip-checkpoints" "${mroot}/.envs/tokenizers"
    local extra_mounts=()
    if [[ -n "$FROM_MODELS_DIR" && -d "$FROM_MODELS_DIR" ]]; then
      extra_mounts+=(-v "$(cd "$FROM_MODELS_DIR" && pwd):/import_models:ro")
    fi
    docker run --rm --entrypoint python \
      -e "PUID=$(id -u)" -e "PGID=$(id -g)" \
      -e "HTTP_PROXY=${HTTP_PROXY:-}" -e "HTTPS_PROXY=${HTTPS_PROXY:-}" \
      -v "${REPO_ROOT}/scripts/pull_worker_models.py:/app/scripts/pull_worker_models.py:ro" \
      -v "${mroot}/models/scene:/models_root/models/scene:rw" \
      -v "${mroot}/models/tagging:/models_root/models/tagging:rw" \
      -v "${mroot}/models_cache:/models_root/models_cache:rw" \
      -v "${mroot}/.envs/clip-checkpoints:/models_root/.envs/clip-checkpoints:rw" \
      -v "${mroot}/.envs/tokenizers:/models_root/.envs/tokenizers:rw" \
      "${extra_mounts[@]}" \
      "$wimg" /app/scripts/pull_worker_models.py --models-root /models_root "$@"
    return $?
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 "${REPO_ROOT}/scripts/pull_worker_models.py" --models-root "$mroot" "$@"
    return $?
  fi
  die "宿主机未安装 python3 且尚未构建 Worker 镜像，请先执行一次构建（deploy.sh up --build-only）。"
}

prepare_env() {
  if [[ ! -f "$ENV_FILE" ]]; then
    cp "$ENV_TEMPLATE" "$ENV_FILE"
    log "已初始化配置文件: ${ENV_FILE}"
  fi
  load_env_file
  auto_probe_china_mirror

  local has_gpu=0
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    has_gpu=1
  fi

  if [[ -z "$MODE" ]]; then
    if [[ "$NON_INTERACTIVE" -eq 1 ]]; then
      MODE="${GALLERY_DEPLOY_MODE:-all-in-one}"
    elif [[ -t 0 ]]; then
      local def_mode="all-in-one"
      [[ "$has_gpu" -eq 0 ]] && def_mode="nas"
      [[ -n "${GALLERY_DEPLOY_MODE:-}" ]] && def_mode="$GALLERY_DEPLOY_MODE"
      echo ""
      echo "------------------------------------------------------------------"
      if [[ "$has_gpu" -eq 1 ]]; then
        echo "  检测到本机 NVIDIA 显卡:"
        nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/    GPU /'
      else
        echo "  未检测到 NVIDIA 显卡（推荐选择 3 极轻量控制端模式）"
      fi
      echo "------------------------------------------------------------------"
      echo "请选择部署模式:"
      echo "  1) all-in-one  单机一体（Web 界面 + 本机多卡 GPU 算力自动配对）"
      echo "  2) worker      纯多卡 GPU/CPU 算力节点（供群晖 NAS 远程调用）"
      echo "  3) nas         极轻量 CPU 控制端（零 PyTorch，照片只读保护）"
      read -r -p "输入序号 [1/2/3，直接回车默认 ${def_mode}]: " pick
      case "${pick:-}" in
        1) MODE="all-in-one" ;;
        2) MODE="worker" ;;
        3) MODE="nas" ;;
        "") MODE="$def_mode" ;;
        *) die "无效序号: ${pick}" ;;
      esac

      if [[ -z "$SOURCE_DIR_ARG" && ( "$MODE" == "nas" || "$MODE" == "all-in-one" ) ]]; then
        local cur_src="${GALLERY_SOURCE_DIR:-./photos}"
        read -r -p "请输入照片文件夹路径 [直接回车使用 ${cur_src}]: " in_src
        [[ -n "${in_src:-}" ]] && SOURCE_DIR_ARG="$in_src"
      fi

      if [[ -z "$RESTART_POLICY_ARG" ]]; then
        local cur_rst="${GALLERY_RESTART_POLICY:-unless-stopped}"
        read -r -p "是否让容器随开机自动启动？[y=开机自启 / n=纯手动启动，回车保持 ${cur_rst}]: " in_rst
        case "${in_rst:-}" in
          [Yy]*) RESTART_POLICY_ARG="unless-stopped" ;;
          [Nn]*) RESTART_POLICY_ARG="no" ;;
        esac
      fi
    else
      MODE="${GALLERY_DEPLOY_MODE:-all-in-one}"
    fi
  fi

  case "$MODE" in
    nas|worker|all-in-one) ;;
    *) die "不支持的 --mode: ${MODE}（仅支持 nas / worker / all-in-one）" ;;
  esac

  set_env_kv "GALLERY_DEPLOY_MODE" "$MODE" "$ENV_FILE"
  set_env_kv "PUID" "$(id -u)" "$ENV_FILE"
  set_env_kv "PGID" "$(id -g)" "$ENV_FILE"
  set_env_kv "WORKER_PUID" "$(id -u)" "$ENV_FILE"
  set_env_kv "WORKER_PGID" "$(id -g)" "$ENV_FILE"
  if [[ -f /usr/lib/x86_64-linux-gnu/libnvidia-api.so.1 ]]; then
    set_env_kv "GALLERY_NVAPI_HOST_DIR" "/usr/lib/x86_64-linux-gnu" "$ENV_FILE"
  fi

  local rev="unified"
  if command -v git >/dev/null 2>&1 && git -C "$REPO_ROOT" rev-parse --short HEAD >/dev/null 2>&1; then
    rev="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
  fi
  set_env_kv "GALLERY_APP_REVISION" "$rev" "$ENV_FILE"

  if [[ "$CHINA_MIRROR" -eq 1 ]]; then
    set_env_kv "APT_MIRROR" "mirrors.tuna.tsinghua.edu.cn" "$ENV_FILE"
    set_env_kv "PIP_INDEX_URL" "https://pypi.tuna.tsinghua.edu.cn/simple" "$ENV_FILE"
  fi
  [[ -n "$PROXY_URL" ]] && set_env_kv "HTTP_PROXY" "$PROXY_URL" "$ENV_FILE" && set_env_kv "HTTPS_PROXY" "$PROXY_URL" "$ENV_FILE"
  [[ -n "$GPUS_ARG" ]] && set_env_kv "GALLERY_WORKER_GPUS" "$GPUS_ARG" "$ENV_FILE"
  [[ -n "$WORKER_ID_ARG" ]] && set_env_kv "GALLERY_WORKER_ID" "$WORKER_ID_ARG" "$ENV_FILE"
  [[ -n "$NAS_PORT_ARG" ]] && set_env_kv "GALLERY_NAS_PORT" "$NAS_PORT_ARG" "$ENV_FILE"
  [[ -n "$WORKER_PORT_ARG" ]] && set_env_kv "GALLERY_WORKER_PORT" "$WORKER_PORT_ARG" "$ENV_FILE"
  [[ -n "$SOURCE_DIR_ARG" ]] && set_env_kv "GALLERY_SOURCE_DIR" "$SOURCE_DIR_ARG" "$ENV_FILE"
  [[ -n "$DATA_DIR_ARG" ]] && set_env_kv "GALLERY_DATA_DIR" "$DATA_DIR_ARG" "$ENV_FILE"
  [[ -n "$RESTART_POLICY_ARG" ]] && set_env_kv "GALLERY_RESTART_POLICY" "$RESTART_POLICY_ARG" "$ENV_FILE"

  if [[ -n "$MODELS_ROOT_ARG" ]]; then
    local mr="${MODELS_ROOT_ARG%/}"
    set_env_kv "GALLERY_WORKER_DATA_DIR" "${mr}/database/worker" "$ENV_FILE"
    set_env_kv "GALLERY_MODELS_SCENE_DIR" "${mr}/models/scene" "$ENV_FILE"
    set_env_kv "GALLERY_MODELS_TAGGING_DIR" "${mr}/models/tagging" "$ENV_FILE"
    set_env_kv "GALLERY_MODELS_CACHE_DIR" "${mr}/models_cache" "$ENV_FILE"
    set_env_kv "GALLERY_CLIP_CHECKPOINTS_DIR" "${mr}/.envs/clip-checkpoints" "$ENV_FILE"
    set_env_kv "GALLERY_TOKENIZERS_DIR" "${mr}/.envs/tokenizers" "$ENV_FILE"
  fi

  load_env_file

  if [[ "$MODE" == "nas" || "$MODE" == "all-in-one" ]]; then
    mkdir -p "${GALLERY_DATA_DIR:-${REPO_ROOT}/data}"
    mkdir -p "${GALLERY_SOURCE_DIR:-${REPO_ROOT}/photos}"
  fi
  if [[ "$MODE" == "worker" || "$MODE" == "all-in-one" ]]; then
    mkdir -p \
      "${GALLERY_WORKER_DATA_DIR:-${REPO_ROOT}/database/worker}/jobs" \
      "${GALLERY_MODELS_SCENE_DIR:-${REPO_ROOT}/models/scene}" \
      "${GALLERY_MODELS_TAGGING_DIR:-${REPO_ROOT}/models/tagging}" \
      "${GALLERY_MODELS_CACHE_DIR:-${REPO_ROOT}/models_cache}" \
      "${GALLERY_CLIP_CHECKPOINTS_DIR:-${REPO_ROOT}/.envs/clip-checkpoints}" \
      "${GALLERY_TOKENIZERS_DIR:-${REPO_ROOT}/.envs/tokenizers}"
  fi
}

dc() {
  docker compose -f "$COMPOSE_FILE" --env-file "$ENV_FILE" --profile "$MODE" "$@"
}

wait_http_ok() {
  local url="$1"
  local label="$2"
  local max_sec="${3:-90}"
  local i
  for ((i=1; i<=max_sec; i++)); do
    if curl -fsS --max-time 3 "$url" >/dev/null 2>&1; then
      log "${label} 已就绪 (${url})"
      return 0
    fi
    sleep 1
  done
  warn "${label} 在 ${max_sec}s 内未响应，请执行 logs 检查日志。"
  return 1
}

# Zero host-Python auto-pairing: executes inside the controller container itself!
auto_pair_all_in_one() {
  local nas_ctr="${GALLERY_NAS_CONTAINER_NAME:-aismart-gallery-nas}"
  local worker_ctr="${GALLERY_WORKER_CONTAINER_NAME:-aismart-gallery-worker}"
  local worker_id="${GALLERY_WORKER_ID:-gpu-worker}"
  local token
  token="$(docker exec "$worker_ctr" python /app/scripts/docker_worker_entrypoint.py --print-token 2>/dev/null | tail -n 1 | tr -d '\r\n')"
  if [[ -z "$token" ]]; then
    warn "未能读取 Worker 访问密钥，请在网页端「计算节点」手动添加 http://gallery-worker:8790。"
    return 0
  fi
  docker exec -i "$nas_ctr" python - "$worker_id" "$token" <<'PY' || true
import json, sys, urllib.error, urllib.request
worker_id, token = sys.argv[1], sys.argv[2]
base = "http://127.0.0.1:37424"
try:
    with urllib.request.urlopen(f"{base}/api/compute/nodes", timeout=10) as resp:
        existing = json.loads(resp.read().decode("utf-8"))
    if any(isinstance(n, dict) and n.get("endpoint") == "http://gallery-worker:8790" for n in existing):
        print(f"[gallery-docker] 本地 GPU 节点 ({worker_id}) 已配对在线。")
        raise SystemExit(0)
except SystemExit:
    raise
except Exception:
    pass
payload = json.dumps({
    "node_id": worker_id,
    "endpoint": "http://gallery-worker:8790",
    "access_key": token,
    "priority": 100,
    "allow_lan_http": True,
}).encode("utf-8")
req = urllib.request.Request(
    f"{base}/api/compute/nodes/lan",
    data=payload,
    headers={"Content-Type": "application/json", "X-Requested-With": "XMLHttpRequest"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=20) as resp:
        if resp.status in (200, 201):
            print(f"[gallery-docker] ✓ 已自动完成控制端与本地多卡 GPU Worker 配对 ({worker_id})！")
except urllib.error.HTTPError as exc:
    if exc.code in (401, 403):
        print("[gallery-docker] 控制端已启用登录密码保护，登录后可在「计算节点」粘贴密钥绑定。")
    else:
        print(f"[gallery-docker] 自动配对提示 HTTP {exc.code}，可在网页端「计算节点」检查。")
PY
}

print_token_card() {
  load_env_file
  local wctr="${GALLERY_WORKER_CONTAINER_NAME:-aismart-gallery-worker}"
  local wport="${GALLERY_WORKER_PORT:-8790}"
  local wid="${GALLERY_WORKER_ID:-gpu-worker}"
  local lan_ip
  lan_ip="$(detect_lan_ip)"
  local tok
  tok="$(docker exec "$wctr" python /app/scripts/docker_worker_entrypoint.py --print-token | tail -n 1 | tr -d '\r\n')"
  echo ""
  echo "=================================================================="
  echo "  GPU 算力节点配对信息（直接复制到群晖网页端 → 计算节点）"
  echo "=================================================================="
  echo "  节点名称 : ${wid}"
  echo "  节点地址 : http://${lan_ip}:${wport}"
  echo "  访问密钥 : ${tok}"
  echo "=================================================================="
}

do_up() {
  prepare_env
  log "启动模式: ${MODE} | 自启策略: ${GALLERY_RESTART_POLICY:-unless-stopped}"
  if [[ "$NO_BUILD" -eq 0 ]]; then
    dc build
  fi
  if [[ "$BUILD_ONLY" -eq 1 ]]; then
    log "镜像构建完成 (--build-only)，未启动容器。"
    return 0
  fi

  # Interactive model check & 1-click download prompt for fresh empty machines
  if [[ ( "$MODE" == "worker" || "$MODE" == "all-in-one" ) && "$NON_INTERACTIVE" -eq 0 && -t 0 ]]; then
    if ! run_model_tool --status; then
      echo ""
      read -r -p "检测到部分 AI 模型尚未下载，是否现在一键从国内镜像自动下载补齐（支持断点续传）？[Y/n]: " dl_ans
      if [[ "${dl_ans:-Y}" =~ ^[Yy]$ ]]; then
        run_model_tool --suites all --mirror auto
      else
        warn "已跳过自动下载模型（轻负载缩略图/色调/NVENC 转码仍可立即工作，稍后可随时在菜单选 3 补齐模型）。"
      fi
    fi
  fi

  dc up -d --remove-orphans
  if [[ "$MODE" == "worker" || "$MODE" == "all-in-one" ]]; then
    wait_http_ok "http://127.0.0.1:${GALLERY_WORKER_PORT:-8790}/health" "多卡 GPU Worker" 90 || true
  fi
  if [[ "$MODE" == "nas" || "$MODE" == "all-in-one" ]]; then
    wait_http_ok "http://127.0.0.1:${GALLERY_NAS_PORT:-37424}/health" "Gallery Web 控制端" 90 || true
  fi
  if [[ "$MODE" == "all-in-one" ]]; then
    auto_pair_all_in_one
  fi

  local lan_ip
  lan_ip="$(detect_lan_ip)"
  echo ""
  echo "=================================================================="
  echo "  AISmart Gallery 启动成功！(模式: ${MODE} | 自启: ${GALLERY_RESTART_POLICY:-unless-stopped})"
  echo "=================================================================="
  if [[ "$MODE" == "nas" || "$MODE" == "all-in-one" ]]; then
    echo "  网页访问地址 : http://${lan_ip}:${GALLERY_NAS_PORT:-37424}/"
  fi
  if [[ "$MODE" == "worker" ]]; then
    print_token_card
  fi
  echo "  日常管理菜单 : bash start_docker.sh"
  echo "=================================================================="
}

do_toggle_autostart() {
  [[ ! -f "$ENV_FILE" ]] && cp "$ENV_TEMPLATE" "$ENV_FILE"
  load_env_file
  local cur="${GALLERY_RESTART_POLICY:-unless-stopped}"
  local next="no"
  [[ "$cur" == "no" ]] && next="unless-stopped"
  [[ -n "$RESTART_POLICY_ARG" ]] && next="$RESTART_POLICY_ARG"
  set_env_kv "GALLERY_RESTART_POLICY" "$next" "$ENV_FILE"
  for ctr in "${GALLERY_NAS_CONTAINER_NAME:-aismart-gallery-nas}" "${GALLERY_WORKER_CONTAINER_NAME:-aismart-gallery-worker}"; do
    if docker inspect "$ctr" >/dev/null 2>&1; then
      docker update --restart="$next" "$ctr" >/dev/null
      log "已实时更新容器 ${ctr} 重启策略为: ${next}"
    fi
  done
  if [[ "$next" == "no" ]]; then
    log "已切换为【纯手动启动模式 (no)】：重启电脑/服务器后不会自动拉起，需手动运行 start_docker.sh 启动。"
  else
    log "已切换为【开机自动恢复模式 (unless-stopped)】：服务器重启后自动随 Docker 后台恢复。"
  fi
}

interactive_menu() {
  ensure_docker
  while true; do
    load_env_file
    local cur_mode="${GALLERY_DEPLOY_MODE:-未配置}"
    local cur_rst="${GALLERY_RESTART_POLICY:-unless-stopped}"
    local rst_label="开机自启 (unless-stopped)"
    [[ "$cur_rst" == "no" ]] && rst_label="纯手动启动 (no)"
    echo ""
    echo "=================================================================="
    echo "       AISmart Gallery · Docker 傻瓜化一键控制台"
    echo "  当前模式: ${cur_mode}  |  启动方式: ${rst_label}"
    echo "=================================================================="
    echo "  1) 一键向导部署 / 启动服务"
    echo "  2) 查看运行状态与显卡 / 11 项负载巡检"
    echo "  3) AI 模型权重体检 / 一键国内镜像断点续传下载 (8.9 GB)"
    echo "  4) 查看 Worker 配对地址与密钥（复制给群晖 NAS）"
    echo "  5) 查看实时运行日志 (Ctrl+C 返回)"
    echo "  6) 重启服务"
    echo "  7) 停止服务（保留全部数据库与模型）"
    echo "  8) 切换「纯手动启动」↔「开机自动启动」"
    echo "  9) 一键生成群晖 NAS 傻瓜覆盖离线包 (dist/)"
    echo "  0) 退出"
    echo "=================================================================="
    read -r -p "请输入数字 [0-9]: " choice
    case "${choice:-}" in
      1) MODE=""; RESTART_POLICY_ARG=""; do_up ;;
      2)
        load_env_file
        MODE="${GALLERY_DEPLOY_MODE:-all-in-one}"
        dc ps
        if docker ps --format '{{.Names}}' | grep -qx "${GALLERY_WORKER_CONTAINER_NAME:-aismart-gallery-worker}"; then
          docker exec "${GALLERY_WORKER_CONTAINER_NAME:-aismart-gallery-worker}" python /app/scripts/docker_worker_entrypoint.py --check || true
        fi
        ;;
      3)
        run_model_tool --status || true
        echo ""
        read -r -p "是否现在一键下载/补齐缺失模型？[y=国内镜像自动下载 / d=从本地目录秒拷 / 回车返回]: " m_ans
        case "${m_ans:-}" in
          [Yy]*) run_model_tool --suites all --mirror auto ;;
          [Dd]*)
            read -r -p "请输入已有模型根目录路径: " src_d
            [[ -n "${src_d:-}" ]] && FROM_MODELS_DIR="$src_d" && run_model_tool --suites all --from-dir "$src_d"
            ;;
        esac
        ;;
      4) print_token_card ;;
      5)
        load_env_file
        MODE="${GALLERY_DEPLOY_MODE:-all-in-one}"
        dc logs -f --tail=100 || true
        ;;
      6)
        load_env_file
        MODE="${GALLERY_DEPLOY_MODE:-all-in-one}"
        dc restart
        log "重启完成。"
        ;;
      7)
        load_env_file
        MODE="${GALLERY_DEPLOY_MODE:-all-in-one}"
        dc down
        log "服务已停止（数据与模型完整保留）。"
        ;;
      8) RESTART_POLICY_ARG=""; do_toggle_autostart ;;
      9) bash "${SCRIPT_DIR}/export_nas_bundle.sh" --china-mirror ;;
      0|q|Q) exit 0 ;;
      *) warn "请输入 0 到 9 之间的数字。" ;;
    esac
  done
}

if [[ "$ACTION" == "menu" ]]; then
  interactive_menu
  exit 0
fi

ensure_docker

case "$ACTION" in
  check-env)
    log "Docker : $(docker --version)"
    log "Compose: $(docker compose version)"
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total --format=csv,noheader
    fi
    ;;
  up) do_up ;;
  status)
    load_env_file
    MODE="${MODE:-${GALLERY_DEPLOY_MODE:-all-in-one}}"
    dc ps
    if [[ "$MODE" == "worker" || "$MODE" == "all-in-one" ]]; then
      docker exec "${GALLERY_WORKER_CONTAINER_NAME:-aismart-gallery-worker}" python /app/scripts/docker_worker_entrypoint.py --check || true
    fi
    ;;
  models)
    run_model_tool --status
    ;;
  pull-models)
    extra=()
    [[ "$CHINA_MIRROR" -eq 1 ]] && extra+=(--mirror china) || extra+=(--mirror auto)
    [[ -n "$PROXY_URL" ]] && extra+=(--proxy "$PROXY_URL")
    [[ -n "$FROM_MODELS_DIR" ]] && extra+=(--from-dir "/import_models")
    run_model_tool --suites "$MODEL_SUITES" "${extra[@]}"
    ;;
  token)
    load_env_file
    docker exec "${GALLERY_WORKER_CONTAINER_NAME:-aismart-gallery-worker}" python /app/scripts/docker_worker_entrypoint.py --print-token
    ;;
  toggle-autostart)
    do_toggle_autostart
    ;;
  export-nas)
    extra=()
    [[ "$CHINA_MIRROR" -eq 1 ]] && extra+=(--china-mirror)
    bash "${SCRIPT_DIR}/export_nas_bundle.sh" "${extra[@]}"
    ;;
  logs)
    load_env_file
    MODE="${MODE:-${GALLERY_DEPLOY_MODE:-all-in-one}}"
    dc logs -f --tail=120
    ;;
  restart)
    load_env_file
    MODE="${MODE:-${GALLERY_DEPLOY_MODE:-all-in-one}}"
    dc restart
    ;;
  down)
    load_env_file
    MODE="${MODE:-${GALLERY_DEPLOY_MODE:-all-in-one}}"
    dc down
    ;;
esac
