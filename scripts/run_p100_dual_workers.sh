#!/usr/bin/env bash
# PURPOSE: Run two isolated bare-metal Gallery Workers, one per physical P100 GPU.
# WHEN: Validate true dual-P100 throughput before any container work.
# MAINTAIN: Keep separate processes, ports, data roots, logs, and PID records per GPU.
# DO NOT: Use Docker, print tokens, persist media, force-kill processes, or remove runtime files.
set -euo pipefail

action="${1:-}"
if [[ ! "${action}" =~ ^(start|stop|status)$ ]]; then
  echo "usage: bash scripts/run_p100_dual_workers.sh start|stop|status" >&2
  exit 2
fi

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_root="${AISMART_P100_RUNTIME_ROOT:-${repository_root}/.runtime/dual-workers}"
python_bin="${AISMART_P100_PYTHON:-/home/user/miniconda3/envs/aismart-p100/bin/python}"
worker_host="${AISMART_P100_WORKER_HOST:-10.20.0.10}"
token_path="${AISMART_P100_WORKER_TOKEN_FILE:-${repository_root}/.runtime/worker-token}"
gpu_model_root="${AISMART_P100_GPU_MODEL_ROOT:-${repository_root}/models}"
face_model_root="${AISMART_P100_FACE_MODEL_ROOT:-/home/user/V15/models_cache/insightface}"
media_max_concurrent="${AISMART_MEDIA_MAX_CONCURRENT:-1}"
ram_execution_batch="${AISMART_RAM_EXECUTION_BATCH:-1}"
if [[ -n "${AISMART_P100_GPU_IDS:-}" ]]; then
  IFS=',' read -r -a physical_gpus <<<"${AISMART_P100_GPU_IDS}"
else
  mapfile -t physical_gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null)
fi
if [[ ${#physical_gpus[@]} -lt 1 || ${#physical_gpus[@]} -gt 16 ]]; then
  echo "dual Worker refused: GPU index discovery returned an invalid set" >&2
  exit 2
fi
ports=()
base_port=8788
for index in "${!physical_gpus[@]}"; do
  ports+=("$((base_port + index))")
done

if [[ ! "${media_max_concurrent}" =~ ^[123]$ ]]; then
  echo "dual Worker refused: AISMART_MEDIA_MAX_CONCURRENT must be 1, 2, or 3" >&2
  exit 2
fi
if [[ ! "${ram_execution_batch}" =~ ^(1|16|32)$ ]]; then
  echo "dual Worker refused: AISMART_RAM_EXECUTION_BATCH must be 1, 16, or 32" >&2
  exit 2
fi
if [[ ! -x "${python_bin}" || ! -s "${token_path}" ]]; then
  echo "dual Worker refused: Python or token file is unavailable" >&2
  exit 3
fi
if [[ ! -f "${gpu_model_root}/wd_tagger/model.onnx" \
   || ! -f "${gpu_model_root}/wd_tagger/selected_tags.csv" \
   || ! -f "${gpu_model_root}/ram_plus/ram_plus_swin_large_14m.pth" \
   || ! -f "${gpu_model_root}/embedding/siglip2-so400m-384/model.safetensors" \
   || ! -f "${gpu_model_root}/embedding/siglip2-so400m-384/config.json" \
   || ! -f "${gpu_model_root}/embedding/siglip2-so400m-384/preprocessor_config.json" \
   || ! -f "${gpu_model_root}/scene/rope_vit_reg4_b14_capi-places365.onnx" \
   || ! -f "${gpu_model_root}/scene/rope_vit_reg4_b14_capi-places365.onnx_metadata.json" ]]; then
  echo "dual Worker refused: authorized WD/RAM/SigLIP2/Places365 models are incomplete" >&2
  exit 3
fi
if [[ ! -d "${face_model_root}/models/buffalo_l" ]]; then
  echo "dual Worker refused: authorized InsightFace model root is incomplete" >&2
  exit 3
fi

python_site="$("${python_bin}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
nvidia_library_path=""
for library_dir in "${python_site}"/nvidia/*/lib; do
  [[ -d "${library_dir}" ]] || continue
  nvidia_library_path="${nvidia_library_path:+${nvidia_library_path}:}${library_dir}"
done
if [[ -z "${nvidia_library_path}" ]]; then
  echo "dual Worker refused: NVIDIA Python runtime libraries are unavailable" >&2
  exit 3
fi

mkdir -p "${runtime_root}"

pid_path() {
  printf '%s/gpu%s.pid' "${runtime_root}" "$1"
}

worker_pid() {
  local path
  path="$(pid_path "$1")"
  [[ -s "${path}" ]] && tr -d '[:space:]' <"${path}"
}

is_worker_process() {
  local pid="$1"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  kill -0 "${pid}" 2>/dev/null || return 1
  [[ "$(readlink -f "/proc/${pid}/cwd")" == "${repository_root}" ]] || return 1
  tr '\0' ' ' <"/proc/${pid}/cmdline" | grep -Fq "uvicorn worker_app:app"
}

status_workers() {
  local index pid state
  for index in "${!physical_gpus[@]}"; do
    pid="$(worker_pid "${index}" || true)"
    state="stopped"
    if is_worker_process "${pid}"; then
      state="running"
    fi
    printf 'physical_gpu=%s logical_gpu=0 port=%s pid=%s state=%s\n' \
      "${physical_gpus[${index}]}" "${ports[${index}]}" "${pid:-none}" "${state}"
  done
}

stop_worker() {
  local index="$1" pid
  pid="$(worker_pid "${index}" || true)"
  if [[ -z "${pid}" ]]; then
    return 0
  fi
  if ! is_worker_process "${pid}"; then
    echo "refusing to signal unverified PID ${pid} for GPU ${index}" >&2
    return 1
  fi
  kill "${pid}"
  for _ in $(seq 1 30); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
    sleep 1
  done
  echo "Worker PID ${pid} did not stop gracefully" >&2
  return 1
}

if [[ "${action}" == "status" ]]; then
  status_workers
  exit 0
fi
if [[ "${action}" == "stop" ]]; then
  for index in "${!physical_gpus[@]}"; do
    stop_worker "${index}"
  done
  status_workers
  exit 0
fi

started_pids=()
rollback_started() {
  local pid
  for pid in "${started_pids[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" || true
    fi
  done
}
trap rollback_started ERR

for index in "${!physical_gpus[@]}"; do
  physical_gpu="${physical_gpus[${index}]}"
  port="${ports[${index}]}"
  existing_pid="$(worker_pid "${index}" || true)"
  if is_worker_process "${existing_pid}"; then
    echo "dual Worker refused: GPU ${physical_gpu} already has PID ${existing_pid}" >&2
    exit 4
  fi
  if ss -H -ltn "sport = :${port}" | grep -q .; then
    echo "dual Worker refused: port ${port} is already in use" >&2
    exit 4
  fi
  data_root="${runtime_root}/gpu${physical_gpu}/jobs"
  log_path="${runtime_root}/gpu${physical_gpu}.log"
  mkdir -p "${data_root}"
  (
    cd "${repository_root}"
    exec env \
      CUDA_DEVICE_ORDER=PCI_BUS_ID \
      CUDA_VISIBLE_DEVICES="${physical_gpu}" \
      LD_LIBRARY_PATH="${nvidia_library_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
      HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 \
      AISMART_WORKER_ROLE=gpu-only \
      AISMART_WORKER_TOKEN_FILE="${token_path}" \
      AISMART_WORKER_DATA_DIR="${data_root}" \
      AISMART_WORKER_FACE_GPU_IDS=0 \
      AISMART_FACE_MAX_CONCURRENT=1 \
      AISMART_FACE_MODEL_ROOT="${face_model_root}" \
      AISMART_GPU_MODEL_ROOT="${gpu_model_root}" \
      AISMART_WD_ALLOW_CPU_AUXILIARY=1 \
      AISMART_WD_PREPROCESS_WORKERS=8 \
      AISMART_MEDIA_MAX_CONCURRENT="${media_max_concurrent}" \
      AISMART_RAM_EXECUTION_BATCH="${ram_execution_batch}" \
      nohup "${python_bin}" -m uvicorn worker_app:app \
        --host "${worker_host}" --port "${port}"
  ) >>"${log_path}" 2>&1 &
  pid=$!
  started_pids+=("${pid}")
  printf '%s\n' "${pid}" >"$(pid_path "${index}")"
done

for index in "${!physical_gpus[@]}"; do
  port="${ports[${index}]}"
  ready=0
  for _ in $(seq 1 60); do
    if "${python_bin}" -c 'import socket,sys; s=socket.create_connection((sys.argv[1], int(sys.argv[2])), 1); s.close()' \
      "${worker_host}" "${port}" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 1
  done
  if ((!ready)); then
    echo "dual Worker failed to listen on port ${port}" >&2
    exit 5
  fi
done

trap - ERR
status_workers
