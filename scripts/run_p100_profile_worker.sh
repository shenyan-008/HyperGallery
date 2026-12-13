#!/usr/bin/env bash
# PURPOSE: Run one bounded bare-metal P100 Worker under Nsight Systems or Nsight Compute.
# WHEN: Profile an authorized Gallery test-library WD or RAM batch after production processing stops.
# MAINTAIN: Keep one verified Worker, one port, one profile artifact root, and graceful shutdown.
# DO NOT: Use Docker, print tokens, persist media, inspect source paths, or force-kill processes.
set -euo pipefail

action="${1:-}"
if [[ ! "${action}" =~ ^(start|stop|status)$ ]]; then
  echo "usage: bash scripts/run_p100_profile_worker.sh start|stop|status" >&2
  exit 2
fi

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${AISMART_P100_PYTHON:-/home/user/miniconda3/envs/aismart-p100/bin/python}"
worker_host="${AISMART_P100_WORKER_HOST:-10.20.0.10}"
token_path="${AISMART_P100_WORKER_TOKEN_FILE:-${repository_root}/.runtime/worker-token}"
gpu_model_root="${AISMART_P100_GPU_MODEL_ROOT:-${repository_root}/models}"
face_model_root="${AISMART_P100_FACE_MODEL_ROOT:-/home/user/V15/models_cache/insightface}"
profile_tool="${AISMART_P100_PROFILE_TOOL:-nsys}"
profile_name="${AISMART_P100_PROFILE_NAME:-gallery-profile}"
physical_gpu="${AISMART_P100_PROFILE_GPU:-0}"
port="${AISMART_P100_PROFILE_PORT:-8790}"
ncu_kernel_regex="${AISMART_P100_NCU_KERNEL_REGEX:-}"
ncu_launch_count="${AISMART_P100_NCU_LAUNCH_COUNT:-1}"

if [[ ! "${profile_tool}" =~ ^(nsys|ncu)$ ]]; then
  echo "profile Worker refused: tool must be nsys or ncu" >&2
  exit 2
fi
if [[ ! "${profile_name}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "profile Worker refused: unsafe profile name" >&2
  exit 2
fi
if [[ ! "${physical_gpu}" =~ ^[01]$ || ! "${port}" =~ ^[0-9]+$ ]]; then
  echo "profile Worker refused: GPU or port is invalid" >&2
  exit 2
fi
if [[ "${profile_tool}" == "ncu" && -z "${ncu_kernel_regex}" ]]; then
  echo "profile Worker refused: NCU requires AISMART_P100_NCU_KERNEL_REGEX" >&2
  exit 2
fi
if [[ ! "${ncu_launch_count}" =~ ^[1-9][0-9]*$ ]]; then
  echo "profile Worker refused: NCU launch count is invalid" >&2
  exit 2
fi

runtime_root="${repository_root}/.runtime/profiles/${profile_name}"
profile_pid_path="${runtime_root}/profiler.pid"
worker_pid_path="${runtime_root}/worker.pid"
log_path="${runtime_root}/profile.log"
output_base="${runtime_root}/${profile_name}"

saved_pid() {
  local path="$1"
  [[ -s "${path}" ]] && tr -d '[:space:]' <"${path}"
}

is_repo_process() {
  local pid="$1" expected="$2" command
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  kill -0 "${pid}" 2>/dev/null || return 1
  [[ "$(readlink -f "/proc/${pid}/cwd")" == "${repository_root}" ]] || return 1
  command="$(tr '\0' ' ' <"/proc/${pid}/cmdline")"
  [[ "${command}" == *"${expected}"* ]]
}

port_worker_pid() {
  ss -H -ltnp "sport = :${port}" 2>/dev/null \
    | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' \
    | head -n 1
}

status_profile() {
  local profiler_pid worker_pid profiler_state="stopped" worker_state="stopped"
  profiler_pid="$(saved_pid "${profile_pid_path}" || true)"
  worker_pid="$(saved_pid "${worker_pid_path}" || true)"
  if is_repo_process "${profiler_pid}" "/usr/bin/${profile_tool}"; then
    profiler_state="running"
  fi
  if is_repo_process "${worker_pid}" "uvicorn worker_app:app"; then
    worker_state="running"
  fi
  printf 'tool=%s gpu=%s port=%s profiler_pid=%s profiler=%s worker_pid=%s worker=%s output=%s\n' \
    "${profile_tool}" "${physical_gpu}" "${port}" "${profiler_pid:-none}" "${profiler_state}" \
    "${worker_pid:-none}" "${worker_state}" "${output_base}"
}

if [[ "${action}" == "status" ]]; then
  status_profile
  exit 0
fi

if [[ "${action}" == "stop" ]]; then
  worker_pid="$(saved_pid "${worker_pid_path}" || true)"
  profiler_pid="$(saved_pid "${profile_pid_path}" || true)"
  if ! is_repo_process "${worker_pid}" "uvicorn worker_app:app"; then
    echo "profile Worker refused: recorded Worker PID is not verified" >&2
    exit 4
  fi
  kill "${worker_pid}"
  for _ in $(seq 1 120); do
    kill -0 "${worker_pid}" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "${worker_pid}" 2>/dev/null; then
    echo "profile Worker did not stop gracefully" >&2
    exit 5
  fi
  for _ in $(seq 1 120); do
    kill -0 "${profiler_pid}" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "${profiler_pid}" 2>/dev/null; then
    echo "profiler did not finalize after Worker shutdown" >&2
    exit 5
  fi
  status_profile
  exit 0
fi

if [[ ! -x "${python_bin}" || ! -s "${token_path}" ]]; then
  echo "profile Worker refused: Python or token file is unavailable" >&2
  exit 3
fi
if [[ ! -f "${gpu_model_root}/wd_tagger/model.onnx" \
   || ! -f "${gpu_model_root}/wd_tagger/selected_tags.csv" \
   || ! -f "${gpu_model_root}/ram_plus/ram_plus_swin_large_14m.pth" ]]; then
  echo "profile Worker refused: authorized WD/RAM models are incomplete" >&2
  exit 3
fi
if [[ ! -d "${face_model_root}/models/buffalo_l" ]]; then
  echo "profile Worker refused: authorized InsightFace model root is incomplete" >&2
  exit 3
fi
if ss -H -ltn "sport = :${port}" | grep -q .; then
  echo "profile Worker refused: port ${port} is already in use" >&2
  exit 4
fi

python_site="$("${python_bin}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
nvidia_library_path=""
for library_dir in "${python_site}"/nvidia/*/lib; do
  [[ -d "${library_dir}" ]] || continue
  nvidia_library_path="${nvidia_library_path:+${nvidia_library_path}:}${library_dir}"
done
if [[ -z "${nvidia_library_path}" ]]; then
  echo "profile Worker refused: NVIDIA Python runtime libraries are unavailable" >&2
  exit 3
fi

mkdir -p "${runtime_root}/jobs"
if [[ "${profile_tool}" == "nsys" ]]; then
  profile_command=(
    /usr/bin/nsys profile
    --trace=cuda,nvtx,osrt,cudnn,cublas
    --sample=none
    --cpuctxsw=none
    --cuda-memory-usage=false
    --force-overwrite=true
    --output="${output_base}"
  )
else
  profile_command=(
    /usr/bin/ncu
    --target-processes=all
    --set=roofline
    --replay-mode=kernel
    --kernel-name="regex:${ncu_kernel_regex}"
    --launch-count="${ncu_launch_count}"
    --force-overwrite
    --export="${output_base}"
  )
fi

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
    AISMART_WORKER_DATA_DIR="${runtime_root}/jobs" \
    AISMART_WORKER_FACE_GPU_IDS=0 \
    AISMART_FACE_MAX_CONCURRENT=1 \
    AISMART_FACE_MODEL_ROOT="${face_model_root}" \
    AISMART_GPU_MODEL_ROOT="${gpu_model_root}" \
    AISMART_WD_ALLOW_CPU_AUXILIARY=1 \
    AISMART_WD_PREPROCESS_WORKERS=8 \
    AISMART_MEDIA_MAX_CONCURRENT=2 \
    "${profile_command[@]}" "${python_bin}" -m uvicorn worker_app:app \
      --host "${worker_host}" --port "${port}"
) >>"${log_path}" 2>&1 &
profiler_pid=$!
printf '%s\n' "${profiler_pid}" >"${profile_pid_path}"

worker_pid=""
for _ in $(seq 1 120); do
  worker_pid="$(port_worker_pid || true)"
  if is_repo_process "${worker_pid}" "uvicorn worker_app:app"; then
    break
  fi
  worker_pid=""
  sleep 1
done
if [[ -z "${worker_pid}" ]]; then
  echo "profile Worker failed to listen on port ${port}" >&2
  exit 5
fi
printf '%s\n' "${worker_pid}" >"${worker_pid_path}"
status_profile
