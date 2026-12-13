# PURPOSE: Turnkey universal multi-GPU (1-10 GPUs) + CPU media AISmart Gallery Compute Worker image.
# WHEN: Deploying an NVIDIA GPU compute node (Linux or Windows Docker Desktop WSL2) for NAS or All-in-One stacks.
# MAINTAIN: Keep heavy model weights (CLIP/RAM++/WD14/Places365/InsightFace) mounted as read-only host volumes,
#           never baked into image layers; preserve CUDA_DEVICE_ORDER=PCI_BUS_ID and NVIDIA video capability for NVENC.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ARG APT_MIRROR=""
ARG PIP_INDEX_URL=""
ARG RAM_PACKAGE_SPEC="https://github.com/xinyu1205/recognize-anything/archive/7cb804a8609e9f4b1a50b7f31436d2df40bb9481.tar.gz"
ARG ONNXRUNTIME_GPU_VERSION="1.24.4"
ARG GALLERY_APP_VERSION=universal-gpu-worker
ARG GALLERY_APP_REVISION=unknown

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    LD_LIBRARY_PATH=/opt/conda/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    AISMART_WORKER_ROLE=auto \
    AISMART_WORKER_HOST=0.0.0.0 \
    AISMART_WORKER_PORT=8790 \
    AISMART_WORKER_ALLOW_INSECURE_LAN=1 \
    AISMART_ITOI_MODEL=clip \
    AISMART_CLIP_MODEL_NAME=ViT-H-14 \
    AISMART_CLIP_PRETRAINED=laion2b_s32b_b79k \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=5

WORKDIR /app

RUN set -eux; \
    APT_DIRECT_OPTS=""; \
    if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|http://archive.ubuntu.com|https://${APT_MIRROR}|g; s|http://security.ubuntu.com|https://${APT_MIRROR}|g" /etc/apt/sources.list || true; \
        APT_DIRECT_OPTS="-o Acquire::http::Proxy=false -o Acquire::https::Proxy=false"; \
    fi; \
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        apt-get ${APT_DIRECT_OPTS} update && \
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        apt-get ${APT_DIRECT_OPTS} install -y --no-install-recommends \
            ca-certificates \
            curl \
            ffmpeg \
            libgl1 \
            libglib2.0-0 \
            libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/worker-all-gpu.txt /app/requirements/worker-all-gpu.txt

RUN set -eux; \
    if [ -n "$PIP_INDEX_URL" ]; then \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
            python -m pip install --no-cache-dir -i "${PIP_INDEX_URL}" \
            -r /app/requirements/worker-all-gpu.txt; \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
            python -m pip install --no-cache-dir -i "${PIP_INDEX_URL}" --no-deps \
            "insightface==2.1" "onnxruntime-gpu==${ONNXRUNTIME_GPU_VERSION}"; \
        python -m pip uninstall -y onnxruntime || true; \
    else \
        python -m pip install --no-cache-dir \
            -r /app/requirements/worker-all-gpu.txt; \
        python -m pip install --no-cache-dir --no-deps \
            "insightface==2.1" "onnxruntime-gpu==${ONNXRUNTIME_GPU_VERSION}"; \
        python -m pip uninstall -y onnxruntime || true; \
    fi; \
    # Install RAM++ pure-Python package (uses HTTP_PROXY/HTTPS_PROXY if configured for GitHub; falls back to mounted wheel offline)
    if [ -n "$RAM_PACKAGE_SPEC" ]; then \
        python -m pip install --no-cache-dir --no-deps "${RAM_PACKAGE_SPEC}" \
        || echo "[worker-all-gpu] WARN: RAM package fetch skipped; runtime will use mounted models_cache/ram-0.0.1-py3-none-any.whl if present."; \
    fi; \
    python -c "import onnxruntime as ort, insightface; provs = ort.get_available_providers(); print('ORT_PROVIDERS=', provs); assert 'CUDAExecutionProvider' in provs"

LABEL org.opencontainers.image.title="aismart-gallery-worker-gpu" \
      org.opencontainers.image.version="${GALLERY_APP_VERSION}" \
      org.opencontainers.image.revision="${GALLERY_APP_REVISION}"

COPY config.py worker_app.py gpu_worker_runtime.py /app/
COPY config/ /app/config/
COPY models/__init__.py models/cache.py models/database.py models/file_info.py /app/models/
COPY scripts/ /app/scripts/
COPY services/ /app/services/

RUN mkdir -p \
        /app/database/worker/jobs \
        /app/models/scene \
        /app/models/tagging \
        /app/models_cache \
        /app/.envs/clip-checkpoints \
        /app/.envs/tokenizers \
        /app/logs \
        /tmp/gallery-worker

EXPOSE 8790

HEALTHCHECK --interval=15s --timeout=5s --retries=6 --start-period=25s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8790/health', timeout=3)"]

ENTRYPOINT ["python", "/app/scripts/docker_worker_entrypoint.py"]
CMD []
