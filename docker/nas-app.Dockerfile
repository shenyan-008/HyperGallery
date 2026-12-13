# PURPOSE: Ultra-lightweight CPU-only Gallery Controller image for weak Synology / QNAP / home NAS hosts.
# WHEN: Running AISmart Gallery on a NAS that offloads thumbnails, colors, transcoding, and AI to a remote PC Worker.
# MAINTAIN: Never bundle PyTorch/CUDA weights; keep source mounts read-only and default to remote_only protection.
FROM python:3.11-slim

ARG APT_MIRROR=""
ARG PIP_INDEX_URL=""
ARG GALLERY_APP_VERSION=nas-universal-compute
ARG GALLERY_APP_REVISION=unknown

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AISMART_APP_CPU_ONLY=1 \
    AISMART_REMOTE_COMPUTE_MODE=remote_only \
    AISMART_ALLOW_LAN_HTTP_WORKERS=1 \
    AISMART_LOCAL_SCENE_BACKEND=onnx \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5

RUN groupadd --system --gid 10001 gallery \
    && useradd --system --uid 10001 --gid gallery --home /app gallery

WORKDIR /app

RUN set -eux; \
    APT_DIRECT_OPTS=""; \
    if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|http://deb.debian.org|http://${APT_MIRROR}|g; s|http://security.debian.org|http://${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list 2>/dev/null || true; \
        APT_DIRECT_OPTS="-o Acquire::http::Proxy=false -o Acquire::https::Proxy=false"; \
    fi; \
    apt-get ${APT_DIRECT_OPTS} update && apt-get ${APT_DIRECT_OPTS} install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/nas-controller.txt /app/requirements/nas-controller.txt
RUN if [ -n "$PIP_INDEX_URL" ]; then \
        pip install --no-cache-dir -i "$PIP_INDEX_URL" -r /app/requirements/nas-controller.txt; \
    else \
        pip install --no-cache-dir -r /app/requirements/nas-controller.txt; \
    fi

LABEL org.opencontainers.image.title="aismart-gallery-nas" \
      org.opencontainers.image.version="${GALLERY_APP_VERSION}" \
      org.opencontainers.image.revision="${GALLERY_APP_REVISION}"

COPY app.py cli.py config.py worker_app.py api.json /app/
COPY config/ /app/config/
COPY deploy/ /app/deploy/
COPY models/ /app/models/
COPY routes/ /app/routes/
COPY scripts/ /app/scripts/
COPY services/ /app/services/
COPY static/ /app/static/
COPY templates/ /app/templates/

RUN mkdir -p /app/logs /data /library && chown -R gallery:gallery /app /data

USER gallery
EXPOSE 37424

HEALTHCHECK --interval=15s --timeout=5s --retries=6 --start-period=20s \
    CMD ["python", "/app/scripts/app_healthcheck.py"]

ENTRYPOINT ["python", "/app/scripts/container_secret_entrypoint.py"]
CMD ["python", "cli.py", "serve", "--host", "0.0.0.0", "--port", "37424", "--no-open"]
