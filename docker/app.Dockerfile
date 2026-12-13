# syntax=docker/dockerfile:1.7
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AISMART_APP_CPU_ONLY=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=5
RUN groupadd --system --gid 10001 gallery && useradd --system --uid 10001 --gid gallery --home /app gallery
RUN apt-get update && apt-get install -y --no-install-recommends libvips42 libgomp1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements/app.txt /app/requirements/app.txt
ADD --checksum=sha256:b727414169a36b7d524c1c3e31839a521725078d7b2ff038656844266160a992 \
    https://files.pythonhosted.org/packages/0c/c3/44f3fbbfa403ea2a7c779186dc20772604442dde72947e7d01069cbe98e3/pycparser-3.0-py3-none-any.whl \
    /tmp/pycparser-3.0-py3-none-any.whl
RUN pip install --no-cache-dir /tmp/pycparser-3.0-py3-none-any.whl \
    && pip install --no-cache-dir -r /app/requirements/app.txt
ARG GALLERY_APP_VERSION=development
ARG GALLERY_APP_REVISION=unknown
LABEL org.opencontainers.image.title="gallery-app" \
      org.opencontainers.image.version="${GALLERY_APP_VERSION}" \
      org.opencontainers.image.revision="${GALLERY_APP_REVISION}"
COPY . /app
RUN chown -R gallery:gallery /app
USER gallery
EXPOSE 37423
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD ["python", "/app/scripts/app_healthcheck.py"]
ENTRYPOINT ["python", "/app/scripts/container_secret_entrypoint.py"]
CMD ["python", "cli.py", "serve", "--host", "0.0.0.0", "--port", "37423", "--no-open"]
