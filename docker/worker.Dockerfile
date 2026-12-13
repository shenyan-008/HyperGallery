# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}
ARG WORKER_REQUIREMENTS=requirements/worker-cpu.txt
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AISMART_WORKER_DATA_DIR=/data/jobs
RUN groupadd --system gallery && useradd --system --gid gallery --home /app gallery
WORKDIR /app
COPY requirements /app/requirements
RUN pip install --no-cache-dir -r /app/${WORKER_REQUIREMENTS}
COPY worker_app.py /app/worker_app.py
COPY services/ /app/services/
COPY scripts/face_cluster_p100_worker.py /app/scripts/face_cluster_p100_worker.py
RUN mkdir -p /data/jobs && chown -R gallery:gallery /app /data
USER gallery
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=3)"
CMD ["uvicorn", "worker_app:app", "--host", "0.0.0.0", "--port", "8787", "--workers", "1"]
