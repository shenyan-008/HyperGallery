# syntax=docker/dockerfile:1.7
# PyTorch is supplied by the versioned CUDA runtime image; the worker requirements
# intentionally do not download a second copy of the 900+ MB framework wheel.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AISMART_WORKER_DATA_DIR=/data/jobs
RUN groupadd --system gallery && useradd --system --gid gallery --home /app gallery
WORKDIR /app
COPY requirements/worker-cuda12-modern.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt
COPY worker_app.py /app/worker_app.py
COPY services/ /app/services/
COPY scripts/face_cluster_p100_worker.py /app/scripts/face_cluster_p100_worker.py
RUN mkdir -p /data/jobs && chown -R gallery:gallery /app /data
USER gallery
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=3)"
CMD ["python", "-m", "uvicorn", "worker_app:app", "--host", "0.0.0.0", "--port", "8787", "--workers", "1"]
