# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.0.1-devel-ubuntu22.04 AS faiss-build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake ninja-build g++ libopenblas-dev python3 python3-dev python3-pip swig \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir cmake==3.31.6 numpy==1.26.4 cython==3.0.12
WORKDIR /src
ADD --checksum=sha256:65b5493d6b8cb992f104677cab255a9b71ef1e1d2ea3b1500dc995c68b429949 \
    https://codeload.github.com/facebookresearch/faiss/tar.gz/refs/tags/v1.10.0 /tmp/faiss.tar.gz
RUN mkdir -p /src/faiss \
    && tar -xzf /tmp/faiss.tar.gz --strip-components=1 -C /src/faiss
RUN cmake -S /src/faiss -B /src/faiss/build -G Ninja \
    -DFAISS_ENABLE_GPU=ON -DFAISS_ENABLE_PYTHON=ON -DFAISS_ENABLE_C_API=OFF \
    -DFAISS_ENABLE_TESTS=OFF -DFAISS_ENABLE_CUVS=OFF -DBUILD_SHARED_LIBS=ON \
    -DFAISS_ENABLE_EXTRAS=OFF -DBUILD_TESTING=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60 \
    -DPython_EXECUTABLE=/usr/bin/python3
RUN cmake --build /src/faiss/build --target swigfaiss -j2 \
    && python3 -m pip wheel --no-deps --wheel-dir /wheels /src/faiss/build/faiss/python \
    && python3 -m pip wheel --no-deps --wheel-dir /wheels insightface==0.7.3

FROM nvidia/cuda:12.0.1-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    AISMART_WORKER_DATA_DIR=/data/jobs
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip libopenblas0 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system gallery && useradd --system --gid gallery --home /app gallery
WORKDIR /app
COPY requirements/worker-cuda12-legacy.txt /app/requirements.txt
COPY --from=faiss-build /wheels /wheels
RUN python3 -m pip install --no-cache-dir -r /app/requirements.txt /wheels/*.whl
COPY worker_app.py /app/worker_app.py
COPY services/ /app/services/
COPY scripts/face_cluster_p100_worker.py /app/scripts/face_cluster_p100_worker.py
RUN mkdir -p /data/jobs /data/models && chown -R gallery:gallery /app /data
USER gallery
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=3)"
CMD ["python3", "-m", "uvicorn", "worker_app:app", "--host", "0.0.0.0", "--port", "8787", "--workers", "1"]
