# syntax=docker/dockerfile:1.7
# PURPOSE: Publish one CUDA 12 Worker image for Pascal through Hopper NVIDIA GPUs.
# WHEN: Deploy Gallery GPU face inference and FAISS clustering without model-specific image selection.
# MAINTAIN: Keep CUDA/cuDNN bases aligned and preserve the complete Faiss fat-binary architecture list.
# DO NOT: Add CPU-only fallbacks, unverified remote sources, or a second Torch/cuDNN installation.
FROM scratch AS universal-wheelhouse
COPY wheelhouse/universal/ /wheelhouse/

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel AS faiss-build

ARG FAISS_CUDA_ARCHITECTURES="60-real;61-real;70-real;75-real;80-real;86-real;89-real;90-real;90-virtual"
ENV DEBIAN_FRONTEND=noninteractive
COPY --chmod=755 scripts/fetch_verified_with_resume.sh /usr/local/bin/fetch_verified_with_resume.sh
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl ninja-build g++ libopenblas-dev swig \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,from=universal-wheelhouse,source=/wheelhouse,target=/wheelhouse,readonly \
    --mount=type=bind,source=.,target=/build-context,readonly \
    python /build-context/scripts/verify_universal_wheelhouse.py \
        --manifest /build-context/requirements/universal-wheelhouse.json \
        --wheelhouse /wheelhouse \
    && python -m pip install --no-index --no-deps \
        /wheelhouse/cmake-3.31.6-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
        /wheelhouse/numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
        /wheelhouse/Cython-3.0.12-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
RUN python -c "import sys; assert sys.version_info[:2] == (3, 11), sys.version"
COPY --chmod=755 scripts/fetch_verified_with_resume.sh /usr/local/bin/fetch_verified_with_resume.sh
RUN --mount=type=cache,id=gallery-ort-wheel,target=/var/cache/gallery-downloads,sharing=locked \
    /usr/local/bin/fetch_verified_with_resume.sh \
        https://files.pythonhosted.org/packages/9f/13/e080d758f2b60f71abe518c707135fb121d6a3019e0761ead89b5283ac3d/onnxruntime_gpu-1.24.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
        c2a698659271c28220b3f56fe9b63f70eae3b3c36afa544201bf750b929a36dc \
        /var/cache/gallery-downloads/onnxruntime_gpu-1.24.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.partial \
        /wheels/onnxruntime_gpu-1.24.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
WORKDIR /src
ADD --checksum=sha256:65b5493d6b8cb992f104677cab255a9b71ef1e1d2ea3b1500dc995c68b429949 \
    https://codeload.github.com/facebookresearch/faiss/tar.gz/refs/tags/v1.10.0 /tmp/faiss.tar.gz
ADD --checksum=sha256:f191f719612ebb37018f41936814500544cd0f86e6fcd676c023f354c668ddf7 \
    https://files.pythonhosted.org/packages/0b/8d/0f4af90999ca96cf8cb846eb5ae27c5ef5b390f9c090dd19e4fa76364c13/insightface-0.7.3.tar.gz /tmp/insightface.tar.gz
RUN mkdir -p /src/faiss \
    && tar -xzf /tmp/faiss.tar.gz --strip-components=1 -C /src/faiss
RUN cmake -S /src/faiss -B /src/faiss/build -G Ninja \
    -DFAISS_ENABLE_GPU=ON -DFAISS_ENABLE_PYTHON=ON -DFAISS_ENABLE_C_API=OFF \
    -DFAISS_ENABLE_TESTS=OFF -DFAISS_ENABLE_CUVS=OFF -DBUILD_SHARED_LIBS=ON \
    -DFAISS_ENABLE_EXTRAS=OFF -DBUILD_TESTING=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${FAISS_CUDA_ARCHITECTURES}" \
    -DPython_EXECUTABLE=/opt/conda/bin/python
RUN cmake --build /src/faiss/build --target swigfaiss -j2 \
    && python -m pip wheel --no-deps --wheel-dir /wheels /src/faiss/build/faiss/python \
    && python -m pip wheel --no-deps --wheel-dir /wheels /tmp/insightface.tar.gz
RUN install -D -m 0755 /src/faiss/build/faiss/libfaiss.so \
        /runtime-libs/libfaiss.so \
    && install -D -m 0755 \
        /src/faiss/build/faiss/python/libfaiss_python_callbacks.so \
        /runtime-libs/libfaiss_python_callbacks.so

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ARG GALLERY_SOURCE_COMMIT=unknown
ARG GALLERY_PROTOCOL_VERSION=1.2
ARG GALLERY_REQUIREMENTS_SHA256=unknown
LABEL org.opencontainers.image.title="gallery-worker-nvidia" \
    org.opencontainers.image.revision="${GALLERY_SOURCE_COMMIT}" \
    io.gallery.worker.protocol="${GALLERY_PROTOCOL_VERSION}" \
    io.gallery.worker.requirements-sha256="${GALLERY_REQUIREMENTS_SHA256}"
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    AISMART_WORKER_DATA_DIR=/data/jobs \
    AISMART_FACE_MODEL_ROOT=/data/models \
    AISMART_GPU_MODEL_ROOT=/data/models \
    AISMART_SEARCH_EXECUTION_BATCH=8 \
    AISMART_WD_EXECUTION_BATCH=32 \
    AISMART_RAM_EXECUTION_BATCH=64
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas0 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 gallery \
    && useradd --uid 10001 --gid gallery --home /app --no-create-home \
        --shell /usr/sbin/nologin gallery
RUN python -c "import sys; assert sys.version_info[:2] == (3, 11), sys.version"
WORKDIR /app
COPY requirements/worker-cuda12-universal.txt /app/requirements.txt
COPY --from=faiss-build /wheels /wheels
COPY --from=faiss-build /runtime-libs/ /usr/local/lib/
ADD --checksum=sha256:410383c9b6870946b24d52244601ee7fa2f1fc2df1e55e51bffc8dfc8062853d \
    https://files.pythonhosted.org/packages/35/7a/04ed14520b794923786ce28fd0516e3776d517f9fbd030d8d361e7eb71e1/stringzilla-4.0.14-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.manylinux_2_28_x86_64.whl \
    /wheels/stringzilla-4.0.14-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.manylinux_2_28_x86_64.whl
ADD --checksum=sha256:7c0b9ecc246efc5b6bf470d6ce93ad63ab02d7dadd2f45334ac7a0ce6e391314 \
    https://github.com/xinyu1205/recognize-anything/archive/7cb804a8609e9f4b1a50b7f31436d2df40bb9481.tar.gz \
    /wheels/recognize-anything.tar.gz
RUN --mount=type=bind,from=universal-wheelhouse,source=/wheelhouse,target=/wheelhouse,readonly \
    --mount=type=bind,source=.,target=/build-context,readonly \
    --mount=type=cache,id=gallery-runtime-pip,target=/root/.cache/pip,sharing=locked \
    python /build-context/scripts/verify_universal_wheelhouse.py \
        --manifest /build-context/requirements/universal-wheelhouse.json \
        --wheelhouse /wheelhouse \
    && python -m pip install --retries 10 --timeout 120 \
        -r /app/requirements.txt /wheels/*.whl \
        /wheelhouse/numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
        /wheelhouse/opencv_python_headless-4.11.0.86-cp37-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
        /wheelhouse/onnx-1.22.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
        /wheelhouse/ml_dtypes-0.5.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
    && python -m pip install --no-cache-dir --no-deps /wheels/recognize-anything.tar.gz
COPY worker_app.py /app/worker_app.py
COPY gpu_worker_runtime.py /app/gpu_worker_runtime.py
COPY services/ /app/services/
COPY scripts/face_cluster_p100_worker.py /app/scripts/face_cluster_p100_worker.py
COPY scripts/container_secret_entrypoint.py /app/scripts/container_secret_entrypoint.py
RUN mkdir -p /data/jobs /data/models && chown -R gallery:gallery /app /data
USER gallery
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os,ssl,urllib.request; tls=bool(os.environ.get('AISMART_WORKER_TLS_CERT_FILE')); context=ssl.create_default_context(cafile=os.environ.get('AISMART_WORKER_CONTROLLER_CA_FILE', '/run/secrets/controller_ca')) if tls else None; tls and setattr(context, 'check_hostname', False); urllib.request.urlopen('https://127.0.0.1:8787/health' if tls else 'http://127.0.0.1:8787/health', context=context, timeout=8)"
ENTRYPOINT ["python", "/app/scripts/container_secret_entrypoint.py"]
CMD ["python", "worker_app.py"]
