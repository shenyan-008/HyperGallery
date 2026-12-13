#!/usr/bin/env bash
# PURPOSE: Build a checksummed Faiss GPU wheel with CUDA compute capability 6.0.
# WHEN: Run inside a Python environment on a P100-class Linux worker or build host.
# MAINTAIN: Keep the Faiss tag, source checksum, and CUDA architecture explicit.
# DO NOT: Delete prior builds, install the wheel, or touch Gallery data.
set -euo pipefail

faiss_url="https://codeload.github.com/facebookresearch/faiss/tar.gz/refs/tags/v1.10.0"
faiss_sha256="65b5493d6b8cb992f104677cab255a9b71ef1e1d2ea3b1500dc995c68b429949"
work_root="${GALLERY_FAISS_BUILD_ROOT:-${HOME}/gallery-face-worker/faiss-sm60-v1.10.0}"
archive="${work_root}/faiss-v1.10.0.tar.gz"
source_root="${work_root}/source"
build_root="${work_root}/build-gcc12-minimal"
wheel_root="${work_root}/wheelhouse"

for command in curl sha256sum cmake swig g++ python; do
  command -v "${command}" >/dev/null 2>&1 || {
    echo "missing build prerequisite: ${command}" >&2
    exit 2
  }
done
command -v nvcc >/dev/null 2>&1 || {
  echo "missing CUDA compiler: nvcc" >&2
  exit 2
}

mkdir -p "${work_root}" "${wheel_root}"
if [[ ! -f "${archive}" ]]; then
  partial="${archive}.partial"
  curl --fail --location --continue-at - --output "${partial}" "${faiss_url}"
  echo "${faiss_sha256}  ${partial}" | sha256sum --check --status
  mv "${partial}" "${archive}"
fi
echo "${faiss_sha256}  ${archive}" | sha256sum --check --status

if [[ ! -f "${source_root}/CMakeLists.txt" ]]; then
  source_partial="${source_root}.partial"
  mkdir -p "${source_partial}"
  tar -xzf "${archive}" --strip-components=1 -C "${source_partial}"
  if [[ -e "${source_root}" ]]; then
    echo "refusing to replace incomplete source directory: ${source_root}" >&2
    exit 3
  fi
  mv "${source_partial}" "${source_root}"
fi

cmake -S "${source_root}" -B "${build_root}" \
  -DFAISS_ENABLE_GPU=ON \
  -DFAISS_ENABLE_PYTHON=ON \
  -DFAISS_ENABLE_C_API=OFF \
  -DFAISS_ENABLE_TESTS=OFF \
  -DFAISS_ENABLE_EXTRAS=OFF \
  -DBUILD_TESTING=OFF \
  -DFAISS_ENABLE_CUVS=OFF \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-12 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_PREFIX_PATH="${CONDA_PREFIX:-}" \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build "${build_root}" --target swigfaiss -j"${GALLERY_FAISS_BUILD_JOBS:-2}"
python -m pip wheel --no-deps --wheel-dir "${wheel_root}" "${build_root}/faiss/python"

wheel_count="$(find "${wheel_root}" -maxdepth 1 -type f -name '*.whl' | wc -l)"
if [[ "${wheel_count}" -ne 1 ]]; then
  echo "expected exactly one Faiss wheel, found ${wheel_count}" >&2
  exit 4
fi
sha256sum "${wheel_root}"/*.whl
