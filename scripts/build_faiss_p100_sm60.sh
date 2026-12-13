#!/usr/bin/env bash
# PURPOSE: Build an isolated Faiss GPU Python environment with native Tesla P100 sm_60 kernels.
# WHEN: Prebuilt Faiss reports CUDA 209 on Pascal P100 hardware.
# MAINTAIN: Keep the build pinned, isolated, and reproducible; verify toolchain inputs before compiling.
# DO NOT: Modify the existing aismart environment or delete previous build artifacts.
set -euo pipefail

CONDA_ROOT="${CONDA_ROOT:-/home/user/miniconda3}"
ENV_NAME="${ENV_NAME:-aismart-p100}"
WORK_ROOT="${WORK_ROOT:-/home/user/gallery-face-cluster/faiss-sm60}"
CUDA_ROOT="${CUDA_ROOT:-}"
FAISS_TAG="${FAISS_TAG:-v1.10.0}"
BUILD_JOBS="${BUILD_JOBS:-24}"
ENV_PREFIX="$CONDA_ROOT/envs/$ENV_NAME"
SOURCE_DIR="$WORK_ROOT/source-archive-${FAISS_TAG#v}"
SOURCE_ARCHIVE="$WORK_ROOT/faiss-${FAISS_TAG#v}.tar.gz"
BUILD_DIR="$WORK_ROOT/build"
WHEEL_DIR="$WORK_ROOT/wheels"

source "$CONDA_ROOT/etc/profile.d/conda.sh"

if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  conda create -y -n "$ENV_NAME" -c nvidia/label/cuda-12.0.0 -c conda-forge \
    python=3.11 numpy=1.26 scipy cmake ninja swig=4.1 \
    gcc_linux-64=11 gxx_linux-64=11 openblas-devel pip setuptools wheel \
    cuda-toolkit=12.0
fi
set +u
conda activate "$ENV_NAME"
set -u

if [[ ! -f "$ENV_PREFIX/include/cuda_runtime.h" ]]; then
  set +u
  conda install -y -n "$ENV_NAME" \
    -c nvidia/label/cuda-12.0.0 -c conda-forge cuda-toolkit=12.0
  set -u
fi
if [[ -z "$CUDA_ROOT" && -x "$ENV_PREFIX/bin/nvcc" \
      && -f "$ENV_PREFIX/include/cuda_runtime.h" ]]; then
  CUDA_ROOT="$ENV_PREFIX"
fi
if [[ -z "$CUDA_ROOT" ]]; then
  NVCC_PATH="$(command -v nvcc || true)"
  if [[ -z "$NVCC_PATH" ]]; then
    echo "CUDA nvcc is not available on PATH" >&2
    exit 2
  fi
  CUDA_ROOT="$(dirname "$(dirname "$NVCC_PATH")")"
fi
if [[ ! -x "$CUDA_ROOT/bin/nvcc" ]]; then
  echo "CUDA nvcc is missing at $CUDA_ROOT/bin/nvcc" >&2
  exit 2
fi
if ! "$CUDA_ROOT/bin/nvcc" --list-gpu-code | grep -qx 'sm_60'; then
  echo "Selected CUDA toolkit cannot generate sm_60" >&2
  exit 2
fi

if [[ ! -f "$SOURCE_DIR/CMakeLists.txt" ]]; then
  mkdir -p "$WORK_ROOT"
  if [[ ! -f "$SOURCE_ARCHIVE" ]]; then
    curl --fail --location --http1.1 \
      "https://codeload.github.com/facebookresearch/faiss/tar.gz/refs/tags/$FAISS_TAG" \
      --output "$SOURCE_ARCHIVE"
  fi
  mkdir -p "$SOURCE_DIR"
  tar -xzf "$SOURCE_ARCHIVE" --strip-components=1 -C "$SOURCE_DIR"
fi

mkdir -p "$BUILD_DIR" "$WHEEL_DIR"
export CC="${CC:-$ENV_PREFIX/bin/x86_64-conda-linux-gnu-cc}"
export CXX="${CXX:-$ENV_PREFIX/bin/x86_64-conda-linux-gnu-c++}"
export CUDAHOSTCXX="$CXX"

cmake -S "$SOURCE_DIR" -B "$BUILD_DIR" -G Ninja \
  -DFAISS_ENABLE_GPU=ON \
  -DFAISS_ENABLE_CUVS=OFF \
  -DFAISS_ENABLE_PYTHON=ON \
  -DBUILD_TESTING=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_C_COMPILER="$CC" \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
  -DPython_EXECUTABLE="$ENV_PREFIX/bin/python" \
  -DFAISS_OPT_LEVEL=generic \
  -DBLA_VENDOR=OpenBLAS \
  -DCMAKE_PREFIX_PATH="$ENV_PREFIX"

cmake --build "$BUILD_DIR" --target swigfaiss -j "$BUILD_JOBS"
(
  cd "$BUILD_DIR/faiss/python"
  python setup.py bdist_wheel --dist-dir "$WHEEL_DIR"
)
wheel_files=("$WHEEL_DIR"/faiss*.whl)
if [[ ! -f "${wheel_files[0]}" ]]; then
  echo "Faiss Python wheel was not produced" >&2
  exit 2
fi
python -m pip install --no-deps --force-reinstall "${wheel_files[0]}"

python - <<'PY'
import faiss
print("faiss_version=%s" % faiss.__version__)
print("compile_options=%s" % faiss.get_compile_options())
print("gpu_count=%s" % faiss.get_num_gpus())
PY

echo "FAISS_SM60_BUILD_READY=$ENV_PREFIX"
