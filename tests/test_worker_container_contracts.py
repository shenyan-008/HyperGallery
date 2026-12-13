# PURPOSE: Keep the published CPU, legacy CUDA, and universal NVIDIA worker images reproducible.
# WHEN: Worker Dockerfiles, CUDA bases, or dependency pins change.
# MAINTAIN: Assert architecture and supply-chain boundaries without building images.
# DO NOT: Access a registry, GPU, production data, or credentials.
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_modern_cuda_worker_uses_prebuilt_torch_runtime():
    dockerfile = (ROOT / "docker" / "worker-cuda12-modern.Dockerfile").read_text("utf-8")
    requirements = (ROOT / "requirements" / "worker-cuda12-modern.txt").read_text("utf-8")
    assert "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime" in dockerfile
    assert "faiss-gpu-cu12==1.11.0" in requirements
    assert "torch==" not in requirements


def test_legacy_cuda_worker_is_pinned_to_sm60_and_checksummed_source():
    dockerfile = (ROOT / "docker" / "worker-cuda12-legacy.Dockerfile").read_text("utf-8")
    requirements = (ROOT / "requirements" / "worker-cuda12-legacy.txt").read_text("utf-8")
    assert "CMAKE_CUDA_ARCHITECTURES=60" in dockerfile
    assert "FAISS_ENABLE_EXTRAS=OFF" in dockerfile
    assert "BUILD_TESTING=OFF" in dockerfile
    assert "cmake==3.31.6" in dockerfile
    assert "ADD --checksum=sha256:" in dockerfile
    assert "refs/tags/v1.10.0" in dockerfile
    assert "git clone" not in dockerfile
    assert "torch==" not in requirements


def test_universal_nvidia_worker_has_complete_gpu_runtime_contract():
    dockerfile = (ROOT / "docker" / "worker-cuda12-universal.Dockerfile").read_text("utf-8")
    requirements = (ROOT / "requirements" / "worker-cuda12-universal.txt").read_text("utf-8")

    assert "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel" in dockerfile
    assert "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime" in dockerfile
    assert 'org.opencontainers.image.title="gallery-worker-nvidia"' in dockerfile
    assert "refs/tags/v1.10.0" in dockerfile
    assert "ADD --checksum=sha256:65b5493d" in dockerfile
    assert "c2a698659271c28220b3f56fe9b63f70eae3b3c36afa544201bf750b929a36dc" in dockerfile
    assert "onnxruntime_gpu-1.24.4-cp311-cp311-manylinux" in dockerfile
    assert "ADD --checksum=sha256:410383c9b6870946" in dockerfile
    assert "stringzilla-4.0.14-cp311-cp311-manylinux" in dockerfile
    assert "git clone" not in dockerfile
    assert (
        'FAISS_CUDA_ARCHITECTURES="60-real;61-real;70-real;75-real;80-real;'
        '86-real;89-real;90-real;90-virtual"'
    ) in dockerfile
    assert "FAISS_ENABLE_GPU=ON" in dockerfile
    assert "FAISS_ENABLE_CUVS=OFF" in dockerfile
    assert "FAISS_ENABLE_EXTRAS=OFF" in dockerfile
    assert "BUILD_TESTING=OFF" in dockerfile
    assert "NVIDIA_VISIBLE_DEVICES=all" in dockerfile
    assert "NVIDIA_DRIVER_CAPABILITIES=compute,utility" in dockerfile
    assert "ARG GALLERY_SOURCE_COMMIT=unknown" in dockerfile
    assert "ARG GALLERY_PROTOCOL_VERSION=1.2" in dockerfile
    assert "ARG GALLERY_REQUIREMENTS_SHA256=unknown" in dockerfile
    assert 'org.opencontainers.image.revision="${GALLERY_SOURCE_COMMIT}"' in dockerfile
    assert 'io.gallery.worker.protocol="${GALLERY_PROTOCOL_VERSION}"' in dockerfile
    assert (
        'io.gallery.worker.requirements-sha256="${GALLERY_REQUIREMENTS_SHA256}"'
        in dockerfile
    )
    assert "COPY gpu_worker_runtime.py /app/gpu_worker_runtime.py" in dockerfile
    assert "recognize-anything/archive/7cb804a8609e9f4b1a50b7f31436d2df40bb9481.tar.gz" in dockerfile
    assert "groupadd --gid 10001 gallery" in dockerfile
    assert "useradd --uid 10001 --gid gallery" in dockerfile
    assert "USER gallery" in dockerfile
    assert "http://127.0.0.1:8787/health" in dockerfile
    assert "http://127.0.0.1:8787/ready" not in dockerfile

    required_dependencies = {
        "fastapi==0.115.14",
        "uvicorn==0.34.3",
        "numpy==1.26.4",
        "scipy==1.16.3",
        "onnxruntime-gpu==1.24.4",
        "insightface==0.7.3",
        "opencv-python-headless==4.11.0.86",
        "pillow==11.3.0",
        "stringzilla==4.0.14",
        "transformers==4.57.6",
        "timm==1.0.28",
        "fairscale==0.4.4",
    }
    assert required_dependencies.issubset(set(requirements.splitlines()))
    assert "faiss-gpu" not in requirements
    assert "faiss-cpu" not in requirements
    assert "torch==" not in requirements
    assert "nvidia-cudnn" not in requirements


def test_universal_worker_retries_and_checksums_onnx_runtime_wheel():
    dockerfile = (ROOT / "docker" / "worker-cuda12-universal.Dockerfile").read_text("utf-8")
    build_stage, runtime_stage = dockerfile.split(
        "\nFROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime\n", maxsplit=1
    )
    wheel_name = (
        "onnxruntime_gpu-1.24.4-cp311-cp311-manylinux_2_27_x86_64."
        "manylinux_2_28_x86_64.whl"
    )
    wheel_url = "https://files.pythonhosted.org/packages/9f/13/e080d758f2b60f71abe518c707135fb121d6a3019e0761ead89b5283ac3d/"
    wheel_checksum = "c2a698659271c28220b3f56fe9b63f70eae3b3c36afa544201bf750b929a36dc"
    wheel_download = f"{wheel_url}{wheel_name}"
    script_name = "fetch_verified_with_resume.sh"
    cache_partial = f"/var/cache/gallery-downloads/{wheel_name}.partial"
    expected_copy = f"COPY --chmod=755 scripts/{script_name} /usr/local/bin/{script_name}"
    expected_run = (
        "RUN --mount=type=cache,id=gallery-ort-wheel,target=/var/cache/gallery-downloads,sharing=locked \\\n"
        f"    /usr/local/bin/{script_name} \\\n"
        f"        {wheel_download} \\\n"
        f"        {wheel_checksum} \\\n"
        f"        {cache_partial} \\\n"
        f"        /wheels/{wheel_name}"
    )

    add_instructions = re.findall(r"(?m)^ADD\b(?:[^\n]*\\\n)*[^\n]*$", dockerfile)
    assert all(wheel_download not in instruction for instruction in add_instructions)
    assert expected_copy in build_stage
    assert expected_run in build_stage
    assert build_stage.index(expected_run) < build_stage.index("RUN cmake --build")
    assert "--retry" not in build_stage
    assert "curl " not in runtime_stage
    assert script_name not in runtime_stage
    assert "COPY --from=faiss-build /wheels /wheels" in runtime_stage


def test_universal_worker_uses_verified_build_wheels_and_caches_runtime_downloads():
    dockerfile = (ROOT / "docker" / "worker-cuda12-universal.Dockerfile").read_text("utf-8")
    build_stage, runtime_stage = dockerfile.split(
        "\nFROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime\n", maxsplit=1
    )

    verified_build_wheels = {
        "cmake-3.31.6-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
            "https://files.pythonhosted.org/packages/59/e8/096984b89133681533650b9078c5ed1c5c9b534e869b5487f22d4de1935c/",
            "1c8b05df0602365da91ee6a3336fe57525b137706c4ab5675498f662ae1dbcec",
        ),
        "numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
            "https://files.pythonhosted.org/packages/3a/d0/edc009c27b406c4f9cbc79274d6e46d634d139075492ad055e3d68445925/",
            "666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5",
        ),
        "Cython-3.0.12-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
            "https://files.pythonhosted.org/packages/6b/7f/c57791ba6a1c934b6f1ab51371e894e3b4bfde0bc35e50046c8754a9d215/",
            "563de1728c8e48869d2380a1b76bbc1b1b1d01aba948480d68c1d05e52d20c92",
        ),
    }
    assert "id=gallery-build-wheels,target=/var/cache/gallery-build-wheels,sharing=locked" in build_stage
    for wheel_name, (url_prefix, checksum) in verified_build_wheels.items():
        wheel_url = f"{url_prefix}{wheel_name}"
        assert wheel_url in build_stage
        assert checksum in build_stage
        assert f"/var/cache/gallery-build-wheels/{wheel_name}.partial" in build_stage
        assert f"/build-wheels/{wheel_name}" in build_stage
        assert all(
            wheel_url not in instruction
            for instruction in re.findall(r"(?m)^ADD\b(?:[^\n]*\\\n)*[^\n]*$", dockerfile)
        )
    assert "python -m pip install --no-index /build-wheels/*.whl" in build_stage
    assert "id=gallery-pip-faiss" not in build_stage
    assert "id=gallery-pip-runtime-v2,target=/root/.cache/pip,sharing=locked" in runtime_stage
    assert runtime_stage.count("--timeout 600 --retries 10") == 2
    assert "--no-cache-dir" not in dockerfile


def test_universal_worker_copies_faiss_shared_libraries_into_runtime():
    dockerfile = (ROOT / "docker" / "worker-cuda12-universal.Dockerfile").read_text("utf-8")
    build_stage, runtime_stage = dockerfile.split(
        "\nFROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime\n", maxsplit=1
    )
    normalized_build_stage = " ".join(build_stage.replace("\\", "").split())

    assert (
        "install -D -m 0755 /src/faiss/build/faiss/libfaiss.so "
        "/runtime-libs/libfaiss.so"
    ) in normalized_build_stage
    assert (
        "install -D -m 0755 "
        "/src/faiss/build/faiss/python/libfaiss_python_callbacks.so "
        "/runtime-libs/libfaiss_python_callbacks.so"
    ) in normalized_build_stage
    assert "COPY --from=faiss-build /runtime-libs/ /usr/local/lib/" in runtime_stage
    assert (
        "LD_LIBRARY_PATH=/usr/local/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
        in runtime_stage
    )
