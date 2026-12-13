# PURPOSE: Test the local verified universal Docker wheelhouse without network or Docker.
# WHEN: The universal Worker dependency staging protocol or local deployment changes.
# MAINTAIN: Exercise independent curl resume, safe publication, and static build wiring.
# DO NOT: Access a registry, user data, credentials, or the actual network.
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "requirements" / "universal-wheelhouse.json"
SCRIPT = ROOT / "scripts" / "prepare_universal_wheelhouse.ps1"


EXPECTED = {
    "cmake-3.31.6-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
        "https://files.pythonhosted.org/packages/59/e8/096984b89133681533650b9078c5ed1c5c9b534e869b5487f22d4de1935c/"
        "cmake-3.31.6-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "1c8b05df0602365da91ee6a3336fe57525b137706c4ab5675498f662ae1dbcec",
        27800904,
    ),
    "Cython-3.0.12-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
        "https://files.pythonhosted.org/packages/6b/7f/c57791ba6a1c934b6f1ab51371e894e3b4bfde0bc35e50046c8754a9d215/"
        "Cython-3.0.12-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "563de1728c8e48869d2380a1b76bbc1b1b1d01aba948480d68c1d05e52d20c92",
        3597874,
    ),
    "numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
        "https://files.pythonhosted.org/packages/3a/d0/edc009c27b406c4f9cbc79274d6e46d634d139075492ad055e3d68445925/"
        "numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5",
        18252005,
    ),
    "opencv_python_headless-4.11.0.86-cp37-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
        "https://files.pythonhosted.org/packages/dd/5c/c139a7876099916879609372bfa513b7f1257f7f1a908b0bdc1c2328241b/"
        "opencv_python_headless-4.11.0.86-cp37-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "0e0a27c19dd1f40ddff94976cfe43066fbbe9dfbb2ec1907d66c19caef42a57b",
        49969856,
    ),
    "onnx-1.22.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl": (
        "https://files.pythonhosted.org/packages/2b/a0/c9d9d56ceadb1c0a90a7cbec5a0510520ab6538938944fa84548e4b5b054/"
        "onnx-1.22.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "1d0a2bdb15eb2b3cb65c438f3423d9620d14fdce32f92380e6bb1b2e09568ef5",
        19110720,
    ),
    "ml_dtypes-0.5.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl": (
        "https://files.pythonhosted.org/packages/a9/80/19189ea605017473660e43762dc853d2797984b3c7bf30ce656099add30c/"
        "ml_dtypes-0.5.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "19b9a53598f21e453ea2fbda8aa783c20faff8e1eeb0d7ab899309a0053f1483",
        5034975,
    ),
}


def test_universal_wheelhouse_manifest_locks_exactly_six_artifacts():
    source = MANIFEST.read_text("utf-8")
    assert source.splitlines()[0].startswith('{"PURPOSE":')
    manifest = json.loads(source)
    assert set(manifest) == {"PURPOSE", "artifacts"}
    assert len(manifest["artifacts"]) == 6
    actual = {
        item["filename"]: (item["url"], item["sha256"], item["size"])
        for item in manifest["artifacts"]
    }
    assert actual == EXPECTED


def test_prepare_script_has_bounded_proxy_free_resumable_contract():
    source = SCRIPT.read_text("utf-8")
    assert "[string]$CurlExecutable" in source
    assert "for ($attempt = 1; $attempt -le 5; $attempt++)" in source
    for option in ("--fail", "--location", "--continue-at", "--connect-timeout", "--max-time"):
        assert option in source
    assert "--retry" not in source
    assert "HTTP_PROXY" not in source
    assert "HTTPS_PROXY" not in source
    assert "Get-FileHash" in source
    assert "Move-Item" in source
    assert ".wheelhouse.lock" in source
    assert "[System.IO.FileShare]::None" in source
    assert "gitdir:" not in source


def test_docker_uses_staged_wheelhouse_scratch_stage_for_offline_pip_installs():
    dockerfile = (ROOT / "docker" / "worker-cuda12-universal.Dockerfile").read_text("utf-8")
    build_stage, runtime_stage = dockerfile.split(
        "\nFROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime\n", maxsplit=1
    )
    assert "FROM scratch AS universal-wheelhouse" in build_stage
    assert "COPY .worktrees/rtx3050-runtime/docker-wheelhouse/ /wheelhouse/" in build_stage
    for stage in (build_stage, runtime_stage):
        assert "--mount=type=bind,from=universal-wheelhouse,source=/wheelhouse,target=/wheelhouse,readonly" in stage
        assert "--mount=type=bind,source=.,target=/build-context,readonly" in stage
        assert "readonly" in stage
        verifier = "python /build-context/scripts/verify_universal_wheelhouse.py"
        assert verifier in stage
        assert stage.index(verifier) < stage.index("python -m pip install")
    assert "--no-index --no-deps" in build_stage
    for filename in EXPECTED:
        assert f"/wheelhouse/{filename}" in dockerfile
    assert "host_wheelhouse" not in dockerfile
    assert "COPY /wheelhouse" not in dockerfile
    assert "COPY scripts/verify_universal_wheelhouse.py" not in dockerfile


def test_local_gpu_compose_does_not_use_a_windows_named_local_context():
    compose = (ROOT / "compose.local-gpu.yaml").read_text("utf-8")
    assert "additional_contexts:" not in compose
    assert "host_wheelhouse" not in compose


def test_local_deployer_prepares_worktree_staging_only_for_gpu_builds():
    source = (ROOT / "scripts" / "deploy_local.ps1").read_text("utf-8")
    gpu_block = source.split("if ($useGpu) {", 1)[1]
    assert "prepare_universal_wheelhouse.ps1" in gpu_block
    assert "$env:GALLERY_GPU_WHEELHOUSE" not in gpu_block
    assert gpu_block.index("prepare_universal_wheelhouse.ps1") < gpu_block.index("& docker @composeArguments")
    assert "192.168.1.15:52353" not in source


def test_worktree_wheelhouse_staging_is_git_ignored_but_in_docker_context():
    gitignore = (ROOT / ".gitignore").read_text("utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text("utf-8").splitlines()
    assert ".worktrees/" in gitignore.splitlines()
    assert ".worktrees/**" in dockerignore
    assert "!.worktrees/" in dockerignore
    assert "!.worktrees/rtx3050-runtime/" in dockerignore
    assert "!.worktrees/rtx3050-runtime/docker-wheelhouse/" in dockerignore
    assert "!.worktrees/rtx3050-runtime/docker-wheelhouse/**" in dockerignore
    assert "!.worktrees/**" not in dockerignore


@pytest.fixture
def powershell_executable():
    executable = shutil.which("powershell.exe") or shutil.which("pwsh")
    if executable is None:
        pytest.skip("PowerShell is required for the local wheelhouse functional tests")
    return executable


def _write_fake_curl(directory: Path) -> Path:
    command = directory / "curl.cmd"
    implementation = directory / "fake_curl.ps1"
    command.write_text(
        "@echo off\r\n"
        "setlocal\r\n"
        "set scriptdir=%~dp0\r\n"
        "set output=\r\n"
        ":loop\r\n"
        "if \"%~1\"==\"\" goto done\r\n"
        "if \"%~1\"==\"--output\" (set output=%~2& shift& shift& goto loop)\r\n"
        "shift\r\n"
        "goto loop\r\n"
        ":done\r\n"
        "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%scriptdir%fake_curl.ps1\" -Output \"%output%\"\r\n"
        "exit /b %ERRORLEVEL%\r\n",
        encoding="ascii",
    )
    implementation.write_text(
        "param([string]$Output)\n"
        "$countPath = $env:FAKE_CURL_COUNT\n"
        "$count = if (Test-Path -LiteralPath $countPath) { [int](Get-Content -Raw -LiteralPath $countPath) } else { 0 }\n"
        "$count += 1\n"
        "Set-Content -NoNewline -LiteralPath $countPath -Value $count\n"
        "$delay = [int]$env:FAKE_CURL_DELAY_MS\n"
        "if ($delay -gt 0) { Start-Sleep -Milliseconds $delay }\n"
        "$before = if (Test-Path -LiteralPath $Output) { (Get-Item -LiteralPath $Output).Length } else { 0 }\n"
        "$payload = [Text.Encoding]::ASCII.GetBytes($env:FAKE_CURL_PAYLOAD)\n"
        "$take = if ($count -le [int]$env:FAKE_CURL_FAILURES) { [Math]::Min(2, $payload.Length - $before) } else { $payload.Length - $before }\n"
        "if ($take -gt 0) { [IO.Directory]::CreateDirectory((Split-Path -Parent $Output)) | Out-Null; $stream = [IO.File]::Open($Output, [IO.FileMode]::Append); try { $stream.Write($payload, $before, $take) } finally { $stream.Dispose() } }\n"
        "$after = if (Test-Path -LiteralPath $Output) { (Get-Item -LiteralPath $Output).Length } else { 0 }\n"
        "Add-Content -LiteralPath $env:FAKE_CURL_LOG -Value \"$before`:$after\"\n"
        "[Console]::Error.WriteLine(\"fake curl progress $count\")\n"
        "if ($count -le [int]$env:FAKE_CURL_FAILURES) { exit 56 }\n",
        encoding="utf-8",
        newline="\n",
    )
    return command


def _write_test_repository(tmp_path: Path, payload: bytes, expected_sha: str | None = None) -> Path:
    repository = tmp_path / "repository"
    scripts = repository / "scripts"
    requirements = repository / "requirements"
    scripts.mkdir(parents=True)
    requirements.mkdir()
    shutil.copy2(SCRIPT, scripts / SCRIPT.name)
    manifest = {
        "PURPOSE": "test manifest",
        "artifacts": [{
            "filename": "wheel.whl",
            "url": "https://example.invalid/wheel.whl",
            "sha256": expected_sha or hashlib.sha256(payload).hexdigest(),
            "size": len(payload),
        }],
    }
    (requirements / MANIFEST.name).write_text(json.dumps(manifest), encoding="utf-8")
    return repository


def _run_prepare(
    powershell_executable: str, repository: Path, output: Path, state: Path, payload: bytes, failures: int
) -> subprocess.CompletedProcess[str]:
    fake_curl = _write_fake_curl(state)
    env = os.environ | {
        "FAKE_CURL_COUNT": str(state / "count"),
        "FAKE_CURL_LOG": str(state / "sizes.log"),
        "FAKE_CURL_PAYLOAD": payload.decode("ascii"),
        "FAKE_CURL_FAILURES": str(failures),
        "FAKE_CURL_DELAY_MS": "0",
    }
    return subprocess.run(
        [
            powershell_executable,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(repository / "scripts" / SCRIPT.name),
            "-OutputDirectory",
            str(output),
            "-CurlExecutable",
            str(fake_curl),
        ],
        check=False,
        capture_output=True,
        env=env,
        text=True,
    )


def test_prepare_resumes_with_independent_curl_processes(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    repository = _write_test_repository(tmp_path, payload)
    state = tmp_path / "state"
    state.mkdir()
    output = tmp_path / "wheelhouse"
    result = _run_prepare(powershell_executable, repository, output, state, payload, failures=2)

    assert result.returncode == 0, result.stderr
    assert (state / "count").read_text("utf-8") == "3"
    assert (state / "sizes.log").read_text("utf-8").splitlines() == ["0:2", "2:4", "4:12"]
    assert (output / "wheel.whl").read_bytes() == payload
    assert not (output / "wheel.whl.partial").exists()


def test_prepare_publishes_after_successful_curl_writes_stderr(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    repository = _write_test_repository(tmp_path, payload)
    state = tmp_path / "state"
    state.mkdir()
    output = tmp_path / "wheelhouse"
    result = _run_prepare(powershell_executable, repository, output, state, payload, failures=0)

    assert result.returncode == 0, result.stderr
    assert (state / "count").read_text("utf-8") == "1"
    assert (output / "wheel.whl").read_bytes() == payload
    assert not (output / "wheel.whl.partial").exists()


def test_prepare_stops_after_five_stderr_failures_without_publishing(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    repository = _write_test_repository(tmp_path, payload)
    state = tmp_path / "state"
    state.mkdir()
    output = tmp_path / "wheelhouse"
    result = _run_prepare(powershell_executable, repository, output, state, payload, failures=5)

    assert result.returncode != 0
    assert (state / "count").read_text("utf-8") == "5"
    assert (output / "wheel.whl.partial").read_bytes() == b"abcdefghij"
    assert not (output / "wheel.whl").exists()


def test_prepare_skips_a_verified_final_without_curl(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    repository = _write_test_repository(tmp_path, payload)
    state = tmp_path / "state"
    state.mkdir()
    output = tmp_path / "wheelhouse"
    output.mkdir()
    (output / "wheel.whl").write_bytes(payload)
    result = _run_prepare(powershell_executable, repository, output, state, payload, failures=0)

    assert result.returncode == 0, result.stderr
    assert not (state / "count").exists()


def test_prepare_defaults_to_the_worktree_docker_context_wheelhouse(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    repository = _write_test_repository(tmp_path, payload)
    (repository / ".git").write_text(
        f"gitdir: {tmp_path / '.git' / 'worktrees' / 'feature'}\n", encoding="utf-8"
    )
    state = tmp_path / "state"
    state.mkdir()
    fake_curl = _write_fake_curl(state)
    env = os.environ | {
        "FAKE_CURL_COUNT": str(state / "count"),
        "FAKE_CURL_LOG": str(state / "sizes.log"),
        "FAKE_CURL_PAYLOAD": payload.decode("ascii"),
        "FAKE_CURL_FAILURES": "0",
    }
    result = subprocess.run(
        [
            powershell_executable,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(repository / "scripts" / SCRIPT.name),
            "-CurlExecutable",
            str(fake_curl),
        ],
        check=False,
        capture_output=True,
        env=env,
        text=True,
    )

    expected = repository / ".worktrees" / "rtx3050-runtime" / "docker-wheelhouse" / "wheel.whl"
    assert result.returncode == 0, result.stderr
    assert expected.read_bytes() == payload


def test_prepare_uses_its_own_unicode_worktree_root_without_following_gitdir(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    shared_root = tmp_path / "共享仓库"
    repository = shared_root / ".worktrees" / "中文工作区"
    scripts = repository / "scripts"
    requirements = repository / "requirements"
    scripts.mkdir(parents=True)
    requirements.mkdir()
    shutil.copy2(SCRIPT, scripts / SCRIPT.name)
    (requirements / MANIFEST.name).write_text(
        json.dumps({"PURPOSE": "test", "artifacts": [{
            "filename": "wheel.whl",
            "url": "https://example.invalid/wheel.whl",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size": len(payload),
        }]}),
        encoding="utf-8",
    )
    (repository / ".git").write_text(
        "gitdir: ..\\..\\.git\\worktrees\\中文工作区\n", encoding="utf-8"
    )
    state = shared_root / "状态"
    state.mkdir()
    fake_curl = _write_fake_curl(state)
    env = os.environ | {
        "FAKE_CURL_COUNT": str(state / "count"),
        "FAKE_CURL_LOG": str(state / "sizes.log"),
        "FAKE_CURL_PAYLOAD": payload.decode("ascii"),
        "FAKE_CURL_FAILURES": "0",
        "FAKE_CURL_DELAY_MS": "0",
    }
    result = subprocess.run(
        [powershell_executable, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(repository / "scripts" / SCRIPT.name), "-CurlExecutable", str(fake_curl)],
        check=False,
        capture_output=True,
        env=env,
        encoding="utf-8",
        errors="replace",
        text=True,
    )

    expected = repository / ".worktrees" / "rtx3050-runtime" / "docker-wheelhouse" / "wheel.whl"
    assert result.returncode == 0, result.stderr
    assert expected.read_bytes() == payload


def test_prepare_serializes_two_processes_at_the_wheelhouse_lock(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    repository = _write_test_repository(tmp_path, payload)
    state = tmp_path / "state"
    state.mkdir()
    output = tmp_path / "wheelhouse"
    fake_curl = _write_fake_curl(state)
    env = os.environ | {
        "FAKE_CURL_COUNT": str(state / "count"),
        "FAKE_CURL_LOG": str(state / "sizes.log"),
        "FAKE_CURL_PAYLOAD": payload.decode("ascii"),
        "FAKE_CURL_FAILURES": "0",
        "FAKE_CURL_DELAY_MS": "2000",
    }
    command = [
        powershell_executable, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(repository / "scripts" / SCRIPT.name), "-OutputDirectory", str(output),
        "-CurlExecutable", str(fake_curl),
    ]
    first = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    deadline = time.monotonic() + 5
    while not (state / "count").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert (state / "count").exists()
    second = subprocess.run(command, check=False, capture_output=True, text=True, env=env, timeout=5)
    _first_stdout, first_stderr = first.communicate(timeout=10)

    assert first.returncode == 0, first_stderr
    assert second.returncode != 0
    assert "already" in (second.stdout + second.stderr).lower()
    assert (state / "count").read_text("utf-8") == "1"
    assert (output / ".wheelhouse.lock").is_file()
    assert (output / "wheel.whl").read_bytes() == payload


def test_prepare_refuses_an_invalid_final_without_overwriting_it(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    repository = _write_test_repository(tmp_path, payload)
    state = tmp_path / "state"
    state.mkdir()
    output = tmp_path / "wheelhouse"
    output.mkdir()
    final = output / "wheel.whl"
    final.write_bytes(b"wrong")
    result = _run_prepare(powershell_executable, repository, output, state, payload, failures=0)

    assert result.returncode != 0
    assert final.read_bytes() == b"wrong"
    assert not (state / "count").exists()


def test_prepare_keeps_hash_mismatch_partial_unpublished(
    powershell_executable: str, tmp_path: Path
):
    payload = b"abcdefghijkl"
    repository = _write_test_repository(tmp_path, payload, expected_sha="0" * 64)
    state = tmp_path / "state"
    state.mkdir()
    output = tmp_path / "wheelhouse"
    result = _run_prepare(powershell_executable, repository, output, state, payload, failures=0)

    assert result.returncode != 0
    assert (output / "wheel.whl.partial").read_bytes() == payload
    assert not (output / "wheel.whl").exists()
