# PURPOSE: Verify resumable, checksummed wheel fetching without external network access.
# WHEN: The cached universal-worker dependency download protocol changes.
# MAINTAIN: Use a local fake curl to test independent-process continuation and safe publication.
# DO NOT: Access the network, Docker, credentials, or production data.
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fetch_verified_with_resume.sh"
ATTRIBUTES = ROOT / ".gitattributes"


@pytest.fixture
def bash_executable():
    git_bash = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
    executable = str(git_bash) if git_bash.is_file() else shutil.which("bash") or shutil.which("bash.exe")
    if executable is None:
        pytest.skip("Bash is required for the portable shell-script tests")
    return executable


def _write_fake_curl(path: Path) -> None:
    path.write_text(
        """#!/usr/bin/env bash
set -u
output=
while [ "$#" -gt 0 ]; do
    case "$1" in
        --output)
            output="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done
count=0
if [ -f "$FAKE_CURL_COUNT" ]; then
    count=$(cat "$FAKE_CURL_COUNT")
fi
count=$((count + 1))
printf '%s' "$count" > "$FAKE_CURL_COUNT"
before=0
if [ -f "$output" ]; then
    before=$(wc -c < "$output")
fi
if [ "$count" -le "$FAKE_CURL_FAILURES" ]; then
    chunk="${FAKE_CURL_PAYLOAD:$before:2}"
else
    chunk="${FAKE_CURL_PAYLOAD:$before}"
fi
printf '%s' "$chunk" >> "$output"
after=$(wc -c < "$output")
printf '%s:%s\\n' "$before" "$after" >> "$FAKE_CURL_LOG"
if [ "$count" -le "$FAKE_CURL_FAILURES" ]; then
    exit 56
fi
""",
        encoding="utf-8",
        newline="\n",
    )
    path.chmod(0o755)


def _bash_path(path: Path) -> str:
    if os.name != "nt":
        return str(path)
    return f"/{path.drive[0].lower()}{path.as_posix()[2:]}"


def test_fetch_helper_has_bounded_independent_curl_contract() -> None:
    assert SCRIPT.is_file()
    source = SCRIPT.read_text("utf-8")

    assert 'while [ "$attempt" -le 5 ]' in source
    assert "curl --fail --location --continue-at - --connect-timeout 30 --max-time 900" in source
    assert "--retry" not in source
    assert "rm " not in source
    assert source.index('actual_sha256=$(sha256sum "$partial"') < source.index(
        'cp "$partial" "$output"'
    )


def test_fetch_helper_is_forced_to_lf_for_linux_build_contexts() -> None:
    attributes = ATTRIBUTES.read_text("utf-8")
    assert "scripts/fetch_verified_with_resume.sh text eol=lf" in attributes
    assert b"\r\n" not in SCRIPT.read_bytes()


def _run_fetch(
    bash_executable: str,
    tmp_path: Path,
    checksum: str,
    output: Path,
    failures: int,
    *,
    partial: Path | None = None,
    state_dir: Path | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    state_dir = tmp_path if state_dir is None else state_dir
    state_dir.mkdir(parents=True, exist_ok=True)
    fake_curl = state_dir / "curl"
    _write_fake_curl(fake_curl)
    partial = tmp_path / "cache" / "wheel.partial" if partial is None else partial
    count = state_dir / "count"
    log = state_dir / "sizes.log"
    env = os.environ | {
        "FAKE_CURL_COUNT": _bash_path(count),
        "FAKE_CURL_FAILURES": str(failures),
        "FAKE_CURL_LOG": _bash_path(log),
        "FAKE_CURL_PAYLOAD": "abcdefghijkl",
    }
    result = subprocess.run(
        [
            bash_executable,
            "-c",
            'PATH="$1:$PATH"; export PATH; shift; exec "$@"',
            "fetch-test",
            _bash_path(state_dir),
            _bash_path(SCRIPT),
            "https://example.invalid/wheel",
            checksum,
            _bash_path(partial),
            _bash_path(output),
        ],
        check=False,
        capture_output=True,
        env=env,
        text=True,
    )
    return result, partial, log


def test_fetch_resumes_with_five_independent_curl_processes(
    bash_executable: str, tmp_path: Path
) -> None:
    assert SCRIPT.is_file()
    payload = b"abcdefghijkl"
    output = tmp_path / "wheels" / "wheel.whl"
    result, partial, log = _run_fetch(
        bash_executable, tmp_path, hashlib.sha256(payload).hexdigest(), output, failures=2
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "count").read_text("utf-8") == "3"
    assert log.read_text("utf-8").splitlines() == ["0:2", "2:4", "4:12"]
    assert partial.read_bytes() == payload
    assert output.read_bytes() == payload


def test_fetch_rejects_bad_checksum_without_replacing_final_output(
    bash_executable: str, tmp_path: Path
) -> None:
    assert SCRIPT.is_file()
    output = tmp_path / "wheels" / "wheel.whl"
    output.parent.mkdir()
    output.write_bytes(b"previous-good-output")

    result, partial, _ = _run_fetch(
        bash_executable, tmp_path, "0" * 64, output, failures=0
    )

    assert result.returncode != 0
    assert partial.read_bytes() == b"abcdefghijkl"
    assert output.read_bytes() == b"previous-good-output"


def test_fetch_succeeds_on_the_fifth_independent_curl_attempt(
    bash_executable: str, tmp_path: Path
) -> None:
    payload = b"abcdefghijkl"
    output = tmp_path / "wheels" / "wheel.whl"
    result, partial, log = _run_fetch(
        bash_executable, tmp_path, hashlib.sha256(payload).hexdigest(), output, failures=4
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "count").read_text("utf-8") == "5"
    assert log.read_text("utf-8").splitlines() == ["0:2", "2:4", "4:6", "6:8", "8:12"]
    assert partial.read_bytes() == payload
    assert output.read_bytes() == payload


def test_fetch_stops_after_five_failures_without_creating_final_output(
    bash_executable: str, tmp_path: Path
) -> None:
    output = tmp_path / "wheels" / "wheel.whl"
    result, partial, log = _run_fetch(
        bash_executable, tmp_path, hashlib.sha256(b"abcdefghijkl").hexdigest(), output, failures=5
    )

    assert result.returncode != 0
    assert (tmp_path / "count").read_text("utf-8") == "5"
    assert log.read_text("utf-8").splitlines() == ["0:2", "2:4", "4:6", "6:8", "8:10"]
    assert partial.read_bytes() == b"abcdefghij"
    assert not output.exists()


def test_second_helper_call_resumes_a_partial_from_a_failed_build(
    bash_executable: str, tmp_path: Path
) -> None:
    payload = b"abcdefghijkl"
    output = tmp_path / "wheels" / "wheel.whl"
    partial_path = tmp_path / "cache" / "wheel.partial"
    failed_build = tmp_path / "failed-build"
    first, partial, _ = _run_fetch(
        bash_executable,
        tmp_path,
        hashlib.sha256(payload).hexdigest(),
        output,
        failures=5,
        partial=partial_path,
        state_dir=failed_build,
    )

    assert first.returncode != 0
    assert partial.read_bytes() == b"abcdefghij"
    assert (failed_build / "count").read_text("utf-8") == "5"
    resumed_build = tmp_path / "resumed-build"
    second, resumed_partial, log = _run_fetch(
        bash_executable,
        tmp_path,
        hashlib.sha256(payload).hexdigest(),
        output,
        failures=0,
        partial=partial_path,
        state_dir=resumed_build,
    )

    assert second.returncode == 0, second.stderr
    assert (resumed_build / "count").read_text("utf-8") == "1"
    assert resumed_partial == partial
    assert log.read_text("utf-8").splitlines()[-1] == "10:12"
    assert output.read_bytes() == payload


def test_fetch_rejects_bad_checksum_without_creating_missing_final_output(
    bash_executable: str, tmp_path: Path
) -> None:
    output = tmp_path / "wheels" / "wheel.whl"
    result, partial, _ = _run_fetch(bash_executable, tmp_path, "0" * 64, output, failures=0)

    assert result.returncode != 0
    assert partial.read_bytes() == b"abcdefghijkl"
    assert not output.exists()
