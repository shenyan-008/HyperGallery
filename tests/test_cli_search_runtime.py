# PURPOSE: Verify the CLI refuses unsafe native PyTorch startup before processing files.
# WHEN: Run with focused CLI/runtime regression tests.
# MAINTAIN: Keep the test fully mocked; never import the host PyTorch runtime here.
# DO NOT: Turn a failed runtime probe into a warning that permits processing.
import subprocess

import pytest

import cli


def test_search_runtime_allows_a_clean_torch_probe(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="2.5.1", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    assert cli._search_runtime_is_safe(["search"])
    assert calls[0][0] == [cli.sys.executable, "-c", "import torch; print(torch.__version__)"]
    assert "KMP_DUPLICATE_LIB_OK" not in calls[0][1]["env"]


def test_search_runtime_blocks_an_openmp_collision(monkeypatch, capsys):
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, stdout="", stderr="OMP: Error #15"),
    )

    assert not cli._search_runtime_is_safe(["search"])
    output = capsys.readouterr().out
    assert "blocked" in output
    assert "KMP_DUPLICATE_LIB_OK" in output


def test_search_runtime_skips_non_search_dimensions(monkeypatch):
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected probe"))

    assert cli._search_runtime_is_safe(["thumbnail", "face"])
