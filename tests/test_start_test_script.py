"""Regression contract for the isolated test-library Windows launcher."""
from pathlib import Path


def test_start_test_uses_isolated_profile_port_and_project_runtime():
    script = Path("start_test.bat").read_text(encoding="utf-8")

    assert 'C:\\Users\\5950x\\' not in script
    assert 'set "PYTHON=%~dp0.envs\\rtx3050\\python.exe"' in script
    assert 'set "PYTHONPATH="' in script
    assert 'set "PORT=37425"' in script
    assert 'local_gallery_launcher.py" --profile test %*' in script


def test_start_test_only_restarts_the_expected_test_server():
    script = Path("start_test.bat").read_text(encoding="utf-8")

    assert "$process.ExecutablePath -ne $env:PYTHON" in script
    assert "cli\\.py\\s+--profile\\s+test\\s+serve" in script
    assert "local_gallery_launcher\\.py.+--profile\\s+test" in script
    assert "Refusing to stop it" in script
    assert "Stop-Process -Id $owner -Force" in script
