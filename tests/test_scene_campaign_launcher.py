# PURPOSE: Verify the Windows Scene campaign child launcher preserves child evidence and exit status.
# WHEN: The formal Scene campaign is launched through redirected PowerShell output.
# MAINTAIN: Exercise only generated temporary programs and require fail-closed exit propagation.
# DO NOT: Contact P100, start Workers, inspect media, or access profile databases.
import json
from pathlib import Path
import subprocess
import sys


def test_scene_campaign_child_launcher_preserves_nonzero_exit(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    launcher = repository / "scripts" / "run_scene_campaign_child.ps1"
    child = tmp_path / "child.py"
    child.write_text(
        "import sys\n"
        "print('child-out')\n"
        "print('child-err', file=sys.stderr)\n"
        "raise SystemExit(30)\n",
        encoding="utf-8",
    )
    arguments = tmp_path / "arguments.json"
    arguments.write_text(json.dumps([str(child)]), encoding="utf-8")
    stdout = tmp_path / "child.stdout.log"
    stderr = tmp_path / "child.stderr.log"

    result = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(launcher),
            "-FilePath", sys.executable,
            "-WorkingDirectory", str(tmp_path),
            "-StandardOutputPath", str(stdout),
            "-StandardErrorPath", str(stderr),
            "-ArgumentsFile", str(arguments),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 30, result.stderr
    assert stdout.read_text(encoding="utf-8").strip() == "child-out"
    assert stderr.read_text(encoding="utf-8").strip() == "child-err"


def test_scene_campaign_child_launcher_preserves_exact_windows_arguments(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    launcher = repository / "scripts" / "run_scene_campaign_child.ps1"
    child_directory = tmp_path / "path with spaces"
    child_directory.mkdir()
    child = child_directory / "argv child.py"
    child.write_text(
        "import json, sys\nprint(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    expected = [
        "alpha beta", "", 'quote"inside', "trailing\\",
        "space and trailing\\\\", "plain",
    ]
    arguments = tmp_path / "arguments.json"
    arguments.write_text(
        json.dumps([str(child), *expected]), encoding="utf-8",
    )
    stdout = tmp_path / "argv.stdout.log"
    stderr = tmp_path / "argv.stderr.log"

    result = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(launcher),
            "-FilePath", sys.executable,
            "-WorkingDirectory", str(tmp_path),
            "-StandardOutputPath", str(stdout),
            "-StandardErrorPath", str(stderr),
            "-ArgumentsFile", str(arguments),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(stdout.read_text(encoding="utf-8")) == expected
    assert stderr.read_text(encoding="utf-8") == ""
