# PURPOSE: Verify the local Worker wrapper passes token paths without exposing token values.
# WHEN: RTX Controller routing, detach, or interruption behavior changes.
# MAINTAIN: Mock subprocesses and inspect only generated child environments.
# DO NOT: Read credentials, contact Workers, start jobs, or write profile data.
from types import SimpleNamespace


def test_local_wrapper_uses_only_token_file(tmp_path, monkeypatch):
    from scripts import run_with_local_worker_token as wrapper

    token_file = tmp_path / "worker-token"
    token_file.write_text("secret-value-must-not-be-read", encoding="utf-8")
    captured = {}

    def fake_call(command, env):
        captured.update(command=command, env=env)
        return 0

    monkeypatch.setattr(wrapper.subprocess, "call", fake_call)
    result = wrapper.main([
        "--token-file", str(token_file), "--", "python", "numeric_check.py",
    ])

    assert result == 0
    assert captured["command"] == ["python", "numeric_check.py"]
    assert captured["env"]["AISMART_GPU_PROCESS_WORKER_TOKEN_FILE"] == str(token_file.resolve())
    assert "AISMART_GPU_PROCESS_WORKER_TOKEN" not in captured["env"]
    assert "secret-value-must-not-be-read" not in repr(captured)
    assert captured["env"]["AISMART_REMOTE_SEARCH_PRECISION"] == "fp16"


def test_local_wrapper_detach_requires_breakaway(monkeypatch, tmp_path, capsys):
    from scripts import run_with_local_worker_token as wrapper

    token_file = tmp_path / "worker-token"
    token_file.write_text("x" * 40, encoding="utf-8")
    captured = {}

    def fake_popen(command, **kwargs):
        captured.update(command=command, **kwargs)
        return SimpleNamespace(pid=2468)

    monkeypatch.setattr(wrapper.subprocess, "Popen", fake_popen)
    result = wrapper.main([
        "--token-file", str(token_file), "--detach", "--", "python", "child.py",
    ])

    assert result == 0
    assert captured["command"] == ["python", "child.py"]
    if wrapper.os.name == "nt":
        assert captured["creationflags"] & wrapper.subprocess.CREATE_BREAKAWAY_FROM_JOB
    assert capsys.readouterr().out == "detached_pid=2468\n"


def test_local_wrapper_injects_isolated_named_profile(tmp_path, monkeypatch):
    from scripts import run_with_local_worker_token as wrapper

    token_file = tmp_path / "worker-token"
    token_file.write_text("x" * 40, encoding="utf-8")
    source = tmp_path / "Photos_TEST"
    source.mkdir()
    database = tmp_path / "database" / "rtx3050_test_baremetal"
    captured = {}
    monkeypatch.setattr(
        wrapper.subprocess,
        "call",
        lambda command, env: captured.update(command=command, env=env) or 0,
    )

    result = wrapper.main([
        "--token-file", str(token_file),
        "--profile-name", "rtx3050",
        "--source-dir", str(source),
        "--database-dir", str(database),
        "--app-port", "37424",
        "--", "python", "-m", "services.local_supervisor", "--profile", "rtx3050",
    ])

    assert result == 0
    env = captured["env"]
    assert env["AISMART_LIBRARY_FORCE_NAMED_PROFILES"] == "1"
    assert env["AISMART_LIBRARY_PROFILES"] == "rtx3050"
    assert env["AISMART_DEFAULT_PROFILE"] == "rtx3050"
    assert env["AISMART_LIBRARY_RTX3050_SOURCE_DIR"] == str(source.resolve())
    assert env["AISMART_LIBRARY_RTX3050_DATABASE_DIR"] == str(database.resolve())
    assert env["AISMART_LIBRARY_RTX3050_PORT"] == "37424"
