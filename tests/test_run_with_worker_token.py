# PURPOSE: Verify the token wrapper configures one or two Worker endpoints without exposing tokens.
# WHEN: Worker endpoint routing or the SSH token wrapper changes.
# MAINTAIN: Mock every subprocess and inspect only the child environment.
# DO NOT: Contact a Worker, print tokens, or write repository and profile data.
from types import SimpleNamespace


def test_wrapper_passes_full_worker_fleet_to_face_and_gpu_routing(monkeypatch):
    from scripts import run_with_worker_token as wrapper

    captured = {}
    token = "x" * 32

    def fake_run(command, **_kwargs):
        captured["ssh"] = command
        return SimpleNamespace(stdout=token)

    def fake_call(command, env):
        captured["child"] = command
        captured["env"] = env
        return 0

    monkeypatch.setattr(wrapper.subprocess, "run", fake_run)
    monkeypatch.setattr(wrapper.subprocess, "call", fake_call)
    monkeypatch.setenv("AISMART_GPU_PROCESS_WORKER_URL", "http://stale")
    for name in (
        "AISMART_FACE_PROCESS_WORKER_TOKEN_FILE",
        "AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE",
        "AISMART_GPU_PROCESS_WORKER_TOKEN_FILE",
    ):
        monkeypatch.setenv(name, "C:/stale-local-token")
    result = wrapper.main([
        "--ssh", "user@example",
        "--token-path", "/authorized/token",
        "--worker-url", "http://10.20.0.10:8788",
        "--worker-url", "http://10.20.0.10:8789",
        "--worker-url", "http://10.20.0.11:8787",
        "--", "python", "generated_check.py",
    ])

    assert result == 0
    assert captured["ssh"] == ["ssh", "user@example", "cat", "/authorized/token"]
    assert captured["child"] == ["python", "generated_check.py"]
    assert "AISMART_GPU_PROCESS_WORKER_URL" not in captured["env"]
    assert captured["env"]["AISMART_GPU_PROCESS_WORKER_URLS"] == (
        "http://10.20.0.10:8788,http://10.20.0.10:8789,http://10.20.0.11:8787"
    )
    assert "AISMART_FACE_PROCESS_WORKER_URL" not in captured["env"]
    assert captured["env"]["AISMART_FACE_PROCESS_WORKER_URLS"] == (
        "http://10.20.0.10:8788,http://10.20.0.10:8789,http://10.20.0.11:8787"
    )
    assert captured["env"]["AISMART_GPU_PROCESS_WORKER_TOKEN"] == token
    assert "AISMART_FACE_PROCESS_WORKER_TOKEN_FILE" not in captured["env"]
    assert "AISMART_FACE_CLUSTER_WORKER_TOKEN_FILE" not in captured["env"]
    assert "AISMART_GPU_PROCESS_WORKER_TOKEN_FILE" not in captured["env"]


def test_wrapper_detaches_child_without_exposing_token(monkeypatch, capsys):
    from scripts import run_with_worker_token as wrapper

    captured = {}
    token = "y" * 32

    monkeypatch.setattr(
        wrapper.subprocess,
        "run",
        lambda _command, **_kwargs: SimpleNamespace(stdout=token),
    )

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return SimpleNamespace(pid=4321)

    monkeypatch.setattr(wrapper.subprocess, "Popen", fake_popen)
    result = wrapper.main([
        "--ssh", "user@example",
        "--token-path", "/authorized/token",
        "--worker-url", "http://10.20.0.10:8788",
        "--detach",
        "--", "python", "-m", "services.local_supervisor",
    ])

    assert result == 0
    assert captured["command"] == ["python", "-m", "services.local_supervisor"]
    assert captured["env"]["AISMART_GPU_PROCESS_WORKER_TOKEN"] == token
    assert captured["stdin"] is wrapper.subprocess.DEVNULL
    assert captured["stdout"] is wrapper.subprocess.DEVNULL
    assert captured["stderr"] is wrapper.subprocess.DEVNULL
    assert captured["close_fds"] is True
    if wrapper.os.name == "nt":
        breakaway_flag = getattr(wrapper.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
        assert breakaway_flag
        assert captured["creationflags"] & breakaway_flag == breakaway_flag
    assert capsys.readouterr().out == "detached_pid=4321\n"
