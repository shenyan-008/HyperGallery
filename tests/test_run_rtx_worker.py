# PURPOSE: Verify the isolated Windows RTX Worker lifecycle contract without starting processes.
# WHEN: RTX launcher paths, credentials, or process ownership rules change.
# MAINTAIN: Use temporary generated files and fake process metadata only.
# DO NOT: Start workers, read media, access profile databases, or print credentials.
import base64
from pathlib import Path
from types import SimpleNamespace

import pytest


def _asset_tree(root: Path):
    from scripts import run_rtx_worker

    for name, path in run_rtx_worker._paths(root).items():
        if name == "face_root":
            (path / "models" / "buffalo_l").mkdir(parents=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"generated")


def test_rtx_worker_uses_all_required_breakaway_flags():
    from scripts import run_rtx_worker

    module = SimpleNamespace(
        DETACHED_PROCESS=8,
        CREATE_NEW_PROCESS_GROUP=16,
        CREATE_BREAKAWAY_FROM_JOB=32,
    )
    assert run_rtx_worker._creation_flags(module) == 56


def test_rtx_worker_environment_binds_existing_models_and_token_file(tmp_path, monkeypatch):
    from scripts import run_rtx_worker

    _asset_tree(tmp_path)
    token_file = tmp_path / "runtime" / "worker-token"
    token_file.parent.mkdir()
    token_file.write_text("x" * 48, encoding="utf-8")
    monkeypatch.setenv("AISMART_WORKER_TOKEN", "must-not-survive")
    monkeypatch.setenv("AISMART_PROFILE", "f")

    env = run_rtx_worker._worker_environment(
        tmp_path, tmp_path / "runtime", token_file,
        {"search": 8, "wd": 16, "ram": 4, "scene": 32},
    )

    assert "AISMART_WORKER_TOKEN" not in env
    assert "AISMART_PROFILE" not in env
    assert env["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert env["AISMART_WORKER_TOKEN_FILE"] == str(token_file)
    assert env["AISMART_REMOTE_SEARCH_PRECISION"] == "fp16"
    assert env["AISMART_SEARCH_EXECUTION_BATCH"] == "8"
    assert env["AISMART_WD_EXECUTION_BATCH"] == "16"
    assert env["AISMART_RAM_EXECUTION_BATCH"] == "4"
    assert env["AISMART_SCENE_EXECUTION_BATCH"] == "32"
    assert env["AISMART_CLIP_CHECKPOINT"].endswith("model.safetensors")
    assert env["AISMART_WD_MODEL_PATH"].endswith("model.onnx")
    assert env["AISMART_FACE_MODEL_ROOT"].endswith("insightface")


def test_rtx_worker_process_match_is_exact():
    from scripts import run_rtx_worker

    record = {
        "python": r"E:\\env\\python.exe",
        "repo": r"E:\\repo",
        "port": 8790,
    }
    valid = {
        "ExecutablePath": r"E:\\env\\python.exe",
        "CommandLine": r"E:\\env\\python.exe -m uvicorn worker_app:app --app-dir E:\\repo --port 8790",
    }

    assert run_rtx_worker._matches_process(record, valid)
    assert not run_rtx_worker._matches_process(record, {**valid, "CommandLine": valid["CommandLine"].replace("8790", "8787")})
    assert not run_rtx_worker._matches_process(record, {**valid, "ExecutablePath": r"E:\\other\\python.exe"})


def test_rtx_worker_defaults_do_not_target_gallery_controller():
    from scripts import run_rtx_worker

    args = run_rtx_worker._parser().parse_args(["status"])
    assert args.host == "127.0.0.1"
    assert args.port == 8790
    assert "f_local" not in args.runtime_root
    assert (args.search_batch, args.wd_batch, args.ram_batch, args.scene_batch) == (4, 4, 2, 64)


def test_rtx_worker_restricts_token_to_current_windows_user(tmp_path, monkeypatch):
    from scripts import run_rtx_worker

    calls = []
    monkeypatch.setenv("USERDOMAIN", "LOCAL")
    monkeypatch.setenv("USERNAME", "gallery-user")
    monkeypatch.setattr(
        run_rtx_worker.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )

    run_rtx_worker._restrict_token_file(tmp_path / "worker-token")

    assert calls == [[
        "icacls.exe", str(tmp_path / "worker-token"),
        "/inheritance:r", "/grant:r", r"LOCAL\gallery-user:(R,W)",
    ]]


def test_rtx_worker_process_info_decodes_unicode_paths(monkeypatch):
    from scripts import run_rtx_worker

    executable = r"E:\\small-tools\\python.exe"
    command = executable + r" -m uvicorn worker_app:app --port 8790"
    output = "\n".join(
        base64.b64encode(value.encode("utf-8")).decode("ascii")
        for value in (executable, command)
    )
    monkeypatch.setattr(
        run_rtx_worker.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout=output),
    )

    assert run_rtx_worker._process_info(123) == {
        "ExecutablePath": executable, "CommandLine": command,
    }


def test_rtx_worker_stop_accepts_ctrl_break_systemerror_when_process_exited(monkeypatch):
    from scripts import run_rtx_worker

    calls = []
    monkeypatch.setattr(
        run_rtx_worker.os,
        "kill",
        lambda *_args: (_ for _ in ()).throw(SystemError("WinError 87")),
    )
    monkeypatch.setattr(
        run_rtx_worker.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(run_rtx_worker, "_process_info", lambda _pid: None)

    assert run_rtx_worker._request_process_stop(13640) is False
    assert calls == []


def test_rtx_worker_stop_uses_taskkill_when_process_survives_systemerror(monkeypatch):
    from scripts import run_rtx_worker

    calls = []
    monkeypatch.setattr(
        run_rtx_worker.os,
        "kill",
        lambda *_args: (_ for _ in ()).throw(SystemError("WinError 87")),
    )
    monkeypatch.setattr(run_rtx_worker, "_process_info", lambda _pid: {"alive": True})
    monkeypatch.setattr(
        run_rtx_worker.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )

    assert run_rtx_worker._request_process_stop(13640) is True
    assert calls == [["taskkill.exe", "/PID", "13640", "/T", "/F"]]


def test_rtx_worker_stop_adopts_already_exited_process(tmp_path, monkeypatch):
    from scripts import run_rtx_worker

    pid_file = tmp_path / "worker.pid"
    run_rtx_worker._write_json(pid_file, {
        "pid": 13640, "python": "python.exe", "repo": "repo",
        "host": "127.0.0.1", "port": 8790, "state": "running",
    })
    monkeypatch.setattr(run_rtx_worker, "_process_info", lambda _pid: None)
    monkeypatch.setattr(run_rtx_worker, "_port_open", lambda *_args: False)
    monkeypatch.setattr(
        run_rtx_worker,
        "_request_process_stop",
        lambda _pid: pytest.fail("an exited process must not be signalled"),
    )

    result = run_rtx_worker.stop(SimpleNamespace(runtime_root=str(tmp_path)))

    assert result["stopped"] is True
    assert result["already_stopped"] is True
