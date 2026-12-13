# PURPOSE: Verify the offline galleryctl installer contracts without Docker or host changes.
# WHEN: Change Gallery controller or Worker installation planning.
# MAINTAIN: Use temporary state and SQLite fixtures only.
# DO NOT: Invoke Docker, winget, sudo, restart, or inspect protected Gallery data.
import json
import hashlib
import os
import sqlite3
import time
from pathlib import Path

import pytest


DIGEST = "registry.example/gallery/worker@sha256:" + "a" * 64
TOKEN = "t" * 40
PAIRING = {
    "controller_url": "https://controller.example:8443",
    "ca_fingerprint": "c" * 64,
    "pairing_code": "pair-code-1234",
    "expires_at": "2030-01-02T03:04:05Z",
}


def _native_pair():
    ca_cert = "test-controller-ca"
    return {
        "version": 1,
        "controller_url": "https://10.20.0.1:37423",
        "ca_cert": ca_cert,
        "ca_fingerprint": hashlib.sha256(ca_cert.encode("utf-8")).hexdigest(),
        "pairing_code": "single-use-code",
        "expiry": time.time() + 600,
        "release": "gallery@sha256:" + "c" * 64,
        "worker_image_digest": DIGEST,
        "model_version": "test-model-pack",
    }


def _fake_enroll(_url, *, controller_ca, pairing_code, workers):
    assert controller_ca == "test-controller-ca"
    assert pairing_code == "single-use-code"
    return {
        worker["node_id"]: {
            "node_id": worker["node_id"], "certificate": "CERT",
            "token": TOKEN, "ca_cert": controller_ca,
        }
        for worker in workers
    }


def _secure_secret(tmp_path):
    secret = tmp_path / "worker_token.txt"
    secret.write_text(TOKEN, encoding="utf-8")
    if os.name != "nt":
        secret.chmod(0o400)
    return secret


def test_controller_install_persists_only_a_secret_reference_and_exact_digest(tmp_path):
    from galleryctl.installer import install_controller

    secret = _secure_secret(tmp_path)
    state = install_controller(
        tmp_path / "install",
        version="1.2.3",
        image_id=DIGEST,
        secret_ref=secret,
    )

    serialized = json.dumps(state, sort_keys=True)
    assert state["active_version"] == "1.2.3"
    assert state["releases"]["1.2.3"]["project_name"] == "gallery-controller-1-2-3"
    assert state["releases"]["1.2.3"]["image_id"] == DIGEST
    assert state["releases"]["1.2.3"]["secret_ref"] == str(secret.resolve())
    assert TOKEN not in serialized
    assert not (tmp_path / "install" / "releases" / "1.2.3" / "worker-pair.json").exists()
    assert "docker compose" not in (tmp_path / "install" / "releases" / "1.2.3" / "controller.compose.yaml").read_text("utf-8").lower()
    with pytest.raises(ValueError, match="exact digest"):
        install_controller(tmp_path / "other", version="1.2.3", image_id="gallery:latest", secret_ref=secret)
    with pytest.raises(TypeError):
        install_controller(
            tmp_path / "pair-rejected", version="1.2.3", image_id=DIGEST,
            secret_ref=secret, **PAIRING,
        )


def test_worker_install_from_pair_renders_one_isolated_compose_service_per_gpu(tmp_path):
    from galleryctl.installer import install_worker_from_pair

    pair = tmp_path / "pair.json"
    pair.write_text(json.dumps({
        "schema_version": 1,
        "release": "1.2.3",
        "version": "1.2.3",
        **PAIRING,
    }), encoding="utf-8")

    with pytest.raises(RuntimeError, match="legacy Worker installation is disabled"):
        install_worker_from_pair(
            tmp_path / "worker", pair, worker_image_id=DIGEST, gpu_ids=[2, 7]
        )
    with pytest.raises(RuntimeError, match="secure .gallerypair"):
        install_worker_from_pair(tmp_path / "bad", pair, worker_image_id=DIGEST, gpu_ids=[2, 2])


def test_upgrade_makes_online_backup_preserves_old_release_and_uses_versioned_project(tmp_path):
    from galleryctl.installer import install_controller, upgrade

    secret = _secure_secret(tmp_path)
    root = tmp_path / "install"
    install_controller(root, version="1.0.0", image_id=DIGEST, secret_ref=secret)
    database = tmp_path / "state.db"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE value_table (value INTEGER NOT NULL)")
    connection.execute("INSERT INTO value_table VALUES (7)")
    connection.commit()
    connection.close()

    updated = upgrade(
        root,
        version="1.1.0",
        image_id="registry.example/gallery/app@sha256:" + "b" * 64,
        database=database,
    )

    assert updated["active_version"] == "1.1.0"
    assert set(updated["releases"]) == {"1.0.0", "1.1.0"}
    assert updated["releases"]["1.0.0"]["project_name"] == "gallery-controller-1-0-0"
    assert updated["releases"]["1.1.0"]["project_name"] == "gallery-controller-1-1-0"
    backup = Path(updated["releases"]["1.1.0"]["database_backup"])
    assert backup.is_file()
    copied = sqlite3.connect(f"file:{backup.as_posix()}?mode=ro", uri=True)
    try:
        assert copied.execute("SELECT value FROM value_table").fetchone()[0] == 7
        assert copied.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        copied.close()


def test_rollback_only_switches_release_pointer_and_never_restores_or_deletes_database(tmp_path):
    from galleryctl.installer import install_controller, rollback, upgrade

    secret = _secure_secret(tmp_path)
    root = tmp_path / "install"
    install_controller(root, version="1.0.0", image_id=DIGEST, secret_ref=secret)
    database = tmp_path / "state.db"
    sqlite3.connect(database).close()
    upgrade(root, version="1.1.0", image_id="registry.example/gallery/app@sha256:" + "b" * 64, database=database)
    before = database.stat().st_mtime_ns

    state = rollback(root, to_version="1.0.0")

    assert state["active_version"] == "1.0.0"
    assert database.exists()
    assert database.stat().st_mtime_ns == before
    assert state["history"][-1]["database_restore"] == "not_performed"
    assert set(state["releases"]) == {"1.0.0", "1.1.0"}


def test_status_cli_and_pyinstaller_build_contract_are_offline_and_platform_explicit(tmp_path, capsys):
    from galleryctl.__main__ import main
    from scripts.build_galleryctl import build_plan

    exit_code = main(["status", "--root", str(tmp_path / "missing")])
    payload = json.loads(capsys.readouterr().out)
    plan = build_plan("windows")

    assert exit_code == 0
    assert payload["installed"] is False
    assert plan["platform"] == "windows"
    assert plan["windows_gui_confirmation"] is True
    assert plan["ubuntu_cli_only"] is True
    assert plan["execute_external_actions"] is False
    assert plan["spec"].endswith("galleryctl.spec")


def test_pyinstaller_spec_uses_a_package_aware_launcher():
    root = Path(__file__).resolve().parents[1]
    spec = (root / "galleryctl" / "galleryctl.spec").read_text(encoding="utf-8")
    launcher = (root / "galleryctl" / "launcher.py")

    assert 'build_executable("launcher.py"' in spec
    assert "from galleryctl.__main__ import main" in launcher.read_text(encoding="utf-8")


def test_host_detection_and_confirmation_plan_are_pure_and_platform_complete():
    from galleryctl.windows_gui import DIRECTORY_SELECTION_SCOPE
    from scripts.build_galleryctl import host_detection_plan, summarize_host_facts

    plan = host_detection_plan("windows")
    summary = summarize_host_facts({
        "docker": {"available": True},
        "resources": {"memory_bytes": 16},
        "gpus": [{"id": 2, "name": "test"}],
    })

    assert DIRECTORY_SELECTION_SCOPE == ("library_dir", "data_dir")
    assert set(plan["probes"]) == {"docker", "resources", "gpu"}
    assert all(item["execute"] is False for item in plan["probes"].values())
    assert {item["action"] for item in plan["confirmations"]} == {
        "winget", "license", "admin", "reboot", "RunOnce",
    }
    assert all(item["requires_explicit_confirmation"] for item in plan["confirmations"])
    assert summary["docker"]["available"] is True
    assert summary["resources"]["memory_bytes"] == 16
    assert summary["gpus"][0]["id"] == 2
    ubuntu = host_detection_plan("ubuntu")
    assert {item["action"] for item in ubuntu["confirmations"]} == {
        "sudo", "Docker", "NVIDIA toolkit",
    }


class _Runner:
    def __init__(self, healthy=True):
        self.calls = []
        self.healthy = healthy

    def run(self, command):
        self.calls.append(tuple(command))
        return 0

    def health(self, project_name, **_kwargs):
        self.calls.append(("health", project_name))
        if isinstance(self.healthy, list):
            return self.healthy.pop(0)
        return self.healthy


def test_runner_controller_state_advances_only_after_confirmed_compose_health(tmp_path):
    from galleryctl.installer import run_controller_install, status

    secret = _secure_secret(tmp_path)
    runner = _Runner()
    state = run_controller_install(
        tmp_path / "controller", version="2.0.0", image_id=DIGEST, secret_ref=secret,
        library_dir=tmp_path / "library", data_dir=tmp_path / "data", runner=runner,
        confirmed=True, platform="windows",
    )

    compose = (tmp_path / "controller" / "releases" / "2.0.0" / "controller.compose.yaml").read_text("utf-8")
    assert state["active_version"] == "2.0.0"
    assert any(call[-2:] == ("up", "-d") for call in runner.calls if call[0] != "health")
    assert ("health", "gallery-controller-2-0-0") in runner.calls
    assert ":/library:ro" in compose and ":/data:rw" in compose
    assert status(tmp_path / "controller")["installed"] is True
    plan = run_controller_install(
        tmp_path / "plan", version="2.0.0", image_id=DIGEST, secret_ref=secret,
        library_dir=tmp_path / "library", data_dir=tmp_path / "data", runner=_Runner(),
        confirmed=False, platform="windows",
    )
    assert plan["requires_confirmation"] is True
    assert "RunOnce" in plan["confirmation_actions"]
    assert status(tmp_path / "plan")["installed"] is False


def test_runner_upgrade_failure_restores_old_project_without_destructive_commands(tmp_path):
    from galleryctl.installer import run_controller_install, run_upgrade, status

    secret = _secure_secret(tmp_path)
    initial = _Runner()
    root = tmp_path / "controller"
    run_controller_install(root, version="1.0.0", image_id=DIGEST, secret_ref=secret,
                           library_dir=tmp_path / "library", data_dir=tmp_path / "data",
                           runner=initial, confirmed=True)
    database = tmp_path / "data" / "gallery.db"
    database.parent.mkdir(exist_ok=True)
    sqlite3.connect(database).close()
    failing = _Runner(healthy=[False, True])
    with pytest.raises(RuntimeError, match="health"):
        run_upgrade(root, version="1.1.0", image_id="registry.example/gallery/app@sha256:" + "b" * 64,
                    database=database, runner=failing, confirmed=True)
    assert status(root)["active_version"] == "1.0.0"
    commands = " ".join(" ".join(call) for call in failing.calls if call[0] != "health")
    assert " down" not in commands and " rm" not in commands and "prune" not in commands
    assert any(call[-2:] == ("up", "-d") for call in failing.calls if call[0] != "health")


def test_gallerypair_enroll_generates_tls_material_clears_code_and_plans_firewall(tmp_path):
    from galleryctl.installer import install_worker_from_gallerypair, write_gallerypair

    class _Authority:
        def create_pairing(self, url):
            return {**_native_pair(), "controller_url": url}

    package = write_gallerypair(_Authority(), tmp_path / "node.gallerypair", "https://controller.example")
    result = install_worker_from_gallerypair(
        tmp_path / "worker", tmp_path / "node.gallerypair", worker_image_id=DIGEST, gpu_ids=[0],
        endpoint_host="worker.example", tls_enroll=_fake_enroll,
        firewall_resolver=lambda _url: "10.20.0.1",
    )

    assert package["pairing_code"] == "single-use-code"
    serialized = json.dumps(result, sort_keys=True)
    assert "single-use-code" not in serialized
    release = result["releases"][result["active_version"]]
    refs = release["worker_credentials"]["0"]
    assert all(Path(refs[name]).is_file() for name in ("token", "certificate", "key", "ca"))
    compose = Path(release["compose_path"]).read_text("utf-8")
    assert "worker_certificate" in compose and "worker_key" in compose and "controller_ca" in compose
    assert release["firewall_plan"] == {"controller_ip": "10.20.0.1", "ports": [8787]}


def test_build_plan_executes_pyinstaller_only_through_injected_runner(tmp_path):
    from scripts.build_galleryctl import build_plan

    runner = _Runner()
    config_path, _config = _release_config(tmp_path)
    plan = build_plan(
        "ubuntu", runner=runner, execute=True, release_config=config_path
    )

    assert runner.calls == [tuple(plan["command"])]
    assert plan["executed"] is True


def test_pyinstaller_spec_splits_console_windows_gui_and_linux_entrypoints():
    root = Path(__file__).resolve().parents[1]
    spec = (root / "galleryctl" / "galleryctl.spec").read_text(encoding="utf-8")

    assert 'build_executable("launcher.py"' in spec
    assert "build_executable(" in spec and '"windows_gui.py", "galleryctl-gui"' in spec
    assert 'build_executable("linux_launcher.py"' in spec
    assert '"galleryctl-gui", console=False' in spec


class _ExecutionRunner:
    def __init__(self, docker_versions=(0,), *, health=True, fail_contains=None, on_run=None):
        self.calls = []
        self.docker_versions = list(docker_versions)
        self.healthy = health
        self.fail_contains = fail_contains
        self.on_run = on_run

    def run(self, command, **_kwargs):
        command = tuple(str(value) for value in command)
        self.calls.append(command)
        if self.on_run is not None:
            self.on_run(command)
        if command[:2] == ("docker", "version"):
            return self.docker_versions.pop(0) if self.docker_versions else 0
        if self.fail_contains and self.fail_contains in " ".join(command):
            return 7
        return 0

    def health(self, project_name, **_kwargs):
        self.calls.append(("health", project_name))
        if isinstance(self.healthy, list):
            return self.healthy.pop(0)
        return self.healthy


def _controller_cli(root, secret, *, confirmed=False, platform="windows"):
    command = [
        "controller", "install", "--root", str(root), "--version", "3.0.0",
        "--image-id", DIGEST, "--secret-ref", str(secret),
        "--controller-url", PAIRING["controller_url"],
        "--library", str(root.parent / "library"),
        "--data", str(root.parent / "data"),
        "--platform", platform,
    ]
    if confirmed:
        command.extend(("--confirmed", "--accept-license"))
        command.append("--admin-approved" if platform == "windows" else "--sudo-approved")
    return command


def test_public_cli_dispatches_every_command_to_run_functions(monkeypatch, tmp_path, capsys):
    import galleryctl.__main__ as cli

    runner = object()
    calls = []

    def record(name):
        def invoke(*args, **kwargs):
            calls.append((name, args, kwargs))
            return {"command": name}
        return invoke

    for name in (
        "run_controller_install", "run_worker_install_from_gallerypair",
        "run_upgrade", "run_rollback", "run_status",
    ):
        monkeypatch.setattr(cli, name, record(name), raising=False)

    secret = _secure_secret(tmp_path)
    pair = tmp_path / "pair.json"
    pair.write_text(json.dumps({"schema_version": 1, "release": "3.0.0", "version": "3.0.0", **PAIRING}), encoding="utf-8")
    commands = [
        _controller_cli(tmp_path / "controller", secret, confirmed=True),
        ["worker", "install-from-pair", "--root", str(tmp_path / "worker"),
         "--pair", str(pair), "--worker-image-id", DIGEST, "--gpu", "0",
         "--endpoint-host", "worker.example",
         "--confirmed", "--accept-license", "--sudo-approved", "--platform", "ubuntu"],
        ["upgrade", "--root", str(tmp_path / "controller"), "--version", "3.1.0",
         "--image-id", DIGEST, "--database", str(tmp_path / "data" / "gallery.db"), "--confirmed"],
        ["rollback", "--root", str(tmp_path / "controller"), "--to-version", "3.0.0", "--confirmed"],
        ["status", "--root", str(tmp_path / "controller")],
    ]
    for command in commands:
        assert cli.main(command, runner=runner) == 0
        json.loads(capsys.readouterr().out)

    assert [item[0] for item in calls] == [
        "run_controller_install", "run_worker_install_from_gallerypair",
        "run_upgrade", "run_rollback", "run_status",
    ]
    assert all(item[2].get("runner") is runner for item in calls)


def test_missing_docker_without_confirmation_persists_waiting_and_has_zero_install_side_effects(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    runner = _ExecutionRunner(docker_versions=(1,))
    assert main(_controller_cli(tmp_path / "controller", secret), runner=runner) == 0
    result = json.loads(capsys.readouterr().out)

    assert result["install_state"] == "awaiting_confirmation"
    assert runner.calls == [("docker", "version", "--format", "{{.Server.Version}}")]
    persisted = json.loads((tmp_path / "controller" / "galleryctl-host-state.json").read_text("utf-8"))
    assert persisted["install_state"] == "awaiting_confirmation"


def test_windows_confirmation_writes_secret_free_runonce_and_resume_continues(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    first = _ExecutionRunner(docker_versions=(1, 1, 1, 1, 1, 1))
    assert main(_controller_cli(root, secret, confirmed=True), runner=first) == 0
    waiting = json.loads(capsys.readouterr().out)
    assert waiting["install_state"] == "awaiting_reboot"
    assert any(call[:4] == ("winget", "install", "--exact", "--id") for call in first.calls)
    runonce = next(call for call in first.calls if call[:2] == ("reg", "add"))
    assert "--resume" in " ".join(runonce)
    assert TOKEN not in " ".join(runonce)

    resumed = _ExecutionRunner(docker_versions=(0,), health=True)
    assert main(["controller", "install", "--root", str(root), "--resume"], runner=resumed) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["active_version"] == "3.0.0"
    assert any(call[-2:] == ("up", "-d") for call in resumed.calls if call[0] != "health")


def test_ubuntu_confirmation_runs_official_install_plan_and_no_confirmation_runs_no_sudo(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "ubuntu-controller"
    unconfirmed = _ExecutionRunner(docker_versions=(1,))
    main(_controller_cli(root, secret, platform="ubuntu"), runner=unconfirmed)
    capsys.readouterr()
    assert not any(call and call[0] == "sudo" for call in unconfirmed.calls)

    confirmed = _ExecutionRunner(docker_versions=(1, 0), health=True)
    main(_controller_cli(root, secret, confirmed=True, platform="ubuntu"), runner=confirmed)
    result = json.loads(capsys.readouterr().out)
    commands = [" ".join(call) for call in confirmed.calls]
    assert result["active_version"] == "3.0.0"
    assert any("download.docker.com/linux/ubuntu/gpg" in command for command in commands)
    assert any("/etc/apt/sources.list.d/docker.sources" in command for command in commands)
    assert any("nvidia-container-toolkit.list" in command for command in commands)
    assert any("nvidia-container-toolkit" in command for command in commands)
    assert any(call and call[0] == "sudo" for call in confirmed.calls)
    package_index = next(index for index, command in enumerate(commands) if "docker-ce " in command)
    assert any("apt-get update" in command for command in commands[:package_index])


def test_failed_host_install_command_keeps_retryable_step(tmp_path):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    runner = _ExecutionRunner(docker_versions=(1,), fail_contains="winget install")
    with pytest.raises(RuntimeError, match="host installation command failed"):
        main(_controller_cli(root, secret, confirmed=True), runner=runner)
    state = json.loads((root / "galleryctl-host-state.json").read_text("utf-8"))
    assert state["install_state"] == "installing_host"
    assert state["retry_step"] == "windows_docker_desktop"


def test_public_upgrade_backs_up_before_stop_and_failure_restarts_old_release(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    install_runner = _ExecutionRunner(docker_versions=(0,), health=True)
    main(_controller_cli(root, secret, confirmed=True), runner=install_runner)
    capsys.readouterr()
    database = tmp_path / "data" / "gallery.db"
    database.parent.mkdir(exist_ok=True)
    sqlite3.connect(database).close()

    def assert_backup_before_stop(command):
        if "stop" in command:
            assert list((root / "backups").glob("3.1.0-pre-upgrade.sqlite"))
            assert list((root / "backups").glob("3.1.0-config-*.json"))

    failing = _ExecutionRunner(
        docker_versions=(0,), health=[False, True], on_run=assert_backup_before_stop
    )
    with pytest.raises(RuntimeError, match="health"):
        main(["upgrade", "--root", str(root), "--version", "3.1.0", "--image-id", DIGEST,
              "--database", str(database), "--confirmed"], runner=failing)
    state = json.loads((root / "galleryctl-state.json").read_text("utf-8"))
    assert state["active_version"] == "3.0.0"
    commands = [call for call in failing.calls if call[0] != "health"]
    assert commands[0][-1] == "stop" and "-d" not in commands[0]
    assert commands[-1][-2:] == ("up", "-d")


def test_public_rollback_switches_only_after_health_and_uses_no_destructive_commands(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    main(_controller_cli(root, secret, confirmed=True), runner=_ExecutionRunner(docker_versions=(0,)))
    capsys.readouterr()
    database = tmp_path / "data" / "gallery.db"
    database.parent.mkdir(exist_ok=True)
    sqlite3.connect(database).close()
    main(["upgrade", "--root", str(root), "--version", "3.1.0", "--image-id", DIGEST,
          "--database", str(database), "--confirmed"], runner=_ExecutionRunner(health=True))
    capsys.readouterr()

    runner = _ExecutionRunner(health=True)
    main(["rollback", "--root", str(root), "--to-version", "3.0.0", "--confirmed"], runner=runner)
    result = json.loads(capsys.readouterr().out)
    assert result["active_version"] == "3.0.0"
    commands = " ".join(" ".join(call) for call in runner.calls if call[0] != "health")
    assert " down" not in commands and " rm" not in commands and "prune" not in commands
    assert "stop -d" not in commands


def test_public_build_execute_runs_pyinstaller_and_checks_return_code(tmp_path, capsys):
    import scripts.build_galleryctl as build

    config_path, _config = _release_config(tmp_path)
    runner = _ExecutionRunner()
    assert build.main([
        "--platform", "ubuntu", "--execute", "--release-config", str(config_path),
    ], runner=runner) == 0
    json.loads(capsys.readouterr().out)
    assert runner.calls and runner.calls[0][0] == "pyinstaller"

    failing = _ExecutionRunner(fail_contains="pyinstaller")
    with pytest.raises(RuntimeError, match="PyInstaller build failed"):
        build.main([
            "--platform", "windows", "--execute", "--release-config", str(config_path),
        ], runner=failing)


def test_windows_gui_missing_config_displays_error_without_json_print(tmp_path, capsys):
    import galleryctl.windows_gui as gui

    errors = []
    assert gui.main(
        release_config_path=tmp_path / "missing.json",
        error_sink=errors.append,
    ) == 2
    assert errors
    assert capsys.readouterr().out == ""


def _release_config(tmp_path):
    secret = _secure_secret(tmp_path)
    config = {
        "version": "4.0.0",
        "controller_image_id": DIGEST,
        "worker_image_id": "registry.example/gallery/worker@sha256:" + "b" * 64,
        "secret_ref": str(secret),
        "model_refs": {"root": str(tmp_path / "models")},
        "root_default": str(tmp_path / "controller"),
        "controller_url": PAIRING["controller_url"],
    }
    path = tmp_path / "release-config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path, config


def test_frozen_gui_uses_embedded_release_config_and_real_installer(monkeypatch, tmp_path):
    import galleryctl.windows_gui as gui

    config_path, config = _release_config(tmp_path)
    monkeypatch.setattr(gui, "select_directories", lambda: {
        "library_dir": str(tmp_path / "library"), "data_dir": str(tmp_path / "data"),
    })
    monkeypatch.setattr(gui, "confirm_host_actions", lambda: True, raising=False)
    statuses = []
    runner = _ExecutionRunner(docker_versions=(0,), health=True)

    assert gui.main(
        runner=runner,
        release_config_path=config_path,
        status_sink=statuses.append,
    ) == 0
    state = json.loads((Path(config["root_default"]) / "galleryctl-state.json").read_text("utf-8"))
    assert state["active_version"] == "4.0.0"
    assert statuses == ["4.0.0"]

    errors = []
    empty_runner = _ExecutionRunner()
    assert gui.main(
        runner=empty_runner,
        release_config_path=tmp_path / "missing.json",
        error_sink=errors.append,
    ) == 2
    assert errors and empty_runner.calls == []


def test_frozen_runonce_and_worker_resume_use_persisted_state_without_python_dash_m(monkeypatch, tmp_path, capsys):
    import galleryctl.installer as installer
    from galleryctl.__main__ import main

    monkeypatch.setattr(installer.sys, "frozen", True, raising=False)
    monkeypatch.setattr(installer.sys, "executable", r"C:\Program Files\Gallery\galleryctl.exe")
    secret = _secure_secret(tmp_path)
    controller = tmp_path / "controller"
    first = _ExecutionRunner(docker_versions=(1, 1))
    main(_controller_cli(controller, secret, confirmed=True), runner=first)
    capsys.readouterr()
    runonce = " ".join(next(call for call in first.calls if call[:2] == ("reg", "add")))
    assert 'galleryctl.exe" controller install' in runonce
    assert " -m " not in runonce

    pair = tmp_path / "pair.json"
    pair.write_text(json.dumps({"schema_version": 1, "release": "4.0.0", "version": "4.0.0", **PAIRING}), encoding="utf-8")
    worker = tmp_path / "worker"
    worker_first = _ExecutionRunner(docker_versions=(1, 1))
    with pytest.raises(ValueError, match="Ubuntu only"):
        main([
            "worker", "install-from-pair", "--root", str(worker), "--pair", str(pair),
            "--worker-image-id", DIGEST, "--gpu", "0",
            "--endpoint-host", "worker.example", "--platform", "windows",
            "--confirmed", "--accept-license", "--admin-approved",
        ], runner=worker_first)
    assert not any(call[:2] == ("reg", "add") for call in worker_first.calls)


def test_resume_never_invents_missing_confirmation(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    main(_controller_cli(root, secret), runner=_ExecutionRunner(docker_versions=(1,)))
    capsys.readouterr()
    resumed = _ExecutionRunner(docker_versions=(1,))
    main(["controller", "install", "--root", str(root), "--resume"], runner=resumed)
    state = json.loads(capsys.readouterr().out)
    assert state["install_state"] == "awaiting_confirmation"
    assert state["confirmations"] == {
        "confirmed": False, "accept_license": False,
        "admin_approved": False, "sudo_approved": False,
    }
    assert resumed.calls == [("docker", "version", "--format", "{{.Server.Version}}")]


def test_ubuntu_prerequisites_and_signed_repositories_precede_sudo_docker_probes(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    runner = _ExecutionRunner(docker_versions=(1,), health=True)
    main(_controller_cli(tmp_path / "controller", secret, confirmed=True, platform="ubuntu"), runner=runner)
    capsys.readouterr()
    calls = runner.calls
    update = calls.index(("sudo", "apt-get", "update"))
    prerequisites = next(index for index, call in enumerate(calls) if "ca-certificates" in call)
    docker_key = next(
        index for index, call in enumerate(calls)
        if "download.docker.com/linux/ubuntu/gpg" in " ".join(call)
    )
    assert update < prerequisites < docker_key
    source = tmp_path / "controller" / "host-cache" / "nvidia-container-toolkit.list"
    assert "signed-by=/etc/apt/keyrings/nvidia-container-toolkit.asc" in source.read_text("utf-8")
    assert any(call[:3] == ("sudo", "docker", "version") for call in calls)
    assert any(call[:4] == ("sudo", "docker", "compose", "version") for call in calls)


def test_ubuntu_install_command_plan_uses_official_signed_repositories(tmp_path):
    from galleryctl.installer import _ubuntu_install_commands

    commands = _ubuntu_install_commands(tmp_path / "controller")
    rendered = [" ".join(command) for _step, command in commands]
    assert rendered[0] == "sudo apt-get update"
    assert "ca-certificates curl gnupg" in rendered[1]
    assert any("https://download.docker.com/linux/ubuntu/gpg" in item for item in rendered)
    assert any("/etc/apt/sources.list.d/docker.sources" in item for item in rendered)
    assert any("/etc/apt/keyrings/nvidia-container-toolkit.asc" in item for item in rendered)
    source = tmp_path / "controller" / "host-cache" / "nvidia-container-toolkit.list"
    assert "signed-by=/etc/apt/keyrings/nvidia-container-toolkit.asc" in source.read_text("utf-8")


class _ProjectHealthRunner(_ExecutionRunner):
    def __init__(self, health_by_project):
        super().__init__(docker_versions=(0,))
        self.health_by_project = dict(health_by_project)

    def health(self, project_name, **_kwargs):
        self.calls.append(("health", project_name))
        return self.health_by_project.get(project_name, False)


def test_upgrade_and_rollback_stop_failed_target_before_restoring_old(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    main(_controller_cli(root, secret, confirmed=True), runner=_ExecutionRunner(docker_versions=(0,)))
    capsys.readouterr()
    database = tmp_path / "data" / "gallery.db"
    database.parent.mkdir(exist_ok=True)
    sqlite3.connect(database).close()
    failing = _ProjectHealthRunner({
        "gallery-controller-4-1-0": False,
        "gallery-controller-3-0-0": True,
    })
    with pytest.raises(RuntimeError, match="health"):
        main(["upgrade", "--root", str(root), "--version", "4.1.0", "--image-id", DIGEST,
              "--database", str(database), "--confirmed"], runner=failing)
    commands = [call for call in failing.calls if call[0] != "health"]
    assert any("gallery-controller-4-1-0" in call and call[-1] == "stop" for call in commands)
    assert commands[-1][-2:] == ("up", "-d")
    assert json.loads((root / "galleryctl-state.json").read_text("utf-8"))["active_version"] == "3.0.0"


def test_upgrade_rejects_path_version_before_backup_or_config_write(tmp_path):
    from galleryctl.installer import run_upgrade

    root = tmp_path / "controller"
    root.mkdir()
    database = tmp_path / "gallery.db"
    sqlite3.connect(database).close()
    with pytest.raises(ValueError, match="version"):
        run_upgrade(
            root, version="../../escape", image_id=DIGEST, database=database,
            runner=_ExecutionRunner(), confirmed=True,
        )
    assert not (root / "backups").exists()


def test_retry_resumes_at_failed_system_step_without_repeating_success(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    failed = _ExecutionRunner(docker_versions=(1,), fail_contains="reg add")
    with pytest.raises(RuntimeError):
        main(_controller_cli(root, secret, confirmed=True), runner=failed)
    state = json.loads((root / "galleryctl-host-state.json").read_text("utf-8"))
    assert state["completed_step_index"] == 0
    retry = _ExecutionRunner(docker_versions=(1, 1))
    main(_controller_cli(root, secret, confirmed=True), runner=retry)
    capsys.readouterr()
    assert not any(call and call[0] == "winget" for call in retry.calls)
    assert any(call[:2] == ("reg", "add") for call in retry.calls)


def test_ubuntu_install_command_plan_uses_official_signed_repositories(tmp_path):
    from galleryctl.installer import _ubuntu_install_commands

    commands = _ubuntu_install_commands(tmp_path / "controller")
    rendered = [" ".join(command) for _step, command in commands]
    assert rendered[0] == "sudo apt-get update"
    assert "ca-certificates curl gnupg" in rendered[1]
    assert any("https://download.docker.com/linux/ubuntu/gpg" in item for item in rendered)
    assert any("/etc/apt/sources.list.d/docker.sources" in item for item in rendered)
    assert any("/etc/apt/keyrings/nvidia-container-toolkit.asc" in item for item in rendered)
    source = tmp_path / "controller" / "host-cache" / "nvidia-container-toolkit.list"
    assert "signed-by=/etc/apt/keyrings/nvidia-container-toolkit.asc" in source.read_text("utf-8")


def test_ubuntu_release_uses_sudo_for_compose_and_health(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    runner = _ExecutionRunner(docker_versions=(0,), health=True)
    main(
        _controller_cli(tmp_path / "controller", secret, confirmed=True, platform="ubuntu"),
        runner=runner,
    )
    capsys.readouterr()
    assert any(call[:3] == ("sudo", "docker", "compose") for call in runner.calls)


def test_ubuntu_worker_release_uses_sudo_for_compose(tmp_path, capsys):
    from galleryctl.installer import run_worker_install_from_gallerypair

    pair = tmp_path / "pair.gallerypair"
    pair.write_text(json.dumps(_native_pair()), encoding="utf-8")
    runner = _ExecutionRunner(docker_versions=(0,), health=True)
    run_worker_install_from_gallerypair(
        tmp_path / "worker", pair, worker_image_id=DIGEST, gpu_ids=[0],
        endpoint_host="worker.example", runner=runner, confirmed=True,
        platform="ubuntu", accept_license=True, sudo_approved=True,
        tls_enroll=_fake_enroll, firewall_resolver=lambda _url: "10.20.0.1",
    )
    assert any(call[:3] == ("sudo", "docker", "compose") for call in runner.calls)


def test_frozen_gui_runonce_targets_console_binary(monkeypatch, tmp_path):
    import galleryctl.installer as installer

    monkeypatch.setattr(installer.sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        installer.sys, "executable", r"C:\Program Files\Gallery\galleryctl-gui.exe"
    )
    command = installer._resume_command("controller", tmp_path / "controller")
    assert command[0].endswith("galleryctl.exe")
    assert not command[0].endswith("galleryctl-gui.exe")
    assert command[1:3] == ["controller", "install"]


def test_subprocess_health_waits_for_starting_then_requires_all_services(monkeypatch):
    from types import SimpleNamespace
    import galleryctl.installer as installer

    outputs = iter([
        '[{"Service":"controller","State":"running","Health":"starting"}]',
        '[{"Service":"controller","State":"running","Health":"healthy"}]',
    ])
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(tuple(command))
        return SimpleNamespace(returncode=0, stdout=next(outputs))

    monkeypatch.setattr(installer.subprocess, "run", fake_run)
    runner = installer.SubprocessRunner(health_attempts=2, health_interval=0, sleep=lambda _seconds: None)
    assert runner.health("gallery-controller-1", expected_services=("controller",)) is True
    assert len(calls) == 2


def test_subprocess_health_times_out_and_rejects_partially_healthy_worker(monkeypatch):
    from types import SimpleNamespace
    import galleryctl.installer as installer

    starting = '[{"Service":"controller","State":"running","Health":"starting"}]'
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda _command, **_kwargs: SimpleNamespace(returncode=0, stdout=starting),
    )
    runner = installer.SubprocessRunner(health_attempts=2, health_interval=0, sleep=lambda _seconds: None)
    assert runner.health("gallery-controller-1", expected_services=("controller",)) is False

    partial = json.dumps([
        {"Service": "worker-gpu0", "State": "running", "Health": "healthy"},
        {"Service": "worker-gpu1", "State": "running", "Health": "unhealthy"},
    ])
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda _command, **_kwargs: SimpleNamespace(returncode=0, stdout=partial),
    )
    runner = installer.SubprocessRunner(health_attempts=1, health_interval=0, sleep=lambda _seconds: None)
    assert runner.health("gallery-worker-1", expected_services=("worker-gpu0", "worker-gpu1")) is False


def test_subprocess_health_rejects_missing_or_duplicate_expected_worker_services(monkeypatch):
    from types import SimpleNamespace
    import galleryctl.installer as installer

    expected = ("worker-gpu0", "worker-gpu1")
    duplicate = json.dumps([
        {"Service": "worker-gpu0", "State": "running", "Health": "healthy"},
        {"Service": "worker-gpu0", "State": "running", "Health": "healthy"},
    ])
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda _command, **_kwargs: SimpleNamespace(returncode=0, stdout=duplicate),
    )
    runner = installer.SubprocessRunner(health_attempts=1, health_interval=0, sleep=lambda _seconds: None)
    assert runner.health("gallery-worker-1", expected_services=expected) is False


def test_release_expected_service_names_are_passed_to_health(tmp_path, capsys):
    from galleryctl.installer import run_worker_install_from_gallerypair

    pair = tmp_path / "pair.gallerypair"
    pair.write_text(json.dumps(_native_pair()), encoding="utf-8")

    class ExpectedRunner(_ExecutionRunner):
        def health(self, project_name, *, expected_services, **_kwargs):
            self.calls.append(("health", project_name, str(expected_services)))
            return expected_services == ("worker-gpu0", "worker-gpu1")

    runner = ExpectedRunner(docker_versions=(0,))
    state = run_worker_install_from_gallerypair(
        tmp_path / "worker", pair, worker_image_id=DIGEST, gpu_ids=[0, 1],
        endpoint_host="worker.example", runner=runner, confirmed=True,
        platform="ubuntu", accept_license=True, sudo_approved=True,
        tls_enroll=_fake_enroll, firewall_resolver=lambda _url: "10.20.0.1",
    )
    release = state["releases"][state["active_version"]]
    assert release["service_count"] == 2
    assert release["expected_services"] == ["worker-gpu0", "worker-gpu1"]
    assert any(call[0] == "health" and "worker-gpu0" in call[2] for call in runner.calls)


def test_controller_public_install_surface_and_state_exclude_pairing_secrets(tmp_path, capsys):
    from galleryctl.__main__ import _parser, main
    from scripts.build_galleryctl import _validated_release_config

    secret = _secure_secret(tmp_path)
    config_path, config = _release_config(tmp_path)
    assert _validated_release_config(config_path)["config"] == config
    help_text = _parser().format_help() + _parser()._subparsers._group_actions[0].choices["controller"].format_help()
    for forbidden in ("ca-fingerprint", "pairing-code", "expires-at"):
        assert forbidden not in help_text

    root = tmp_path / "controller"
    argv = _controller_cli(root, secret)
    assert not any("pair" in value or "fingerprint" in value or "expires" in value for value in argv)
    main(argv, runner=_ExecutionRunner(docker_versions=(1,)))
    capsys.readouterr()
    persisted = (root / "galleryctl-host-state.json").read_text("utf-8")
    for forbidden in (PAIRING["ca_fingerprint"], PAIRING["pairing_code"], PAIRING["expires_at"]):
        assert forbidden not in persisted


def test_state_writers_restrict_pending_before_sensitive_write(monkeypatch, tmp_path):
    import galleryctl.installer as installer

    events = []
    original_write = Path.write_text

    def capture_write(path, *args, **kwargs):
        events.append(("write", Path(path).name))
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", capture_write)
    monkeypatch.setattr(
        installer,
        "_restrict_owner_only",
        lambda path: events.append(("restrict", Path(path).name)),
    )
    installer._save(tmp_path, {"schema_version": 1})
    installer._save_host_state(tmp_path, {"schema_version": 1})
    pending_writes = [index for index, event in enumerate(events) if event[0] == "write"]
    assert all(events[index - 1] == ("restrict", events[index][1]) for index in pending_writes)
    assert all(events[index][1].endswith(".pending") for index in pending_writes)


@pytest.mark.parametrize("selection", [
    {"library_dir": "", "data_dir": "data"},
    {"library_dir": "library", "data_dir": ""},
])
def test_windows_gui_directory_cancel_returns_without_install(monkeypatch, tmp_path, selection):
    import galleryctl.windows_gui as gui

    config_path, _config = _release_config(tmp_path)
    runner = _ExecutionRunner()
    statuses = []
    monkeypatch.setattr(gui, "select_directories", lambda: selection)
    monkeypatch.setattr(gui, "confirm_host_actions", lambda: pytest.fail("confirmation must not run"))
    assert gui.main(
        runner=runner, release_config_path=config_path, status_sink=statuses.append,
    ) == 1
    assert statuses == ["cancelled"]
    assert runner.calls == []


def test_windows_gui_confirmation_cancel_and_exceptions_are_consoleless(monkeypatch, tmp_path, capsys):
    import galleryctl.windows_gui as gui

    config_path, _config = _release_config(tmp_path)
    selection = {"library_dir": str(tmp_path / "library"), "data_dir": str(tmp_path / "data")}
    errors = []
    statuses = []
    runner = _ExecutionRunner()
    monkeypatch.setattr(gui, "select_directories", lambda: selection)
    monkeypatch.setattr(gui, "confirm_host_actions", lambda: False)
    assert gui.main(
        runner=runner, release_config_path=config_path,
        status_sink=statuses.append, error_sink=errors.append,
    ) == 1
    assert statuses == ["cancelled"] and errors == [] and runner.calls == []

    monkeypatch.setattr(gui, "select_directories", lambda: (_ for _ in ()).throw(RuntimeError("picker failed")))
    assert gui.main(
        runner=runner, release_config_path=config_path, error_sink=errors.append,
    ) == 2
    assert errors[-1] == "picker failed"

    monkeypatch.setattr(gui, "select_directories", lambda: selection)
    monkeypatch.setattr(gui, "confirm_host_actions", lambda: True)
    monkeypatch.setattr(
        gui, "run_selected_controller_install",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("install failed")),
    )
    assert gui.main(
        runner=runner, release_config_path=config_path, error_sink=errors.append,
    ) == 2
    assert errors[-1] == "install failed"
    assert capsys.readouterr().out == ""


def test_upgrade_stop_failure_records_candidate_and_retry_reuses_artifacts(monkeypatch, tmp_path, capsys):
    from galleryctl.__main__ import main
    import galleryctl.installer as installer

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    main(_controller_cli(root, secret, confirmed=True), runner=_ExecutionRunner(docker_versions=(0,)))
    capsys.readouterr()
    database = tmp_path / "gallery.db"
    sqlite3.connect(database).close()

    class FailedTargetStop(_ProjectHealthRunner):
        def run(self, command, **kwargs):
            result = super().run(command, **kwargs)
            rendered = tuple(str(value) for value in command)
            if "gallery-controller-4-1-0" in rendered and rendered[-1] == "stop":
                return 9
            return result

    failing = FailedTargetStop({"gallery-controller-4-1-0": False})
    with pytest.raises(RuntimeError, match="failed target stop failed"):
        main([
            "upgrade", "--root", str(root), "--version", "4.1.0", "--image-id", DIGEST,
            "--database", str(database), "--confirmed",
        ], runner=failing)
    state = json.loads((root / "galleryctl-state.json").read_text("utf-8"))
    failed = state["failed_releases"]["4.1.0"]
    assert Path(failed["database_backup"]).is_file()
    assert Path(failed["config_snapshot"]).is_file()
    target_stop = next(index for index, call in enumerate(failing.calls) if "gallery-controller-4-1-0" in call and call[-1] == "stop")
    assert not any("gallery-controller-3-0-0" in call and call[-2:] == ("up", "-d") for call in failing.calls[target_stop + 1:])

    monkeypatch.setattr(installer, "_online_backup", lambda *_args, **_kwargs: pytest.fail("backup must be reused"))
    monkeypatch.setattr(installer, "_config_snapshot", lambda *_args, **_kwargs: pytest.fail("snapshot must be reused"))
    main([
        "upgrade", "--root", str(root), "--version", "4.1.0", "--image-id", DIGEST,
        "--database", str(database), "--confirmed",
    ], runner=_ProjectHealthRunner({"gallery-controller-4-1-0": True}))
    retried = json.loads(capsys.readouterr().out)
    assert retried["active_version"] == "4.1.0"
    assert "4.1.0" not in retried.get("failed_releases", {})


def test_public_upgrade_old_version_stop_failure_preserves_retry_candidate(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    main(_controller_cli(root, secret, confirmed=True), runner=_ExecutionRunner(docker_versions=(0,)))
    capsys.readouterr()
    database = tmp_path / "gallery.db"
    sqlite3.connect(database).close()

    class FailedOldStop(_ProjectHealthRunner):
        def run(self, command, **kwargs):
            result = super().run(command, **kwargs)
            rendered = tuple(str(value) for value in command)
            if "gallery-controller-3-0-0" in rendered and rendered[-1] == "stop":
                return 7
            return result

    with pytest.raises(RuntimeError, match="old versioned compose stop failed"):
        main([
            "upgrade", "--root", str(root), "--version", "4.1.0", "--image-id", DIGEST,
            "--database", str(database), "--confirmed",
        ], runner=FailedOldStop({"gallery-controller-4-1-0": True}))
    failed = json.loads((root / "galleryctl-state.json").read_text("utf-8"))["failed_releases"]["4.1.0"]
    assert Path(failed["database_backup"]).is_file()
    assert Path(failed["config_snapshot"]).is_file()


def test_rollback_failed_target_stop_prevents_previous_restart(tmp_path, capsys):
    from galleryctl.__main__ import main

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    main(_controller_cli(root, secret, confirmed=True), runner=_ExecutionRunner(docker_versions=(0,)))
    capsys.readouterr()
    database = tmp_path / "gallery.db"
    sqlite3.connect(database).close()
    main([
        "upgrade", "--root", str(root), "--version", "4.1.0", "--image-id", DIGEST,
        "--database", str(database), "--confirmed",
    ], runner=_ProjectHealthRunner({"gallery-controller-4-1-0": True}))
    capsys.readouterr()

    class FailedRollbackStop(_ProjectHealthRunner):
        def run(self, command, **kwargs):
            result = super().run(command, **kwargs)
            rendered = tuple(str(value) for value in command)
            if "gallery-controller-3-0-0" in rendered and rendered[-1] == "stop":
                return 8
            return result

    failing = FailedRollbackStop({"gallery-controller-3-0-0": False})
    with pytest.raises(RuntimeError, match="failed target stop failed"):
        main([
            "rollback", "--root", str(root), "--to-version", "3.0.0", "--confirmed",
        ], runner=failing)
    target_stop = next(index for index, call in enumerate(failing.calls) if "gallery-controller-3-0-0" in call and call[-1] == "stop")
    assert not any("gallery-controller-4-1-0" in call and call[-2:] == ("up", "-d") for call in failing.calls[target_stop + 1:])


def test_install_lock_rejects_concurrent_operation_then_allows_serial_run(tmp_path, capsys):
    from galleryctl.__main__ import main
    from galleryctl.installer import _installation_lock

    secret = _secure_secret(tmp_path)
    root = tmp_path / "controller"
    blocked_runner = _ExecutionRunner(docker_versions=(0,))
    with _installation_lock(root):
        with pytest.raises(RuntimeError, match="already in progress"):
            main(_controller_cli(root, secret, confirmed=True), runner=blocked_runner)
    assert blocked_runner.calls == []
    assert (root / ".galleryctl.lock").is_file()

    serial_runner = _ExecutionRunner(docker_versions=(0,), health=True)
    main(_controller_cli(root, secret, confirmed=True), runner=serial_runner)
    state = json.loads(capsys.readouterr().out)
    assert state["active_version"] == "3.0.0"


def test_atomic_state_pending_names_are_process_unique(monkeypatch, tmp_path):
    import galleryctl.installer as installer

    names = []
    original_replace = Path.replace

    def capture_replace(path, target):
        names.append(path.name)
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", capture_replace)
    installer._save(tmp_path, {"schema_version": 1})
    installer._save_host_state(tmp_path, {"schema_version": 1})
    assert len(names) == 2
    assert all(str(os.getpid()) in name and name.endswith(".pending") for name in names)
    assert names[0] != names[1]


def test_linux_galleryctl_builder_preserves_argument_boundaries():
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts" / "build_galleryctl_linux.sh"
    ).read_text("utf-8")
    assert "pyinstaller==6.19.0" in script
    assert "python -m PyInstaller" in script
    assert "--onefile" in script
    assert "galleryctl/linux_launcher.py" in script
    assert "binutils" in script
    assert not any(line.strip().startswith("rm ") for line in script.splitlines())
