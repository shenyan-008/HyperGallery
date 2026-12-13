# PURPOSE: Define the public Controller TLS installation contract before its implementation.
# WHEN: Controller pairing, resume, upgrade, Compose, CLI, and GUI behavior changes.
# MAINTAIN: Keep these tests offline and limited to temporary files plus fake subprocess runners.
# DO NOT: Start Docker, install host software, open browsers, or contact a network endpoint.
from __future__ import annotations

import json
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


APP_IMAGE = "registry.example/gallery/app@sha256:" + "a" * 64
WORKER_IMAGE = "registry.example/gallery/worker@sha256:" + "b" * 64
MODEL_VERSION = "models-2026.07"
CONTROLLER_URL = "https://controller.example:37423"


class _Runner:
    """Offline runner whose health call records that Compose became ready."""

    def __init__(self):
        self.calls = []

    def run(self, command, **_kwargs):
        self.calls.append(("run", tuple(command)))
        return 0

    def health(self, project_name, *, expected_services, docker_sudo=False):
        self.calls.append(("health", project_name, tuple(expected_services), docker_sudo))
        return True


def _secret(tmp_path: Path) -> Path:
    path = tmp_path / "controller-token.txt"
    path.write_text("controller-token\n", encoding="utf-8")
    path.chmod(0o400)
    return path


def _controller_install(root: Path, runner: _Runner, **extra):
    from galleryctl.installer import run_controller_install

    return run_controller_install(
        root,
        version="2026.07.18",
        image_id=APP_IMAGE,
        secret_ref=_secret(root.parent),
        library_dir=root.parent / "library",
        data_dir=root.parent / "data",
        controller_url=CONTROLLER_URL,
        worker_image_id=WORKER_IMAGE,
        model_version=MODEL_VERSION,
        runner=runner,
        confirmed=True,
        platform="windows",
        accept_license=True,
        admin_approved=True,
        **extra,
    )


def _certificate(path: str):
    return x509.load_pem_x509_certificate(Path(path).read_bytes())


@pytest.mark.parametrize(
    ("controller_url", "expected_dns", "expected_ip"),
    [
        ("https://controller.example:37423", "controller.example", None),
        ("https://192.0.2.44:37423", None, "192.0.2.44"),
    ],
)
def test_compute_authority_creates_idempotent_controller_tls_with_hostname_san(
    tmp_path, controller_url, expected_dns, expected_ip
):
    """The same Controller state must retain a verifiable TLS identity."""
    from services.compute_pairing import ComputeAuthority

    authority = ComputeAuthority(
        tmp_path / "compute",
        release="2026.07.18",
        worker_image_digest=WORKER_IMAGE,
        registry_dir=tmp_path / "registry",
    )
    first = authority.ensure_controller_tls(controller_url)
    second = authority.ensure_controller_tls(controller_url)

    assert first == second
    assert set(first) == {"ca_ref", "certificate_ref", "private_key_ref"}
    assert all(Path(value).is_file() for value in first.values())
    certificate = _certificate(first["certificate_ref"])
    san = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    if expected_dns:
        assert x509.DNSName(expected_dns) in san
    else:
        assert str(san.get_values_for_type(x509.IPAddress)[0]) == expected_ip
    usages = certificate.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert ExtendedKeyUsageOID.SERVER_AUTH in usages
    assert certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value == (
        expected_dns or expected_ip
    )


def test_compute_authority_fails_closed_for_partial_or_mismatched_server_tls_material(tmp_path):
    from services.compute_pairing import ComputeAuthority, PairingError

    state_dir = tmp_path / "compute"
    authority = ComputeAuthority(
        state_dir,
        release="2026.07.18",
        worker_image_digest=WORKER_IMAGE,
        registry_dir=tmp_path / "registry",
    )
    secrets = state_dir / "secrets"
    (secrets / "controller-server.key").write_text("partial", encoding="utf-8")
    with pytest.raises(PairingError, match="Controller TLS material"):
        authority.ensure_controller_tls(CONTROLLER_URL)


@pytest.mark.parametrize(
    "controller_url",
    [
        "http://controller.example:37423",
        "https://controller.example:37423/unexpected-path",
        "https://user:password@controller.example:37423",
        "https://controller.example:37423?query=not-allowed",
    ],
)
def test_controller_tls_contract_rejects_noncanonical_or_credential_urls(tmp_path, controller_url):
    from services.compute_pairing import ComputeAuthority, PairingError

    authority = ComputeAuthority(
        tmp_path / "compute",
        release="2026.07.18",
        worker_image_digest=WORKER_IMAGE,
        registry_dir=tmp_path / "registry",
    )
    with pytest.raises(PairingError, match="Controller URL"):
        authority.ensure_controller_tls(controller_url)


def test_controller_cli_forwards_tls_and_worker_contract(monkeypatch, tmp_path, capsys):
    import galleryctl.__main__ as cli

    observed = {}

    def install(*_args, **kwargs):
        observed.update(kwargs)
        return {"active_version": "2026.07.18"}

    monkeypatch.setattr(cli, "run_controller_install", install)
    cli.main([
        "controller", "install", "--root", str(tmp_path / "controller"),
        "--version", "2026.07.18", "--image-id", APP_IMAGE,
        "--secret-ref", str(_secret(tmp_path)), "--controller-url", CONTROLLER_URL,
        "--worker-image-id", WORKER_IMAGE, "--model-version", MODEL_VERSION,
        "--library", str(tmp_path / "library"), "--data", str(tmp_path / "data"),
        "--platform", "windows", "--confirmed", "--accept-license", "--admin-approved",
    ], runner=_Runner())

    assert observed["controller_url"] == CONTROLLER_URL
    assert observed["worker_image_id"] == WORKER_IMAGE
    assert observed["model_version"] == MODEL_VERSION
    assert json.loads(capsys.readouterr().out)["active_version"] == "2026.07.18"


def test_controller_install_generates_tls_before_compose_and_state_only_stores_references(tmp_path):
    root = tmp_path / "controller"
    runner = _Runner()

    state = _controller_install(root, runner)

    release = state["releases"][state["active_version"]]
    tls = release["controller_tls"]
    assert set(tls) == {"ca_ref", "certificate_ref", "private_key_ref"}
    assert all(Path(value).is_file() for value in tls.values())
    assert not any("PRIVATE KEY" in str(value) for value in state.values())
    assert str(root.parent / "data" / "compute") in tls["private_key_ref"]
    compose_path = Path(release["compose_path"])
    compose = compose_path.read_text(encoding="utf-8")
    assert "build:" not in compose
    assert "gpus:" not in compose
    assert APP_IMAGE in compose
    assert WORKER_IMAGE in compose
    assert MODEL_VERSION in compose
    assert ":/library:ro" in compose and ":/data:rw" in compose
    assert "AISMART_OFFLINE" in compose
    assert "controller_tls_certificate" in compose
    assert "controller_tls_key" in compose
    assert "controller_ca" in compose
    health_index = next(index for index, call in enumerate(runner.calls) if call[0] == "health")
    assert any(call[0] == "run" and "up" in call[1] for call in runner.calls[:health_index])


def test_controller_resume_and_upgrade_keep_tls_url_worker_and_model_contract(tmp_path):
    from galleryctl.installer import resume_controller_install, run_upgrade

    root = tmp_path / "controller"
    runner = _Runner()
    initial = _controller_install(root, runner)
    original = initial["releases"]["2026.07.18"]
    before = Path(original["controller_tls"]["certificate_ref"]).read_bytes()

    resumed = resume_controller_install(root, runner=runner)
    assert resumed["releases"]["2026.07.18"]["controller_tls"] == original["controller_tls"]
    assert Path(original["controller_tls"]["certificate_ref"]).read_bytes() == before

    database = tmp_path / "data" / "gallery.sqlite"
    database.parent.mkdir(exist_ok=True)
    import sqlite3
    sqlite3.connect(database).close()
    upgraded = run_upgrade(
        root,
        version="2026.07.19",
        image_id=APP_IMAGE,
        database=database,
        runner=runner,
        confirmed=True,
    )
    current = upgraded["releases"]["2026.07.19"]
    for key in ("controller_url", "worker_image_id", "model_version", "controller_tls"):
        assert current[key] == original[key]
    assert Path(current["controller_tls"]["certificate_ref"]).read_bytes() == before


def test_controller_opens_browser_only_after_compose_health(tmp_path):
    root = tmp_path / "controller"
    runner = _Runner()

    _controller_install(root, runner, open_url=lambda value: runner.calls.append(("open", value)))

    health_index = next(index for index, call in enumerate(runner.calls) if call[0] == "health")
    assert runner.calls[health_index + 1:] == [("open", CONTROLLER_URL)]


def test_public_pairing_api_binds_release_image_model_for_two_gpu_worker_install(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from galleryctl.installer import install_worker_from_gallerypair
    from routes import compute

    monkeypatch.setenv("AISMART_COMPUTE_STATE_DIR", str(tmp_path / "data" / "compute"))
    monkeypatch.setenv("AISMART_WORKER_REGISTRY_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AISMART_GALLERY_RELEASE", "2026.07.18")
    monkeypatch.setenv("AISMART_GALLERY_WORKER_IMAGE_ID", WORKER_IMAGE)
    monkeypatch.setenv("AISMART_GALLERY_MODEL_VERSION", MODEL_VERSION)
    monkeypatch.setenv("AISMART_CONTROLLER_URL", CONTROLLER_URL)
    app = FastAPI()
    app.include_router(compute.compute_router)
    package = TestClient(app).post("/api/compute/pairing", json={}).json()
    assert package["worker_image_digest"] == WORKER_IMAGE
    assert package["model_version"] == MODEL_VERSION
    pair_path = tmp_path / "node.gallerypair"
    pair_path.write_text(json.dumps(package), encoding="utf-8")

    state = install_worker_from_gallerypair(
        tmp_path / "worker", pair_path, worker_image_id=WORKER_IMAGE, gpu_ids=[0, 1],
        endpoint_host="worker.example", firewall_resolver=lambda _url: "198.51.100.4",
        tls_enroll=lambda _url, *, controller_ca, workers, **_kwargs: {
            worker["node_id"]: {"certificate": "CERT", "token": "TOKEN", "ca_cert": controller_ca}
            for worker in workers
        },
    )
    release = state["releases"][state["active_version"]]
    assert release["gpu_ids"] == [0, 1]
    assert release["model_version"] == MODEL_VERSION


def test_compute_authority_rejects_noncanonical_worker_image_reference(tmp_path):
    from services.compute_pairing import ComputeAuthority, PairingError

    authority = ComputeAuthority(
        tmp_path / "compute",
        release="2026.07.18",
        worker_image_digest="sha256:" + "a" * 64,
        model_version=MODEL_VERSION,
        registry_dir=tmp_path / "registry",
    )

    with pytest.raises(PairingError, match="worker image"):
        authority.create_pairing(CONTROLLER_URL)


def test_windows_gui_keeps_two_directory_selection_and_embedded_contract_fields(tmp_path, monkeypatch):
    from galleryctl import windows_gui

    config = {
        "version": "2026.07.18",
        "controller_image_id": APP_IMAGE,
        "worker_image_id": WORKER_IMAGE,
        "model_version": MODEL_VERSION,
        "secret_ref": str(_secret(tmp_path)),
        "model_refs": {"root": str(tmp_path / "models")},
        "root_default": str(tmp_path / "controller"),
        "controller_url": CONTROLLER_URL,
    }
    path = tmp_path / "release-config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert windows_gui.load_release_config(path) == config

    observed = {}
    monkeypatch.setattr(windows_gui, "select_directories", lambda: {
        "library_dir": str(tmp_path / "library"), "data_dir": str(tmp_path / "data"),
    })
    monkeypatch.setattr(windows_gui, "confirm_host_actions", lambda: True)
    import galleryctl.installer as installer
    monkeypatch.setattr(installer, "run_controller_install", lambda **kwargs: observed.update(kwargs) or {"active_version": "ok"})
    assert windows_gui.main(release_config_path=path, status_sink=lambda _value: None) == 0
    assert set(windows_gui.DIRECTORY_SELECTION_SCOPE) == {"library_dir", "data_dir"}
    assert observed["controller_url"] == CONTROLLER_URL
    assert observed["worker_image_id"] == WORKER_IMAGE
    assert observed["model_version"] == MODEL_VERSION
