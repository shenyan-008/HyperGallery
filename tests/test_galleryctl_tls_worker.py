# PURPOSE: Define the public galleryctl Worker enrollment boundary before wiring remote TLS deployment.
# WHEN: Changing .gallerypair import, per-GPU Worker credentials, or Worker firewall planning.
# MAINTAIN: Use generated certificate requests and temporary files only.
# DO NOT: Invoke Docker, contact a Controller, alter host firewall rules, or inspect media.
import hashlib
import ipaddress
import json

import pytest


DIGEST = "registry.example/gallery/worker@sha256:" + "a" * 64
PAIR_CODE = "single-use-pair-code"


def _pair(tmp_path, *, controller_url="https://controller.example:8443"):
    controller_ca = "controller-ca-public-material"
    package = {
        "version": 1,
        "release": "gallery@sha256:" + "b" * 64,
        "controller_url": controller_url,
        "ca_cert": controller_ca,
        "ca_fingerprint": hashlib.sha256(controller_ca.encode("utf-8")).hexdigest(),
        "pairing_code": PAIR_CODE,
        "expiry": 1893457445,
        "worker_image_digest": DIGEST,
        "model_version": "models-2026.07",
    }
    path = tmp_path / "node.gallerypair"
    path.write_text(json.dumps(package), encoding="utf-8")
    return path, package


def _decode_csr(csr_text):
    from cryptography import x509
    from cryptography.x509.oid import NameOID

    csr = x509.load_pem_x509_csr(csr_text.encode("ascii"))
    common_name = csr.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value
    san = csr.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    return common_name, san


def test_worker_cli_requires_endpoint_host_and_forwards_gpu_ids(monkeypatch, tmp_path, capsys):
    import galleryctl.__main__ as cli

    called = []
    monkeypatch.setattr(
        cli,
        "run_worker_install_from_gallerypair",
        lambda *args, **kwargs: called.append((args, kwargs)) or {"ok": True},
        raising=False,
    )
    monkeypatch.setattr(
        cli,
        "run_worker_install_from_pair",
        lambda *args, **kwargs: {"legacy": True},
    )

    with pytest.raises(ValueError, match="endpoint host"):
        cli.main([
            "worker", "install-from-pair", "--root", str(tmp_path / "worker"),
            "--pair", str(tmp_path / "node.gallerypair"), "--worker-image-id", DIGEST,
            "--gpu", "2", "--confirmed", "--platform", "ubuntu",
        ], runner=object())

    assert cli.main([
        "worker", "install-from-pair", "--root", str(tmp_path / "worker"),
        "--pair", str(tmp_path / "node.gallerypair"), "--worker-image-id", DIGEST,
        "--endpoint-host", "worker.example", "--gpu", "2", "--gpu", "7",
        "--confirmed", "--platform", "ubuntu",
    ], runner=object()) == 0
    capsys.readouterr()
    assert called[-1][1]["endpoint_host"] == "worker.example"
    assert called[-1][1]["gpu_ids"] == [2, 7]


def test_gallerypair_enrollment_creates_distinct_per_gpu_identity_and_tls_payload(tmp_path):
    from galleryctl.installer import install_worker_from_gallerypair

    pair_path, package = _pair(tmp_path)
    observed = {}

    def enroll(controller_url, *, controller_ca, pairing_code, workers):
        observed.update({
            "controller_url": controller_url,
        "controller_ca": controller_ca,
            "pairing_code": pairing_code,
            "workers": workers,
        })
        return {
            item["node_id"]: {
                "certificate": "CERT-" + item["node_id"],
                "token": "TOKEN-" + item["node_id"],
                "ca_cert": controller_ca,
            }
            for item in workers
        }

    state = install_worker_from_gallerypair(
        tmp_path / "worker", pair_path, worker_image_id=DIGEST, gpu_ids=[2, 7],
        endpoint_host="192.0.2.19", tls_enroll=enroll,
        firewall_resolver=lambda _url: "198.51.100.4",
    )

    assert observed["controller_url"] == package["controller_url"]
    assert observed["controller_ca"] == package["ca_cert"]
    assert observed["pairing_code"] == PAIR_CODE
    assert [item["gpu_id"] for item in observed["workers"]] == [2, 7]
    assert [item["endpoint"] for item in observed["workers"]] == [
        "https://192.0.2.19:8787", "https://192.0.2.19:8788",
    ]
    assert len({item["node_id"] for item in observed["workers"]}) == 2
    for item in observed["workers"]:
        from cryptography.x509 import IPAddress

        common_name, san = _decode_csr(item["csr"])
        assert common_name == item["node_id"]
        assert ipaddress.ip_address("192.0.2.19") in san.get_values_for_type(IPAddress)

    release = next(iter(state["releases"].values()))
    stored = json.dumps(state, sort_keys=True)
    compose = (tmp_path / "worker" / "releases" / release["version"] / "worker.compose.yaml").read_text("utf-8")
    assert PAIR_CODE not in stored and PAIR_CODE not in compose
    assert set(release["worker_credentials"]) == {"2", "7"}
    assert release["firewall_plan"]["controller_ip"] == "198.51.100.4"
    assert state["active_version"] == release["version"]


def test_gallerypair_rejects_bad_ca_or_non_https_before_enrollment(tmp_path):
    from galleryctl.installer import install_worker_from_gallerypair

    pair_path, package = _pair(tmp_path)
    package["ca_fingerprint"] = "0" * 64
    pair_path.write_text(json.dumps(package), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        install_worker_from_gallerypair(
            tmp_path / "bad-ca", pair_path, worker_image_id=DIGEST, gpu_ids=[0],
            endpoint_host="worker.example", tls_enroll=lambda *_args, **_kwargs: pytest.fail("must not enroll"),
            firewall_resolver=lambda _url: "198.51.100.4",
        )

    pair_path, package = _pair(tmp_path, controller_url="http://controller.example:8443")
    with pytest.raises(ValueError, match="HTTPS"):
        install_worker_from_gallerypair(
            tmp_path / "plain-http", pair_path, worker_image_id=DIGEST, gpu_ids=[0],
            endpoint_host="worker.example", tls_enroll=lambda *_args, **_kwargs: pytest.fail("must not enroll"),
            firewall_resolver=lambda _url: "198.51.100.4",
        )


def test_native_pairing_package_requires_bound_worker_metadata(tmp_path):
    from galleryctl.installer import install_worker_from_gallerypair

    pair_path, package = _pair(tmp_path)
    package.pop("worker_image_digest")
    package.pop("model_version")
    pair_path.write_text(json.dumps(package), encoding="utf-8")
    with pytest.raises(ValueError, match="fields are incomplete"):
        install_worker_from_gallerypair(
            tmp_path / "worker", pair_path, worker_image_id=DIGEST, gpu_ids=[0], endpoint_host="worker.example",
            tls_enroll=lambda *_args, **_kwargs: pytest.fail("must not enroll"),
            firewall_resolver=lambda _url: "198.51.100.4",
        )


def test_native_pairing_package_rejects_different_bound_worker_image(tmp_path):
    from galleryctl.installer import install_worker_from_gallerypair

    pair_path, _package = _pair(tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        install_worker_from_gallerypair(
            tmp_path / "worker", pair_path,
            worker_image_id="registry.example/gallery/worker@sha256:" + "b" * 64,
            gpu_ids=[0], endpoint_host="worker.example",
            tls_enroll=lambda *_args, **_kwargs: pytest.fail("must not enroll"),
            firewall_resolver=lambda _url: "198.51.100.4",
        )


def test_default_enrollment_posts_the_native_pairing_package(monkeypatch, tmp_path):
    from galleryctl import worker_enrollment

    pair_path, package = _pair(tmp_path)
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"workers": []}'

    def fake_open(request, *, context, timeout):
        captured["payload"] = json.loads(request.data)
        captured["context"] = context
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(worker_enrollment.urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(worker_enrollment.ssl, "create_default_context", lambda **_kwargs: object())
    worker_enrollment.enroll_workers(
        package["controller_url"], pairing=package,
        workers=[{"node_id": "node-gpu0", "endpoint": "https://worker.example:8787", "csr": "CSR"}],
    )
    assert captured["payload"]["pairing"] == package
    assert captured["payload"]["workers"] == [{"node_id": "node-gpu0", "endpoint": "https://worker.example:8787", "csr_pem": "CSR"}]


def test_enrollment_failure_or_non_ip_firewall_never_creates_active_worker(tmp_path):
    from galleryctl.installer import install_worker_from_gallerypair

    pair_path, _ = _pair(tmp_path)
    root = tmp_path / "enroll-failed"
    with pytest.raises(RuntimeError, match="enrollment"):
        install_worker_from_gallerypair(
            root, pair_path, worker_image_id=DIGEST, gpu_ids=[0], endpoint_host="worker.example",
            tls_enroll=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("enrollment down")),
            firewall_resolver=lambda _url: "198.51.100.4",
        )
    assert not (root / "galleryctl-state.json").exists()

    root = tmp_path / "dns-firewall"
    with pytest.raises(ValueError, match="IP"):
        install_worker_from_gallerypair(
            root, pair_path, worker_image_id=DIGEST, gpu_ids=[0], endpoint_host="worker.example",
            tls_enroll=lambda *_args, **_kwargs: pytest.fail("must not enroll before firewall resolution"),
            firewall_resolver=lambda _url: "controller.example",
        )
    assert not (root / "galleryctl-state.json").exists()


def test_two_gpu_compose_uses_distinct_readonly_tls_files_and_no_legacy_refs(tmp_path):
    from galleryctl.installer import install_worker_from_gallerypair

    pair_path, package = _pair(tmp_path)
    state = install_worker_from_gallerypair(
        tmp_path / "worker", pair_path, worker_image_id=DIGEST, gpu_ids=[2, 7],
        endpoint_host="worker.example",
        tls_enroll=lambda _url, *, controller_ca, workers, **_kwargs: {
            item["node_id"]: {"certificate": "CERT", "token": "TOKEN", "ca_cert": controller_ca}
            for item in workers
        },
        firewall_resolver=lambda _url: "198.51.100.4",
    )
    release = next(iter(state["releases"].values()))
    compose = (tmp_path / "worker" / "releases" / release["version"] / "worker.compose.yaml").read_text("utf-8")

    assert "worker-gpu2:" in compose and "worker-gpu7:" in compose
    assert "GALLERY_WORKER_TOKEN_REF" not in compose
    assert "GALLERY_WORKER_CERTIFICATE_REF" not in compose
    assert "GALLERY_WORKER_KEY_REF" not in compose
    for gpu_id in ("2", "7"):
        refs = release["worker_credentials"][gpu_id]
        assert refs["certificate"] in compose and refs["key"] in compose and refs["token"] in compose
        assert "mode: 0400" in compose


def test_windows_worker_install_is_refused_before_enrollment(tmp_path):
    from galleryctl.installer import install_worker_from_gallerypair

    pair_path, _ = _pair(tmp_path)
    with pytest.raises(ValueError, match="Ubuntu"):
        install_worker_from_gallerypair(
            tmp_path / "windows-worker", pair_path, worker_image_id=DIGEST, gpu_ids=[0],
            endpoint_host="worker.example", platform="windows",
            tls_enroll=lambda *_args, **_kwargs: pytest.fail("must not enroll"),
            firewall_resolver=lambda _url: "198.51.100.4",
        )
