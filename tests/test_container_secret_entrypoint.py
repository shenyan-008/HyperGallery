# PURPOSE: Verify the container-only secret bootstrap preserves a non-root application process.
# WHEN: Gallery App or Worker compose secret wiring changes.
# MAINTAIN: Exercise only temporary paths and mocked privilege transitions.
# DO NOT: Start containers, read host secrets, or alter host users.
from __future__ import annotations

import os
from pathlib import Path

import pytest


def test_secret_bootstrap_remaps_allowed_secret_then_drops_privileges(tmp_path, monkeypatch):
    from scripts import container_secret_entrypoint as entrypoint

    source_root = tmp_path / "secrets"
    destination_root = tmp_path / "runtime"
    source_root.mkdir()
    destination_root.mkdir()
    (source_root / "key").write_bytes(b"private-material")
    monkeypatch.setattr(entrypoint, "SOURCE_ROOT", source_root)
    monkeypatch.setattr(entrypoint, "DESTINATION_ROOT", destination_root)
    effective_uids = iter((0, 10001))
    monkeypatch.setattr(entrypoint.os, "geteuid", lambda: next(effective_uids), raising=False)
    monkeypatch.setattr(entrypoint.os, "getegid", lambda: 10001, raising=False)
    monkeypatch.setenv("GALLERY_SECRET_ENV_NAMES", "AISMART_APP_TLS_KEY_FILE")
    monkeypatch.setenv("AISMART_APP_TLS_KEY_FILE", str(source_root / "key"))
    calls = []
    chown_calls = []
    chmod_calls = []
    monkeypatch.setattr(
        entrypoint.os,
        "chown",
        lambda path, uid, gid: chown_calls.append((Path(path).name, uid, gid)),
        raising=False,
    )
    original_chmod = entrypoint.os.chmod
    monkeypatch.setattr(entrypoint.os, "chmod", lambda path, mode: (chmod_calls.append((Path(path).name, mode)), original_chmod(path, mode))[1])
    monkeypatch.setattr(entrypoint.os, "setgroups", lambda value: calls.append(("groups", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "setgid", lambda value: calls.append(("gid", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "setuid", lambda value: calls.append(("uid", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "execvp", lambda command, argv: calls.append(("exec", command, argv)))

    entrypoint.main(["python", "app.py"])

    remapped = destination_root / "AISMART_APP_TLS_KEY_FILE"
    assert remapped.read_bytes() == b"private-material"
    assert (destination_root.name, 10001, 10001) in chown_calls
    assert any(
        name.startswith(".AISMART_APP_TLS_KEY_FILE.") and (uid, gid) == (10001, 10001)
        for name, uid, gid in chown_calls
    )
    assert (destination_root.name, 0o700) in chmod_calls
    assert any(
        name.startswith(".AISMART_APP_TLS_KEY_FILE.") and mode == 0o400
        for name, mode in chmod_calls
    )
    assert os.environ["AISMART_APP_TLS_KEY_FILE"] == str(remapped)
    assert calls == [("groups", []), ("gid", 10001), ("uid", 10001), ("exec", "python", ["python", "app.py"])]


def test_secret_bootstrap_rejects_symlinked_source(tmp_path, monkeypatch):
    from scripts import container_secret_entrypoint as entrypoint

    source_root = tmp_path / "secrets"
    destination_root = tmp_path / "runtime"
    source_root.mkdir()
    destination_root.mkdir()
    source = source_root / "key"
    source.write_text("secret", encoding="utf-8")
    monkeypatch.setattr(entrypoint, "SOURCE_ROOT", source_root)
    monkeypatch.setattr(entrypoint, "DESTINATION_ROOT", destination_root)
    monkeypatch.setattr(entrypoint.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(entrypoint.os, "chown", lambda *_args: None, raising=False)
    monkeypatch.setattr(entrypoint.os, "lstat", lambda _path: type("Stat", (), {"st_mode": 0o120000})())
    monkeypatch.setenv("GALLERY_SECRET_ENV_NAMES", "AISMART_APP_TLS_KEY_FILE")
    monkeypatch.setenv("AISMART_APP_TLS_KEY_FILE", str(source))

    with pytest.raises(RuntimeError, match="regular"):
        entrypoint.main(["python", "app.py"])


def test_secret_bootstrap_requires_root_when_remapping(monkeypatch):
    from scripts import container_secret_entrypoint as entrypoint

    monkeypatch.setattr(entrypoint.os, "geteuid", lambda: 10001, raising=False)
    monkeypatch.setenv("GALLERY_SECRET_ENV_NAMES", "AISMART_APP_TLS_KEY_FILE")
    with pytest.raises(RuntimeError, match="root"):
        entrypoint.main(["python", "app.py"])


def test_root_bootstrap_without_secrets_still_drops_privileges(monkeypatch):
    from scripts import container_secret_entrypoint as entrypoint

    effective_uids = iter((0, 10001))
    calls = []
    monkeypatch.delenv("GALLERY_SECRET_ENV_NAMES", raising=False)
    monkeypatch.setattr(entrypoint.os, "geteuid", lambda: next(effective_uids), raising=False)
    monkeypatch.setattr(entrypoint.os, "getegid", lambda: 10001, raising=False)
    monkeypatch.setattr(entrypoint.os, "setgroups", lambda value: calls.append(("groups", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "setgid", lambda value: calls.append(("gid", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "setuid", lambda value: calls.append(("uid", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "execvp", lambda command, argv: calls.append(("exec", command, argv)))

    entrypoint.main(["python", "app.py"])

    assert calls == [
        ("groups", []), ("gid", 10001), ("uid", 10001),
        ("exec", "python", ["python", "app.py"]),
    ]


def test_root_bootstrap_uses_configured_runtime_identity_and_supplementary_groups(monkeypatch):
    from scripts import container_secret_entrypoint as entrypoint

    effective_uids = iter((0, 1026))
    calls = []
    monkeypatch.delenv("GALLERY_SECRET_ENV_NAMES", raising=False)
    monkeypatch.setenv("PUID", "1026")
    monkeypatch.setenv("PGID", "100")
    monkeypatch.setenv("SUPPLEMENTARY_GIDS", "101,202,101")
    monkeypatch.setattr(entrypoint.os, "geteuid", lambda: next(effective_uids), raising=False)
    monkeypatch.setattr(entrypoint.os, "getegid", lambda: 100, raising=False)
    monkeypatch.setattr(entrypoint.os, "setgroups", lambda value: calls.append(("groups", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "setgid", lambda value: calls.append(("gid", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "setuid", lambda value: calls.append(("uid", value)), raising=False)
    monkeypatch.setattr(entrypoint.os, "execvp", lambda command, argv: calls.append(("exec", command, argv)))

    entrypoint.main(["python", "app.py"])

    assert calls == [
        ("groups", [101, 202]), ("gid", 100), ("uid", 1026),
        ("exec", "python", ["python", "app.py"]),
    ]


@pytest.mark.parametrize(
    ("name", "value"),
    (("PUID", "0"), ("PGID", "root"), ("SUPPLEMENTARY_GIDS", "101,-1")),
)
def test_root_bootstrap_rejects_invalid_runtime_identity(monkeypatch, name, value):
    from scripts import container_secret_entrypoint as entrypoint

    monkeypatch.setattr(entrypoint.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=name):
        entrypoint.main(["python", "app.py"])


def test_published_compose_runs_bootstrap_as_root_but_images_default_to_gallery_user():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for dockerfile in (root / "docker" / "app.Dockerfile", root / "docker" / "worker-cuda12-universal.Dockerfile"):
        text = dockerfile.read_text(encoding="utf-8")
        assert "USER gallery" in text
        assert "container_secret_entrypoint.py" in text
    worker_compose = (root / "compose.worker.yaml").read_text(encoding="utf-8")
    assert 'user: "0:0"' in worker_compose
    assert "GALLERY_SECRET_ENV_NAMES" in worker_compose
    assert "/run/gallery-secrets" in worker_compose
    local_gpu = (root / "compose.local-gpu.yaml").read_text(encoding="utf-8")
    assert "GALLERY_SECRET_ENV_NAMES" in local_gpu
    assert 'uid: "10001"' in local_gpu and 'gid: "10001"' in local_gpu
    app_compose = (root / "compose.yaml").read_text(encoding="utf-8")
    assert 'user: "0:0"' in app_compose
    assert "/run/gallery-secrets" in app_compose
    assert "GALLERY_SECRET_ENV_NAMES" not in app_compose
    assert "worker_token" not in app_compose


def test_generated_worker_compose_remaps_every_owner_only_worker_secret(tmp_path):
    from galleryctl.installer import _worker_compose

    refs = {
        "token": str(tmp_path / "token"),
        "certificate": str(tmp_path / "certificate"),
        "key": str(tmp_path / "key"),
    }
    text = _worker_compose(
        "gallery-worker",
        "registry.example/gallery/worker@sha256:" + "a" * 64,
        refs,
        [0],
        tls_ca_ref=str(tmp_path / "ca"),
    )

    expected = (
        "AISMART_WORKER_TOKEN_FILE",
        "AISMART_WORKER_TLS_CERT_FILE",
        "AISMART_WORKER_TLS_KEY_FILE",
        "AISMART_WORKER_CONTROLLER_CA_FILE",
    )
    for name in expected:
        assert f"      {name}: /run/secrets/" in text
    assert "      GALLERY_SECRET_ENV_NAMES: " + ",".join(expected) in text
    assert "GALLERY_WORKER_CA_FILE" not in text
