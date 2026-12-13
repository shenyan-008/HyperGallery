# PURPOSE: Prove the NAS handoff contains one exact Linux AMD64 App image and verified Compose.
# WHEN: Gallery App NAS packaging or immutable deployment metadata changes.
# MAINTAIN: Use synthetic image bytes and a fake Docker runner only.
# DO NOT: Build images, contact a NAS, start containers, or inspect media.
import json
from pathlib import Path
import sqlite3
import subprocess
from types import SimpleNamespace

import pytest


IMAGE = "gallery-app:nas-test"
IMAGE_ID = "sha256:" + "a" * 64
ROOT = Path(__file__).resolve().parents[1]


class FakeDocker:
    def __init__(self, *, architecture="amd64"):
        self.architecture = architecture
        self.calls = []

    def __call__(self, command, **_kwargs):
        self.calls.append(tuple(command))
        if command[2] == "inspect":
            payload = [{
                "Id": IMAGE_ID, "Os": "linux", "Architecture": self.architecture,
                "Config": {"User": "gallery"}, "RepoTags": [IMAGE],
            }]
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        output = Path(command[command.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"docker image archive")
        return SimpleNamespace(returncode=0, stdout="", stderr="")


def _compose(tmp_path):
    del tmp_path
    return ROOT / "Gallery-App" / "docker-compose.yml"


def _release_inputs(tmp_path):
    from services.profile_snapshot import create_profile_snapshot

    library = tmp_path / "library"
    profile = tmp_path / "profile-source"
    library.mkdir()
    profile.mkdir()
    (profile / "nested").mkdir()
    (profile / "nested" / "manifest.json").write_text(
        '{"kind":"profile-evidence"}', encoding="utf-8"
    )
    (library / "one.jpg").write_bytes(b"one")
    with sqlite3.connect(profile / "test_files.db") as connection:
        connection.execute(
            "CREATE TABLE files (id INTEGER PRIMARY KEY, relative_path TEXT, file_type TEXT)"
        )
        connection.execute("INSERT INTO files VALUES (1, 'one.jpg', 'image')")
    profile_bundle = tmp_path / "test.galleryprofile"
    create_profile_snapshot(profile, library, profile_bundle, "test")
    tools = tmp_path / "tools-source"
    tools.mkdir()
    windows_tool = tools / "galleryctl.exe"
    ubuntu_tool = tools / "galleryctl"
    windows_tool.write_bytes(b"windows-tool")
    ubuntu_tool.write_bytes(b"ubuntu-tool")
    sbom = tmp_path / "gallery-app.spdx.json"
    sbom.write_text('{"spdxVersion":"SPDX-2.3"}', encoding="utf-8")
    evidence = tmp_path / "acceptance-evidence"
    evidence.mkdir()
    for name in ("cli-oracle.json", "docker-acceptance.json", "restart-acceptance.json"):
        (evidence / name).write_text('{"status":"passed"}', encoding="utf-8")
    return {
        "profile_bundle": profile_bundle,
        "windows_tool": windows_tool,
        "ubuntu_tool": ubuntu_tool,
        "sbom": sbom,
        "evidence_dir": evidence,
    }


def test_package_and_verify_nas_app_bundle(tmp_path):
    from scripts.package_gallery_app_nas import package_nas_bundle, verify_nas_bundle

    runner = FakeDocker()
    destination = tmp_path / "nas-release"
    release_inputs = _release_inputs(tmp_path)
    manifest = package_nas_bundle(
        image=IMAGE, compose_template=_compose(tmp_path), destination=destination,
        revision="b" * 40,
        library_host="/volume1/photos/sample",
        data_host="/volume1/data/sample",
        deployment_root="/volume2/docker/Gallery-App",
        database_profile="test",
        runtime_uid=1026,
        runtime_gid=100,
        supplementary_gids="101",
        host_port=37423, runner=runner, **release_inputs,
    )
    assert verify_nas_bundle(destination) == manifest
    assert manifest["image"] == {
        "reference": IMAGE, "id": IMAGE_ID, "os": "linux", "architecture": "amd64",
    }
    compose_path = destination / "docker-compose.yml"
    compose = compose_path.read_text("utf-8")
    assert compose_path.read_bytes() == _compose(tmp_path).read_bytes()
    assert IMAGE not in compose and "${GALLERY_APP_IMAGE:" in compose
    assert "\n  worker:" not in compose.lower() and "build:" not in compose.lower()
    assert "worker_token" not in compose.lower()
    environment = (destination / ".env").read_text("utf-8")
    assert f"GALLERY_APP_IMAGE={IMAGE}" in environment
    assert "GALLERY_SOURCE_DIR=/volume1/photos/sample" in environment
    assert "GALLERY_DATA_DIR=/volume1/data/sample" in environment
    assert "GALLERY_DATABASE_PROFILE=test" in environment
    assert "GALLERY_EXPECTED_FILE_COUNT=3977" in environment
    assert "GALLERY_EXPECTED_IMAGE_COUNT=3967" in environment
    assert "GALLERY_EXPECTED_DATABASE_COUNT=8" in environment
    assert "PUID=1026" in environment
    assert "PGID=100" in environment
    assert "SUPPLEMENTARY_GIDS=101" in environment
    assert manifest["deployment"]["runtime_identity"] == {
        "uid": 1026, "gid": 100, "supplementary_gids": [101],
    }
    assert (destination / ".env.example").is_file()
    assert not (destination / "nas_existing_data_bootstrap.py").exists()
    assert not (destination / "deploy.sh").exists()
    assert (destination / "README-NAS.txt").is_file()
    instructions = (destination / "README-NAS.txt").read_text("utf-8")
    assert "profile/Photos_TEST/payload" in instructions
    assert "Do not point GALLERY_DATA_DIR at the snapshot envelope" in instructions
    assert (destination / "SHA256SUMS").is_file()
    assert (destination / "images" / "gallery-app-amd64.tar").is_file()
    assert (destination / "profile" / "Photos_TEST" / "profile-manifest.json").is_file()
    assert (destination / "profile" / "Photos_TEST" / "payload" / "test_files.db").is_file()
    assert "profile/Photos_TEST/payload/nested/manifest.json" in manifest["files"]
    assert (destination / "tools" / "galleryctl.exe").is_file()
    assert (destination / "tools" / "galleryctl").is_file()
    assert (destination / "sbom" / "gallery-app.spdx.json").is_file()
    assert (destination / "evidence" / "cli-oracle.json").is_file()
    assert (destination / "evidence" / "docker-acceptance.json").is_file()
    assert (destination / "evidence" / "restart-acceptance.json").is_file()
    assert runner.calls[0][:3] == ("docker", "image", "inspect")
    assert runner.calls[1][:3] == ("docker", "image", "save")


def test_nas_bundle_rejects_wrong_architecture_and_existing_destination(tmp_path):
    from scripts.package_gallery_app_nas import NasPackageError, package_nas_bundle

    release_inputs = _release_inputs(tmp_path)
    with pytest.raises(NasPackageError, match="linux/amd64"):
        package_nas_bundle(
            image=IMAGE, compose_template=_compose(tmp_path),
            destination=tmp_path / "wrong-arch", revision="b" * 40,
            library_host="/volume1/photos/sample",
            data_host="/volume1/data/sample",
            deployment_root="/volume2/docker/Gallery-App", database_profile="test",
            host_port=37423,
            runner=FakeDocker(architecture="arm64"), **release_inputs,
        )
    destination = tmp_path / "existing"
    destination.mkdir()
    sentinel = destination / "keep"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(NasPackageError, match="already exists"):
        package_nas_bundle(
            image=IMAGE, compose_template=_compose(tmp_path), destination=destination,
            revision="b" * 40, library_host="/volume1/photos/sample",
            data_host="/volume1/data/sample",
            deployment_root="/volume2/docker/Gallery-App", database_profile="test",
            host_port=37423, runner=FakeDocker(), **release_inputs,
        )
    assert sentinel.read_text("utf-8") == "keep"


def test_nas_bundle_verifier_rejects_tampered_archive(tmp_path):
    from scripts.package_gallery_app_nas import NasPackageError, package_nas_bundle, verify_nas_bundle

    destination = tmp_path / "nas-release"
    release_inputs = _release_inputs(tmp_path)
    package_nas_bundle(
        image=IMAGE, compose_template=_compose(tmp_path), destination=destination,
        revision="b" * 40, library_host="/volume1/photos/sample",
        data_host="/volume1/data/sample",
        deployment_root="/volume2/docker/Gallery-App", database_profile="test",
        host_port=37423, runner=FakeDocker(), **release_inputs,
    )
    (destination / "images" / "gallery-app-amd64.tar").write_bytes(b"tampered")
    with pytest.raises(NasPackageError, match="hash"):
        verify_nas_bundle(destination)


def test_open_source_nas_deployment_tree_excludes_binary_release_artifacts():
    root = ROOT / "Gallery-App"
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "GALLERY_APP_IMAGE:?" in compose
    assert "pull_policy: missing" in compose
    assert "build:" not in compose.lower()
    assert "\n  worker:" not in compose.lower()
    assert "worker_token" not in compose.lower()
    assert "AISMART_LIBRARY_1_DATABASE_PROFILE" in compose
    assert "GALLERY_EXISTING_DATA_REQUIRED" in compose
    assert 'entrypoint: ["python", "/app/scripts/container_secret_entrypoint.py"]' in compose
    assert 'command: ["python", "-m", "deploy.nas.nas_existing_data_bootstrap", "python", "cli.py"' in compose
    assert "/opt/gallery/nas_existing_data_bootstrap.py" not in compose
    assert "GitHub Release" in readme
    assert "Docker Hub" in readme
    tracked_files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "Gallery-App"], cwd=ROOT,
    ).split(b"\0")
    assert not [path for path in tracked_files if path.lower().endswith(b".tar")]
