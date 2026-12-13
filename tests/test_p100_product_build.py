# PURPOSE: Lock the single P100-only immutable product image build path.
# WHEN: Product image build, proxy, cache, or evidence generation changes.
# MAINTAIN: Inspect the script statically; never invoke Docker or the network here.
# DO NOT: Build, pull, push, connect to P100, or modify host proxy settings.
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_p100_build_checks_fixed_proxy_once_and_never_changes_system_proxy():
    source = (ROOT / "scripts" / "build_product_images_p100.sh").read_text(encoding="utf-8")
    assert source.count("PROXY_PREFLIGHT_MARKER") == 2
    assert "192.168.1.15:52353" in source
    assert source.count("curl --connect-timeout") == 1
    assert "systemctl" not in source
    assert "environment.d" not in source
    assert "docker push" not in source
    assert "buildx build" in source


def test_p100_build_emits_two_oci_archives_and_immutable_evidence():
    source = (ROOT / "scripts" / "build_product_images_p100.sh").read_text(encoding="utf-8")
    assert source.count('build_image "gallery-app"') == 1
    assert source.count('build_image "gallery-worker"') == 1
    for contract in (
        "type=oci", "app.oci.tar", "worker.oci.tar", "docker image inspect",
        "docker sbom", "release-manifest.json", "sha256sum", "build.log",
        "--cache-from", "--cache-to",
    ):
        assert contract in source
    assert "GALLERY_P100_BUILD_ROOT" in source
    assert "verify_universal_wheelhouse.py" in source


def test_published_compose_files_never_build_images():
    for name in ("compose.yaml", "compose.worker.yaml", "compose.local-gpu.yaml", "compose.p100-dual.yaml"):
        source = (ROOT / name).read_text(encoding="utf-8").lower()
        assert "build:" not in source
