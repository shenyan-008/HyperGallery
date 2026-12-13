# PURPOSE: Verify the Gallery App container has a lightweight health route and optional TLS server contract.
# WHEN: App serving or container health configuration changes.
# MAINTAIN: Avoid starting the Gallery lifespan or touching real databases.
# DO NOT: Open browsers, bind ports, or inspect media.
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_app_declares_lightweight_health_route_without_database_work():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    marker = '@app.get("/health", include_in_schema=False)'
    assert marker in source
    handler = source.split(marker, 1)[1].split("\n\n", 1)[0]
    assert "status" in handler
    assert "database" not in handler.lower()


def test_cli_serve_passes_complete_tls_pair_to_uvicorn():
    source = (ROOT / "cli.py").read_text(encoding="utf-8")
    serve = source.split("def cmd_serve(args):", 1)[1].split("\ndef ", 1)[0]
    assert "AISMART_APP_TLS_CERT_FILE" in serve
    assert "AISMART_APP_TLS_KEY_FILE" in serve
    assert "ssl_certfile=" in serve
    assert "ssl_keyfile=" in serve


def test_cli_serve_rejects_partial_tls_configuration():
    source = (ROOT / "cli.py").read_text(encoding="utf-8")
    serve = source.split("def cmd_serve(args):", 1)[1].split("\ndef ", 1)[0]
    assert "TLS certificate and key" in serve


def test_cli_serve_opens_browser_only_after_health_ready():
    source = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert "def _open_browser_when_ready" in source
    serve = source.split("def cmd_serve(args):", 1)[1].split("\ndef ", 1)[0]
    assert "_open_browser_when_ready(browser_url, webbrowser)" in serve
    assert "/health" in source
    assert "health did not become ready" in source


def test_app_image_healthcheck_targets_health_endpoint():
    dockerfile = (ROOT / "docker" / "app.Dockerfile").read_text(encoding="utf-8")
    healthcheck = (ROOT / "scripts" / "app_healthcheck.py").read_text(encoding="utf-8")
    assert "scripts/app_healthcheck.py" in dockerfile
    assert "/health" in healthcheck
    assert "create_default_context" in healthcheck


def test_app_image_has_release_labels_offline_mode_and_nonroot_default():
    dockerfile = (ROOT / "docker" / "app.Dockerfile").read_text(encoding="utf-8")
    assert "ARG GALLERY_APP_VERSION" in dockerfile
    assert "ARG GALLERY_APP_REVISION" in dockerfile
    assert 'org.opencontainers.image.title="gallery-app"' in dockerfile
    assert 'org.opencontainers.image.version="${GALLERY_APP_VERSION}"' in dockerfile
    assert 'org.opencontainers.image.revision="${GALLERY_APP_REVISION}"' in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "TRANSFORMERS_OFFLINE=1" in dockerfile
    assert "libgomp1" in dockerfile
    assert "USER gallery" in dockerfile


def test_app_build_pins_the_official_pycparser_wheel_by_sha256():
    dockerfile = (ROOT / "docker" / "app.Dockerfile").read_text(encoding="utf-8")
    checksum = "b727414169a36b7d524c1c3e31839a521725078d7b2ff038656844266160a992"
    wheel = "pycparser-3.0-py3-none-any.whl"
    assert f"ADD --checksum=sha256:{checksum}" in dockerfile
    assert f"files.pythonhosted.org/packages/0c/c3/{wheel}" not in dockerfile
    assert "/0c/c3/44f3fbbfa403ea2a7c779186dc20772604442dde72947e7d01069cbe98e3/" in dockerfile
    assert f"pip install --no-cache-dir /tmp/{wheel}" in dockerfile


def test_app_release_metadata_does_not_invalidate_dependency_layers():
    dockerfile = (ROOT / "docker" / "app.Dockerfile").read_text(encoding="utf-8")
    metadata_arg = dockerfile.index("ARG GALLERY_APP_VERSION")
    dependency_install = dockerfile.index("pip install --no-cache-dir /tmp/pycparser")
    source_copy = dockerfile.index("COPY . /app")
    assert dependency_install < metadata_arg < source_copy


def test_app_build_context_excludes_private_runtime_and_release_payloads():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert ".codex-runtime" in ignored
    assert "Gallery-App/images" in ignored
    assert "Gallery-App/profile" in ignored
    assert "Gallery-App/evidence" in ignored


def test_main_page_declares_an_inline_empty_favicon_to_avoid_browser_404():
    html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    assert '<link rel="icon" href="data:,">' in html
