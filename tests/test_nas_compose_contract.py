# PURPOSE: Lock the single fail-closed Compose file used by local acceptance and NAS delivery.
# WHEN: Gallery App container, paths, profile selection, or release deployment changes.
# MAINTAIN: Keep exact Photos_TEST defaults and prohibit build, Worker, GPU, and empty-data fallbacks.
# DO NOT: Start Docker, access user data, or introduce a second rendered Compose variant.
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT = ROOT / "Gallery-App"


def test_nas_compose_is_fail_closed_and_uses_real_photos_test_defaults():
    compose = (DEPLOYMENT / "docker-compose.yml").read_text("utf-8")

    assert "image: ${GALLERY_APP_IMAGE:?set Gallery App image reference}" in compose
    assert "pull_policy: missing" in compose
    assert "build:" not in compose.lower()
    assert "\n  worker:" not in compose.lower()
    assert "reservations:" not in compose.lower()
    assert "AISMART_DEFAULT_PROFILE: ${GALLERY_DATABASE_PROFILE:-test}" in compose
    assert "AISMART_LIBRARY_1_PROFILE: ${GALLERY_DATABASE_PROFILE:-test}" in compose
    assert "AISMART_LIBRARY_1_DATABASE_PROFILE: ${GALLERY_DATABASE_PROFILE:-test}" in compose
    assert 'GALLERY_EXISTING_DATA_REQUIRED: "1"' in compose
    assert 'GALLERY_EXPECTED_FILE_COUNT: "${GALLERY_EXPECTED_FILE_COUNT:-3977}"' in compose
    assert 'GALLERY_EXPECTED_IMAGE_COUNT: "${GALLERY_EXPECTED_IMAGE_COUNT:-3967}"' in compose
    assert 'GALLERY_EXPECTED_DATABASE_COUNT: "${GALLERY_EXPECTED_DATABASE_COUNT:-8}"' in compose
    assert 'PUID: "${PUID:-10001}"' in compose
    assert 'PGID: "${PGID:-10001}"' in compose
    assert 'SUPPLEMENTARY_GIDS: "${SUPPLEMENTARY_GIDS:-}"' in compose
    assert "AISMART_FACE_PROCESS_TRANSPORT: worker-api" in compose
    assert "AISMART_GPU_PROCESS_TRANSPORT: worker-api" in compose
    assert "${GALLERY_SOURCE_DIR:-/volume1/photos/sample}:/library:ro" in compose
    assert "${GALLERY_DATA_DIR:-/volume1/data/sample}:/data:rw" in compose
    assert '"${GALLERY_APP_PORT:-37423}:37423"' in compose
    assert 'entrypoint: ["python", "/app/scripts/container_secret_entrypoint.py"]' in compose
    assert 'command: ["python", "-m", "deploy.nas.nas_existing_data_bootstrap", "python", "cli.py"' in compose
    assert "/app/logs:uid=${PUID:-10001},gid=${PGID:-10001},mode=0700" in compose
    assert "/opt/gallery/nas_existing_data_bootstrap.py" not in compose
    assert "GALLERY_BOOTSTRAP_SCRIPT" not in compose


def test_nas_environment_example_matches_the_locked_synology_layout():
    environment = (DEPLOYMENT / ".env.example").read_text("utf-8")

    assert "GALLERY_SOURCE_DIR=/volume1/photos/sample" in environment
    assert "GALLERY_DATA_DIR=/volume1/data/sample" in environment
    assert "GALLERY_DATABASE_PROFILE=test" in environment
    assert "GALLERY_APP_PORT=37423" in environment
    assert "GALLERY_EXPECTED_FILE_COUNT=3977" in environment
    assert "GALLERY_EXPECTED_IMAGE_COUNT=3967" in environment
    assert "GALLERY_EXPECTED_DATABASE_COUNT=8" in environment
    assert "PUID=10001" in environment
    assert "PGID=10001" in environment
    assert "SUPPLEMENTARY_GIDS=" in environment
    assert "GALLERY_BOOTSTRAP_SCRIPT" not in environment


def test_app_docker_context_excludes_protected_real_data():
    patterns = {
        line.strip() for line in (ROOT / ".dockerignore").read_text("utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert "Photos_TEST" in patterns
    assert "database" in patterns


def test_gallery_app_is_the_only_source_controlled_public_deployment_surface():
    assert (DEPLOYMENT / "README.md").is_file()
    assert not (ROOT / "deploy" / "nas" / "docker-compose.yml").exists()
    assert not (ROOT / "deploy" / "nas" / "gallery.env.example").exists()
