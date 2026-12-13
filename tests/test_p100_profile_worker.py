# PURPOSE: Lock the bounded bare-metal P100 Nsight profile Worker safety contract.
# WHEN: The profile Worker launcher or its runtime boundaries change.
# MAINTAIN: Keep checks static and free of network, GPU, token, media, and profile execution.
# DO NOT: Start Workers, run Nsight, inspect media, or write runtime artifacts.
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_profile_worker_is_bounded_and_never_forces_or_prints_secrets():
    script = (ROOT / "scripts" / "run_p100_profile_worker.sh").read_text(encoding="utf-8")

    assert "start|stop|status" in script
    assert ".runtime/profiles/" in script
    assert "AISMART_P100_PROFILE_GPU" in script
    assert "AISMART_P100_PROFILE_PORT" in script
    assert "AISMART_WORKER_TOKEN_FILE" in script
    assert "uvicorn worker_app:app" in script
    assert "nsys profile" in script
    assert "--set=roofline" in script
    assert "AISMART_P100_NCU_KERNEL_REGEX" in script
    assert "kill \"${worker_pid}\"" in script
    assert "kill -9" not in script
    assert "cat ${token_path}" not in script
    assert "docker run" not in script.lower()
    assert "docker compose" not in script.lower()


def test_profile_worker_is_pinned_to_lf_for_linux_deployment():
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")

    assert "scripts/run_p100_profile_worker.sh text eol=lf" in attributes
