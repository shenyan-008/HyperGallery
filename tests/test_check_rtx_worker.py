# PURPOSE: Verify scoped RTX Worker evidence contains no paths, labels, or credentials.
# WHEN: The RTX preflight output contract changes.
# MAINTAIN: Use generated hashes and route dictionaries only.
# DO NOT: Contact Workers, load models, inspect media, or print secrets.
import os

import pytest

def test_scoped_rtx_worker_summary_is_numeric_and_bounded():
    from scripts.check_rtx_worker import summarize

    result = summarize({
        "config_hash": "a" * 64,
        "targets": [{"endpoint": "hidden", "token": "hidden", "gpu_ids": [0]}],
    }, "search")

    assert result == {
        "workload": "search", "routes": 1, "gpu_ids": [0], "config_hash": "a" * 64,
    }
    assert "hidden" not in repr(result)


def test_scoped_rtx_worker_diagnostic_reports_only_error_types():
    from scripts.check_rtx_worker import summarize_diagnostic

    result = summarize_diagnostic({
        "capabilities": {"gpu_workloads": {
            "available": False,
            "gpu_ids": [],
            "config_hash": "b" * 64,
            "smoke_by_gpu": {"0": {"ram": "RuntimeError: hidden model path"}},
        }},
    }, "ram")

    assert result == {
        "workload": "ram",
        "available": False,
        "gpu_ids": [],
        "config_hash": "b" * 64,
        "smoke_status_by_gpu": {"0": "RuntimeError"},
    }
    assert "hidden model path" not in repr(result)


def test_scoped_face_diagnostic_reports_only_numeric_worker_evidence():
    from scripts.check_rtx_worker import summarize_face_diagnostic

    result = summarize_face_diagnostic({
        "ready": True,
        "capabilities": {"face_inference": {
            "available": True, "gpu_ids": [0], "config_hash": "c" * 64,
        }},
    })

    assert result == {
        "workload": "face",
        "available": True,
        "gpu_ids": [0],
        "config_hash": "c" * 64,
    }


def test_explicit_local_diagnostic_connection_avoids_shell_environment_wrappers(
    monkeypatch, tmp_path
):
    from scripts.check_rtx_worker import apply_diagnostic_overrides

    token_file = tmp_path / "worker-token"
    token_file.write_text("secret-token\n", encoding="utf-8")
    monkeypatch.delenv("AISMART_GPU_PROCESS_WORKER_URL", raising=False)
    monkeypatch.delenv("AISMART_GPU_PROCESS_WORKER_TOKEN_FILE", raising=False)

    apply_diagnostic_overrides("http://127.0.0.1:8790", token_file)

    assert os.environ["AISMART_GPU_PROCESS_WORKER_URL"] == "http://127.0.0.1:8790"
    assert os.environ["AISMART_GPU_PROCESS_WORKER_TOKEN_FILE"] == str(token_file.resolve())


def test_explicit_diagnostic_connection_rejects_partial_or_nonlocal_arguments(tmp_path):
    from scripts.check_rtx_worker import apply_diagnostic_overrides

    token_file = tmp_path / "worker-token"
    token_file.write_text("secret-token\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="together"):
        apply_diagnostic_overrides("http://127.0.0.1:8790", None)
    with pytest.raises(RuntimeError, match="local"):
        apply_diagnostic_overrides("http://10.20.0.10:8790", token_file)
