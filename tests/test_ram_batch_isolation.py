# PURPOSE: Prove the historical RAM path changes only its execution batch in this experiment.
# WHEN: Validate the isolated old Worker before comparing P100 batch-one and batch-sixteen runs.
# MAINTAIN: Test only deterministic grouping and never import Torch on Windows.
# DO NOT: Change production acceptance thresholds, persistence, or the current candidate worktree.
import pytest


def test_experiment_batch_switch_accepts_only_one_or_sixteen(monkeypatch):
    from gpu_worker_runtime import GpuRuntimeError, _ram_execution_batch

    monkeypatch.delenv("AISMART_RAM_EXECUTION_BATCH", raising=False)
    assert _ram_execution_batch() == 1
    monkeypatch.setenv("AISMART_RAM_EXECUTION_BATCH", "16")
    assert _ram_execution_batch() == 16
    monkeypatch.setenv("AISMART_RAM_EXECUTION_BATCH", "8")
    with pytest.raises(GpuRuntimeError, match="must be 1 or 16"):
        _ram_execution_batch()


def test_experiment_batch_switch_changes_only_image_grouping():
    from gpu_worker_runtime import _ram_chunks

    images = list(range(34))
    assert [len(chunk) for chunk in _ram_chunks(images, 1)] == [1] * 34
    assert [len(chunk) for chunk in _ram_chunks(images, 16)] == [16, 16, 2]
    assert [item for chunk in _ram_chunks(images, 16) for item in chunk] == images
