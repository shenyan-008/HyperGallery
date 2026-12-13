# PURPOSE: Verify numeric summaries for the isolated RTX single-GPU benchmark.
# WHEN: Calibration workloads, GPU sampling, or acceptance thresholds change.
# MAINTAIN: Use deterministic numeric samples and no media or Worker connections.
# DO NOT: Read profile databases, start models, or contact a real GPU Worker.
import pytest


def test_rtx_benchmark_summary_reports_effective_results_and_gpu_samples():
    from scripts.rtx_single_gpu_benchmark import _summarize

    result = _summarize(
        workload="search",
        request_size=8,
        durations=[2.0, 1.0, 1.5],
        gpu_samples=[(4300, 0), (5100, 100), (5000, 37)],
    )

    assert result["median_seconds"] == 1.5
    assert result["effective_items_per_second"] == pytest.approx(8 / 1.5)
    assert result["validated_items"] == 24
    assert result["peak_memory_mib"] == 5100
    assert result["gpu_nonzero_samples"] == 2
    assert result["gpu_sample_count"] == 3
    assert result["gpu_nonzero_percent"] == pytest.approx(200 / 3)


def test_rtx_benchmark_summary_rejects_empty_measurements():
    from scripts.rtx_single_gpu_benchmark import _summarize

    with pytest.raises(ValueError, match="measurement"):
        _summarize("wd", 4, [], [])
