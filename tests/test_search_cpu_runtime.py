# PURPOSE: Verify the public CPU budget used by the image-search process.
# WHEN: Run with focused search runtime regression tests.
# MAINTAIN: Mock OS and torch APIs; never change the test runner affinity.
# DO NOT: Claim that third-party waiting thread objects are capped.
from services import search_cpu_runtime


def test_cpu_budget_sets_20_logical_cpu_cap_and_reserves_fanout(monkeypatch):
    applied = []
    monkeypatch.setenv("AISMART_SEARCH_CPU_LOGICAL_CPUS", "20")
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "4")
    monkeypatch.setattr(search_cpu_runtime.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(search_cpu_runtime, "_apply_windows_affinity", lambda count: applied.append(count) or True)

    result = search_cpu_runtime.configure_process()

    assert result == {"logical_cpus": 20, "torch_threads": 16, "affinity_applied": True}
    assert applied == [20]
    assert search_cpu_runtime.os.environ["OMP_NUM_THREADS"] == "16"
    assert search_cpu_runtime.os.environ["MKL_NUM_THREADS"] == "16"


def test_cpu_budget_clamps_to_available_logical_cpus(monkeypatch):
    applied = []
    monkeypatch.setenv("AISMART_SEARCH_CPU_LOGICAL_CPUS", "20")
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "4")
    monkeypatch.setattr(search_cpu_runtime.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(search_cpu_runtime, "_apply_windows_affinity", lambda count: applied.append(count) or True)

    result = search_cpu_runtime.configure_process()

    assert result == {"logical_cpus": 8, "torch_threads": 4, "affinity_applied": True}
    assert applied == [8]


def test_torch_budget_configures_compute_and_interop_threads(monkeypatch):
    class FakeTorch:
        def __init__(self):
            self.calls = []

        def set_num_threads(self, count):
            self.calls.append(("threads", count))

        def set_num_interop_threads(self, count):
            self.calls.append(("interop", count))

    monkeypatch.setenv("AISMART_SEARCH_CPU_LOGICAL_CPUS", "20")
    monkeypatch.setenv("AISMART_FANOUT_WORKERS", "4")
    monkeypatch.setattr(search_cpu_runtime.os, "cpu_count", lambda: 32)
    fake = FakeTorch()

    assert search_cpu_runtime.configure_torch(fake) == 16
    assert fake.calls == [("threads", 16), ("interop", 1)]
