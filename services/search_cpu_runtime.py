# PURPOSE: Bound CPU execution used by image-search model startup on supported platforms.
# WHEN: Call before importing torch for search encoding or image-search serving.
# MAINTAIN: Keep the public environment contract small and process-local.
# DO NOT: Claim to cap the number of OS thread objects; cap runnable logical CPUs instead.
"""CPU budget controls for the image-search runtime."""

import ctypes
import os


_THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _positive_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError("%s must be an integer, got %r" % (name, raw)) from exc
    if value < 0:
        raise RuntimeError("%s must be zero or positive, got %d" % (name, value))
    return value


def cpu_budget():
    """Return the requested logical-CPU cap, or zero when explicitly disabled."""
    requested = _positive_int("AISMART_SEARCH_CPU_LOGICAL_CPUS", 20)
    if requested == 0:
        return 0
    return min(requested, max(1, os.cpu_count() or 1))


def torch_thread_budget(logical_cpus=None):
    """Reserve reader/fanout workers from the process CPU execution budget."""
    logical_cpus = cpu_budget() if logical_cpus is None else logical_cpus
    if logical_cpus == 0:
        return 0
    fanout_workers = _positive_int(
        "AISMART_FANOUT_WORKERS",
        _positive_int("AISMART_MAX_WORKERS", 4),
    )
    return max(1, logical_cpus - fanout_workers)


def _apply_windows_affinity(logical_cpus):
    if os.name != "nt" or logical_cpus == 0:
        return False
    mask = (1 << logical_cpus) - 1
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), ctypes.c_size_t(mask)):
        raise ctypes.WinError(ctypes.get_last_error())
    return True


def configure_process():
    """Set library thread limits and enforce the Windows logical-CPU affinity cap."""
    logical_cpus = cpu_budget()
    torch_threads = torch_thread_budget(logical_cpus)
    if logical_cpus == 0:
        return {"logical_cpus": 0, "torch_threads": 0, "affinity_applied": False}
    for name in _THREAD_ENV_NAMES:
        os.environ[name] = str(torch_threads)
    return {
        "logical_cpus": logical_cpus,
        "torch_threads": torch_threads,
        "affinity_applied": _apply_windows_affinity(logical_cpus),
    }


def configure_torch(torch):
    """Apply the matching PyTorch thread cap after its first import."""
    threads = torch_thread_budget()
    if threads == 0:
        return 0
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits this setting only before inter-op work starts.
        pass
    return threads
