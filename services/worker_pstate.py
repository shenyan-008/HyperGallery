# PURPOSE: Optional Linux NVAPI P-State coordinator for passive-cooled datacenter GPUs (e.g. 5x/10x Tesla T10).
# WHEN: A host runs P-state-driven chassis fan control (any GPU != P8 -> full fan 01; all GPUs == P8 -> quiet fan 02)
#       alongside peer services (fastllm / ComfyUI) that force idle GPUs into P8 via NvAPI_GPU_SetForcePstate.
# MAINTAIN: Never touch IPMI or host fan daemons directly; only restore PSTATE_AUTO (16) synchronously before GPU work
#           and return to P8 after idle_timeout + utilization<5% confirmation so host fan control reacts automatically.
from __future__ import annotations

import atexit
from contextlib import contextmanager
import ctypes
import logging
import os
import subprocess
import threading
import time

logger = logging.getLogger(__name__)

PSTATE_AUTO = 16
PSTATE_LOW_DEFAULT = 8

_NVAPI_CANDIDATE_PATHS = (
    "libnvidia-api.so.1",
    "/usr/lib/x86_64-linux-gnu/libnvidia-api.so.1",
    "/host-nvidia-lib/libnvidia-api.so.1",
    "/usr/lib64/libnvidia-api.so.1",
)


def _find_nvapi_library() -> ctypes.CDLL | None:
    env_lib = (os.environ.get("AISMART_NVAPI_LIB") or "").strip()
    candidates = ([env_lib] if env_lib else []) + list(_NVAPI_CANDIDATE_PATHS)
    for cand in candidates:
        if not cand:
            continue
        if cand.startswith("/") and not os.path.isfile(cand):
            continue
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


class _NvApiPStateBackend:
    """Direct NVAPI P-State bridge via libnvidia-api.so.1 (zero external Python dependencies)."""

    _MAX_GPUS = 64
    _QUERY_IDS = {
        "initialize": 0x0150E828,
        "unload": 0xD22BDD7E,
        "enum": 0xE5AC921F,
        "get_bus": 0x1BE0B8E5,
        "set_pstate": 0x025BFB10,
    }

    def __init__(self, bus_ids: list[int]) -> None:
        lib = _find_nvapi_library()
        if lib is None:
            raise FileNotFoundError("libnvidia-api.so.1 is not available")
        self._lib = lib
        query = getattr(self._lib, "nvapi_QueryInterface")
        query.argtypes = [ctypes.c_uint32]
        query.restype = ctypes.c_void_p

        def _bind(name: str, restype, argtypes: list):
            addr = query(self._QUERY_IDS[name])
            if not addr:
                raise RuntimeError(f"NVAPI symbol {name} unavailable")
            return ctypes.CFUNCTYPE(restype, *argtypes)(addr)

        self._initialize = _bind("initialize", ctypes.c_int, [])
        self._unload = _bind("unload", ctypes.c_int, [])
        self._enum = _bind("enum", ctypes.c_int, [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32)])
        self._get_bus = _bind("get_bus", ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)])
        self._set_pstate = _bind("set_pstate", ctypes.c_int, [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32])
        self._initialized = False
        rc = int(self._initialize())
        if rc != 0:
            raise RuntimeError(f"NvAPI_Initialize failed ({rc})")
        self._initialized = True
        try:
            self._handles = self._resolve_handles(bus_ids)
        except Exception:
            self.close()
            raise

    def _resolve_handles(self, bus_ids: list[int]) -> list[ctypes.c_void_p]:
        handles = (ctypes.c_void_p * self._MAX_GPUS)()
        count = ctypes.c_uint32()
        rc = int(self._enum(handles, ctypes.byref(count)))
        if rc != 0:
            raise RuntimeError(f"NvAPI_EnumPhysicalGPUs failed ({rc})")
        by_bus: dict[int, ctypes.c_void_p] = {}
        for idx in range(min(int(count.value), self._MAX_GPUS)):
            bus = ctypes.c_uint32()
            if int(self._get_bus(handles[idx], ctypes.byref(bus))) == 0:
                by_bus[int(bus.value)] = handles[idx]
        if not bus_ids:
            return list(by_bus.values())
        selected = [by_bus[b] for b in bus_ids if b in by_bus]
        if not selected:
            raise RuntimeError("NVAPI matched no physical GPU handles")
        return selected

    def set_pstate(self, pstate: int) -> None:
        target = int(pstate)
        for handle in self._handles:
            rc = int(self._set_pstate(handle, target, 0))
            if rc != 0:
                raise RuntimeError(f"NvAPI_GPU_SetForcePstate({target}) failed ({rc})")

    def close(self) -> None:
        if self._initialized:
            try:
                self._unload()
            except Exception:
                pass
            finally:
                self._initialized = False


def _probe_nvidia_smi_gpus() -> list[dict]:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,pci.bus_id,name,pstate,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if res.returncode != 0:
            return []
        rows: list[dict] = []
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            try:
                bus_hex = parts[1].split(":")[1]
                bus_int = int(bus_hex, 16)
                util_val = int(parts[4].split()[0])
            except (IndexError, ValueError):
                continue
            rows.append({
                "index": parts[0],
                "bus": bus_int,
                "name": parts[2],
                "pstate": parts[3].upper(),
                "util": util_val,
            })
        return rows
    except Exception:
        return []


class WorkerIdlePStateController:
    """Synchronously restores PSTATE_AUTO (P0) before GPU work; returns to P8 after idle + host util check."""

    def __init__(
        self,
        backend: _NvApiPStateBackend,
        *,
        idle_timeout_s: float = 10.0,
        confirm_s: float = 5.0,
        poll_s: float = 2.5,
        low_pstate: int = PSTATE_LOW_DEFAULT,
        util_threshold: int = 5,
    ) -> None:
        self._backend: _NvApiPStateBackend | None = backend
        self.idle_timeout_s = max(2.0, float(idle_timeout_s))
        self.confirm_s = max(2.0, float(confirm_s))
        self.poll_s = max(0.5, float(poll_s))
        self.low_pstate = int(low_pstate)
        self.util_threshold = int(util_threshold)
        self._mode_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._mode: str | None = None
        self._busy = 0
        self._generation = 0
        self._last_activity = time.monotonic()
        self._last_wake_assert = 0.0
        self._idle_since: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="gallery-worker-pstate", daemon=True)

    def start(self, *, initial_idle: bool = True) -> None:
        with self._mode_lock:
            if initial_idle:
                self._mode = "idle"
            else:
                self._apply_locked("active")
        atexit.register(self.stop)
        self._thread.start()

    def _apply_locked(self, mode: str, *, force: bool = False) -> None:
        if self._backend is None:
            return
        if not force and self._mode == mode:
            return
        pstate = PSTATE_AUTO if mode == "active" else self.low_pstate
        self._backend.set_pstate(pstate)
        self._mode = mode
        if mode == "active":
            self._last_wake_assert = time.monotonic()
        logger.info("Worker GPU P-State -> %s (pstate=%d)", mode, pstate)

    @contextmanager
    def busy(self):
        with self._state_lock:
            self._busy += 1
            self._generation += 1
            self._idle_since = None
        now = time.monotonic()
        with self._mode_lock:
            # Re-assert PSTATE_AUTO if currently idle OR if >2s elapsed (guards against peer service P8 transitions)
            if self._mode != "active" or (now - self._last_wake_assert) >= 2.0:
                try:
                    self._apply_locked("active", force=True)
                except Exception as exc:
                    logger.debug("Worker P-State wake skipped: %s", exc)
        try:
            yield
        finally:
            with self._state_lock:
                self._busy = max(0, self._busy - 1)
                self._generation += 1
                self._last_activity = time.monotonic()
                self._idle_since = None

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_s):
            try:
                self._tick()
            except Exception as exc:
                logger.debug("Worker P-State poll error: %s", exc)

    def _tick(self) -> None:
        with self._state_lock:
            if self._busy > 0:
                return
            gen = self._generation
            last_act = self._last_activity
        if self._mode == "idle":
            return
        gpus = _probe_nvidia_smi_gpus()
        now = time.monotonic()
        if not gpus:
            return
        max_util = max(int(g["util"]) for g in gpus)
        if max_util >= self.util_threshold:
            with self._state_lock:
                self._last_activity = now
                self._idle_since = None
            return
        if (now - last_act) < self.idle_timeout_s:
            return
        with self._state_lock:
            if self._idle_since is None:
                self._idle_since = now
                return
            idle_since = self._idle_since
        if (now - idle_since) < self.confirm_s:
            return
        with self._mode_lock:
            with self._state_lock:
                if self._busy > 0 or gen != self._generation or self._idle_since is None:
                    return
            self._apply_locked("idle")

    def stop(self) -> None:
        self._stop.set()
        with self._mode_lock:
            backend, self._backend = self._backend, None
            if backend is not None:
                try:
                    gpus = _probe_nvidia_smi_gpus()
                    max_util = max((int(g["util"]) for g in gpus), default=100)
                    # Leave idle GPUs in P8 so passive Tesla cards stay cool/quiet; otherwise leave driver-auto.
                    backend.set_pstate(self.low_pstate if max_util < self.util_threshold else PSTATE_AUTO)
                except Exception:
                    pass
                finally:
                    backend.close()
            self._mode = None


_INIT_LOCK = threading.Lock()
_CONTROLLER: WorkerIdlePStateController | None = None
_INITIALIZED = False


def _ensure_controller() -> WorkerIdlePStateController | None:
    global _CONTROLLER, _INITIALIZED
    if _INITIALIZED:
        return _CONTROLLER
    with _INIT_LOCK:
        if _INITIALIZED:
            return _CONTROLLER
        _INITIALIZED = True
        if os.name == "nt":
            return None
        role = (os.environ.get("AISMART_WORKER_ROLE") or "").strip().lower()
        dev = (os.environ.get("AISMART_WORKER_DEVICE") or "").strip().lower()
        if role == "cpu-only" or dev == "cpu":
            return None
        raw_cfg = (os.environ.get("AISMART_WORKER_IDLE_PSTATE_TIMEOUT") or "auto").strip().lower()
        if raw_cfg in ("0", "off", "false", "no", "disable", "disabled"):
            return None
        if _find_nvapi_library() is None:
            return None
        gpus = _probe_nvidia_smi_gpus()
        if not gpus:
            return None

        explicit_timeout: float | None = None
        if raw_cfg not in ("", "auto"):
            try:
                val = float(raw_cfg)
                if val <= 0:
                    return None
                explicit_timeout = val
            except ValueError:
                explicit_timeout = None

        has_tesla = any("TESLA" in g["name"].upper() for g in gpus)
        any_p8 = any(g["pstate"] == "P8" for g in gpus)
        if explicit_timeout is None and not (has_tesla or any_p8):
            return None

        timeout_s = explicit_timeout if explicit_timeout is not None else 10.0
        try:
            backend = _NvApiPStateBackend([int(g["bus"]) for g in gpus])
            ctrl = WorkerIdlePStateController(backend, idle_timeout_s=timeout_s)
            all_currently_p8 = all(g["pstate"] == "P8" for g in gpus)
            ctrl.start(initial_idle=all_currently_p8)
            _CONTROLLER = ctrl
            logger.info(
                "Worker NVAPI P-State fan coordination active: %d GPUs (idle_timeout=%.1fs -> P8, wake -> P0)",
                len(gpus),
                timeout_s,
            )
        except Exception as exc:
            logger.debug("Worker NVAPI P-State coordination unavailable: %s", exc)
            _CONTROLLER = None
        return _CONTROLLER


@contextmanager
def worker_pstate_busy(enabled: bool = True):
    """Wrap any GPU inference/transcode/clustering work so passive GPUs wake to P0 (triggering host fans)."""
    if not enabled:
        yield
        return
    ctrl = _ensure_controller()
    if ctrl is None:
        yield
        return
    with ctrl.busy():
        yield
