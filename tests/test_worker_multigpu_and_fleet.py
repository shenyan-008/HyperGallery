# PURPOSE: Verify Milestone 2 worker multi-GPU micro-batching, 32/64T CPU unlock, negative probe cache, auto-scaled fleet, LAN HTTP persistence, and job cleanup.
# WHEN: Worker runtime, remote compute scheduler, worker registry, or worker API changes.
# MAINTAIN: Keep 100% isolated in temp dirs with zero network/GPU/production-DB side effects; runnable via both `python -m unittest` (pure stdlib) and `pytest`.
# DO NOT: Touch database/f, database/photos, F:\library, or repo root outside temp directories.
from __future__ import annotations

import asyncio
import base64
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _make_hs(
    worker_id: str,
    *,
    gpus: list[dict] | None = None,
    cpus: int = 32,
    media_workers: int | None = None,
    faiss_gpu_ids: list[int] | None = None,
    role: str = "auto",
) -> dict:
    gpu_list = list(gpus or [])
    gpu_ids = [int(g["id"]) for g in gpu_list]
    fgpu_ids = list(gpu_ids if faiss_gpu_ids is None else faiss_gpu_ids)
    eff_mw = min(cpus, 32) if media_workers is None else media_workers
    return {
        "protocol": "1.2",
        "ready": True,
        "worker_role": role,
        "worker_id": worker_id,
        "running_jobs": 0,
        "capabilities": {
            "faiss_cpu": True,
            "faiss_cpu_smoke": True,
            "faiss_gpu": bool(fgpu_ids),
            "faiss_gpu_smoke": bool(fgpu_ids),
            "faiss_gpu_smoke_by_id": {str(gid): True for gid in fgpu_ids},
            "faiss_gpu_ids": fgpu_ids,
            "engines": ["cpu_small", "faiss_cpu"] + (["faiss_gpu"] if fgpu_ids else []),
            "gpus": gpu_list,
            "usable_gpu_ids": gpu_ids,
            "cpu_media": {
                "available": True,
                "cpu_count": cpus,
                "media_workers": eff_mw,
                "media_workers_control": True,
                "device_control": True,
                "multi_gpu_slots": True,
                "avif_speed_control": True,
                "video_thumbnail_stream": True,
                "ffmpeg": True,
                "nvenc": bool(gpu_list),
                "workloads": [
                    "thumbnail",
                    "video_thumbnail",
                    "color",
                    "video_transcode",
                    "face_cluster",
                ],
                "aligned_ai": {
                    "available": True,
                    "device": "cuda" if gpu_list else "cpu",
                    "cuda_devices": gpu_list,
                    "workloads": ["search", "video_search", "wd", "ram", "scene", "face"],
                    "search_models": ["clip:ViT-H-14:laion2b_s32b_b79k"],
                },
            },
        },
    }


@contextmanager
def _isolated_profile_env():
    import config
    from services import remote_compute as rc

    tmpdir = tempfile.TemporaryDirectory(prefix="aismart_m2_test_")
    tmp_path = Path(tmpdir.name)
    env_clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("AISMART_REMOTE_")
        and k not in {
            "AISMART_ALLOW_LAN_HTTP",
            "AISMART_ALLOW_LAN_HTTP_WORKERS",
            "AISMART_WORKER_REGISTRY_DIR",
            "AISMART_WORKER_MEDIA_WORKERS",
            "AISMART_WORKER_MEDIA_THREADS",
        }
    }
    env_clean["AISMART_WORKER_REGISTRY_DIR"] = str(tmp_path)
    with (
        mock.patch.dict(os.environ, env_clean, clear=True),
        mock.patch.object(config, "DATABASE_DIR", str(tmp_path)),
        mock.patch.object(config, "DATABASE_PROFILE", "m2test"),
    ):
        rc.clear_probe_cache()
        with rc._sched_lock:
            rc._node_inflight.clear()
            rc._nvenc_gpu_cursors.clear()
        try:
            yield tmp_path
        finally:
            rc.clear_probe_cache()
            with rc._sched_lock:
                rc._node_inflight.clear()
                rc._nvenc_gpu_cursors.clear()
            tmpdir.cleanup()


# ──────────────────────────────────────────────────────────────────────────────
# Pure-stdlib shims when running under bare Python (without numpy/PIL/torch/fastapi)
# ──────────────────────────────────────────────────────────────────────────────

class _MiniArray:
    """Minimal multi-dimensional numeric array shim for pure-stdlib unittest runs."""

    def __init__(self, data, shape: tuple[int, ...], dtype: str = "float32"):
        self._flat = [float(x) for x in data]
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return len(self._flat)

    @property
    def nbytes(self) -> int:
        return len(self._flat) * 4

    def _row_stride(self) -> int:
        stride = 1
        for d in self.shape[1:]:
            stride *= d
        return stride

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 1

    def __iter__(self):
        for i in range(self.shape[0] if self.shape else 0):
            yield self[i]

    def __getitem__(self, idx):
        if isinstance(idx, int):
            if idx < 0:
                idx += self.shape[0]
            if idx < 0 or idx >= self.shape[0]:
                raise IndexError(idx)
            stride = self._row_stride()
            sub = self._flat[idx * stride : (idx + 1) * stride]
            if len(self.shape) == 1:
                return sub[0]
            return _MiniArray(sub, self.shape[1:], self.dtype)
        if isinstance(idx, slice):
            rows = [self[i] for i in range(*idx.indices(self.shape[0]))]
            if len(self.shape) == 1:
                return _MiniArray(rows, (len(rows),), self.dtype)
            flat = []
            for r in rows:
                flat.extend(r._flat)
            return _MiniArray(flat, (len(rows),) + self.shape[1:], self.dtype)
        if isinstance(idx, tuple) and len(idx) == 3 and idx[2] == slice(None, None, -1):
            # H, W, 3 BGR flip
            h, w, c = self.shape
            out = list(self._flat)
            for y in range(h):
                for x in range(w):
                    base = (y * w + x) * c
                    out[base : base + c] = reversed(out[base : base + c])
            return _MiniArray(out, self.shape, self.dtype)
        raise IndexError(f"unsupported index: {idx}")

    def reshape(self, *dims) -> "_MiniArray":
        if len(dims) == 1 and isinstance(dims[0], tuple):
            dims = dims[0]
        if dims == (-1,):
            return _MiniArray(self._flat, (len(self._flat),), self.dtype)
        return _MiniArray(self._flat, dims, self.dtype)

    def max(self) -> float:
        return max(self._flat) if self._flat else 0.0

    def sum(self) -> float:
        return sum(self._flat)

    def __sub__(self, other):
        val = float(other)
        return _MiniArray([x - val for x in self._flat], self.shape, self.dtype)

    def __itruediv__(self, other):
        val = float(other)
        self._flat = [x / val for x in self._flat]
        return self

    def __ge__(self, thresh):
        val = float(thresh)
        return [x >= val for x in self._flat]

    def astype(self, dtype) -> "_MiniArray":
        return _MiniArray(self._flat, self.shape, str(dtype))

    def tobytes(self) -> bytes:
        import struct
        return struct.pack(f"<{len(self._flat)}f", *self._flat)


def _build_stdlib_numpy_pil_torch_shims() -> dict[str, ModuleType]:
    import struct

    np_mod = ModuleType("numpy")
    np_mod.float32 = "float32"
    np_mod.int32 = "int32"
    np_mod.ndarray = _MiniArray

    def _asarray(obj, dtype="float32"):
        if isinstance(obj, _MiniArray):
            return _MiniArray(obj._flat, obj.shape, str(dtype))
        if hasattr(obj, "_mini_pil_size"):
            w, h = obj._mini_pil_size
            val = float(getattr(obj, "_mini_val", 1.0))
            return _MiniArray([val] * (h * w * 3), (h, w, 3), str(dtype))
        if isinstance(obj, (list, tuple)):
            if obj and isinstance(obj[0], _MiniArray):
                flat = []
                for item in obj:
                    flat.extend(item._flat)
                return _MiniArray(flat, (len(obj),) + obj[0].shape, str(dtype))
            if obj and isinstance(obj[0], (list, tuple)):
                rows = len(obj)
                cols = len(obj[0])
                flat = [float(v) for row in obj for v in row]
                return _MiniArray(flat, (rows, cols), str(dtype))
            return _MiniArray([float(v) for v in obj], (len(obj),), str(dtype))
        return _MiniArray([float(obj)], (1,), str(dtype))

    np_mod.asarray = _asarray
    np_mod.array = _asarray
    np_mod.ascontiguousarray = _asarray

    def _expand_dims(arr, axis=0):
        a = _asarray(arr)
        if axis == 0:
            return _MiniArray(a._flat, (1,) + a.shape, a.dtype)
        raise ValueError("axis!=0 unsupported in shim")

    def _stack(chunks, axis=0):
        items = [_asarray(c) for c in chunks]
        flat = []
        for it in items:
            flat.extend(it._flat)
        return _MiniArray(flat, (len(items),) + items[0].shape, items[0].dtype)

    def _concatenate(chunks, axis=0):
        items = [_asarray(c) for c in chunks]
        flat = []
        total0 = 0
        for it in items:
            flat.extend(it._flat)
            total0 += it.shape[0]
        return _MiniArray(flat, (total0,) + items[0].shape[1:], items[0].dtype)

    np_mod.expand_dims = _expand_dims
    np_mod.stack = _stack
    np_mod.concatenate = _concatenate
    np_mod.flatnonzero = lambda cond: [i for i, flag in enumerate(cond) if flag]
    np_mod.isfinite = lambda arr: SimpleNamespace(all=lambda: True)
    np_mod.exp = lambda arr: _MiniArray([math.exp(x) for x in _asarray(arr)._flat], _asarray(arr).shape)
    np_mod.argsort = lambda arr: sorted(range(_asarray(arr).size), key=lambda i: _asarray(arr)._flat[i])
    np_mod.__neg__ = lambda arr: arr

    def _neg_mini(self):
        return _MiniArray([-x for x in self._flat], self.shape, self.dtype)

    _MiniArray.__neg__ = _neg_mini

    def _np_save(path, arr):
        a = _asarray(arr)
        header = json.dumps({"shape": list(a.shape)}).encode("utf-8")
        with Path(path).open("wb") as fh:
            fh.write(struct.pack("<I", len(header)))
            fh.write(header)
            fh.write(a.tobytes())

    def _np_load(path):
        raw = Path(path).read_bytes()
        hlen = struct.unpack("<I", raw[:4])[0]
        meta = json.loads(raw[4 : 4 + hlen].decode("utf-8"))
        body = raw[4 + hlen :]
        cnt = len(body) // 4
        vals = list(struct.unpack(f"<{cnt}f", body))
        return _MiniArray(vals, tuple(meta["shape"]))

    np_mod.save = _np_save
    np_mod.load = _np_load

    # Minimal PIL shim
    pil_mod = ModuleType("PIL")
    img_mod = ModuleType("PIL.Image")
    img_mod.LANCZOS = 1

    class _FakePilImage:
        def __init__(self, size=(64, 64), val=1.0):
            self.size = size
            self.width, self.height = size
            self._mini_pil_size = size
            self._mini_val = val

        def convert(self, _mode):
            return _FakePilImage(self.size, self._mini_val)

        def resize(self, new_size, *_a, **_kw):
            return _FakePilImage(new_size, self._mini_val)

        def paste(self, src, *_a, **_kw):
            self._mini_val = getattr(src, "_mini_val", self._mini_val)

        def close(self):
            pass

    img_mod.new = lambda _mode, size, _color=None: _FakePilImage(size, 1.0)
    img_mod._FakePilImage = _FakePilImage
    pil_mod.Image = img_mod

    # Minimal torch shim
    torch_mod = ModuleType("torch")
    torch_mod.float32 = "float32"
    torch_mod.float16 = "float16"
    torch_mod.long = "int64"

    class _FakeTensor:
        def __init__(self, arr: _MiniArray, device: str = "cpu"):
            self._arr = arr
            self.shape = arr.shape
            self.device = device
            self.dtype = "float32"

        @property
        def ndim(self) -> int:
            return len(self.shape)

        def size(self):
            return self.shape

        def to(self, device=None, dtype=None):
            dev = str(device) if device is not None else self.device
            return _FakeTensor(self._arr, device=dev)

        def float(self):
            return self

        def norm(self, dim=-1, keepdim=True):
            rows = self.shape[0]
            cols = self.shape[1]
            norms = []
            for r in range(rows):
                row_vals = self._arr._flat[r * cols : (r + 1) * cols]
                n = math.sqrt(sum(v * v for v in row_vals))
                norms.append(n)
            return _FakeTensor(_MiniArray(norms, (rows, 1)), self.device)

        def clamp(self, min=1e-12):
            return _FakeTensor(
                _MiniArray([max(min, x) for x in self._arr._flat], self._arr.shape),
                self.device,
            )

        def __truediv__(self, other):
            rows, cols = self.shape
            out = []
            for r in range(rows):
                denom = other._arr._flat[r]
                for c in range(cols):
                    out.append(self._arr._flat[r * cols + c] / denom)
            return _FakeTensor(_MiniArray(out, self.shape), self.device)

        def __mul__(self, other):
            if isinstance(other, _FakeTensor):
                if self._arr.size == 1 and other._arr.size > 1:
                    s = float(self._arr._flat[0])
                    return _FakeTensor(
                        _MiniArray([s * x for x in other._arr._flat], other.shape),
                        other.device,
                    )
                val = float(other._arr._flat[0])
            else:
                val = float(other)
            return _FakeTensor(
                _MiniArray([x * val for x in self._arr._flat], self._arr.shape),
                self.device,
            )

        def __rmul__(self, other):
            return self.__mul__(other)

        def __matmul__(self, other):
            # (M, K) @ (K, N) -> (M, N)
            m, k = self.shape
            k2, n = other.shape
            assert k == k2
            out = []
            for i in range(m):
                for j in range(n):
                    s = 0.0
                    for p in range(k):
                        s += self._arr._flat[i * k + p] * other._arr._flat[p * n + j]
                    out.append(s)
            return _FakeTensor(_MiniArray(out, (m, n)), self.device)

        def t(self):
            r, c = self.shape
            out = []
            for j in range(c):
                for i in range(r):
                    out.append(self._arr._flat[i * c + j])
            return _FakeTensor(_MiniArray(out, (c, r)), self.device)

        def view(self, *dims):
            if len(dims) == 1 and isinstance(dims[0], tuple):
                dims = dims[0]
            resolved = list(dims)
            if -1 in resolved:
                known = 1
                neg_idx = resolved.index(-1)
                for i, d in enumerate(resolved):
                    if i != neg_idx:
                        known *= d
                resolved[neg_idx] = self._arr.size // known
            return _FakeTensor(_MiniArray(self._arr._flat, tuple(resolved)), self.device)

        def unsqueeze(self, dim: int):
            sh = list(self.shape)
            if dim < 0:
                dim += len(sh) + 1
            sh.insert(dim, 1)
            return _FakeTensor(_MiniArray(self._arr._flat, tuple(sh)), self.device)

        def squeeze(self, dim: int = -1):
            sh = list(self.shape)
            idx = dim if dim >= 0 else len(sh) + dim
            if 0 <= idx < len(sh) and sh[idx] == 1:
                sh.pop(idx)
            return _FakeTensor(_MiniArray(self._arr._flat, tuple(sh) or (1,)), self.device)

        def exp(self):
            return _FakeTensor(
                _MiniArray([math.exp(x) for x in self._arr._flat], self._arr.shape),
                self.device,
            )

        def __getitem__(self, idx):
            if isinstance(idx, tuple) and len(idx) == 3 and idx == (slice(None), 0, slice(None)):
                # (B, S, E)[:, 0, :] -> (B, E)
                b, s, e = self.shape
                out = []
                for bi in range(b):
                    base = bi * s * e
                    out.extend(self._arr._flat[base : base + e])
                return _FakeTensor(_MiniArray(out, (b, e)), self.device)
            raise IndexError(f"unsupported fake tensor slice: {idx}")

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    def _torch_stack(tensors, dim=0):
        arrs = [t._arr for t in tensors]
        return _FakeTensor(_stack(arrs, axis=dim), device=tensors[0].device)

    def _torch_ones(shape, dtype=None, device=None):
        if isinstance(shape, int):
            shape = (shape,)
        total = 1
        for s in shape:
            total *= int(s)
        return _FakeTensor(_MiniArray([1.0] * total, tuple(shape)), device=str(device or "cpu"))

    def _torch_einsum(eq: str, a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
        assert eq.replace(" ", "") == "bcd,cde->bce"
        bsz, c_len, d_len = a.shape
        c2, d2, e_len = b.shape
        assert c_len == c2 and d_len == d2
        out = []
        for bi in range(bsz):
            for ci in range(c_len):
                for ei in range(e_len):
                    s = 0.0
                    for di in range(d_len):
                        a_val = a._arr._flat[(bi * c_len + ci) * d_len + di]
                        b_val = b._arr._flat[(ci * d_len + di) * e_len + ei]
                        s += a_val * b_val
                    out.append(s)
        return _FakeTensor(_MiniArray(out, (bsz, c_len, e_len)), device=a.device)

    def _torch_softmax(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
        assert dim in (2, -1) and len(tensor.shape) == 3
        b, c, d = tensor.shape
        out = []
        for bi in range(b * c):
            seg = tensor._arr._flat[bi * d : (bi + 1) * d]
            mx = max(seg)
            exps = [math.exp(x - mx) for x in seg]
            sm = sum(exps)
            out.extend([x / sm for x in exps])
        return _FakeTensor(_MiniArray(out, tensor.shape), device=tensor.device)

    def _torch_relu(tensor: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(
            _MiniArray([max(0.0, x) for x in tensor._arr._flat], tensor.shape),
            device=tensor.device,
        )

    def _torch_sigmoid(tensor: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(
            _MiniArray([1.0 / (1.0 + math.exp(-x)) for x in tensor._arr._flat], tensor.shape),
            device=tensor.device,
        )

    @contextmanager
    def _noop_ctx(*_a, **_kw):
        yield

    torch_mod._FakeTensor = _FakeTensor
    torch_mod.stack = _torch_stack
    torch_mod.ones = _torch_ones
    torch_mod.einsum = _torch_einsum
    torch_mod.sigmoid = _torch_sigmoid
    torch_mod.nn = SimpleNamespace(
        functional=SimpleNamespace(softmax=_torch_softmax, relu=_torch_relu)
    )
    torch_mod.inference_mode = _noop_ctx
    torch_mod.no_grad = _noop_ctx
    torch_mod.device = lambda d: str(d)
    torch_mod.cuda = SimpleNamespace(
        is_available=lambda: False,
        device_count=lambda: 0,
        device=_noop_ctx,
        empty_cache=lambda: None,
    )

    return {
        "numpy": np_mod,
        "PIL": pil_mod,
        "PIL.Image": img_mod,
        "torch": torch_mod,
    }


@contextmanager
def _ensure_ml_libs():
    try:
        import numpy  # noqa: F401
        import PIL.Image  # noqa: F401
        import torch  # noqa: F401
        yield False
        return
    except Exception:
        pass
    shims = _build_stdlib_numpy_pil_torch_shims()
    with mock.patch.dict(sys.modules, shims):
        yield True


def _make_dummy_pil_images(count: int):
    import PIL.Image as Image
    if hasattr(Image, "_FakePilImage"):
        return [Image._FakePilImage((80, 60), float(i + 1)) for i in range(count)]
    return [Image.new("RGB", (80, 60), (i * 5 % 255, 100, 150)) for i in range(count)]


def _load_worker_app_with_optional_shims():
    """Import worker_app either natively or with pure-stdlib FastAPI/Pydantic shims."""
    try:
        import worker_app
        return worker_app, mock.MagicMock()
    except ModuleNotFoundError:
        pass

    class _HTTPException(Exception):
        def __init__(self, status_code: int, detail=None):
            super().__init__(str(detail))
            self.status_code = int(status_code)
            self.detail = detail

    class _ValidationError(Exception):
        def errors(self):
            return []

    class _BaseModel:
        model_config = {}

        def __init__(self, **kwargs):
            for k, v in self.__class__.__dict__.items():
                if not k.startswith("_") and not callable(v) and k != "model_config":
                    setattr(self, k, v() if callable(v) else v)
            for k, v in kwargs.items():
                setattr(self, k, v)

        def model_dump(self):
            return {
                k: getattr(self, k)
                for k in ("idempotency_key", "input_hash", "count", "dimension", "engine", "gpu_ids", "parameters")
                if hasattr(self, k)
            }

        @classmethod
        def model_validate(cls, data: dict):
            return cls(**data)

    def _field(default=None, default_factory=None, **_kw):
        if default_factory is not None:
            return default_factory()
        return default

    class _FastAPI:
        def __init__(self, **_kw):
            self.routes = {}

        def on_event(self, _ev):
            return lambda fn: fn

        def get(self, path):
            def _dec(fn):
                self.routes[("GET", path)] = fn
                return fn
            return _dec

        def post(self, path):
            def _dec(fn):
                self.routes[("POST", path)] = fn
                return fn
            return _dec

        def put(self, path):
            def _dec(fn):
                self.routes[("PUT", path)] = fn
                return fn
            return _dec

        def delete(self, path):
            def _dec(fn):
                self.routes[("DELETE", path)] = fn
                return fn
            return _dec

    fastapi_mod = ModuleType("fastapi")
    fastapi_mod.FastAPI = _FastAPI
    fastapi_mod.Header = lambda default=None, **_kw: default
    fastapi_mod.HTTPException = _HTTPException
    fastapi_mod.Request = object

    responses_mod = ModuleType("fastapi.responses")
    responses_mod.FileResponse = lambda path, headers=None: {"path": path, "headers": headers or {}}
    responses_mod.JSONResponse = lambda payload, status_code=200: {"payload": payload, "status_code": status_code}
    responses_mod.StreamingResponse = lambda it, **_kw: it

    pydantic_mod = ModuleType("pydantic")
    pydantic_mod.BaseModel = _BaseModel
    pydantic_mod.ConfigDict = lambda **_kw: _kw
    pydantic_mod.Field = _field
    pydantic_mod.ValidationError = _ValidationError

    starlette_conc = ModuleType("starlette.concurrency")

    async def _run_in_tp(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    starlette_conc.run_in_threadpool = _run_in_tp

    shims = {
        "fastapi": fastapi_mod,
        "fastapi.responses": responses_mod,
        "pydantic": pydantic_mod,
        "starlette": ModuleType("starlette"),
        "starlette.concurrency": starlette_conc,
    }
    patcher = mock.patch.dict(sys.modules, shims)
    patcher.start()
    import importlib
    worker_app = importlib.import_module("worker_app")
    return worker_app, patcher


# ══════════════════════════════════════════════════════════════════════════════
# Test Cases
# ══════════════════════════════════════════════════════════════════════════════

class TestWorkerCpuThreadsAndLockFreePyvips(unittest.TestCase):
    def test_default_media_workers_unlocks_32_and_honors_threads_env_up_to_64(self):
        from services import worker_cpu_media as wcm

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AISMART_WORKER_MEDIA_WORKERS", None)
            os.environ.pop("AISMART_WORKER_MEDIA_THREADS", None)

            with mock.patch("os.cpu_count", return_value=32):
                self.assertEqual(wcm.default_media_workers(), 32)
            with mock.patch("os.cpu_count", return_value=36):
                self.assertEqual(wcm.default_media_workers(), 32)
            with mock.patch("os.cpu_count", return_value=8):
                self.assertEqual(wcm.default_media_workers(), 8)

            os.environ["AISMART_WORKER_MEDIA_THREADS"] = "48"
            self.assertEqual(wcm.default_media_workers(), 48)
            os.environ["AISMART_WORKER_MEDIA_THREADS"] = "96"
            self.assertEqual(wcm.default_media_workers(), 64)

            os.environ["AISMART_WORKER_MEDIA_WORKERS"] = "72"
            self.assertEqual(wcm.default_media_workers(), 72)

    def test_generate_pyvips_thumbnail_does_not_acquire_global_pyvips_lock(self):
        from services import worker_cpu_media as wcm

        class _ForbiddenLock:
            def __enter__(self):
                raise AssertionError("_PYVIPS_LOCK must not be acquired during stateless worker thumbnailing")

            def __exit__(self, *args):
                return False

        fake_thumb_mod = ModuleType("services.thumbnail")
        fake_thumb_mod.PYVIPS_AVAILABLE = True
        fake_thumb_mod._PYVIPS_LOCK = _ForbiddenLock()

        fake_pyvips = ModuleType("pyvips")

        class _FakeVipsImg:
            width = 1600
            height = 1200

            def write_to_buffer(self, fmt: str) -> bytes:
                return f"AVIF:{fmt}".encode("ascii")

        fake_pyvips.Image = SimpleNamespace(
            new_from_file=lambda *_a, **_kw: _FakeVipsImg(),
            thumbnail=lambda *_a, **_kw: _FakeVipsImg(),
        )

        with mock.patch.dict(sys.modules, {"services.thumbnail": fake_thumb_mod, "pyvips": fake_pyvips}):
            import services
            with mock.patch.object(services, "thumbnail", fake_thumb_mod, create=True):
                ok, data, mime, ow, oh = wcm._generate_pyvips_thumbnail(
                    "dummy.jpg", 320, 75, avif_effort=4, avif_speed=8
                )
        self.assertTrue(ok)
        self.assertEqual(mime, "image/avif")
        self.assertEqual((ow, oh), (1600, 1200))
        self.assertIn(b"effort=4", data)


class TestWorkerGpuMicroBatchingAndFallbacks(unittest.TestCase):
    def test_infer_wd_microbatches_16_and_falls_back_on_static_batch1(self):
        from services.worker_cpu_media import AlignedAiWorkerRuntime

        with _ensure_ml_libs():
            import numpy as np

            fake_wd_mod = ModuleType("services.wd_tagger")
            fake_wd_mod.MODEL_INPUT_SIZE = 32
            fake_wd_mod.WDTagger = object

            with mock.patch.dict(sys.modules, {"services.wd_tagger": fake_wd_mod}):
                rt = AlignedAiWorkerRuntime()
                batch_shapes: list[tuple] = []

                class _DynamicWdSession:
                    def get_inputs(self):
                        return [SimpleNamespace(name="input_tensor", shape=["batch", 32, 32, 3])]

                    def run(self, _out, feed):
                        arr = feed["input_tensor"]
                        batch_shapes.append(tuple(arr.shape))
                        b = arr.shape[0]
                        rows = [[0.91, 0.20, 0.77] for _ in range(b)]
                        return [np.asarray(rows, dtype=np.float32)]

                dyn_tagger = SimpleNamespace(
                    model=_DynamicWdSession(),
                    tag_names=["1girl", "rating:general", "hatsune_miku"],
                    tag_categories=[0, 9, 4],
                )
                rt._wd_taggers["cuda:0"] = dyn_tagger
                imgs = _make_dummy_pil_images(20)
                out = rt.infer_wd(imgs, floor=0.5, device_str="cuda:0")
                self.assertEqual(len(out), 20)
                self.assertEqual(batch_shapes, [(16, 32, 32, 3), (4, 32, 32, 3)])
                self.assertEqual([t["name"] for t in out[0]["tags"]], ["1girl", "hatsune_miku"])
                self.assertFalse(getattr(dyn_tagger, "_wd_batch1_only", False))

                # Runtime exception on B > 1 must fall back seamlessly to B=1 and cache _wd_batch1_only = True
                fallback_shapes: list[tuple] = []

                class _RuntimeStaticSession:
                    def get_inputs(self):
                        return [SimpleNamespace(name="input_tensor", shape=[None, 32, 32, 3])]

                    def run(self, _out, feed):
                        arr = feed["input_tensor"]
                        fallback_shapes.append(tuple(arr.shape))
                        if arr.shape[0] > 1:
                            raise RuntimeError("Got invalid dimensions for input: batch != 1")
                        return [np.asarray([[0.85, 0.99, 0.40]], dtype=np.float32)]

                static_tagger = SimpleNamespace(
                    model=_RuntimeStaticSession(),
                    tag_names=["sky", "rating:general", "solo"],
                    tag_categories=[0, 9, 0],
                )
                rt._wd_taggers["cuda:1"] = static_tagger
                out_fb = rt.infer_wd(_make_dummy_pil_images(3), floor=0.5, device_str="cuda:1")
                self.assertEqual(len(out_fb), 3)
                self.assertTrue(getattr(static_tagger, "_wd_batch1_only", False))
                self.assertEqual(fallback_shapes[0], (3, 32, 32, 3))
                self.assertEqual(fallback_shapes[1:], [(1, 32, 32, 3)] * 3)

                # Subsequent call skips B > 1 attempt immediately
                fallback_shapes.clear()
                out_fb2 = rt.infer_wd(_make_dummy_pil_images(2), floor=0.5, device_str="cuda:1")
                self.assertEqual(len(out_fb2), 2)
                self.assertEqual(fallback_shapes, [(1, 32, 32, 3), (1, 32, 32, 3)])

    def test_infer_scene_microbatches_32_and_falls_back_on_static_shape(self):
        from services.worker_cpu_media import AlignedAiWorkerRuntime

        with _ensure_ml_libs():
            import numpy as np

            fake_scene_mod = ModuleType("services.scene_local_runtime")
            fake_scene_mod.load_bundled_local_scene = lambda **_kw: None

            with mock.patch.dict(sys.modules, {"services.scene_local_runtime": fake_scene_mod}):
                rt = AlignedAiWorkerRuntime()
                scene_shapes: list[tuple] = []

                class _DynamicSceneSession:
                    def get_inputs(self):
                        return [SimpleNamespace(name="x", shape=[0, 3, 224, 224])]

                    def run(self, _out, feed):
                        arr = feed["x"]
                        scene_shapes.append(tuple(arr.shape))
                        b = arr.shape[0]
                        rows = [[3.0, 1.0, 0.0] for _ in range(b)]
                        return [np.asarray(rows, dtype=np.float32)]

                scene_model = SimpleNamespace(
                    session=_DynamicSceneSession(),
                    input_name="x",
                    names=("beach", "forest", "office"),
                    prepare=lambda _img: np.asarray([0.5] * (3 * 8 * 8), dtype=np.float32).reshape(3, 8, 8),
                )
                rt._scene_models["cuda:0"] = scene_model
                res = rt.infer_scene(_make_dummy_pil_images(40), top_k=2, device_str="cuda:0")
                self.assertEqual(len(res), 40)
                self.assertEqual(scene_shapes, [(32, 3, 8, 8), (8, 3, 8, 8)])
                self.assertEqual([s["name"] for s in res[0]["scenes"]], ["beach", "forest"])

                # Fixed dim0 == 1 static ONNX input shape automatically uses B=1 and sets _scene_batch1_only
                static_calls: list[int] = []

                class _StaticSceneSession:
                    def get_inputs(self):
                        return [SimpleNamespace(name="x", shape=[1, 3, 8, 8])]

                    def run(self, _out, feed):
                        b = feed["x"].shape[0]
                        static_calls.append(b)
                        if b != 1:
                            raise AssertionError("must not call B>1 when input shape[0] == 1")
                        return [np.asarray([[0.2, 2.5, 0.1]], dtype=np.float32)]

                static_scene = SimpleNamespace(
                    session=_StaticSceneSession(),
                    input_name="x",
                    names=("beach", "forest", "office"),
                    prepare=lambda _img: np.asarray([0.5] * (3 * 8 * 8), dtype=np.float32).reshape(3, 8, 8),
                )
                rt._scene_models["cuda:1"] = static_scene
                res_st = rt.infer_scene(_make_dummy_pil_images(4), top_k=1, device_str="cuda:1")
                self.assertEqual(len(res_st), 4)
                self.assertTrue(getattr(static_scene, "_scene_batch1_only", False))
                self.assertEqual(static_calls, [1, 1, 1, 1])
                self.assertEqual(res_st[0]["scenes"][0]["name"], "forest")

    def test_infer_ram_microbatches_16_and_falls_back_to_single_if_rejected(self):
        from services.worker_cpu_media import AlignedAiWorkerRuntime

        with _ensure_ml_libs() as using_shim:
            import numpy as np
            import torch

            fake_ram_mod = ModuleType("services.ram_tagger")
            fake_ram_mod.RamTagger = object

            with mock.patch.dict(sys.modules, {"services.ram_tagger": fake_ram_mod}):
                rt = AlignedAiWorkerRuntime()
                ram_batches: list[int] = []

                def _fake_transform(_img):
                    if using_shim:
                        return torch._FakeTensor(
                            np.asarray([0.1] * (3 * 8 * 8)).reshape(3, 8, 8), device="cpu"
                        )
                    return torch.zeros((3, 8, 8), dtype=torch.float32)

                class _BatchRamCallable:
                    tag_list = ["cat", "deleted_noise", "sunset"]
                    delete_tag_index = {1}

                    def __call__(self, batch_tensor):
                        b = int(batch_tensor.shape[0])
                        ram_batches.append(b)
                        rows = [[0.92, 0.99, 0.61] for _ in range(b)]
                        return np.asarray(rows, dtype=np.float32)

                ram_tagger = SimpleNamespace(
                    device="cpu",
                    transform=_fake_transform,
                    model=_BatchRamCallable(),
                    tag_with_scores=lambda *_a, **_kw: (_ for _ in ()).throw(
                        AssertionError("1-by-1 tag_with_scores should not run when batched forward succeeds")
                    ),
                )
                rt._ram_taggers["cpu"] = ram_tagger
                out = rt.infer_ram(_make_dummy_pil_images(20), floor=0.5, device_str="cpu")
                self.assertEqual(len(out), 20)
                self.assertEqual(ram_batches, [16, 4])
                self.assertEqual([t["name"] for t in out[0]["tags"]], ["cat", "sunset"])

                # Fallback when model forward rejects B > 1
                single_calls = []

                class _RejectBatchRam:
                    tag_list = ["dog"]

                    def __call__(self, batch_tensor):
                        if int(batch_tensor.shape[0]) > 1:
                            raise RuntimeError("static swin window shape mismatch")
                        return np.asarray([[0.88]], dtype=np.float32)

                fb_tagger = SimpleNamespace(
                    device="cpu",
                    transform=_fake_transform,
                    model=_RejectBatchRam(),
                    tag_with_scores=lambda _img, floor=0.5: single_calls.append(floor) or [("dog", 0.88)],
                )
                rt._ram_taggers["cuda:0"] = fb_tagger
                out_fb = rt.infer_ram(_make_dummy_pil_images(3), floor=0.5, device_str="cuda:0")
                self.assertEqual(len(out_fb), 3)
                self.assertTrue(getattr(fb_tagger, "_ram_batch1_only", False))
                self.assertEqual(len(single_calls), 3)
                self.assertEqual(out_fb[0]["tags"], [{"name": "dog", "score": 0.88}])

    def test_infer_search_vram_aware_subchunking_16_on_8gb_and_32_on_16gb(self):
        from services import worker_cpu_media as wcm

        with _ensure_ml_libs() as using_shim:
            import numpy as np
            import torch

            rt = wcm.AlignedAiWorkerRuntime()
            fake_gpus = [
                {"id": 0, "name": "NVIDIA GeForce RTX 3050", "total_memory_mb": 8192},
                {"id": 1, "name": "Tesla T10", "total_memory_mb": 16384},
            ]
            seen_chunks: dict[str, list[int]] = {"cuda:0": [], "cuda:1": [], "cpu": []}

            def _make_encoder(dev_str: str):
                def _prep(_img):
                    if using_shim:
                        return torch._FakeTensor(np.asarray([1.0, 0.0, 0.0, 0.0]), device="cpu")
                    return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

                class _FakeClip:
                    def encode_image(self, batch):
                        b = int(batch.shape[0])
                        seen_chunks[dev_str].append(b)
                        if using_shim:
                            rows = [[3.0, 4.0, 0.0, 0.0] for _ in range(b)]
                            return torch._FakeTensor(np.asarray(rows, dtype=np.float32), device="cpu")
                        return torch.tensor([[3.0, 4.0, 0.0, 0.0]] * b, dtype=torch.float32)

                return {
                    "kind": "clip",
                    "model": _FakeClip(),
                    "preprocess": _prep,
                    "device": "cpu",
                    "device_str": dev_str,
                    "dtype": torch.float32,
                    "dimension": 4,
                    "model_name": "clip:ViT-H-14",
                    "encoder_signature": "clip:ViT-H-14:laion2b_s32b_b79k:fp32",
                    "infer_lock": threading.Lock(),
                }

            with (
                mock.patch.object(wcm, "_detect_cuda_devices", return_value=fake_gpus),
                mock.patch.object(rt, "_get_search_encoder", side_effect=lambda _s, device_str=None: _make_encoder(device_str or "cpu")),
            ):
                res_8g = rt.infer_search(_make_dummy_pil_images(40), device_str="cuda:0")
                res_16g = rt.infer_search(_make_dummy_pil_images(40), device_str="cuda:1")
                res_cpu = rt.infer_search(_make_dummy_pil_images(35), device_str="cpu")

            self.assertEqual(seen_chunks["cuda:0"], [16, 16, 8])
            self.assertEqual(seen_chunks["cuda:1"], [32, 8])
            self.assertEqual(seen_chunks["cpu"], [16, 16, 3])
            self.assertEqual(len(res_8g), 40)
            self.assertEqual(len(res_16g), 40)
            self.assertEqual(len(res_cpu), 35)
            # Verify L2 normalization ([3, 4, 0, 0] -> [0.6, 0.8, 0, 0])
            import struct
            raw_vec = struct.unpack("<4f", base64.b64decode(res_8g[0]["embedding_b64"]))
            self.assertAlmostEqual(raw_vec[0], 0.6, places=5)
            self.assertAlmostEqual(raw_vec[1], 0.8, places=5)


class TestFleetNegativeCacheAutoScaleTelemetryAndLanHttp(unittest.TestCase):
    def test_15s_negative_probe_cache_zero_ms_skip_and_invalidation(self):
        from services import remote_compute as rc

        with _isolated_profile_env():
            hs_online = _make_hs(
                "gpu-node-linux",
                gpus=[{"id": i, "name": "Tesla T10", "total_memory_mb": 16384} for i in range(5)],
                cpus=36,
            )
            probe_calls: list[tuple[str, float]] = []

            def _fake_hs(ep, _token, **kw):
                probe_calls.append((ep, float(kw.get("timeout", 99))))
                if "10.20.0.5" in ep:
                    raise TimeoutError("gpu-workstation powered off")
                return hs_online

            # Register both nodes while online first, then let 10.20.0.5 go offline
            with mock.patch.object(rc, "_worker_handshake", return_value=hs_online):
                rc.add_or_update_lan_node("gpu-workstation", "http://10.20.0.5:8790", "secret-key-5950x")
                rc.add_or_update_lan_node("gpu-node-linux", "http://192.168.1.20:8790", "secret-key-t10linux")
            rc.clear_probe_cache()

            with mock.patch.object(rc, "_worker_handshake", side_effect=_fake_hs):
                # Batch 1 probes both (using bounded <= 8.0s cold-handshake timeout!) and caches 10.20.0.5 failure
                cands1 = rc._candidate_targets("search")
                self.assertEqual([c["node_id"] for c in cands1], ["gpu-node-linux"])
                self.assertEqual(len(probe_calls), 2)
                self.assertTrue(all(t <= 8.0 for _, t in probe_calls))

                # Batches 2..10 within 15s skip offline 10.20.0.5 in 0 ms with ZERO new probe calls!
                probe_calls.clear()
                t0 = time.perf_counter()
                for _ in range(10):
                    cands_n = rc._candidate_targets("search")
                    self.assertEqual([c["node_id"] for c in cands_n], ["gpu-node-linux"])
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(probe_calls, [])
                self.assertLess(elapsed_ms, 250.0)

                # save_compute_policy() clears _failed_probe_cache
                self.assertIn("http://10.20.0.5:8790", rc._failed_probe_cache)
                rc.save_compute_policy({"prefer_nvenc": True})
                self.assertEqual(rc._failed_probe_cache, {})

                # Repopulate _failed_probe_cache, then verify probe_compute_node() clears it
                rc._candidate_targets("search")
                self.assertIn("http://10.20.0.5:8790", rc._failed_probe_cache)
                rc.probe_compute_node("gpu-node-linux")
                self.assertNotIn("http://10.20.0.5:8790", rc._failed_probe_cache)

    def test_auto_scaled_concurrency_on_2_plus_5_gpus_and_32_plus_36_cpus(self):
        from services import remote_compute as rc

        with _isolated_profile_env():
            hs_pc = _make_hs(
                "gpu-workstation",
                gpus=[
                    {"id": 0, "name": "RTX 3050", "total_memory_mb": 8192},
                    {"id": 1, "name": "Tesla T10", "total_memory_mb": 16384},
                ],
                cpus=32,
            )
            hs_t10 = _make_hs(
                "gpu-node-linux",
                gpus=[{"id": i, "name": "Tesla T10", "total_memory_mb": 16384} for i in range(5)],
                cpus=36,
            )
            hs_map = {
                "http://10.20.0.5:8790": hs_pc,
                "http://192.168.1.20:8790": hs_t10,
            }
            with mock.patch.object(rc, "_worker_handshake", side_effect=lambda ep, *_a, **_kw: hs_map[ep]):
                rc.add_or_update_lan_node("gpu-workstation", "http://10.20.0.5:8790", "secret-key-5950x")
                rc.add_or_update_lan_node("gpu-node-linux", "http://192.168.1.20:8790", "secret-key-t10linux")

            # GPU capacity = 2 + 5 = 7 -> min(32, max(4, 7 * 2)) = 14
            self.assertEqual(rc.get_remote_pipeline_settings("search")["concurrency"], 14)
            self.assertEqual(rc.get_remote_pipeline_settings("wd")["concurrency"], 14)
            self.assertEqual(rc.get_remote_pipeline_settings()["concurrency"], 14)
            self.assertEqual(rc.get_remote_pipeline_settings("search", max_concurrency_cap=8)["concurrency"], 8)

            # CPU capacity = (32 // 4) + (36 // 4) = 8 + 9 = 17 -> min(32, max(4, 17 * 2)) = 32
            self.assertEqual(rc.get_remote_pipeline_settings("thumbnail")["concurrency"], 32)
            self.assertEqual(rc.get_remote_pipeline_settings("color")["concurrency"], 32)
            self.assertEqual(rc.get_remote_pipeline_settings("thumbnail", max_concurrency_cap=20)["concurrency"], 20)

            # Explicit user overrides (> 4 or per-workload concurrency > 0 or env) are preserved
            rc.save_compute_policy({
                "remote_concurrency": 10,
                "workload_configs": {"wd": {"concurrency": 3}},
            })
            self.assertEqual(rc.get_remote_pipeline_settings("search")["concurrency"], 10)
            self.assertEqual(rc.get_remote_pipeline_settings("wd")["concurrency"], 3)

    def test_allow_lan_http_auto_persisted_and_cli_env_supported(self):
        from services import face_worker_client as fwc, remote_compute as rc, worker_registry

        with _isolated_profile_env() as tmp_path:
            # Start with default policy where allow_lan_http is False
            self.assertFalse(rc.get_compute_policy()["allow_lan_http"])
            hs_lan = _make_hs("gpu-node-linux", gpus=[{"id": 0, "name": "Tesla T10", "total_memory_mb": 16384}], cpus=36)
            with mock.patch.object(rc, "_worker_handshake", return_value=hs_lan):
                rc.add_or_update_lan_node("gpu-node-linux", "http://192.168.1.20:8790", "secret-lan-token-123")

            # Policy file must automatically persist allow_lan_http: True!
            policy_file = tmp_path / "m2test_compute_policy.json"
            self.assertTrue(policy_file.is_file())
            persisted = json.loads(policy_file.read_text(encoding="utf-8"))
            self.assertTrue(persisted["allow_lan_http"])
            self.assertTrue(rc.get_compute_policy()["allow_lan_http"])

            # Public Internet HTTP is STILL rejected even after allow_lan_http is True
            with self.assertRaises(ValueError):
                rc.add_or_update_lan_node("bad-pub", "http://8.8.8.8:8790", "secret-lan-token-123", allow_lan_http=True)

            # CLI worker_registry & face_worker_client honor AISMART_ALLOW_LAN_HTTP=1
            reg_cli = tmp_path / "cli_reg"
            reg_cli.mkdir()
            with mock.patch.dict(os.environ, {"AISMART_ALLOW_LAN_HTTP": "1", "CLI_TOK": "cli-secret-1234"}):
                self.assertEqual(fwc.validate_endpoint("http://192.168.1.20:8790/"), "http://192.168.1.20:8790")
                with self.assertRaises(ValueError):
                    fwc.validate_endpoint("http://8.8.8.8:8790/")
                with mock.patch.object(fwc, "_request", return_value=hs_lan):
                    worker_registry.register_node(reg_cli, "cli-lan", "http://192.168.1.20:8790", "CLI_TOK")
                    healthy = worker_registry.healthy_nodes(reg_cli, "faiss-gpu")
                    self.assertEqual(len(healthy), 1)
                    self.assertEqual(healthy[0]["node_id"], "cli-lan")

    def test_cluster_live_telemetry_zero_network_io(self):
        from services import remote_compute as rc

        with _isolated_profile_env():
            hs_pc = _make_hs("gpu-workstation", gpus=[{"id": 0}, {"id": 1}], cpus=32)
            hs_t10 = _make_hs("gpu-node-linux", gpus=[{"id": i} for i in range(5)], cpus=36)
            with mock.patch.object(
                rc, "_worker_handshake",
                side_effect=lambda ep, *_a, **_kw: hs_pc if "10.20.0.5" in ep else hs_t10,
            ):
                rc.save_compute_policy({"mode": "remote_only", "allow_lan_http": True})
                rc.add_or_update_lan_node("gpu-workstation", "http://10.20.0.5:8790", "secret-key-5950x")
                rc.add_or_update_lan_node("gpu-node-linux", "http://192.168.1.20:8790", "secret-key-t10linux")

            with rc._sched_lock:
                rc._node_inflight["gpu-workstation"] = 2
                rc._node_inflight["gpu-node-linux"] = 5
            with rc._probe_lock:
                rc._failed_probe_cache["http://10.20.0.5:8790"] = (time.monotonic(), "ConnectionRefusedError")

            # Guard against any network call inside get_cluster_live_telemetry
            with mock.patch.object(
                rc, "_worker_handshake",
                side_effect=AssertionError("get_cluster_live_telemetry must perform zero network I/O"),
            ):
                snap = rc.get_cluster_live_telemetry()

            self.assertEqual(snap["mode"], "remote_only")
            self.assertEqual(snap["inflight_total"], 7)
            by_id = {n["node_id"]: n for n in snap["nodes"]}
            self.assertEqual(by_id["gpu-workstation"]["gpu_count"], 2)
            self.assertEqual(by_id["gpu-workstation"]["cpu_count"], 32)
            self.assertEqual(by_id["gpu-workstation"]["inflight"], 2)
            self.assertFalse(by_id["gpu-workstation"]["online"])
            self.assertEqual(by_id["gpu-node-linux"]["gpu_count"], 5)
            self.assertEqual(by_id["gpu-node-linux"]["cpu_count"], 36)
            self.assertEqual(by_id["gpu-node-linux"]["inflight"], 5)
            self.assertTrue(by_id["gpu-node-linux"]["online"])

    def test_video_transcode_failover_inflight_and_nvenc_gpu_round_robin(self):
        from services import remote_compute as rc

        with _isolated_profile_env() as tmp_path:
            vid = tmp_path / "clip.mkv"
            vid.write_bytes(b"FAKE_VIDEO_BYTES")
            candidates = [
                {
                    "node_id": "dead-node",
                    "endpoint": "http://10.20.0.5:8790",
                    "token": "tok1",
                    "ca_ref": None,
                    "exec_plan": {"device": "auto", "effective_gpu_ids": [0, 1]},
                },
                {
                    "node_id": "gpu-node-linux",
                    "endpoint": "http://192.168.1.20:8790",
                    "token": "tok2",
                    "ca_ref": None,
                    "exec_plan": {"device": "auto", "effective_gpu_ids": [0, 1, 2]},
                },
            ]
            seen_headers: list[tuple[str, dict, int]] = []

            class _FakeStreamResp:
                def __init__(self, url: str, headers: dict):
                    self.url = url
                    self.headers = headers
                    self.status_code = 502 if "10.20.0.5" in url else 200

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def aread(self):
                    return b"bad gateway"

                async def aiter_bytes(self, chunk_size=65536):
                    # Capture live _node_inflight while streaming!
                    seen_headers.append((
                        self.url,
                        dict(self.headers),
                        rc._node_inflight.get("gpu-node-linux", 0),
                    ))
                    yield b"fmp4-part1-"
                    yield b"fmp4-part2"

            class _FakeAsyncClient:
                def __init__(self, **_kw):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                def stream(self, _method, url, headers=None, content=None):
                    return _FakeStreamResp(url, headers or {})

            fake_httpx = ModuleType("httpx")
            fake_httpx.Timeout = lambda **_kw: None
            fake_httpx.AsyncClient = _FakeAsyncClient

            async def _collect_once() -> bytes:
                parts = []
                async for ch in rc.remote_transcode_video_stream(str(vid), ".mkv"):
                    parts.append(ch)
                return b"".join(parts)

            with (
                mock.patch.dict(sys.modules, {"httpx": fake_httpx}),
                mock.patch.object(rc, "_select_ordered_targets", return_value=candidates),
            ):
                for _ in range(4):
                    data = asyncio.run(_collect_once())
                    self.assertEqual(data, b"fmp4-part1-fmp4-part2")

            # Verify dead-node failed over to gpu-node-linux, inflight was 1 during stream and 0 after,
            # and X-Nvenc-Gpu-Id round-robined across [0, 1, 2]!
            self.assertEqual(rc._node_inflight, {})
            self.assertIn("http://10.20.0.5:8790", rc._failed_probe_cache)
            self.assertEqual([h["X-Nvenc-Gpu-Id"] for _, h, _ in seen_headers], ["0", "1", "2", "0"])
            self.assertTrue(all(inflight == 1 for _, _, inflight in seen_headers))

    def test_remote_cluster_embeddings_24gib_limit_and_finally_delete_job(self):
        from services import face_worker_client as fwc, remote_compute as rc

        self.assertGreaterEqual(rc.REMOTE_CLUSTER_MAX_UPLOAD_BYTES, 24 * 1024 * 1024 * 1024)
        self.assertGreaterEqual(fwc.MAX_CLUSTER_ARTIFACT_BYTES, 24 * 1024 * 1024 * 1024)

        with _isolated_profile_env(), _ensure_ml_libs():
            import numpy as np

            target = {
                "node_id": "gpu-node-linux",
                "endpoint": "http://192.168.1.20:8790",
                "token": "tok",
                "ca_ref": None,
                "allow_lan_http": True,
                "handshake": _make_hs("gpu-node-linux", gpus=[{"id": 0}], cpus=36),
                "exec_plan": {"device": "auto", "effective_gpu_ids": [0]},
            }
            calls: list[tuple[str, str]] = []

            def _fake_req(url, _token, method="GET", **_kw):
                calls.append((method, url))
                if method == "POST" and url.endswith("/v1/jobs"):
                    return {"job_id": "job-clean-01", "lease_token": "lt", "generation": 1, "state": "uploading"}
                if method == "POST" and url.endswith("/start"):
                    return {"state": "running"}
                if method == "GET" and url.endswith("/v1/jobs/job-clean-01"):
                    return {"state": "succeeded"}
                if method == "DELETE":
                    return {"deleted": True}
                return {}

            def _fake_download(_ep, _tok, _jid, _name, target_path, **_kw):
                np.save(target_path, np.asarray([0, 0, 1], dtype=np.int32))

            emb = np.asarray([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], dtype=np.float32)
            with (
                mock.patch.object(rc, "_select_ordered_targets", return_value=[target]),
                mock.patch.object(fwc, "_request", side_effect=_fake_req),
                mock.patch.object(fwc, "_upload", return_value="a" * 64),
                mock.patch.object(fwc, "_download", side_effect=_fake_download),
            ):
                labels = rc.remote_cluster_embeddings(emb)
                self.assertEqual(len(labels), 3)

            self.assertIn(("DELETE", "http://192.168.1.20:8790/v1/jobs/job-clean-01"), calls)

            # Even when clustering job fails, DELETE /v1/jobs/{job_id} MUST still run in finally!
            calls.clear()

            def _failing_req(url, _token, method="GET", **_kw):
                calls.append((method, url))
                if method == "POST" and url.endswith("/v1/jobs"):
                    return {"job_id": "job-fail-02", "lease_token": "lt", "generation": 1, "state": "running"}
                if method == "GET" and url.endswith("/v1/jobs/job-fail-02"):
                    return {"state": "failed", "exit_code": 1}
                return {}

            with (
                mock.patch.object(rc, "_select_ordered_targets", return_value=[target]),
                mock.patch.object(fwc, "_request", side_effect=_failing_req),
            ):
                with self.assertRaises(rc.RemoteComputeUnavailable):
                    rc.remote_cluster_embeddings(emb)

            self.assertIn(("DELETE", "http://192.168.1.20:8790/v1/jobs/job-fail-02"), calls)


class TestWorkerAppFaissGpuCapabilitiesAndJobCleanup(unittest.TestCase):
    def test_auto_role_exposes_real_faiss_gpu_and_aligned_scoped_handshake(self):
        worker_app, patcher = _load_worker_app_with_optional_shims()
        try:
            self.assertGreaterEqual(worker_app.ARTIFACT_MAX_BYTES, 24 * 1024 * 1024 * 1024)
            with tempfile.TemporaryDirectory(prefix="aismart_wa_test_") as tmp:
                tmp_path = Path(tmp)
                fake_cluster = {
                    "faiss_version": "1.8.0",
                    "faiss_cpu": True,
                    "faiss_cpu_smoke": True,
                    "faiss_gpu": True,
                    "faiss_gpu_smoke": True,
                    "faiss_gpu_smoke_by_id": {"0": True, "1": True, "2": True},
                    "faiss_gpu_ids": [0, 1, 2],
                    "engines": ["cpu_small", "faiss_cpu", "faiss_gpu"],
                    "gpu_count": 3,
                    "gpus": [{"id": i, "name": "Tesla T10", "total_memory_mb": 16384} for i in range(3)],
                    "disk_free": 50 * 1024**3,
                    "face_cluster": {"available": True, "semantic_config_hash": "c" * 64},
                }
                fake_cpu_media = {
                    "available": True,
                    "cpu_count": 36,
                    "media_workers": 32,
                    "workloads": ["thumbnail", "color", "video_transcode", "face_cluster"],
                    "aligned_ai": {
                        "available": True,
                        "device": "cuda",
                        "cuda_devices": [{"id": i, "name": "Tesla T10", "total_memory_mb": 16384} for i in range(3)],
                        "workloads": ["search", "video_search", "wd", "ram", "scene", "face"],
                        "search_models": ["clip:ViT-H-14:laion2b_s32b_b79k"],
                    },
                }
                with (
                    mock.patch.dict(os.environ, {"AISMART_WORKER_ROLE": "auto"}),
                    mock.patch.object(worker_app, "DATA_ROOT", tmp_path),
                    mock.patch.object(worker_app, "TOKEN", "m2-secret-token"),
                    mock.patch.object(worker_app, "_cluster_capabilities", return_value=fake_cluster) as cluster_mock,
                    mock.patch.object(worker_app, "_cpu_media_capabilities_safe", return_value=fake_cpu_media),
                    mock.patch.object(
                        worker_app,
                        "_multi_gpu_capabilities",
                        side_effect=AssertionError("auto role scoped handshake must not call legacy gpu_worker_runtime"),
                    ),
                ):
                    worker_app._clear_readiness_cache()
                    hs_full = worker_app.handshake(authorization="Bearer m2-secret-token")
                    caps = hs_full["capabilities"]
                    self.assertTrue(caps["faiss_gpu"])
                    self.assertEqual(caps["faiss_gpu_ids"], [0, 1, 2])
                    self.assertEqual(caps["faiss_gpu_smoke_by_id"], {"0": True, "1": True, "2": True})
                    self.assertEqual(caps["engines"], ["cpu_small", "faiss_cpu", "faiss_gpu"])

                    # Second call hits _cached_cluster_capabilities() without re-running FAISS GPU smoke!
                    worker_app.handshake(authorization="Bearer m2-secret-token")
                    self.assertEqual(cluster_mock.call_count, 1)

                    # Scoped handshakes check aligned_ai instead of legacy gpu_worker_runtime
                    hs_sw = worker_app.handshake(workloads="search,wd", authorization="Bearer m2-secret-token")
                    self.assertTrue(hs_sw["ready"])
                    self.assertTrue(hs_sw["capabilities"]["gpu_workloads"]["available"])
                    self.assertEqual(hs_sw["capabilities"]["usable_gpu_ids"], [0, 1, 2])

                    hs_face = worker_app.handshake(workloads="face", authorization="Bearer m2-secret-token")
                    self.assertTrue(hs_face["ready"])
                    self.assertTrue(hs_face["capabilities"]["face_inference"]["available"])

                    hs_cl = worker_app.handshake(workloads="cluster", authorization="Bearer m2-secret-token")
                    self.assertTrue(hs_cl["ready"])
                    self.assertEqual(hs_cl["capabilities"]["faiss_gpu_ids"], [0, 1, 2])
        finally:
            patcher.stop()

    def test_delete_job_endpoint_and_2hour_stale_job_auto_prune(self):
        worker_app, patcher = _load_worker_app_with_optional_shims()
        try:
            with tempfile.TemporaryDirectory(prefix="aismart_wajobs_") as tmp:
                tmp_path = Path(tmp)
                with (
                    mock.patch.dict(os.environ, {"AISMART_WORKER_ROLE": "auto"}),
                    mock.patch.object(worker_app, "DATA_ROOT", tmp_path),
                    mock.patch.object(worker_app, "TOKEN", "m2-job-token"),
                ):
                    # Seed a 3-hour-old succeeded job, a 10-minute-old failed job, and a 3-hour-old uploading job
                    stale_dir = tmp_path / "stale_done_job"
                    stale_dir.mkdir()
                    (stale_dir / "embeddings.npy").write_bytes(b"OLD_8GB_PAYLOAD")
                    (stale_dir / "job.json").write_text(
                        json.dumps({"state": "succeeded", "updated_at": time.time() - 10800}),
                        encoding="utf-8",
                    )

                    recent_dir = tmp_path / "recent_failed_job"
                    recent_dir.mkdir()
                    (recent_dir / "job.json").write_text(
                        json.dumps({"state": "failed", "updated_at": time.time() - 600}),
                        encoding="utf-8",
                    )

                    active_dir = tmp_path / "active_uploading_job"
                    active_dir.mkdir()
                    (active_dir / "job.json").write_text(
                        json.dumps({"state": "uploading", "updated_at": time.time() - 10800}),
                        encoding="utf-8",
                    )

                    # Creating a new job auto-prunes terminal jobs older than 2 hours (> 7200s)
                    body = worker_app.JobCreate(
                        idempotency_key="fresh-cluster-job-0001",
                        input_hash="b" * 64,
                        count=100,
                        dimension=512,
                        engine="faiss_cpu",
                        gpu_ids=[],
                        parameters={},
                    )
                    created = worker_app.create_job(body, authorization="Bearer m2-job-token")
                    job_id = created["job_id"]
                    self.assertFalse(stale_dir.exists())
                    self.assertTrue(recent_dir.exists())
                    self.assertTrue(active_dir.exists())
                    self.assertTrue((tmp_path / job_id).is_dir())

                    # DELETE /v1/jobs/{job_id} requires Bearer auth
                    with self.assertRaises(Exception) as unauth_ctx:
                        worker_app.delete_job(job_id, authorization=None)
                    self.assertEqual(getattr(unauth_ctx.exception, "status_code", None), 401)
                    self.assertTrue((tmp_path / job_id).exists())

                    # Authorized DELETE terminates any residual process and deletes job directory immediately
                    terminated = []
                    fake_proc = SimpleNamespace(
                        pid=999999,
                        poll=lambda: None,
                        terminate=lambda: terminated.append("term"),
                        wait=lambda timeout=5: 0,
                        kill=lambda: terminated.append("kill"),
                    )
                    worker_app._processes[job_id] = fake_proc
                    with mock.patch.object(worker_app, "os", wraps=os) as os_wrap:
                        if hasattr(os_wrap, "killpg"):
                            delattr(os_wrap, "killpg")
                        deleted = worker_app.delete_job(job_id, authorization="Bearer m2-job-token")
                    self.assertEqual(deleted, {"deleted": True, "job_id": job_id})
                    self.assertFalse((tmp_path / job_id).exists())
                    self.assertNotIn(job_id, worker_app._processes)
                    self.assertEqual(terminated, ["term"])

                    # _watch exits cleanly without raising 404 when job directory was already deleted
                    worker_app._processes[job_id] = SimpleNamespace(wait=lambda: 0)
                    worker_app._watch(job_id, worker_app._processes[job_id], 1, 1)
                    self.assertNotIn(job_id, worker_app._processes)
        finally:
            patcher.stop()

    def test_hybrid_and_cpu_only_capabilities_contracts(self):
        worker_app, patcher = _load_worker_app_with_optional_shims()
        try:
            with tempfile.TemporaryDirectory(prefix="aismart_waroles_") as tmp:
                tmp_path = Path(tmp)
                fake_cluster = {
                    "faiss_cpu": True,
                    "faiss_cpu_smoke": True,
                    "faiss_gpu": True,
                    "faiss_gpu_smoke": True,
                    "faiss_gpu_smoke_by_id": {"0": True, "1": True},
                    "faiss_gpu_ids": [0, 1],
                    "engines": ["cpu_small", "faiss_cpu", "faiss_gpu"],
                    "gpu_count": 2,
                    "gpus": [{"id": 0}, {"id": 1}],
                    "disk_free": 10 * 1024**3,
                }
                with (
                    mock.patch.object(worker_app, "DATA_ROOT", tmp_path),
                    mock.patch.object(worker_app, "_cluster_capabilities", return_value=fake_cluster),
                ):
                    with mock.patch.dict(os.environ, {"AISMART_WORKER_ROLE": "hybrid"}):
                        worker_app._clear_readiness_cache()
                        caps_h = worker_app._capabilities()
                        self.assertTrue(caps_h["faiss_gpu"])
                        self.assertEqual(caps_h["faiss_gpu_ids"], [0, 1])
                        self.assertIn("faiss_gpu", caps_h["engines"])

                    with (
                        mock.patch.dict(os.environ, {"AISMART_WORKER_ROLE": "cpu-only"}),
                        mock.patch.object(
                            worker_app,
                            "_cluster_capabilities",
                            side_effect=AssertionError("cpu-only role must not invoke GPU cluster probe"),
                        ),
                    ):
                        worker_app._clear_readiness_cache()
                        caps_c = worker_app._capabilities()
                        self.assertFalse(caps_c["faiss_gpu"])
                        self.assertEqual(caps_c["faiss_gpu_ids"], [])
                        self.assertIn("cpu_small", caps_c["engines"])
        finally:
            patcher.stop()


class TestAdditionalEdgeCases(unittest.TestCase):
    def test_infer_ram_full_ram_plus_architecture_batching(self):
        from services.worker_cpu_media import AlignedAiWorkerRuntime

        with _ensure_ml_libs() as using_shim:
            import numpy as np
            import torch

            fake_ram_mod = ModuleType("services.ram_tagger")
            fake_ram_mod.RamTagger = object

            with mock.patch.dict(sys.modules, {"services.ram_tagger": fake_ram_mod}):
                rt = AlignedAiWorkerRuntime()
                visual_batches: list[int] = []

                def _make_t(arr_vals, shape):
                    if using_shim:
                        return torch._FakeTensor(np.asarray(arr_vals, dtype=np.float32).reshape(*shape), device="cpu")
                    return torch.tensor(arr_vals, dtype=torch.float32).reshape(*shape)

                class _FakeRamPlusArch:
                    num_class = 3
                    tag_list = ["mountain", "deleted_tag", "river"]
                    delete_tag_index = {1}

                    def __init__(self):
                        # 3 classes * 2 des_per_class = 6 rows, embed_dim = 4
                        self.label_embed = _make_t([0.5] * 24, (6, 4))
                        self.reweight_scale = _make_t([0.0], (1,))

                    def visual_encoder(self, x):
                        b = int(x.shape[0])
                        visual_batches.append(b)
                        return _make_t([1.0] * (b * 2 * 4), (b, 2, 4))

                    def image_proj(self, x):
                        return x

                    def wordvec_proj(self, lab):
                        return lab

                    def tagging_head(self, encoder_embeds=None, **_kw):
                        return (encoder_embeds,)

                    def fc(self, tag_emb):
                        b = int(tag_emb.shape[0])
                        # Logits per class: mountain=+2.0 (sigmoid ~0.88), deleted=+3.0, river=-2.0 (sigmoid ~0.12)
                        vals = []
                        for _ in range(b):
                            vals.extend([2.0, 3.0, -2.0])
                        return _make_t(vals, (b, 3, 1))

                def _prep(_img):
                    return _make_t([0.2] * (3 * 4 * 4), (3, 4, 4))

                tagger = SimpleNamespace(device="cpu", transform=_prep, model=_FakeRamPlusArch())
                rt._ram_taggers["cpu"] = tagger
                out = rt.infer_ram(_make_dummy_pil_images(18), floor=0.5, device_str="cpu")
                self.assertEqual(visual_batches, [16, 2])
                self.assertEqual(len(out), 18)
                self.assertEqual([t["name"] for t in out[0]["tags"]], ["mountain"])

    def test_negative_probe_cache_ttl_expiry_and_env_concurrency_override(self):
        from services import remote_compute as rc

        with _isolated_profile_env():
            hs_pc = _make_hs("gpu-workstation", gpus=[{"id": 0}, {"id": 1}], cpus=32)
            with mock.patch.object(rc, "_worker_handshake", return_value=hs_pc):
                rc.add_or_update_lan_node("gpu-workstation", "http://10.20.0.5:8790", "secret-key-5950x")

            # Seed expired negative probe entry (> 15.0s old) -> must re-probe and succeed!
            with rc._probe_lock:
                rc._probe_cache.clear()
                rc._failed_probe_cache["http://10.20.0.5:8790"] = (time.monotonic() - 16.0, "TimeoutError")

            with mock.patch.object(rc, "_worker_handshake", return_value=hs_pc) as hs_mock:
                cands = rc._candidate_targets("search")
                self.assertEqual(len(cands), 1)
                self.assertEqual(hs_mock.call_count, 1)
                self.assertNotIn("http://10.20.0.5:8790", rc._failed_probe_cache)

            # Env override AISMART_REMOTE_CONCURRENCY wins over auto-scaling
            with mock.patch.dict(os.environ, {"AISMART_REMOTE_CONCURRENCY": "7"}):
                self.assertEqual(rc.get_remote_pipeline_settings("search")["concurrency"], 7)

    def test_auto_batch_size_and_async_prefetch_uncompleted_drain(self):
        from services import remote_compute as rc

        with _isolated_profile_env():
            hs_pc = _make_hs("gpu-workstation", gpus=[{"id": 0}, {"id": 1}], cpus=32)
            hs_t10 = _make_hs("gpu-node-linux", gpus=[{"id": i} for i in range(5)], cpus=36)
            hs_map = {"http://10.20.0.5:8790": hs_pc, "http://192.168.1.20:8790": hs_t10}
            with mock.patch.object(rc, "_worker_handshake", side_effect=lambda ep, *_a, **_kw: hs_map[ep]):
                rc.add_or_update_lan_node("gpu-workstation", "http://10.20.0.5:8790", "secret-key-5950x")
                rc.add_or_update_lan_node("gpu-node-linux", "http://192.168.1.20:8790", "secret-key-t10linux")

            self.assertEqual(rc.get_remote_pipeline_settings("color")["batch_size"], 64)
            self.assertEqual(rc.get_remote_pipeline_settings("wd")["batch_size"], 64)
            self.assertEqual(rc.get_remote_pipeline_settings("ram")["batch_size"], 64)
            self.assertEqual(rc.get_remote_pipeline_settings("scene")["batch_size"], 64)
            self.assertEqual(rc.get_remote_pipeline_settings("search")["batch_size"], 32)
            self.assertEqual(rc.get_remote_pipeline_settings("face")["batch_size"], 32)
            self.assertEqual(rc.get_remote_pipeline_settings("video_search")["video_batch_size"], 7)

            # Verify async producer prefetch + zero-loss uncompleted_batches drain on RemoteComputeUnavailable
            produced = []

            def _gen():
                for idx in range(12):
                    produced.append(idx)
                    yield [idx]

            def _call(batch):
                time.sleep(0.02)
                if batch[0] == 2:
                    raise rc.RemoteComputeUnavailable("node down")
                return batch[0] * 10

            completed = []
            with self.assertRaises(rc.RemoteComputeUnavailable) as ctx:
                for b, res in rc.pipelined_remote_batches(_gen(), _call, concurrency=3):
                    completed.append(b[0])

            uncompleted_flat = [b[0] for b in ctx.exception.uncompleted_batches]
            # Every produced item must either have yielded OR be accounted for in uncompleted_batches!
            self.assertEqual(sorted(completed + uncompleted_flat), sorted(produced))
            self.assertIn(2, uncompleted_flat)

    def test_worker_pstate_controller_wakes_to_p0_and_returns_to_p8_only_when_host_idle(self):
        from services import worker_pstate as wp

        transitions = []

        class _FakeBackend:
            def set_pstate(self, pstate: int) -> None:
                transitions.append(int(pstate))

            def close(self) -> None:
                transitions.append(-1)

        ctrl = wp.WorkerIdlePStateController(
            _FakeBackend(),
            idle_timeout_s=2.0,
            confirm_s=2.0,
            poll_s=10.0,
            low_pstate=8,
            util_threshold=5,
        )
        ctrl._mode = "idle"
        try:
            # 1) Entering busy() must synchronously restore PSTATE_AUTO (16 -> P0 -> triggers host fan mode 01!)
            with ctrl.busy():
                self.assertEqual(transitions, [16])
                self.assertEqual(ctrl._mode, "active")

            # 2) If peer service (e.g. fastllm / ComfyUI) has GPU utilization >= 5%, never force P8!
            ctrl._last_activity = time.monotonic() - 20.0
            with mock.patch.object(wp, "_probe_nvidia_smi_gpus", return_value=[{"util": 42}]):
                ctrl._tick()
            self.assertEqual(ctrl._mode, "active")
            self.assertEqual(transitions, [16])

            # 3) Once all GPUs are < 5% util past idle_timeout + confirm_s, transitions cleanly to P8 (8 -> fan mode 02)
            ctrl._last_activity = time.monotonic() - 20.0
            with mock.patch.object(wp, "_probe_nvidia_smi_gpus", return_value=[{"util": 0}]):
                ctrl._tick()  # starts confirm window
                self.assertIsNotNone(ctrl._idle_since)
                ctrl._idle_since = time.monotonic() - 5.0
                ctrl._tick()  # confirms idle -> P8!
            self.assertEqual(ctrl._mode, "idle")
            self.assertEqual(transitions, [16, 8])
        finally:
            with mock.patch.object(wp, "_probe_nvidia_smi_gpus", return_value=[{"util": 0}]):
                ctrl.stop()

    def test_cpu_process_pool_worker_sizing_and_transport_retry(self):
        import httpx
        from services import remote_compute as rc, worker_cpu_media as wcm

        with mock.patch.object(os, "cpu_count", return_value=36):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("AISMART_WORKER_PROCESS_POOL", None)
                os.environ.pop("AISMART_WORKER_USE_PROCESS_POOL", None)
                self.assertEqual(wcm.default_cpu_process_workers(), 28)
            with mock.patch.dict(os.environ, {"AISMART_WORKER_PROCESS_POOL": "0"}):
                self.assertEqual(wcm.default_cpu_process_workers(), 0)
            with mock.patch.dict(os.environ, {"AISMART_WORKER_PROCESS_POOL": "20"}):
                self.assertEqual(wcm.default_cpu_process_workers(), 20)
            with mock.patch.dict(os.environ, {"AISMART_WORKER_USE_PROCESS_POOL": "0"}):
                self.assertEqual(wcm._get_shared_cpu_process_pool(), (None, 0))

        # Verify _post_json retries once on stale keep-alive httpx.TransportError and resets pool
        target = {
            "node_id": "gpu-node-linux",
            "endpoint": "http://192.168.1.20:8790",
            "token": "tok",
            "ca_ref": None,
            "allow_lan_http": True,
        }
        post_calls = []

        class _FakeResp:
            status_code = 200
            text = '{"ok": true}'
            content = b'{"ok": true}'

            def json(self):
                return {"ok": True}

        class _FakeClient:
            def post(self, url, **_kw):
                post_calls.append(url)
                if len(post_calls) == 1:
                    raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
                return _FakeResp()

            def close(self):
                pass

        with mock.patch.object(rc, "_get_httpx_client", side_effect=lambda *_a, **_kw: _FakeClient()):
            res = rc._post_json(target, "/v1/media/infer", {"workloads": ["color"]})
            self.assertEqual(res, {"ok": True})
            self.assertEqual(len(post_calls), 2)

    def test_async_dead_node_reprobe_zero_stall_and_u8_batch_normalization(self):
        from services import remote_compute as rc
        from services.worker_cpu_media import AlignedAiWorkerRuntime

        with _isolated_profile_env():
            hs_t10 = _make_hs("gpu-node-linux", gpus=[{"id": 0}, {"id": 1}], cpus=36)
            hs_pc = _make_hs("gpu-workstation", gpus=[{"id": 0}], cpus=32)
            with mock.patch.object(rc, "_worker_handshake", side_effect=[hs_t10, hs_pc]):
                rc.add_or_update_lan_node("gpu-node-linux", "http://192.168.1.20:8790", "secret-t10-key")
                rc.add_or_update_lan_node("gpu-workstation", "http://10.20.0.5:8790", "secret-pc-key")

            # Seed gpu-node-linux as fresh online in _probe_cache, and gpu-workstation as EXPIRED in _failed_probe_cache
            now_m = time.monotonic()
            with rc._probe_lock:
                rc._probe_cache["http://192.168.1.20:8790"] = (now_m, hs_t10)
                rc._failed_probe_cache["http://10.20.0.5:8790"] = (now_m - 25.0, "TimeoutError")

            slow_called = threading.Event()

            def _slow_dead_handshake(ep, *_a, **_kw):
                slow_called.set()
                time.sleep(0.25)
                raise TimeoutError(f"dead {ep}")

            with mock.patch.object(rc, "_worker_handshake", side_effect=_slow_dead_handshake):
                t0 = time.perf_counter()
                cands = rc._candidate_targets("color")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                # Caller must NOT stall waiting for the 250ms dead handshake!
                self.assertLess(dt_ms, 80.0)
                self.assertEqual([c["node_id"] for c in cands], ["gpu-node-linux"])
                self.assertTrue(slow_called.wait(timeout=2.0))

        # Verify compact uint8 batch normalization paths in infer_wd and infer_scene when real numpy is present
        with _ensure_ml_libs() as using_shim:
            if using_shim:
                return
            import numpy as np

            rt = AlignedAiWorkerRuntime()
            seen_wd_shapes = []

            class _FakeWdModel:
                def get_inputs(self):
                    return [SimpleNamespace(name="input", shape=["batch", 448, 448, 3])]

                def run(self, _out, feed):
                    arr = feed["input"]
                    seen_wd_shapes.append((arr.shape, str(arr.dtype)))
                    return [np.full((arr.shape[0], 2), 0.8, dtype=np.float32)]

            rt._wd_taggers["cpu"] = SimpleNamespace(
                model=_FakeWdModel(),
                tag_names=["tag_a", "tag_b"],
                tag_categories=[0, 4],
            )
            u8_wd = [b"\x80" * (448 * 448 * 3) for _ in range(4)]
            out_wd = rt.infer_wd([], device_str="cpu", preprepared_u8_bgr=u8_wd)
            self.assertEqual(len(out_wd), 4)
            self.assertEqual(seen_wd_shapes, [((4, 448, 448, 3), "float32")])

            seen_sc_shapes = []

            class _FakeScSession:
                def get_inputs(self):
                    return [SimpleNamespace(name="input", shape=["batch", 3, 224, 224])]

                def run(self, _out, feed):
                    arr = feed["input"]
                    seen_sc_shapes.append((arr.shape, str(arr.dtype)))
                    return [np.ones((arr.shape[0], 25), dtype=np.float32)]

            rt._scene_models["cpu"] = SimpleNamespace(
                session=_FakeScSession(),
                input_name="input",
                names=[f"sc_{i}" for i in range(25)],
            )
            u8_sc = [b"\x60" * (224 * 224 * 3) for _ in range(5)]
            out_sc = rt.infer_scene(
                [],
                top_k=25,
                device_str="cpu",
                preprepared_u8_rgb=u8_sc,
                rgb_stats=((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
            )
            self.assertEqual(len(out_sc), 5)
            self.assertEqual(seen_sc_shapes, [((5, 3, 224, 224), "float32")])


if __name__ == "__main__":
    unittest.main()
