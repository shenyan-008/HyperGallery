# PURPOSE: Coordinate HDD-friendly media IO load hints, per-session video transcode cancellation, and lightweight native-video OS page-cache prewarm.
# WHEN: Imported by routes/viewer.py and services/video_sprite.py during original-file reads, video streaming, or prewarm requests.
# MAINTAIN: Keep stdlib-only (plus optional services.memory_guard / cli_command_center hooks), zero background daemon threads, and safe across Windows/Linux/Docker.
# DO NOT: Run heavy AI/FFmpeg work here or hold global locks across blocking disk reads.
from __future__ import annotations

import asyncio
from collections import deque
import contextvars
import logging
import os
import threading
import time
from typing import Any, Callable, Optional

from fastapi.responses import FileResponse

logger = logging.getLogger(__name__)

_WINDOW_SECONDS = 60.0
_MAX_SAMPLES = 16
_MIN_SAMPLE_BYTES = 256 * 1024  # Ignore tiny files where syscall overhead skews MB/s
_BUSY_THROUGHPUT_MBPS = 30.0
_CLI_CHECK_TTL_SEC = 1.0
_HEAVY_CLI_KEYS = frozenset({
    "scan",
    "thumbnail",
    "colors",
    "itoi",
    "face",
    "converge",
    "update_all",
    "video_itoi",
    "tags",
    "tag-stats",
})

_PREWARM_HEAD_BYTES = 1024 * 1024      # 1 MiB (ftyp + leading moov + first GOP)
_PREWARM_TAIL_BYTES = 512 * 1024       # 512 KiB (trailing moov atom for non-faststart MP4)
_PREWARM_CHUNK_BYTES = 256 * 1024
_PREWARM_COOLDOWN_SEC = 60.0
_PREWARM_MIN_AVAIL_RAM_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB headroom


def _has_active_heavy_cli_task() -> bool:
    """Check whether cli_command_center currently has an active disk-heavy task."""
    try:
        from services import cli_command_center as ccc

        with ccc._lock:
            for key, task_id in list(ccc._latest_by_key.items()):
                if key not in _HEAVY_CLI_KEYS:
                    continue
                task = ccc._tasks.get(task_id)
                if task and task.get("running"):
                    return True
    except Exception:
        return False
    return False


class MediaIOLoadTracker:
    """Track live media IO concurrency, smoothed read throughput, and heavy tasks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_original_reads = 0
        self._active_transcodes = 0
        self._active_sprites = 0
        self._samples: deque[tuple[float, float]] = deque(maxlen=_MAX_SAMPLES)  # (monotonic_ts, mb_per_sec)
        self._cli_busy_cached = False
        self._cli_checked_at = 0.0

    def begin_original_read(self) -> float:
        with self._lock:
            self._active_original_reads += 1
        return time.monotonic()

    def end_original_read(self, total_bytes: int, started_at: float) -> None:
        elapsed = max(0.001, time.monotonic() - started_at)
        with self._lock:
            self._active_original_reads = max(0, self._active_original_reads - 1)
            if total_bytes >= _MIN_SAMPLE_BYTES:
                mbps = (float(total_bytes) / (1024.0 * 1024.0)) / elapsed
                self._samples.append((time.monotonic(), mbps))

    def begin_transcode(self) -> None:
        with self._lock:
            self._active_transcodes += 1

    def end_transcode(self) -> None:
        with self._lock:
            self._active_transcodes = max(0, self._active_transcodes - 1)

    def begin_sprite(self) -> None:
        with self._lock:
            self._active_sprites += 1

    def end_sprite(self) -> None:
        with self._lock:
            self._active_sprites = max(0, self._active_sprites - 1)

    def _is_cli_busy(self, now: float) -> bool:
        with self._lock:
            if now - self._cli_checked_at < _CLI_CHECK_TTL_SEC:
                return self._cli_busy_cached
        busy = _has_active_heavy_cli_task()
        with self._lock:
            self._cli_busy_cached = busy
            self._cli_checked_at = now
        return busy

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        cli_busy = self._is_cli_busy(now)
        with self._lock:
            while self._samples and (now - self._samples[0][0]) > _WINDOW_SECONDS:
                self._samples.popleft()
            active_reads = self._active_original_reads
            active_transcodes = self._active_transcodes
            active_sprites = self._active_sprites
            speeds = [s for _, s in self._samples]

        median_mbps: Optional[float] = None
        if speeds:
            ordered = sorted(speeds)
            mid = len(ordered) // 2
            if len(ordered) % 2 == 1:
                median_mbps = ordered[mid]
            else:
                median_mbps = 0.5 * (ordered[mid - 1] + ordered[mid])

        if cli_busy or active_transcodes > 0 or active_reads >= 3:
            level = "heavy"
        elif active_reads >= 2 or active_sprites > 0 or (
            median_mbps is not None and median_mbps < _BUSY_THROUGHPUT_MBPS
        ):
            level = "busy"
        else:
            level = "idle"

        return {
            "level": level,
            "active_original_reads": active_reads,
            "active_transcodes": active_transcodes,
            "active_sprites": active_sprites,
            "cli_heavy_running": cli_busy,
            "throughput_mbps": round(median_mbps, 1) if median_mbps is not None else None,
        }

    def get_load_level(self) -> str:
        return str(self.snapshot()["level"])

    def reset(self) -> None:
        with self._lock:
            self._active_original_reads = 0
            self._active_transcodes = 0
            self._active_sprites = 0
            self._samples.clear()
            self._cli_busy_cached = False
            self._cli_checked_at = 0.0


class TrackedFileResponse(FileResponse):
    """Starlette FileResponse subclass that reports live read concurrency & throughput without copying chunks."""

    async def __call__(self, scope, receive, send) -> None:
        started = media_io_tracker.begin_original_read()
        bytes_sent = 0
        status_code = 200

        async def _tracked_send(message) -> None:
            nonlocal bytes_sent, status_code
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                status_code = int(message.get("status") or 200)
            elif msg_type == "http.response.body":
                body = message.get("body") or b""
                bytes_sent += len(body)
            await send(message)

        try:
            await super().__call__(scope, receive, _tracked_send)
        finally:
            counted = bytes_sent if status_code in (200, 206) else 0
            media_io_tracker.end_original_read(counted, started)


class TranscodeLease:
    """Handle for one live video transcode stream; supports immediate session preemption."""

    def __init__(self, session_id: str, lease_id: int, registry: "TranscodeSessionRegistry") -> None:
        self.session_id = session_id
        self.lease_id = lease_id
        self._registry = registry
        self.cancel_event = asyncio.Event()
        try:
            self._loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._callbacks: list[Callable[[], Any]] = []
        self._released = False
        self._lock = threading.Lock()

    def add_cancel_callback(self, callback: Callable[[], Any]) -> None:
        already_cancelled = False
        with self._lock:
            if self.cancel_event.is_set():
                already_cancelled = True
            else:
                self._callbacks.append(callback)
        if already_cancelled:
            try:
                callback()
            except Exception:
                pass

    def _signal_cancel_event(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is self._loop:
                self.cancel_event.set()
            else:
                try:
                    self._loop.call_soon_threadsafe(self.cancel_event.set)
                except RuntimeError:
                    self.cancel_event.set()
        else:
            self.cancel_event.set()

    def cancel(self, reason: str = "superseded") -> None:
        callbacks: list[Callable[[], Any]] = []
        with self._lock:
            if not self.cancel_event.is_set():
                self._signal_cancel_event()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for cb in callbacks:
            try:
                cb()
            except Exception as exc:
                logger.debug("transcode cancel callback error (%s): %s", reason, exc)

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            self._callbacks.clear()
        self._registry._release(self)


def _max_concurrent_transcodes() -> int:
    raw = str(os.environ.get("AISMART_MAX_CONCURRENT_TRANSCODES", "4") or "4").strip()
    try:
        return max(1, min(16, int(raw)))
    except ValueError:
        return 4


class TranscodeSessionRegistry:
    """Single-flight per browser tab session + bounded global concurrency for live video transcodes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._by_session: dict[str, TranscodeLease] = {}
        self._active_leases: dict[int, TranscodeLease] = {}

    @staticmethod
    def normalize_session_id(raw: Optional[str]) -> str:
        text = str(raw or "").strip()
        if not text:
            return ""
        cleaned = "".join(ch for ch in text if ch.isalnum() or ch in ("-", "_"))[:48]
        return cleaned

    def acquire(self, session_id: Optional[str] = None) -> TranscodeLease:
        sid = self.normalize_session_id(session_id)
        to_cancel: list[TranscodeLease] = []
        max_slots = _max_concurrent_transcodes()

        with self._lock:
            self._seq += 1
            lease = TranscodeLease(sid, self._seq, self)

            if sid:
                previous = self._by_session.get(sid)
                if previous is not None:
                    to_cancel.append(previous)
                    self._active_leases.pop(previous.lease_id, None)
                self._by_session[sid] = lease

            # If global active transcodes exceed cap, preempt oldest lease(s) to prevent NVENC/CPU avalanche
            while len(self._active_leases) >= max_slots:
                oldest_id = next(iter(self._active_leases))
                oldest = self._active_leases.pop(oldest_id)
                if oldest.session_id and self._by_session.get(oldest.session_id) is oldest:
                    self._by_session.pop(oldest.session_id, None)
                to_cancel.append(oldest)

            self._active_leases[lease.lease_id] = lease

        media_io_tracker.begin_transcode()
        for stale in to_cancel:
            stale.cancel("superseded")
        return lease

    def cancel_session(self, session_id: Optional[str], reason: str = "switched_native") -> bool:
        """Cancel any active transcode owned by `session_id` without occupying or preempting other sessions."""
        sid = self.normalize_session_id(session_id)
        if not sid:
            return False
        previous: Optional[TranscodeLease] = None
        with self._lock:
            previous = self._by_session.pop(sid, None)
            if previous is not None:
                self._active_leases.pop(previous.lease_id, None)
        if previous is not None:
            previous.cancel(reason)
            return True
        return False

    def _release(self, lease: TranscodeLease) -> None:
        with self._lock:
            self._active_leases.pop(lease.lease_id, None)
            if lease.session_id and self._by_session.get(lease.session_id) is lease:
                self._by_session.pop(lease.session_id, None)
        media_io_tracker.end_transcode()

    def active_count(self) -> int:
        with self._lock:
            return len(self._active_leases)

    def reset(self) -> None:
        with self._lock:
            leases = list(self._active_leases.values())
            self._active_leases.clear()
            self._by_session.clear()
        for lease in leases:
            lease.cancel("reset")


_current_transcode_lease: contextvars.ContextVar[Optional["TranscodeLease"]] = contextvars.ContextVar(
    "aismart_current_transcode_lease",
    default=None,
)


def register_active_transcode_cancel_callback(callback: Callable[[], Any]) -> None:
    """Register an immediate kill callback on the active transcode lease (if any), works even under TCP backpressure."""
    lease = _current_transcode_lease.get()
    if lease is not None:
        lease.add_cancel_callback(callback)


def bind_current_transcode_lease(lease: Optional["TranscodeLease"]) -> contextvars.Token:
    return _current_transcode_lease.set(lease)


def unbind_current_transcode_lease(token: contextvars.Token) -> None:
    try:
        _current_transcode_lease.reset(token)
    except Exception:
        pass


async def pull_first_chunk_cancellable(
    gen,
    lease: TranscodeLease,
    request=None,
    poll_interval_sec: float = 0.2,
) -> Optional[bytes]:
    """Pull the first chunk from a transcode stream while reacting immediately to session preemption or disconnect."""
    if lease.cancel_event.is_set():
        return None
    ctx_token = bind_current_transcode_lease(lease)
    next_task = asyncio.create_task(gen.__anext__())
    unbind_current_transcode_lease(ctx_token)
    try:
        while not next_task.done():
            cancel_wait = asyncio.create_task(lease.cancel_event.wait())
            done, _ = await asyncio.wait(
                {next_task, cancel_wait},
                timeout=poll_interval_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
            cancel_wait.cancel()
            try:
                await cancel_wait
            except (asyncio.CancelledError, Exception):
                pass
            if next_task in done:
                break
            if lease.cancel_event.is_set():
                next_task.cancel()
                try:
                    await next_task
                except (asyncio.CancelledError, StopAsyncIteration, Exception):
                    pass
                return None
            if request is not None:
                try:
                    if await request.is_disconnected():
                        lease.cancel("client_disconnected")
                        next_task.cancel()
                        try:
                            await next_task
                        except (asyncio.CancelledError, StopAsyncIteration, Exception):
                            pass
                        return None
                except Exception:
                    pass
        return next_task.result()
    except StopAsyncIteration:
        return None
    except asyncio.CancelledError:
        next_task.cancel()
        try:
            await next_task
        except (asyncio.CancelledError, StopAsyncIteration, Exception):
            pass
        raise


async def wrap_cancellable_transcode_stream(
    gen,
    lease: TranscodeLease,
    request=None,
    first_chunk: Optional[bytes] = None,
):
    """Wrap an async byte generator so session preemption or client disconnect kills it immediately."""
    ctx_token = bind_current_transcode_lease(lease)
    try:
        if first_chunk is not None:
            if lease.cancel_event.is_set():
                return
            yield first_chunk

        while True:
            if lease.cancel_event.is_set():
                break
            if request is not None:
                try:
                    if await request.is_disconnected():
                        lease.cancel("client_disconnected")
                        break
                except Exception:
                    pass

            next_task = asyncio.create_task(gen.__anext__())
            cancel_task = asyncio.create_task(lease.cancel_event.wait())
            done, pending = await asyncio.wait(
                {next_task, cancel_task},
                timeout=0.25,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if next_task in done:
                cancel_task.cancel()
                try:
                    await cancel_task
                except (asyncio.CancelledError, Exception):
                    pass
                try:
                    chunk = next_task.result()
                except StopAsyncIteration:
                    break
                if not chunk:
                    break
                yield chunk
                continue

            if cancel_task in done:
                next_task.cancel()
                try:
                    await next_task
                except (asyncio.CancelledError, StopAsyncIteration, Exception):
                    pass
                break

            # Periodic wakeup (0.25s): check client disconnect while FFmpeg is still producing next chunk
            cancel_task.cancel()
            try:
                await cancel_task
            except (asyncio.CancelledError, Exception):
                pass
            disconnected = False
            if request is not None:
                try:
                    disconnected = await request.is_disconnected()
                except Exception:
                    disconnected = False
            if disconnected or lease.cancel_event.is_set():
                next_task.cancel()
                try:
                    await next_task
                except (asyncio.CancelledError, StopAsyncIteration, Exception):
                    pass
                break

            # Continue awaiting the already-started next_task alongside cancel_event in a tight wait loop
            while not next_task.done():
                cancel_wait = asyncio.create_task(lease.cancel_event.wait())
                done2, _ = await asyncio.wait(
                    {next_task, cancel_wait},
                    timeout=0.25,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                cancel_wait.cancel()
                try:
                    await cancel_wait
                except (asyncio.CancelledError, Exception):
                    pass
                if next_task in done2:
                    break
                if lease.cancel_event.is_set():
                    next_task.cancel()
                    try:
                        await next_task
                    except (asyncio.CancelledError, StopAsyncIteration, Exception):
                        pass
                    break
                if request is not None:
                    try:
                        if await request.is_disconnected():
                            lease.cancel("client_disconnected")
                            next_task.cancel()
                            try:
                                await next_task
                            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                                pass
                            break
                    except Exception:
                        pass

            if next_task.cancelled() or lease.cancel_event.is_set():
                break
            try:
                chunk = next_task.result()
            except StopAsyncIteration:
                break
            if not chunk:
                break
            yield chunk
    finally:
        unbind_current_transcode_lease(ctx_token)
        try:
            await gen.aclose()
        except Exception:
            pass
        lease.release()


_prewarm_lock = threading.Lock()
_prewarm_recent: dict[str, float] = {}


def _is_prewarm_enabled() -> bool:
    raw = str(os.environ.get("AISMART_VIDEO_OS_PREWARM", "1") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _has_prewarm_memory_headroom() -> bool:
    try:
        from services.memory_guard import get_memory_info

        info = get_memory_info()
        avail = int(info.get("available_bytes") or 0)
        total = int(info.get("total_bytes") or 0)
        if avail <= 0 and total <= 0:
            return True
        return avail >= _PREWARM_MIN_AVAIL_RAM_BYTES
    except Exception:
        return True


def prewarm_native_video_head_tail(abs_path: str) -> dict[str, Any]:
    """Read head (1 MiB) + tail (512 KiB, for trailing moov atom) into OS page cache when IO & RAM are idle.

    Zero browser RAM, zero network payload, zero FFmpeg/GPU wakeups.
    """
    if not _is_prewarm_enabled():
        return {"status": "skipped", "reason": "disabled"}
    if not abs_path or not os.path.isfile(abs_path):
        return {"status": "skipped", "reason": "missing"}
    if media_io_tracker.get_load_level() != "idle":
        return {"status": "skipped", "reason": "io_busy"}
    if not _has_prewarm_memory_headroom():
        return {"status": "skipped", "reason": "low_memory"}

    norm = os.path.normpath(abs_path)
    now = time.monotonic()

    # Non-blocking single-flight: never queue prewarms behind each other on HDD
    if not _prewarm_lock.acquire(blocking=False):
        return {"status": "skipped", "reason": "prewarm_in_progress"}

    try:
        last_ts = _prewarm_recent.get(norm)
        if last_ts is not None and (now - last_ts) < _PREWARM_COOLDOWN_SEC:
            return {"status": "skipped", "reason": "cooldown"}

        # Prune stale cooldown entries
        if len(_prewarm_recent) > 128:
            cutoff = now - _PREWARM_COOLDOWN_SEC
            for key in [k for k, ts in _prewarm_recent.items() if ts < cutoff]:
                _prewarm_recent.pop(key, None)

        try:
            size = os.path.getsize(norm)
        except OSError:
            return {"status": "skipped", "reason": "stat_error"}
        if size <= 0:
            return {"status": "skipped", "reason": "empty"}

        head_len = min(size, _PREWARM_HEAD_BYTES)
        tail_offset = max(head_len, size - _PREWARM_TAIL_BYTES) if size > _PREWARM_HEAD_BYTES * 2 else 0
        tail_len = (size - tail_offset) if tail_offset > 0 else 0

        bytes_read = 0
        try:
            with open(norm, "rb") as fh:
                fd = fh.fileno()
                fadvise = getattr(os, "posix_fadvise", None)
                willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
                if fadvise is not None and willneed is not None:
                    try:
                        fadvise(fd, 0, head_len, willneed)
                        if tail_len > 0:
                            fadvise(fd, tail_offset, tail_len, willneed)
                    except OSError:
                        pass

                remaining = head_len
                while remaining > 0:
                    if media_io_tracker.get_load_level() != "idle":
                        return {"status": "aborted", "reason": "io_became_busy", "bytes_read": bytes_read}
                    chunk = fh.read(min(_PREWARM_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    bytes_read += len(chunk)
                    remaining -= len(chunk)

                if tail_len > 0:
                    if media_io_tracker.get_load_level() != "idle":
                        return {"status": "aborted", "reason": "io_became_busy", "bytes_read": bytes_read}
                    fh.seek(tail_offset)
                    remaining = tail_len
                    while remaining > 0:
                        chunk = fh.read(min(_PREWARM_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        bytes_read += len(chunk)
                        remaining -= len(chunk)
        except OSError as exc:
            logger.debug("native video OS prewarm failed (%s): %s", norm, exc)
            return {"status": "skipped", "reason": "read_error"}

        _prewarm_recent[norm] = time.monotonic()
        return {"status": "warmed", "bytes_read": bytes_read}
    finally:
        _prewarm_lock.release()


def reset_prewarm_state() -> None:
    with _prewarm_lock:
        _prewarm_recent.clear()


media_io_tracker = MediaIOLoadTracker()
transcode_registry = TranscodeSessionRegistry()
