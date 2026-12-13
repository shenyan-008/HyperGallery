# PURPOSE: Serialize temporary Pillow decoder policy changes across Gallery workers.
# WHEN: A decode path must explicitly allow or reject truncated image payloads.
# MAINTAIN: Keep every LOAD_TRUNCATED_IMAGES mutation inside this context manager.
# DO NOT: Hold this lock around unrelated image processing or leave global state changed.
"""Process-safe, concurrency-friendly coordination for Pillow's global decoder policy."""

from contextlib import contextmanager
import threading

from PIL import ImageFile


_DECODER_POLICY_LOCK = threading.RLock()
_DECODER_POLICY_COND = threading.Condition(_DECODER_POLICY_LOCK)
_ACTIVE_MODE: bool | None = None
_ACTIVE_COUNT = 0
_SAVED_VALUE: bool | None = None
_THREAD_LOCAL = threading.local()


@contextmanager
def pillow_truncated_images(enabled: bool):
    """Temporarily set Pillow's truncated-image policy without serializing same-mode threads.

    Multiple worker threads requesting the same ``enabled`` value run concurrently
    without holding the lock during decode/resize.  Threads requesting the opposite
    value wait until active holders drain so global state is never clobbered.
    """
    global _ACTIVE_MODE, _ACTIVE_COUNT, _SAVED_VALUE
    desired = bool(enabled)
    stack = getattr(_THREAD_LOCAL, "modes", None)
    if stack is None:
        stack = []
        _THREAD_LOCAL.modes = stack

    # Same-thread nested call with opposite mode falls back to serial lock to avoid self-deadlock.
    if stack and stack[-1] != desired:
        with _DECODER_POLICY_LOCK:
            previous = ImageFile.LOAD_TRUNCATED_IMAGES
            ImageFile.LOAD_TRUNCATED_IMAGES = desired
            stack.append(desired)
            try:
                yield
            finally:
                stack.pop()
                ImageFile.LOAD_TRUNCATED_IMAGES = previous
        return

    with _DECODER_POLICY_COND:
        while _ACTIVE_COUNT > 0 and _ACTIVE_MODE != desired:
            _DECODER_POLICY_COND.wait()
        if _ACTIVE_COUNT == 0:
            _SAVED_VALUE = ImageFile.LOAD_TRUNCATED_IMAGES
            _ACTIVE_MODE = desired
            ImageFile.LOAD_TRUNCATED_IMAGES = desired
        _ACTIVE_COUNT += 1
        stack.append(desired)

    try:
        yield
    finally:
        with _DECODER_POLICY_COND:
            stack.pop()
            _ACTIVE_COUNT -= 1
            if _ACTIVE_COUNT == 0:
                if _SAVED_VALUE is not None:
                    ImageFile.LOAD_TRUNCATED_IMAGES = _SAVED_VALUE
                _SAVED_VALUE = None
                _ACTIVE_MODE = None
                _DECODER_POLICY_COND.notify_all()
