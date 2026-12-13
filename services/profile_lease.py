# PURPOSE: Prevent concurrent pipeline writers for one database profile.
# WHEN: Acquire before starting face or search persistence operations.
# MAINTAIN: Keep the lock process-wide, non-blocking, and portable across Windows and POSIX.
# DO NOT: Delete the lock file or treat an in-process flag as cross-process protection.
from __future__ import annotations

import os
from pathlib import Path


class ProfileLeaseBusy(RuntimeError):
    pass


def _validate_lease_token(value: str, field_name: str, *, allow_dot_prefix: bool = False) -> str:
    text = str(value)
    if (
        not text
        or not text.strip()
        or text in {".", ".."}
        or "/" in text
        or "\\" in text
        or ".." in text
        or "\n" in text
        or "\r" in text
        or "\x00" in text
    ):
        raise ValueError(f"profile lease {field_name} contains invalid characters")
    if allow_dot_prefix and Path(text).name != text:
        raise ValueError(f"profile lease {field_name} must be a direct child file")
    return text


def _unlock_handle(handle) -> None:
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


class ProfileLease:
    def __init__(self, database_dir, operation, lock_name=".face_pipeline.lock", label="face pipeline"):
        safe_lock_name = _validate_lease_token(lock_name, "lock name", allow_dot_prefix=True)
        safe_operation = _validate_lease_token(operation, "operation")
        self.path = Path(database_dir) / safe_lock_name
        self.operation = safe_operation
        self.label = str(label)
        self._handle = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="ascii")
        locked = False
        try:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    if handle.read(1) == "":
                        handle.seek(0)
                        handle.write("0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except (OSError, BlockingIOError) as exc:
                raise ProfileLeaseBusy(
                    f"{self.label} is already active for {self.path.parent}"
                ) from exc
            # Validate payload encoding before truncating so any failure cleanly
            # unlocks and closes the FD without leaking locks or descriptors.
            payload = f"pid={os.getpid()} operation={self.operation}\n"
            payload.encode("ascii")
            handle.seek(0)
            handle.truncate()
            handle.write(payload)
            handle.flush()
            self._handle = handle
            return self
        except BaseException:
            if locked:
                _unlock_handle(handle)
            handle.close()
            raise

    def release(self):
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            _unlock_handle(handle)
        finally:
            handle.close()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, _exc_type, _exc, _traceback):
        self.release()


def acquire_face_pipeline_lease(database_dir, operation):
    return ProfileLease(database_dir, operation).acquire()


def acquire_search_pipeline_lease(database_dir, operation):
    return ProfileLease(
        database_dir,
        operation,
        lock_name=".search_pipeline.lock",
        label="search pipeline",
    ).acquire()


def acquire_thumbnail_reconcile_lease(database_dir, operation):
    """Acquire the profile-wide thumbnail reconcile writer lease."""
    return ProfileLease(
        database_dir,
        operation,
        lock_name=".thumbnail_reconcile.lock",
        label="thumbnail reconcile",
    ).acquire()
