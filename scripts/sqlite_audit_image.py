# PURPOSE: Hold one immutable physical image for every SQLite database used by a fail-closed audit.
# WHEN: Audit multiple related SQLite stores that must not be replaced or gain WAL/SHM sidecars mid-query.
# MAINTAIN: Lock all canonical paths in order, read only held descriptors, and query deserialized memory images.
# DO NOT: Reopen SQLite by path during a lease, checkpoint sidecars, mutate source bytes, or weaken locking.
"""Stable held-handle SQLite audit images."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sqlite3
import stat


def _strict_lstat(path, label):
    try:
        return os.lstat(path)
    except OSError as exc:
        raise RuntimeError(
            f"{label} lstat failed closed: {path}"
        ) from exc


def _has_reparse_component_strict(path, label):
    current = Path(os.path.abspath(path))
    reparse_flag = getattr(
        stat,
        "FILE_ATTRIBUTE_REPARSE_POINT",
        0x00000400,
    )
    while True:
        details = _strict_lstat(current, label)
        if (
            stat.S_ISLNK(details.st_mode)
            or int(getattr(details, "st_file_attributes", 0))
            & reparse_flag
        ):
            return True
        parent = current.parent
        if parent == current:
            return False
        current = parent


def _path_stat_strict(path, label):
    if _has_reparse_component_strict(path, label):
        raise RuntimeError(f"{label} contains a reparse point: {path}")
    details = _strict_lstat(path, label)
    if not stat.S_ISREG(details.st_mode):
        raise RuntimeError(f"{label} is not a regular file: {path}")
    return details


def _canonical_file(path, label):
    raw = Path(os.path.abspath(path))
    _path_stat_strict(raw, label)
    return Path(os.path.realpath(raw))


def _require_no_sidecars(path, label):
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        try:
            os.lstat(sidecar)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(
                f"{label} sidecar lstat failed closed: {sidecar}"
            ) from exc
        raise RuntimeError(
            f"{label} must not have a {suffix[1:].upper()} sidecar"
        )


def _open_locked(path):
    if os.name == "nt":
        import ctypes
        import msvcrt

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = (
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        )
        create_file.restype = ctypes.c_void_p
        handle = create_file(
            str(path),
            0x80000000,
            0x00000001,
            None,
            3,
            0x00000080 | 0x00200000,
            None,
        )
        invalid = ctypes.c_void_p(-1).value
        if handle == invalid:
            raise OSError(
                ctypes.get_last_error(),
                f"exclusive audit handle unavailable: {path}",
            )
        try:
            return msvcrt.open_osfhandle(
                int(handle),
                os.O_RDONLY | getattr(os, "O_BINARY", 0),
            )
        except BaseException:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            raise

    import fcntl

    descriptor = os.open(
        path,
        os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        fcntl.lockf(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB, 0)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _read_stable(descriptor):
    before = os.fstat(descriptor)
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks = []
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            break
        chunks.append(chunk)
    after = os.fstat(descriptor)
    before_state = (
        int(before.st_dev),
        int(before.st_ino),
        int(before.st_size),
        int(before.st_mtime_ns),
    )
    after_state = (
        int(after.st_dev),
        int(after.st_ino),
        int(after.st_size),
        int(after.st_mtime_ns),
    )
    if before_state != after_state:
        raise RuntimeError("SQLite audit image changed while being read")
    payload = b"".join(chunks)
    if len(payload) != int(after.st_size):
        raise RuntimeError("SQLite audit image read was incomplete")
    return after, payload


@dataclass(frozen=True)
class SQLiteAuditImage:
    label: str
    path: Path
    descriptor: int
    device: int
    inode: int
    size_bytes: int
    mtime_ns: int
    nlink: int
    sha256: str
    payload: bytes

    def connect(self):
        connection = sqlite3.connect(":memory:")
        try:
            payload = bytearray(self.payload)
            if (
                len(payload) < 100
                or payload[:16] != b"SQLite format 3\x00"
                or payload[18] not in {1, 2}
                or payload[19] not in {1, 2}
            ):
                raise RuntimeError(
                    f"SQLite audit image header is invalid: {self.label}"
                )
            payload[18] = 1
            payload[19] = 1
            connection.deserialize(bytes(payload))
            connection.execute("PRAGMA query_only=ON")
            if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise RuntimeError(f"SQLite quick_check failed: {self.label}")
            return connection
        except BaseException:
            connection.close()
            raise


class SQLiteAuditSet:
    def __init__(self, images):
        self._images = dict(images)

    def image(self, label):
        try:
            return self._images[label]
        except KeyError as exc:
            raise KeyError(f"unknown SQLite audit image: {label}") from exc

    def connect(self, label):
        return self.image(label).connect()

    @property
    def labels(self):
        return tuple(self._images)


def _verify_held_path(image):
    errors = []
    try:
        _require_no_sidecars(image.path, image.label)
    except BaseException as exc:
        errors.append(exc)
    try:
        details = _path_stat_strict(
            image.path,
            f"SQLite audit path {image.label}",
        )
        current = (
            int(details.st_dev),
            int(details.st_ino),
            int(details.st_size),
            int(details.st_mtime_ns),
            int(details.st_nlink),
        )
    except BaseException as exc:
        errors.append(exc)
        current = None
    expected = (
        image.device,
        image.inode,
        image.size_bytes,
        image.mtime_ns,
        image.nlink,
    )
    if current is not None and current != expected:
        errors.append(
            RuntimeError(f"SQLite audit path stat changed: {image.label}")
        )
    try:
        held, payload = _read_stable(image.descriptor)
        held_state = (
            int(held.st_dev),
            int(held.st_ino),
            int(held.st_size),
            int(held.st_mtime_ns),
            int(held.st_nlink),
        )
        if (
            held_state != expected
            or hashlib.sha256(payload).hexdigest() != image.sha256
        ):
            raise RuntimeError(
                f"SQLite held image changed: {image.label}"
            )
    except BaseException as exc:
        errors.append(exc)
    if errors:
        primary = errors[0]
        for error in errors[1:]:
            primary.add_note(
                f"SQLite audit image also failed: {error}"
            )
        raise primary


@contextmanager
def acquire_sqlite_audit_set(paths):
    """Acquire all source images in canonical path order or acquire none."""
    if not isinstance(paths, dict) or not paths:
        raise ValueError("SQLite audit paths must be a nonempty mapping")
    normalized = {
        str(label): _canonical_file(path, str(label))
        for label, path in paths.items()
    }
    if len(set(normalized.values())) != len(normalized):
        raise ValueError("SQLite audit paths must be distinct")
    descriptors = []
    images = {}
    primary_error = None
    primary_traceback = None
    secondary_errors = []
    try:
        try:
            for label, path in sorted(
                normalized.items(),
                key=lambda item: str(item[1]).casefold(),
            ):
                _require_no_sidecars(path, label)
                descriptor = _open_locked(path)
                descriptors.append(descriptor)
                _require_no_sidecars(path, label)
                details, payload = _read_stable(descriptor)
                current = _path_stat_strict(
                    path,
                    f"SQLite audit path {label}",
                )
                if (
                    int(details.st_dev),
                    int(details.st_ino),
                ) != (
                    int(current.st_dev),
                    int(current.st_ino),
                ):
                    raise RuntimeError(
                        f"SQLite audit path changed during acquisition: {label}"
                    )
                images[label] = SQLiteAuditImage(
                    label=label,
                    path=path,
                    descriptor=descriptor,
                    device=int(details.st_dev),
                    inode=int(details.st_ino),
                    size_bytes=int(details.st_size),
                    mtime_ns=int(details.st_mtime_ns),
                    nlink=int(details.st_nlink),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    payload=payload,
                )
        except BaseException as exc:
            primary_error = exc
            primary_traceback = exc.__traceback__
        if primary_error is None:
            audit_set = SQLiteAuditSet(images)
            try:
                yield audit_set
            except BaseException as exc:
                primary_error = exc
                primary_traceback = exc.__traceback__
            for image in images.values():
                try:
                    _verify_held_path(image)
                except BaseException as exc:
                    secondary_errors.append(exc)
        else:
            for image in images.values():
                try:
                    _verify_held_path(image)
                except BaseException as exc:
                    secondary_errors.append(exc)
    finally:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except BaseException as exc:
                secondary_errors.append(exc)
    if primary_error is not None:
        for error in secondary_errors:
            primary_error.add_note(f"SQLite audit lease also failed: {error}")
        raise primary_error.with_traceback(primary_traceback)
    if secondary_errors:
        primary = secondary_errors[0]
        for error in secondary_errors[1:]:
            primary.add_note(f"SQLite audit lease also failed: {error}")
        raise primary
