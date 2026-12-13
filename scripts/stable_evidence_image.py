# PURPOSE: Read JSON evidence from held OS handles so path swaps cannot change the audited bytes.
# WHEN: Verify measurement, execution, or other JSON files under one evidence directory.
# MAINTAIN: Hold the directory and every file, parse only held bytes, and recheck handles before release.
# DO NOT: Accept nested paths, follow reparse points, mutate evidence, inspect media, or trust path stats alone.
"""Cross-platform held-handle JSON evidence leasing."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat

from scripts.audit_tag_policy import has_reparse_component


@dataclass(frozen=True)
class HeldJsonEvidence:
    label: str
    path: Path
    payload: bytes
    document: object
    sha256: str
    canonical_digest: str
    identity: tuple[int, int, int, int]


def _duplicate_rejecting_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON value: {value}")


def _strict_json(payload: bytes, label: str):
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_duplicate_rejecting_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not strict UTF-8 JSON") from exc


def _canonical_digest(value) -> str:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ValueError("evidence JSON contains a non-canonical value") from exc
    return hashlib.sha256(payload).hexdigest()


def _read_fd(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while True:
        chunk = os.read(fd, 1024 * 1024)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _file_identity(details) -> tuple[int, int, int, int]:
    return (
        int(details.st_dev),
        int(details.st_ino),
        int(details.st_nlink),
        int(details.st_size),
    )


class _DirectoryHandle:
    def __init__(self, path: Path):
        self.path = path
        self.fd: int | None = None
        self.handle = None
        self.identity = None

    def open(self) -> None:
        if os.name == "nt":
            self._open_windows()
        else:
            flags = os.O_RDONLY | os.O_DIRECTORY
            flags |= getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            self.fd = os.open(self.path, flags)
            self.identity = _file_identity(os.fstat(self.fd))

    def _open_windows(self) -> None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        )
        create_file.restype = wintypes.HANDLE
        handle = create_file(
            str(self.path),
            0,
            0x00000001 | 0x00000002,
            None,
            3,
            0x02000000 | 0x00200000,
            None,
        )
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        self.handle = handle
        self.identity = self._windows_identity()

    def _windows_identity(self):
        import ctypes
        from ctypes import wintypes

        class FileInformation(ctypes.Structure):
            _fields_ = [
                ("attributes", wintypes.DWORD),
                ("creation_time_low", wintypes.DWORD),
                ("creation_time_high", wintypes.DWORD),
                ("access_time_low", wintypes.DWORD),
                ("access_time_high", wintypes.DWORD),
                ("write_time_low", wintypes.DWORD),
                ("write_time_high", wintypes.DWORD),
                ("volume_serial", wintypes.DWORD),
                ("size_high", wintypes.DWORD),
                ("size_low", wintypes.DWORD),
                ("nlinks", wintypes.DWORD),
                ("file_index_high", wintypes.DWORD),
                ("file_index_low", wintypes.DWORD),
            ]

        info = FileInformation()
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel32.GetFileInformationByHandle(self.handle, ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        index = (int(info.file_index_high) << 32) | int(info.file_index_low)
        return (
            int(info.volume_serial),
            index,
            int(info.nlinks),
            (int(info.size_high) << 32) | int(info.size_low),
        )

    def open_child(self, name: str) -> int:
        if os.name != "nt":
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            return os.open(name, flags, dir_fd=self.fd)
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        )
        create_file.restype = wintypes.HANDLE
        handle = create_file(
            str(self.path / name),
            0x80000000,
            0x00000001,
            None,
            3,
            0x00200000,
            None,
        )
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDONLY)
        except BaseException:
            kernel32.CloseHandle(handle)
            raise

    def verify(self) -> None:
        if has_reparse_component(self.path):
            raise RuntimeError("evidence directory became a reparse path")
        if not stat.S_ISDIR(self.path.lstat().st_mode):
            raise RuntimeError("evidence directory path is no longer a directory")
        actual = (
            self._windows_identity()
            if os.name == "nt"
            else _file_identity(os.fstat(self.fd))
        )
        if actual != self.identity:
            raise RuntimeError("held evidence directory identity changed")
        current = self.path.stat()
        if os.name != "nt":
            if _file_identity(current) != self.identity:
                raise RuntimeError("evidence directory path changed identity")

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.handle is not None:
            import ctypes

            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(
                self.handle
            )
            self.handle = None


class StableEvidenceImage:
    """Context-managed immutable view of direct-child JSON evidence."""

    def __init__(self, directory: Path, json_files: Mapping[str, Path]):
        if not isinstance(directory, Path):
            raise TypeError("evidence directory must be a Path")
        if not directory.is_absolute():
            raise ValueError("evidence directory must be absolute")
        if has_reparse_component(directory):
            raise ValueError("evidence directory contains a reparse point")
        self.directory = directory.resolve(strict=True)
        if not self.directory.is_dir():
            raise FileNotFoundError("evidence directory is not a directory")
        if not isinstance(json_files, Mapping) or not json_files:
            raise TypeError("JSON evidence files must be a nonempty mapping")
        self._requested = dict(json_files)
        self._directory_handle = _DirectoryHandle(self.directory)
        self._fds: dict[str, int] = {}
        self._held: dict[str, HeldJsonEvidence] = {}
        self._entered = False

    def __enter__(self):
        try:
            self._directory_handle.open()
            seen_paths = set()
            for label, requested_path in self._requested.items():
                if not isinstance(label, str) or not label:
                    raise ValueError("JSON evidence label must be nonempty")
                if not isinstance(requested_path, Path):
                    raise TypeError(f"{label} evidence path must be a Path")
                if not requested_path.is_absolute():
                    raise ValueError(f"{label} evidence path must be absolute")
                if has_reparse_component(requested_path):
                    raise ValueError(f"{label} evidence path contains a reparse point")
                path = requested_path.resolve(strict=True)
                relative = path.relative_to(self.directory)
                if len(relative.parts) != 1:
                    raise ValueError(
                        f"{label} evidence must be a direct child"
                    )
                if path in seen_paths:
                    raise ValueError("JSON evidence paths must be distinct")
                seen_paths.add(path)
                fd = self._directory_handle.open_child(relative.name)
                self._fds[label] = fd
                details = os.fstat(fd)
                if not stat.S_ISREG(details.st_mode):
                    raise ValueError(f"{label} evidence is not a regular file")
                payload = _read_fd(fd)
                document = _strict_json(payload, label)
                self._held[label] = HeldJsonEvidence(
                    label=label,
                    path=path,
                    payload=payload,
                    document=document,
                    sha256=hashlib.sha256(payload).hexdigest(),
                    canonical_digest=_canonical_digest(document),
                    identity=_file_identity(details),
                )
            self._entered = True
            return self
        except BaseException:
            self.close()
            raise

    def json(self, label: str) -> HeldJsonEvidence:
        if not self._entered:
            raise RuntimeError("stable evidence image is not active")
        try:
            return self._held[label]
        except KeyError as exc:
            raise KeyError(f"unknown held JSON evidence: {label}") from exc

    def verify_stable(self) -> None:
        if not self._entered:
            raise RuntimeError("stable evidence image is not active")
        self._directory_handle.verify()
        for label, held in self._held.items():
            fd = self._fds[label]
            if has_reparse_component(held.path):
                raise RuntimeError(f"{label} evidence became a reparse path")
            if not stat.S_ISREG(held.path.lstat().st_mode):
                raise RuntimeError(
                    f"{label} evidence path is no longer a regular file"
                )
            if _file_identity(os.fstat(fd)) != held.identity:
                raise RuntimeError(f"held {label} evidence identity changed")
            if _read_fd(fd) != held.payload:
                raise RuntimeError(f"held {label} evidence bytes changed")
            current = held.path.stat()
            if _file_identity(current) != held.identity:
                raise RuntimeError(f"{label} evidence path changed identity")

    def close(self) -> None:
        for fd in tuple(self._fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        self._directory_handle.close()
        self._entered = False

    def __exit__(self, exception_type, exception, traceback):
        verification_error = None
        try:
            self.verify_stable()
        except BaseException as exc:
            verification_error = exc
        finally:
            self.close()
        if verification_error is not None:
            if exception is not None:
                exception.add_note(
                    f"stable evidence verification also failed: "
                    f"{verification_error}"
                )
                return False
            raise verification_error
        return False


def acquire_stable_evidence_image(
    directory: Path,
    json_files: Mapping[str, Path],
) -> StableEvidenceImage:
    """Return a context manager that holds directory and JSON file handles."""
    return StableEvidenceImage(directory, json_files)
