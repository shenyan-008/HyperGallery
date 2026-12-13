# PURPOSE: Receive fixed-rate P100 samples outside the busy Gallery Controller process.
# WHEN: Formal Scene monitoring needs trustworthy local receipt timestamps from one SSH stream.
# MAINTAIN: Timestamp complete lines immediately, preserve SSH status, and stop cooperatively.
# DO NOT: Inspect media, write databases, relax timing limits, or hide receiver/SSH failures.
from __future__ import annotations

from collections import deque
import multiprocessing
import os
import queue
import subprocess
import threading
import time


RECEIVER_SCHEMA = "p100_fixed_rate_receiver.v1"


class _WindowsKillOnCloseJob:
    """Keep an exact SSH child tied to the receiver process lifetime."""

    def __init__(self, process_id):
        if os.name != "nt":
            raise RuntimeError("Windows process jobs are unavailable")
        import ctypes
        from ctypes import wintypes

        class IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class ExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimitInformation),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD, wintypes.BOOL, wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [
            wintypes.HANDLE, wintypes.HANDLE,
        ]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        information = ExtendedLimitInformation()
        information.BasicLimitInformation.LimitFlags = 0x00002000
        if not kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(information), ctypes.sizeof(information),
        ):
            error = ctypes.get_last_error()
            kernel32.CloseHandle(job)
            raise ctypes.WinError(error)
        process = kernel32.OpenProcess(0x1101, False, int(process_id))
        if not process:
            error = ctypes.get_last_error()
            kernel32.CloseHandle(job)
            raise ctypes.WinError(error)
        try:
            if not kernel32.AssignProcessToJobObject(job, process):
                error = ctypes.get_last_error()
                kernel32.CloseHandle(job)
                raise ctypes.WinError(error)
        finally:
            kernel32.CloseHandle(process)
        self._kernel32 = kernel32
        self._job = job

    def close(self):
        if self._job:
            self._kernel32.CloseHandle(self._job)
            self._job = None


def _clean_stderr(parts) -> str:
    return " ".join("".join(parts).split()).replace(
        "kex_exchange_identification", "SSH key exchange identification",
    )[-2000:]


def _bounded_stop(process, *, timeout=5):
    return_code = process.poll()
    if return_code is not None:
        return int(return_code)
    process.terminate()
    try:
        return int(process.wait(timeout=timeout))
    except subprocess.TimeoutExpired:
        process.kill()
        return int(process.wait(timeout=timeout))


def _run_receiver(
    command, payload, output, stop_event, *, popen=subprocess.Popen,
    monotonic=time.monotonic, record_capacity=4096,
):
    """Own one SSH child and emit locally timestamped records.

    This function is top-level so the production wrapper can use the Windows
    ``spawn`` multiprocessing context. Dependency injection is only for focused
    local tests; production passes no callable objects across the process edge.
    """
    process = None
    stderr_parts = deque(maxlen=256)
    stderr_thread = None
    stdout_thread = None
    received = queue.Queue(maxsize=int(record_capacity))
    process_job = None

    def emit(record):
        output.put({"schema": RECEIVER_SCHEMA, **record})

    def read_stderr():
        try:
            for part in process.stderr:
                stderr_parts.append(str(part))
        except Exception as exc:  # stderr evidence must not crash sample receipt
            stderr_parts.append(f"{type(exc).__name__}: {exc}")

    def read_stdout():
        try:
            for line in process.stdout:
                received.put(("sample", str(line), float(monotonic())))
        except BaseException as exc:
            received.put(("failure", f"{type(exc).__name__}: {exc}"))
        finally:
            received.put(("eof",))

    try:
        process = popen(
            list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        if os.name == "nt" and type(process).__module__ == "subprocess":
            process_job = _WindowsKillOnCloseJob(process.pid)
        stderr_thread = threading.Thread(
            target=read_stderr, name="p100-fixed-rate-stderr", daemon=True,
        )
        stderr_thread.start()
        process.stdin.write(str(payload))
        process.stdin.close()
        emit({"event": "ready", "ssh_pid": int(process.pid)})
        stdout_thread = threading.Thread(
            target=read_stdout, name="p100-fixed-rate-stdout", daemon=True,
        )
        stdout_thread.start()

        return_code = None
        exit_reason = None
        while return_code is None:
            if stop_event.is_set():
                return_code = _bounded_stop(process)
                exit_reason = "stop_requested"
                break
            try:
                record = received.get(timeout=0.1)
            except queue.Empty:
                continue
            if record[0] == "sample":
                emit({
                    "event": "sample",
                    "line": record[1],
                    "receipt_monotonic": record[2],
                })
            elif record[0] == "failure":
                raise RuntimeError(record[1])
            elif record[0] == "eof":
                return_code = int(process.wait())
                exit_reason = "stdout_eof"
            else:
                raise RuntimeError("fixed-rate stdout record is invalid")
        if stdout_thread is not None:
            stdout_thread.join(timeout=5)
            if stdout_thread.is_alive():
                raise RuntimeError("fixed-rate SSH stdout reader did not stop")
        if stderr_thread is not None:
            stderr_thread.join(timeout=5)
        terminal_monotonic = float(monotonic())
        emit({
            "event": "exit",
            "return_code": return_code,
            "stderr": _clean_stderr(stderr_parts),
            "exit_reason": exit_reason or "unknown",
            "terminal_monotonic": terminal_monotonic,
        })
        return 0
    except BaseException as exc:
        return_code = None
        if process is not None:
            try:
                return_code = _bounded_stop(process)
            except BaseException as stop_exc:
                stderr_parts.append(
                    f"{type(stop_exc).__name__}: {stop_exc}"
                )
        if stderr_thread is not None:
            stderr_thread.join(timeout=5)
        if stdout_thread is not None:
            stdout_thread.join(timeout=5)
        emit({
            "event": "failure",
            "error": f"{type(exc).__name__}: {exc}",
            "return_code": return_code,
            "stderr": _clean_stderr(stderr_parts),
        })
        return 1
    finally:
        if process_job is not None:
            process_job.close()


def _receiver_entry(command, payload, output, stop_event, record_capacity):
    raise SystemExit(_run_receiver(
        command, payload, output, stop_event,
        record_capacity=record_capacity,
    ))


class FixedRateSshReceiver:
    """Spawn-isolated owner for a fixed-rate SSH sample stream."""

    def __init__(self, *, command, payload, record_capacity=4096, context=None):
        self._context = context or multiprocessing.get_context("spawn")
        record_capacity = int(record_capacity)
        if not 4 <= record_capacity <= 4096:
            raise ValueError("fixed-rate receiver capacity is out of range")
        self._output = self._context.Queue(maxsize=record_capacity)
        self._stop_event = self._context.Event()
        self._process = self._context.Process(
            target=_receiver_entry,
            args=(
                list(command), str(payload), self._output, self._stop_event,
                record_capacity,
            ),
            name="p100-fixed-rate-receiver",
            daemon=True,
        )
        self._pending = deque()
        self.ssh_pid = None

    @staticmethod
    def _validate_start_record(record):
        if not isinstance(record, dict) or record.get("schema") != RECEIVER_SCHEMA:
            raise RuntimeError("fixed-rate receiver startup record is invalid")
        event = record.get("event")
        if event == "ready" and set(record) == {"schema", "event", "ssh_pid"}:
            ssh_pid = record["ssh_pid"]
            if isinstance(ssh_pid, bool) or not isinstance(ssh_pid, int) or ssh_pid <= 0:
                raise RuntimeError("fixed-rate receiver SSH pid is invalid")
            return int(ssh_pid)
        if event == "failure":
            code = record.get("return_code")
            code_text = "unknown" if code is None else str(int(code))
            detail = " ".join(
                str(record.get("stderr") or record.get("error") or "unknown").split()
            )[-2000:]
            raise RuntimeError(
                f"fixed-rate GPU monitor start failed with code {code_text}: {detail}"
            )
        raise RuntimeError("fixed-rate receiver did not report readiness")

    def start(self, timeout=10):
        self._process.start()
        try:
            record = self._output.get(timeout=float(timeout))
            self.ssh_pid = self._validate_start_record(record)
        except BaseException:
            self.request_stop()
            self._process.join(timeout=5)
            if self._process.is_alive():
                self._force_stop_tree(timeout=5)
            if not self._process.is_alive():
                self.close()
            raise

    def read_records(self, timeout=None):
        """Return the next available receiver records, waiting only for the first."""
        records = list(self._pending)
        self._pending.clear()
        if not records:
            try:
                if timeout is None:
                    records.append(self._output.get())
                else:
                    records.append(self._output.get(timeout=float(timeout)))
            except queue.Empty:
                return records
        while True:
            try:
                records.append(self._output.get_nowait())
            except queue.Empty:
                return records

    def drain(self):
        return self.read_records(timeout=0)

    def request_stop(self):
        self._stop_event.set()

    def poll(self):
        return self._process.exitcode

    def wait(self, timeout=None):
        self._process.join(timeout=timeout)
        if self._process.is_alive():
            raise subprocess.TimeoutExpired("p100-fixed-rate-receiver", timeout)
        return int(self._process.exitcode)

    def terminate(self):
        self._force_stop_tree(timeout=5)

    def kill(self):
        self._force_stop_tree(timeout=5)

    def _force_stop_tree(self, *, timeout):
        if not self._process.is_alive():
            return
        if os.name == "nt":
            result = subprocess.run(
                [
                    "taskkill.exe", "/PID", str(int(self._process.pid)),
                    "/T", "/F",
                ],
                capture_output=True, text=True, timeout=float(timeout),
                check=False,
            )
            self._process.join(timeout=timeout)
            if self._process.is_alive():
                detail = " ".join(
                    (result.stderr or result.stdout or "").split()
                )[-1000:]
                raise RuntimeError(
                    "fixed-rate receiver process tree did not stop: " + detail
                )
        else:
            self._process.terminate()
            self._process.join(timeout=timeout)
            if self._process.is_alive():
                kill = getattr(self._process, "kill", None)
                if kill is None:
                    raise RuntimeError("fixed-rate receiver did not terminate")
                kill()
                self._process.join(timeout=timeout)
            if self._process.is_alive():
                raise RuntimeError("fixed-rate receiver did not stop")

    def close(self):
        if self._process.is_alive():
            raise RuntimeError("fixed-rate receiver is still running")
        self._output.close()
        self._output.join_thread()
