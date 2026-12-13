# PURPOSE: Summarize aligned dual-P100 activity using dmon or strict fixed-rate direct NVML sampling.
# WHEN: Quantify sustained GPU activity during a real remote benchmark or formal Scene window.
# MAINTAIN: Preserve absolute sample deadlines and report numeric JSON without credentials or media data.
# DO NOT: Write databases, inspect media, change GPU settings, or hide missing samples.
from __future__ import annotations

import argparse
from collections import deque
import ctypes
import json
import math
from pathlib import Path
import subprocess
import threading
import time


def _parse_dmon_line(line):
    fields = str(line).split()
    if len(fields) < 9 or not fields[0].isdigit():
        return None
    try:
        return int(fields[0]), int(fields[1]), int(fields[7])
    except ValueError:
        return None


def summarize_dmon(output: str, skip_samples: int = 0) -> dict:
    rows: dict[int, list[tuple[int, int]]] = {}
    for line in str(output).splitlines():
        parsed = _parse_dmon_line(line)
        if parsed is None:
            continue
        gpu_id, sm_percent, framebuffer_mb = parsed
        rows.setdefault(gpu_id, []).append((sm_percent, framebuffer_mb))
    if len(rows) < 1:
        raise RuntimeError(f"expected at least one GPU in dmon output, got none")
    sample_count = min(len(values) for values in rows.values())
    if skip_samples < 0 or skip_samples >= sample_count:
        raise RuntimeError("warmup skip leaves no aligned GPU samples")
    gpu_ids = sorted(rows)
    aligned = {
        gpu_id: rows[gpu_id][skip_samples:sample_count]
        for gpu_id in gpu_ids
    }
    kept = sample_count - skip_samples
    per_gpu = {}
    for gpu_id in gpu_ids:
        values = aligned[gpu_id]
        active = sum(sm > 0 for sm, _memory in values)
        per_gpu[str(gpu_id)] = {
            "samples": kept,
            "nonzero_sm_samples": active,
            "nonzero_sm_percent": active * 100.0 / kept,
            "peak_sm_percent": max(sm for sm, _memory in values),
            "peak_framebuffer_mb": max(memory for _sm, memory in values),
        }
    both_idle = sum(
        all(aligned[gpu_id][index][0] == 0 for gpu_id in gpu_ids)
        for index in range(kept)
    )
    return {
        "gpu_ids": gpu_ids,
        "skipped_warmup_samples": int(skip_samples),
        "aligned_samples": kept,
        "both_idle_samples": both_idle,
        "per_gpu": per_gpu,
    }


def _emit_fixed_rate_samples(
    *, gpu_ids, sample_count, interval_seconds, maximum_lateness_ms,
    read_sample, emit, monotonic=time.monotonic, sleep=time.sleep,
):
    """Emit samples on absolute deadlines so query cost cannot accumulate."""
    gpu_ids = tuple(int(value) for value in gpu_ids)
    if len(gpu_ids) < 1 or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("fixed-rate sampling requires at least one distinct GPU id")
    sample_count = int(sample_count)
    interval_seconds = float(interval_seconds)
    maximum_lateness_ms = float(maximum_lateness_ms)
    if sample_count < 1 or interval_seconds <= 0 or maximum_lateness_ms < 0:
        raise ValueError("invalid fixed-rate sampling limits")
    origin = float(monotonic())
    for sequence in range(sample_count):
        deadline = origin + sequence * interval_seconds
        remaining = deadline - float(monotonic())
        if remaining > 0:
            sleep(remaining)
        gpus = read_sample(gpu_ids)
        expected = {str(value) for value in gpu_ids}
        if not isinstance(gpus, dict) or set(gpus) != expected:
            raise RuntimeError("direct NVML returned an incomplete GPU pair")
        captured = max(
            float(gpus[str(value)]["captured_monotonic"])
            for value in gpu_ids
        )
        lateness_ms = (captured - deadline) * 1000.0
        if lateness_ms < 0 or lateness_ms > maximum_lateness_ms:
            raise RuntimeError(
                "direct NVML capture lateness exceeds 500 milliseconds"
            )
        emit({
            "schema": "p100_fixed_rate_sample.v1",
            "sequence": sequence,
            "scheduled_monotonic": deadline,
            "captured_monotonic": captured,
            "gpus": gpus,
        })


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _DirectNvmlSampler:
    """Small standard-library NVML reader used only by the streamed remote mode."""

    def __init__(self, gpu_ids):
        self.gpu_ids = tuple(int(value) for value in gpu_ids)
        self._library = ctypes.CDLL("libnvidia-ml.so.1")
        self._init = self._symbol("nvmlInit_v2", "nvmlInit")
        self._handle = self._symbol(
            "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex"
        )
        self._uuid = self._symbol("nvmlDeviceGetUUID")
        self._utilization = self._symbol("nvmlDeviceGetUtilizationRates")
        self._memory = self._symbol("nvmlDeviceGetMemoryInfo")
        self._shutdown = self._symbol("nvmlShutdown")
        self._check(self._init(), "nvmlInit")
        self._handles = {}
        self._uuids = {}
        for gpu_id in self.gpu_ids:
            handle = ctypes.c_void_p()
            self._check(
                self._handle(ctypes.c_uint(gpu_id), ctypes.byref(handle)),
                f"nvmlDeviceGetHandleByIndex({gpu_id})",
            )
            uuid_buffer = ctypes.create_string_buffer(96)
            self._check(
                self._uuid(handle, uuid_buffer, ctypes.c_uint(len(uuid_buffer))),
                f"nvmlDeviceGetUUID({gpu_id})",
            )
            uuid = uuid_buffer.value.decode("ascii", errors="strict")
            if not uuid:
                raise RuntimeError(f"NVML returned an empty UUID for GPU {gpu_id}")
            self._handles[gpu_id] = handle
            self._uuids[gpu_id] = uuid
        if len(set(self._uuids.values())) != len(self._uuids):
            raise RuntimeError("NVML returned duplicate GPU UUIDs")

    def _symbol(self, *names):
        for name in names:
            function = getattr(self._library, name, None)
            if function is not None:
                function.restype = ctypes.c_int
                return function
        raise RuntimeError("NVML symbol is unavailable: " + "/".join(names))

    @staticmethod
    def _check(code, operation):
        if int(code) != 0:
            raise RuntimeError(f"{operation} failed with NVML code {int(code)}")

    def sample(self, gpu_ids):
        if tuple(int(value) for value in gpu_ids) != self.gpu_ids:
            raise RuntimeError("NVML GPU identity order changed")
        result = {}
        for gpu_id in self.gpu_ids:
            utilization = _NvmlUtilization()
            memory = _NvmlMemory()
            handle = self._handles[gpu_id]
            self._check(
                self._utilization(handle, ctypes.byref(utilization)),
                f"nvmlDeviceGetUtilizationRates({gpu_id})",
            )
            self._check(
                self._memory(handle, ctypes.byref(memory)),
                f"nvmlDeviceGetMemoryInfo({gpu_id})",
            )
            result[str(gpu_id)] = {
                "uuid": self._uuids[gpu_id],
                "sm_percent": int(utilization.gpu),
                "framebuffer_mb": int(memory.used // (1024 * 1024)),
                "captured_monotonic": time.monotonic(),
            }
        return result

    def close(self):
        self._check(self._shutdown(), "nvmlShutdown")


def _run_remote_fixed_rate(args):
    sampler = _DirectNvmlSampler(
        tuple(int(value) for value in args.gpus.split(","))
    )
    try:
        _emit_fixed_rate_samples(
            gpu_ids=sampler.gpu_ids,
            sample_count=args.samples,
            interval_seconds=args.interval_seconds,
            maximum_lateness_ms=args.maximum_lateness_ms,
            read_sample=sampler.sample,
            emit=lambda event: print(
                json.dumps(event, sort_keys=True, separators=(",", ":")),
                flush=True,
            ),
        )
    finally:
        sampler.close()
    return 0


class DmonWindowAccumulator:
    def __init__(self, *, gpu_ids=(0, 1), window_samples=15,
                 maximum_pairing_skew_ms=500.0, measurement_samples=None,
                 sample_interval_seconds=1.0,
                 synchronize_measurement=True):
        self.gpu_ids = tuple(int(value) for value in gpu_ids)
        if len(self.gpu_ids) < 1 or len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("at least one distinct GPU id is required")
        self.window_samples = int(window_samples)
        if self.window_samples < 1:
            raise ValueError("window_samples must be positive")
        self.maximum_pairing_skew_ms = float(maximum_pairing_skew_ms)
        if self.maximum_pairing_skew_ms < 0:
            raise ValueError("maximum_pairing_skew_ms must be non-negative")
        self.measurement_samples = (
            None if measurement_samples is None else int(measurement_samples)
        )
        if self.measurement_samples is not None:
            if self.measurement_samples < 1:
                raise ValueError("measurement_samples must be positive")
            if self.measurement_samples % self.window_samples:
                raise ValueError(
                    "measurement_samples must contain complete windows"
                )
        self.sample_interval_seconds = float(sample_interval_seconds)
        if self.sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be positive")
        self.synchronize_measurement = bool(synchronize_measurement)
        self._strict_measurement = self.measurement_samples is not None
        self._cadence_tolerance_seconds = (
            self.maximum_pairing_skew_ms / 1000.0
        )
        self._lock = threading.Lock()
        self._pending = {gpu_id: deque() for gpu_id in self.gpu_ids}
        self._window = []
        self._failed_partial_samples = []
        self._samples = 0
        self._accepted_samples = 0
        self._rejected_samples = 0
        self._both_idle = 0
        self._window_index = 0
        self._rejection_reasons = {}
        self._measurement_started = False
        self._measurement_start_monotonic = None
        self._measurement_end_monotonic = None
        self._last_pair_monotonic = None
        self._missing_samples = 0
        self._shutdown_samples = 0
        self._measurement_complete = False
        self._measurement_failed = False
        self._per_gpu = {
            gpu_id: {
                "nonzero_sm_samples": 0,
                "peak_sm_percent": 0,
                "peak_framebuffer_mb": 0,
            }
            for gpu_id in self.gpu_ids
        }

    @staticmethod
    def _summary(gpu_ids, samples):
        kept = len(samples)
        per_gpu = {}
        for gpu_id in gpu_ids:
            values = [sample["gpus"][str(gpu_id)] for sample in samples]
            active = sum(value["sm_percent"] > 0 for value in values)
            per_gpu[str(gpu_id)] = {
                "samples": kept,
                "nonzero_sm_samples": active,
                "nonzero_sm_percent": active * 100.0 / kept if kept else 0.0,
                "peak_sm_percent": max(
                    (value["sm_percent"] for value in values), default=0,
                ),
                "peak_framebuffer_mb": max(
                    (value["framebuffer_mb"] for value in values), default=0,
                ),
            }
        both_idle = sum(
            all(sample["gpus"][str(gpu_id)]["sm_percent"] == 0
                for gpu_id in gpu_ids)
            for sample in samples
        )
        return {
            "gpu_ids": list(gpu_ids),
            "aligned_samples": kept,
            "both_idle_samples": both_idle,
            "per_gpu": per_gpu,
            "samples": list(samples),
        }

    def _snapshot_locked(self):
        per_gpu = {}
        for gpu_id in self.gpu_ids:
            values = self._per_gpu[gpu_id]
            active = int(values["nonzero_sm_samples"])
            per_gpu[str(gpu_id)] = {
                "samples": self._accepted_samples,
                "nonzero_sm_samples": active,
                "nonzero_sm_percent": (
                    active * 100.0 / self._accepted_samples
                    if self._accepted_samples else 0.0
                ),
                "peak_sm_percent": int(values["peak_sm_percent"]),
                "peak_framebuffer_mb": int(values["peak_framebuffer_mb"]),
            }
        snapshot = {
            "gpu_ids": list(self.gpu_ids),
            "aligned_samples": self._samples,
            "accepted_samples": self._accepted_samples,
            "rejected_samples": self._rejected_samples,
            "both_idle_samples": self._both_idle,
            "partial_window_samples": len(self._window),
            "failed_partial_samples": list(self._failed_partial_samples),
            "monitor_failed": (
                self._rejected_samples > 0
                or self._missing_samples > 0
                or self._shutdown_samples > 0
            ),
            "rejection_reasons": dict(self._rejection_reasons),
            "per_gpu": per_gpu,
        }
        if self._strict_measurement:
            snapshot.update({
                "missing_samples": self._missing_samples,
                "shutdown_samples": self._shutdown_samples,
                "measurement_complete": self._measurement_complete,
                "measurement_start_monotonic": self._measurement_start_monotonic,
                "measurement_end_monotonic": self._measurement_end_monotonic,
            })
        return snapshot

    def _reject_locked(self, sample, reason, *, missing_samples=0):
        sample["accepted"] = False
        sample["rejection_reason"] = reason
        self._rejected_samples += 1
        self._rejection_reasons[reason] = (
            self._rejection_reasons.get(reason, 0) + 1
        )
        self._missing_samples += int(missing_samples)
        self._failed_partial_samples = list(self._window)
        self._window = []
        if self._strict_measurement:
            self._measurement_failed = True
        return {"event": "gpu_sample_rejected", "sample": sample}

    def _fail_missing_interval_locked(self, reason, missing_samples):
        self._rejected_samples += 1
        self._rejection_reasons[reason] = (
            self._rejection_reasons.get(reason, 0) + 1
        )
        self._missing_samples += max(1, int(missing_samples))
        self._failed_partial_samples = list(self._window)
        self._window = []
        self._measurement_failed = True

    def add_line(
        self, line, *, observed_monotonic=None, pair_metadata=None,
        measurement_origin_monotonic=None,
    ):
        parsed = _parse_dmon_line(line)
        if parsed is None or parsed[0] not in self._pending:
            return None
        gpu_id, sm_percent, framebuffer_mb = parsed
        observed = (
            time.monotonic()
            if observed_monotonic is None else float(observed_monotonic)
        )
        with self._lock:
            if self._measurement_complete or self._measurement_failed:
                return None
            self._pending[gpu_id].append(
                (sm_percent, framebuffer_mb, observed),
            )
            if not all(self._pending[value] for value in self.gpu_ids):
                return None
            paired = {
                value: self._pending[value].popleft() for value in self.gpu_ids
            }
            observed_by_gpu = [paired[value][2] for value in self.gpu_ids]
            pair_monotonic = max(observed_by_gpu)
            raw_skew_ms = (
                max(observed_by_gpu) - min(observed_by_gpu)
            ) * 1000.0
            skew_ms = round(raw_skew_ms, 3)
            accepted = raw_skew_ms <= self.maximum_pairing_skew_ms
            sample = {
                "sample_index": self._samples,
                "accepted": accepted,
                "pairing_skew_ms": skew_ms,
                "interval_start_monotonic": None,
                "interval_end_monotonic": pair_monotonic,
                "gpus": {
                    str(value): {
                        "sm_percent": paired[value][0],
                        "framebuffer_mb": paired[value][1],
                        "observed_monotonic": paired[value][2],
                    }
                    for value in self.gpu_ids
                },
            }
            if pair_metadata is not None:
                if not isinstance(pair_metadata, dict):
                    raise TypeError("pair metadata must be a mapping")
                if "fixed_rate" in sample:
                    raise RuntimeError("fixed-rate metadata overlaps sample fields")
                sample["fixed_rate"] = dict(pair_metadata)
            if not accepted:
                self._samples += 1
                sample["sample_index"] = self._samples
                return self._reject_locked(sample, "pairing_skew_exceeded")

            if (
                self._strict_measurement
                and self.synchronize_measurement
                and not self._measurement_started
            ):
                origin = (
                    pair_monotonic
                    if measurement_origin_monotonic is None
                    else float(measurement_origin_monotonic)
                )
                if origin > pair_monotonic:
                    raise ValueError(
                        "measurement origin cannot follow the paired sample"
                    )
                self._measurement_started = True
                self._measurement_start_monotonic = origin
                self._last_pair_monotonic = origin
                return {
                    "event": "gpu_measurement_started",
                    "measurement_start_monotonic": origin,
                }

            if self._strict_measurement:
                if not self._measurement_started:
                    self._measurement_started = True
                    self._measurement_start_monotonic = pair_monotonic
                interval_start = self._last_pair_monotonic
                if self._last_pair_monotonic is not None:
                    interval = pair_monotonic - self._last_pair_monotonic
                    minimum_interval = (
                        self.sample_interval_seconds
                        - self._cadence_tolerance_seconds
                    )
                    maximum_interval = (
                        self.sample_interval_seconds
                        + self._cadence_tolerance_seconds
                    )
                    if interval > maximum_interval:
                        missing = max(
                            1,
                            int(
                                (interval + self._cadence_tolerance_seconds)
                                // self.sample_interval_seconds
                            ) - 1,
                        )
                        self._samples += 1
                        sample["sample_index"] = self._samples
                        return self._reject_locked(
                            sample,
                            "measurement_interval_missing",
                            missing_samples=missing,
                        )
                    if interval < minimum_interval:
                        self._samples += 1
                        sample["sample_index"] = self._samples
                        return self._reject_locked(
                            sample, "measurement_interval_too_short",
                        )
                self._last_pair_monotonic = pair_monotonic
                sample["interval_start_monotonic"] = (
                    self._measurement_start_monotonic
                    if interval_start is None else interval_start
                )
            else:
                sample["interval_start_monotonic"] = (
                    pair_monotonic - self.sample_interval_seconds
                )

            self._samples += 1
            sample["sample_index"] = self._samples

            self._accepted_samples += 1
            if all(paired[value][0] == 0 for value in self.gpu_ids):
                self._both_idle += 1
            for value in self.gpu_ids:
                sm, memory, _observed = paired[value]
                stats = self._per_gpu[value]
                stats["nonzero_sm_samples"] += int(sm > 0)
                stats["peak_sm_percent"] = max(stats["peak_sm_percent"], sm)
                stats["peak_framebuffer_mb"] = max(
                    stats["peak_framebuffer_mb"], memory,
                )
            self._window.append(sample)
            if (
                self._strict_measurement
                and self._accepted_samples == self.measurement_samples
            ):
                self._measurement_complete = True
                self._measurement_end_monotonic = pair_monotonic
            if len(self._window) < self.window_samples:
                return None
            self._window_index += 1
            completed_window = self._window
            self._window = []
            event = self._summary(self.gpu_ids, completed_window)
            event.update({
                "event": "gpu_window",
                "window_index": self._window_index,
                "cumulative": self._snapshot_locked(),
            })
            return event

    def snapshot(self):
        with self._lock:
            return self._snapshot_locked()

    def check_deadline(self, *, observed_monotonic=None):
        """Fail a strict run when no later pair arrives before its deadline."""
        observed = (
            time.monotonic()
            if observed_monotonic is None else float(observed_monotonic)
        )
        with self._lock:
            if (
                self._strict_measurement
                and self._measurement_started
                and not self._measurement_complete
                and not self._measurement_failed
                and self._last_pair_monotonic is not None
            ):
                elapsed = observed - self._last_pair_monotonic
                maximum_interval = (
                    self.sample_interval_seconds
                    + self._cadence_tolerance_seconds
                )
                if elapsed > maximum_interval:
                    missing = max(
                        1,
                        int(
                            (elapsed + self._cadence_tolerance_seconds)
                            // self.sample_interval_seconds
                        ) - 1,
                    )
                    self._fail_missing_interval_locked(
                        "measurement_interval_missing", missing,
                    )
            return self._snapshot_locked()

    def mark_start_timeout(self):
        with self._lock:
            if (
                self._strict_measurement
                and not self._measurement_started
                and not self._measurement_complete
                and not self._measurement_failed
            ):
                self._fail_missing_interval_locked(
                    "measurement_start_timeout", 1,
                )
            return self._snapshot_locked()

    def mark_shutdown(self):
        """Record an incomplete strict measurement without inventing samples."""
        with self._lock:
            if (
                self._strict_measurement
                and self._measurement_started
                and not self._measurement_complete
                and not self._measurement_failed
            ):
                self._shutdown_samples = max(
                    1, self.measurement_samples - self._accepted_samples,
                )
                self._measurement_failed = True
                self._failed_partial_samples = list(self._window)
                self._window = []
            return self._snapshot_locked()


class DmonStreamMonitor:
    def __init__(self, ssh_target, *, gpu_ids=(0, 1), window_samples=15,
                 delay=1, measurement_samples=None,
                 sample_interval_seconds=1.0,
                 synchronize_measurement=True, event_enricher=None,
                 measurement_complete_sink=None,
                 measurement_start_timeout_seconds=30.0,
                 fixed_rate=False,
                 popen=subprocess.Popen,
                 fixed_rate_receiver_factory=None):
        self.ssh_target = str(ssh_target)
        self.gpu_ids = tuple(int(value) for value in gpu_ids)
        self.delay = int(delay)
        self.accumulator = DmonWindowAccumulator(
            gpu_ids=self.gpu_ids,
            window_samples=window_samples,
            measurement_samples=measurement_samples,
            sample_interval_seconds=sample_interval_seconds,
            synchronize_measurement=synchronize_measurement,
        )
        self._popen = popen
        self._fixed_rate_receiver_factory = fixed_rate_receiver_factory
        self._event_enricher = event_enricher
        if (
            measurement_complete_sink is not None
            and not callable(measurement_complete_sink)
        ):
            raise TypeError("measurement_complete_sink must be callable")
        self._measurement_complete_sink = measurement_complete_sink
        self._measurement_complete_sink_called = False
        self.measurement_start_timeout_seconds = float(
            measurement_start_timeout_seconds
        )
        if self.measurement_start_timeout_seconds <= 0:
            raise ValueError(
                "measurement_start_timeout_seconds must be positive"
            )
        self.fixed_rate = bool(fixed_rate)
        if self.fixed_rate and measurement_samples is None:
            raise ValueError("fixed-rate monitor requires measurement_samples")
        self._process = None
        self._thread = None
        self._events = deque()
        self._lock = threading.Lock()
        self._reader_error = None
        self._consumer_error = None
        self._stopping = False
        self._started_monotonic = None
        self._fixed_expected_sequence = 0
        self._fixed_remote_origin = None
        self._fixed_local_origin = None
        self._fixed_gpu_uuids = None
        self._fixed_receiver_return_code = None
        self._fixed_receiver_stderr = ""
        self._fixed_receiver_exit_reason = None
        self._fixed_receiver_terminal_monotonic = None
        self._fixed_receiver_terminal_seen = False
        self._fixed_required_samples = (
            int(measurement_samples) + int(synchronize_measurement)
            if self.fixed_rate else None
        )

    def start(self):
        if self._process is not None:
            raise RuntimeError("GPU activity monitor is already running")
        if self.fixed_rate:
            sample_count = self.accumulator.measurement_samples + int(
                self.accumulator.synchronize_measurement
            )
            command = [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=5",
                "-o", "ServerAliveInterval=5",
                "-o", "ServerAliveCountMax=1",
                self.ssh_target, "python3", "-u", "-",
                "--remote-fixed-rate",
                "--gpus", ",".join(str(value) for value in self.gpu_ids),
                "--samples", str(sample_count),
                "--interval-seconds", str(
                    self.accumulator.sample_interval_seconds
                ),
                "--maximum-lateness-ms", str(
                    self.accumulator.maximum_pairing_skew_ms
                ),
            ]
        else:
            command = [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=5",
                "-o", "ServerAliveInterval=5",
                "-o", "ServerAliveCountMax=3",
                self.ssh_target, "nvidia-smi", "dmon",
                "-i", ",".join(str(value) for value in self.gpu_ids),
                "-s", "um", "-d", str(self.delay),
            ]
        if self.fixed_rate:
            factory = self._fixed_rate_receiver_factory
            if factory is None:
                if __package__:
                    from scripts.p100_fixed_rate_receiver import (
                        FixedRateSshReceiver,
                    )
                else:
                    from p100_fixed_rate_receiver import FixedRateSshReceiver

                factory = FixedRateSshReceiver
            self._process = factory(
                command=command,
                payload=Path(__file__).read_text(encoding="utf-8"),
                record_capacity=sample_count + 4,
            )
            try:
                self._process.start(timeout=10)
            except BaseException:
                self._process = None
                raise
            self._started_monotonic = time.monotonic()
            self._thread = threading.Thread(
                target=self._read_fixed_receiver,
                name="p100-fixed-rate-reader",
                daemon=True,
            )
            self._thread.start()
            return
        self._process = self._popen(
            command,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self._started_monotonic = time.monotonic()
        self._thread = threading.Thread(
            target=self._read_stdout,
            name="p100-dmon-reader",
            daemon=True,
        )
        self._thread.start()

    def _consume_fixed_event(self, document, *, receipt_monotonic):
        if not isinstance(document, dict) or set(document) != {
            "schema", "sequence", "scheduled_monotonic",
            "captured_monotonic", "gpus",
        }:
            raise RuntimeError("fixed-rate sample fields are incomplete")
        if document["schema"] != "p100_fixed_rate_sample.v1":
            raise RuntimeError("fixed-rate sample schema is unsupported")
        sequence = document["sequence"]
        if isinstance(sequence, bool) or not isinstance(sequence, int):
            raise RuntimeError("fixed-rate sample sequence is invalid")
        if sequence != self._fixed_expected_sequence:
            raise RuntimeError("fixed-rate sample sequence is not contiguous")
        scheduled_remote = float(document["scheduled_monotonic"])
        captured_remote = float(document["captured_monotonic"])
        receipt = float(receipt_monotonic)
        if not all(math.isfinite(value) for value in (
            scheduled_remote, captured_remote, receipt,
        )):
            raise RuntimeError("fixed-rate sample time is not finite")
        if self._fixed_remote_origin is None:
            self._fixed_remote_origin = scheduled_remote
            self._fixed_local_origin = receipt
        expected_remote = (
            self._fixed_remote_origin
            + sequence * self.accumulator.sample_interval_seconds
        )
        if not math.isclose(
            scheduled_remote, expected_remote, rel_tol=0.0, abs_tol=1e-6,
        ):
            raise RuntimeError("fixed-rate remote deadline drifted")
        scheduled_local = (
            self._fixed_local_origin
            + sequence * self.accumulator.sample_interval_seconds
        )
        capture_lateness_ms = (
            captured_remote - scheduled_remote
        ) * 1000.0
        maximum = self.accumulator.maximum_pairing_skew_ms
        if capture_lateness_ms < 0 or capture_lateness_ms > maximum:
            raise RuntimeError(
                "capture lateness exceeds 500 milliseconds"
            )
        receipt_drift_ms = (receipt - scheduled_local) * 1000.0
        if abs(receipt_drift_ms) > maximum:
            raise RuntimeError(
                "receipt drift exceeds 500 milliseconds"
            )

        gpus = document["gpus"]
        expected_gpu_keys = {str(value) for value in self.gpu_ids}
        if not isinstance(gpus, dict) or set(gpus) != expected_gpu_keys:
            raise RuntimeError("fixed-rate GPU pair identity is incomplete")
        normalized = {}
        uuids = {}
        for gpu_id in self.gpu_ids:
            values = gpus[str(gpu_id)]
            if not isinstance(values, dict) or set(values) != {
                "uuid", "sm_percent", "framebuffer_mb", "captured_monotonic",
            }:
                raise RuntimeError("fixed-rate GPU sample fields are incomplete")
            uuid = str(values["uuid"])
            sm_percent = int(values["sm_percent"])
            framebuffer_mb = int(values["framebuffer_mb"])
            gpu_captured_remote = float(values["captured_monotonic"])
            if (
                not uuid or not 0 <= sm_percent <= 100
                or framebuffer_mb < 0
                or not math.isfinite(gpu_captured_remote)
                or gpu_captured_remote < scheduled_remote
                or gpu_captured_remote > captured_remote
            ):
                raise RuntimeError("fixed-rate GPU sample is invalid")
            uuids[str(gpu_id)] = uuid
            normalized[gpu_id] = {
                "sm_percent": sm_percent,
                "framebuffer_mb": framebuffer_mb,
                "observed_monotonic": (
                    scheduled_local
                    + gpu_captured_remote - scheduled_remote
                ),
            }
        if self._fixed_gpu_uuids is None:
            if len(set(uuids.values())) != len(uuids):
                raise RuntimeError("fixed-rate GPU UUIDs are not distinct")
            self._fixed_gpu_uuids = dict(uuids)
        elif uuids != self._fixed_gpu_uuids:
            raise RuntimeError("fixed-rate GPU UUID identity changed")
        if not math.isclose(
            captured_remote,
            max(float(gpus[key]["captured_monotonic"]) for key in gpus),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise RuntimeError("fixed-rate pair capture time is inconsistent")

        captured_local = scheduled_local + capture_lateness_ms / 1000.0
        metadata = {
            "schema": "p100_fixed_rate_timing.v1",
            "sequence": sequence,
            "scheduled_monotonic": scheduled_local,
            "captured_monotonic": captured_local,
            "receipt_monotonic": receipt,
            "capture_lateness_ms": capture_lateness_ms,
            "receipt_drift_ms": receipt_drift_ms,
            "remote_scheduled_monotonic": scheduled_remote,
            "remote_captured_monotonic": captured_remote,
            "gpu_uuids": dict(uuids),
        }
        event = None
        for index, gpu_id in enumerate(self.gpu_ids):
            values = normalized[gpu_id]
            is_last = index == len(self.gpu_ids) - 1
            line = (
                f"{gpu_id} {values['sm_percent']} 0 0 0 - - "
                f"{values['framebuffer_mb']} 0"
            )
            emitted = self.accumulator.add_line(
                line,
                observed_monotonic=values["observed_monotonic"],
                pair_metadata=metadata if is_last else None,
                measurement_origin_monotonic=(
                    scheduled_local if sequence == 0 and is_last else None
                ),
            )
            if emitted is not None:
                event = emitted
        self._fixed_expected_sequence += 1
        return event

    def _record_event(self, event):
        if event is None:
            return
        if (
            self._measurement_complete_sink is not None
            and not self._measurement_complete_sink_called
            and event.get("event") == "gpu_window"
            and (event.get("cumulative") or {}).get(
                "measurement_complete"
            ) is True
        ):
            self._measurement_complete_sink_called = True
            try:
                boundary = self._measurement_complete_sink(dict(event))
                if boundary is not None:
                    if not isinstance(boundary, dict):
                        raise RuntimeError(
                            "measurement completion sink must return a mapping"
                        )
                    overlap = set(event).intersection(boundary)
                    if overlap:
                        raise RuntimeError(
                            "measurement completion sink overlaps monitor fields: "
                            + ",".join(sorted(overlap))
                        )
                    event.update(boundary)
            except BaseException as exc:
                with self._lock:
                    self._consumer_error = "%s: %s" % (
                        type(exc).__name__, exc,
                    )
        event["observed_at"] = time.time()
        with self._lock:
            self._events.append(event)

    def _consume_fixed_receiver_record(self, record):
        if not isinstance(record, dict):
            raise RuntimeError("fixed-rate receiver record is not a mapping")
        schema = "p100_fixed_rate_receiver.v1"
        if record.get("schema") != schema:
            raise RuntimeError("fixed-rate receiver schema is unsupported")
        if self._fixed_receiver_terminal_seen:
            raise RuntimeError("fixed-rate receiver record followed its terminal")
        event = record.get("event")
        if event == "sample":
            if self._fixed_expected_sequence >= self._fixed_required_samples:
                raise RuntimeError("fixed-rate receiver emitted an extra sample")
            if set(record) != {
                "schema", "event", "line", "receipt_monotonic",
            }:
                raise RuntimeError("fixed-rate receiver sample is incomplete")
            line = record["line"]
            if not isinstance(line, str) or not line.strip():
                raise RuntimeError("fixed-rate receiver sample line is invalid")
            receipt = record["receipt_monotonic"]
            if isinstance(receipt, bool) or not isinstance(receipt, (int, float)):
                raise RuntimeError("fixed-rate receiver receipt time is invalid")
            self._record_event(self._consume_fixed_event(
                json.loads(line), receipt_monotonic=float(receipt),
            ))
            return
        if event == "exit":
            required = {"schema", "event", "return_code", "stderr"}
            optional = {"exit_reason", "terminal_monotonic"}
            if (
                not set(record).issubset(required | optional)
                or not required.issubset(record)
            ):
                raise RuntimeError("fixed-rate receiver exit is incomplete")
            return_code = record["return_code"]
            if isinstance(return_code, bool) or not isinstance(return_code, int):
                raise RuntimeError("fixed-rate receiver exit code is invalid")
            if not isinstance(record["stderr"], str):
                raise RuntimeError("fixed-rate receiver stderr is invalid")
            exit_reason = record.get("exit_reason", "legacy")
            if exit_reason not in {"stop_requested", "stdout_eof", "legacy"}:
                raise RuntimeError("fixed-rate receiver exit reason is invalid")
            terminal_monotonic = record.get("terminal_monotonic")
            if terminal_monotonic is not None:
                if (
                    isinstance(terminal_monotonic, bool)
                    or not isinstance(terminal_monotonic, (int, float))
                    or not math.isfinite(float(terminal_monotonic))
                ):
                    raise RuntimeError(
                        "fixed-rate receiver terminal time is invalid"
                    )
            self._fixed_receiver_return_code = int(return_code)
            self._fixed_receiver_stderr = " ".join(
                record["stderr"].split()
            )[-2000:]
            self._fixed_receiver_exit_reason = exit_reason
            self._fixed_receiver_terminal_monotonic = (
                None if terminal_monotonic is None else float(terminal_monotonic)
            )
            self._fixed_receiver_terminal_seen = True
            if self._fixed_expected_sequence != self._fixed_required_samples:
                raise RuntimeError(
                    "fixed-rate receiver exited before the exact sample count: "
                    f"received={self._fixed_expected_sequence} "
                    f"required={self._fixed_required_samples} "
                    f"exit_reason={exit_reason} "
                    f"return_code={return_code} "
                    f"stderr={self._fixed_receiver_stderr}"
                )
            return
        if event == "failure":
            if set(record) != {
                "schema", "event", "error", "return_code", "stderr",
            }:
                raise RuntimeError("fixed-rate receiver failure is incomplete")
            return_code = record["return_code"]
            if (
                return_code is not None
                and (isinstance(return_code, bool) or not isinstance(return_code, int))
            ):
                raise RuntimeError("fixed-rate receiver failure code is invalid")
            if not isinstance(record["error"], str) or not isinstance(
                record["stderr"], str,
            ):
                raise RuntimeError("fixed-rate receiver failure detail is invalid")
            code = "unknown" if return_code is None else str(int(return_code))
            detail = " ".join(
                (record["stderr"] or record["error"]).split()
            )[-2000:]
            self._fixed_receiver_terminal_seen = True
            raise RuntimeError(
                f"fixed-rate receiver failed with code {code}: {detail}"
            )
        raise RuntimeError("fixed-rate receiver event is unsupported")

    def _fixed_receiver_snapshot(self):
        return {
            "required_samples": self._fixed_required_samples,
            "received_samples": self._fixed_expected_sequence,
            "return_code": self._fixed_receiver_return_code,
            "stderr": self._fixed_receiver_stderr,
            "exit_reason": self._fixed_receiver_exit_reason,
            "terminal_monotonic": self._fixed_receiver_terminal_monotonic,
            "terminal_seen": self._fixed_receiver_terminal_seen,
        }

    def _drain_fixed_receiver_records(self):
        if not self.fixed_rate or self._process is None:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        try:
            records = self._process.drain()
            for record in records:
                self._consume_fixed_receiver_record(record)
        except BaseException as exc:
            with self._lock:
                if self._reader_error is None:
                    self._reader_error = "%s: %s" % (
                        type(exc).__name__, exc,
                    )

    def _read_fixed_receiver(self):
        try:
            while not self._fixed_receiver_terminal_seen:
                process = self._process
                if process is None:
                    return
                reader = getattr(process, "read_records", None)
                if callable(reader):
                    records = reader(timeout=0.1)
                else:
                    records = process.drain()
                    if not records:
                        time.sleep(0.05)
                for record in records:
                    self._consume_fixed_receiver_record(record)
                if not records and process.poll() is not None:
                    for record in process.drain():
                        self._consume_fixed_receiver_record(record)
                    if not self._fixed_receiver_terminal_seen:
                        return
        except BaseException as exc:
            with self._lock:
                if self._reader_error is None:
                    self._reader_error = "%s: %s" % (
                        type(exc).__name__, exc,
                    )

    def _read_stdout(self):
        try:
            for line in self._process.stdout:
                self._record_event(self.accumulator.add_line(
                    line, observed_monotonic=time.monotonic(),
                ))
        except Exception as exc:
            with self._lock:
                self._reader_error = "%s: %s" % (type(exc).__name__, exc)

    def drain_events(self):
        self._drain_fixed_receiver_records()
        with self._lock:
            events = list(self._events)
            self._events.clear()
        enriched = []
        for event in events:
            try:
                if (
                    self._event_enricher is not None
                    and event.get("event") in {
                        "gpu_measurement_started", "gpu_window",
                    }
                ):
                    enrichment = self._event_enricher(dict(event))
                    if not isinstance(enrichment, dict):
                        raise RuntimeError(
                            "GPU event enricher must return a mapping"
                        )
                    overlap = set(event).intersection(enrichment)
                    if overlap:
                        raise RuntimeError(
                            "GPU event enrichment overlaps monitor fields: "
                            + ",".join(sorted(overlap))
                        )
                    event.update(enrichment)
                enriched.append(event)
            except BaseException as exc:
                with self._lock:
                    self._consumer_error = (
                        "%s: %s" % (type(exc).__name__, exc)
                    )
                raise
        return enriched

    def snapshot(self):
        self._drain_fixed_receiver_records()
        observed = time.monotonic()
        snapshot = self.accumulator.check_deadline(
            observed_monotonic=observed,
        )
        if (
            self.accumulator.measurement_samples is not None
            and self._started_monotonic is not None
            and snapshot.get("measurement_start_monotonic") is None
            and observed - self._started_monotonic
                > self.measurement_start_timeout_seconds
        ):
            snapshot = self.accumulator.mark_start_timeout()
        with self._lock:
            reader_error = self._reader_error
            consumer_error = self._consumer_error
        process_error = self._process_failure(snapshot)
        if process_error is not None:
            snapshot = {**snapshot, "monitor_failed": True}
            reader_error = reader_error or process_error
        return {
            **snapshot,
            "reader_error": reader_error,
            "consumer_error": consumer_error,
            "fixed_receiver": self._fixed_receiver_snapshot(),
        }

    def _process_failure(self, snapshot):
        process = self._process
        if process is None or self._stopping:
            return None
        if (
            self.fixed_rate
            and not self._fixed_receiver_terminal_seen
            and self._thread is not None
            and self._thread.is_alive()
        ):
            return None
        if self.fixed_rate and self._fixed_receiver_return_code is not None:
            if not self._fixed_receiver_terminal_seen:
                return "GPU activity receiver exit record is not terminal"
            if self._fixed_receiver_return_code != 0:
                detail = (
                    f": {self._fixed_receiver_stderr}"
                    if self._fixed_receiver_stderr else ""
                )
                return (
                    "GPU activity monitor SSH exited with code "
                    f"{self._fixed_receiver_return_code}{detail}"
                )
            if snapshot.get("measurement_complete") is not True:
                return "GPU activity monitor exited before measurement completion"
        return_code = process.poll()
        if return_code is None:
            return None
        if int(return_code) != 0:
            label = "receiver" if self.fixed_rate else "monitor"
            return f"GPU activity {label} exited with code {int(return_code)}"
        if self.fixed_rate and self._fixed_receiver_return_code is None:
            return "GPU activity receiver exited without an SSH exit record"
        if snapshot.get("measurement_complete") is not True:
            return "GPU activity monitor exited before measurement completion"
        return None

    def unexpected_exit(self):
        snapshot = self.snapshot()
        return bool(snapshot.get("reader_error")) or bool(
            snapshot.get("consumer_error")
        ) or bool(
            snapshot.get("monitor_failed")
        )

    def stop(self, timeout=10):
        process = self._process
        if process is None:
            return self.snapshot()
        self._drain_fixed_receiver_records()
        completed = self.accumulator.snapshot().get(
            "measurement_complete"
        ) is True
        process_error = None
        self._stopping = True
        if process.poll() is None:
            if self.fixed_rate:
                if not completed:
                    process.request_stop()
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    process.request_stop()
                    try:
                        process.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        process_error = (
                            "GPU activity receiver did not stop cooperatively"
                        )
                        process.terminate()
                        try:
                            process.wait(timeout=timeout)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=timeout)
            else:
                process.terminate()
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=timeout)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                raise RuntimeError(
                    "GPU activity monitor reader thread did not stop"
                )
        self._drain_fixed_receiver_records()
        completed = self.accumulator.snapshot().get(
            "measurement_complete"
        ) is True
        if self.fixed_rate and process_error is None:
            receiver_code = process.poll()
            if receiver_code is None or int(receiver_code) != 0:
                process_error = (
                    "GPU activity receiver exited with code "
                    + (
                        "unknown" if receiver_code is None
                        else str(int(receiver_code))
                    )
                )
            elif not self._fixed_receiver_terminal_seen:
                process_error = (
                    "GPU activity receiver exited without a terminal record"
                )
            elif self._fixed_receiver_return_code is None:
                process_error = (
                    "GPU activity receiver exited without an SSH exit record"
                )
            elif self._fixed_receiver_return_code != 0:
                ssh_code = self._fixed_receiver_return_code
                process_error = (
                    "GPU activity monitor SSH exited with code "
                    + ("unknown" if ssh_code is None else str(int(ssh_code)))
                )
        if self.fixed_rate:
            process.close()
        self._process = None
        snapshot = self.accumulator.mark_shutdown()
        with self._lock:
            reader_error = self._reader_error
            consumer_error = self._consumer_error
        if process_error is not None:
            snapshot = {**snapshot, "monitor_failed": True}
            reader_error = reader_error or process_error
        return {
            **snapshot,
            "reader_error": reader_error,
            "consumer_error": consumer_error,
            "fixed_receiver": self._fixed_receiver_snapshot(),
        }

    def restart(self, timeout=10):
        """Restart a dropped dmon SSH stream, keeping accumulated window data.

        Transient network drops must not tear down the pipeline: the runner
        calls this on an unexpected monitor exit and continues working when it
        succeeds. Returns None on success or an error string.
        """
        if self.fixed_rate:
            return "GPU activity receiver restart is not supported"
        process = self._process
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=timeout)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=timeout)
                except Exception:
                    return "GPU activity monitor process did not stop for restart"
            self._process = None
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                return "GPU activity monitor reader thread did not stop for restart"
        with self._lock:
            self._reader_error = None
            self._consumer_error = None
            self._stopping = False
        try:
            self.start()
        except Exception as exc:
            return "GPU activity monitor restart failed: %s" % exc
        return None


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssh")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--skip-samples", type=int, default=0)
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--gpus", default="")
    parser.add_argument("--window-samples", type=int, default=15)
    parser.add_argument("--stream-jsonl", action="store_true")
    parser.add_argument("--fixed-rate", action="store_true")
    parser.add_argument("--remote-fixed-rate", action="store_true")
    parser.add_argument("--interval-seconds", type=float, default=1.0)
    parser.add_argument("--maximum-lateness-ms", type=float, default=500.0)
    args = parser.parse_args(argv)
    if not 2 <= args.samples <= 3600:
        parser.error("--samples must be between 2 and 3600")
    if not 1 <= args.delay <= 60:
        parser.error("--delay must be between 1 and 60")
    if not args.gpus:
        discovery = subprocess.run(
            ["ssh", args.ssh, "nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=30,
        )
        ids = [line.strip() for line in discovery.stdout.splitlines() if line.strip().isdigit()]
        if not ids:
            parser.error("remote nvidia-smi reported no GPU indexes")
        args.gpus = ",".join(ids)
    if args.interval_seconds <= 0:
        parser.error("--interval-seconds must be positive")
    if not 0 <= args.maximum_lateness_ms <= 500.0:
        parser.error("--maximum-lateness-ms must be between 0 and 500")
    if args.remote_fixed_rate:
        if args.ssh or args.stream_jsonl or args.fixed_rate or args.skip_samples:
            parser.error("remote fixed-rate mode accepts only sampling options")
        return _run_remote_fixed_rate(args)
    if not args.ssh:
        parser.error("--ssh is required for client monitoring")
    if args.fixed_rate and not args.stream_jsonl:
        parser.error("--fixed-rate requires --stream-jsonl")
    if args.stream_jsonl:
        if args.skip_samples:
            parser.error("--skip-samples is unavailable with --stream-jsonl")
        monitor = DmonStreamMonitor(
            args.ssh,
            gpu_ids=tuple(int(value) for value in args.gpus.split(",")),
            window_samples=args.window_samples,
            delay=args.delay,
            measurement_samples=args.samples if args.fixed_rate else None,
            sample_interval_seconds=args.interval_seconds,
            fixed_rate=args.fixed_rate,
        )
        monitor.start()
        try:
            while monitor.snapshot()["accepted_samples"] < args.samples:
                if monitor.unexpected_exit():
                    raise RuntimeError("GPU activity monitor exited unexpectedly")
                for event in monitor.drain_events():
                    print(json.dumps(event, sort_keys=True), flush=True)
                time.sleep(0.1)
        finally:
            summary = monitor.stop()
        for event in monitor.drain_events():
            print(json.dumps(event, sort_keys=True), flush=True)
        print(json.dumps({"event": "gpu_summary", **summary}, sort_keys=True))
        return 0
    command = [
        "ssh", args.ssh, "nvidia-smi", "dmon", "-i", args.gpus,
        "-s", "um", "-d", str(args.delay), "-c", str(args.samples),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=args.samples * args.delay + 30,
        check=True,
    )
    print(json.dumps(summarize_dmon(result.stdout, args.skip_samples), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
