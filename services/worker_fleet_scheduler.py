# PURPOSE: Share bounded Controller-side worker concurrency and queue-depth policy.
# WHEN: Remote GPU clients schedule work across the registered Worker fleet.
# MAINTAIN: Honor bounded route capacity and cap queued work at 128.
# DO NOT: Perform network calls, persist state, or inspect media.
from __future__ import annotations

from contextlib import contextmanager
import threading


_lock = threading.Lock()
_condition = threading.Condition(_lock)
_endpoint_slots: dict[str, threading.Semaphore] = {}
_endpoint_inflight: dict[str, int] = {}


def recommended_queue_depth(compatible_workers: int) -> int:
    return max(1, min(128, 2 * max(0, int(compatible_workers))))


def _route_capacity(route) -> int:
    value = route.get("request_capacity", 1)
    return value if type(value) is int and 1 <= value <= 3 else 1


@contextmanager
def endpoint_slot(endpoint: str):
    with _lock:
        slot = _endpoint_slots.setdefault(str(endpoint), threading.Semaphore(1))
    slot.acquire()
    try:
        yield
    finally:
        slot.release()


@contextmanager
def reserve_route(routes, excluded_endpoints=()):
    """Atomically choose an endpoint with one bounded in-flight slot available."""
    excluded = {str(endpoint) for endpoint in excluded_endpoints}
    candidates = [route for route in routes if str(route["endpoint"]) not in excluded]
    if not candidates:
        raise RuntimeError("no distinct worker endpoint remains")
    with _condition:
        while True:
            selectable = [
                (index, route)
                for index, route in enumerate(candidates)
                if _endpoint_inflight.get(str(route["endpoint"]), 0)
                < _route_capacity(route)
            ]
            if selectable:
                _index, route = min(
                    selectable,
                    key=lambda item: (
                        int(item[1].get("load", 0))
                        + _endpoint_inflight.get(str(item[1]["endpoint"]), 0),
                        int(item[1].get("priority", 100)),
                        item[0],
                    ),
                )
                endpoint = str(route["endpoint"])
                _endpoint_inflight[endpoint] = _endpoint_inflight.get(endpoint, 0) + 1
                break
            _condition.wait()
    try:
        yield route
    finally:
        with _condition:
            remaining = _endpoint_inflight[endpoint] - 1
            if remaining:
                _endpoint_inflight[endpoint] = remaining
            else:
                _endpoint_inflight.pop(endpoint, None)
            _condition.notify_all()
