"""Ordered, bounded preparation for batch jobs with a single writer/model owner."""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from itertools import islice


def worker_budget(name, default, maximum):
    try:
        workers = int(os.environ.get(name, default))
    except ValueError:
        workers = default
    return max(1, min(maximum, workers))


@contextmanager
def ordered_parallel(items, prepare, *, workers, stopped, window=None, name='gallery-prepare', discard=None):
    """Yield (item, Future) in input order, starting only a fixed number ahead.

    Workers own only the preparation. The consumer owns model inference and/or
    persistence and must handle future.result() exceptions on its own thread.
    Cancellation stops submissions, cancels pending reads and joins active work
    before exit. With one worker, prepare on the calling thread for diagnostics.
    """
    from concurrent.futures import Future

    limit = max(1, int(window if window is not None else workers * 2))
    active = deque()
    iterator = iter(items)
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name) if workers > 1 else None

    def results():
        if pool is None:
            for item in iterator:
                if stopped():
                    break
                future = Future()
                try:
                    future.set_result(prepare(item))
                except Exception as exc:
                    future.set_exception(exc)
                if not stopped():
                    yield item, future
                elif discard is not None and future.exception() is None:
                    discard(future.result())
            return
        for item in islice(iterator, limit):
            if stopped():
                return
            active.append((item, pool.submit(prepare, item)))
        while active and not stopped():
            item, future = active[0]
            while not future.done() and not stopped():
                wait([future], timeout=0.1)
            if stopped():
                break
            active.popleft()
            yield item, future
            if stopped():
                break
            try:
                incoming = next(iterator)
            except StopIteration:
                continue
            active.append((incoming, pool.submit(prepare, incoming)))

    try:
        yield results()
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
            if discard is not None:
                for _item, future in active:
                    if not future.cancelled() and future.exception() is None:
                        discard(future.result())
