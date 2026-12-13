"""Cooperative cancellation at a task's safe boundary."""

CANCELLED_EXIT_CODE = 130


class TaskCancelled(Exception):
    """The operation observed its own stop request before completing."""


def check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise TaskCancelled("task cancelled at a safe boundary")
