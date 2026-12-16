"""Acquire one exclusive evaluation CPU for an AHC compiler or case process."""

from contextlib import contextmanager
import os
import time
import uuid

from evaluation.shared_client import rpc


@contextmanager
def evaluation_cpu():
    endpoint = os.environ["TTT_CPU_BROKER_SOCKET"]
    token = os.environ["TTT_SHARED_JOB_TOKEN"]
    identity = uuid.uuid4().hex
    previous = set(os.sched_getaffinity(0))
    acquired = False
    try:
        disconnected = None
        while True:
            try:
                response = rpc(endpoint, {"action": "cpu_lease", "token": token,
                                          "lease": identity, "pid": os.getpid()}, timeout=20)
                disconnected = None
            except (OSError, TimeoutError):
                disconnected = disconnected or time.monotonic()
                if time.monotonic() - disconnected > 30:
                    raise RuntimeError("Evaluation CPU broker unavailable") from None
                time.sleep(0.1)
                continue
            if response["cpu"] is not None:
                acquired = True
                assigned = {int(response["cpu"])}
                os.sched_setaffinity(0, assigned)
                if set(os.sched_getaffinity(0)) != assigned:
                    raise RuntimeError("Cannot enforce the assigned AHC evaluation CPU")
                break
        yield
    finally:
        try:
            if acquired:
                os.sched_setaffinity(0, previous)
        finally:
            # A failed case and an abandoned wait must release their ticket too.
            # If the broker died, its restart reaps the whole candidate before
            # granting any of the old CPU IDs to a new evaluation.
            deadline = time.monotonic() + 10
            while True:
                try:
                    rpc(endpoint, {"action": "cpu_release", "token": token, "lease": identity}, timeout=5)
                    break
                except (OSError, TimeoutError):
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.1)
