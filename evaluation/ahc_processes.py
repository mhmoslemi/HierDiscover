"""Reap only live processes carrying a service/job's inherited owner marker."""

import os
from pathlib import Path
import signal
import time


def owned_processes(variable, token, *, proc_root=Path("/proc")):
    marker = f"{variable}={token}".encode()
    owned = {}
    try:
        directories = list(proc_root.iterdir())
    except FileNotFoundError:
        return owned
    for directory in directories:
        if not directory.name.isdecimal():
            continue
        pid = int(directory.name)
        if pid == os.getpid():
            continue
        try:
            if marker not in (directory / "environ").read_bytes().split(b"\0"):
                continue
            stat = (directory / "stat").read_text()
            name, fields = stat.split("(", 1)[1].rsplit(")", 1)
            state = fields.split()[0]
            # Zombies have already stopped executing; only their parent can
            # reap them. They cannot hold an evaluation CPU or spawn children.
            if state not in {"Z", "X", "x"}:
                owned[pid] = f"{name}, state={state}"
        except (OSError, ValueError, IndexError):
            pass
    return owned


def stop_owned_processes(variable, token, process=None, *, timeout_s=10):
    # SIGKILL is asynchronous, particularly for workers in filesystem I/O.
    # Keep ownership until they exit instead of assuming three short sleeps
    # are enough on a busy Ray host. Rescan to catch late native descendants.
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = owned_processes(variable, token)
        if process is not None and process.poll() is None:
            remaining.setdefault(process.pid, "evaluation worker")
        if not remaining:
            return
        if time.monotonic() >= deadline:
            details = ", ".join(f"{pid} ({state})" for pid, state in sorted(remaining.items()))
            raise RuntimeError(
                f"Evaluation processes did not exit within {timeout_s:g}s; "
                f"CPU ownership retained: {details}")
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))
