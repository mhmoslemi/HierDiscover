"""Reap only descendants marked as belonging to an AHC service/job."""

import os
from pathlib import Path
import signal
import time


def stop_owned_processes(variable, token):
    marker = f"{variable}={token}".encode()
    for _ in range(3):
        found = False
        for path in Path("/proc").glob("[0-9]*/environ"):
            pid = int(path.parent.name)
            if pid == os.getpid():
                continue
            try:
                if marker in path.read_bytes().split(b"\0"):
                    os.kill(pid, signal.SIGKILL)
                    found = True
            except (OSError, ProcessLookupError):
                pass
        if not found:
            return
        time.sleep(0.05)
