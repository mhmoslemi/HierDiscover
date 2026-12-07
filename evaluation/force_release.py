"""Explicitly abandon one run's workers without cancelling Slurm allocations."""

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time


NODE_CLEANUP = r'''
import os, signal, sys, time
from pathlib import Path
module, root, job = sys.argv[1:]
if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
    pidfd_open = os.pidfd_open
    pidfd_send_signal = signal.pidfd_send_signal
else:
    # Some cluster Python builds omit wrappers for syscalls their kernels support.
    import ctypes, platform
    if platform.system() != 'Linux' or platform.machine() not in {'x86_64', 'aarch64'}:
        sys.exit('Cleanup requires Linux pidfd support on x86_64 or aarch64')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def pidfd_call(number, *args):
        result = libc.syscall(ctypes.c_long(number), *args)
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    def pidfd_open(pid):
        return pidfd_call(434, ctypes.c_int(pid), ctypes.c_uint(0))

    def pidfd_send_signal(fd, sig):
        return pidfd_call(424, ctypes.c_int(fd), ctypes.c_int(sig), ctypes.c_void_p(), ctypes.c_uint(0))

def identity(pid):
    try:
        path = Path('/proc') / str(pid)
        if path.stat().st_uid != os.getuid():
            return None
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (FileNotFoundError, ProcessLookupError):
        return None

def matches(path):
    try:
        args = (path / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        return (len(args) == 6 and args[1:] ==
                [b'-m', module.encode(), b'worker', root.encode(), job.encode()]
                and path.stat().st_uid == os.getuid())
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False

roots = []
for path in Path('/proc').glob('[0-9]*'):
    pid = int(path.name)
    birth = identity(pid)
    if birth is not None and matches(path):
        roots.append((pid, birth))
stopped = {}
pending = list(roots)
try:
    while pending:
        pid, birth = pending.pop()
        if birth is None or identity(pid) != birth or pid in stopped:
            continue
        try:
            fd = pidfd_open(pid)
        except ProcessLookupError:
            continue
        if identity(pid) != birth:
            os.close(fd)
            continue
        stopped[pid] = (birth, fd)
        try:
            pidfd_send_signal(fd, signal.SIGSTOP)
        except ProcessLookupError:
            continue
        # Freeze parents before finding children, including children of other threads.
        for path in Path(f'/proc/{pid}/task').glob('*/children'):
            try:
                children = map(int, path.read_text().split())
                pending.extend((child, identity(child)) for child in children)
            except (FileNotFoundError, ProcessLookupError):
                pass
finally:
    for birth, fd in reversed(list(stopped.values())):
        try:
            pidfd_send_signal(fd, signal.SIGKILL)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)
deadline = time.monotonic() + 5
while any(identity(pid) == birth for pid, (birth, _) in stopped.items()):
    if time.monotonic() >= deadline:
        sys.exit('Some matched processes have not exited after SIGKILL')
    time.sleep(0.1)
print(f'{job}: matched {len(roots)} workers; killed {len(stopped)} worker/child processes')
'''


def release(payload):
    root = Path(payload["root"]).resolve()
    identity = payload["identity"]
    backend = payload["backend"]
    if (backend not in {"nibi", "vulcan"} or not re.fullmatch(r"[0-9a-f]{32}", identity["run_id"])
            or root.name != identity["run_id"] or root.parent.name != "runs"):
        raise ValueError("Invalid worker identity")
    contract = root / "contract.json"
    if contract.exists() and json.loads(contract.read_text()) != identity["contract"]:
        raise ValueError("Saved remote contract changed")
    root.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=root)
    with os.fdopen(fd, "w") as handle:
        handle.write("{}")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, root / "stop.json")

    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    listing = subprocess.run(["squeue", "--me", "--noheader", "--format=%A|%T|%D|%N"],
                             capture_output=True, text=True, timeout=15, env=env, check=True)
    active = {}
    for line in listing.stdout.splitlines():
        job, state, nodes, node = map(str.strip, line.split("|"))
        if state == "RUNNING":
            active[job] = {"job": job, "nodes": int(nodes), "node": node}
    path = root / "allocations.json"
    # Scratch may have been cleaned already; Slurm still knows the allocated nodes.
    allocations = (json.loads(path.read_text()) if path.exists() else
                   [active[job] for job in identity["contract"]["jobs"] if job in active])
    children, details = [], []
    try:
        for row in allocations:
            job = row["job"]
            if job not in identity["contract"]["jobs"] or not str(job).isdigit():
                raise ValueError("Unexpected allocation in saved worker pool")
            if job not in active:
                details.append(f"{job}: allocation already gone")
                continue
            nodes = int(row.get("nodes", 1))
            command = ["srun", f"--jobid={job}", "--overlap", "--exact", "--immediate=15",
                       f"--nodes={nodes}", f"--ntasks={nodes}", "--ntasks-per-node=1",
                       f"--nodelist={row['node']}", "--cpus-per-task=1", "--mem=128M",
                       "--cpu-bind=none", "--input=none", sys.executable, "-c", NODE_CLEANUP,
                       f"evaluation.{backend}_worker", str(root), job]
            children.append((job, subprocess.Popen(command, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)))
        deadline = time.monotonic() + 40
        errors = []
        for job, child in children:
            try:
                stdout, stderr = child.communicate(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                errors.append(f"{job}: cleanup step exceeded 40 seconds")
                continue
            if child.returncode:
                errors.append(f"{job}: cleanup failed: {stderr[-1500:]}")
            else:
                details.append(stdout.strip())
        if errors:
            raise RuntimeError("; ".join(errors))
    finally:
        for _, child in children:
            if child.poll() is None:
                child.kill()
            try:
                child.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                child.stdout.close()
                child.stderr.close()
    return {"details": details}


def force_release_workers(transport, identity, backend):
    source = Path(__file__).read_text()
    command = shlex.join([transport.python, "-c", source])
    return transport._call(command, {"root": str(Path(transport.root).with_name(identity["run_id"])),
                                    "identity": identity, "backend": backend})


if __name__ == "__main__":
    try:
        result = release(json.load(sys.stdin))
    except Exception as error:
        result = {"error": f"{type(error).__name__}: {error}"}
    print(json.dumps(result), flush=True)
