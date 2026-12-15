"""Terminate persistent GPU interference from the configured owner's jobs.

Only the model-free evaluation coordinator creates this object. Linux pidfds
are preferred, including through libc when Python omits their wrappers. A
psutil fallback rechecks process identity before each ordinary signal.
Shared UIDs require a project directory as additional ownership evidence.
"""

from contextlib import ExitStack
import ctypes
import errno
import os
from pathlib import Path
import signal
import sys
import threading

import psutil

from runtime.gpu_lease import GPUNotIdle


GUARD_CONFIG_KEYS = ("trimul_gpu_guard", "trimul_gpu_guard_terminate_after_checks",
                     "trimul_gpu_guard_owned_roots")
TERMINATE_GRACE_SECONDS = 3.0
_SHELLS = {"sh", "bash", "dash", "zsh", "fish", "ksh", "csh", "tcsh"}
_SERVICES = {"init", "systemd", "sshd", "sshd-session", "screen", "tmux",
             "tmux: server", "login", "sudo", "su", "tini", "docker", "containerd"}


def cleanup_settings(cfg):
    checks = cfg.get("trimul_gpu_guard_terminate_after_checks", 0)
    roots = cfg.get("trimul_gpu_guard_owned_roots", [])
    if isinstance(checks, bool) or not isinstance(checks, int) or checks < 0:
        raise ValueError("trimul_gpu_guard_terminate_after_checks must be a nonnegative integer")
    if (not isinstance(roots, list) or any(
            not isinstance(root, str) or not Path(root).is_absolute()
            or Path(root).resolve() == Path("/") for root in roots)):
        raise ValueError("trimul_gpu_guard_owned_roots must contain absolute project directories")
    if checks and not roots:
        raise ValueError("trimul_gpu_guard_owned_roots is required when automatic termination is enabled")
    return checks, roots


class _ProcessSignals:
    def __init__(self, name, open_pidfd=None, send_pidfd=None):
        self.name = name
        self.open_pidfd = open_pidfd
        self.send_pidfd = send_pidfd

    def open(self, process):
        return self.open_pidfd(process.pid) if self.open_pidfd is not None else None

    def send(self, process, descriptor, signum):
        if self.send_pidfd is not None:
            self.send_pidfd(descriptor, signum)
            return
        # Preserve the original psutil.Process object and its creation time
        # across TERM and KILL. Reconstructing it here would trust a reused PID.
        if not process.is_running():
            raise psutil.NoSuchProcess(process.pid)
        process.send_signal(signum)


def _libc_pidfd_functions():
    if sys.platform != "linux":
        return None
    try:
        library = ctypes.CDLL(None, use_errno=True)
        open_pidfd = library.pidfd_open
        send_pidfd = library.pidfd_send_signal
    except (AttributeError, OSError):
        return None
    open_pidfd.argtypes = (ctypes.c_int, ctypes.c_uint)
    open_pidfd.restype = ctypes.c_int
    send_pidfd.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint)
    send_pidfd.restype = ctypes.c_int

    def checked(result):
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    def open_handle(pid):
        return checked(open_pidfd(pid, 0))

    def send_signal(descriptor, signum):
        checked(send_pidfd(descriptor, signum, None, 0))

    return open_handle, send_signal


def check_cleanup_support():
    """Select usable process signals without requiring optional Python APIs."""
    native_open = getattr(os, "pidfd_open", None)
    native_send = getattr(signal, "pidfd_send_signal", None)

    def candidates():
        if callable(native_open) and callable(native_send):
            yield _ProcessSignals("python-pidfd", native_open, native_send)
        # Resolve libc lazily, after trying the Python interface.
        functions = _libc_pidfd_functions()
        if functions:
            yield _ProcessSignals("libc-pidfd", *functions)

    for backend in candidates():
        try:
            descriptor = backend.open_pidfd(os.getpid())
            try:
                # Signal 0 checks the interface and permissions without
                # delivering a signal or altering any process.
                backend.send_pidfd(descriptor, 0)
            finally:
                os.close(descriptor)
            return backend
        except NotImplementedError:
            continue
        except OSError as exc:
            if exc.errno not in {errno.ENOSYS, errno.ENOTSUP, errno.EINVAL,
                                 errno.EPERM, errno.EACCES}:
                raise
    return _ProcessSignals("psutil-identity")


def _identity(process):
    return process.pid, process.create_time()


def _boundary(process):
    name = process.name().lower().lstrip("-")
    if process.pid <= 1 or name in _SERVICES:
        return True
    if name in _SHELLS:
        args = process.cmdline()[1:]
        # A shell executing a script or -c loop can be a job launcher. Login
        # and interactive shells remain outside the cleanup boundary.
        if any(arg == "--interactive" or (arg.startswith("-") and "i" in arg[1:])
               for arg in args if arg.startswith("-")):
            return True
        return not any(not arg.startswith("-") for arg in args)
    return False


class InterferenceCleanup:
    def __init__(self, gpu_ids, checks, owned_roots, cancelled):
        self.signals = check_cleanup_support()
        print(f"[gpu-guard] process cleanup signalling uses {self.signals.name}", flush=True)
        self.gpu_ids = frozenset(gpu_ids)
        self.checks = checks
        self.roots = tuple(Path(root).resolve() for root in owned_roots)
        self.cancelled = cancelled
        self.uid = os.getuid()
        self.euid = os.geteuid()
        self.coordinator = psutil.Process()
        self.coordinator_identity = _identity(self.coordinator)
        self.ancestors = {_identity(p) for p in self.coordinator.parents()}
        self.ancestors.add(self.coordinator_identity)
        self.observations = {}
        self.previous_launchers = set()
        self.lock = threading.Lock()

    def _same_user(self, process):
        uids = process.uids()
        return uids.real == self.uid and uids.effective == self.euid

    def _project_process(self, process):
        # Do not inspect environment variables or include command lines in logs.
        paths = [Path(process.cwd())]
        # A shared Python environment alone does not identify the job owner.
        paths.extend(Path(arg) for arg in process.cmdline()[1:] if os.path.isabs(arg))
        return any(path.resolve().is_relative_to(root) for path in paths for root in self.roots)

    def _owned_chain(self, process):
        """Return the job's lineage, stopping before shared shells and services."""
        parents = process.parents()
        if (_identity(process) in self.ancestors
                or any(_identity(p) == self.coordinator_identity for p in parents)):
            raise GPUNotIdle(f"GPU cleanup refuses to terminate protected TriMul PID {process.pid}")
        chain = []
        for member in [process, *parents]:
            if (_identity(member) in self.ancestors or _boundary(member)
                    or not self._same_user(member)):
                break
            chain.append(member)
        owned = [index for index, member in enumerate(chain) if self._project_process(member)]
        if not owned:
            raise GPUNotIdle(
                f"GPU PID {process.pid} cannot be attributed to trimul_gpu_guard_owned_roots; "
                "evaluation remains pending and no unverified process was signalled")
        # Do not promote a shared supervisor above the last attributable
        # launcher just because one of its descendants belongs to this user.
        return chain[:owned[-1] + 1]

    def _terminate(self, gpu_id, process, chain):
        # A parent becomes a target only after a previously terminated GPU
        # child is replaced under that same still-living parent identity.
        launchers = [parent for parent in chain[1:]
                     if _identity(parent) in self.previous_launchers]
        launcher = launchers[-1] if launchers else None
        targets = ([launcher] if launcher is not None else []) + [process]
        with ExitStack() as stack:
            handles = []
            for target in targets:
                try:
                    descriptor = self.signals.open(target)
                    if descriptor is not None:
                        stack.callback(os.close, descriptor)
                    if not target.is_running() or target.status() == psutil.STATUS_ZOMBIE:
                        continue
                    # Recheck ownership and lineage after selecting the target
                    # and immediately before any signals are sent.
                    live_chain = self._owned_chain(process)
                    if _identity(target) not in {_identity(p) for p in live_chain}:
                        continue
                    handles.append((target, descriptor))
                except (ProcessLookupError, psutil.NoSuchProcess):
                    continue
            if self.cancelled.is_set():
                raise GPUNotIdle("TriMul evaluation cancelled before GPU cleanup")
            signalled = []
            for target, descriptor in handles:
                try:
                    kind = "respawning launcher" if target is launcher else "GPU process"
                    print(f"[gpu-guard] GPU {gpu_id}: SIGTERM {kind} PID {target.pid} "
                          f"({target.name()}) after {self.checks} occupied checks", flush=True)
                    self.signals.send(target, descriptor, signal.SIGTERM)
                    signalled.append(target)
                except (ProcessLookupError, psutil.NoSuchProcess):
                    pass
            _, alive = psutil.wait_procs(signalled, timeout=TERMINATE_GRACE_SECONDS)
            for target, descriptor in handles:
                if target not in alive:
                    continue
                try:
                    print(f"[gpu-guard] GPU {gpu_id}: SIGKILL PID {target.pid} "
                          "did not exit after SIGTERM", flush=True)
                    self.signals.send(target, descriptor, signal.SIGKILL)
                except (ProcessLookupError, psutil.NoSuchProcess):
                    pass
            _, alive = psutil.wait_procs(alive, timeout=TERMINATE_GRACE_SECONDS)
            if alive:
                raise GPUNotIdle(f"GPU {gpu_id}: processes {[p.pid for p in alive]} "
                                 "survived termination; evaluation remains pending")
        if process in signalled:
            self.previous_launchers.update(_identity(parent) for parent in chain[1:])
        return len(signalled), int(launcher is not None and launcher in signalled)

    def observe(self, gpu_id, pids, current_pids):
        """Count consecutive idle checks for each process identity on one GPU."""
        if gpu_id not in self.gpu_ids:
            raise ValueError(f"GPU {gpu_id} is outside this evaluation's cleanup allocation")
        with self.lock:
            if self.cancelled.is_set():
                raise GPUNotIdle("TriMul evaluation cancelled before GPU cleanup")
            previous = self.observations.get(gpu_id, {})
            observed = {}
            ready = []
            for pid in sorted(pids):
                try:
                    process = psutil.Process(pid)
                    identity = _identity(process)
                except psutil.NoSuchProcess:
                    continue
                except psutil.AccessDenied as exc:
                    raise GPUNotIdle(f"Cannot inspect GPU {gpu_id} PID {pid} for cleanup") from exc
                count = previous.get(identity, 0) + 1
                observed[identity] = count
                if count >= self.checks:
                    ready.append(process)
            self.observations[gpu_id] = observed
            terminated = launchers = 0
            for process in ready:
                try:
                    if process.pid not in current_pids() or not process.is_running():
                        continue
                    chain = self._owned_chain(process)
                    count, parents = self._terminate(gpu_id, process, chain)
                    terminated += count
                    launchers += parents
                except (ProcessLookupError, psutil.NoSuchProcess):
                    continue
                except (PermissionError, psutil.AccessDenied) as exc:
                    raise GPUNotIdle(
                        f"GPU {gpu_id}: insufficient permission to terminate PID {process.pid}; "
                        "evaluation remains pending") from exc
            return terminated, launchers
