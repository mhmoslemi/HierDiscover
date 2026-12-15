"""NVIDIA process monitoring for model-free TriMul evaluation.

NVML runs in the coordinator, never in the timed kernel. The evaluator starts
its own Linux session before importing CUDA, so its grandchildren are expected
on that one GPU. Even another subprocess of the same user is foreign.
"""

from contextlib import ExitStack, contextmanager
import os
import threading
import time

from runtime.gpu_lease import GPUNotIdle, _IDLE_VRAM_MIB, gpu_lease


POLL_SECONDS = 0.05
IDLE_CHECK_SECONDS = 0.5


class _Overlap(Exception):
    """Only an observed overlap permits retrying a launched evaluation."""


@contextmanager
def cancel_on_error(monitors):
    """Wake blocked workers before joining their thread pool on an error or interrupt."""
    try:
        yield
    except BaseException:
        for monitor in (monitors or {}).values():
            monitor.cancelled.set()
        raise


class DeviceMonitor:
    def __init__(self, nvml, gpu_id, cancelled, cleanup=None):
        self.nvml = nvml
        self.gpu_id = gpu_id
        self.cancelled = cancelled
        self.cleanup = cleanup
        self.terminated_processes = self.terminated_launchers = 0
        self.saw_evaluator = False
        self.handle = nvml.nvmlDeviceGetHandleByIndex(gpu_id)
        self.uuid = nvml.nvmlDeviceGetUUID(self.handle)
        if nvml.nvmlDeviceGetComputeMode(self.handle) != nvml.NVML_COMPUTEMODE_DEFAULT:
            raise GPUNotIdle(f"GPU {gpu_id} must be in default compute mode for monitored TriMul")
        self.busy_reason()  # Validate every query before generating any rollouts.

    def pids(self):
        n = self.nvml
        return {int(p.pid) for query in (n.nvmlDeviceGetComputeRunningProcesses,
                                        n.nvmlDeviceGetGraphicsRunningProcesses,
                                        n.nvmlDeviceGetMPSComputeRunningProcesses)
                for p in query(self.handle)}

    def busy_reason(self, pids=None):
        pids = self.pids() if pids is None else pids
        rates = self.nvml.nvmlDeviceGetUtilizationRates(self.handle)
        mem = self.nvml.nvmlDeviceGetMemoryInfo(self.handle, version=self.nvml.nvmlMemory_v2)
        # Do not mistake driver-reserved memory (735 MiB on B200) for a job.
        used = (mem.total - mem.free - mem.reserved) // (1024 * 1024)
        if pids or rates.gpu or rates.memory or used > _IDLE_VRAM_MIB:
            return (f"PIDs {sorted(pids)}, {used} MiB used, "
                    f"GPU {rates.gpu}%, memory activity {rates.memory}%")
        return ""

    def wait_for_idle(self):
        started = next_log = time.monotonic()
        while not self.cancelled.is_set():
            pids = self.pids()
            reason = self.busy_reason(pids)
            if self.cleanup is not None:
                terminated, launchers = self.cleanup.observe(self.gpu_id, pids, self.pids)
                self.terminated_processes += terminated
                self.terminated_launchers += launchers
            now = time.monotonic()
            if not reason:
                return now - started
            if now >= next_log:
                print(f"[gpu-guard] waiting for GPU {self.gpu_id} ({now - started:.0f}s): "
                      f"{reason}", flush=True)
                next_log = now + 60
            self.cancelled.wait(IDLE_CHECK_SECONDS)
        raise GPUNotIdle("TriMul evaluation cancelled while waiting for an idle GPU")

    def wait_for_result(self, connection, session_id, timeout_s):
        """Sample up to and including completion, before accepting any result."""
        deadline = time.monotonic() + timeout_s if timeout_s is not None else None
        verified = set()
        while True:
            remaining = deadline - time.monotonic() if deadline is not None else POLL_SECONDS
            ready = connection.poll(max(0, min(remaining, POLL_SECONDS)))
            if self.cancelled.is_set():
                raise GPUNotIdle("TriMul evaluation cancelled during monitoring")
            pids = self.pids()
            # Remember ownership only while this NVML entry remains present in
            # this attempt. A PID that disappears and reappears must be verified
            # again, and every live PID is still checked on every sample.
            verified.intersection_update(pids)
            for pid in pids:
                try:
                    owner = os.getsid(pid) if pid > 0 else None
                except ProcessLookupError:
                    # NVML can briefly retain our worker's PID after it exits,
                    # or it can exit between the NVML query and getsid().
                    if pid in verified:
                        continue
                    raise _Overlap(f"unverified PID {pid} exited before its session lookup") from None
                except PermissionError:
                    raise _Overlap(f"cannot verify GPU PID {pid}: session lookup denied") from None
                if owner != session_id:
                    raise _Overlap(f"foreign PID {pid} in session {owner}, "
                                   f"expected evaluator session {session_id}")
                verified.add(pid)
                self.saw_evaluator = True
            if ready or (deadline is not None and time.monotonic() >= deadline):
                return ready

    def evaluate(self, attempt):
        """Retry the very same invocation, without inspecting the timing value."""
        retries, waited = 0, 0.0
        initial_terminated = self.terminated_processes
        initial_launchers = self.terminated_launchers
        while True:
            waited += self.wait_for_idle()
            self.saw_evaluator = False
            try:
                result = attempt()
            except _Overlap as exc:
                retries += 1
                print(f"[gpu-guard] GPU {self.gpu_id}: {exc}, discarded attempt "
                      f"{retries}, retrying the same program after idle", flush=True)
                continue
            if result.get("ok") and not self.saw_evaluator:
                raise GPUNotIdle(f"GPU {self.gpu_id}: NVML never observed the benchmark "
                                 "session. Refusing an unverified timing.")
            result["gpu_guard"] = dict(mode="monitor", gpu_id=self.gpu_id, uuid=self.uuid,
                                       poll_s=POLL_SECONDS, retries=retries, idle_wait_s=waited)
            if self.cleanup is not None:
                result["gpu_guard"].update(
                    terminate_after_checks=self.cleanup.checks,
                    terminated_processes=self.terminated_processes - initial_terminated,
                    terminated_launchers=self.terminated_launchers - initial_launchers)
            return result


@contextmanager
def monitored_gpus(gpu_ids, *, reserve=False, lease_timeout_s=0,
                   terminate_after_checks=0, owned_roots=()):
    """One NVML lifetime and one cooperative lock per GPU for the whole phase."""
    try:
        import pynvml as nvml
    except ImportError as exc:
        raise RuntimeError("TriMul monitor requires nvidia-ml-py in the launcher environment") from exc
    ids = sorted(gpu_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("TriMul monitoring requires distinct physical GPU IDs")
    with ExitStack() as stack:
        if reserve:
            for gpu_id in ids:
                stack.enter_context(gpu_lease(gpu_id, lease_timeout_s, purpose="TriMul monitor"))
        nvml.nvmlInit()
        stack.callback(nvml.nvmlShutdown)
        cancelled = threading.Event()
        stack.callback(cancelled.set)
        cleanup = None
        if terminate_after_checks:
            from runtime.gpu_cleanup import InterferenceCleanup, check_cleanup_support
            if reserve:
                cleanup = InterferenceCleanup(ids, terminate_after_checks, owned_roots, cancelled)
            else:
                check_cleanup_support()
        monitors = {i: DeviceMonitor(nvml, i, cancelled, cleanup) for i in ids}
        print(f"[gpu-guard] NVML monitoring on physical GPUs {ids}, "
              f"polling every {POLL_SECONDS * 1000:g} ms. Hardware exclusivity is unavailable "
              "in monitor mode. Overlapping attempts will be discarded and retried.", flush=True)
        if cleanup is not None:
            print(f"[gpu-guard] owned interfering processes will be terminated after "
                  f"{terminate_after_checks} consecutive {IDLE_CHECK_SECONDS:g}s idle checks; "
                  f"ownership roots {list(owned_roots)}", flush=True)
        yield monitors
