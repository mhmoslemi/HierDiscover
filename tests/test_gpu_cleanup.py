"""Exercise cleanup without signalling any real process or requiring a GPU."""

import os
import signal
import threading
from types import SimpleNamespace

import psutil
import pytest

from runtime import gpu_cleanup
from runtime.gpu_lease import GPUNotIdle


@pytest.fixture
def processes(monkeypatch):
    table, descriptors, signals, closed = {}, {}, [], []
    gpu_pids = {6: [], 7: []}

    class Process:
        def __init__(self, pid, *, parent=1, uid=0, cwd="/owner/job", name="python",
                     command=None, born=1.0, ignore_term=False, ignore_kill=False):
            self.pid, self.parent, self.uid, self.directory = pid, parent, uid, cwd
            self.command = command if command is not None else [name, "work.py"]
            self.label, self.born = name, born
            self.ignore_term, self.ignore_kill = ignore_term, ignore_kill
            self.alive = True
            table[pid] = self

        def create_time(self):
            return self.born

        def parents(self):
            result, pid = [], self.parent
            while pid in table:
                parent = table[pid]
                result.append(parent)
                pid = parent.parent
            return result

        def uids(self):
            return SimpleNamespace(real=self.uid, effective=self.uid)

        def cwd(self):
            return self.directory

        def cmdline(self):
            return self.command

        def name(self):
            return self.label

        def is_running(self):
            return self.alive and table.get(self.pid) is self

        def status(self):
            return "running"

    Process(1, parent=0, cwd="/", name="init")
    Process(8, cwd="/owner/job", name="bash", command=["bash"])
    Process(9, parent=8, name="python", command=["python", "run_supervisor.py"])
    Process(10, parent=9)

    def get_process(pid=None):
        pid = 10 if pid is None else pid
        if pid not in table or not table[pid].is_running():
            raise psutil.NoSuchProcess(pid)
        return table[pid]

    def open_pidfd(pid):
        descriptor = len(descriptors) + 100
        descriptors[descriptor] = get_process(pid)
        return descriptor

    def send(descriptor, sig):
        process = descriptors[descriptor]
        if not process.is_running():
            raise ProcessLookupError
        signals.append((process.pid, sig))
        if ((sig == signal.SIGTERM and not process.ignore_term)
                or (sig == signal.SIGKILL and not process.ignore_kill)):
            process.alive = False
            for pids in gpu_pids.values():
                if process.pid in pids:
                    pids.remove(process.pid)

    def wait_procs(procs, timeout):
        assert timeout == 3
        return ([p for p in procs if not p.is_running()], [p for p in procs if p.is_running()])

    monkeypatch.setattr(gpu_cleanup, "os", SimpleNamespace(
        pidfd_open=open_pidfd, close=closed.append, path=os.path,
        getpid=lambda: 10, getuid=lambda: 0, geteuid=lambda: 0))
    monkeypatch.setattr(gpu_cleanup, "signal", SimpleNamespace(
        pidfd_send_signal=send, SIGTERM=signal.SIGTERM, SIGKILL=signal.SIGKILL))
    monkeypatch.setattr(gpu_cleanup, "psutil", SimpleNamespace(
        Process=get_process, wait_procs=wait_procs, NoSuchProcess=psutil.NoSuchProcess,
        AccessDenied=psutil.AccessDenied, STATUS_ZOMBIE=psutil.STATUS_ZOMBIE))
    cleanup = gpu_cleanup.InterferenceCleanup([6, 7], 10, ["/owner"], threading.Event())
    return SimpleNamespace(create=Process, cleanup=cleanup, pids=gpu_pids, table=table,
                           descriptors=descriptors, closed=closed, signals=signals)


def observe(processes, gpu=6, times=1):
    result = None
    for _ in range(times):
        result = processes.cleanup.observe(gpu, set(processes.pids[gpu]),
                                           lambda: set(processes.pids[gpu]))
    return result


def test_persistent_process_gets_term_on_tenth_check_and_kill_after_grace(processes):
    processes.create(100, ignore_term=True)
    processes.pids[6] = [100]
    observe(processes, times=9)
    assert processes.signals == []
    assert observe(processes) == (1, 0)
    assert processes.signals == [(100, signal.SIGTERM), (100, signal.SIGKILL)]
    assert set(processes.closed) == set(processes.descriptors)


def test_checks_are_per_gpu_and_reset_when_pid_disappears_or_is_reused(processes):
    processes.create(100)
    processes.pids[6] = [100]
    observe(processes, times=9)
    processes.pids[6] = []
    observe(processes)
    processes.pids[6] = [100]
    observe(processes, times=9)
    processes.create(100, born=2)
    observe(processes)
    processes.create(101)
    processes.pids[7] = [101]
    observe(processes, gpu=7, times=9)
    assert processes.signals == []
    assert observe(processes, gpu=6, times=9) == (1, 0)
    assert processes.signals == [(100, signal.SIGTERM)]
    assert observe(processes, gpu=7) == (1, 0)


def test_process_that_releases_gpu_before_final_check_is_spared(processes):
    processes.create(100)
    processes.pids[6] = [100]
    observe(processes, times=9)
    assert processes.cleanup.observe(6, {100}, lambda: set()) == (0, 0)
    assert processes.signals == []


def test_respawning_launcher_is_stopped_but_interactive_shell_survives(processes):
    processes.create(90, parent=8)
    processes.create(100, parent=90)
    processes.pids[6] = [100]
    assert observe(processes, times=10) == (1, 0)
    assert processes.table[90].is_running()
    processes.create(101, parent=90)
    processes.pids[6] = [101]
    assert observe(processes, times=9) == (0, 0)
    assert observe(processes) == (2, 1)
    assert processes.signals == [(100, signal.SIGTERM), (90, signal.SIGTERM), (101, signal.SIGTERM)]
    assert processes.table[8].is_running()


def test_parent_pid_reuse_does_not_inherit_respawn_evidence(processes):
    processes.create(90, parent=8)
    processes.create(100, parent=90)
    processes.pids[6] = [100]
    observe(processes, times=10)
    processes.create(90, parent=8, born=2)
    processes.create(101, parent=90)
    processes.pids[6] = [101]
    assert observe(processes, times=10) == (1, 0)
    assert processes.table[90].is_running()


@pytest.mark.parametrize("target", [1, 8, 9, 10, 101])
def test_system_and_current_run_processes_are_protected_on_both_gpus(processes, target):
    processes.create(100, parent=10)  # Evaluator on the other GPU.
    processes.create(101, parent=100)
    processes.pids[6] = [target]
    processes.pids[7] = [100]
    with pytest.raises(GPUNotIdle):
        observe(processes, times=10)
    assert processes.signals == []


@pytest.mark.parametrize("details", [dict(uid=123), dict(cwd="/another/user"),
                                      dict(cwd="/owner2/job")])
def test_other_accounts_and_unattributed_shared_root_jobs_are_spared(processes, details):
    processes.create(100, **details)
    processes.pids[6] = [100]
    with pytest.raises(GPUNotIdle, match="cannot be attributed"):
        observe(processes, times=10)
    assert processes.signals == []


def test_shared_interpreter_does_not_attribute_someone_elses_job(processes):
    processes.create(100, cwd="/another/user",
                     command=["/owner/environment/bin/python", "/another/user/train.py"])
    processes.pids[6] = [100]
    with pytest.raises(GPUNotIdle, match="cannot be attributed"):
        observe(processes, times=10)
    assert processes.signals == []


def test_attribution_can_come_from_launcher_without_killing_shared_supervisor(processes):
    processes.create(80, cwd="/shared/service")
    processes.create(90, parent=80)
    processes.create(100, parent=90, cwd="/tmp")
    processes.pids[6] = [100]
    observe(processes, times=10)
    processes.create(101, parent=90, cwd="/tmp")
    processes.pids[6] = [101]
    assert observe(processes, times=10) == (2, 1)
    assert processes.table[80].is_running()


def test_script_shell_can_be_stopped_without_crossing_login_shell(processes):
    processes.create(90, parent=8, name="bash", command=["bash", "-c", "while true; do python worker.py; done"])
    processes.create(100, parent=90)
    processes.pids[6] = [100]
    observe(processes, times=10)
    processes.create(101, parent=90)
    processes.pids[6] = [101]
    assert observe(processes, times=10) == (2, 1)
    assert processes.table[8].is_running()


def test_pid_replaced_during_pidfd_open_is_never_signalled(processes, monkeypatch):
    processes.create(100)
    processes.pids[6] = [100]
    original_open = gpu_cleanup.os.pidfd_open

    def replace(pid):
        descriptor = original_open(pid)
        processes.create(pid, born=2)
        return descriptor

    monkeypatch.setattr(gpu_cleanup.os, "pidfd_open", replace)
    assert observe(processes, times=10) == (0, 0)
    assert processes.signals == []
    assert set(processes.closed) == set(processes.descriptors)


def test_cancellation_or_unallocated_gpu_prevents_all_signals(processes):
    processes.create(100)
    processes.pids[6] = [100]
    observe(processes, times=9)
    with pytest.raises(ValueError, match="outside"):
        processes.cleanup.observe(0, {100}, lambda: {100})
    processes.cleanup.cancelled.set()
    with pytest.raises(GPUNotIdle, match="cancelled"):
        observe(processes)
    assert processes.signals == []


def test_permission_failure_or_surviving_sigkill_blocks_scoring(processes, monkeypatch):
    processes.create(100, ignore_term=True, ignore_kill=True)
    processes.pids[6] = [100]
    with pytest.raises(GPUNotIdle, match="survived termination"):
        observe(processes, times=10)
    assert processes.signals == [(100, signal.SIGTERM), (100, signal.SIGKILL)]

    def denied(descriptor, sig):
        raise PermissionError

    monkeypatch.setattr(gpu_cleanup.signal, "pidfd_send_signal", denied)
    with pytest.raises(GPUNotIdle, match="insufficient permission"):
        observe(processes)
    assert set(processes.closed) == set(processes.descriptors)


@pytest.mark.parametrize("cfg", [
    {"trimul_gpu_guard_terminate_after_checks": True},
    {"trimul_gpu_guard_terminate_after_checks": -1},
    {"trimul_gpu_guard_terminate_after_checks": 10},
    {"trimul_gpu_guard_owned_roots": ["/"]},
    {"trimul_gpu_guard_owned_roots": ["/owner/.."]},
    {"trimul_gpu_guard_owned_roots": ["relative"]},
    {"trimul_gpu_guard_owned_roots": "/owner"},
])
def test_cleanup_config_rejects_invalid_or_missing_ownership(cfg):
    with pytest.raises(ValueError, match="trimul_gpu_guard"):
        gpu_cleanup.cleanup_settings(cfg)
