"""A competing CUDA session must not change training rewards or trial counts."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from problems import gpu_mode
from runtime import gpu_cleanup, gpu_eval_guard, gpu_monitor, trimul_evaluation, trimul_reporting
from runtime.gpu_lease import GPUNotIdle, gpu_lease


@pytest.fixture
def devices(monkeypatch, tmp_path):
    gpu_pids = {6: [], 7: []}
    usage = {i: SimpleNamespace(gpu=0, memory=0) for i in gpu_pids}
    # nvmlMemory_v2 separates firmware reservations from application allocations.
    memory = {i: SimpleNamespace(total=1024 << 20, free=289 << 20, reserved=735 << 20)
              for i in gpu_pids}
    events = []
    nvml = SimpleNamespace(
        nvmlInit=lambda: events.append("start"), nvmlShutdown=lambda: events.append("stop"),
        NVML_COMPUTEMODE_DEFAULT=0, nvmlMemory_v2=2,
        nvmlDeviceGetHandleByIndex=lambda gpu: gpu,
        nvmlDeviceGetUUID=lambda gpu: f"GPU-{gpu}",
        nvmlDeviceGetComputeMode=lambda gpu: 0,
        nvmlDeviceGetComputeRunningProcesses=lambda gpu: [
            SimpleNamespace(pid=pid) for pid in gpu_pids[gpu]],
        nvmlDeviceGetGraphicsRunningProcesses=lambda gpu: [],
        nvmlDeviceGetMPSComputeRunningProcesses=lambda gpu: [],
        nvmlDeviceGetMemoryInfo=lambda gpu, version: memory[gpu],
        nvmlDeviceGetUtilizationRates=lambda gpu: usage[gpu],
    )
    def session(pid):
        if pid == 999:
            raise ProcessLookupError
        return pid // 10

    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(gpu_monitor, "os", SimpleNamespace(getsid=session))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("TTT_GPU_LEASE_DIR", str(tmp_path / "leases"))
    monkeypatch.setattr(gpu_eval_guard, "_credentials", lambda: pytest.fail("no helper in monitor mode"))
    return SimpleNamespace(nvml=nvml, pids=gpu_pids, usage=usage, memory=memory, events=events)


MONITORED = {"trimul_gpu_guard": "monitor", "gpu_lease_timeout_s": .1}
READY = SimpleNamespace(poll=lambda timeout: True)


def sample_frames(devices, monkeypatch, monitor, frames, session_id):
    """Simulate a worker exiting between an NVML sample and getsid()."""
    frames = iter(frames)
    current = {}

    def poll(timeout):
        nonlocal current
        ready, current = next(frames)
        devices.pids[monitor.gpu_id] = list(current)
        return ready

    def session(pid):
        value = current[pid]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(gpu_monitor.os, "getsid", session)
    return monitor.wait_for_result(SimpleNamespace(poll=poll), session_id, 75)


@pytest.mark.parametrize("ready_when_worker_exits", [True, False])
def test_verified_worker_exiting_does_not_discard_result(devices, monkeypatch, ready_when_worker_exits):
    with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6]) as monitors:
        frames = [(False, {61: 6}), (ready_when_worker_exits, {61: ProcessLookupError()})]
        if not ready_when_worker_exits:
            frames.append((True, {61: ProcessLookupError()}))
        assert sample_frames(devices, monkeypatch, monitors[6], frames, 6)
        assert monitors[6].saw_evaluator


def test_real_local_worker_exit_is_accepted_with_stale_nvml_entry(devices, monkeypatch):
    # Only this test's child is launched. It exits naturally when stdin closes,
    # while fake NVML retains its PID to reproduce the observed exit race.
    monkeypatch.setattr(gpu_monitor.os, "getsid", os.getsid)
    with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.readline()"],
                          stdin=subprocess.PIPE, start_new_session=True) as child:
        try:
            with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6]) as monitors:
                devices.pids[6] = [child.pid]
                samples = 0

                def poll(timeout):
                    nonlocal samples
                    samples += 1
                    if samples == 1:
                        return False
                    assert samples == 2
                    child.stdin.close()
                    assert child.wait(timeout=5) == 0
                    return True

                assert monitors[6].wait_for_result(SimpleNamespace(poll=poll), child.pid, 75)
                assert monitors[6].saw_evaluator and samples == 2
        finally:
            child.stdin.close()
            child.wait(timeout=5)


@pytest.mark.parametrize("sessions", [
    {61: PermissionError()},
    {61: 81},  # Same PID now belongs to a different session.
    {61: ProcessLookupError(), 810: 81},
    {61: ProcessLookupError(), 999: ProcessLookupError()},
])
def test_verified_exit_does_not_hide_foreign_or_unverified_process(devices, monkeypatch, sessions):
    with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6]) as monitors:
        with pytest.raises(gpu_monitor._Overlap):
            sample_frames(devices, monkeypatch, monitors[6], [(False, {61: 6}), (True, sessions)], 6)


def test_pid_removed_from_nvml_is_no_longer_trusted_if_it_reappears_exited(devices, monkeypatch):
    with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6]) as monitors:
        with pytest.raises(gpu_monitor._Overlap):
            sample_frames(devices, monkeypatch, monitors[6], [
                (False, {61: 6}), (False, {}), (True, {61: ProcessLookupError()})], 6)


@pytest.mark.parametrize("next_gpu", [6, 7])
def test_verified_pids_do_not_carry_into_another_attempt_or_gpu(devices, monkeypatch, next_gpu):
    with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6, 7]) as monitors:
        assert sample_frames(devices, monkeypatch, monitors[6], [(True, {61: 6})], 6)
        with pytest.raises(gpu_monitor._Overlap):
            sample_frames(devices, monkeypatch, monitors[next_gpu],
                          [(True, {61: ProcessLookupError()})], next_gpu)


def test_preflight_checks_nvml_without_reserving_and_phase_locks_release_on_error(devices):
    with gpu_lease(6):
        gpu_eval_guard.preflight_gpu_guard(MONITORED, [6, 7])
    with pytest.raises(ValueError, match="stopped"):
        with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6, 7]) as monitors:
            for gpu in monitors:
                with pytest.raises(TimeoutError):
                    with gpu_lease(gpu, .01):
                        pytest.fail("another benchmark acquired a protected GPU")
            raise ValueError("stopped")
    with gpu_lease(6, .01), gpu_lease(7, .01):
        assert devices.events == ["start", "stop", "start", "stop"]


def test_preflight_and_phase_accept_missing_python_pidfd_wrappers(devices, monkeypatch):
    monkeypatch.delattr(gpu_cleanup.os, "pidfd_open", raising=False)
    monkeypatch.delattr(gpu_cleanup.signal, "pidfd_send_signal", raising=False)
    monkeypatch.setattr(gpu_cleanup, "_libc_pidfd_functions", lambda: None)
    cfg = dict(MONITORED, trimul_gpu_guard_terminate_after_checks=10,
               trimul_gpu_guard_owned_roots=["/root/nas/Mohammad"])
    gpu_eval_guard.preflight_gpu_guard(cfg, [6, 7])
    with gpu_eval_guard.evaluation_gpu_guard(cfg, [6, 7]) as monitors:
        assert monitors[6].cleanup is monitors[7].cleanup
        assert monitors[6].cleanup.signals.name == "psutil-identity"
        assert monitors[6].cleanup.checks == 10
        assert monitors[6].wait_for_idle() < 1
        assert monitors[7].wait_for_idle() < 1
    assert devices.events == ["start", "stop", "start", "stop"]


def test_idle_wait_outlasts_old_30_second_abort_and_respects_memory_and_utilization(devices, monkeypatch):
    with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6]) as monitors:
        clock = [0.]
        devices.pids[6] = [321]
        def tick(seconds):
            clock[0] += seconds
            if clock[0] >= 31:
                devices.pids[6] = []
                devices.memory[6].free = (280 if clock[0] < 32 else 289) << 20
                devices.usage[6].memory = int(32 <= clock[0] < 33)
        monkeypatch.setattr(gpu_monitor, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        monkeypatch.setattr(monitors[6].cancelled, "wait", tick)
        assert monitors[6].wait_for_idle() == 33


def test_callback_failure_wakes_other_worker_waiting_on_busy_gpu(devices):
    devices.pids[6] = [543]
    with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6, 7]) as monitors:
        with ThreadPoolExecutor(1) as pool:
            with pytest.raises(RuntimeError, match="device lost"):
                with gpu_monitor.cancel_on_error(monitors):
                    blocked = pool.submit(monitors[6].wait_for_idle)
                    assert monitors[7].wait_for_idle() < 1
                    raise RuntimeError("device lost")
            with pytest.raises(GPUNotIdle, match="cancelled"):
                blocked.result(timeout=2)


def test_cannot_accept_a_timing_without_observing_the_evaluator_or_with_broken_telemetry(devices):
    with gpu_eval_guard.evaluation_gpu_guard(MONITORED, [6]) as monitors:
        m = monitors[6]
        with pytest.raises(GPUNotIdle, match="unverified timing"):
            m.evaluate(lambda: {"ok": True, "score_us": 100})
        def broken(_):
            raise RuntimeError("NVML unavailable")
        devices.nvml.nvmlDeviceGetComputeRunningProcesses = broken
        with pytest.raises(RuntimeError, match="NVML unavailable"):
            m.evaluate(lambda: pytest.fail("must not start without telemetry"))


def test_cleanup_is_eval_only_shared_by_both_gpus_and_counts_are_reported(devices, monkeypatch):
    cleanups = []

    class Cleanup:
        def __init__(self, ids, checks, roots, cancelled):
            assert ids == [6, 7] and checks == 10 and roots == ["/owner"]
            self.checks, self.count = checks, 0
            cleanups.append(self)

        def observe(self, gpu, pids, current_pids):
            if pids:
                self.count += 1
                assert gpu == 6 and current_pids() == {321}
                if self.count == 10:
                    devices.pids[6] = []
                    return 1, 0
            return 0, 0

    monkeypatch.setattr(gpu_cleanup, "check_cleanup_support", lambda: None)
    monkeypatch.setattr(gpu_cleanup, "InterferenceCleanup", Cleanup)
    cfg = dict(MONITORED, trimul_gpu_guard_terminate_after_checks=10,
               trimul_gpu_guard_owned_roots=["/owner"])
    devices.pids[6] = [321]
    gpu_eval_guard.preflight_gpu_guard(cfg, [6, 7])
    assert cleanups == [] and devices.pids[6] == [321]
    with gpu_eval_guard.evaluation_gpu_guard(cfg, [6, 7]) as monitors:
        assert monitors[6].cleanup is monitors[7].cleanup
        monkeypatch.setattr(monitors[6].cancelled, "wait", lambda seconds: None)

        def attempt():
            assert devices.pids[6] == []
            devices.pids[6] = [61]
            try:
                assert monitors[6].wait_for_result(READY, 6, 75)
                return {"ok": True, "score_us": 1500.0}
            finally:
                devices.pids[6] = []

        result = monitors[6].evaluate(attempt)
        assert result["gpu_guard"]["terminated_processes"] == 1
        assert result["gpu_guard"]["terminated_launchers"] == 0
        assert result["gpu_guard"]["terminate_after_checks"] == 10
        assert result["score_us"] == 1500.0 and cleanups[0].count == 10


@pytest.mark.parametrize("unexpected_pid", [810, 999])
def test_rollout_and_ten_trials_discard_only_overlaps_on_their_own_gpu(
        devices, tmp_path, monkeypatch, unexpected_pid):
    cfg = dict(MONITORED, problem_type="trimul", evaluation_shares_generation=True,
               gpu_ids="6,7", kernel_gpu_id=7, gpu_type="B200", score_scale=1500.,
               trimul_reward_points=None, triton_version="3.3.1", kernel_timeout_s=75)
    row = {"group": 0, "rollout": 0, "format_issue": None, "final_answer": None}
    batch = {"step": 0, "config": cfg, "timeout_s": 75, "candidates": [row],
             "scoring": {}, "completed": False}
    rollout = trimul_evaluation.rollout_path(tmp_path, 0, row)
    rollout.parent.mkdir()
    rollout.write_text("```python\n@triton.jit\ndef kernel():\n    pass\n```")
    rollout.with_suffix(".meta.json").write_text("{}")
    path = trimul_evaluation.batch_path(tmp_path, 0)
    path.write_text(json.dumps(batch))
    calls = Counter()
    programs = set()
    exited = {}
    original_session = gpu_monitor.os.getsid

    def session(pid):
        if pid in (62, 72) and exited.get(pid // 10):
            raise ProcessLookupError
        return original_session(pid)

    def run(code, lib, task, problem, logs, timeout, gpu, *args, monitor):
        assert monitor.gpu_id == gpu and timeout == 75
        programs.add(code)
        calls[gpu] += 1
        assert calls[gpu] <= 7, "exited evaluator workers must not trigger additional retries"
        overlap = calls[gpu] == 1  # First rollout on 6, first report trial on 7.
        devices.pids[gpu] = [gpu * 10 + 1, gpu * 10 + 2] + ([unexpected_pid] if overlap else [])
        exited[gpu] = False
        sampled = False

        def poll(timeout):
            nonlocal sampled
            # On every successful attempt, NVML briefly retains a worker PID
            # after the worker exits, including at the final result check.
            exited[gpu] = sampled
            sampled = True
            return exited[gpu]

        try:
            monitor.wait_for_result(SimpleNamespace(poll=poll), gpu, timeout)
            return {"ok": True, "score_us": 1.0 if overlap else 1500., "msg": "", "logs": ""}
        finally:
            devices.pids[gpu] = []

    monkeypatch.setattr(gpu_monitor.os, "getsid", session)
    monkeypatch.setattr(gpu_mode, "run_eval_with_timeout", run)
    trimul_evaluation.evaluate_batch(path)
    result = trimul_evaluation.load_result(rollout, rollout.read_text(), None)
    assert result.raw_score == 1500 and result.reward == 1
    assert result.metrics["gpu_guard_retries"] == 1
    report = json.loads(trimul_reporting.report_path(tmp_path, 0).read_text())["step_best"]
    assert report["n"] == 10 and report["mean_us"] == 1500 and report["std_us"] == 0
    assert Counter(r["gpu_id"] for r in report["trials"]) == {6: 5, 7: 5}
    assert sum(r["gpu_guard_retries"] for r in report["trials"]) == 1
    assert calls == {6: 7, 7: 6} and len(programs) == 1
    assert devices.events == ["start", "stop"]
    assert trimul_evaluation.completed_batch(tmp_path, 0)["completed"]
