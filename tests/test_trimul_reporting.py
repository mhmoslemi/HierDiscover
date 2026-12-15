"""Parallel reporting keeps GPU exclusivity, durable trials, and rollout scores."""

from collections import Counter
from contextlib import contextmanager
import json
import os
import threading
from types import SimpleNamespace

import pytest

from problems.base import RewardResult
from runtime import trimul_evaluation, trimul_reporting


CODE = "@triton.jit\ndef kernel():\n    pass"


@pytest.fixture
def reporting_case(tmp_path, monkeypatch):
    import problems.gpu_mode

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = {"problem_type": "trimul", "evaluation_shares_generation": True,
              "gpu_ids": [4, 7], "kernel_gpu_id": 7, "gpu_type": "B200",
              "triton_version": "3.3.1", "kernel_python": "kernel-python",
              "kernel_timeout_s": 1200}
    problem = SimpleNamespace(cfg=config, kernel_gpu_ids=[4, 7])
    row = {"group": 0, "rollout": 0, "format_issue": None, "final_answer": None}
    batch = {"step": 0, "config": config, "timeout_s": 1200,
             "candidates": [row], "scoring": {}, "completed": False}
    rollout = trimul_evaluation.rollout_path(tmp_path, 0, row)
    rollout.parent.mkdir()
    rollout.write_text(f"```python\n{CODE}\n```")
    metadata = {"valid": True, "raw_score": 100.0, "reward": 15.0,
                "parsed": True, "ran": True, "msg": "", "failure_kind": "",
                "sandbox_stdout": "", "trimul_isolated_evaluation": True}
    rollout.with_suffix(".meta.json").write_text(json.dumps(metadata))
    batch_path = trimul_evaluation.batch_path(tmp_path, 0)
    batch_path.write_text(json.dumps(batch))
    state = SimpleNamespace(calls=Counter(), active=Counter(), peak=0, checks=[],
                            barrier=threading.Barrier(2), failure=None, successes=[])
    lock = threading.Lock()

    class FakeGpuMode:
        problem_type = "trimul"

        def __init__(self, cfg):
            self.cfg = cfg
            self.kernel_gpu_ids = (cfg["gpu_ids"] if cfg["evaluation_shares_generation"]
                                   else [cfg["kernel_gpu_id"]])

        def begin_evaluation_batch(self):
            assert not any(state.active.values())
            assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
            state.checks.append(self.kernel_gpu_ids)

        def compute_reward(self, response, parent, timeout):
            assert response == f"```python\n{CODE}\n```" and timeout == 1200
            assert not self.cfg["evaluation_shares_generation"]
            gpu = self.kernel_gpu_ids[0]
            with lock:
                assert state.active[gpu] == 0
                state.active[gpu] += 1
                state.peak = max(state.peak, sum(state.active.values()))
                state.calls[gpu] += 1
                call = state.calls[gpu]
            try:
                if state.barrier is not None and call == 1:
                    state.barrier.wait(timeout=5)
                if state.failure and (gpu, call) == state.failure[:2]:
                    return RewardResult(failure_kind=state.failure[2], msg="simulated failure")
                raw = float(1000 + gpu * 10 + call)
                with lock:
                    state.successes.append((gpu, raw))
                return RewardResult(valid=True, raw_score=raw, reward=1500 / raw)
            finally:
                with lock:
                    state.active[gpu] -= 1

    monkeypatch.setattr(problems.gpu_mode, "GpuMode", FakeGpuMode)
    return SimpleNamespace(root=tmp_path, problem=problem, batch=batch, state=state,
                           rollout=rollout, batch_path=batch_path)


def evaluate(case):
    return trimul_reporting.evaluate_step_best(case.root, 0, case.batch, case.problem)


def read_report(case):
    return json.loads(trimul_reporting.report_path(case.root, 0).read_text())


@pytest.mark.parametrize("gpu_ids", [[4], [4, 7], [4, 7, 9]])
def test_uses_rollout_gpu_pool_once_per_device_and_ten_trials_total(reporting_case, gpu_ids):
    case = reporting_case
    case.problem.kernel_gpu_ids = gpu_ids
    case.state.barrier = threading.Barrier(len(gpu_ids))
    original_metadata = case.rollout.with_suffix(".meta.json").read_bytes()
    report = evaluate(case)
    trials = report["step_best"]["trials"]
    assert case.state.peak == len(gpu_ids)
    assert case.state.checks == [[gpu] for gpu in gpu_ids]
    assert report["context"]["gpu_ids"] == gpu_ids
    assert [t["trial"] for t in trials] == list(range(1, 11))
    assert [t["gpu_id"] for t in trials] == [gpu_ids[i % len(gpu_ids)] for i in range(10)]
    assert case.state.calls == Counter(t["gpu_id"] for t in trials)
    assert case.rollout.with_suffix(".meta.json").read_bytes() == original_metadata
    assert report["step_best"]["selection_raw_score_us"] == 100.0
    stats = trimul_reporting.runtime_statistics(t["runtime_us"] for t in trials)
    for key, value in stats.items():
        assert report["step_best"][key] == value
    assert report["completed"] and report["step_best"]["status"] == "complete"
    evaluate(case)
    assert sum(case.state.calls.values()) == 10


def test_infrastructure_failure_drains_active_trials_and_resumes_only_missing_ids(reporting_case):
    case = reporting_case
    case.state.failure = (4, 2, "infrastructure")
    with pytest.raises(RuntimeError, match="reporting infrastructure"):
        evaluate(case)
    partial = read_report(case)
    saved = {t["trial"]: t for t in partial["step_best"]["trials"]}
    assert saved and not partial["completed"] and not any(case.state.active.values())
    assert len(saved) == len(case.state.successes)
    with pytest.raises(trimul_evaluation.EvaluationHandoff):
        trimul_evaluation.completed_batch(case.root, 0)
    case.state.failure = None
    case.state.barrier = None
    report = evaluate(case)
    trials = report["step_best"]["trials"]
    assert [t["trial"] for t in trials] == list(range(1, 11))
    assert all(t == saved[t["trial"]] for t in trials if t["trial"] in saved)
    assert Counter(t["gpu_id"] for t in trials) == {4: 5, 7: 5}
    assert sum(case.state.calls.values()) == 11  # Ten saved trials plus the failed attempt.


def test_failed_correctness_trial_is_kept_and_disables_statistics(reporting_case):
    case = reporting_case
    case.state.failure = (7, 2, "constraint")
    report = evaluate(case)
    candidate = report["step_best"]
    assert report["completed"] and candidate["status"] == "failed"
    assert candidate["valid_trials"] == 9 and candidate["n"] == 10
    assert candidate["trials"][3]["failure_kind"] == "constraint"
    assert candidate["mean_us"] is candidate["std_us"] is candidate["ci95_low_us"] is None


@pytest.mark.parametrize("legacy_completed", [False, True])
def test_legacy_single_gpu_reports_are_preserved_or_resumed(reporting_case, legacy_completed):
    case = reporting_case
    case.state.barrier = None
    legacy_context = {"gpu_id": 4, **{key: case.problem.cfg[key] for key in
                      ("gpu_type", "triton_version", "kernel_python", "kernel_timeout_s")}}
    candidate = {"found_step": 0, "group": 0, "rollout": 0, "selection_raw_score_us": 100.0,
                 "code_sha256": trimul_reporting.code_hash(CODE), "gpu_id": 4,
                 "status": "complete" if legacy_completed else "running",
                 "trials": [{"trial": i, "valid": True, "runtime_us": 900.0 + i,
                             "failure_kind": "", "msg": "", "elapsed_s": 1.0}
                            for i in range(1, 11 if legacy_completed else 4)]}
    report = {"version": 1, "step": 0, "reporting_only": True,
              "protocol": trimul_reporting.PROTOCOL, "context": legacy_context,
              "completed": legacy_completed, "step_best": candidate}
    path = trimul_reporting.report_path(case.root, 0)
    path.write_text(json.dumps(report))
    original = path.read_bytes()
    result = evaluate(case)
    if legacy_completed:
        assert path.read_bytes() == original and not case.state.calls
    else:
        assert result["version"] == 2 and result["completed"]
        assert sum(case.state.calls.values()) == 7 and set(case.state.calls) == {4, 7}
        for before, after in zip(candidate["trials"], result["step_best"]["trials"]):
            assert after == {**before, "gpu_id": 4}


def test_changed_gpu_pool_cannot_mix_partial_measurements(reporting_case):
    case = reporting_case
    report = evaluate(case)
    report["completed"] = False
    trimul_reporting.report_path(case.root, 0).write_text(json.dumps(report))
    case.problem.kernel_gpu_ids = [4, 9]
    with pytest.raises(ValueError, match="different TriMul reporting environments"):
        evaluate(case)


def test_reporting_still_requires_model_free_coordinator(reporting_case, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")
    with pytest.raises(RuntimeError, match="isolated evaluation coordinator"):
        evaluate(reporting_case)


def test_evaluation_handoff_completes_only_after_all_reporting_workers_exit(reporting_case, monkeypatch):
    case = reporting_case
    save_batch = trimul_evaluation._save_batch

    def check_completion(path, batch):
        if batch["completed"]:
            assert not any(case.state.active.values())
            assert read_report(case)["completed"]
            assert case.state.calls == {4: 5, 7: 5}
        save_batch(path, batch)

    monkeypatch.setattr(trimul_evaluation, "_save_batch", check_completion)
    trimul_evaluation.evaluate_batch(case.batch_path)
    assert trimul_evaluation.completed_batch(case.root, 0)["completed"]
    trimul_evaluation.evaluate_batch(case.batch_path)
    assert case.state.calls == {4: 5, 7: 5}


@pytest.mark.parametrize("guard_enabled", [True, False, "monitor"])
def test_pending_handoff_uses_launch_guard_setting_without_changing_saved_work(reporting_case, guard_enabled):
    case = reporting_case
    case.batch["config"]["trimul_gpu_guard"] = guard_enabled is not True
    case.batch_path.write_text(json.dumps(case.batch))
    original_source = case.rollout.read_bytes()
    original_metadata = case.rollout.with_suffix(".meta.json").read_bytes()
    protection = {"trimul_gpu_guard": guard_enabled,
                  "trimul_gpu_guard_terminate_after_checks": 10,
                  "trimul_gpu_guard_owned_roots": ["/root/nas/Mohammad"]}
    with pytest.raises(trimul_evaluation.EvaluationHandoff):
        trimul_evaluation.completed_batch(case.root, 0, config={
            **protection, "gpu_ids": [0], "kernel_timeout_s": 1})
    saved = json.loads(case.batch_path.read_text())
    expected = {**case.batch, "config": {**case.batch["config"], **protection}}
    assert saved == expected
    assert case.rollout.read_bytes() == original_source
    assert case.rollout.with_suffix(".meta.json").read_bytes() == original_metadata


@pytest.mark.parametrize("evaluated", [False, True])
def test_manual_resume_preserves_trimul_batch_and_holds_resume_lock(reporting_case, evaluated):
    from evaluation.resume import restart_from_checkpoint
    from evaluation.nibi_worker import InfrastructureError

    case = reporting_case
    case.batch["completed"] = evaluated
    case.batch_path.write_text(json.dumps(case.batch))
    original = {p: p.read_bytes() for p in case.rollout.parent.iterdir()}
    with restart_from_checkpoint(case.root, 0, local_only=True):
        assert {p: p.read_bytes() for p in case.rollout.parent.iterdir()} == original
        assert not (case.root / "_restarted_steps").exists()
        with pytest.raises(InfrastructureError, match="already resuming"):
            with restart_from_checkpoint(case.root, 0, local_only=True):
                pytest.fail("second resume must not start")
    assert case.batch_path.is_file()


def test_resume_still_rejects_checkpoint_older_than_completed_trimul_step(reporting_case):
    from evaluation.resume import restart_from_checkpoint
    from evaluation.nibi_worker import InfrastructureError

    case = reporting_case
    (case.rollout.parent / "step00.summary.json").write_text(json.dumps({"completed": True}))
    with pytest.raises(InfrastructureError, match="newer than checkpoint"):
        with restart_from_checkpoint(case.root, 0, local_only=True):
            pytest.fail("stale checkpoint must not resume")
    assert case.batch_path.is_file()


@pytest.mark.parametrize("release_fails", [False, True])
def test_guard_covers_reporting_and_must_release_before_batch_completion(reporting_case, monkeypatch, release_fails):
    from runtime import gpu_eval_guard

    case = reporting_case
    events = []

    @contextmanager
    def guard(cfg, gpu_ids):
        assert gpu_ids == [4, 7] and not case.state.calls
        events.append("acquired")
        yield
        assert case.state.calls == {4: 5, 7: 5}
        assert read_report(case)["completed"] and not any(case.state.active.values())
        if release_fails:
            raise RuntimeError("restore failed")
        events.append("released")

    save_batch = trimul_evaluation._save_batch

    def check_completion(path, batch):
        if batch["completed"]:
            assert events == ["acquired", "released"]
        save_batch(path, batch)

    monkeypatch.setattr(gpu_eval_guard, "evaluation_gpu_guard", guard)
    monkeypatch.setattr(trimul_evaluation, "_save_batch", check_completion)
    if release_fails:
        with pytest.raises(RuntimeError, match="restore failed"):
            trimul_evaluation.evaluate_batch(case.batch_path)
        with pytest.raises(trimul_evaluation.EvaluationHandoff):
            trimul_evaluation.completed_batch(case.root, 0)
    else:
        trimul_evaluation.evaluate_batch(case.batch_path)
        assert trimul_evaluation.completed_batch(case.root, 0)["completed"]
