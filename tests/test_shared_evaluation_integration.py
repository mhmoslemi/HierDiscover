"""Shared evaluation integration without loading a GPU model."""

from concurrent.futures import Future
import fcntl
import sys
from types import SimpleNamespace

import pytest

import orchestrator
from problems.base import ParentContext, RewardResult
from problems.registry import get_problem
from prompts.task import hadamard as task
from runtime.host_memory import GIB, automatic_activation_offload_budget_bytes


class Evaluator:
    capacity = 75
    cpu_count = 150

    def __init__(self):
        self.requests = []
        self.released = []

    def submit(self, identity, text, parent, final_answer_text=None):
        self.requests.append((identity, text, parent, final_answer_text))
        future = Future()
        future.set_result(RewardResult(
            reward=float(len(self.requests)), raw_score=float(len(self.requests)),
            valid=True, parsed=True, ran=True, code="seed program", construction=[1] * 841))
        return future

    def release(self, futures):
        self.released.extend(futures)


def test_shared_rollouts_never_create_a_local_pool(monkeypatch):
    class StepPool:
        def __init__(self, evaluator):
            self.evaluator = evaluator

        def submit(self, *args, **kwargs):
            return self.evaluator.submit(*args, **kwargs)

    monkeypatch.setitem(sys.modules, "evaluation.shared_client", SimpleNamespace(SharedStepPool=StepPool))

    def unexpected_pool(*args, **kwargs):
        raise AssertionError("shared mode must not allocate a per-run evaluation pool")

    monkeypatch.setattr(orchestrator, "_evaluation_pool", unexpected_pool)
    evaluator = Evaluator()
    problem = SimpleNamespace(_shared_evaluator=evaluator, fail_score=0)
    cfg = SimpleNamespace(evaluation_backend="shared", local_eval_workers=140)
    pool, submit, stats = orchestrator._open_reward_pool(cfg, problem, 192, 3, None, None)
    parent = ParentContext(construction=[1, 2])
    result = submit("response", parent, "answer", None, evaluation_id="step3-group0-rollout0").result()
    assert result.valid
    assert evaluator.requests == [("step3-group0-rollout0", "response", parent, "answer")]
    assert stats["evaluation_workers"] == 75
    assert stats["evaluation_cpu_count"] == 150
    failed = submit("bad", parent, None, "no_code_block", evaluation_id="step3-group0-rollout1").result()
    assert not failed.valid and failed.failure_kind == "code"
    assert len(evaluator.requests) == 1


def test_hadamard_initial_candidates_share_global_slots(monkeypatch):
    problem = get_problem("hadamard", {
        "num_seed_states": 3, "eval_cpus": 2, "sandbox_timeout_s": 500,
        "local_eval_workers": None,
    })
    evaluator = Evaluator()
    problem._shared_evaluator = evaluator

    def forbidden_local(*args, **kwargs):
        raise AssertionError("Hadamard startup bypassed the shared service")

    monkeypatch.setattr(problem, "compute_reward", forbidden_local)
    seeds = problem.seed_states()
    assert len(evaluator.requests) == task.INIT_EVAL_REPEATS
    assert len({request[0] for request in evaluator.requests}) == task.INIT_EVAL_REPEATS
    assert len(evaluator.released) == task.INIT_EVAL_REPEATS
    assert all(seed.value == task.INIT_EVAL_REPEATS for seed in seeds)
    assert seeds[0].construction is not seeds[1].construction
    assert len(problem.seed_states()) == 3
    assert len(evaluator.requests) == task.INIT_EVAL_REPEATS


def test_manual_resume_cannot_move_an_active_shared_runs_artifacts(tmp_path):
    from evaluation.nibi_worker import InfrastructureError
    from evaluation.resume import restart_from_checkpoint

    shared = tmp_path / "shared_eval"
    shared.mkdir()
    step = tmp_path / "step00"
    step.mkdir()
    artifact = step / "candidate.txt"
    artifact.write_text("unfinished candidate")
    with (shared / "controller.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(InfrastructureError, match="Stop the running trainer"):
            with restart_from_checkpoint(tmp_path, 0, local_only=True):
                pytest.fail("A second controller acquired an active shared run")
        assert artifact.read_text() == "unfinished candidate"
        assert not (tmp_path / "_restarted_steps").exists()
    with restart_from_checkpoint(tmp_path, 0, local_only=True):
        assert not step.exists()
        assert shared.is_dir()  # Identity remains available for scoped cancellation.


def test_suite_offload_cap_does_not_change_standalone_budget(monkeypatch):
    info = {"total": 1024 * GIB, "available": 900 * GIB}
    monkeypatch.delenv("TTT_ACTIVATION_OFFLOAD_BUDGET_GIB", raising=False)
    automatic = automatic_activation_offload_budget_bytes(memory_info=info)
    monkeypatch.setenv("TTT_ACTIVATION_OFFLOAD_BUDGET_GIB", "96")
    assert automatic_activation_offload_budget_bytes(memory_info=info) == 96 * GIB
    monkeypatch.setenv("TTT_ACTIVATION_OFFLOAD_BUDGET_GIB", "2000")
    assert automatic_activation_offload_budget_bytes(memory_info=info) == automatic
    monkeypatch.delenv("TTT_ACTIVATION_OFFLOAD_BUDGET_GIB")
    assert automatic_activation_offload_budget_bytes(memory_info=info) == automatic


@pytest.mark.parametrize("cap", ["nan", "inf", "0", "-1"])
def test_invalid_suite_offload_cap_fails_early(monkeypatch, cap):
    monkeypatch.setenv("TTT_ACTIVATION_OFFLOAD_BUDGET_GIB", cap)
    with pytest.raises(ValueError, match="TTT_ACTIVATION_OFFLOAD_BUDGET_GIB"):
        automatic_activation_offload_budget_bytes(memory_info={"total": 1024 * GIB, "available": 900 * GIB})
