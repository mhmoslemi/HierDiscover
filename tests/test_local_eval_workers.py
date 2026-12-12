"""An explicit local worker count can oversubscribe the allowed CPUs."""

from contextlib import nullcontext
import os
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from orchestrator import _evaluation_pool
from runtime.denoising_reporting import reporting_cpu_ids
from runtime.host_memory import GIB, HostMemoryUnavailable


@pytest.mark.parametrize("settings", [{}, {"verification_timeout_s": 3600}])
def test_ac1_verification_timeout_invalidates_candidate(monkeypatch, settings):
    from problems import ac_inequalities as ac

    verifier = Mock(return_value={"ok": False, "error": "Timeout after 1800s"})
    monkeypatch.setattr(ac, "run_code", verifier)
    problem = ac.ACInequalities(dict(settings, problem_type="ac1", fail_score=-1.0))
    result = problem.score([1.0, 1.0], "")

    assert verifier.call_args.kwargs["timeout_s"] == 1800
    assert verifier.call_args.kwargs["hard_timeout"] is True
    assert not result.valid and result.reward == -1.0
    assert result.failure_kind == "timeout"
    assert result.raw_score is None and result.construction is None


@pytest.mark.parametrize("backend", ["local", "mixed"])
@pytest.mark.parametrize("problem_name,os_scheduled", [
    ("optical_fiber", False), ("ac1", False), ("ac1", True),
])
def test_workers_can_share_one_cpu(monkeypatch, backend, problem_name, os_scheduled):
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", "8")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {8}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda _, cpus: None, raising=False)
    cfg = SimpleNamespace(problem=problem_name, eval_cpus=2, reward_workers=1, local_eval_workers=10,
                          generation_backend="hf", evaluation_backend=backend,
                          os_scheduled_cpu_evaluation=os_scheduled, sandbox_timeout_s=10)
    # All three evaluations must be admitted concurrently even on a single CPU.
    rendezvous = threading.Barrier(3, timeout=5)
    problem = SimpleNamespace(compute_reward=lambda *args, **kwargs: rendezvous.wait())
    trainer = SimpleNamespace(host_memory_admission=SimpleNamespace(reservation=lambda _: nullcontext()))
    pool, evaluate, stats = _evaluation_pool(cfg, problem, 3, 0, None, trainer)
    assert stats["evaluation_workers"] == 3
    with pool:
        work = [pool.submit(evaluate, "candidate", None) for _ in range(3)]
        assert sorted(f.result() for f in work) == [0, 1, 2]


@pytest.mark.parametrize("problem_name,dataset,reserved_gib", [
    ("denoising", "tabula", None),
    ("denoising", "pbmc", 1),
    ("denoising", "ttt", 1),
    ("ac2", None, 1),
    ("optical_fiber", None, 8),
])
def test_evaluator_ram_admission(monkeypatch, problem_name, dataset, reserved_gib):
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", "8")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {8}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    cfg = SimpleNamespace(problem=problem_name, dataset=dataset, eval_cpus=1, reward_workers=1,
                          local_eval_workers=1, sandbox_timeout_s=10)
    reserve = Mock(side_effect=HostMemoryUnavailable("no admissible RAM"))
    trainer = SimpleNamespace(host_memory_admission=SimpleNamespace(reservation=reserve))
    problem = SimpleNamespace(compute_reward=Mock(return_value=1))
    pool, evaluate, _ = _evaluation_pool(cfg, problem, 1, 9, None, trainer)
    with pool:
        task = pool.submit(evaluate, "candidate", None)
        if reserved_gib is None:
            assert task.result() == 1
            reserve.assert_not_called()
            assert problem.compute_reward.call_args.kwargs["memory_limit_bytes"] is None
        else:
            with pytest.raises(HostMemoryUnavailable):
                task.result()
            reserve.assert_called_once_with(reserved_gib * GIB)
            problem.compute_reward.assert_not_called()


@pytest.mark.parametrize("workers,expected", [(1, (8, 9)), (2, (10, 11)), (100, (6, 7))])
def test_reporting_prefers_unused_cpus_and_can_share(monkeypatch, workers, expected):
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", "6,7,8,9,10,11")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(6, 12)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    cfg = SimpleNamespace(eval_cpus=2, local_eval_workers=workers, generation_backend="hf")
    assert reporting_cpu_ids(cfg) == expected
