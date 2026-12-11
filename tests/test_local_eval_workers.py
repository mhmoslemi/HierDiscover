"""An explicit local worker count can oversubscribe the allowed CPUs."""

from contextlib import nullcontext
import os
import threading
from types import SimpleNamespace

import pytest

from orchestrator import _evaluation_pool
from runtime.denoising_reporting import reporting_cpu_ids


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


@pytest.mark.parametrize("workers,expected", [(1, (8, 9)), (2, (10, 11)), (100, (6, 7))])
def test_reporting_prefers_unused_cpus_and_can_share(monkeypatch, workers, expected):
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", "6,7,8,9,10,11")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(6, 12)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    cfg = SimpleNamespace(eval_cpus=2, local_eval_workers=workers, generation_backend="hf")
    assert reporting_cpu_ids(cfg) == expected
