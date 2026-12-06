"""Local scheduling/configuration checks; no cluster connections."""

from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from config_validation import validate_problem_config
from orchestrator import _open_reward_pool
from problems.base import ParentContext, RewardResult
from runtime.configuration import load_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("problem", ["ac1", "ac2", "erdos"])
@pytest.mark.parametrize("local,nibi,vulcan", [
    (True, [], []), (True, [123], [456]), (False, [123], []),
    (False, [], [456]), (False, [123], [456]),
])
def test_yaml_selects_resources(tmp_path, monkeypatch, problem, local, nibi, vulcan):
    data = yaml.safe_load((ROOT / "configs" / f"{problem}.yaml").read_text())
    data["evaluation"] = dict(local=local, nibi=nibi, vulcan=vulcan)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(path),
                                     "--generation-backend", "hf", "--no-train"])
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    def cpu_ids(*args):
        assert local, "Remote-only evaluation must not require local affinity"
        return [0, 1, 2, 3]
    with patch("runtime.gpu_runtime.query_gpu_memory", return_value={}), \
            patch("runtime.configuration._isolated_evaluation_cpu_ids", side_effect=cpu_ids):
        cfg, _ = load_config()
    assert cfg.evaluation == dict(local=local, nibi=list(map(str, nibi)), vulcan=list(map(str, vulcan)))
    assert cfg.evaluation_backend == ("mixed" if nibi or vulcan else "local")


@pytest.mark.parametrize("evaluation", [
    {"local": False, "nibi": [], "vulcan": []},
    {"local": "false", "nibi": [1], "vulcan": []},
    {"local": True, "nibi": "123", "vulcan": []},
    {"local": True, "nibi": [True], "vulcan": []},
    {"local": True, "nibi": [123, "123"], "vulcan": []},
    {"local": True, "nibi": [0], "vulcan": []},
    {"local": True, "nibi": ["bad"], "vulcan": []},
    {"local": True, "nibi": [], "vulcan": [], "typo": []},
])
def test_invalid_resources_rejected(evaluation):
    with pytest.raises(ValueError, match="evaluation"):
        validate_problem_config({"problem": "erdos", "evaluation": evaluation}, require_complete=False)


class ControlledRemote:
    def __init__(self, cfg, run_dir, **kwargs):
        self.capacity = 2 if cfg.evaluation_backend == "nibi" else 1
        self.calls = []
        self.futures = []

    def submit(self, identity, text, parent, final_answer_text=None):
        self.calls.append(identity)
        future = Future()
        self.futures.append(future)
        return future

    def release(self, futures):
        for future in futures:
            future.cancel()

    def close(self):
        self.release(self.futures)


def routing_config(local=True, remotes=("nibi", "vulcan")):
    return SimpleNamespace(problem="ac1", problem_type="ac1", advantage_mode="entropic",
                           evaluation_backend="mixed", eval_cpus=2, sandbox_timeout_s=10,
                           evaluation={"local": local, **{name: ["123"] if name in remotes else []
                                                        for name in ("nibi", "vulcan")}},
                           evaluation_remotes={name: {} for name in remotes})


def identity(index):
    return f"step0-group0-rollout{index}"


def test_local_slots_first_then_both_clusters_and_local_slot_reuse(tmp_path):
    from evaluation.routing import EvaluationRouter

    cfg = routing_config()
    router = EvaluationRouter(cfg, tmp_path, evaluator_factory=ControlledRemote)
    problem = SimpleNamespace(_nibi_evaluator=router, fail_score=0)
    gates = [threading.Event(), threading.Event()]
    local_calls = []

    def evaluate(text, parent, **kwargs):
        index = int(text)
        local_calls.append(index)
        if index < 2:
            assert gates[index].wait(5)
        return RewardResult(reward=1, valid=True)

    local = ThreadPoolExecutor(max_workers=2)
    with patch("orchestrator._evaluation_pool", return_value=(local, evaluate, {
        "evaluation_workers": 2, "evaluation_cpu_count": 4,
    })):
        pool, submit, stats = _open_reward_pool(cfg, problem, 10, 0, None, None)
    try:
        futures = [submit(str(i), ParentContext(), None, None, evaluation_id=identity(i)) for i in range(5)]
        assert router.remotes["nibi"].calls == [identity(2), identity(4)]
        assert router.remotes["vulcan"].calls == [identity(3)]
        assert stats["evaluation_workers"] == 5
        released = threading.Event()
        futures[0].add_done_callback(lambda _: released.set())
        gates[0].set()
        assert released.wait(5)
        assert submit("5", ParentContext(), None, None, evaluation_id=identity(5)).result(timeout=5).valid
        assert set(local_calls) == {0, 1, 5}
        assert submit("bad", ParentContext(), None, "format error", evaluation_id=identity(6)).result().failure_kind == "code"
        assert not (router.directory / "assignments" / f"{identity(6)}.json").exists()
    finally:
        for gate in gates:
            gate.set()
        pool.shutdown()
        router.close()


@pytest.mark.parametrize("remotes", [("nibi",), ("vulcan",), ("nibi", "vulcan")])
def test_remote_only_never_opens_local_pool(tmp_path, remotes):
    from evaluation.routing import EvaluationRouter

    cfg = routing_config(local=False, remotes=remotes)
    router = EvaluationRouter(cfg, tmp_path, evaluator_factory=ControlledRemote)
    try:
        with patch("orchestrator._evaluation_pool", side_effect=AssertionError("Local evaluation forbidden")):
            pool, submit, stats = _open_reward_pool(cfg, SimpleNamespace(_nibi_evaluator=router), 10, 0, None, None)
        for i in range(6):
            submit("code", ParentContext(), None, None, evaluation_id=identity(i))
        assert all(remote.calls for remote in router.remotes.values())
        assert sum(len(remote.calls) for remote in router.remotes.values()) == 6
        assert stats["evaluation_local_workers"] == 0
        pool.shutdown()
    finally:
        router.close()


def test_resume_keeps_remote_assignment_and_reuses_saved_local_result(tmp_path):
    from evaluation.routing import EvaluationRouter, EvaluationStepPool
    from evaluation.nibi_worker import InfrastructureError

    cfg = routing_config()
    gate = threading.Event()
    calls = []
    def evaluate(text, parent):
        calls.append(text)
        assert gate.wait(5)
        return RewardResult(reward=2)
    router = EvaluationRouter(cfg, tmp_path, evaluator_factory=ControlledRemote)
    with pytest.raises(InfrastructureError, match="Another controller"):
        EvaluationRouter(cfg, tmp_path, evaluator_factory=ControlledRemote)
    pool = EvaluationStepPool(router, ThreadPoolExecutor(max_workers=1), evaluate, 1)
    first = pool.submit(identity(0), "local", ParentContext())
    pool.submit(identity(1), "remote", ParentContext())
    gate.set()
    assert first.result(timeout=5).reward == 2
    pool.shutdown()
    router.close()

    router = EvaluationRouter(cfg, tmp_path, evaluator_factory=ControlledRemote)
    pool = EvaluationStepPool(router, ThreadPoolExecutor(max_workers=1), evaluate, 1)
    try:
        assert pool.submit(identity(0), "local", ParentContext()).result().reward == 2
        remote = pool.submit(identity(1), "remote", ParentContext())
        assert router.remotes["nibi"].calls == [identity(1)]
        router.remotes["nibi"].futures[0].set_exception(InfrastructureError("cluster failed"))
        with pytest.raises(InfrastructureError, match="cluster failed"):
            remote.result()
        assert calls == ["local"]
        with pytest.raises(InfrastructureError, match="inputs changed"):
            pool.submit(identity(1), "different code", ParentContext())
    finally:
        pool.shutdown()
        router.close()
    cfg.evaluation["local"] = False
    with pytest.raises(InfrastructureError, match="Immutable"):
        EvaluationRouter(cfg, tmp_path, evaluator_factory=ControlledRemote)


@pytest.mark.parametrize("os_scheduled", [False, True])
@pytest.mark.parametrize("available,expected_local", [(8, 4), (1, 0)])
def test_real_pool_limits_local_cpu_usage_before_overflow(tmp_path, os_scheduled, available, expected_local):
    from evaluation.routing import EvaluationRouter

    cfg = routing_config()
    cfg.isolate_eval = False
    cfg.os_scheduled_cpu_evaluation = os_scheduled
    cfg.reward_workers = 100
    router = EvaluationRouter(cfg, tmp_path, evaluator_factory=ControlledRemote)
    gate = threading.Event()
    arrived = threading.Barrier(expected_local + 1, timeout=5)
    calls = []
    def compute(text, parent, timeout, **kwargs):
        calls.append(text)
        arrived.wait()
        assert gate.wait(5)
        return RewardResult(reward=1)
    problem = SimpleNamespace(_nibi_evaluator=router, eval_cpus=2, compute_reward=compute)
    with patch("orchestrator.os.cpu_count", return_value=available), \
            patch("orchestrator._isolated_evaluation_cpu_ids", return_value=list(range(available))):
        pool, submit, stats = _open_reward_pool(
            cfg, problem, 10, 0, SimpleNamespace(host_memory_admission=object()), None)
    try:
        for i in range(10):
            submit(str(i), ParentContext(), None, None, evaluation_id=identity(i))
        arrived.wait()
        assert len(calls) == expected_local
        assert stats["evaluation_local_workers"] == expected_local
        assert sum(len(remote.calls) for remote in router.remotes.values()) == 10 - expected_local
    finally:
        gate.set()
        pool.shutdown()
        router.close()


def test_config_resume_retains_both_clusters_and_separate_endpoints(tmp_path):
    from runtime.configuration import _build_arg_parser
    from runtime.evaluation_config import configure_evaluation

    parser = _build_arg_parser()
    selection = {"local": True, "nibi": [123], "vulcan": [456]}
    settings = {"evaluation": selection}
    args = parser.parse_args(["--nibi-host", "nibi-alias", "--vulcan-host", "vulcan-alias"])
    saved = {}
    configure_evaluation(saved, settings, {}, args, None)
    assert saved["evaluation_remotes"]["nibi"]["nibi_host"] == "nibi-alias"
    assert saved["evaluation_remotes"]["vulcan"]["nibi_host"] == "vulcan-alias"
    for name in ("evaluation_routes", "nibi_eval", "vulcan_eval"):
        (tmp_path / name).mkdir()
    resumed = {}
    configure_evaluation(resumed, settings, json.loads(json.dumps(saved)), parser.parse_args([]), tmp_path)
    assert resumed == saved
    with pytest.raises(ValueError, match="retain its evaluation"):
        configure_evaluation({}, {"evaluation": dict(local=True, nibi=[], vulcan=[])}, saved,
                             parser.parse_args([]), tmp_path)


def test_explicit_single_backend_overrides_yaml_and_rejects_empty_cli_jobs():
    from runtime.configuration import _build_arg_parser
    from runtime.evaluation_config import configure_evaluation

    parser = _build_arg_parser()
    settings = {"evaluation": dict(local=True, nibi=[123], vulcan=[456])}
    resolved = {}
    configure_evaluation(resolved, settings, {}, parser.parse_args([
        "--evaluation-backend", "vulcan", "--vulcan-jobs", "789", "--vulcan-python", "/test/python"
    ]), None)
    assert resolved["evaluation"] == dict(local=False, nibi=[], vulcan=["789"])
    assert resolved["nibi_jobs"] == "789"
    assert resolved["nibi_python"] == "/test/python"
    with pytest.raises(ValueError, match="job IDs"):
        configure_evaluation({}, settings, {}, parser.parse_args([
            "--evaluation-backend", "nibi", "--nibi-jobs", ""
        ]), None)
