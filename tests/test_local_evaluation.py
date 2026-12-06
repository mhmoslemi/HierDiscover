"""Exercise local execution, queue failures, and resumes of old cluster runs."""

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from config_validation import validate_problem_config
from diagnostics.evaluation_progress import CpuEvaluationProgress
from evaluation.sandbox import run_code
from orchestrator import _evaluation_pool, _open_reward_pool
from problems.base import ParentContext, Problem, RewardResult
from problems.registry import get_problem
from runtime.configuration import load_config


ROOT = Path(__file__).resolve().parents[1]


class ScalarProblem(Problem):
    def build_prompt(self, parent):
        return []

    def preprocess(self, code, parent):
        return code

    def score(self, output, stdout):
        return RewardResult(reward=float(output), valid=True)

    def seed_states(self):
        return []


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda path: path.name)
def test_presets_are_complete_and_local(path):
    config = yaml.safe_load(path.read_text())
    validate_problem_config(config, source=path, require_complete=True)
    assert not any(key.startswith(("vulcan", "nibi")) for key in config)


@pytest.mark.parametrize("name", ["ac1", "ac2", "erdos"])
def test_resume_discards_cluster_settings_and_preserves_policy(tmp_path, name):
    saved = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    saved.update(
        vulcan=True, vulcan_job_id=1, vulcan_job_ids=[1], vulcan_host="old-host",
        vulcan_python="/old/python", nibi=True, nibi_job_ids=[2],
        nibi_host="old-host", nibi_python="/old/python", nibi_tail_evals=30,
        nibi_retry_local_timeouts=True, advantage_mode="hinge", learning_rate=0.00007,
    )
    if name == "ac1":
        saved["ac1_reward_version"] = 1
    (tmp_path / "config.json").write_text(json.dumps(saved))
    argv = ["orchestrator.py", "--resume", str(tmp_path), "--no-train", "--generation-backend", "hf"]
    with patch.object(sys, "argv", argv), \
            patch.dict(os.environ, {"AVAILABLE_GPUS": "0,1", "HF_HUB_OFFLINE": "1"}, clear=True), \
            patch("runtime.gpu_runtime.query_gpu_memory", return_value={}), \
            patch("runtime.configuration._isolated_evaluation_cpu_ids", return_value=[0, 1, 2, 3]):
        cfg, merged = load_config()
    assert not any(key.startswith(("vulcan", "nibi")) for key in merged)
    assert vars(cfg).keys().isdisjoint(key for key in saved if key.startswith(("vulcan", "nibi")))
    assert cfg.advantage_mode == "hinge"
    assert cfg.learning_rate == saved["learning_rate"]
    assert cfg.isolate_eval
    assert cfg.eval_cpus == saved["eval_cpus"]


@pytest.mark.parametrize("mode", ["entropic", "hinge", "spo-rs", "spo-rs-invariant"])
@pytest.mark.parametrize("anchors", [None, [2., 1.5026]])
def test_ac1_resume_rejects_old_reward_units(tmp_path, mode, anchors):
    saved = {"problem": "ac1", "advantage_mode": mode, "erdos_reward_anchors": anchors}
    (tmp_path / "config.json").write_text(json.dumps(saved))
    with patch.object(sys, "argv", ["orchestrator.py", "--resume", str(tmp_path)]):
        with pytest.raises(ValueError, match="incompatible AC1 reward scale.*original revision"):
            load_config()


@pytest.mark.parametrize("resume,mode", [(False, "entropic"), (False, "hinge"),
                                        (True, "hybrid"), (True, "hinge")])
def test_ac1_config_records_upstream_reward_and_accepts_compatible_resume(tmp_path, resume, mode):
    argv = ["orchestrator.py", "--no-train", "--generation-backend", "hf"]
    if resume:
        saved = yaml.safe_load((ROOT / "configs/ac1.yaml").read_text())
        saved.update(advantage_mode=mode, erdos_reward_anchors=None)
        if mode == "hinge":
            saved["ac1_reward_version"] = 1
        (tmp_path / "config.json").write_text(json.dumps(saved))
        argv += ["--resume", str(tmp_path)]
    else:
        argv += ["--problem", "ac1", "--advantage-mode", mode]
    with patch.object(sys, "argv", argv), \
            patch.dict(os.environ, {"AVAILABLE_GPUS": "0,1", "HF_HUB_OFFLINE": "1"}, clear=True), \
            patch("runtime.gpu_runtime.query_gpu_memory", return_value={}), \
            patch("runtime.configuration._isolated_evaluation_cpu_ids", return_value=[0, 1, 2, 3]):
        cfg, merged = load_config()
    assert cfg.advantage_mode == mode
    assert cfg.ac1_reward_version == merged["ac1_reward_version"] == 1
    assert cfg.erdos_reward_anchors is None


@pytest.mark.parametrize("name,code,score", [
    ("ac1", "def propose_candidate(): return [1.0, 2.0, 1.0]", 2.25),
    ("ac2", "def construct_function(): return [1.0, 2.0, 1.0]", 49 / 72),
    ("erdos", "def run(): return [0.5] * 4, 0.5, 4", 0.5),
    ("circle_packing", "def run_packing(): return [[0.5, 0.5]], [0.5], None", 0.5),
])
def test_candidates_and_ac1_verifier_execute_locally(name, code, score):
    problem = get_problem(name, {"eval_cpus": 1, "isolate_eval": True, "num_circles": 1})
    with patch("problems.base.run_code", wraps=run_code) as candidate, \
            patch("problems.ac_inequalities.run_code", wraps=run_code) as verifier:
        result = problem.compute_reward(f"```python\n{code}\n```", ParentContext(), 10)
    assert result.valid, result.msg + result.stdout
    assert result.parsed and result.ran
    assert result.raw_score == pytest.approx(score)
    assert result.reward > 0
    assert candidate.call_count == 1
    assert verifier.call_count == (1 if name == "ac1" else 0)


@pytest.mark.parametrize("name,entrypoint,result", [
    ("ac1", "propose_candidate", "[1.0, 2.0, 1.0]"),
    ("ac2", "construct_function", "[1.0, 2.0, 1.0]"),
    ("erdos", "run", "([0.5] * 4, 0.5, 4)"),
    ("circle_packing", "run_packing", "([[0.5, 0.5]], [0.5], None)"),
])
@pytest.mark.parametrize("characters", [600, 270000])
def test_candidate_feedback_keeps_true_stdout_tail(name, entrypoint, result, characters):
    from orchestrator import _saved_evaluator_output

    output = "é" * characters + "\nFINAL_FEEDBACK_SENTINEL 💡\r\n" + " \t" * 40000
    code = (f"import os, sys\ndef {entrypoint}():\n"
            f"    print('é' * {characters})\n"
            "    sys.stdout.flush()\n"
            "    os.write(1, ('FINAL_FEEDBACK_SENTINEL 💡\\r\\n' + ' \\t' * 40000).encode('utf-8'))\n"
            f"    return {result}\n")
    problem = get_problem(name, {"num_circles": 1})
    evaluated = problem.compute_reward(f"```python\n{code}\n```", ParentContext(), 10)
    assert evaluated.valid, evaluated.msg + evaluated.stdout
    # Upstream strips the complete stdout, then takes its last 500 characters.
    expected_tail = output.replace("\r\n", "\n").strip()[-500:]
    expected_feedback = ("--- Previous Program Output ---\n\n\n\t\t ...(TRUNCATED)...\n"
                         + expected_tail + "\n--- End Output ---")
    assert len(evaluated.stdout) <= 2000
    for observation in (evaluated.stdout, _saved_evaluator_output(evaluated.stdout)):
        parent = ParentContext(code=evaluated.code, raw_score=evaluated.raw_score,
                               construction=evaluated.construction, observation=observation)
        assert expected_feedback in problem.build_prompt(parent)[0]["content"]


@pytest.mark.parametrize("os_scheduled", [False, True])
def test_timeout_and_code_failure_are_final_and_pool_keeps_working(tmp_path, os_scheduled):
    attempts = tmp_path / "attempts.txt"
    code = (f"from pathlib import Path\nimport time\ndef run():\n"
            f"    with Path({str(attempts)!r}).open('a') as stream: stream.write('attempt\\n')\n"
            "    time.sleep(30)\n    return 1\n")
    cfg = SimpleNamespace(
        problem="test", reward_workers=1, sandbox_timeout_s=1,
        isolate_eval=False, os_scheduled_cpu_evaluation=os_scheduled, cpu_pool_eval=True,
    )
    problem = ScalarProblem(vars(cfg))
    progress = CpuEvaluationProgress(0, 4)
    pool, submit, _ = _open_reward_pool(cfg, problem, 4, 0, None, None, cpu_eval_progress=progress)
    try:
        malformed = submit("no program", ParentContext(), None, "missing_python_block").result(timeout=5)
        timed_out = submit(f"```python\n{code}\n```", ParentContext(), None, None).result(timeout=10)
        failed = submit("```python\ndef run(): raise ValueError('bad')\n```", ParentContext(), None, None).result(timeout=5)
        succeeded = submit("```python\ndef run(): return 7\n```", ParentContext(), None, None).result(timeout=5)
    finally:
        pool.shutdown(wait=True)
        progress.close()
    assert malformed.failure_kind == failed.failure_kind == "code"
    assert timed_out.failure_kind == "timeout"
    assert not timed_out.valid
    assert attempts.read_text().splitlines() == ["attempt"]
    assert succeeded.valid and succeeded.reward == 7


def test_local_pool_runs_concurrently_without_duplicates_and_propagates_errors():
    arrived = threading.Barrier(3, timeout=5)
    release = threading.Event()
    lock = threading.Lock()
    calls = Counter()

    def evaluate(index, parent, timeout, **kwargs):
        with lock:
            calls[index] += 1
        if index < 2:
            arrived.wait()
            assert release.wait(5)
        if index == 2:
            raise RuntimeError("local evaluator unavailable")
        return RewardResult(reward=index, valid=True)

    cfg = SimpleNamespace(reward_workers=2, isolate_eval=False, sandbox_timeout_s=10)
    problem = SimpleNamespace(eval_cpus=1, compute_reward=evaluate)
    pool, run, _ = _evaluation_pool(cfg, problem, 20, 0, None)
    try:
        futures = [pool.submit(run, index, ParentContext()) for index in range(20)]
        arrived.wait()
        with lock:
            assert calls == {0: 1, 1: 1}
        release.set()
        for index, future in enumerate(futures):
            if index == 2:
                with pytest.raises(RuntimeError, match="local evaluator unavailable"):
                    future.result(timeout=5)
            else:
                assert future.result(timeout=5).reward == index
    finally:
        release.set()
        pool.shutdown(wait=True)
    assert calls == Counter(range(20))


def test_isolated_pool_releases_cpu_and_memory_after_failure():
    cpus = []
    reservations = []

    @contextmanager
    def reserve(size):
        reservations.append(size)
        try:
            yield
        finally:
            reservations.remove(size)

    def evaluate(text, parent, timeout, *, cpu_id, memory_limit_bytes):
        cpus.append(cpu_id)
        if text == "fail":
            raise RuntimeError("local launch failed")
        return RewardResult(reward=7, valid=True)

    cfg = SimpleNamespace(problem="ac2", reward_workers=1, isolate_eval=True, sandbox_timeout_s=10)
    problem = SimpleNamespace(compute_reward=evaluate)
    admission = SimpleNamespace(reservation=reserve)
    with patch("orchestrator._isolated_evaluation_cpu_ids", return_value=[3]):
        pool, run, _ = _evaluation_pool(
            cfg, problem, 2, 0, None, SimpleNamespace(host_memory_admission=admission))
    try:
        with pytest.raises(RuntimeError, match="local launch failed"):
            pool.submit(run, "fail", ParentContext()).result(timeout=5)
        assert pool.submit(run, "ok", ParentContext()).result(timeout=5).reward == 7
    finally:
        pool.shutdown(wait=True)
    assert cpus == [3, 3]
    assert reservations == []
