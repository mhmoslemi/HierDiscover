"""Sum–difference benchmark fidelity and discovery integration, without a model."""

import ast
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from config_validation import validate_problem_config
from evaluation.execution import decode_output, score_remote_execution
from evaluation.nibi import source_bundle
from evaluation.sums_diffs import evaluate_solution
from problems.base import ParentContext, SeedState
from problems.registry import available_problems, get_problem
from prompts.task import sums_diffs as task
from search.sampler import State, make_sampler


ROOT = Path(__file__).resolve().parents[1]
SEED = [0, 1, 2, 4, 5, 9, 12, 13, 14, 16, 17, 21, 24, 25, 26, 28, 29]
SEED_SCORE = 1.0597930945472454
# A small deterministic search for testing parent handoff without a model.
SEARCH_RESPONSE = """```python
# EVOLVE-BLOCK-START
def construct_set():
    best = initial_set
    for shift in range(1, max(initial_set) - min(initial_set) + 1):
        trial = sorted(set(initial_set) | {x + shift for x in initial_set})
        if _compute_c(trial) > _compute_c(best):
            best = trial
    return best
# EVOLVE-BLOCK-END
```"""
CHILD_SET = sorted(set(SEED) | {x + 24 for x in SEED})
CHILD_SCORE = math.log(107 / 29) / math.log(99 / 29)


def config():
    return yaml.safe_load((ROOT / "configs/sums_diffs.yaml").read_text())


def response(body=None):
    code = task.SEED_PROGRAM if body is None else (
        "# EVOLVE-BLOCK-START\nimport math\n" + body + "\n# EVOLVE-BLOCK-END\n")
    return f"```python\n{code}\n```"


@pytest.fixture(scope="module")
def official():
    source = ast.parse((ROOT / "tests/fixtures/sums_diffs_evaluator.py").read_text())
    names = {"_normalize_candidate", "_compute_stats", "evaluate_sums_diffs_solution"}
    nodes = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(np=np, math=math, MIN_SET_SIZE=2, MAX_SET_SIZE=512,
                     MIN_INT=-1_000_000, MAX_INT=1_000_000, INTEGER_ATOL=1e-9, REPORTED_ATOL=1e-9)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "upstream_evaluator", "exec"), namespace)
    return namespace["evaluate_sums_diffs_solution"]


def test_sources_match_the_pinned_manifest():
    manifest = json.loads((task.SOURCE_DIR / "sources.json").read_text())
    assert manifest["commit"] == task.SOURCE_COMMIT
    for name, entry in manifest["files"].items():
        assert hashlib.sha256((task.SOURCE_DIR / name).read_bytes()).hexdigest() == entry["sha256"]


def test_scores_match_upstream_on_seed_random_sets_and_released_result(official):
    best = json.loads((ROOT / "tests/fixtures/sums_diffs_best_construction.json").read_text())
    rng = np.random.default_rng(0)
    cases = [SEED, [0, 1], [-1_000_000, 1_000_000], best,
             *[rng.choice(10000, size=n, replace=False).tolist() for n in (2, 17, 100, 512) for _ in range(5)]]
    for candidate in cases:
        values, metrics = evaluate_solution(candidate)
        assert metrics == official(candidate)
        assert values == sorted(set(candidate))
    assert evaluate_solution(SEED)[1] == {
        "set_size": 17, "sumset_size": 59, "diffset_size": 55,
        "sum_ratio": 59 / 17, "diff_ratio": 55 / 17, "c_value": SEED_SCORE}
    assert evaluate_solution(best)[1]["c_value"] == pytest.approx(1.1448868597133133)


@pytest.mark.parametrize("candidate", [
    None, 2, [], [1, 1], list(range(513)), [0, 1.01], [0, float("inf")],
    [0, float("nan")], [0, 1_000_001], [-1_000_001, 0], [0, "bad"],
])
def test_invalid_candidates_match_upstream(official, candidate):
    with pytest.raises(ValueError):
        official(candidate)
    with pytest.raises(ValueError):
        evaluate_solution(candidate)


@pytest.mark.parametrize("candidate", [[3, 0, 1, 1], np.array([[0, 1], [1, 3]]), ["0", 1.0], [0, 1 + 5e-10]])
def test_normalization_matches_upstream(official, candidate):
    assert evaluate_solution(candidate)[1] == official(candidate)


@pytest.mark.parametrize("claimed", [1.0, float("nan"), float("inf"), "wrong"])
def test_claimed_score_mismatch_is_rejected(official, claimed):
    with pytest.raises(ValueError):
        official(SEED, claimed)
    with pytest.raises(ValueError):
        evaluate_solution(SEED, claimed)


@pytest.mark.parametrize("short", [False, True])
def test_actual_seed_and_fixed_wrapper_are_evaluated(short):
    problem = get_problem("sums_diffs", {"context_short": short})
    result = problem.compute_reward(response(), ParentContext(), 10)
    assert result.valid, result.msg
    assert result.reward == result.raw_score == SEED_SCORE
    assert result.construction == SEED
    assert result.code == task.SEED_PROGRAM
    modified = response("def construct_set():\n    return [float('nan'), 1.4, 2.6, 1000001, 'bad']")
    modified = modified.replace("# EVOLVE-BLOCK-END", "# EVOLVE-BLOCK-END\ndef run_code(): return ([0], 999)")
    result = problem.compute_reward(modified, ParentContext(), 10)
    assert result.valid, result.msg
    assert result.construction == [1, 3, 1_000_000]
    assert "return ([0], 999)" not in result.code
    result = problem.compute_reward(response("def construct_set(): return []"), ParentContext(), 10)
    assert result.valid and result.construction == [0, 1] and result.reward == 1.0


def test_sandbox_score_cannot_override_independent_verifier():
    problem = get_problem("sums_diffs", {})
    code = f"def construct_set():\n    math.log = lambda x: 1.0\n    return {SEED!r}"
    result = problem.compute_reward(response(code), ParentContext(), 10)
    assert result.ran and not result.valid and result.reward == 0
    assert result.failure_kind == "constraint" and "mismatch" in result.msg


def test_malformed_source_and_hard_timeout_are_candidate_failures():
    problem = get_problem("sums_diffs", {})
    result = problem.compute_reward("```python\ndef construct_set(): return [0, 1]\n```", ParentContext(), 10)
    assert not result.valid and result.failure_kind == "code"
    code = "import signal\ndef construct_set():\n    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n    while True: pass"
    result = problem.compute_reward(response(code), ParentContext(), 0.5)
    assert not result.valid and result.reward == 0 and result.failure_kind == "timeout"


def test_seed_repeats_and_independent_roots_use_measured_values(monkeypatch):
    problem = get_problem("sums_diffs", config())
    calls = []
    compute = problem.compute_reward
    def measured(*args, **kwargs):
        calls.append(args)
        return compute(*args, **kwargs)
    monkeypatch.setattr(problem, "compute_reward", measured)
    roots = problem.seed_states()
    assert len(calls) == 16 and len(roots) == 12
    pinned, random_roots = roots[0], roots[1:]
    assert pinned.raw_score == pinned.value == SEED_SCORE
    assert pinned.code == task.SEED_PROGRAM and pinned.construction == SEED
    # The other roots are distinct measured random sets, from dense to sparse.
    assert len({tuple(seed.construction) for seed in roots}) == 12
    densities = []
    for seed in random_roots:
        values, metrics = evaluate_solution(seed.construction)
        assert seed.code == "" and seed.construction == values
        assert seed.raw_score == seed.value == metrics["c_value"]
        assert seed.metrics["set_size"] == len(values) and 16 <= len(values) <= 128
        densities.append(len(values) / (values[-1] - values[0] + 1))
    assert densities[0] > 0.7 and densities[-1] < 0.05
    # The no-program roots still render a prompt from their own measured set.
    prompt = problem.build_prompt(ParentContext(
        code=random_roots[-1].code, value=random_roots[-1].value, raw_score=random_roots[-1].raw_score,
        construction=random_roots[-1].construction, metrics=random_roots[-1].metrics))[0]["content"]
    assert "No previous code available." in prompt
    assert f"|A|={len(random_roots[-1].construction)}," in prompt
    roots[0].construction.append(100)
    again = problem.seed_states()
    assert again[0].construction == SEED
    assert [seed.construction for seed in again[1:]] == [seed.construction for seed in random_roots]
    assert len(calls) == 16


def test_solution_plot_scales_the_overlap_and_writes_both_files(tmp_path):
    pytest.importorskip("matplotlib")
    from analysis import plot_sums_diffs as plot

    big, small = math.sqrt(59 / math.pi), math.sqrt(55 / math.pi)
    distance = plot._centre_distance(big, small, 40)
    assert plot._lens_area(big, small, distance) == pytest.approx(40, abs=1e-6)
    assert plot._centre_distance(big, small, 55) == pytest.approx(big - small, abs=1e-6)
    metrics = plot.render_set(SEED, tmp_path / "set.pdf")
    assert metrics["c_value"] == SEED_SCORE
    assert (tmp_path / "set.pdf").stat().st_size and (tmp_path / "set.png").stat().st_size


def test_shared_seed_initialization_uses_the_shared_slots():
    problem = get_problem("sums_diffs", config())
    measured = problem.compute_reward(response(), ParentContext(), 10)
    futures, released = [], []
    def submit(identity, text, parent):
        future = Future()
        future.set_result(measured)
        futures.append((identity, future))
        return future
    problem._shared_evaluator = SimpleNamespace(submit=submit, release=released.append)
    assert len(problem.seed_states()) == 12
    assert [identity for identity, _ in futures] == [f"seed-{i}" for i in range(16)]
    assert released == [{future for _, future in futures}]


def test_seed_prompt_requests_search_with_the_actual_sandbox_interface():
    problem = get_problem("sums_diffs", config())
    parent = ParentContext(code=task.SEED_PROGRAM, construction=SEED, raw_score=SEED_SCORE)
    prompt = problem.build_prompt(parent)[0]["content"]
    assert "run_code" not in prompt and "claimed_c" not in prompt
    assert "def _compute_c" not in prompt and "_sanitize_output" not in prompt
    assert "search" in prompt and "construct_set()" in prompt
    assert "initial_set" in prompt and "_compute_c(" in prompt
    assert "# EVOLVE-BLOCK-START" in prompt and "# EVOLVE-BLOCK-END" in prompt
    assert "300 seconds" in prompt and "1 CPU" in prompt
    assert "1.059793094547" in prompt and "1.143975" in prompt and "0.084181905453" in prompt
    assert "|A|=17" in prompt and "|A+A|=59" in prompt and "|A-A|=55" in prompt
    assert repr(SEED) not in prompt
    custom = get_problem("sums_diffs", {"sandbox_timeout_s": 250, "eval_cpus": 2, "target": 1.2})
    prompt = custom.build_prompt(parent)[0]["content"]
    assert "250 seconds" in prompt and "2 CPUs" in prompt
    assert "1.2" in prompt and "1.143975" not in prompt


@pytest.mark.parametrize("short", [False, True])
def test_search_uses_selected_set_and_exports_standalone_program(short, tmp_path):
    problem = get_problem("sums_diffs", {"context_short": short})
    parent = ParentContext(code=task.SEED_PROGRAM, construction=SEED.copy(), raw_score=SEED_SCORE)
    child = problem.compute_reward(SEARCH_RESPONSE, parent, 10)
    assert child.valid, (child.msg, child.stdout)
    assert child.construction == CHILD_SET and child.reward == CHILD_SCORE
    assert parent.construction == SEED
    next_parent = ParentContext(code=child.code, construction=child.construction, metrics=child.metrics,
                                previous_raw_score=parent.raw_score, raw_score=child.raw_score,
                                observation=child.stdout)
    prompt = problem.build_prompt(next_parent)[0]["content"]
    assert f"{SEED_SCORE:.12f} -> {CHILD_SCORE:.12f}" in prompt
    assert prompt.count("for shift in range") == 1
    assert repr(SEED) not in prompt and "def run_code" not in prompt
    assert "def _compute_c" not in prompt and "EXACT_SUFFIX" not in prompt
    grandchild = problem.compute_reward(SEARCH_RESPONSE, next_parent, 10)
    assert grandchild.valid and grandchild.reward == math.log(203 / 53) / math.log(187 / 53)
    assert grandchild.construction == sorted(set(CHILD_SET) | {x + 48 for x in CHILD_SET})
    problem.export_solution(tmp_path, grandchild)
    exported = tmp_path / "best_code.py"
    assert exported.read_text() == grandchild.code
    executed = subprocess.run([sys.executable, "-B", str(exported)], capture_output=True,
                              text=True, timeout=10, check=True)
    assert f"|A|=53, C(A)={grandchild.reward:.10f}" in executed.stdout


def test_preset_is_ac2_style_and_configuration_resumes(monkeypatch, tmp_path):
    from runtime import configuration, gpu_runtime
    cfg = config()
    validate_problem_config(cfg)
    assert "sums_diffs" in available_problems()
    ac2 = yaml.safe_load((ROOT / "configs/ac2.yaml").read_text())
    differences = {"problem", "target", "target_print", "groups_per_step", "group_size", "num_seed_states", "seed",
                   "eval_cpus", "local_eval_workers", "sandbox_timeout_s", "eval_progress_interval_s"}
    assert {key: value for key, value in cfg.items() if key not in differences} == {
        key: value for key, value in ac2.items() if key not in differences | {"problem_type", "budget_s"}}
    assert (cfg["groups_per_step"], cfg["group_size"], cfg["num_seed_states"]) == (12, 20, 12)
    assert cfg["seed"] == 0 and cfg["sandbox_timeout_s"] == 300
    assert cfg["eval_cpus"] == 1 and cfg["local_eval_workers"] == 180
    for resources in ({"local": False, "nibi": [123], "vulcan": []},
                      {"local": True, "nibi": [], "vulcan": [456]}):
        validate_problem_config({**cfg, "evaluation": resources})
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    monkeypatch.setenv("TTT_LAUNCH_ADVANTAGE_DEFAULT", "hinge")
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.delenv("TTT_LOCAL_EVAL_CPU_IDS", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(256)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *args, **kwargs: [])
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--problem", "sums_diffs"])
    resolved, saved = configuration.load_config()
    assert resolved.advantage_mode == "hinge" and resolved.evaluation_backend == "local"
    (tmp_path / "config.json").write_text(json.dumps(saved))
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--resume", str(tmp_path), "--local-eval-workers", "4"])
    resumed, _ = configuration.load_config()
    assert resumed.local_eval_workers == 4 and resumed.seed == 0
    assert resumed.rollout_prompt_revision == resolved.rollout_prompt_revision
    saved["rollout_prompt_revision"] = f"simpletes-{task.SOURCE_COMMIT}-sums-diffs-v1-archive-puct-2000-4"
    (tmp_path / "config.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="revision changed"):
        configuration.load_config()


@pytest.mark.parametrize("candidate,construction,expected,score", [
    (response(), None, SEED, SEED_SCORE),
    (SEARCH_RESPONSE, SEED, CHILD_SET, CHILD_SCORE),
], ids=["seed", "parent-search"])
def test_remote_bundle_and_shared_worker_score_the_same_set(tmp_path, candidate, construction, expected, score):
    from evaluation.shared_service import execute_payload
    deployment = tmp_path / "bundle"
    for name, content in source_bundle().items():
        path = deployment / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    assert not (deployment / "tests").exists()
    directory = tmp_path / "request"
    directory.mkdir()
    payload = {"config": {"problem": "sums_diffs", "eval_cpus": 2,
                           "sandbox_timeout_s": 10, "eval_memory_mb": 20480, "context_short": True},
               "response": candidate, "parent": asdict(ParentContext(construction=construction)),
               "final_answer": None}
    from evaluation.nibi_worker import digest
    (directory / "request.json").write_text(json.dumps({
        "id": "step0-group0-rollout0", "allocation": "123", "payload": payload, "digest": digest(payload)}))
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "evaluation.nibi_worker", "evaluate", str(directory)],
        cwd=deployment, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    outcome = json.loads((directory / "outcome.json").read_text())
    from problems.base import RewardResult
    result = score_remote_execution(get_problem("sums_diffs", {}),
                                    RewardResult(**outcome["result"]), decode_output(outcome["output"]))
    assert result.valid and result.reward == score and result.construction == expected
    assert "eval_time" in result.metrics
    if construction is None:
        assert result.code == task.SEED_PROGRAM
    shared = execute_payload({"config": payload["config"], "text": candidate,
                              "parent": payload["parent"], "final_answer": None}, (0, 1), enforce_affinity=False)
    assert shared["valid"] and shared["reward"] == score and shared["construction"] == expected
    assert shared["code"] == result.code


@pytest.mark.parametrize("backend", ["local", "mixed"])
@pytest.mark.parametrize("eval_cpus", [1, 2])
def test_local_evaluations_use_configured_cpu_slots(monkeypatch, backend, eval_cpus):
    import orchestrator
    from runtime import configuration

    masks = threading.local()
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", "108,109,110,111")
    monkeypatch.delenv("TTT_DEDICATED_EVAL_CPU_IDS", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(getattr(masks, "cpus", {0})), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: setattr(masks, "cpus", set(cpus)), raising=False)
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *args, **kwargs: [])
    cfg = SimpleNamespace(problem="sums_diffs", generation_backend="hf", eval_cpus=eval_cpus,
                          local_eval_workers=2, reward_workers=1, evaluation_backend=backend,
                          hardware_profile="B200_full_ram", sandbox_timeout_s=10)
    problem = get_problem("sums_diffs", vars(cfg))
    admission = SimpleNamespace(reservation=lambda size: nullcontext())
    pool, evaluate, stats = orchestrator._evaluation_pool(
        cfg, problem, 4, 0, SimpleNamespace(host_memory_admission=admission))
    try:
        def candidate():
            result = evaluate(response(), ParentContext())
            return result, os.sched_getaffinity(0)
        results = [future.result() for future in [pool.submit(candidate) for _ in range(4)]]
    finally:
        pool.shutdown()
    assert stats["evaluation_workers"] == 2
    expected = ({108}, {109}) if eval_cpus == 1 else ({108, 109}, {110, 111})
    for result, cpus in results:
        assert result.valid and result.reward == SEED_SCORE, result.msg
        assert cpus in expected


@pytest.mark.parametrize("mode", ["entropic", "hinge", "hinge2"])
def test_iteration_persists_feedback_and_checkpoint_for_next_parent(tmp_path, monkeypatch, mode):
    import torch
    import orchestrator
    problem = get_problem("sums_diffs", {"sandbox_timeout_s": 10})
    root_result = problem.score((SEED, SEED_SCORE), "")
    seed = SeedState(code=task.SEED_PROGRAM, value=SEED_SCORE, raw_score=SEED_SCORE,
                     construction=SEED.copy(), metrics=root_result.metrics)
    sampler = make_sampler(problem_name="sums_diffs", num_seeds=1, seed_states=[seed], seed_timestep=-1)
    settings = config() | dict(groups_per_step=1, group_size=2, num_seed_states=1,
                              sandbox_timeout_s=10, no_train=False, generation_backend="hf", context_short=False,
                              evaluation_backend="local", evaluation_gpu_id=None, os_scheduled_cpu_evaluation=True,
                              advantage_mode=mode, max_new_tokens=100, max_seq_length=1000)
    cfg = SimpleNamespace(**settings)
    texts = [SEARCH_RESPONSE, response("def construct_set(): raise RuntimeError('broken candidate')")]
    monkeypatch.setattr(orchestrator, "generate_prompt_jobs",
                        lambda *args, **kwargs: iter([(0, [(text, [11, 12, 13]) for text in texts])]))
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]))
    class Trainer:
        examples = None
        def train_policy(self, examples, cfg, step):
            assert len(list((tmp_path / "step00").glob("*.meta.json"))) == 2
            self.examples = examples
            return {"training_seconds": 0.0}
    trainer = Trainer()
    (tmp_path / "config.json").write_text(json.dumps(settings))
    stats = orchestrator.train_step(
        SimpleNamespace(set_inference_mode=lambda: None), SimpleNamespace(device=torch.device("cpu")),
        Tokenizer(), sampler, None, 0, cfg, tmp_path, problem,
        parallel_trainer=trainer, hinge_frontier=seed.raw_score if mode != "entropic" else None)
    assert stats["valid_fraction"] == .5
    assert len(trainer.examples) == 2
    assert trainer.examples[0]["advantage"] > trainer.examples[1]["advantage"]
    selected = sampler.sample_states(1)[0]
    assert selected.raw_score == CHILD_SCORE and selected.metrics["sumset_size"] == 107
    assert selected.construction == CHILD_SET
    next_prompt = problem.build_prompt(orchestrator._parent_context(selected))[0]["content"]
    assert f"{SEED_SCORE:.12f} -> {CHILD_SCORE:.12f}" in next_prompt
    assert "for shift in range" in next_prompt and "def run_code" not in next_prompt
    assert "|A+A|=107" in next_prompt and "|A-A|=99" in next_prompt
    before = sampler.archive_size()
    duplicate = State.make(1, CHILD_SCORE, "different program", construction=CHILD_SET.copy(), raw_score=CHILD_SCORE)
    sampler.update([(duplicate, selected)])
    assert sampler.archive_size() == before
    orchestrator._save_training_checkpoint(tmp_path, 1, tmp_path / "adapter_step0", sampler,
                                           SimpleNamespace(state_dict=lambda: {}), hinge_frontier=CHILD_SCORE)
    checkpoint = orchestrator._load_training_checkpoint(tmp_path)
    restored = make_sampler(problem_name="sums_diffs", num_seeds=1)
    restored.load_state_dict(checkpoint["sampler"])
    best = restored.best_raw_state(maximize=True)
    assert best.metrics == selected.metrics and best.construction == CHILD_SET and best.code == selected.code
    assert checkpoint["next_step"] == 1 and checkpoint["hinge_frontier"] == CHILD_SCORE
    problem.export_solution(tmp_path, best)
    exported = json.loads((tmp_path / "best_set.json").read_text())
    assert exported["values"] == CHILD_SET and exported["c_value"] == CHILD_SCORE
    assert all(type(value) is int for value in exported["values"])
    assert (tmp_path / "best_code.py").read_text() == best.code
    metadata = [json.loads(path.read_text()) for path in sorted((tmp_path / "step00").glob("*.meta.json"))]
    assert orchestrator._saved_archive_construction(metadata[0], (2, 512)) == CHILD_SET
    assert metadata[0]["sumset_size"] == 107
    assert metadata[1]["valid"] is False
    from analysis.plot_erdos_best_curve import _run_info
    assert _run_info(tmp_path)[2:] == ("sum–difference ratio", True)
