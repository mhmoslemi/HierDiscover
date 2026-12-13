"""Exact Hadamard scoring and integration with the existing hinge pipeline."""

from contextlib import nullcontext
from dataclasses import asdict
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from config_validation import validate_problem_config
from evaluation.execution import decode_output, score_remote_execution
from evaluation.hadamard import (
    REFERENCE_DETERMINANT, REFERENCE_SCORE, SCORE_NORMALIZER, exact_determinant,
)
from evaluation.nibi import source_bundle
from evaluation.nibi_worker import digest
from evaluation.sandbox import run_code
from problems.base import ParentContext, RewardResult, SeedState
from problems.registry import get_problem
from prompts.task import hadamard as task
from search.sampler import State, make_sampler


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def reference():
    data = json.loads((ROOT / "tests/fixtures/hadamard_29_reference.json").read_text())
    return np.asarray(data["data"], dtype=np.int8)


def response(body):
    return f"```python\n{task.START_MARKER}\n{body}\n{task.END_MARKER}\n```"


def matrix_response(matrix):
    return response("import numpy as np\ndef construct_hadamard_matrix(n=29):\n"
                    f"    return np.array({matrix.tolist()!r})")


def test_pinned_sources_and_reference_fixture():
    directory = ROOT / "examples/hadamard"
    manifest = json.loads((directory / "sources.json").read_text())
    assert manifest["commit"] == task.SOURCE_COMMIT
    for name, record in manifest["files"].items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == record["sha256"]


def test_released_reference_is_scored_exactly(reference):
    result = get_problem("hadamard", {}).score((reference,), "Claimed score: 1.0")
    assert result.valid
    assert exact_determinant(reference) in (REFERENCE_DETERMINANT, -REFERENCE_DETERMINANT)
    assert result.reward == result.raw_score == 160 / 171
    assert result.metrics["abs_determinant_exact"] == "1188957517256767569920"
    assert result.metrics["determinant_normalizer"] == str(SCORE_NORMALIZER)
    assert len(result.construction) == 841
    assert result.reward != REFERENCE_DETERMINANT / 29**14.5


def test_exact_determinant_handles_pivots_and_sign_changes(reference):
    determinant = exact_determinant(reference)
    swapped = reference.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    assert exact_determinant(swapped) == -determinant
    swapped[:, 3] *= -1
    assert exact_determinant(swapped) == determinant
    assert exact_determinant(reference.T) == determinant
    assert exact_determinant([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) == 2
    swapped[0] = swapped[1]
    assert exact_determinant(swapped) == 0


@pytest.mark.parametrize("bad", [0, 0.999999999999, float("nan"), float("inf"), -2])
def test_invalid_entries_are_not_repaired(reference, bad):
    matrix = reference.astype(float)
    matrix[0, 0] = bad
    result = get_problem("hadamard", {}).score((matrix,), "")
    assert not result.valid and result.reward == 0
    assert result.failure_kind == "constraint"
    assert result.construction is None


@pytest.mark.parametrize("output", [None, (), np.ones((28, 28)), [1, 2], "not a matrix"])
def test_bad_return_shapes_fail(output):
    result = get_problem("hadamard", {}).score(output, "")
    assert not result.valid and result.reward == 0


def test_valid_singular_matrix_keeps_its_validity():
    result = get_problem("hadamard", {}).score((np.ones((29, 29)),), "")
    assert result.valid and result.raw_score == result.reward == 0
    assert result.metrics["abs_determinant_exact"] == "0"


def test_seed_is_measured_and_reused_without_sharing_mutable_roots(monkeypatch):
    problem = get_problem("hadamard", {"num_seed_states": 3})
    seeds = problem.seed_states()
    original = run_code(task.SEED_PROGRAM, "run_code", timeout_s=350, max_cpus=4)
    assert original["ok"], original
    expected = problem.score(original["value"], "")
    assert expected.raw_score == 0.14327485380116958
    assert expected.metrics["abs_determinant_exact"] == "182059119829942534144"
    assert all(s.raw_score == expected.raw_score and s.construction == expected.construction for s in seeds)
    assert all(s.code == task.SEED_PROGRAM for s in seeds)
    assert all(s.metrics["eval_time"] > 0 for s in seeds)
    initial = problem.build_prompt(ParentContext(**asdict(seeds[0])))[0]["content"]
    metrics = {key: seeds[0].metrics[key] for key in task.METRIC_KEYS}
    assert initial == upstream_prompt(task.SEED_PROGRAM, expected.raw_score, metrics)
    seeds[0].construction[0] *= -1
    assert seeds[1].construction == expected.construction
    monkeypatch.setattr(problem, "compute_reward", lambda *a, **k: pytest.fail("seed was rerun"))
    assert problem.seed_states()[0].construction == expected.construction


def test_seed_initialization_keeps_best_of_sixteen_and_caches(monkeypatch):
    problem = get_problem("hadamard", {"num_seed_states": 8, "local_eval_workers": 1})
    calls = []
    def evaluate(text, parent, timeout):
        assert text == f"```python\n{task.SEED_PROGRAM}\n```"
        calls.append(len(calls))
        score = 0.3 if len(calls) == 7 else 0.1
        return RewardResult(valid=True, reward=score, raw_score=score,
                            code=task.SEED_PROGRAM, construction=[1] * 841,
                            metrics={"combined_score": score, "eval_time": 1.25})
    monkeypatch.setattr(problem, "compute_reward", evaluate)
    seeds = problem.seed_states()
    assert len(calls) == 16 and len(seeds) == 8
    assert all(s.value == s.raw_score == 0.3 for s in seeds)
    assert all(s.code == task.SEED_PROGRAM for s in seeds)
    seeds[0].metrics["eval_time"] = -1
    assert seeds[1].metrics["eval_time"] == 1.25
    assert problem.seed_states()[0].metrics["eval_time"] == 1.25
    assert len(calls) == 16


def upstream_prompt(code, score, metrics, timeout=350):
    """Execute the unmodified pinned upstream renderer, without its LLM client."""
    from prompts.task.hadamard_simpletes_templates import (
        GENERATION_PROMPT_TEMPLATE, INSPIRATION_TEMPLATE,
    )
    source = ast.parse((ROOT / "examples/hadamard/simpletes_generator.py").read_text())
    formatter = next(n for n in source.body if isinstance(n, ast.FunctionDef)
                     and n.name == "format_inspiration")
    generator = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "Generator")
    builder = next(n for n in generator.body if isinstance(n, ast.FunctionDef) and n.name == "build_prompt")
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
                        names=[ast.alias(name="annotations")], level=0), formatter, builder], type_ignores=[])
    namespace = {"GENERATION_PROMPT_TEMPLATE": GENERATION_PROMPT_TEMPLATE,
                 "INSPIRATION_TEMPLATE": INSPIRATION_TEMPLATE, "score_key": lambda node: node.score}
    exec(compile(ast.fix_missing_locations(module), "pinned-simpletes-generator", "exec"), namespace)
    generator = SimpleNamespace(
        _config=SimpleNamespace(selector="balance", include_failure_patterns=True, debug_prompt_lines=0),
        _instruction=task.DESCRIPTION.replace("350 seconds", f"{timeout:g} seconds"),
        _evolve_context=task.EVOLVE_CONTEXT, _available_packages=[],
        _code_fence_tag="python", _language_name="Python")
    return namespace["build_prompt"](generator, [SimpleNamespace(
        code=code, score=score, metrics=metrics, reflection=None)])


@pytest.mark.parametrize("timeout", [350, 500])
def test_initial_prompt_matches_upstream_byte_for_byte_and_survives_checkpoint(timeout):
    from orchestrator import _parent_context

    # The elapsed time is a real runtime-dependent input; hold it equal when
    # comparing renderers, just as we hold the program and measured score equal.
    score = 0.14327485380116958
    metrics = {"determinant_ratio": score, "abs_determinant": float(182059119829942534144),
               "validity": 1.0, "eval_time": 1.23456789, "combined_score": score}
    seed = SeedState(code=task.SEED_PROGRAM, value=score, raw_score=score, metrics=metrics)
    sampler = make_sampler(num_seeds=1, problem_name="hadamard", seed_timestep=-1, seed_states=[seed])
    restored = make_sampler(num_seeds=1, problem_name="hadamard")
    restored.load_state_dict(sampler.state_dict())
    parent = _parent_context(restored._states[0])
    assert parent.metrics == metrics
    assert restored._states[0].timestep == -1 and parent.value == score
    actual = get_problem("hadamard", {"sandbox_timeout_s": timeout}).build_prompt(parent)
    assert actual == [{"role": "user", "content": upstream_prompt(task.SEED_PROGRAM, score, metrics, timeout)}]
    assert "target gap" not in actual[0]["content"].lower()
    assert "0.935672" not in actual[0]["content"]


@pytest.mark.parametrize("context_short", [False, True])
def test_prompt_and_execution_keep_fixed_wrapper_and_thread_budget(reference, context_short):
    problem = get_problem("hadamard", {"eval_cpus": 4, "os_scheduled_cpu_evaluation": True,
                                       "context_short": context_short})
    text = matrix_response(reference).replace("import numpy as np", "import numpy as np\nimport os\n"
        "assert os.environ['OMP_NUM_THREADS'] == '4'")
    # A bogus suffix outside the evolved region must not replace the fixed API.
    text = text.replace("\n```", "\ndef run_code():\n    raise RuntimeError('wrong wrapper')\n```")
    result = problem.compute_reward(text, ParentContext(), 10)
    assert result.valid, result.msg + result.stdout
    assert result.raw_score == REFERENCE_SCORE
    assert "wrong wrapper" not in result.code
    assert task.FIXED_SUFFIX in result.code
    prompt = problem.build_prompt(ParentContext(code=result.code, raw_score=result.raw_score,
                                               metrics=result.metrics))[0]["content"]
    metrics = {key: result.metrics[key] for key in task.METRIC_KEYS}
    assert prompt == upstream_prompt(result.code, result.raw_score, metrics)
    assert "350 seconds" in prompt and "0.935673" in prompt
    assert "EXACT_PREFIX" in prompt and "EXACT_SUFFIX" in prompt


@pytest.mark.parametrize("text", ["no program", "```python\ndef run_code(): return None\n```",
    response("raise RuntimeError('candidate failed')")])
def test_code_failures_do_not_abort_a_batch(text):
    result = get_problem("hadamard", {}).compute_reward(text, ParentContext(), 5)
    assert not result.valid and result.reward == 0 and result.failure_kind == "code"


def test_hard_timeout_invalidates_candidate():
    result = get_problem("hadamard", {}).compute_reward(response(
        "def construct_hadamard_matrix(n=29):\n    while True: pass"), ParentContext(), 0.25)
    assert not result.valid and result.reward == 0 and result.failure_kind == "timeout"


def test_hinge_frontier_accepts_hadamard_scores(reference):
    from orchestrator import _prepare_hinge_batch

    problem = get_problem("hadamard", {})
    best = problem.score((reference,), "")
    singular = problem.score((np.ones((29, 29)),), "")
    invalid = problem.score(None, "")
    cfg = SimpleNamespace(advantage_mode="hinge", hinge2_kappa_above=.25, hinge2_kappa_below=1)
    labels, frontier = _prepare_hinge_batch({0: [singular, best, invalid]}, 49 / 342, cfg)
    sibling, _, applied = labels[0]
    assert frontier == REFERENCE_SCORE and np.isfinite(applied).all()
    assert applied[1] > sibling[1]


def test_checkpoint_metadata_and_export_preserve_matrix(reference, tmp_path):
    from orchestrator import (
        _archive_construction_metadata, _saved_archive_construction,
        _save_training_checkpoint, _load_training_checkpoint,
    )

    problem = get_problem("hadamard", {})
    result = problem.compute_reward(matrix_response(reference), ParentContext(), 10)
    assert result.valid, result.msg
    sampler = make_sampler(num_seeds=1, problem_name="hadamard", seed_timestep=-1,
        seed_states=[SeedState(value=0, raw_score=0, construction=np.ones(841).tolist())])
    parent = sampler._states[0]
    winner = State.make(0, result.reward, result.code, raw_score=result.raw_score,
                        construction=result.construction, metrics=result.metrics)
    sampler.update([(winner, parent)])
    metadata = _archive_construction_metadata(result, sampler.construction_limits)
    metadata = json.loads(json.dumps(metadata))
    assert _saved_archive_construction(metadata, (841, 841)) == result.construction
    _save_training_checkpoint(tmp_path, 1, tmp_path / "adapter_step0", sampler,
                              SimpleNamespace(state_dict=lambda: {}), hinge_frontier=result.reward)
    checkpoint = _load_training_checkpoint(tmp_path)
    restored = make_sampler(num_seeds=1, problem_name="hadamard")
    restored.load_state_dict(checkpoint["sampler"])
    best = restored.best_raw_state(maximize=True)
    assert best.construction == result.construction
    assert best.metrics == result.metrics
    assert checkpoint["hinge_frontier"] == REFERENCE_SCORE
    problem.export_solution(tmp_path, best)
    artifact = json.loads((tmp_path / "best_matrix.json").read_text())
    assert artifact["abs_determinant_exact"] == str(REFERENCE_DETERMINANT)
    assert artifact["matrix"] == reference.tolist()
    replay = run_code((tmp_path / "best_code.py").read_text(), "run_code", 10)
    assert replay["ok"] and problem.score(replay["value"], "").raw_score == REFERENCE_SCORE


@pytest.mark.parametrize("preset,diverse", [("hadamard", 0), ("hadamard_explore", 2)])
def test_config_uses_hinge_launcher_and_supports_remote_opt_in(monkeypatch, tmp_path, preset, diverse):
    from runtime import configuration, gpu_runtime

    config_path = ROOT / "configs" / f"{preset}.yaml"
    config = yaml.safe_load(config_path.read_text())
    validate_problem_config(config)
    assert "advantage_mode" not in config  # Like AC1/AC2, the launcher selects hinge.
    assert config["evaluation"] == {"local": True, "nibi": [], "vulcan": []}
    validate_problem_config({**config, "evaluation": {"local": False, "nibi": [123], "vulcan": []}})
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1")
    for key in ("TTT_SUPERVISOR_CONFIG_SNAPSHOT", "TTT_LOCAL_EVAL_CPU_IDS", "TTT_LAUNCH_ADVANTAGE_DEFAULT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TTT_LAUNCH_ADVANTAGE_DEFAULT", "hinge")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(64)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(gpu_runtime, "detect_attention_heads", lambda _: 64)
    monkeypatch.setattr(configuration, "local_checkpoint", lambda name, _: name)
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(config_path)])
    cfg, _ = configuration.load_config()
    assert cfg.advantage_mode == "hinge" and cfg.eval_cpus == 2
    assert (cfg.num_steps, cfg.groups_per_step, cfg.group_size, cfg.local_eval_workers) == (100, 8, 24, 60)
    assert cfg.context_short is True and cfg.hinge2_kappa_below == 0.7
    assert cfg.sandbox_timeout_s == config["sandbox_timeout_s"] and cfg.evaluation_backend == "local"
    assert cfg.rollout_prompt_revision.startswith(task.PROMPT_REVISION)
    assert getattr(cfg, "hadamard_diverse_parents", 0) == diverse
    assert ("feedback4-top5-v1-diverse2-v1" in cfg.rollout_prompt_revision) == bool(diverse)
    # Saved experimental settings survive resume even with the baseline YAML.
    (tmp_path / "config.json").write_text(json.dumps(vars(cfg)))
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(ROOT / "configs/hadamard.yaml"),
                                      "--resume", str(tmp_path)])
    resumed, _ = configuration.load_config()
    assert getattr(resumed, "hadamard_diverse_parents", 0) == diverse
    if not diverse:
        monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(ROOT / "configs/hadamard_explore.yaml"),
                                          "--resume", str(tmp_path)])
        with pytest.raises(ValueError, match="fresh Hadamard experiment"):
            configuration.load_config()


def test_experiment_is_hadamard_only_and_preserves_baseline_preset():
    baseline = yaml.safe_load((ROOT / "configs/hadamard.yaml").read_text())
    experiment = yaml.safe_load((ROOT / "configs/hadamard_explore.yaml").read_text())
    assert experiment.pop("hadamard_failure_feedback") is True
    assert experiment.pop("hadamard_diverse_parents") == 2
    assert experiment == baseline
    for problem in ("ac1", "ac2", "erdos", "circle_packing", "denoising", "optical_fiber"):
        for key, value in (("hadamard_failure_feedback", True), ("hadamard_diverse_parents", 2)):
            with pytest.raises(ValueError, match="not valid"):
                validate_problem_config({"problem": problem, key: value}, require_complete=False)
    for value in (-1, True, 2.5, 8):
        with pytest.raises(ValueError, match="hadamard_diverse_parents"):
            validate_problem_config({**baseline, "hadamard_diverse_parents": value})


def test_failure_feedback_uses_only_previous_completed_steps_and_freezes_on_resume(tmp_path):
    error = "run_failed: choice() got an unexpected keyword argument 'dtype'"
    for step in range(7):
        folder = tmp_path / f"step{step:02d}"
        folder.mkdir()
        (folder / f"step{step:02d}.summary.json").write_text(json.dumps(
            {"completed": step != 4, "planned_rollouts": 4}))
        for index in range(4):
            result = {"valid": index == 3, "failure_kind": "code", "msg": error if index < 2 else f"error step {step}"}
            (folder / f"step{step:02d}_group00_rollout{index:03d}.meta.json").write_text(json.dumps(result))
    baseline = get_problem("hadamard", {})
    assert baseline.prepare_step_feedback(tmp_path, 5) is None
    experiment = get_problem("hadamard", {"hadamard_failure_feedback": True})
    assert experiment.prepare_step_feedback(tmp_path, 0)["failure_patterns"] == {}
    payload = experiment.prepare_step_feedback(tmp_path, 5)
    assert payload["source_steps"] == [1, 2, 3]
    assert payload["total_trials"] == 12
    assert payload["failure_patterns"][error] == 0.5
    assert not any("step 0" in e or "step 4" in e or "step 5" in e for e in payload["failure_patterns"])
    parent = ParentContext(code=task.SEED_PROGRAM, raw_score=.14327485380116958)
    prompt = experiment.build_prompt(parent)[0]["content"]
    assert "[FAILURE PATTERNS] (common errors to avoid)" in prompt
    assert f"  - {error}: 50.0%" in prompt
    from prompts.task.hadamard_simpletes_templates import FAILURE_PATTERNS_TEMPLATE
    feedback = FAILURE_PATTERNS_TEMPLATE.format(failure_lines="\n".join(
        f"  - {e}: {f * 100:.1f}%" for e, f in payload["failure_patterns"].items()))
    assert prompt.replace(feedback, "") == baseline.build_prompt(parent)[0]["content"]
    # On resume the persisted inputs remain stable, even if source files move.
    shutil.rmtree(tmp_path / "step01")
    resumed = get_problem("hadamard", {"hadamard_failure_feedback": True})
    assert resumed.prepare_step_feedback(tmp_path, 5) == payload
    assert resumed.build_prompt(parent)[0]["content"] == prompt


def test_diverse_picker_retains_six_strong_and_two_new_structures(reference, tmp_path):
    from search.hadamard import correlation_signature
    from experiment_io import save_parent_selections
    from orchestrator import _parent_rollout_fields

    seeds = [SeedState(code=task.SEED_PROGRAM, value=.143, raw_score=.143,
                       construction=reference.ravel().tolist()) for _ in range(8)]
    baseline = make_sampler(num_seeds=8, problem_name="hadamard", seed_states=seeds)
    experiment = make_sampler(num_seeds=8, problem_name="hadamard", hadamard_diverse_parents=2)
    experiment.load_state_dict({**baseline.state_dict(), "hadamard_diverse_parents": 2})
    assert [s.id for s in experiment.sample_states(8)] == [s.id for s in baseline.sample_states(8)]
    rng = np.random.default_rng(123)
    states = []
    for index in range(12):
        matrix = reference.copy()
        matrix[index] *= -1
        states.append(State.make(10, .92, f"strong {index}", raw_score=.92, construction=matrix.ravel().tolist()))
    for index in range(2):
        matrix = rng.choice([-1, 1], size=(29, 29))
        states.append(State.make(index, .6 + index / 10, f"explore {index}", raw_score=.6 + index / 10,
                                 construction=matrix.ravel().tolist()))
    baseline._states.extend(states)
    experiment.load_state_dict({**baseline.state_dict(), "hadamard_diverse_parents": 2})
    expected_strong = baseline.sample_states(6)
    picks = experiment.sample_states(8)
    assert [s.id for s in picks[:6]] == [s.id for s in expected_strong]
    assert len({s.id for s in picks}) == 8
    assert {s.code for s in picks[6:]} == {"explore 0", "explore 1"}
    assert len({correlation_signature(s) for s in picks}) == 3
    assert [i["hadamard_parent_role"] for i in experiment.last_picks_info] == ["strong"] * 6 + ["diverse"] * 2
    restored = make_sampler(num_seeds=8, problem_name="hadamard", hadamard_diverse_parents=2)
    restored.load_state_dict(experiment.state_dict())
    assert [s.id for s in restored.sample_states(8)] == [s.id for s in picks]
    with pytest.raises(ValueError, match="diversity setting"):
        baseline.load_state_dict(experiment.state_dict())
    path = save_parent_selections(tmp_path, 11, type(experiment).__name__, picks, experiment.last_picks_info)
    records = json.loads(path.read_text())["parents"]
    assert records[6]["hadamard_parent_role"] == "diverse"
    assert records[6]["hadamard_new_correlation_signature"] is True
    assert _parent_rollout_fields(picks[6], experiment.last_picks_info[6], type(experiment).__name__)["hadamard_parent_role"] == "diverse"


def test_hadamard_workers_receive_four_cpu_groups(monkeypatch):
    from orchestrator import _evaluation_pool
    from runtime import configuration

    masks = threading.local()
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", "0,1,2,3,4,5,6,7")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(getattr(masks, "cpus", range(8))), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda _, cpus: setattr(masks, "cpus", set(cpus)), raising=False)
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *a, **k: [])
    cfg = SimpleNamespace(problem="hadamard", eval_cpus=4, reward_workers=1,
                          sandbox_timeout_s=350, generation_backend="hf")
    barrier = threading.Barrier(2)
    def evaluate(*args, **kwargs):
        barrier.wait(timeout=5)
        return frozenset(os.sched_getaffinity(0))
    admission = SimpleNamespace(reservation=lambda _: nullcontext())
    pool, execute, stats = _evaluation_pool(cfg, SimpleNamespace(compute_reward=evaluate),
                                           2, 0, SimpleNamespace(host_memory_admission=admission))
    with pool:
        futures = [pool.submit(execute, "candidate", ParentContext()) for _ in range(2)]
        assert {future.result() for future in futures} == {frozenset(range(4)), frozenset(range(4, 8))}
    assert stats["evaluation_cpu_count"] == 8 and stats["evaluation_workers"] == 2


def test_deployed_remote_worker_matches_local_score(reference, tmp_path):
    worker = tmp_path / "worker"
    for name, content in source_bundle().items():
        path = worker / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    directory = tmp_path / "request"
    directory.mkdir()
    payload = {"config": {"problem": "hadamard", "eval_cpus": 4,
                          "sandbox_timeout_s": 10, "eval_memory_mb": 20480},
               "response": matrix_response(reference), "parent": asdict(ParentContext()), "final_answer": None}
    (directory / "request.json").write_text(json.dumps({
        "id": "step0-group0-rollout0", "allocation": "123", "payload": payload, "digest": digest(payload)}))
    completed = subprocess.run([sys.executable, "-B", "-m", "evaluation.nibi_worker", "evaluate", str(directory)],
        cwd=worker, env={**os.environ, "PYTHONPATH": str(worker)}, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    outcome = json.loads((directory / "outcome.json").read_text())
    result = score_remote_execution(get_problem("hadamard", {}),
        RewardResult(**outcome["result"]), decode_output(outcome["output"]))
    assert result.valid and result.raw_score == REFERENCE_SCORE
    assert result.construction == reference.ravel().tolist()
    assert result.metrics["abs_determinant_exact"] == str(REFERENCE_DETERMINANT)


def test_launcher_selects_only_hadamard_hinge(tmp_path):
    launcher = tmp_path / "run-commands/hadamard/hinge.sh"
    launcher.parent.mkdir(parents=True)
    shutil.copy2(ROOT / "run-commands/hadamard/hinge.sh", launcher)
    fake = tmp_path / "bin/python3"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    env = {**os.environ, "PATH": str(fake.parent) + os.pathsep + os.environ["PATH"]}
    env.pop("TTT_CONFIG", None)
    args = subprocess.check_output(["sh", str(launcher), "--num-steps", "2"], env=env, text=True).splitlines()
    assert args[args.index("--config") + 1] == "configs/hadamard.yaml"
    assert args[args.index("--advantage-mode") + 1] == "hinge"
    assert args[-2:] == ["--num-steps", "2"]


def test_experimental_b300_launcher_forwards_presets_and_overrides(tmp_path):
    directory = tmp_path / "run-commands/hadamard"
    directory.mkdir(parents=True)
    for name in ("hinge-explore-b300.sh", "hinge-b300.sh", "hinge.sh"):
        shutil.copy2(ROOT / "run-commands/hadamard" / name, directory / name)
    fake = tmp_path / "bin/python3"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$AVAILABLE_GPUS" "$@"\n')
    fake.chmod(0o755)
    env = {**os.environ, "PATH": str(fake.parent) + os.pathsep + os.environ["PATH"]}
    for key in ("TTT_CONFIG", "AVAILABLE_GPUS"):
        env.pop(key, None)
    args = subprocess.check_output(["sh", str(directory / "hinge-explore-b300.sh"),
                                    "--num-steps", "2"], env=env, text=True).splitlines()
    assert args[0] == "0,1"
    assert args[args.index("--config") + 1] == "configs/hadamard_explore.yaml"
    assert args[args.index("--hardware-profile") + 1] == "B300_full_ram"
    assert args[args.index("--coder-model-name") + 1] == "/home/mhm/models/gpt-oss-120b"
    assert args[args.index("--advantage-mode") + 1] == "hinge"
    assert args[-2:] == ["--num-steps", "2"]
