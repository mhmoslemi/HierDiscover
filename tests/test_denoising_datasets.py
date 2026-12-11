"""Dataset choice must change the data and baselines, not the training objective."""

import ast
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from config_validation import validate_problem_config
from examples.denoising import source
from problems.base import ParentContext
from problems.denoising import Denoising


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def datasets(tmp_path, monkeypatch):
    from evaluation import denoising_reporting

    metadata = {}
    for name, perfect, mse in (("pbmc", 0.04, 0.2), ("tabula", 0.02, 0.15)):
        directory = tmp_path / name
        directory.mkdir()
        np.save(directory / "train.npy", np.ones((2, 2)))
        np.save(directory / "test.npy", np.array([[mse, perfect + 0.005], [0.0, 0.0]]))
        metadata[name] = {"baseline": {
            "mse_none": 0.3, "mse_perfect": 0.0,
            "poisson_none": 0.3, "poisson_perfect": perfect,
        }}
    monkeypatch.setattr(denoising_reporting, "REPORT_DATA_DIR", tmp_path)
    monkeypatch.setattr(denoising_reporting, "prepared_datasets", lambda: metadata)
    return metadata


@pytest.mark.parametrize("dataset", ["ttt", "pbmc", "tabula"])
def test_yaml_accepts_each_dataset(dataset):
    preset = yaml.safe_load((ROOT / "configs/denoising.yaml").read_text())
    validate_problem_config(preset | {"dataset": dataset})
    assert preset["target"] is None


@pytest.mark.parametrize("dataset", ["pancreas", "PBMC", "other", None, True, []])
def test_unknown_dataset_is_rejected(dataset):
    with pytest.raises(ValueError, match="dataset"):
        validate_problem_config({"problem": "denoising", "dataset": dataset}, require_complete=False)
    with pytest.raises(ValueError, match="dataset"):
        Denoising({"dataset": dataset})


def test_dataset_is_only_a_denoising_setting():
    with pytest.raises(ValueError, match="dataset is not valid"):
        validate_problem_config({"problem": "erdos", "dataset": "pbmc"}, require_complete=False)


@pytest.fixture
def local_training_hardware(monkeypatch):
    from runtime import configuration, gpu_runtime

    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", ",".join(map(str, range(200))))
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(200)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *args, **kwargs: [])
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})


@pytest.mark.parametrize("dataset", ["ttt", "pbmc", "tabula"])
def test_dataset_survives_full_configuration_resolution(monkeypatch, tmp_path, local_training_hardware, dataset):
    from runtime import configuration

    preset = yaml.safe_load((ROOT / "configs/denoising.yaml").read_text())
    path = tmp_path / "denoising.yaml"
    path.write_text(yaml.safe_dump(preset | {"dataset": dataset}))
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(path)])
    resolved, saved_config = configuration.load_config()
    assert resolved.dataset == saved_config["dataset"] == dataset
    assert Denoising(saved_config).dataset == dataset


def test_tabula_resume_uses_launch_worker_count(monkeypatch, tmp_path, local_training_hardware):
    from runtime import configuration

    saved = {"problem": "denoising", "dataset": "tabula", "coder_model_name": "openai/gpt-oss-120b",
             "local_eval_workers": 80}
    (tmp_path / "config.json").write_text(json.dumps(saved))
    preset = ROOT / "configs/denoising.yaml"
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(preset), "--resume", str(tmp_path)])
    resolved, _ = configuration.load_config()
    assert resolved.dataset == "tabula" and resolved.local_eval_workers == 40


def test_omitted_dataset_keeps_the_original_task():
    old = Denoising({})
    explicit = Denoising({"dataset": "ttt", "target": None})
    assert old.build_prompt(ParentContext()) == explicit.build_prompt(ParentContext())
    assert old.preprocess(source.MAGIC_FUNC, ParentContext()) == explicit.preprocess(source.MAGIC_FUNC, ParentContext())
    assert old.seed_states() == explicit.seed_states()
    assert old.target == explicit.target == 0.2316
    for metrics in ((0.2, 0.035), (0.2, 0.1), (0.2, 0.01)):
        assert old.score(metrics, "") == explicit.score(metrics, "")


@pytest.mark.parametrize("dataset,label", [("pbmc", "PBMC"), ("tabula", "Tabula Muris Senis Lung")])
def test_prompt_uses_selected_dataset_and_poisson_gate(datasets, dataset, label):
    problem = Denoising({"dataset": dataset})
    prompt = problem.build_prompt(ParentContext(raw_score=0.2, poisson=0.045))[0]["content"]
    baseline = datasets[dataset]["baseline"]
    assert f"Optimization dataset: **{label}**" in prompt
    assert f"({baseline['poisson_none']} - {baseline['poisson_perfect']})" in prompt
    assert "poisson_norm < 0.97" in prompt
    assert "MSE: 0.200000, Poisson: 0.045000" in prompt
    assert "0.257575" not in prompt and "MAGIC baseline achieves" not in prompt


@pytest.mark.parametrize("dataset", ["pbmc", "tabula"])
def test_reward_is_reciprocal_mse_subject_to_selected_poisson_gate(datasets, dataset):
    problem = Denoising({"dataset": dataset})
    baseline = datasets[dataset]["baseline"]
    perfect, worst = baseline["poisson_perfect"], baseline["poisson_none"]
    threshold = worst - 0.97 * (worst - perfect)
    valid = problem.score((0.2, threshold - 1e-6), "")
    assert valid.valid and valid.raw_score == 0.2
    assert valid.reward == 5.0
    assert valid.metrics["mse_normalized"] == pytest.approx(1 / 3)
    assert valid.metrics["poisson_normalized"] > 0.97
    for poisson in (threshold + 1e-6, perfect - 1e-6, np.nan):
        rejected = problem.score((0.2, poisson), "")
        assert not rejected.valid and rejected.reward == 0.0
    # A Poisson improvement alone does not increase the reward after passing.
    assert problem.score((0.2, perfect), "").reward == valid.reward
    assert problem.score((0.1, threshold - 1e-6), "").reward == 10.0


def test_same_metrics_can_pass_one_dataset_and_fail_the_other(datasets):
    assert Denoising({"dataset": "pbmc"}).score((0.2, 0.045), "").valid
    assert not Denoising({"dataset": "tabula"}).score((0.2, 0.045), "").valid
    assert Denoising({"dataset": "tabula"}).score((0.2, 0.025), "").valid
    assert not Denoising({"dataset": "pbmc"}).score((0.2, 0.025), "").valid


@pytest.mark.parametrize("dataset,expected_mse,expected_poisson", [("pbmc", 0.2, 0.045), ("tabula", 0.15, 0.025)])
def test_generated_program_reads_selected_data_and_seeds_candidate(
        datasets, monkeypatch, dataset, expected_mse, expected_poisson):
    # Only the metric arithmetic is substituted; execute the generated loader,
    # candidate, output validation, wrapper and reward against actual .npy files.
    monkeypatch.setattr(source, "EVALUATE_MSE_FUNC", "def evaluate_mse(test, output): return float(test[0, 0])")
    monkeypatch.setattr(source, "EVALUATE_POISSON_FUNC", "def evaluate_poisson(train, test, output): return float(test[0, 1])")
    problem = Denoising({"dataset": dataset, "eval_seed": 17})
    code = '''def magic_denoise(X, **kwargs):
    assert kwargs == {"random_state": 17}
    assert X.shape == (2, 2)
    return X * 0.5
'''
    program = ast.parse(problem.preprocess(code, ParentContext()))
    program.body = [n for n in program.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    namespace = {"np": np}
    exec(compile(program, "<dataset evaluator>", "exec"), namespace)
    metrics = namespace["run_denoising"]()
    assert metrics == pytest.approx((expected_mse, expected_poisson))
    result = problem.score(metrics, "")
    assert result.valid and result.reward == pytest.approx(1 / expected_mse)
    assert "load_pancreas" not in ast.unparse(program)


@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan, 5.0])
def test_dataset_driver_keeps_pancreas_output_rejections(datasets, tmp_path, value):
    namespace = {"np": np}
    exec(source.RUN_DATASET_DENOISING_EVAL_FUNC, namespace)
    output = namespace["run_dataset_denoising_eval"](
        lambda X, **kwargs: np.full_like(X, value), tmp_path / "pbmc")
    assert output == (np.inf, np.inf)


@pytest.mark.parametrize("dataset", ["pbmc", "tabula"])
def test_seed_metrics_and_target_are_measured_once_for_selected_dataset(datasets, monkeypatch, dataset):
    from evaluation import sandbox

    calls = []
    def run(code, entrypoint, timeout, **kwargs):
        calls.append(code)
        assert f"/{dataset}'" in code
        assert kwargs["python_executable"] == "/test/python"
        return {"ok": True, "value": (0.17, 0.06)}
    monkeypatch.setattr(sandbox, "run_code", run)
    problem = Denoising({"dataset": dataset, "target": None, "num_seed_states": 3, "eval_python": "/test/python"})
    seeds = problem.seed_states()
    assert problem.seed_states() == seeds
    assert len(calls) == 1 and len(seeds) == 3
    assert problem.target == 0.17
    assert all((s.raw_score, s.poisson, s.value) == (0.17, 0.06, 0.24) for s in seeds)


def test_explicit_target_is_preserved(datasets, monkeypatch):
    monkeypatch.setattr("evaluation.sandbox.run_code", lambda *args, **kwargs: {"ok": True, "value": (0.17, 0.045)})
    problem = Denoising({"dataset": "pbmc", "target": 0.12})
    problem.seed_states()
    assert problem.target == 0.12


@pytest.mark.parametrize("dataset", ["pbmc", "tabula"])
def test_search_and_best_selection_still_prefer_lower_mse(datasets, dataset):
    from search.sampler import State, make_sampler

    problem = Denoising({"dataset": dataset})
    perfect = problem.baseline["perfect_poisson"]
    worse = problem.score((0.2, perfect), "")
    better = problem.score((0.1, perfect + 0.001), "")
    sampler = make_sampler(problem_name="denoising", num_seeds=1)
    states = [State.make(0, r.reward, str(r.raw_score), raw_score=r.raw_score) for r in (worse, better)]
    assert sampler._search_value(states[1]) > sampler._search_value(states[0])
    sampler._record_raw_states(states)
    assert sampler.best_raw_state(maximize=problem.maximize) == states[1]


@pytest.mark.parametrize("saved_dataset,selected,expected", [
    (None, None, "ttt"), (None, "ttt", "ttt"), ("pbmc", "pbmc", "pbmc"),
    ("tabula", "tabula", "tabula"), ("pbmc", None, "pbmc"),
])
def test_resume_preserves_dataset_identity(monkeypatch, tmp_path, saved_dataset, selected, expected):
    from runtime import configuration

    preset = yaml.safe_load((ROOT / "configs/denoising.yaml").read_text())
    preset.pop("dataset")
    if selected is not None:
        preset["dataset"] = selected
    path = tmp_path / "denoising.yaml"
    path.write_text(yaml.safe_dump(preset))
    run = tmp_path / "run"
    run.mkdir()
    saved = {"problem": "denoising", "coder_model_name": "openai/gpt-oss-120b"}
    if saved_dataset is not None:
        saved["dataset"] = saved_dataset
    (run / "config.json").write_text(json.dumps(saved))
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(path), "--resume", str(run)])
    class Resolved(Exception):
        pass
    def capture(merged, *args, **kwargs):
        assert merged["dataset"] == expected
        raise Resolved
    monkeypatch.setattr(configuration, "restore_hardware_settings", capture)
    with pytest.raises(Resolved):
        configuration.load_config()


@pytest.mark.parametrize("saved_dataset,selected", [(None, "pbmc"), ("ttt", "tabula"), ("pbmc", "tabula"), ("tabula", "ttt")])
def test_resume_rejects_dataset_change(monkeypatch, tmp_path, saved_dataset, selected):
    from runtime import configuration

    path = tmp_path / "denoising.yaml"
    path.write_text(yaml.safe_dump({"problem": "denoising", "dataset": selected}))
    run = tmp_path / "run"
    run.mkdir()
    saved = {"problem": "denoising"}
    if saved_dataset is not None:
        saved["dataset"] = saved_dataset
    (run / "config.json").write_text(json.dumps(saved))
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(path), "--resume", str(run)])
    with pytest.raises(ValueError, match="Cannot change the denoising dataset"):
        configuration.load_config()
