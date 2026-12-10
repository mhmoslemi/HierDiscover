"""Hinge2 label behavior, configuration, and the CPU training/artifact path."""

import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from config_validation import validate_problem_config
from training.hinge import hinge_advantages


ROOT = Path(__file__).resolve().parents[1]


def test_hinge2_preserves_nonpositive_and_scales_positive_advantages():
    rewards = np.arange(11, dtype=float)
    original = np.array([-1., -.2, 0., .2, .2, .2, .2, .2, -.5, -.8, -1.])
    result = hinge_advantages(rewards, np.ones(11, bool), original, 5., mode="hinge2")
    np.testing.assert_array_equal(result[original <= 0], original[original <= 0])
    assert np.all(result[original > 0] > 0)
    assert result[3] == pytest.approx(.2 * math.exp(-math.tanh(1)))
    assert result[5] == original[5]
    assert result[7] == pytest.approx(.2 * math.exp(.25 * math.tanh(1)))
    assert original[3] == original[7] == .2


@pytest.mark.parametrize("above,below", [(0., 1.), (.25, 0.), (0., 0.)])
def test_kappas_control_their_own_side(above, below):
    rewards = np.arange(11, dtype=float)
    original = np.full(11, .2)
    result = hinge_advantages(rewards, np.ones(11, bool), original, 5.,
                              mode="hinge2", kappa_above=above, kappa_below=below)
    if above == 0:
        np.testing.assert_array_equal(result[5:], original[5:])
    else:
        assert np.all(result[6:] > original[6:])
    if below == 0:
        np.testing.assert_array_equal(result[:5], original[:5])
    else:
        assert np.all((result[:5] > 0) & (result[:5] < original[:5]))


def test_no_frontier_zero_spread_and_invalid_rollouts():
    original = np.array([-.4, 0., .2])
    np.testing.assert_array_equal(
        hinge_advantages([1, 1, 1], [True]*3, original, None, mode="hinge2"), original)
    np.testing.assert_array_equal(
        hinge_advantages([1, 1, 1], [True]*3, original, 1., mode="hinge2"), original)
    np.testing.assert_array_equal(
        hinge_advantages([np.nan, np.nan], [False]*2, [-1., 0.], 1., mode="hinge2"), [-1., 0.])
    assert hinge_advantages([], [], [], 1., mode="hinge2").size == 0


@pytest.mark.parametrize("key", ["kappa_above", "kappa_below"])
@pytest.mark.parametrize("value", [-1., math.inf, math.nan])
def test_hinge2_rejects_invalid_strengths(key, value):
    with pytest.raises(ValueError, match=key):
        hinge_advantages([1.], [True], [.2], 1., mode="hinge2", **{key:value})


def test_all_presets_expose_valid_hinge2_settings():
    for path in (ROOT / "configs").glob("*.yaml"):
        data = yaml.safe_load(path.read_text())
        assert data["hinge2_kappa_above"] == .25, path
        assert data["hinge2_kappa_below"] == 1., path
        validate_problem_config(dict(data, advantage_mode="hinge2"), source=path)


@pytest.fixture
def config_loader(monkeypatch, tmp_path):
    from runtime import configuration, gpu_runtime

    data = yaml.safe_load((ROOT / "configs/ac2.yaml").read_text())
    path = tmp_path / "launch.yaml"
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    for key in ("TTT_SUPERVISOR_CONFIG_SNAPSHOT", "TTT_LOCAL_EVAL_CPU_IDS", "TTT_LAUNCH_ADVANTAGE_DEFAULT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(128)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})

    def load(*args):
        path.write_text(yaml.safe_dump(data))
        monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(path), *args])
        return configuration.load_config()

    return data, load


@pytest.mark.parametrize("key", ["hinge2_kappa_above", "hinge2_kappa_below"])
@pytest.mark.parametrize("value", [-1., math.inf, math.nan, True])
def test_yaml_rejects_invalid_kappas(key, value):
    data = yaml.safe_load((ROOT / "configs/ac2.yaml").read_text())
    data[key] = value
    with pytest.raises(ValueError, match=key):
        validate_problem_config(data)


def test_cli_and_resume_preserve_saved_kappas(config_loader, tmp_path):
    from experiment_io import make_experiment_dir

    data, load = config_loader
    cfg, merged = load("--advantage-mode", "hinge2", "--hinge2-kappa-above", "0.4",
                       "--hinge2-kappa-below", "0.8")
    run = make_experiment_dir(cfg, root=tmp_path / "runs", config_dict=merged)
    assert "-hinge2-" in run.name
    assert json.loads((run / "config.json").read_text())["hinge2_kappa_above"] == .4
    data.update(hinge2_kappa_above=.1, hinge2_kappa_below=.2)
    restored, _ = load("--resume", str(run))
    assert (restored.advantage_mode, restored.hinge2_kappa_above, restored.hinge2_kappa_below) == ("hinge2", .4, .8)
    with pytest.raises(ValueError, match="saved advantage mode"):
        load("--resume", str(run), "--advantage-mode", "hinge")


@pytest.mark.parametrize("flag,value", [("--hinge2-kappa-above", "nan"), ("--hinge2-kappa-below", "-1")])
def test_cli_rejects_invalid_kappas(config_loader, flag, value):
    _, load = config_loader
    with pytest.raises(ValueError, match="finite and nonnegative"):
        load("--advantage-mode", "hinge2", flag, value)


def test_older_yaml_can_still_select_original_hinge(config_loader):
    data, load = config_loader
    del data["hinge2_kappa_above"], data["hinge2_kappa_below"]
    cfg, _ = load("--advantage-mode", "hinge")
    assert cfg.advantage_mode == "hinge"
    assert (cfg.hinge2_kappa_above, cfg.hinge2_kappa_below) == (.25, 1.)


def test_checkpoint_preserves_frontier_and_next_batch(tmp_path):
    from orchestrator import _prepare_hinge_batch, _save_training_checkpoint, _load_training_checkpoint
    from problems.base import RewardResult

    cfg = SimpleNamespace(advantage_mode="hinge2", hinge2_kappa_above=.25, hinge2_kappa_below=1.)
    group = {0: [RewardResult(reward=r, valid=True) for r in (1., 2., 3.)]}
    _, frontier = _prepare_hinge_batch(group, None, cfg)
    state = SimpleNamespace(state_dict=lambda: {})
    _save_training_checkpoint(tmp_path, 1, "adapter_step000", state, state, hinge_frontier=frontier)
    payload = _load_training_checkpoint(tmp_path)
    assert payload["hinge_frontier"] == 3.
    direct, _ = _prepare_hinge_batch(group, frontier, cfg)
    restored, _ = _prepare_hinge_batch(group, payload["hinge_frontier"], cfg)
    np.testing.assert_array_equal(restored[0][2], direct[0][2])


@pytest.mark.parametrize("frontier", [None, 1.5, 4.])
def test_training_receives_and_saves_hinge2_labels(monkeypatch, tmp_path, frontier):
    import orchestrator
    from analysis.plot_advantages import load_run, available_series
    from problems.base import RewardResult, SeedState
    from search.sampler import make_sampler
    from training.trainers import compute_group_advantages, importance_sampling_loss

    settings = yaml.safe_load((ROOT / "configs/circle_packing.yaml").read_text())
    settings.update(groups_per_step=1, group_size=4, num_seed_states=1,
                    no_train=False, generation_backend="hf", evaluation_backend="local",
                    evaluation_gpu_id=None, os_scheduled_cpu_evaluation=True,
                    advantage_mode="hinge2", hinge2_kappa_above=.4, hinge2_kappa_below=.8,
                    context_short=False, max_new_tokens=100, max_seq_length=1000)
    cfg = SimpleNamespace(**settings)
    rewards = [0., 1., 2., 3.]
    texts = [f"```python\nresult = {i}\n```" for i in range(4)]
    problem = SimpleNamespace(
        name="hinge2_fixture", maximize=True, metric_name="score", target=10., fail_score=0.,
        build_prompt=lambda parent: [{"role":"user", "content":"Generate a candidate."}],
        compute_reward=lambda text, *args, **kwargs: RewardResult(
            reward=rewards[texts.index(text)], raw_score=rewards[texts.index(text)],
            valid=True, parsed=True, ran=True, code=text))
    sampler = make_sampler(problem_name=problem.name,
                           seed_states=[SeedState(code="seed", value=0., raw_score=0.)],
                           num_seeds=1, seed_timestep=-1, max_buffer_size=20)
    monkeypatch.setattr(orchestrator, "generate_prompt_jobs", lambda *args, **kwargs:
                        iter([(0, [(text, [11, 12]) for text in texts])]))

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]))

    captured = []
    def train(examples, *args):
        captured.extend(examples)
        return {"training_seconds":0.}

    (tmp_path / "config.json").write_text(json.dumps(settings))
    stats = orchestrator.train_step(
        SimpleNamespace(set_inference_mode=lambda: None), SimpleNamespace(device="cpu"),
        Tokenizer(), sampler, None, 0, cfg, tmp_path, problem,
        parallel_trainer=SimpleNamespace(train_policy=train), hinge_frontier=frontier)
    original, beta = compute_group_advantages(np.array(rewards))
    expected = hinge_advantages(rewards, [True]*4, original, frontier,
                                mode="hinge2", kappa_above=.4, kappa_below=.8)
    np.testing.assert_array_equal([row["advantage"] for row in captured], expected)
    metas = [json.loads(p.read_text()) for p in sorted((tmp_path / "step00").glob("*.meta.json"))]
    assert all(m["advantage_mode"] == "hinge2" and m["ttt_adaptive_beta"] == beta for m in metas)
    np.testing.assert_array_equal([m["ttt_advantage"] for m in metas], original)
    np.testing.assert_array_equal([m["advantage"] for m in metas], expected)
    assert stats["hinge_frontier_after"] == max(frontier or 0., 3.)
    assert (stats["hinge2_kappa_above"], stats["hinge2_kappa_below"]) == (.4, .8)
    for label in expected:
        current = torch.zeros(2, requires_grad=True)
        loss, _ = importance_sampling_loss(current, {
            "advantage":label, "old_policy_logprobs":torch.zeros(2)}, kl_coef=0.)
        loss.backward()
        torch.testing.assert_close(current.grad, torch.full((2,), -float(label)))
    stats.update(step=0, completed=True)
    (tmp_path / "step00/step00.summary.json").write_text(json.dumps(stats))
    # A later launch's config must not change the plotted step's kappas.
    (tmp_path / "config.json").write_text(json.dumps(dict(settings, hinge2_kappa_above=9.)))
    _, steps, skipped = load_run(tmp_path)
    assert not skipped and steps[0]["hinge2_kappa_above"] == .4
    assert available_series(steps.values())[-1][-1] == "Hinge2"
    from analysis.plot_hinge import fig_hinge
    fig_hinge(steps, 0, .7, [], tmp_path / "plots")
    assert (tmp_path / "plots/hinge2.png").stat().st_size > 0
