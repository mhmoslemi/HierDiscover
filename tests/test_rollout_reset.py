"""Rollout reset timing, checkpoint retention, and sampled-token likelihoods."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

import orchestrator
from config_validation import DEFAULT_RESET_THRESHOLD, validate_problem_config
from training.rollout_policy import RolloutResetState


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("maximize", [True, False])
def test_four_step_gain_and_promotion_timing(maximize):
    state = RolloutResetState("adapter_initial")
    stats = dict(valid_fraction=1., fast_trained_examples_per_gpu=[1], result_maximize=maximize)
    direction = 1 if maximize else -1
    # Exactly 1/2500 over the first four steps. Equality does not reset.
    scores = [2500, 2500, 2500, 2500, 2500 + direction] + [2500 + direction] * 8
    promotions = []
    for step, score in enumerate(scores):
        stats["best_seen_raw_score"] = score
        learner = f"adapter_step{step:03d}"
        for skipped in [dict(valid_fraction=0.), dict(fast_trained_examples_per_gpu=[0]),
                        dict(best_seen_raw_score=None)]:
            assert state.after_update(stats | skipped, learner, DEFAULT_RESET_THRESHOLD) == (state, None)
        new, gain = state.after_update(stats, learner, DEFAULT_RESET_THRESHOLD)
        if step < 4:
            assert gain is None
        if step == 4:
            assert gain == DEFAULT_RESET_THRESHOLD
        if new.adapter_dir != state.adapter_dir:
            assert new.adapter_dir == learner
            promotions.append(step)
        state = new
    assert promotions == [8, 12]


def test_checkpoint_and_pruning_keep_the_sampler_and_learner(tmp_path):
    for name in ("adapter_initial", "adapter_step004", "adapter_step006", "adapter_step007"):
        (tmp_path / name).mkdir()
    learner = tmp_path / "adapter_step007"
    frozen = RolloutResetState("adapter_step004", (2., 2., 2., 2.))
    empty = SimpleNamespace(state_dict=lambda: {})
    orchestrator._save_training_checkpoint(tmp_path, 8, learner, empty, empty, rollout_reset=frozen)
    restored = orchestrator._load_training_checkpoint(tmp_path)
    assert restored["adapter_dir"] == learner.name
    state = RolloutResetState(**restored["rollout_reset"])
    assert state == frozen
    keep = orchestrator._live_adapter_snapshots(tmp_path, learner, state)
    assert set(orchestrator._prune_adapter_snapshots(tmp_path, keep)) == {"adapter_initial", "adapter_step006"}
    stats = dict(valid_fraction=1., best_seen_raw_score=2., result_maximize=True,
                 fast_trained_examples_per_gpu=[1])
    assert state.after_update(stats, "adapter_step008", DEFAULT_RESET_THRESHOLD) == (
        RolloutResetState("adapter_step008", (2.,)), 0.)
    (tmp_path / frozen.adapter_dir).rmdir()
    with pytest.raises(FileNotFoundError, match="Frozen rollout adapter"):
        orchestrator._load_training_checkpoint(tmp_path)


def test_presets_and_reset_validation():
    for path in (ROOT / "configs").glob("*.yaml"):
        data = yaml.safe_load(path.read_text())
        assert data["reset"] is False and data["reset_threshold"] == 4e-4
        validate_problem_config(dict(data, reset=True), source=path)
    for invalid in [dict(reset="false"), dict(reset_threshold=True), dict(reset_threshold=0),
                    dict(reset_threshold=float("nan")), dict(reset_threshold=float("inf"))]:
        with pytest.raises(ValueError, match="reset"):
            validate_problem_config(data | invalid)


@pytest.mark.parametrize("launch_reset,saved,expected", [
    (True, None, True),
    (True, {}, False),
    (False, {"reset": True, "reset_threshold": 5e-5}, True),
])
def test_fresh_and_resumed_settings(monkeypatch, tmp_path, launch_reset, saved, expected):
    from runtime import configuration, gpu_runtime

    cfg = yaml.safe_load((ROOT / "configs/ac2.yaml").read_text())
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(cfg | {"reset": launch_reset}))
    argv = ["orchestrator.py", "--config", str(path)]
    if saved is not None:
        del cfg["reset"], cfg["reset_threshold"]
        (tmp_path / "config.json").write_text(json.dumps(cfg | saved))
        argv += ["--resume", str(tmp_path)]
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    for key in ("TTT_SUPERVISOR_CONFIG_SNAPSHOT", "TTT_LOCAL_EVAL_CPU_IDS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(128)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", argv)
    resolved, _ = configuration.load_config()
    assert resolved.reset is expected
    assert resolved.reset_threshold == (saved or {}).get("reset_threshold", DEFAULT_RESET_THRESHOLD)


@pytest.mark.parametrize("reset", [False, True])
def test_vllm_supplies_behavior_scores_and_rejects_mixed_resume(tmp_path, reset):
    from experiment_io import load_rollout_logprobs
    from problems.base import RewardResult, SeedState
    from search.sampler import make_sampler
    from training.trainers import _initialize_behavior_logprobs, importance_sampling_loss

    cfg = SimpleNamespace(**(yaml.safe_load((ROOT / "configs/circle_packing.yaml").read_text()) | dict(
        reset=reset, no_train=False, groups_per_step=1, group_size=2, num_seed_states=1,
        evaluation_backend="local", evaluation_gpu_id=None, evaluation_shares_generation=False,
        os_scheduled_cpu_evaluation=True, generation_backend="vllm", advantage_mode="hinge",
        context_short=False, max_new_tokens=100, max_seq_length=1000)))
    frozen = tmp_path / "adapter_step004"
    frozen.mkdir()
    texts = ["```python\nx = 0\n```", "```python\nx = 1\n```"]
    behavior = [[-1., -2.], [-3., -4.]]
    def generate(**kwargs):
        expected = frozen if reset else tmp_path / "adapter_step000"
        assert kwargs["adapter_path"] == str(expected) and kwargs["return_logprobs"]
        yield 0, [(text, [11, 12], lp) for text, lp in zip(texts, behavior)]

    pool = SimpleNamespace(iter_group_jobs=generate, score_token_logprobs=lambda pairs, **kw: [[-5., -6.]] * len(pairs))
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]) if kwargs else [1, 2])

    problem = SimpleNamespace(name="reset_fixture", maximize=True, metric_name="score", target=2.,
                              fail_score=0., build_prompt=lambda parent: [{"role":"user", "content":"Generate."}],
                              compute_reward=lambda text, *a, **kw: RewardResult(
                                  reward=float(texts.index(text)), raw_score=float(texts.index(text)),
                                  valid=True, parsed=True, ran=True, code=text))
    def sampler():
        return make_sampler(problem_name=problem.name, num_seeds=1, seed_timestep=-1,
                            seed_states=[SeedState(code="seed", value=0., raw_score=0.)])

    def train(examples, *args):
        assert len(examples) == 2 and not _initialize_behavior_logprobs(examples)
        for ex, lp in zip(examples, behavior):
            torch.testing.assert_close(ex["old_policy_logprobs"], torch.tensor(lp))
            torch.testing.assert_close(ex["reference_logprobs"], torch.tensor([-5., -6.]))
            _, metrics = importance_sampling_loss(torch.tensor(lp) + 0.5, ex, cfg.kl_penalty_coef)
            assert metrics["ratio"] == pytest.approx(1.64872127)
        return {"fast_trained_examples_per_gpu": [len(examples)]}

    trainer = SimpleNamespace(train_policy=train)
    (tmp_path / "config.json").write_text(json.dumps(vars(cfg)))
    args = dict(gen_pool=pool, parallel_trainer=trainer, sampling_adapter_path=frozen)
    model = SimpleNamespace(device="cpu", save_pretrained=lambda path: Path(path).mkdir(exist_ok=True))
    stats = orchestrator.train_step(None, model, Tokenizer(), sampler(), None, 0, cfg, tmp_path, problem, **args)
    assert stats["fast_trained_examples_per_gpu"] == [2]
    rows = []
    for file, lp in zip(sorted((tmp_path / "step00").glob("*.meta.json")), behavior):
        meta = json.loads(file.read_text())
        assert meta.get("rollout_adapter") == (frozen.name if reset else None)
        assert load_rollout_logprobs(file.with_suffix("").with_suffix(".behavior_logprobs.zlib")) == lp
        rows.append({"meta": meta})
    assert len(rows) == 2
    rows[0]["meta"]["rollout_adapter"] = "adapter_initial"
    with pytest.raises(RuntimeError, match="different sampling policy"):
        orchestrator.train_step(None, model, Tokenizer(), sampler(), None, 0, cfg, tmp_path, problem,
                                pending_artifacts=rows, **args)
