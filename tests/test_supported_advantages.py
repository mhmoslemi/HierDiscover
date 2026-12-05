"""Parity with test-time-training/discover at 6c40e82dab9d5de7416ac873ad5cd3106084aaed."""

import numpy as np
import pytest

from training import advantage


@pytest.mark.parametrize("rewards,expected,beta", [
    ([0., 1., 2., 3.], [-0.9696331024169922, -0.8666980266571045,
                        -0.338700532913208, 8.865418434143066], None),
    ([0., 0., 1., 1.], [-1., -1., 2., 2.], None),
    ([2., 2.00000001, 2.00000002, 2.00000003], [0.] * 4, 1048576.),
    ([0.] * 8, [0.] * 8, 1048576.),
    ([2.], [0.], 0.),
])
def test_entropic_matches_upstream_float32(rewards, expected, beta):
    actual, actual_beta = advantage.entropic_adaptive_advantages(np.array(rewards))
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, np.array(expected, dtype=np.float32))
    if beta is not None:
        assert actual_beta == beta


@pytest.mark.parametrize("groups,expected", [
    ({0: [0., 0.], 1: [0., 1.], 2: [2., 2.]}, {1}),
    ({0: [0., 0.], 1: [2., 2.]}, {0}),
    ({0: [2., 2. + 1e-8], 1: [0., 0.]}, {0}),
    ({0: [2., 2. + 1e-14], 1: [0., 0.]}, {0}),
    ({0: [2.], 1: [3.]}, {0}),
    ({}, set()),
])
def test_constant_group_filter_uses_raw_rewards_and_first_group_fallback(groups, expected):
    assert advantage.nonconstant_reward_group_ids(groups) == expected


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("path", ["entropic", "entropic-fallback", "hinge"])
@pytest.mark.parametrize("rewards,retained", [
    ([[0., 0.], [1., 2.], [3., 3.]], {1}),
    ([[0., 0.], [2., 2.], [3., 3.]], {0}),
    ([[0., 0.], [2., 2. + 1e-8], [3., 3.]], {1}),
    ([[0., 1.], [2., 2.], [2., 3.]], {0, 2}),
])
def test_train_step_filters_before_kl_and_both_training_paths(tmp_path, path, rewards, retained, restored):
    from copy import deepcopy
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    import yaml

    from orchestrator import train_step
    from problems.ac_inequalities import ACInequalities
    from problems.base import RewardResult, SeedState
    from search.sampler import PUCTSampler

    values = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/ac2.yaml").read_text())
    values.update(groups_per_step=3, group_size=2, no_train=False, evaluation_gpu_id=None,
                  evaluation_backend="local", evaluation_shares_generation=False,
                  os_scheduled_cpu_evaluation=True, cpu_pool_eval=True, isolate_eval=False,
                  generation_backend="vllm", max_new_tokens=20, max_saved_construction=0,
                  advantage_mode="hinge" if path == "hinge" else "entropic", kl_penalty_coef=0.1)
    cfg = SimpleNamespace(**values)
    problem = ACInequalities(values)
    sampler = PUCTSampler(3, seed_states=[SeedState(value=0., raw_score=0.) for _ in range(3)])
    checkpoint = deepcopy(sampler.state_dict())

    class Generator:
        def iter_group_jobs(self, **options):
            for group, count in enumerate(options["counts_by_group"]):
                for rollout in range(count):
                    yield group, [(f"{group}:{rollout}", [group + 1], [-1.])]

        def score_token_logprobs(self, pairs, **options):
            return [[-1. - tokens[0] ** 2] for _, tokens in pairs]

    class Trainer:
        _workers_idle = True

        def __init__(self):
            self.examples = []
            self.state = dict(queued_examples=0, supplied_old=0, supplied_reference=0, scheduled_keys=set())
            self.updates = 0

        def begin_entropic_overlap(self, cfg, step):
            if path == "entropic-fallback":
                raise RuntimeError("exercise ordinary training fallback")
            return self.state

        def queue_entropic_overlap(self, examples):
            self.examples.extend(examples)
            self.state["queued_examples"] += len(examples)
            self.state["scheduled_keys"].update(e["_overlap_key"] for e in examples)
            return len(examples)

        def seal_entropic_overlap(self):
            pass

        def finish_entropic_overlap(self, cfg, step, count, *, apply_update):
            assert apply_update and count == len(self.examples)
            self.updates += 1
            return {}

        def train_policy(self, examples, cfg, step):
            self.examples = examples
            self.updates += 1
            return {}

    def evaluate(text, *args, **kwargs):
        group, rollout = map(int, text.split(":"))
        reward = rewards[group][rollout]
        return RewardResult(reward=reward, raw_score=reward, valid=True, code=text)

    def tokenizer(text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[7]]) if kwargs else [7])

    trainer = Trainer()
    with patch("orchestrator._rollout_code_input", side_effect=lambda cfg, tok, ids, text, prompt: (text, None)), \
            patch("generation.gen_workers.render_chat_prompt", return_value="test prompt"), \
            patch.object(problem, "compute_reward", side_effect=evaluate):
        stats = train_step(None, SimpleNamespace(device="cpu"), tokenizer, sampler, None, 0,
                           cfg, tmp_path, problem, Generator(), trainer,
                           hinge_frontier=0.5, sample_base_policy=True)
        if restored:
            artifacts = [{"meta": json.loads(file.read_text())}
                         for file in sorted((tmp_path / "step00").glob("*.meta.json"))]
            sampler.load_state_dict(checkpoint)
            trainer = Trainer()
            with patch.object(Generator, "iter_group_jobs", side_effect=AssertionError("must reuse saved rollouts")):
                stats = train_step(None, SimpleNamespace(device="cpu"), tokenizer, sampler, None, 0,
                                   cfg, tmp_path, problem, Generator(), trainer, pending_artifacts=artifacts,
                                   hinge_frontier=0.5, sample_base_policy=True)

    assert trainer.updates == 1
    assert len(trainer.examples) == 2 * len(retained)
    assert {example["group_id"] for example in trainer.examples} == retained
    expected_kl = sum((group + 1) ** 2 for group in retained) / len(retained)
    assert stats["reference_kl_mean"] == expected_kl
    assert all(e["reference_logprob_mean"] == expected_kl for e in trainer.examples)
    metadata = [json.loads(file.read_text()) for file in (tmp_path / "step00").glob("*.meta.json")]
    assert len(metadata) == 6
    assert sum(row["included_in_policy_batch"] for row in metadata) == 2 * len(retained)
    assert sampler.best_state().value == 3.
