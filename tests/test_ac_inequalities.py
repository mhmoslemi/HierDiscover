import numpy as np
import pytest

from config_validation import ADVANTAGE_MODES
from problems.ac_inequalities import ACInequalities


@pytest.mark.parametrize("mode", ADVANTAGE_MODES)
def test_ac1_scores_and_seeds_use_upstream_reward(mode):
    problem = ACInequalities({"problem_type": "ac1", "advantage_mode": mode,
                              "num_seed_states": 1, "erdos_reward_anchors": (2., 1.5026)})
    result = problem.score([1., 2., 1.], "")
    assert result.valid and result.raw_score == 2.25
    assert result.reward == 1. / (1e-8 + result.raw_score)
    assert problem.score([], "").reward == 0.
    for seed in [*problem.seed_states(), problem.refresh_ac1_seed(np.random.default_rng(1))]:
        assert seed.value == 1. / (1e-8 + seed.raw_score)


def test_ac2_reward_still_equals_raw_score():
    result = ACInequalities({"problem_type": "ac2"}).score([1., 2., 1.], "")
    assert result.valid
    assert result.reward == result.raw_score
