"""Frozen behavior policy and four-step plateau detection."""

from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class RolloutResetState:
    adapter_dir: str
    scores: tuple[float, ...] = ()

    def __post_init__(self):
        if not re.fullmatch(r"adapter_initial|adapter_step\d+", self.adapter_dir):
            raise ValueError(f"Invalid frozen rollout adapter name: {self.adapter_dir!r}")
        if len(self.scores) > 4 or not all(math.isfinite(s) for s in self.scores):
            raise ValueError("Invalid four-step rollout reset history")

    def after_update(self, stats, learner_adapter_dir, threshold):
        """Return next step's state and g_t. Only valid, trained steps count."""
        score = stats.get("best_seen_raw_score")
        if (score is None or not math.isfinite(score) or not stats.get("valid_fraction")
                or not any(stats.get("fast_trained_examples_per_gpu", ()))):
            return self, None

        scores = (*self.scores, score)
        if len(scores) < 5:
            return RolloutResetState(self.adapter_dir, scores), None
        direction = 1 if stats["result_maximize"] else -1
        gain = direction * (score - scores[0]) / max(abs(scores[0]), 1e-12)
        if gain < threshold:
            # The promotion step is the baseline for the next four updates.
            return RolloutResetState(learner_adapter_dir, (score,)), gain
        return RolloutResetState(self.adapter_dir, scores[1:]), gain
