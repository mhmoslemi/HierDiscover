"""
Circle packing.

  - entrypoint:  run_packing
  - validator:   validates and scores the returned packing
  - reward:      sum of radii if valid else 0   (maximize)
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, List
import numpy as np

from evaluation.reward import validate_packing
from problems.base import Problem, ParentContext, RewardResult, SeedState
from prompts.task import circle_packing
from prompts.utils import render_state_context


class CirclePacking(Problem):
    name = "circle_packing"
    entrypoint = "run_packing"
    metric_name = "sum of radii"
    maximize = True
    saves_construction = True

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.num_circles = int(cfg.get("num_circles", 26))
        if self.target is None:
            self.target = 2.636 if self.num_circles == 26 else 2.940

    # ------------------------------------------------------------------
    def build_prompt(self, parent: ParentContext) -> List[dict]:
        target = circle_packing.TARGET_26 if self.num_circles == 26 else circle_packing.TARGET_32
        state_ctx = render_state_context(self.metric_name, target, parent)
        return [{"role": "user", "content": circle_packing.TASK_PROMPT.format(
            n=self.num_circles, validator=circle_packing.VALIDATOR, state_ctx=state_ctx,
        )}]

    # ------------------------------------------------------------------
    def preprocess(self, code: str, parent: ParentContext) -> str:
        return code

    # ------------------------------------------------------------------
    def score(self, output: Any, stdout: str) -> RewardResult:
        res = RewardResult(reward=self.fail_score)
        try:
            centers, radii, _ = output
        except (TypeError, ValueError):
            res.msg = "bad_return_shape"
            res.failure_kind = "code"
            return res
        try:
            if not isinstance(centers, np.ndarray):
                centers = np.array(centers)
            if not isinstance(radii, np.ndarray):
                radii = np.array(radii)
        except (ValueError, TypeError) as e:
            res.msg = f"bad_array: {e}"
            res.failure_kind = "code"
            return res

        if centers.ndim != 2 or centers.shape[1] != 2 or centers.shape[0] != self.num_circles:
            res.msg = f"bad_centers_shape: {centers.shape}"
            res.failure_kind = "code"
            return res
        if radii.shape != (self.num_circles,):
            res.msg = f"bad_radii_shape: {radii.shape}"
            res.failure_kind = "code"
            return res

        try:
            valid, msg = validate_packing(centers, radii)
        except (TypeError, ValueError) as e:
            res.msg = f"bad_array: {e}"
            res.failure_kind = "code"
            return res

        res.valid = valid
        res.msg = msg
        if valid:
            res.raw_score = res.reward = float(np.sum(radii))
            res.construction = np.column_stack((centers, radii)).astype(float).ravel().tolist()
        return res

    def export_solution(self, directory, best):
        packing = np.asarray(best.construction, dtype=float).reshape(self.num_circles, 3)
        centers, radii = packing[:, :2], packing[:, 2]
        valid, msg = validate_packing(centers, radii)
        if not valid:
            raise ValueError(f"Cannot export invalid best packing: {msg}")
        score = float(np.sum(radii))
        directory = Path(directory)
        (directory / "best_packing.json").write_text(json.dumps({
            "num_circles": self.num_circles, "sum_radii": score,
            "sum_radii_15dp": f"{score:.15f}",
            "centers": centers.tolist(), "radii": radii.tolist(),
        }, indent=2, allow_nan=False) + "\n")
        (directory / "best_packing.csv").write_text(
            "x,y,radius\n" + "".join(
                ",".join(f"{value:.15f}" for value in row) + "\n" for row in packing))
        (directory / "best_score.txt").write_text(f"{score:.15f}\n")
        print(f"Best C{self.num_circles} sum of radii: {score:.15f}")

    # ------------------------------------------------------------------
    def seed_states(self) -> List[SeedState]:
        return [SeedState(code="", value=0.0, raw_score=0.0)
                for _ in range(self.num_seed_states)]
