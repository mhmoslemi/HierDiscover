"""
Single-Cell Analysis (scRNA-seq denoising).

  - entrypoint:  run_denoising
  - reward:      1 / mse   (Poisson is a HARD CONSTRAINT: rejected if poisson_norm < 0.97)
  - preprocess injects the bio imports + the exact evaluate_mse / evaluate_poisson /
    run_denoising_eval sources + a wrapper, then the model's magic_denoise.
  - prompt:    prompts/task/denoising.py with the evaluator source inserted.

 !!!!!  REQUIRMENTS ---- (scanpy, anndata, scprep, graphtools, magic-impute, molecular-cross-validation, openproblems, pancreas dataset ---- REQUIRMENTS!!!!!

 """

from __future__ import annotations
from functools import cached_property
from typing import Any, List
import numpy as np
from problems.base import Problem, ParentContext, RewardResult, SeedState
from prompts.task import denoising


BASELINES = {
    "pancreas": {
        "baseline_mse": 0.304721,
        "baseline_poisson": 0.257575,
        "perfect_mse": 0.000000,
        "perfect_poisson": 0.031739,
    },
}


def verify_denoising(result, baseline=None) -> bool:
    if not isinstance(result, (list, tuple)) or len(result) < 2:
        return False
    mse, poisson = result[0], result[1]
    if not np.isfinite(mse) or not np.isfinite(poisson):
        return False
    if baseline is None:
        baseline = BASELINES["pancreas"]
    if poisson < baseline["perfect_poisson"]:
        return False
    poisson_range = baseline["baseline_poisson"] - baseline["perfect_poisson"]
    poisson_norm = (baseline["baseline_poisson"] - poisson) / poisson_range if poisson_range > 0 else 0
    if poisson_norm < 0.97:
        return False
    return True


class Denoising(Problem):
    name = "denoising"
    entrypoint = "run_denoising"
    metric_name = "MSE"
    maximize = False   # minimize MSE; reward = 1/mse keeps higher-is-better

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.dataset = cfg.get("dataset", "ttt")
        if self.dataset not in ("ttt", "pbmc", "tabula"):
            raise ValueError("dataset must be ttt, pbmc, or tabula")
        if self.target is None and self.dataset == "ttt":
            self.target = 0.2316  # Pancreas MAGIC baseline MSE.
        self.eval_seed = int(cfg.get("eval_seed", 42))

    @cached_property
    def baseline(self):
        if self.dataset == "ttt":
            return BASELINES["pancreas"]
        from evaluation.denoising_reporting import prepared_datasets

        baseline = prepared_datasets()[self.dataset]["baseline"]
        return {
            "baseline_mse": baseline["mse_none"],
            "baseline_poisson": baseline["poisson_none"],
            "perfect_mse": baseline["mse_perfect"],
            "perfect_poisson": baseline["poisson_perfect"],
        }

    # ------------------------------------------------------------------
    def build_prompt(self, parent: ParentContext) -> List[dict]:
        from examples.denoising.source import EVALUATE_MSE_FUNC, EVALUATE_POISSON_FUNC

        metrics = []
        if parent.raw_score is not None:
            metrics.append(denoising.PARENT_MSE.format(score=parent.raw_score))
        if parent.poisson is not None:
            metrics.append(denoising.PARENT_POISSON.format(score=parent.poisson))
        value_ctx = denoising.PARENT_METRICS.format(metrics=", ".join(metrics)) if metrics else ""

        if parent.code and parent.code.strip():
            clean_code = parent.code.strip()
            if clean_code.startswith("```python"):
                clean_code = clean_code[len("```python"):].strip()
            if clean_code.startswith("```"):
                clean_code = clean_code[3:].strip()
            if clean_code.endswith("```"):
                clean_code = clean_code[:-3].strip()
            code_section = denoising.IMPROVE_PROGRAM.format(
                clean_code=clean_code, value_ctx=value_ctx,
            )
        else:
            code_section = denoising.WRITE_PROGRAM.format(value_ctx=value_ctx)

        dataset_name = {"ttt": "", "pbmc": "PBMC", "tabula": "Tabula Muris Senis Lung"}[self.dataset]
        user = denoising.TASK_PROMPT.format(
            dataset_description=(f"Optimization dataset: **{dataset_name}**.\n\n" if dataset_name else ""),
            baseline_poisson=self.baseline["baseline_poisson"],
            perfect_poisson=self.baseline["perfect_poisson"],
            magic_baseline_note=("- MAGIC baseline achieves ≈0.97" if self.dataset == "ttt" else ""),
            previous_sota=(denoising.PREVIOUS_SOTA.format(
                mse=denoising.TARGET, poisson=denoising.TTT_POISSON)
                if self.dataset == "ttt" else ""),
            evaluate_mse=EVALUATE_MSE_FUNC,
            evaluate_poisson=EVALUATE_POISSON_FUNC,
            code_section=code_section,
        )
        return [{"role": "user", "content": user}]

    # ------------------------------------------------------------------
    def preprocess(self, code: str, parent: ParentContext, *, evaluation_driver=None) -> str:
        from examples.denoising.source import (
            EVALUATE_MSE_FUNC, EVALUATE_POISSON_FUNC, RUN_DENOISING_EVAL_FUNC,
        )
        if evaluation_driver is None and self.dataset != "ttt":
            from evaluation.denoising_reporting import REPORT_DATA_DIR
            from examples.denoising.source import RUN_DATASET_DENOISING_EVAL_FUNC

            evaluation_driver = RUN_DATASET_DENOISING_EVAL_FUNC + f'''

def run_denoising_eval(magic_denoise_fn, seed=42):
    return run_dataset_denoising_eval(magic_denoise_fn, {str(REPORT_DATA_DIR / self.dataset)!r}, seed=seed)
'''

        imports = f"""import numpy as np
import scipy
import scipy.sparse
from scipy import linalg
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.sparse import csr_matrix, issparse
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans
import graphtools
import scprep
import anndata
import scanpy as sc
import sklearn.metrics
import math
import random
from molecular_cross_validation.mcv_sweep import poisson_nll_loss

_SEED = {self.eval_seed}
"""
        wrapper = """
def run_denoising():
    return run_denoising_eval(magic_denoise, seed=_SEED)
"""
        return (
            imports + "\n\n"
            + EVALUATE_MSE_FUNC + "\n\n"
            + EVALUATE_POISSON_FUNC + "\n\n"
            + (RUN_DENOISING_EVAL_FUNC if evaluation_driver is None else evaluation_driver) + "\n\n"
            + code + "\n\n"
            + wrapper
        )

    # ------------------------------------------------------------------
    def score(self, output: Any, stdout: str) -> RewardResult:
        res = RewardResult(reward=self.fail_score)
        if not isinstance(output, (list, tuple)) or len(output) < 2:
            res.msg = "bad_return_shape"
            res.failure_kind = "code"
            return res
        try:
            finite_metrics = np.isfinite(output[0]) and np.isfinite(output[1])
        except (TypeError, ValueError):
            finite_metrics = False
        if not finite_metrics:
            res.msg = "bad_return_values"
            res.failure_kind = "code"
            return res
        if not verify_denoising(output, self.baseline):
            res.msg = "Invalid solution."
            return res
        mse, poisson = output[0], output[1]
        current_mse = mse if mse is not None else float("inf")
        try:
            reward = float(1 / current_mse)
        except ZeroDivisionError:
            # Match the official outer grading boundary for Python float zero.
            res.msg = "float division by zero"
            res.failure_kind = "code"
            return res
        res.valid = True
        res.raw_score = float(current_mse)
        res.poisson = float(poisson)
        res.reward = reward
        baseline = self.baseline
        res.metrics = {
            "mse": res.raw_score,
            "poisson": res.poisson,
            "mse_normalized": float(max(0.0, min(1.0, (baseline["baseline_mse"] - mse)
                                                / (baseline["baseline_mse"] - baseline["perfect_mse"])))),
            "poisson_normalized": float(max(0.0, min(1.0, (baseline["baseline_poisson"] - poisson)
                                                    / (baseline["baseline_poisson"] - baseline["perfect_poisson"])))),
        }
        res.construction = []  # not reused
        res.msg = f"mse={current_mse}, poisson={poisson}"
        return res

    # ------------------------------------------------------------------
    def seed_states(self) -> List[SeedState]:
        # Initial state mirrors create_initial_state: MAGIC baseline.
        from examples.denoising.source import MAGIC_FUNC

        code = MAGIC_FUNC
        baseline_mse = 0.2316  # value used in create_initial_state
        baseline_poisson = 0.0370
        if self.dataset != "ttt":
            baseline_mse, baseline_poisson = self.starting_metrics
            if self.target is None:
                self.target = baseline_mse
        value = 0.24
        return [SeedState(code=code, value=value, raw_score=baseline_mse,
                          construction=[], poisson=baseline_poisson)
                for _ in range(self.num_seed_states)]

    @cached_property
    def starting_metrics(self):
        from evaluation.sandbox import run_code
        from examples.denoising.source import MAGIC_FUNC

        outcome = run_code(
            self.preprocess(MAGIC_FUNC, ParentContext()), self.entrypoint,
            self.cfg.get("sandbox_timeout_s", 530), max_cpus=self.sandbox_max_cpus,
            python_executable=self.cfg.get("eval_python"))
        if not outcome["ok"]:
            raise RuntimeError(f"Could not evaluate {self.dataset} MAGIC seed: {outcome.get('error')}")
        mse, poisson = map(float, outcome["value"])
        if not np.isfinite(mse) or not np.isfinite(poisson):
            raise ValueError(f"Nonfinite {self.dataset} MAGIC seed metrics")
        return mse, poisson
