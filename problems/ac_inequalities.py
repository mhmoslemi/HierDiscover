"""
Autocorrelation Inequalities (AC1 and AC2).

  - problem_type "ac1": entrypoint propose_candidate, minimize upper bound,
                        reward = 1 / (1e-8 + result)
  - problem_type "ac2": entrypoint construct_function, maximize lower bound,
                        reward = result

"""

from __future__ import annotations

import inspect
import json
from typing import Any, List

import numpy as np

from evaluation.sandbox import run_code
from examples.ac_inequalities.seeds import (
    example_ae_program_random_init,
    thetaevolve_initial_program_prev_init,
    upstream_ac1_seed_program,
)
from problems.base import ParentContext, Problem, RewardResult, SeedState
from prompts.task import ac1, ac2, ac_common
from prompts.utils import render_state_context


def evaluate_sequence(sequence: list) -> float:
    """
    Evaluates a sequence of coefficients with enhanced security checks.
    Returns np.inf if the input is invalid.
    """
    if not isinstance(sequence, list):
        return np.inf
    if not sequence:
        return np.inf
    for x in sequence:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return np.inf
        if np.isnan(x) or np.isinf(x):
            return np.inf
    sequence = [float(x) for x in sequence]
    sequence = [max(0, x) for x in sequence]
    sequence = [min(1000.0, x) for x in sequence]
    n = len(sequence)
    b_sequence = np.convolve(sequence, sequence)
    max_b = max(b_sequence)
    sum_a = np.sum(sequence)
    if sum_a < 0.01:
        return np.inf
    return float(2 * n * max_b / (sum_a**2))


evaluate_sequence_ac1 = evaluate_sequence


def evaluate_sequence(sequence: list) -> float:
    if not isinstance(sequence, list):
        raise ValueError("Invalid sequence type")
    if not sequence:
        raise ValueError("Empty sequence")
    for x in sequence:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("Invalid sequence element type")
        if np.isnan(x) or np.isinf(x):
            raise ValueError("Invalid sequence element value")
    sequence = [float(x) for x in sequence]
    sequence = [max(0, x) for x in sequence]
    if np.sum(sequence) < 0.01:
        raise ValueError("Sum of sequence is too close to zero.")
    sequence = [min(1000.0, x) for x in sequence]

    convolution_2 = np.convolve(sequence, sequence)
    num_points = len(convolution_2)
    x_points = np.linspace(-0.5, 0.5, num_points + 2)
    x_intervals = np.diff(x_points)
    y_points = np.concatenate(([0], convolution_2, [0]))
    l2_norm_squared = 0.0
    for i in range(len(convolution_2) + 1):
        y1 = y_points[i]
        y2 = y_points[i + 1]
        h = x_intervals[i]
        interval_l2_squared = (h / 3) * (y1**2 + y1 * y2 + y2**2)
        l2_norm_squared += interval_l2_squared
    norm_1 = np.sum(np.abs(convolution_2)) / (len(convolution_2) + 1)
    norm_inf = np.max(np.abs(convolution_2))
    C_lower_bound = l2_norm_squared / (norm_1 * norm_inf)
    return C_lower_bound


evaluate_sequence_ac2 = evaluate_sequence


class ACInequalities(Problem):
    saves_construction = True
    name = "ac_inequalities"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.problem_type = str(cfg.get("problem_type", "ac1")).lower()
        if self.problem_type not in ("ac1", "ac2"):
            raise ValueError(f"problem_type must be 'ac1' or 'ac2', got {self.problem_type}")
        self.budget_s = int(cfg.get("budget_s", 1000))

        if self.problem_type == "ac1":
            self.entrypoint = "propose_candidate"
            self.metric_name = "upper bound"
            self.maximize = False
            if self.target is None:
                self.target = 1.5030
            self._evaluate = evaluate_sequence_ac1
            self._eval_src = inspect.getsource(evaluate_sequence_ac1)
        else:
            self.entrypoint = "construct_function"
            self.metric_name = "lower bound"
            self.maximize = True
            if self.target is None:
                self.target = 0.97
            self._evaluate = evaluate_sequence_ac2
            self._eval_src = inspect.getsource(evaluate_sequence_ac2)

    # ------------------------------------------------------------------
    def build_prompt(self, parent: ParentContext) -> List[dict]:
        from search.sampler import AC1_CONSTRUCTION_LIMITS, CONSTRUCTION_LIMITS

        task = ac1 if self.problem_type == "ac1" else ac2
        state_ctx = render_state_context(
            self.metric_name, self.target, parent, maximize=self.maximize,
            score_precision=12,
        )
        if parent.construction is not None and len(parent.construction):
            state_ctx += ac_common.CONSTRUCTION_LENGTH.format(size=len(parent.construction))
        ac1_archive = self.problem_type == "ac1" and (
            self.cfg.get("ac1_ttt_rollouts") or self.cfg.get("ac1_archive_seed") is not None)
        limits = AC1_CONSTRUCTION_LIMITS if ac1_archive else CONSTRUCTION_LIMITS.get(self.problem_type)
        if limits is not None:
            low, high = limits
            length_guidance = (
                f"Only constructions with {low:,} to {high:,} heights are eligible as future "
                "archive parents. Keep returned candidates in that range; a scored result "
                "outside it cannot carry this search forward. In particular, do not grow "
                "past the upper limit by automatically doubling the length.")
        else:
            length_guidance = (
                "This archive mode has no construction-length filter. Preserve the parent's "
                "resolution initially and increase it only if there is time to optimize and "
                "verify the larger vector. Hundreds of thousands of heights can be expensive "
                "on the available CPUs; size alone is not an improvement.")
        budget_s = self.budget_s
        sandbox_timeout_s = self.cfg.get("sandbox_timeout_s")
        if sandbox_timeout_s is not None:
            budget_s = min(budget_s, float(sandbox_timeout_s))
        runtime_guidance = ac_common.RUNTIME_GUIDANCE.format(
            budget_s=budget_s, max_cpus=self.sandbox_max_cpus,
            length_guidance=length_guidance,
        )
        return [{"role": "user", "content": task.TASK_PROMPT.format(
            evaluator=task.EVALUATOR, literature=task.LITERATURE, state_ctx=state_ctx,
            numerical_kernel=ac_common.NUMERICAL_KERNEL, runtime_guidance=runtime_guidance,
        )}]

    # ------------------------------------------------------------------
    def preprocess(self, code: str, parent: ParentContext) -> str:
        prelude = "import numpy as np\n\n" + self._eval_src + "\n\n"
        if parent.construction is not None:
            prelude += f"height_sequence_1 = np.array({list(parent.construction)!r})\n\n"
        return prelude + "# ---- model code below ----\n" + code

    # ------------------------------------------------------------------
    def _ac1_reward(self, raw_score: float) -> float:
        return 1.0 / (1e-8 + raw_score)

    def score(self, output: Any, stdout: str) -> RewardResult:
        res = RewardResult(reward=self.fail_score)
        if not isinstance(output, list) or not output:
            res.msg = "bad_return_sequence"
            res.failure_kind = "code"
            return res
        if any(isinstance(x, bool) or not isinstance(x, (int, float))
               or not np.isfinite(x) for x in output):
            res.msg = "bad_return_values"
            res.failure_kind = "code"
            return res
        # AC entrypoints return only the construction, not a model-reported
        # score. Unlike Erdos there is therefore no claimed-vs-computed scalar
        # and no numerical comparison tolerance to tune: independently run the
        # authoritative evaluator once and trust only that result.
        try:
            if self.problem_type == "ac1":
                timeout_s = 30 * 60
                if self.cfg.get("verification_timeout_s") is not None:
                    timeout_s = min(timeout_s, self.cfg["verification_timeout_s"])
                verification = run_code(
                    f"import numpy as np\n\n{self._eval_src}\n\ndef verify():\n"
                    f"    return evaluate_sequence({json.dumps(output, allow_nan=False)})\n",
                    "verify", timeout_s=timeout_s, hard_timeout=True,
                    max_cpus=self.sandbox_max_cpus,
                    memory_limit_bytes=(int(self.cfg["eval_memory_mb"]) * 1024**2
                                        if "eval_memory_mb" in self.cfg else None))
                if not verification["ok"]:
                    if verification["error"].startswith("Timeout after "):
                        res.failure_kind = "timeout"
                        res.msg = f"AC1 verification timed out after {timeout_s}s"
                        return res
                    if "verification_timeout_s" in self.cfg:
                        from evaluation.nibi_worker import InfrastructureError
                        raise InfrastructureError(f"Independent AC1 verifier failed: {verification['error']}")
                    raise ValueError(verification["error"])
                result = float(verification["value"])
            else:
                result = float(self._evaluate(output))
        except Exception as exc:
            if "verification_timeout_s" in self.cfg:
                from evaluation.nibi_worker import InfrastructureError
                if isinstance(exc, InfrastructureError):
                    raise
            res.msg = f"invalid_solution: {exc}"
            res.failure_kind = "constraint"
            return res
        invalid_score = (
            not np.isfinite(result) or result <= 0.0
            if self.problem_type == "ac1" else result == np.inf
        )
        if invalid_score:
            res.msg = f"invalid_score: {result}"
            res.failure_kind = "constraint"
            return res
        res.valid = True
        res.raw_score = result
        res.construction = list(output)
        res.msg = f"Success; raw_score={result}"
        if self.problem_type == "ac1":
            res.reward = self._ac1_reward(result)
        else:
            res.reward = result
        return res

    # ------------------------------------------------------------------
    def refresh_ac1_seed(self, rng) -> SeedState:
        construction = [float(rng.random())] * int(rng.integers(1000, 8000))
        raw = float(evaluate_sequence_ac1(construction))
        code = "```python\n" + upstream_ac1_seed_program() + "\n```"
        return SeedState(code=code, value=self._ac1_reward(raw), raw_score=raw,
                         construction=construction)

    def refresh_ac2_seed(self, rng) -> SeedState:
        construction = [float(rng.random())] * int(rng.integers(1000, 8000))
        raw = float(evaluate_sequence_ac2(construction))
        code = "```python\n" + thetaevolve_initial_program_prev_init + "\n```"
        return SeedState(code=code, value=raw, raw_score=raw, construction=construction)

    def seed_states(self) -> List[SeedState]:
        if self.problem_type == "ac2":
            return [self.refresh_ac2_seed(np.random.default_rng(12345))
                    for _ in range(self.num_seed_states)]
        if self.cfg.get("ac1_ttt_rollouts") or self.cfg.get("ac1_archive_seed") is not None:
            return [self.refresh_ac1_seed(np.random.default_rng(12345))
                    for _ in range(self.num_seed_states)]
        seeds: List[SeedState] = []
        for i in range(self.num_seed_states):
            rng = np.random.default_rng(self.seed + i)
            construction = [float(rng.random())] * int(rng.integers(1000, 8000))
            raw = float(evaluate_sequence_ac1(construction))
            seeds.append(SeedState(code=example_ae_program_random_init(self.budget_s),
                                   value=self._ac1_reward(raw), raw_score=raw,
                                   construction=construction))
        return seeds
