"""
Autocorrelation Inequalities (AC1 and AC2).

  - problem_type "ac1": entrypoint propose_candidate, minimize upper bound,
                        reward = 1 / (1e-8 + result)
  - problem_type "ac2": entrypoint construct_function, maximize lower bound,
                        reward = result

"""

from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import replace
from typing import Any, List

import numpy as np

from config_validation import AC1_MAX_POINTS, AC2_MAX_POINTS
from evaluation.sandbox import run_code
from examples.ac_inequalities.seeds import (
    UPSTREAM_AC2_SEED_PROGRAM, fft_seed_program, upstream_ac1_seed_program)
from problems.base import ParentContext, Problem, RewardResult, SeedState
from prompts.task import ac1, ac_common
from prompts.utils import render_state_context


def _ac_heights(sequence: list) -> np.ndarray:
    if not isinstance(sequence, list):
        raise ValueError("Invalid sequence type")
    if not sequence:
        raise ValueError("Empty sequence")
    if not all(isinstance(x, float) or (isinstance(x, int) and not isinstance(x, bool))
               for x in sequence):
        raise ValueError("Invalid sequence element type")
    try:
        heights = np.asarray(sequence, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError("Invalid sequence element value") from exc
    if not np.isfinite(heights).all():
        raise ValueError("Invalid sequence element value")
    return np.clip(heights, 0.0, 1000.0, out=heights)


def _ac_self_convolution(heights: np.ndarray) -> np.ndarray:
    """Full linear self-convolution, using one FFT worker per evaluation."""
    from scipy.fft import irfft, next_fast_len, rfft

    size = 2 * heights.size - 1
    nfft = next_fast_len(size, real=True)
    spectrum = rfft(heights, n=nfft, workers=1)
    spectrum *= spectrum
    return irfft(spectrum, n=nfft, workers=1, overwrite_x=True)[:size]


def evaluate_sequence_ac1(sequence: list) -> float:
    try:
        heights = _ac_heights(sequence)
    except ValueError:
        return np.inf
    mass = heights.sum()
    if mass < 0.01:
        return np.inf
    peak = _ac_self_convolution(heights).max()
    return float(2 * heights.size * peak / mass**2)


def _ac2_bound(heights: np.ndarray) -> float:
    mass = heights.sum()
    if mass < 0.01:
        raise ValueError("Sum of sequence is too close to zero.")
    c = _ac_self_convolution(heights)
    # With zero endpoints each square occurs twice and each adjacent product
    # once. Grid spacing cancels against the L1 norm, and sum(c) = mass**2.
    # Elementwise reductions avoid starting a BLAS thread pool per candidate.
    energy = 2 * np.sum(c * c) + np.sum(c[:-1] * c[1:])
    return float(energy / (3 * mass**2 * c.max()))


def evaluate_sequence_ac2(sequence: list) -> float:
    return _ac2_bound(_ac_heights(sequence))


evaluate_sequence = evaluate_sequence_ac2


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
                self.target = ac1.TARGET
            evaluators = (evaluate_sequence_ac1,)
        else:
            self.entrypoint = "construct_function"
            self.metric_name = "lower bound"
            self.maximize = True
            # ac2_prompt selects another prompt file in prompts/task.
            self.task = importlib.import_module(f"prompts.task.{cfg.get('ac2_prompt') or 'ac2'}")
            # ac2_start: "ttt" starts from TTT-Discover's program and prints the
            # parent lines as TTT does; "fft" (default) starts from fft_ac2.py.
            self.ttt_start = cfg.get("ac2_start", "fft") == "ttt"
            if self.target is None:
                self.target = self.task.TARGET
            evaluators = (_ac2_bound, evaluate_sequence_ac2)

        # The standalone sandbox and the independent verifier use the same math.
        self._eval_src = "\n".join(inspect.getsource(fn) for fn in (
            _ac_heights, _ac_self_convolution, *evaluators))
        self._eval_src += f"\nevaluate_sequence = {evaluators[-1].__name__}\n"

    # ------------------------------------------------------------------
    def build_prompt(self, parent: ParentContext) -> List[dict]:
        is_ac1 = self.problem_type == "ac1"
        task = ac1 if is_ac1 else self.task
        budget_s = self.budget_s
        sandbox_timeout_s = self.cfg.get("sandbox_timeout_s")
        if sandbox_timeout_s is not None:
            budget_s = min(budget_s, float(sandbox_timeout_s))
        ttt_start = not is_ac1 and self.ttt_start
        # TTT presents its starting program as "the last code we ran".
        starter = bool(parent.metrics.get("ac_starter_program")) and not ttt_start
        if is_ac1 and starter:
            # Step 0 as TTT-Discover prints it: its LP example, with its own 1000 s
            # budget, as "the last code we ran". The archived seed keeps its code.
            parent = replace(parent, code=upstream_ac1_seed_program())
            starter = False
        state_ctx = render_state_context(
            self.metric_name, self.target, parent, maximize=self.maximize,
            # AC1 and a TTT-start AC2 show 6 decimals, as in TTT-Discover.
            score_precision=6 if is_ac1 or ttt_start else 12, starter_program=starter,
            upstream_value_line=is_ac1,
        )
        if parent.construction is not None and len(parent.construction):
            state_ctx += ac_common.CONSTRUCTION_LENGTH.format(size=len(parent.construction))
        return [{"role": "user", "content": task.TASK_PROMPT.format(
            evaluator=task.EVALUATOR, literature=task.LITERATURE, state_ctx=state_ctx,
            budget_s=budget_s, max_cpus=self.sandbox_max_cpus,
            max_points=AC1_MAX_POINTS if is_ac1 else AC2_MAX_POINTS,
            focus=ac1.search_focus(parent.raw_score) if is_ac1 else "",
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
        if self.problem_type == "ac1" and len(output) > AC1_MAX_POINTS:
            res.msg = f"AC1 returned {len(output):,} heights, limit {AC1_MAX_POINTS:,}"
            res.failure_kind = "constraint"
            return res
        try:
            heights = _ac_heights(output)
        except ValueError:
            res.msg = "bad_return_values"
            res.failure_kind = "code"
            return res
        # Independently score the returned construction, ignoring any printed score.
        try:
            if self.problem_type == "ac1":
                timeout_s = 30 * 60
                if self.cfg.get("verification_timeout_s") is not None:
                    timeout_s = min(timeout_s, self.cfg["verification_timeout_s"])
                verification = run_code(
                    f"import json\nimport numpy as np\n\n{self._eval_src}\n\ndef verify():\n"
                    f"    return evaluate_sequence(json.loads({json.dumps(output, allow_nan=False)!r}))\n",
                    "verify", timeout_s=timeout_s, hard_timeout=True, max_cpus=1,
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
                result = _ac2_bound(heights)
        except Exception as exc:
            if "verification_timeout_s" in self.cfg:
                from evaluation.nibi_worker import InfrastructureError
                if isinstance(exc, InfrastructureError):
                    raise
            res.msg = f"invalid_solution: {exc}"
            res.failure_kind = "constraint"
            return res
        if not np.isfinite(result) or result <= 0.0:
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
        code = "```python\n" + fft_seed_program("ac1", self.budget_s) + "\n```"
        return SeedState(code=code, value=self._ac1_reward(raw), raw_score=raw,
                         construction=construction, metrics={"ac_starter_program": True})

    def refresh_ac2_seed(self, rng) -> SeedState:
        construction = [float(rng.random())] * int(rng.integers(1000, 8000))
        raw = float(evaluate_sequence_ac2(construction))
        program = UPSTREAM_AC2_SEED_PROGRAM if self.ttt_start else fft_seed_program("ac2", self.budget_s)
        code = "```python\n" + program + "\n```"
        return SeedState(code=code, value=raw, raw_score=raw, construction=construction,
                         metrics={"ac_starter_program": True})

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
            seeds.append(SeedState(code=fft_seed_program("ac1", self.budget_s),
                                   value=self._ac1_reward(raw), raw_score=raw,
                                   construction=construction, metrics={"ac_starter_program": True}))
        return seeds
