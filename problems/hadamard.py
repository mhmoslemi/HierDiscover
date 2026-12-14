"""Hadamard-29 through the existing hinge/entropic discovery pipeline."""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.hadamard import (
    MATRIX_SIZE, REFERENCE_SCORE, SCORE_NORMALIZER, exact_determinant, validate_matrix,
)
from problems.base import ParentContext, Problem, RewardResult, SeedState
from prompts.task import hadamard as task


class Hadamard(Problem):
    name = "hadamard"
    entrypoint = "run_code"
    metric_name = "determinant ratio"
    maximize = True
    saves_construction = True

    def __init__(self, cfg):
        super().__init__({"eval_cpus": 2, "sandbox_timeout_s": 350, **cfg})
        self.target = REFERENCE_SCORE if self.target is None else self.target
        if self.fail_score != 0.0:
            raise ValueError("hadamard requires fail_score=0")
        # Retain the requested thread budget on H100 and remote workers too.
        self.sandbox_max_cpus = self.eval_cpus
        self._seed_result = None
        self.failure_patterns = {}

    def prepare_step_feedback(self, directory, step):
        """Freeze feedback from the previous four completed steps, also on resume."""
        if not self.cfg.get("hadamard_failure_feedback", False):
            return None
        from experiment_io import _atomic_write_text

        directory = Path(directory)
        path = directory / f"step{step:02d}" / f"step{step:02d}.hadamard-feedback.json"
        if path.exists():
            payload = json.loads(path.read_text())
            if payload.get("version") != 1 or payload.get("step") != step:
                raise ValueError(f"Invalid Hadamard feedback snapshot: {path}")
        else:
            counts, total, steps = Counter(), 0, []
            for previous in range(max(0, step - 4), step):
                folder = directory / f"step{previous:02d}"
                summary = folder / f"step{previous:02d}.summary.json"
                if not summary.exists():
                    continue
                status = json.loads(summary.read_text())
                if not status.get("completed"):
                    continue
                files = sorted(folder.glob(f"step{previous:02d}_group*_rollout*.meta.json"))
                if not files or len(files) != status.get("planned_rollouts", len(files)):
                    raise ValueError(f"Completed Hadamard step {previous} is missing rollout metadata for feedback")
                steps.append(previous)
                for file in files:
                    result = json.loads(file.read_text())
                    total += 1
                    if result.get("valid") or result.get("failure_kind") == "infrastructure":
                        continue
                    # Keep feedback bounded and deterministic. Frequencies use
                    # all trials, as in SimpleTES, rather than only failures.
                    error = " ".join(str(result.get("msg") or "invalid output").split())[:240]
                    counts[error] += 1
            top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:5]
            payload = {"version": 1, "step": step, "source_steps": steps,
                       "total_trials": total, "failure_counts": dict(top),
                       "failure_patterns": {error: count / total for error, count in top}}
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")
        self.failure_patterns = payload["failure_patterns"]
        return payload

    def build_prompt(self, parent: ParentContext):
        metrics = {key: parent.metrics[key] for key in task.METRIC_KEYS if key in parent.metrics}
        # Older archives did not retain metrics. Recover mathematical values
        # from their saved matrix; never fabricate an evaluation duration.
        if not metrics and parent.construction is not None:
            matrix = np.asarray(parent.construction).reshape(MATRIX_SIZE, MATRIX_SIZE)
            measured = self.score((matrix,), "")
            metrics = {key: measured.metrics[key] for key in task.METRIC_KEYS
                       if key in measured.metrics}
        return [{"role": "user", "content": task.build_prompt(
            parent.code, parent.raw_score, metrics, float(self.cfg["sandbox_timeout_s"]),
            failure_patterns=self.failure_patterns if self.cfg.get("hadamard_failure_feedback", False) else None)}]

    def preprocess(self, code, parent):
        return task.complete_program(code)

    def compute_reward(self, response_text, parent, timeout_s, **options):
        started = perf_counter()
        result = super().compute_reward(response_text, parent, timeout_s, **options)
        result.metrics["eval_time"] = perf_counter() - started
        if result.parsed:
            # Archive the actual executed program, including the fixed API.
            result.code = task.complete_program(result.code)
        return result

    def score(self, output, stdout):
        result = RewardResult(reward=self.fail_score, stdout=stdout)
        # Match SimpleTES's run_code output convention: ndarray or (matrix,).
        value = output[0] if isinstance(output, (tuple, list)) and output else output
        try:
            matrix = validate_matrix(value)
        except ValueError as error:
            result.failure_kind = "constraint"
            result.msg = str(error)
            return result
        determinant = abs(exact_determinant(matrix))
        result.valid = True  # A singular sign matrix is valid, with score zero.
        result.raw_score = result.reward = determinant / SCORE_NORMALIZER
        result.construction = matrix.ravel().tolist()
        result.metrics = {
            "determinant_ratio": result.raw_score,
            "abs_determinant": float(determinant),
            "validity": 1.0,
            "combined_score": result.raw_score,
            "abs_determinant_exact": str(determinant),
            "determinant_normalizer": str(SCORE_NORMALIZER),
            "matrix_size": MATRIX_SIZE,
        }
        result.msg = f"valid; determinant ratio={result.raw_score:.15g}"
        result.stdout = "\n".join(filter(None, [stdout,
            f"Verified absolute determinant: {determinant}",
            f"Verified determinant ratio: {result.raw_score:.15g}"]))
        return result

    def seed_states(self):
        if self._seed_result is None:
            def evaluate_seed(_):
                return self.compute_reward(
                    f"```python\n{task.SEED_PROGRAM}\n```", ParentContext(),
                    float(self.cfg["sandbox_timeout_s"]))

            # Startup candidates consume the same global slots as rollouts.
            evaluator = getattr(self, "_shared_evaluator", None)
            if evaluator is not None:
                futures = [evaluator.submit(
                    f"seed-{index}", f"```python\n{task.SEED_PROGRAM}\n```", ParentContext())
                    for index in range(task.INIT_EVAL_REPEATS)]
                try:
                    outcomes = [future.result() for future in futures]
                finally:
                    evaluator.release(set(futures))
            else:
                # Same repeats and max reduction as SimpleTES in standalone mode.
                cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
                workers = max(1, min(task.INIT_EVAL_REPEATS, cpus // self.eval_cpus,
                                     int(self.cfg.get("local_eval_workers", task.INIT_EVAL_REPEATS))))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    outcomes = list(pool.map(evaluate_seed, range(task.INIT_EVAL_REPEATS)))
            measured = max(outcomes, key=lambda result: result.reward if result.valid else -float("inf"))
            if not measured.valid:
                raise RuntimeError(f"Hadamard seed evaluation failed: {measured.msg}")
            self._seed_result = measured
        seed = self._seed_result
        return [SeedState(code=seed.code, value=seed.reward, raw_score=seed.raw_score,
                          construction=list(seed.construction), metrics=dict(seed.metrics))
                for _ in range(self.num_seed_states)]

    def export_solution(self, directory, best):
        """Persist the evaluated matrix; stochastic program replay is not the artifact."""
        from experiment_io import _atomic_write_text

        matrix = validate_matrix(np.asarray(best.construction).reshape(MATRIX_SIZE, MATRIX_SIZE))
        determinant = abs(exact_determinant(matrix))
        score = determinant / SCORE_NORMALIZER
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(directory / "best_matrix.json", json.dumps({
            "matrix_size": MATRIX_SIZE, "matrix": matrix.tolist(),
            "abs_determinant_exact": str(determinant),
            "determinant_normalizer": str(SCORE_NORMALIZER),
            "determinant_ratio": score, "task_revision": task.PROMPT_REVISION,
        }, indent=2, allow_nan=False) + "\n")
        _atomic_write_text(directory / "best_matrix.csv", "".join(
            ",".join(str(int(value)) for value in row) + "\n" for row in matrix))
        _atomic_write_text(directory / "best_score.txt", f"{score:.17g}\n")
        _atomic_write_text(directory / "best_code.py", task.complete_program(best.code))
