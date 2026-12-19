"""Sum–difference discovery using the existing archive and LoRA update loop."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.sums_diffs import REFERENCE_SCORE, evaluate_solution
from problems.base import ParentContext, Problem, RewardResult, SeedState
from prompts.task import sums_diffs as task


# Every root after the pinned SimpleTES seed is a random set. Sizes are drawn
# from this inclusive range; densities are log-spaced from dense to sparse so
# the roots start in structurally different places.
RANDOM_SEED_SIZES = (16, 128)
RANDOM_SEED_DENSITIES = (0.8, 0.02)


class SumsDiffs(Problem):
    name = "sums_diffs"
    entrypoint = "run_code"
    metric_name = "sum–difference ratio"
    maximize = True
    saves_construction = True

    def __init__(self, cfg):
        super().__init__({"eval_cpus": 2, "sandbox_timeout_s": 180, **cfg})
        self.target = REFERENCE_SCORE if self.target is None else self.target
        if self.fail_score != 0.0:
            raise ValueError("sums_diffs requires fail_score=0")
        self.sandbox_max_cpus = self.eval_cpus
        self._seed_result = None

    def build_prompt(self, parent: ParentContext):
        counts = {"set_size", "sumset_size", "diffset_size"}
        needs_score = parent.raw_score is None or not counts.issubset(parent.metrics)
        if needs_score and parent.construction is not None and len(parent.construction):
            _, metrics = evaluate_solution(parent.construction)
            parent = replace(parent, raw_score=metrics["c_value"], metrics=metrics)
        return [{"role": "user", "content": task.build_prompt(
            parent, target=self.target, timeout=float(self.cfg["sandbox_timeout_s"]),
            cpus=self.sandbox_max_cpus)}]

    def preprocess(self, code, parent):
        program = task.complete_program(code)
        if program == task.SEED_PROGRAM:
            return program
        # The fixed wrapper uses math even if the generated search does not.
        initial_set = [] if parent.construction is None else [int(x) for x in parent.construction]
        return f"import math\ninitial_set = {initial_set!r}\n\n{program}"

    def compute_reward(self, response_text, parent, timeout_s, **options):
        started = perf_counter()
        result = super().compute_reward(response_text, parent, timeout_s, **options)
        result.metrics["eval_time"] = perf_counter() - started
        if result.parsed:
            result.code = self.preprocess(result.code, parent)
        return result

    def score(self, output, stdout):
        result = RewardResult(reward=self.fail_score, stdout=stdout)
        try:
            # Preserve upstream's tuple/list result-container convention.
            if isinstance(output, (tuple, list)):
                if not output:
                    raise ValueError("run_code() returned an empty tuple/list")
                candidate = output[0]
                reported = float(output[1]) if len(output) >= 2 and np.isscalar(output[1]) else None
            else:
                candidate, reported = output, None
            values, metrics = evaluate_solution(candidate, reported)
        except (TypeError, ValueError, OverflowError) as error:
            result.failure_kind = "constraint"
            result.msg = str(error)
            return result
        result.valid = True
        result.raw_score = result.reward = metrics["c_value"]
        result.construction = values
        result.metrics = {**metrics, "validity": 1.0, "combined_score": result.reward}
        result.msg = (f"valid; |A|={metrics['set_size']}, |A+A|={metrics['sumset_size']}, "
                      f"|A-A|={metrics['diffset_size']}, C(A)={result.reward:.15g}")
        result.stdout = "\n".join(filter(None, [stdout, result.msg]))
        return result

    def seed_states(self):
        if self._seed_result is None:
            response = f"```python\n{task.SEED_PROGRAM}\n```"
            evaluator = getattr(self, "_shared_evaluator", None)
            if evaluator is not None:
                futures = [evaluator.submit(f"seed-{index}", response, ParentContext())
                           for index in range(task.INIT_EVAL_REPEATS)]
                try:
                    outcomes = [future.result() for future in futures]
                finally:
                    evaluator.release(set(futures))
            else:
                cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
                workers = max(1, min(task.INIT_EVAL_REPEATS, cpus // self.eval_cpus,
                                     int(self.cfg.get("local_eval_workers") or task.INIT_EVAL_REPEATS)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    outcomes = list(pool.map(lambda _: self.compute_reward(
                        response, ParentContext(), float(self.cfg["sandbox_timeout_s"])),
                        range(task.INIT_EVAL_REPEATS)))
            measured = max(outcomes, key=lambda result: result.reward if result.valid else -float("inf"))
            if not measured.valid:
                raise RuntimeError(f"Sum–difference seed evaluation failed: {measured.msg}")
            self._seed_result = measured
        seed = self._seed_result
        pinned = SeedState(code=seed.code, value=seed.reward, raw_score=seed.raw_score,
                           construction=list(seed.construction), metrics=dict(seed.metrics))
        return [pinned, *self._random_seeds(self.num_seed_states - 1)]

    def _random_seeds(self, count):
        """Random sets with no program; the configured seed makes them reproducible."""
        rng = np.random.default_rng(self.seed)
        low, high = RANDOM_SEED_SIZES
        seeds = []
        for density in np.geomspace(*RANDOM_SEED_DENSITIES, count):
            size = int(rng.integers(low, high + 1))
            candidate = rng.choice(math.ceil(size / density), size=size, replace=False)
            values, metrics = evaluate_solution(candidate)
            seeds.append(SeedState(value=metrics["c_value"], raw_score=metrics["c_value"],
                                   construction=values, metrics=metrics))
        return seeds

    def export_solution(self, directory, best):
        from experiment_io import _atomic_write_text

        values, metrics = evaluate_solution(best.construction, best.raw_score)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(directory / "best_set.json", json.dumps({
            "values": values, **metrics, "task_revision": task.PROMPT_REVISION,
        }, indent=2, allow_nan=False) + "\n")
        _atomic_write_text(directory / "best_set.csv", "value\n" + "".join(f"{value}\n" for value in values))
        _atomic_write_text(directory / "best_score.txt", f"{metrics['c_value']:.17g}\n")
        _atomic_write_text(directory / "best_code.py", best.code)
