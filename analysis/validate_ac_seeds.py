"""Check AC seed numerics and interfaces; optionally benchmark a full CPU rollout.

Examples:
  python analysis/validate_ac_seeds.py
  python analysis/validate_ac_seeds.py --benchmark ac1 --output /tmp/ac1-seed.json
  python analysis/validate_ac_seeds.py --benchmark ac2 --budget 60 --output /tmp/ac2-seed.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

# Set native-library limits before importing NumPy/SciPy or the seed modules.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "2"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.fft import next_fast_len

from config_validation import AC1_MAX_POINTS, AC2_MAX_POINTS, AC2_ARCHIVE_MAX_POINTS
from examples.ac_inequalities import fft_ac1, fft_ac2
from examples.ac_inequalities.seeds import fft_seed_program
from problems.ac_inequalities import (
    ACInequalities, evaluate_sequence_ac1, evaluate_sequence_ac2,
)
from problems.base import ParentContext
from prompts.task import ac1, ac2
from prompts.utils import render_state_context
from search.sampler import PUCTSampler, State


def problem_config(name, budget=None):
    return {
        "problem_type": name, "budget_s": budget if budget is not None else (1000 if name == "ac1" else 1400),
        "target": 1.5027 if name == "ac1" else 0.9629, "eval_cpus": 2,
        "num_seed_states": 1, "context_short": True, "ac1_ttt_rollouts": name == "ac1",
    }


def parent_context(seed):
    return ParentContext(**asdict(seed))


def reference_evaluator(task):
    """Use the original direct-convolution formula shown in the prompt."""
    namespace = {}
    exec(task.EVALUATOR.strip().removeprefix("```python").removesuffix("```"), namespace)
    return namespace["evaluate_sequence"]


class SeedNumerics(unittest.TestCase):
    def test_verifiers_match_direct_convolution(self):
        rng = np.random.default_rng(42)
        cases = [
            [0.01], [0, 2, 0, 0, 5], [0.25, 1.5, -4, 1100, 750, 0],
            [0] * 19 + [3.0], [1.0, 0, 1.0, 0, 1.0],
            *(rng.uniform(-0.3, 1.5, n).tolist() for n in (7, 32, 137, 1021, 4096)),
        ]
        for task, evaluator in ((ac1, evaluate_sequence_ac1), (ac2, evaluate_sequence_ac2)):
            direct = reference_evaluator(task)
            for values in cases:
                with self.subTest(task=task.__name__, size=len(values)):
                    self.assertAlmostEqual(evaluator(values), direct(values), places=12)

    def test_invalid_sequences_keep_original_failure_modes(self):
        for values in (None, [], (1,), [True], ["1"], [1j], [np.nan], [np.inf],
                       [-np.inf], [0.0], [-1, 0.009]):
            with self.subTest(values=values):
                self.assertEqual(evaluate_sequence_ac1(values), np.inf)
                with self.assertRaises(ValueError):
                    evaluate_sequence_ac2(values)
        for name in ("ac1", "ac2"):
            problem = ACInequalities(problem_config(name))
            for values in ([True], ["1"], [np.inf], [np.nan]):
                result = problem.score(values, "")
                self.assertFalse(result.valid)
                self.assertEqual(result.msg, "bad_return_values")
                self.assertEqual(result.failure_kind, "code")

    def test_full_size_sandbox_and_independent_score(self):
        # Repeating all cells equally leaves the piecewise-constant function unchanged.
        base = [0.25, 0.0, 1.0, 0.8, 0.2]
        for name, task, size in (("ac1", ac1, AC1_MAX_POINTS), ("ac2", ac2, AC2_MAX_POINTS)):
            with self.subTest(name=name):
                problem = ACInequalities(problem_config(name))
                direct = reference_evaluator(task)(base)
                code = (f"```python\ndef {problem.entrypoint}():\n"
                        f"    values = np.repeat({base!r}, {size // len(base)}).tolist()\n"
                        "    print(evaluate_sequence(values))\n"
                        "    return values\n```")
                result = problem.compute_reward(code, ParentContext(), timeout_s=20)
                self.assertTrue(result.valid, result.msg + result.stdout)
                self.assertEqual(len(result.construction), size)
                self.assertAlmostEqual(float(result.stdout), direct, places=12)
                self.assertAlmostEqual(result.raw_score, direct, places=12)
                expected = 1 / (1e-8 + direct) if name == "ac1" else direct
                self.assertAlmostEqual(result.reward, expected, places=12)

    def test_fft_matches_authoritative_formula(self):
        rng = np.random.default_rng(2026)
        for module, official in ((fft_ac1, evaluate_sequence_ac1), (fft_ac2, evaluate_sequence_ac2)):
            for size in (1, 2, 7, 32, 129):
                for vector in (np.ones(size), rng.uniform(0.01, 2, size), np.eye(1, size).ravel()):
                    with self.subTest(problem=module.__name__, size=size):
                        self.assertAlmostEqual(module.fast_score(vector), official(vector.tolist()), places=12)
                        self.assertAlmostEqual(module.fast_score(np.repeat(vector, 2)),
                                               module.fast_score(vector), places=12)

    def test_gradients_against_central_differences(self):
        rng = np.random.default_rng(84)
        for module, objective in ((fft_ac1, fft_ac1.minimax_objective),
                                  (fft_ac2, fft_ac2.fractional_objective)):
            x = rng.uniform(0.2, 1.5, 23)
            context = {"deadline": time.monotonic() + 30, "nfft": next_fast_len(2 * len(x) - 1),
                       "score": module.fast_score(x), "ratio": module.fast_score(x),
                       "best": x.copy(), "temperature": 0.07}
            _, gradient = objective(x, context)
            numerical = np.empty_like(x)
            for index in range(len(x)):
                step = np.zeros_like(x)
                step[index] = 1e-6
                numerical[index] = (objective(x + step, context)[0] - objective(x - step, context)[0]) / 2e-6
            np.testing.assert_allclose(gradient, numerical, atol=2e-8, rtol=2e-6)

    def test_ac2_removes_only_exterior_zeros_without_changing_score(self):
        parent = np.array([0.0, 0.0, 2.0, 0.0, 0.3, 1.0, 0.0])
        answer, score = fft_ac2.polish(parent, time.monotonic() - 1)
        np.testing.assert_array_equal(answer, parent[2:6] / 2)
        self.assertAlmostEqual(score, evaluate_sequence_ac2(parent.tolist()), places=12)

    def test_ac1_prefix_and_support_moves(self):
        rng = np.random.default_rng(42)
        h = fft_ac1.fresh_shape(512, rng, "prefix")
        gap = np.flatnonzero(h == 0)
        self.assertGreater(len(gap), 0)
        prefix = h[:gap[0]]
        np.testing.assert_allclose(np.convolve(prefix, prefix)[:len(prefix)], h[0] ** 2)
        self.assertTrue(any(np.any(fft_ac1.perturb(h, rng)[gap]) for _ in range(64)))
        self.assertTrue(np.all(h[gap] == 0))

    def test_ac1_refines_each_family(self):
        from unittest.mock import patch
        # Isolate grid scheduling from optimizer timing. Repetition preserves the score.
        def unchanged(h, deadline, mode="coarse"):
            return h, fft_ac1.fast_score(h)

        with patch.object(fft_ac1, "polish", unchanged):
            results = list(fft_ac1.explore(np.random.default_rng(42), time.monotonic() + 10))
        for n in (1024, 2048, 4096):
            scores = [score for h, score in results if len(h) == n]
            self.assertEqual(len(scores), 3)
            self.assertTrue(np.isfinite(scores).all())
            if n > 1024:
                np.testing.assert_allclose(scores, previous, atol=1e-12)
            previous = scores

    def test_zero_budget_keeps_parent_and_does_not_resize_it(self):
        for module, entrypoint in ((fft_ac1, "propose_candidate"), (fft_ac2, "construct_function")):
            parent = np.linspace(0, 3, 300_000 if module is fft_ac1 else 524_288)
            module.height_sequence_1 = parent.copy()
            answer = getattr(module, entrypoint)(budget_s=0)
            self.assertIsInstance(answer, list)
            self.assertEqual(len(answer), len(parent))
            np.testing.assert_array_equal(module.height_sequence_1, parent)
            self.assertAlmostEqual(module.fast_score(np.asarray(answer)), module.fast_score(parent), places=12)

    def test_deadline_keeps_best_candidate(self):
        for module, entrypoint in ((fft_ac1, "propose_candidate"), (fft_ac2, "construct_function")):
            parent = np.linspace(0.05, 1, 129)
            module.height_sequence_1 = parent.copy()
            before = module.fast_score(parent)
            start = time.monotonic()
            answer = np.asarray(getattr(module, entrypoint)(budget_s=0.4))
            self.assertLess(time.monotonic() - start, 3.0)
            after = module.fast_score(answer)
            if module is fft_ac1:
                self.assertLessEqual(after, before + 1e-11)
            else:
                self.assertGreaterEqual(after, before - 1e-11)
            self.assertTrue(np.isfinite(answer).all())
            self.assertGreaterEqual(answer.min(), 0)
            self.assertLessEqual(answer.max(), 1000)

    def test_seed_prompt_and_refresh(self):
        for name in ("ac1", "ac2"):
            problem = ACInequalities(problem_config(name, 7))
            seed = problem.seed_states()[0]
            self.assertEqual(len(set(seed.construction)), 1)
            self.assertAlmostEqual(seed.raw_score, 2 if name == "ac1" else 2 / 3, places=12)
            prompt = problem.build_prompt(parent_context(seed))[0]["content"]
            self.assertIn("not yet run on this starting construction", prompt)
            self.assertNotIn("last code we ran", prompt)
            if name == "ac1":
                self.assertIn(seed.code, prompt)
                self.assertIn("BUDGET_SECONDS = 7.0", seed.code)
                self.assertIn("MAX_POINTS = 300000", seed.code)
                self.assertIn("Starting construction's upper bound (lower is better)", prompt)
                self.assertIn("Target: 1.5027.", prompt)
                self.assertIn("will have 1000 seconds to run", prompt)
            else:
                self.assertIn("600,000", prompt)
                self.assertIn("BUDGET_SECONDS = 7.0", prompt)
                self.assertNotIn("Suggested focus", prompt)
            refresh = problem.refresh_ac1_seed if name == "ac1" else problem.refresh_ac2_seed
            sampler = PUCTSampler(num_seeds=1, seed_states=[seed], problem_name=name,
                                  ac1_ttt_rollouts=name == "ac1", refresh_seed=refresh)
            sampler._states[0].code = "old starter"
            sampler._states[0].metrics = {}
            selected = sampler.sample_states(1, step_idx=0)[0]
            self.assertEqual(selected.code, seed.code)
            self.assertTrue(selected.metrics["ac_starter_program"])
            limit = AC1_MAX_POINTS if name == "ac1" else AC2_ARCHIVE_MAX_POINTS
            children = [State.make(1, seed.value, f"candidate_{length}", raw_score=seed.raw_score,
                                   construction_length=length)
                        for length in (262_144, limit, limit + 1)]
            self.assertEqual(sampler.update([(child, selected) for child in children], prune=False)["unique_new"], 2)

    def test_ac1_limit_applies_to_scoring_and_restored_parents(self):
        self.assertEqual(fft_ac1.MAX_POINTS, AC1_MAX_POINTS)
        self.assertEqual(fft_ac2.MAX_POINTS, AC2_MAX_POINTS)
        problem = ACInequalities(problem_config("ac1"))
        result = problem.score([1.] * 300_001, "")
        self.assertFalse(result.valid)
        self.assertEqual(result.failure_kind, "constraint")
        self.assertIn("300,001", result.msg)
        for ttt in (True, False):
            sampler = PUCTSampler(num_seeds=1, problem_name="ac1", ac1_ttt_rollouts=ttt,
                                  seed_states=problem.seed_states())
            parent = sampler.sample_states(1)[0]
            good = State.make(1, 0.65, "good", raw_score=1.53, construction=[1.] * 300_000)
            large = State.make(1, 0.66, "large", raw_score=1.52, construction=[1.] * 300_001)
            self.assertEqual(sampler.update([(good, parent), (large, parent)])["unique_new"], 1)
            checkpoint = sampler.state_dict()
            checkpoint["states"].append(asdict(large))
            sampler.load_state_dict(checkpoint)
            self.assertEqual(sampler.archive_size(), 2)
            self.assertEqual(sampler.best_state().id, good.id)
            self.assertEqual(len(sampler.best_state().construction), 300_000)

    def test_ac1_child_uses_previous_feedback_and_six_decimals(self):
        problem = ACInequalities(problem_config("ac1"))
        parent = ParentContext(code="def propose_candidate(): return [1.]",
                               construction=[1.], raw_score=1.5051333792676864,
                               previous_raw_score=1.7, observation="x"*600 + "final feedback")
        prompt = problem.build_prompt(parent)[0]["content"]
        self.assertIn("(lower is better): 1.700000 -> 1.505133\n", prompt)
        self.assertIn("final feedback", prompt)
        self.assertIn(parent.code, prompt)
        self.assertNotIn("starter search program", prompt)
        self.assertNotIn("minimax_objective", prompt)

    def test_default_prompt_precision_is_unchanged(self):
        parent = ParentContext(code="pass", raw_score=1.23456789123)
        normal = render_state_context("score", 2.0, parent)
        precise = render_state_context("score", 2.0, parent, score_precision=12)
        self.assertIn("1.234568", normal)
        self.assertIn("1.234567891230", precise)
        self.assertIn("last code we ran", precise)

    def test_worker_bundle_can_render_starters_locally(self):
        from evaluation.nibi import source_bundle

        files = source_bundle()
        with tempfile.TemporaryDirectory(prefix="ac-starter-bundle-") as directory:
            for relative, source in files.items():
                path = Path(directory, relative)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            check = (
                "from examples.ac_inequalities.seeds import fft_seed_program\n"
                "for name in ('ac1', 'ac2'):\n"
                "    source = fft_seed_program(name, 7)\n"
                "    assert 'BUDGET_SECONDS = 7.0' in source\n"
                "    compile(source, name, 'exec')\n"
            )
            result = subprocess.run([sys.executable, "-c", check], cwd=directory,
                                    env={**os.environ, "PYTHONPATH": directory},
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_iterative_parent_handoff_through_real_sandbox_and_checkpoint(self):
        for name in ("ac1", "ac2"):
            problem = ACInequalities(problem_config(name, 1))
            seed = problem.seed_states()[0]
            refresh = problem.refresh_ac1_seed if name == "ac1" else problem.refresh_ac2_seed
            sampler = PUCTSampler(num_seeds=1, seed_states=[seed], problem_name=name,
                                  ac1_ttt_rollouts=name == "ac1", refresh_seed=refresh, puct_c=0)
            selected = sampler.sample_states(1, step_idx=0)[0]
            initial = ParentContext(code=selected.code, raw_score=selected.raw_score,
                                    construction=selected.construction, metrics=selected.metrics)
            result = problem.compute_reward(selected.code, initial, timeout_s=15)
            self.assertTrue(result.valid, result.msg + "\n" + result.stdout)
            self.assertIsInstance(result.construction, list)
            self.assertLessEqual(len(result.construction), AC1_MAX_POINTS if name == "ac1" else AC2_MAX_POINTS)
            child = State.make(1, result.reward, result.code,
                               parents=[{"id": selected.id, "timestep": selected.timestep}],
                               raw_score=result.raw_score, construction=result.construction,
                               observation=result.stdout)
            self.assertEqual(sampler.update([(child, selected)])["unique_new"], 1)

            restored = PUCTSampler(num_seeds=1, seed_states=[seed], problem_name=name,
                                   ac1_ttt_rollouts=name == "ac1", refresh_seed=refresh, puct_c=0)
            restored.load_state_dict(sampler.state_dict())
            next_parent = restored.sample_states(1, step_idx=1)[0]
            self.assertEqual(next_parent.id, child.id)
            self.assertEqual(next_parent.construction, result.construction)
            context = ParentContext(code=next_parent.code, raw_score=next_parent.raw_score,
                                    previous_raw_score=next_parent.previous_raw_score,
                                    construction=next_parent.construction,
                                    observation=next_parent.observation, metrics=next_parent.metrics)
            prompt = problem.build_prompt(context)[0]["content"]
            self.assertIn("last code we ran", prompt)
            self.assertNotIn("not yet run on this starting construction", prompt)
            second = problem.compute_reward(next_parent.code, context, timeout_s=15)
            self.assertTrue(second.valid, second.msg + "\n" + second.stdout)
            self.assertGreaterEqual(second.reward, result.reward - 1e-11)


def benchmark(name, budget, output):
    config = problem_config(name, budget)
    problem = ACInequalities(config)
    seed = problem.seed_states()[0]
    program_hash = hashlib.sha256(fft_seed_program(name, config["budget_s"]).encode()).hexdigest()
    started = time.monotonic()
    result = problem.compute_reward(seed.code, parent_context(seed), timeout_s=config["budget_s"] + 100)
    report = {
        "problem": name, "budget_s": config["budget_s"], "eval_cpus": 2,
        "elapsed_including_verification_s": time.monotonic() - started,
        "starting_score": seed.raw_score, "starting_points": len(seed.construction),
        "valid": result.valid, "score": result.raw_score,
        "points": len(result.construction or []), "message": result.msg,
        "program_sha256": program_hash,
        "stdout": result.stdout,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    if result.construction:
        np.save(output.with_suffix(".npy"), result.construction)
    print(json.dumps({key: value for key, value in report.items() if key != "stdout"}), flush=True)
    if not result.valid:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("ac1", "ac2"))
    parser.add_argument("--budget", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.budget is not None and args.budget <= 0:
        parser.error("--budget must be a positive integer number of seconds")
    if args.benchmark:
        if args.output is None:
            parser.error("--benchmark requires --output")
        benchmark(args.benchmark, args.budget, args.output)
    else:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
