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

from examples.ac_inequalities import fft_ac1, fft_ac2
from examples.ac_inequalities.seeds import fft_seed_program
from problems.ac_inequalities import (
    ACInequalities, evaluate_sequence_ac1, evaluate_sequence_ac2,
)
from problems.base import ParentContext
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


class SeedNumerics(unittest.TestCase):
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

    def test_zero_budget_keeps_parent_and_does_not_resize_it(self):
        for module, entrypoint in ((fft_ac1, "propose_candidate"), (fft_ac2, "construct_function")):
            parent = np.linspace(0, 3, 524_288)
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

    def test_seed_prompt_and_refresh_use_current_program(self):
        for name in ("ac1", "ac2"):
            problem = ACInequalities(problem_config(name, 7))
            seed = problem.seed_states()[0]
            self.assertEqual(len(set(seed.construction)), 1)
            self.assertAlmostEqual(seed.raw_score, 2 if name == "ac1" else 2 / 3, places=12)
            prompt = problem.build_prompt(parent_context(seed))[0]["content"]
            self.assertIn("600,000", prompt)
            self.assertIn("not yet run on this starting construction", prompt)
            self.assertIn("BUDGET_SECONDS = 7.0", prompt)
            self.assertNotIn("last code we ran", prompt)
            refresh = problem.refresh_ac1_seed if name == "ac1" else problem.refresh_ac2_seed
            sampler = PUCTSampler(num_seeds=1, seed_states=[seed], problem_name=name,
                                  ac1_ttt_rollouts=name == "ac1", refresh_seed=refresh)
            sampler._states[0].code = "old starter"
            sampler._states[0].metrics = {}
            selected = sampler.sample_states(1, step_idx=0)[0]
            self.assertEqual(selected.code, seed.code)
            self.assertTrue(selected.metrics["ac_starter_program"])
            children = [State.make(1, seed.value, f"candidate_{length}", raw_score=seed.raw_score,
                                   construction_length=length) for length in (524_288, 600_000, 600_001)]
            self.assertEqual(sampler.update([(child, selected) for child in children], prune=False)["unique_new"], 2)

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
            self.assertLessEqual(len(result.construction), 600_000)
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
