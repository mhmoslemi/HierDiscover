"""Check the numerical code shown to AC solvers and their pipeline context."""

import numpy as np
import pytest
from scipy.optimize import minimize

from problems.ac_inequalities import (
    ACInequalities, evaluate_sequence_ac1, evaluate_sequence_ac2,
)
from problems.base import ParentContext
from prompts.task.ac_common import NUMERICAL_KERNEL
from prompts.utils import render_state_context


def reference_kernel():
    namespace = {}
    code = NUMERICAL_KERNEL.split("```python\n", 1)[1].split("```", 1)[0]
    exec(compile(code, "<AC prompt kernel>", "exec"), namespace)
    return namespace["ac_value_gradient"]


@pytest.mark.parametrize("task,evaluate", [
    ("ac1", evaluate_sequence_ac1), ("ac2", evaluate_sequence_ac2),
])
@pytest.mark.parametrize("a", [
    [1.0], [0.2, 1.7], [0.0, 0.3, 0.0, 2.0, 0.4, 0.0, 0.0],
    np.random.default_rng(4).uniform(0.1, 2.0, 31).tolist(),
])
def test_hard_score_matches_authoritative_evaluator_and_invariances(task, evaluate, a):
    kernel = reference_kernel()
    a = np.array(a)
    score = kernel(a, 100.0, task)[2]
    assert score == pytest.approx(evaluate(a.tolist()), abs=2e-13)
    for transformed in (a * 0.0001, a * 10000, np.repeat(a, 2)):
        assert kernel(transformed, 100.0, task)[2] == pytest.approx(score, abs=2e-13)
    if task == "ac2":
        assert kernel(np.pad(a, (2, 3)), 100.0, task)[2] == pytest.approx(score, abs=2e-13)


@pytest.mark.parametrize("task,lam", [("ac1", None), ("ac2", None), ("ac2", 0.94)])
@pytest.mark.parametrize("beta", [1.0, 50.0, 10000.0])
@pytest.mark.parametrize("n", [1, 2, 11, 24])
def test_analytic_gradient_including_normalization(task, lam, beta, n):
    kernel = reference_kernel()
    rng = np.random.default_rng(19 + n)
    a = rng.uniform(0.2, 1.5, n)
    direction = rng.normal(size=n)
    direction /= np.linalg.norm(direction)
    _, gradient, _ = kernel(a, beta, task, lam)
    eps = 1e-6
    numerical = (kernel(a + eps * direction, beta, task, lam)[0]
                 - kernel(a - eps * direction, beta, task, lam)[0]) / (2 * eps)
    assert np.dot(gradient, direction) == pytest.approx(numerical, abs=2e-6, rel=2e-6)


@pytest.mark.parametrize("task", ["ac1", "ac2"])
def test_reference_kernel_supports_actual_lbfgs_refinement(task):
    kernel = reference_kernel()
    a = np.random.default_rng(22).uniform(0.1, 1.0, 24)
    a /= a.sum()
    initial = kernel(a, 32.0, task)[2]
    best = initial

    def objective(x, beta):
        nonlocal best
        loss, gradient, score = kernel(x, beta, task)
        best = min(best, score) if task == "ac1" else max(best, score)
        return loss, gradient

    for beta in (32.0, 128.0, 512.0):
        a = minimize(objective, a, args=(beta,), jac=True, method="L-BFGS-B",
                     bounds=[(0.0, 1.0)] * len(a),
                     options={"maxiter": 60, "ftol": 1e-12}).x
    improvement = initial - best if task == "ac1" else best - initial
    assert improvement > 1e-3


@pytest.mark.parametrize("task,budget,direction", [
    ("ac1", 1000, "lower"), ("ac2", 1400, "higher"),
])
@pytest.mark.parametrize("previous", [None, 1.508])
def test_prompt_uses_actual_budget_direction_precision_and_configured_target(task, budget, direction, previous):
    problem = ACInequalities(dict(problem_type=task, budget_s=budget,
                                  sandbox_timeout_s=budget + 100, eval_cpus=2, target=1.5027))
    parent = ParentContext(code="def prior(): pass", raw_score=1.507725244289,
                           previous_raw_score=previous, construction=[0.5] * 1024,
                           observation="x" * 600 + " retained final feedback")
    prompt = problem.build_prompt(parent)[0]["content"]
    assert f"search budget is {budget} seconds" in prompt
    assert "up to 2 CPU(s)" in prompt
    assert f"({direction} is better)" in prompt
    assert "1.507725244289" in prompt
    assert "Target: 1.5027" in prompt
    assert "retained final feedback" in prompt
    assert prompt.count("def ac_value_gradient(") == 1
    assert "not pre-imported" in prompt
    assert "{runtime_guidance}" not in prompt
    assert ("1,000 to 500,000" in prompt) == (task == "ac2")


def test_archive_mode_and_sandbox_cap_are_reflected_in_prompt():
    problem = ACInequalities(dict(problem_type="ac1", ac1_archive_seed=0,
                                  budget_s=1000, sandbox_timeout_s=800, eval_cpus=2))
    prompt = problem.build_prompt(ParentContext())[0]["content"]
    assert "1,000 to 500,000" in prompt
    assert "search budget is 800 seconds" in prompt
    plain = ACInequalities(dict(problem_type="ac1")).build_prompt(ParentContext())[0]["content"]
    assert "no construction-length filter" in plain


def test_unrelated_tasks_keep_existing_feedback_precision():
    text = render_state_context("metric", 1.0, ParentContext(raw_score=0.123456789))
    assert "0.123457" in text
    assert "0.123456789" not in text
