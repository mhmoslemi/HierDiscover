"""
Propose a step‑function (non‑negative sequence) with minimal
``evaluate_sequence`` score.

The algorithm works in four stages:

1. **Initialisation** – take the previously discovered best sequence
   (global ``height_sequence_1`` if present) or a simple uniform start.
2. **Linear‑programming improvement** – repeatedly solve the LP
   ``max Σ b_j``  subject to ``b_j≥0`` and ``(f*b)_k ≤ M`` where
   ``M = max (f*f)``.  The solution is mixed with the current
   sequence (small step size) and projected onto the simplex
   (fixed L1‑norm).  This is the method described in the statement and
   is very effective at reducing the convolution peak.
3. **Smooth surrogate gradient descent** – a projected (momentum) gradient
   descent on the log‑sum‑exp surrogate of the max‑convolution, with a
   slowly increasing smoothing parameter β.
4. **Final stochastic hill‑climber** – random pairwise mass transfers
   (simulated‑annealing style) that exploit any remaining tiny improvements.

All phases respect the supplied time budget (default 1000 s) and keep a
tiny safety margin before returning the best sequence found.
"""

import math
import time
import random
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Helper: evaluate a candidate that already respects the target sum
# ----------------------------------------------------------------------
def eval_fixed(seq: np.ndarray) -> float:
    """Call the supplied black‑box evaluator (expects a list)."""
    return float(evaluate_sequence(seq.tolist()))


# ----------------------------------------------------------------------
# Helper: weighted gradient of the log‑sum‑exp surrogate of max
# ----------------------------------------------------------------------
def weighted_gradient(seq: np.ndarray, beta: float) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) )."""
    n = seq.size
    conv = np.convolve(seq, seq)          # length 2n‑1
    cmax = conv.max()
    w_raw = np.exp(beta * (conv - cmax))
    w = w_raw / w_raw.sum()
    rev = seq[::-1]
    tmp = np.convolve(rev, w, mode='full')
    grad = 2.0 * tmp[n - 1:n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Helper: sub‑gradient of the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_max(seq: np.ndarray, max_indices: np.ndarray) -> np.ndarray:
    """Sub‑gradient of max_i (a*a)_i."""
    n = seq.size
    if max_indices.size == 0:
        return np.zeros_like(seq)
    w = np.zeros(2 * n - 1, dtype=float)
    w[max_indices] = 1.0 / max_indices.size
    rev = seq[::-1]
    tmp = np.convolve(rev, w, mode='full')
    grad = 2.0 * tmp[n - 1:n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Phase‑2: LP improvement (one iteration step)
# ----------------------------------------------------------------------
def lp_improve_step(f: np.ndarray, target_sum: float, M: float) -> np.ndarray:
    """
    Given current sequence f and its max‑convolution value M,
    solve the LP that maximises Σb_j under (f*b)_k ≤ M,
    then return a mixed candidate (1‑t)·f + t·g (g is the scaled LP solution).
    If the LP does not yield any improvement, None is returned.
    """
    n = f.size
    # Build the convolution matrix A where A @ b = f * b
    A = np.zeros((2 * n - 1, n), dtype=float)
    for i in range(n):
        A[i:i + n, i] = f
    # Linear programme: maximise 1ᵀb  <=> minimise -1ᵀb
    c = -np.ones(n, dtype=float)
    b_ub = M * np.ones(2 * n - 1, dtype=float)
    bounds = [(0.0, None)] * n
    # Solve – use the high‑performance HiGHS solver
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        return None
    b = res.x
    if b.sum() <= f.sum() + 1e-12:
        # No extra mass can be placed without breaking the bound.
        return None
    # Scale b to the required L1‑norm (target_sum)
    g = b * (target_sum / b.sum())
    # Mix – a conservative step keeps the monotonic decrease safe.
    t = 0.2                                          # mixing weight
    cand = (1.0 - t) * f + t * g
    # Numerical drift may break the simplex; re‑project just in case.
    cand = simplex_projection(cand, target_sum)
    return cand


# ----------------------------------------------------------------------
# Main entry point required by the grader
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence``.  The routine respects the time budget and
    returns the best sequence found as a plain list of floats.
    """
    # ----- reproducibility -------------------------------------------------
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # reserve a tiny safety margin
    deadline = start_time + budget_s - 0.3

    # ----- problem size ----------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 1900                     # a value that works well with the previous run
        init_seq = None

    target_sum = math.sqrt(2.0 * n)   # the L1‑norm implied by the scorer

    # ----- initialise best candidate ----------------------------------------
    if init_seq is not None:
        best_seq = init_seq.copy()
        best_seq = best_seq * (target_sum / best_seq.sum())
    else:
        best_seq = np.full(n, target_sum / n)

    best_score = eval_fixed(best_seq)
    print(f"[init] length={n}, initial score={best_score:.6f}")

    # ----------------------------------------------------------------------
    # Phase‑1 – cheap parametric families (very light sweep, just in case)
    # ----------------------------------------------------------------------
    # The sweep is deliberately tiny – the heavy lifting is done later.
    if time.time() < deadline:
        dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
        for beta in np.logspace(-2, 1, 12):
            cand = 1.0 / (1.0 + beta * dist)          # simple U‑shape
            cand = cand * (target_sum / cand.sum())
            score = eval_fixed(cand)
            if score < best_score:
                best_seq, best_score = cand, score
                print(f"[phase‑1] U‑shape β={beta:.3g} → {score:.6f}")
            if time.time() > deadline:
                break

    # ----------------------------------------------------------------------
    # Phase‑2 – linear‑programming driven improvement
    # ----------------------------------------------------------------------
    lp_iters = 0
    while time.time() < deadline:
        conv = np.convolve(best_seq, best_seq)
        M = conv.max()
        cand = lp_improve_step(best_seq, target_sum, M)
        if cand is None:
            break
        cand_score = eval_fixed(cand)
        lp_iters += 1
        if cand_score < best_score:
            best_seq, best_score = cand, cand_score
            print(f"[LP {lp_iters:03d}] improved score = {cand_score:.6f}")
        else:
            # No improvement – abort LP phase
            break
        # safety stop in case the LP loop would run forever
        if lp_iters >= 150:
            break

    # ----------------------------------------------------------------------
    # Phase‑3 – smooth log‑sum‑exp surrogate gradient descent
    # ----------------------------------------------------------------------
    seq = best_seq.copy()
    momentum = np.zeros_like(seq)
    mu = 0.9                     # momentum coefficient
    alpha0 = 0.6                 # base step‑size factor
    beta_start = 2.0
    beta_end = 500.0
    it = 0
    last_improve = 0
    max_iters_phase3 = 200000

    while time.time() < deadline and it < max_iters_phase3:
        it += 1
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / 80000.0)
        grad = weighted_gradient(seq, beta)
        # make the gradient tangent to the simplex (zero‑mean)
        grad -= grad.mean()
        momentum = mu * momentum - grad
        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        cand_score = eval_fixed(seq_new)

        if cand_score < best_score:
            best_score, best_seq, last_improve = cand_score, seq_new.copy(), it
            print(f"[phase‑3] iter {it:06d} → new best = {cand_score:.6f}")
            if best_score <= 1.503:
                print("[phase‑3] target reached, exiting early")
                break
        seq = seq_new

        # occasional jitter to escape flat regions
        if it % 1000 == 0 and it - last_improve > 4000:
            eps = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[phase‑3] iter {it:06d} – jitter injected")

    # ----------------------------------------------------------------------
    # Phase‑4 – stochastic mass‑transfer hill climbing (annealing style)
    # ----------------------------------------------------------------------
    seq = best_seq.copy()
    eps_start = 0.02 * target_sum / n
    eps_end = 0.0003 * target_sum / n
    hill_iters = 0

    while time.time() < deadline:
        elapsed = time.time() - start_time
        frac = min(1.0, elapsed / budget_s)
        eps = eps_start * (1.0 - frac) + eps_end * frac

        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        if i == j or seq[i] < eps:
            continue

        cand = seq.copy()
        cand[i] -= eps
        cand[j] += eps
        # sum is preserved, non‑negativity holds by construction
        cand_score = eval_fixed(cand)

        if cand_score < best_score:
            best_score, best_seq, seq = cand_score, cand.copy(), cand.copy()
            hill_iters += 1
            print(f"[hill‑climb] #{hill_iters} new best = {cand_score:.6f}")

    print(f"Search finished – best score = {best_score:.6f}")
    return best_seq.tolist()