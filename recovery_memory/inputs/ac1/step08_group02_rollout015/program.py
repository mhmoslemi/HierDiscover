"""
Step‑function optimiser using linear‑programming refinement.

The algorithm starts from a warm‑start (the best sequence seen so far, if any)
and repeatedly solves a linear programme:

    maximise   Σ g_j
    subject to   0 ≤ g_j,
                 (f * g)_k ≤ M   (all k)

where `f` is the current sequence and `M` is its maximal auto‑convolution.
The optimiser scales the LP solution to the required ℓ₁‑norm and mixes it
with the current sequence.  This reduces the peak of the auto‑convolution.
After a few LP steps a cheap mass‑transfer hill‑climber is applied.
The whole procedure respects the global 1000 s deadline and returns the
best sequence found.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from numpy.fft import rfft, irfft
from scipy.linalg import toeplitz
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector *v* onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # sorted descending
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast full linear convolution (real FFT)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast score = maximal entry of the auto‑convolution (assumes sum>0)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return the maximal entry of the auto‑convolution of *seq*."""
    sum_a = seq.sum()
    if sum_a <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Build the convolution constraint matrix A for (f * g)_k ≤ M.
# A has shape (2n‑1, n) and satisfies A @ g = f * g.
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """Construct Toeplitz matrix representing convolution with *f*."""
    n = f.shape[0]
    col = np.concatenate([f, np.zeros(n - 1)])
    row = np.concatenate([f[:1], np.zeros(n - 1)])
    return toeplitz(col, row)


# ----------------------------------------------------------------------
# Linear‑programming refinement step.
# Returns a (potentially) improved sequence and its max‑convolution.
# ----------------------------------------------------------------------
def lp_refine(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_outer_iters: int = 30,
) -> Tuple[np.ndarray, float]:
    """Iteratively improve *seq* by solving LPs, respecting *deadline*."""
    best_seq = seq.copy()
    best_val = fast_score(best_seq)
    n = best_seq.shape[0]
    outer = 0

    while time.time() < deadline - 2.0 and outer < max_outer_iters:
        outer += 1
        M = fast_score(best_seq)                     # current peak
        A = build_conv_matrix(best_seq)              # (2n‑1)×n matrix
        b = np.full(2 * n - 1, M)

        # maximise Σ g_j  ⇔ minimise Σ (-g_j)
        c = -np.ones(n)

        res = linprog(
            c,
            A_ub=A,
            b_ub=b,
            bounds=[(0, None)] * n,
            method="highs",
            options={"presolve": True},
        )

        if not res.success:
            print("[LP] linprog failed:", res.message)
            break

        g = res.x
        sum_g = g.sum()
        if sum_g <= 1e-12:          # LP could not place any mass
            print("[LP] zero sum_g – stopping.")
            break

        # scale to the required ℓ₁ norm
        g_scaled = g * (target_sum / sum_g)

        # simple mixing (t = 0.5 gives a fairly aggressive step)
        t = 0.5
        cand = (1 - t) * best_seq + t * g_scaled
        cand = simplex_projection(cand, target_sum)   # enforce exact sum & non‑negativity
        cand_val = fast_score(cand)

        if cand_val < best_val - 1e-12:
            best_val = cand_val
            best_seq = cand
            print(f"[LP] iter {outer} improved max = {best_val:.6f}")
        else:
            # No improvement – stop early
            break

    return best_seq, best_val


# ----------------------------------------------------------------------
# Simple hill‑climber (pairwise mass transfers) with variable step size
# ----------------------------------------------------------------------
def hill_climb(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
) -> np.ndarray:
    """Mass‑transfer hill‑climber; improves *seq* until *deadline*."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_val = fast_score(best_seq)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue

        # Step size: a modest fraction of the source mass, bounded
        eps = min(0.005 * target_sum / n, 0.5 * best_seq[i])

        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps  # mass preserved

        cur_val = fast_score(cand)
        if cur_val < best_val:
            best_val = cur_val
            best_seq = cand
            print(f"[HC] new best max = {best_val:.6f}")

    return best_seq


# ----------------------------------------------------------------------
# Main optimisation driver for a single length
# ----------------------------------------------------------------------
def optimise_length(
    n: int,
    init_seq: np.ndarray | None,
    deadline: float,
) -> Tuple[np.ndarray, float]:
    """
    Optimise a sequence of length *n* within the remaining time.
    Returns the best sequence (ℓ₁‑normalised) and its max‑convolution value.
    """
    target_sum = math.sqrt(2.0 * n)

    if init_seq is not None:
        cur_seq = simplex_projection(np.asarray(init_seq, dtype=float), target_sum)
    else:
        cur_seq = np.random.gamma(0.7, size=n)
        cur_seq = simplex_projection(cur_seq, target_sum)

    # Run a few LP refinements (each consumes at most a few seconds)
    while time.time() < deadline - 5.0:
        slice_deadline = time.time() + min(25.0, deadline - time.time() - 5.0)
        cur_seq, cur_val = lp_refine(cur_seq, target_sum, slice_deadline, max_outer_iters=12)
        # quick hill‑climb polishing
        if time.time() < deadline - 2.0:
            cur_seq = hill_climb(cur_seq, target_sum, deadline - 2.0)
            cur_val = fast_score(cur_seq)
        # stop if we are close to the theoretical target 1.503
        if cur_val < 1.503:
            break

    return cur_seq, fast_score(cur_seq)


# ----------------------------------------------------------------------
# Entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence`` within the allocated time budget.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # ------------------------------------------------------------------
    # Determine initial length (reuse previous best if available)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n_start = prev_seq.shape[0]
    else:
        prev_seq = None
        n_start = 2000

    # we will try the current length and, time permitting, a modestly larger one
    candidate_lengths = [n_start]
    if time.time() < deadline - 200.0:
        candidate_lengths.append(int(n_start * 1.3))   # ~30 % larger

    best_overall_seq = None
    best_overall_val = np.inf
    best_overall_n = None

    for n in candidate_lengths:
        if time.time() >= deadline - 2.0:
            break

        # initialise sequence for this length
        if prev_seq is not None and n == n_start:
            init_seq = prev_seq.copy()
        elif prev_seq is not None and n > n_start:
            # pad with zeros then project
            init_seq = np.concatenate([prev_seq, np.zeros(n - n_start)])
        else:
            init_seq = None

        # allocate time slice (≈ 1/len(candidate_lengths) of the remaining budget)
        remaining = deadline - time.time()
        slice_deadline = time.time() + min(remaining * 0.45, 180.0)

        seq, val = optimise_length(n, init_seq, slice_deadline)

        print(f"[LEN] n={n} – best max after optimisation = {val:.6f}")

        if val < best_overall_val:
            best_overall_val = val
            best_overall_seq = seq.copy()
            best_overall_n = n

    # ------------------------------------------------------------------
    # Final safety projection & clipping
    # ------------------------------------------------------------------
    if best_overall_seq is None:
        raise RuntimeError("No candidate sequence generated")

    target_sum = math.sqrt(2.0 * best_overall_n)
    best_overall_seq = simplex_projection(best_overall_seq, target_sum)
    best_overall_seq = np.clip(best_overall_seq, 0.0, 1000.0)

    # ------------------------------------------------------------------
    # Evaluate with the real (security‑checked) function
    # ------------------------------------------------------------------
    try:
        true_score = evaluate_sequence(best_overall_seq.tolist())
    except Exception as exc:  # pragma: no cover
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", exc)

    print(
        f"\nSearch finished – best fast score = {best_overall_val:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {best_overall_n}"
    )

    # Export the sequence for potential reuse in later runs
    globals()["height_sequence_1"] = best_overall_seq.tolist()
    return best_overall_seq.tolist()