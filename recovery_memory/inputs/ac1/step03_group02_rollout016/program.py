"""
Hybrid LP‑driven flattening + light simulated‑annealing.

The algorithm keeps a non‑negative vector `a` on the ℓ₁‑simplex
(∑a = √(2 n)).  For the current shape it solves the linear program

    maximise   ∑ g_j
    subject to   (a * g)_k ≤ M   for all k,
                 g_j ≥ 0

where `M = max(a*a)` and `*` denotes the full self‑convolution.
The LP tells us how much additional mass can be placed in the
low‑value entries without raising the convolution peak.  The solution
`g` is scaled to the target ℓ₁‑norm and mixed with `a`.  This convex
combination strictly reduces the peak unless a stationary point is
reached.  The loop is repeated while time permits (typically a few
dozen LP solves).  Finally a short simulated‑annealing / hill‑climb
polish refines the result.

All numbers are projected onto the simplex after every update, so
the evaluator’s safety checks are satisfied.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project `v` onto the simplex {x ≥ 0, sum(x)=z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # re‑normalise to eliminate tiny numeric drift
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a*a using an FFT of power‑of‑two length."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _build_toeplitz_matrix(a: np.ndarray) -> np.ndarray:
    """
    Build the (2n‑1)×n matrix `T` such that `T @ g = a * g`.
    Entry T[k,i] = a_{k‑i} for 0 ≤ i ≤ n‑1, 0 ≤ k ≤ 2n‑2,
    with out‑of‑range indices treated as 0.
    """
    n = a.shape[0]
    # first column = a padded with zeros, first row = a[0] followed by zeros
    first_col = np.concatenate([a, np.zeros(n - 1, dtype=a.dtype)])
    first_row = np.concatenate([a[:1], np.zeros(n - 1, dtype=a.dtype)])
    return toeplitz(first_col, first_row)


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises
    `evaluate_sequence`.  The method consists of:

    1.  Initialise a random (or interpolated) vector on the ℓ₁‑simplex.
    2.  Repeatedly:
        * compute the current maximal self‑convolution M,
        * solve the LP that packs as much extra mass as possible
          under the bound (a * g) ≤ M,
        * scale the LP solution to the target ℓ₁‑norm,
        * mix it with the current vector,
        * project back onto the simplex.
       The loop stops when no improvement is possible or the time budget
       is exhausted.
    3.  A brief simulated‑annealing / hill‑climbing phase fine‑tunes
        the final vector.
    The best sequence encountered is returned as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a few seconds slack for the final evaluation
    deadline = start_time + budget_s - 5.0

    # ------------------------------------------------------------------
    # Determine problem size
    base_seq = globals().get("height_sequence_1")
    if base_seq is not None:
        base_seq = np.asarray(base_seq, dtype=float)
        n0 = base_seq.size
    else:
        n0 = 1500

    # Target length – a compromise between quality and LP cost.
    n_target = min(3000, max(2000, int(1.8 * n0)))
    n = n_target

    # ------------------------------------------------------------------
    # Initialise a on the ℓ₁‑simplex (sum = √(2 n))
    if base_seq is not None:
        # Linear interpolation to the new length
        x_old = np.arange(base_seq.size)
        x_new = np.linspace(0, base_seq.size - 1, n)
        a = np.interp(x_new, x_old, base_seq)
    else:
        a = np.random.rand(n)

    target_sum = math.sqrt(2.0 * n)
    a = _project_to_simplex(a, target_sum)

    # ------------------------------------------------------------------
    # Book‑keeping
    best_a = a.copy()
    conv = _max_convolution(a)
    cur_max = conv.max()            # because sum is normalised, this equals the score
    best_max = cur_max
    iter_lp = 0
    last_improve = 0
    max_no_improve = 30_000        # after this many LP attempts we restart

    # ------------------------------------------------------------------
    # Main LP‑driven flattening loop
    while time.time() < deadline:
        iter_lp += 1

        # Re‑compute convolution and bound M
        conv = _max_convolution(a)
        M = conv.max()

        # Build Toeplitz matrix for the convolution constraints
        A = _build_toeplitz_matrix(a)               # shape (2n‑1, n)
        b = np.full(2 * n - 1, M, dtype=np.float64)

        # Objective: maximise sum(g)  →  minimise -1·g
        c = -np.ones(n, dtype=np.float64)

        # Solve LP
        res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
        # Free large matrix early
        del A

        if not res.success:
            print(f"[LP {iter_lp}] linprog failed – aborting LP phase.")
            break

        g0 = res.x
        sum_g0 = g0.sum()

        # If the LP cannot increase the ℓ₁‑norm, we are at a stationary point
        if sum_g0 <= target_sum * (1.0 + 1e-9):
            print(f"[LP {iter_lp}] No ℓ₁‑norm increase (sum_g0={sum_g0:.6f}) – stop.")
            break

        # Scale g to the target ℓ₁‑norm
        g = g0 * (target_sum / sum_g0)

        # Mix a and g.  A moderate mixing factor gives rapid descent,
        # later we fall back to smaller factors if needed.
        mixed = False
        for t in (0.5, 0.3, 0.1, 0.05):
            a_candidate = (1.0 - t) * a + t * g
            a_candidate = _project_to_simplex(a_candidate, target_sum)
            new_max = _max_convolution(a_candidate).max()
            if new_max < cur_max - 1e-12:
                a = a_candidate
                cur_max = new_max
                mixed = True
                if cur_max < best_max - 1e-12:
                    best_max = cur_max
                    best_a = a.copy()
                    last_improve = iter_lp
                    print(f"[LP {iter_lp}] improvement: cur_max={cur_max:.6f}")
                break
        if not mixed:
            # No improvement with the current g – try a tiny random perturbation
            a += np.random.randn(n) * (target_sum * 0.001)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)

        # Stagnation handling
        if iter_lp - last_improve > max_no_improve:
            # Random restart around the best found point
            a = best_a.copy()
            a += np.random.randn(n) * (target_sum * 0.003)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            last_improve = iter_lp
            print(f"[LP {iter_lp}] restart due to stagnation (cur_max={cur_max:.6f})")

        # Early exit if we have already crossed the target bound
        if cur_max < 1.503:
            print(f"[LP {iter_lp}] reached target bound cur_max={cur_max:.6f}")
            break

    # ------------------------------------------------------------------
    # Light SA / hill‑climbing polish (few thousand cheap moves)
    a = best_a.copy()
    conv = _max_convolution(a)
    cur_max = conv.max()
    n = a.shape[0]

    for step in range(5_000):
        i, j = np.random.choice(n, 2, replace=False)
        if a[i] <= 0.0:
            continue
        # Transfer a small proportion of mass from i to j
        eps = a[i] * 0.004
        conv_cand = conv.copy()
        # Update convolution incrementally (same pattern as the previous code)
        conv_cand[i:i + n] -= 2.0 * eps * a
        conv_cand[j:j + n] += 2.0 * eps * a
        conv_cand[2 * i] += eps * eps
        conv_cand[2 * j] += eps * eps
        conv_cand[i + j] -= 2.0 * eps * eps
        new_max = conv_cand.max()
        if new_max < cur_max:
            a[i] -= eps
            a[j] += eps
            conv = conv_cand
            cur_max = new_max

    # ------------------------------------------------------------------
    # Final evaluation (the evaluator also caps values to [0,1000] and
    # forces non‑negativity, so our vector is already safe)
    final_score = evaluate_sequence(a.tolist())
    total_time = time.time() - start_time
    print(f"[DONE] time={total_time:.1f}s  final_score={final_score:.6f}  peak={cur_max:.6f}")

    # Return a plain Python list
    return a.tolist()