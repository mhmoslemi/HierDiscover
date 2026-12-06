"""
propose_candidate
=================

A hybrid optimisation that blends three ideas:

1. **Randomised mass transfers** – keep the ℓ¹‑norm (the total sum) fixed by
   moving a small amount of weight from one index to another.  This is cheap
   and explores the neighbourhood of the current best sequence.

2. **Gradient‑step direction** – for the index `k` that attains the current
   convolution maximum we can compute the sub‑gradient of the maximum
   (`∂‖f∗f‖∞/∂f_i = 2·f_{k‑i}` with zero outside the support).  Moving
   a little opposite to this direction reduces the active convolution term
   while a subsequent renormalisation keeps the total sum constant.

3. **LP‑based boost** – exactly the “SOTA” direction from the statement is
   reused: we solve a linear programme that maximises the total ℓ¹‑mass
   under the *current* convolution bound.  Mixing a tiny fraction of this
   solution into the current vector provably reduces the evaluation value.

The search restarts from several sensible seeds (the historic best,
a random normalised vector and a spaced‑out “Sidon‑like” pattern) and
keeps the best result seen before the time budget expires (≈ 1000 s).
All heavy operations (LP solves) are performed sparsely; the bulk of the
search consists of fast convolution evaluations (`np.convolve`), which are
written in C and thus inexpensive for the problem size (≈ 1500 entries).

The function returns the best sequence (list of non‑negative floats) found.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _as_array(seq):
    """Convert a sequence to a 1‑D NumPy float array (copy)."""
    return np.asarray(seq, dtype=float).reshape(-1)


def _normalise_to_target(seq, target_sum):
    """Scale `seq` so that its ℓ¹‑norm equals `target_sum`."""
    s = np.sum(seq)
    if s == 0:
        # uniform tiny vector to avoid division by zero
        seq = np.full_like(seq, target_sum / len(seq), dtype=float)
    else:
        seq = seq * (target_sum / s)
    return seq


def _convolution_max(seq):
    """Maximum entry of the (linear) convolution of `seq` with itself."""
    conv = np.convolve(seq, seq)
    return np.max(conv)


def _evaluate(seq):
    """Thin wrapper around the provided `evaluate_sequence`."""
    # The evaluator expects a Python list; conversion is cheap.
    return evaluate_sequence(seq.tolist())


# ----------------------------------------------------------------------
# Linear programming direction (the “SOTA” move)
# ----------------------------------------------------------------------
def solve_convolution_lp(f_seq, rhs):
    """
    Solve:
        maximise    sum(b_i)
        subject to  (f * b)_k <= rhs   for all k
                    b_i >= 0
    Returns the optimal vector `b` (NumPy array) or ``None`` on failure.
    """
    n = len(f_seq)
    c = -np.ones(n)                      # maximise sum(b)  → minimise -sum(b)

    # Build the convolution constraints.
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # (f*b)_k = Σ_i f_i * b_{k-i}
        # we rewrite it as Σ_j b_j * f_{k-j}
        for i in range(n):
            j = k - i
            if 0 <= j < n:
                row[j] = f_seq[i]
        rows.append(row)

    A_ub = np.vstack(rows)
    b_ub = np.full(A_ub.shape[0], rhs, dtype=float)

    # Use the modern HiGHS solver – fast and robust for the sizes we need.
    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  bounds=(0, None), method='highs')
    if res.success:
        return res.x
    return None


def get_good_direction_to_move_into(seq):
    """
    Implements the SOTA “direction‑finding” step:
        * normalise the current sequence to Σ a_i = √(2 n)
        * obtain the LP optimum `g`
        * renormalise `g` to the same ℓ¹‑norm
        * return a small convex combination (mixing factor t)
    If the LP fails, ``None`` is returned.
    """
    n = len(seq)
    sum_seq = np.sum(seq)
    if sum_seq < 1e-12:
        return None

    # Normalise to the canonical ℓ¹‑norm √(2 n)
    target = math.sqrt(2.0 * n)
    f = seq * (target / sum_seq)

    # Current convolution bound
    rhs = _convolution_max(f)

    g = solve_convolution_lp(f, rhs)
    if g is None:
        return None

    sum_g = np.sum(g)
    if sum_g == 0:
        return None
    # Renormalise `g` to the same ℓ¹‑norm used for `f`
    g = g * (target / sum_g)

    # Small convex mix (t – a tunable step size)
    t = 0.01
    new_seq = (1.0 - t) * seq + t * g
    # Clip negatives (numerical issues) and keep within [0,1000] – the
    # evaluator would do the same, but we stay inside the allowed range.
    new_seq = np.clip(new_seq, 0.0, 1000.0)
    return new_seq


# ----------------------------------------------------------------------
# Randomised local moves
# ----------------------------------------------------------------------
def random_mass_transfer(seq, max_fraction=0.05):
    """
    Pick two distinct indices i, j.
    Transfer a random amount ε ≤ max_fraction·seq[i] from i to j.
    Returns a *new* NumPy array (original `seq` untouched).
    """
    n = len(seq)
    i = np.random.randint(n)
    if seq[i] <= 0.0:
        return seq.copy()         # nothing to move
    j = np.random.randint(n)
    while j == i:
        j = np.random.randint(n)

    eps = np.random.rand() * max_fraction * seq[i]
    eps = min(eps, seq[i])        # stay non‑negative
    new_seq = seq.copy()
    new_seq[i] -= eps
    new_seq[j] += eps
    return new_seq


def gradient_step(seq, step_size=0.03):
    """
    One (projected) gradient‑descent step on the active convolution
    index `k = argmax (seq∗seq)`.  The sub‑gradient is `g_i = 2·seq[k-i]`.
    The step moves opposite to the gradient and then renormalises the
    ℓ¹‑norm to the original value.
    """
    n = len(seq)
    conv = np.convolve(seq, seq)
    k = int(np.argmax(conv))

    # Build the gradient vector.
    grad = np.zeros_like(seq)
    # g_i = 2 * seq[k-i] (zero if out of bounds)
    lo = max(0, k - (n - 1))
    hi = min(n - 1, k)
    # For i in [lo, hi] we have a valid partner j = k-i.
    i_range = np.arange(lo, hi + 1, dtype=int)
    j_range = k - i_range
    grad[i_range] = 2.0 * seq[j_range]

    # Move opposite to the gradient.
    new_seq = seq - step_size * grad
    # Enforce non‑negativity.
    new_seq = np.maximum(new_seq, 0.0)

    # Renormalise to keep the ℓ¹‑norm unchanged (scaling does not affect
    # the evaluation value because the objective is homogeneous of degree 0).
    total = np.sum(new_seq)
    if total > 0:
        new_seq = new_seq * (np.sum(seq) / total)

    # Clip to the allowed interval [0,1000] (the evaluator does the same).
    new_seq = np.clip(new_seq, 0.0, 1000.0)
    return new_seq


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a step‑function (non‑negative sequence) with a small
    `evaluate_sequence` value.  The routine runs for at most ``budget_s``
    seconds and returns the best sequence discovered.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    # --------------------------------------------------------------
    # 1) Determine problem size and target ℓ¹‑norm
    # --------------------------------------------------------------
    if 'height_sequence_1' in globals():
        n = len(height_sequence_1)
    else:
        # fallback size – reasonable for the challenge
        n = 1500

    target_l1 = math.sqrt(2.0 * n)

    # --------------------------------------------------------------
    # 2) Build a few diverse starting points
    # --------------------------------------------------------------
    starts = []

    # a) Historical best (if present) – normalise it.
    if 'height_sequence_1' in globals():
        seq0 = _as_array(height_sequence_1)
        seq0 = _normalise_to_target(seq0, target_l1)
        starts.append(seq0)

    # b) Random dense vector, normalised.
    rand_dense = np.random.rand(n)
    rand_dense = _normalise_to_target(rand_dense, target_l1)
    starts.append(rand_dense)

    # c) Sparse “spaced” pattern – roughly √n non‑zeros, equally spaced.
    m_sparse = max(30, int(1.5 * math.sqrt(n)))
    stride = max(1, n // m_sparse)
    sparse = np.zeros(n, dtype=float)
    for idx in range(0, n, stride):
        sparse[idx] = 1.0
    sparse = _normalise_to_target(sparse, target_l1)
    starts.append(sparse)

    # --------------------------------------------------------------
    # 3) Pick the best of the seeds as the initial incumbent.
    # --------------------------------------------------------------
    best_seq = None
    best_val = float('inf')
    for cand in starts:
        val = _evaluate(cand)
        if val < best_val:
            best_val = val
            best_seq = cand.copy()
    print(f"[init] best start value = {best_val:.6f}")

    # Work with a mutable NumPy array.
    current = best_seq.copy()
    current_val = best_val

    # Simple temperature schedule for occasional uphill moves.
    def temperature(elapsed):
        """Linear cooling from 0.3 to 0.001."""
        t0, tf = 0.3, 0.001
        return max(tf, t0 * (1.0 - elapsed / (budget_s - 10.0)))

    # Counters for diagnostics.
    iter_count = 0
    improv_count = 0
    lp_calls = 0

    # --------------------------------------------------------------
    # 4) Main optimisation loop
    # --------------------------------------------------------------
    while time.time() < deadline:
        iter_count += 1

        # Occasionally (1 % of iterations) try the LP‑based direction.
        if np.random.rand() < 0.01:
            g_seq = get_good_direction_to_move_into(current)
            lp_calls += 1
            if g_seq is not None:
                val = _evaluate(g_seq)
                if val < best_val:
                    best_val = val
                    best_seq = g_seq.copy()
                    current = g_seq.copy()
                    current_val = val
                    improv_count += 1
                    print(f"[{iter_count:6d}] LP improvement → {best_val:.6f}")
                else:
                    # Accept with a tiny probability if it is not terrible.
                    if np.random.rand() < 0.02:
                        current = g_seq.copy()
                        current_val = val
                continue  # skip the cheap moves this round

        # ------------------------------------------------------
        # a) Gradient‑step (cheap, deterministic direction)
        # ------------------------------------------------------
        if np.random.rand() < 0.25:
            cand = gradient_step(current, step_size=0.02)
        else:
            # b) Random mass transfer
            cand = random_mass_transfer(current, max_fraction=0.03)

        cand_val = _evaluate(cand)

        # ------------------------------------------------------
        # Acceptance logic (always keep improvements)
        # ------------------------------------------------------
        if cand_val < current_val:
            current = cand
            current_val = cand_val
        else:
            # Metropolis‑type uphill acceptance (helps escaping plateaus)
            elapsed = time.time() - start_time
            T = temperature(elapsed)
            if np.random.rand() < math.exp(-(cand_val - current_val) / T):
                current = cand
                current_val = cand_val

        # ------------------------------------------------------
        # Update global best if needed
        # ------------------------------------------------------
        if cand_val < best_val:
            best_val = cand_val
            best_seq = cand.copy()
            improv_count += 1
            print(f"[{iter_count:6d}] new best → {best_val:.6f}")

        # Very cheap progress report every few seconds
        if iter_count % 5000 == 0:
            now = time.time()
            print(f"[{iter_count:6d}] elapsed {now - start_time:.1f}s "
                  f"best {best_val:.6f}  (LP calls={lp_calls})")

    # --------------------------------------------------------------
    # 5) Return the best sequence discovered (as a Python list)
    # --------------------------------------------------------------
    total_time = time.time() - start_time
    print(f"[done] time {total_time:.1f}s, iterations {iter_count}, "
          f"improvements {improv_count}, best value {best_val:.6f}")
    # Ensure the returned object complies with the security checks:
    # non‑negative, finite, and not too large.
    best_seq = np.clip(best_seq, 0.0, 1000.0)
    return best_seq.tolist()