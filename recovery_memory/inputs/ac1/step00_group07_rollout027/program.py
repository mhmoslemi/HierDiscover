#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Propose a candidate step‑function sequence that (hopefully) beats the baseline
value 2.0 of the evaluation function.

The algorithm combines three ideas:

1. **LP direction** – for the current sequence `f` we solve a linear program
   that finds a non‑negative sequence `g` with maximal ℓ₁‑mass while keeping
   every cross‑convolution `f * g` below the present maximal auto‑convolution
   `M = max(f * f)`.  This provides a safe direction that cannot increase the
   current worst convolution value.

2. **Line‑search mixing** – the new sequence is taken as a convex combination
   `(1−t)·f + t·g`.  Several step sizes `t` are tried and the best improvement
   (if any) is kept.  This allows much larger moves than the original t=0.01
   while remaining within the feasible region.

3. **Random hill‑climbing** – occasional random mass transfers between two
   positions are performed (with a simple projection onto the probability simplex
   to keep the sum fixed).  This helps to escape small local minima.

Multiple restarts with different lengths are performed until the time budget
expires.  The best sequence found over all runs is returned.
"""

import time
import random
import numpy as np
from scipy import optimize

# -------------------------------------------------------------
# Helper functions (no closures, all top‑level as required)
# -------------------------------------------------------------

def _conv(seq1, seq2):
    """Full linear convolution using NumPy."""
    return np.convolve(seq1, seq2)


def _project_onto_simplex(v):
    """Euclidean projection of vector v onto the probability simplex {x >= 0, sum(x)=1}."""
    # Implementation of the algorithm from
    #   Wang & Carreira‑Perpinan, "Projection onto the probability simplex"
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1
    ind = np.arange(n) + 1
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # all entries are zero, return uniform
        return np.full_like(v, 1.0 / n)
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0)
    return w


def _solve_convolution_lp(f_seq, rhs, time_limit=2.0):
    """
    Solve the LP:
        maximize   sum(b)
        subject to  conv(f_seq, b) <= rhs   (for all 0 <= k < 2n-1)
                    b >= 0
    Returns the optimal b (as a NumPy array) or None on failure.
    """
    n = len(f_seq)
    # Objective: maximize sum(b)  == minimize -sum(b)
    c = -np.ones(n)

    # Build constraints for each convolution index k
    a_ub_rows = []
    b_ub_vals = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # conv entry k = sum_i f_i * b_{k-i}
        # iterate over i where 0 <= k-i < n  => i in [max(0, k-(n-1)), min(n-1, k)]
        i_start = max(0, k - (n - 1))
        i_end = min(n - 1, k)
        # set the coefficient for b_j where j = k - i
        # Equivalent: row[j] = f_i for each feasible i
        # Vectorised version:
        i_vals = np.arange(i_start, i_end + 1)
        j_vals = k - i_vals
        row[j_vals] = f_seq[i_vals]
        a_ub_rows.append(row)
        b_ub_vals.append(rhs)

    # Non‑negativity: -I * b <= 0   (i.e., b >= 0)
    a_ub_rows.append(-np.eye(n))
    b_ub_vals.append(np.zeros(n))

    a_ub = np.vstack(a_ub_rows)
    b_ub = np.hstack(b_ub_vals)

    # Solve using HiGHS (default) with a modest time limit
    res = optimize.linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        method="highs",
        options={"time_limit": time_limit, "disp": False},
    )
    if res.success:
        return np.maximum(res.x, 0.0)   # safeguard tiny negatives
    return None


def _lp_update(seq, max_t=5.0):
    """
    Perform one LP‑based update.
    Returns a new candidate sequence (list) or None if LP fails.
    """
    seq = np.asarray(seq, dtype=float)
    n = len(seq)
    # Keep the sequence normalized to sum = 1 (scale invariance)
    total = seq.sum()
    if total == 0:
        seq = np.full(n, 1.0 / n)
    else:
        seq = seq / total

    # current worst convolution value
    cur_max = _conv(seq, seq).max()

    # solve LP for a feasible direction g
    g = _solve_convolution_lp(seq, cur_max, time_limit=2.0)
    if g is None:
        return None

    # normalise g to sum = 1
    g_sum = g.sum()
    if g_sum == 0:
        return None
    g = g / g_sum

    # mix with several step sizes and keep the best improvement
    best_seq = seq.copy()
    best_val = evaluate_sequence(best_seq.tolist())
    # candidate step sizes (larger steps first)
    ts = [0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
    for t in ts:
        cand = (1 - t) * seq + t * g
        # ── tiny numerical drift – re‑project onto the simplex ──
        cand = _project_onto_simplex(cand)
        val = evaluate_sequence(cand.tolist())
        if val < best_val:
            best_val = val
            best_seq = cand.copy()
    return best_seq.tolist()


def _random_perturb(seq, max_delta=0.05):
    """
    Randomly transfer a small amount of mass from one index to another.
    The resulting vector is projected back onto the probability simplex.
    """
    seq = np.asarray(seq, dtype=float)
    n = len(seq)
    if n < 2:
        return seq.tolist()

    i, j = random.sample(range(n), 2)
    # amount to move – up to max_delta·seq[i] (but not more than seq[i])
    delta = max_delta * seq[i] * random.random()
    delta = min(delta, seq[i])
    new_seq = seq.copy()
    new_seq[i] -= delta
    new_seq[j] += delta
    # project back to simplex to avoid small negative rounding errors
    new_seq = _project_onto_simplex(new_seq)
    return new_seq.tolist()


# -------------------------------------------------------------
# Main entry point required by the competition platform
# -------------------------------------------------------------

def propose_candidate(seed=0, budget_s=1000, **kwargs):
    """
    Search for a good non‑negative step‑function sequence within the given
    time budget (seconds).  The function returns a list of floats (the heights)
    that yields the smallest evaluation value observed during the run.
    """
    random.seed(seed)
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5   # leave a small safety margin

    # possible lengths for the candidate sequences
    lengths = [200, 400, 800, 1200]

    # keep the best overall sequence
    best_seq = None
    best_score = float("inf")
    last_report = time.time()

    while time.time() < deadline:
        # ---- 1) initialise a new restart ---------------------------------
        n = random.choice(lengths)

        # start either from the provided SOTA sequence (if available) or random
        if random.random() < 0.5 and "height_sequence_1" in globals():
            init = list(globals()["height_sequence_1"])
            if len(init) > n:
                init = init[:n]
            else:
                init = init + [0.0] * (n - len(init))
            # normalise to a probability vector
            s = sum(init)
            if s > 0:
                init = [x / s for x in init]
            else:
                init = [1.0 / n] * n
        else:
            init = np.random.rand(n)
            init = (init / init.sum()).tolist()

        cur_seq = init
        cur_score = evaluate_sequence(cur_seq)

        # keep track if this restart improves the global best
        if cur_score < best_score:
            best_score = cur_score
            best_seq = cur_seq.copy()
            print(f"[{time.time():.2f}] New global best from init: {best_score:.6f} (len={n})")

        # ---- 2) inner optimisation loop ----------------------------------
        # each restart gets a few seconds (or until close to deadline)
        inner_deadline = time.time() + min(6.0, deadline - time.time())
        while time.time() < inner_deadline:
            # decide whether to take an LP step or a random perturbation
            if random.random() < 0.65:
                # LP based move
                new_seq = _lp_update(cur_seq)
                if new_seq is not None:
                    cur_seq = new_seq
                    cur_score = evaluate_sequence(cur_seq)
                else:
                    # fall back to random perturb if LP fails
                    cur_seq = _random_perturb(cur_seq)
                    cur_score = evaluate_sequence(cur_seq)
            else:
                # pure random perturbation
                cur_seq = _random_perturb(cur_seq)
                cur_score = evaluate_sequence(cur_seq)

            # update the best‑ever solution
            if cur_score < best_score:
                best_score = cur_score
                best_seq = cur_seq.copy()
                print(f"[{time.time():.2f}] New global best: {best_score:.6f} (len={n})")

            # occasional progress report (once per second)
            now = time.time()
            if now - last_report > 1.0:
                last_report = now
                print(f"[{now:.2f}] time left {deadline - now:.1f}s | best {best_score:.6f}")

        # end of one restart – loop back to start another one

    # Final report
    print(f"Search finished. Best score: {best_score:.6f} (length {len(best_seq)})")
    return best_seq