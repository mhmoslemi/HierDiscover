"""
Search for a step‑function (list of non‑negative heights) that minimizes
the provided ``evaluate_sequence`` function.

Method:
    * Start from a random non‑negative vector of a chosen length.
    * Repeatedly solve a linear program that maximises the L1‑norm of a new
      vector ``g`` while keeping the convolution bound ``conv(f,g) ≤ M``,
      where ``M`` is the current peak of ``conv(f,f)``.
    * Mix the current vector ``f`` with the LP solution ``g``:
          f ← (1‑t)·f + t·g
      with an adaptive mixing factor ``t``.  This increases the total sum
      (the denominator of the evaluation formula) while keeping the peak
      of the convolution almost unchanged, thereby strictly decreasing
      the objective ``2·n·max/∑²``.
    * Occasionally inject small random jitter and perform cheap restarts
      (different lengths, perturbations of the best found vector) to avoid
      stagnation.
    * Keep the best vector seen globally and return it as a plain list.
"""

import time
import numpy as np
from scipy.optimize import linprog


def solve_convolution_lp(f_seq, M, time_limit=0.5):
    """
    Solve the LP:
        maximise   sum(b)
        subject to conv(f_seq, b) ≤ M   (for every convolution index)
                   b ≥ 0
    Returns the optimal b as a NumPy array or None on failure.
    """
    n = len(f_seq)
    # maximise sum(b) → minimise -sum(b)
    c = -np.ones(n)

    # Build the inequality matrix A_ub·b ≤ b_ub for the convolution bound
    a_ub = []
    b_ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # indices i where 0 ≤ i < n and j = k‑i satisfies 0 ≤ j < n
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        i_vals = np.arange(i_min, i_max + 1, dtype=int)
        j_vals = k - i_vals
        row[j_vals] = f_seq[i_vals]
        a_ub.append(row)
        b_ub.append(M)

    # non‑negativity constraints  –b ≤ 0
    a_ub = np.vstack([a_ub, -np.eye(n)])
    b_ub = np.hstack([b_ub, np.zeros(n)])

    # HiGHS (default) is fast for medium‑size LPs
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, method='highs',
                  options={'time_limit': time_limit})
    if res.success:
        # numerical noise may produce tiny negatives
        return np.maximum(res.x, 0.0)
    return None


def evaluate_obj(seq):
    """
    Fast evaluation of the objective 2·n·max(conv(seq,seq))/sum(seq)².
    The sum is guaranteed to be positive by the caller.
    """
    n = len(seq)
    conv = np.convolve(seq, seq)
    max_c = np.max(conv)
    s = np.sum(seq)
    if s < 0.01:
        return np.inf
    return float(2.0 * n * max_c / (s * s))


def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Main entry point used by the judging harness.
    Returns a list of floats (the heights) that minimises ``evaluate_sequence``.
    """
    rng = np.random.default_rng(seed)
    deadline = time.time() + budget_s - 0.5   # small safety margin

    best_seq = None
    best_obj = float('inf')

    # Lengths we will experiment with (moderate sizes give the best trade‑off)
    lengths = list(range(50, 151, 20)) + [200, 250]

    while time.time() < deadline:
        n = rng.choice(lengths)

        # --- initialise a random feasible vector (L1 = 1) -----------------
        f = rng.random(n)
        f = f / f.sum()

        # Occasionally start from the current best (if any) with a tiny perturbation
        if best_seq is not None and rng.random() < 0.10:
            f = np.array(best_seq, copy=True)
            if len(f) > n:
                f = f[:n]
            elif len(f) < n:
                f = np.concatenate([f, rng.random(n - len(f))])
            f = np.maximum(f, 0.0)
            f = f / f.sum()
            f += rng.normal(scale=0.01, size=n)
            f = np.maximum(f, 0.0)
            f = f / f.sum()

        # --- iterative LP‑based refinement ---------------------------------
        step = 0.20      # initial mixing proportion (1‑t)
        inner_deadline = time.time() + min(30.0, deadline - time.time())

        while time.time() < inner_deadline and time.time() < deadline:
            # current peak of the self‑convolution
            conv_f = np.convolve(f, f)
            M = conv_f.max()

            # LP tries to increase the L1‑norm while respecting the bound M
            g = solve_convolution_lp(f, M, time_limit=0.5)
            if g is None:                         # LP failed → random nudge
                idx = rng.integers(n)
                f[idx] = max(0.0, f[idx] + rng.normal(scale=0.005))
                f = f / f.sum()
                continue

            # convex combination (1‑t)·f + t·g
            f_new = (1.0 - step) * f + step * g
            f_new = np.maximum(f_new, 0.0)
            if f_new.sum() == 0.0:
                continue
            f_new = f_new / f_new.sum()

            obj_new = evaluate_obj(f_new)

            # keep the best vector ever seen
            if obj_new < best_obj:
                best_obj = obj_new
                best_seq = f_new.copy()
                print(f"[{time.time():.2f}] new global best = {best_obj:.6f} (n={n})")

            # adapt the mixing step depending on whether we made progress
            if obj_new < evaluate_obj(f):
                step = min(step * 1.10, 0.5)     # become more aggressive
                f = f_new
            else:
                step = max(step * 0.70, 0.02)    # become more conservative

            # small jitter now and then to avoid plateaus
            if rng.random() < 0.05:
                f += rng.normal(scale=0.005, size=n)
                f = np.maximum(f, 0.0)
                f = f / f.sum()

    # ----------------------------------------------------------------------
    # Fallback in the unlikely case no candidate was discovered
    if best_seq is None:
        best_seq = np.ones(10) / 10.0

    # One final safety call to the official evaluator (once) to guarantee
    # that the returned sequence is accepted by the sandbox.
    try:
        _ = evaluate_sequence(best_seq.tolist())
    except Exception:
        best_seq = np.ones(10) / 10.0

    return [float(v) for v in best_seq]