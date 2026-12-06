"""
Propose a step‑function (non‑negative sequence) that minimizes
``evaluate_sequence``.

The algorithm works hierarchically:
  1. Pick a series of problem sizes (small → large).  For each size we
     start from a warm‑started sequence (either the historic solution,
     an up‑sampled version from a smaller size or a fresh random start).
  2. Iteratively improve the current sequence using the classical
     “alternating linear‐program” scheme:

        • Let f be the current sequence (ℓ¹‑norm fixed to √(2·n)).
        • Compute M = maxₖ (f∗f)ₖ.
        • Solve the linear program
                maximise   Σ b_j
                subject to (f∗b)ₖ ≤ M   for all k,
                           b_j ≥ 0.
          This is linear because (f∗b)ₖ is a linear form in b.
        • Scale the solution b to have the same ℓ¹‑norm as f
          and replace f ← (1‑t)·f + t·b (t≈0.3).  The update never
          increases the maximum convolution value, so the objective
          (which equals that maximum under our normalisation) is
          non‑increasing.
        • Occasionally inject a small random jitter if progress stalls.

  3. Keep the best sequence seen over all sizes and restarts.
  4. Return that sequence as a plain Python list.

The LPs are solved with SciPy’s high‑performance “highs” backend; the
convolution matrix is built explicitly (size ≤ 2·n−1 by n) which is
fast for n ≤ 2048.  The whole search respects the 1000 s wall‑time
budget and falls back to a uniform sequence if nothing else succeeds.
"""

import math
import time
from typing import List

import numpy as np
from scipy.optimize import linprog


def _build_conv_matrix(a: np.ndarray) -> np.ndarray:
    """
    Build the (2·n‑1) × n matrix A such that (A @ b)ₖ = (a ∗ b)ₖ.
    Each column j of A contains a shifted copy of ``a`` starting at row j.
    """
    n = a.size
    m = 2 * n - 1
    A = np.zeros((m, n), dtype=float)
    for j in range(n):
        A[j : j + n, j] = a
    return A


def _upscale_sequence(old: np.ndarray, new_n: int) -> np.ndarray:
    """
    Linearly interpolate a sequence to a larger length and renormalise the
    ℓ¹‑norm to √(2·new_n).
    """
    old_n = old.size
    if old_n == new_n:
        return old.copy()
    old_pos = np.linspace(0.0, 1.0, old_n)
    new_pos = np.linspace(0.0, 1.0, new_n)
    new_seq = np.interp(new_pos, old_pos, old)
    new_seq = np.clip(new_seq, 0.0, None)
    target = math.sqrt(2.0 * new_n)
    if new_seq.sum() == 0:
        new_seq[:] = target / new_n
    else:
        new_seq *= target / new_seq.sum()
    return new_seq


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step function that minimises
    ``evaluate_sequence`` within the given time budget.
    """
    rng = np.random.default_rng(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5         # safety margin

    # ------------------------------------------------------------------
    # Problem sizes (small → large).  Include the historic length if present.
    # ------------------------------------------------------------------
    sizes = [256, 512, 1024, 2048]
    if "height_sequence_1" in globals():
        hist_len = len(globals()["height_sequence_1"])
        if hist_len > 0:
            sizes.append(hist_len)
    sizes = sorted(set(sizes))

    best_seq = None
    best_score = float("inf")
    # this will hold the current best sequence to be up‑scaled for the next size
    carry_seq = None

    for n in sizes:
        if time.time() >= deadline:
            break

        target_sum = math.sqrt(2.0 * n)

        # ------------------------------------------------------------------
        # Initialise a starting sequence for this size.
        # ------------------------------------------------------------------
        if carry_seq is not None and carry_seq.size == n:
            a = carry_seq.copy()
        elif carry_seq is not None:
            a = _upscale_sequence(carry_seq, n)
        elif "height_sequence_1" in globals() and len(globals()["height_sequence_1"]) == n:
            a = np.asarray(globals()["height_sequence_1"], dtype=float)
            a = np.clip(a, 0.0, None)
            a = a * (target_sum / a.sum())
        else:
            # random exponential start, then normalise L1‑norm
            a = rng.exponential(scale=1.0, size=n)
            a = a * (target_sum / a.sum())

        # ------------------------------------------------------------------
        # Evaluate the initial point.
        # ------------------------------------------------------------------
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[n={n}] initial best = {cur_score:.6f}")

        # ------------------------------------------------------------------
        # Main improvement loop for this size.
        # ------------------------------------------------------------------
        max_iters = 600                 # hard cap per size
        t = 0.30                         # convex‑combination weight
        stagnation = 0
        last_M = np.max(np.convolve(a, a))

        while time.time() < deadline and max_iters > 0:
            max_iters -= 1

            # ---- current max convolution (M) ---------------------------------
            conv = np.convolve(a, a)
            M = conv.max()

            # ---- Build convolution matrix (A) --------------------------------
            A = _build_conv_matrix(a)

            # ---- Solve LP: maximise Σ b_j  subject to A·b ≤ M, b ≥ 0 ----------
            c = -np.ones(n)                         # minimise –Σ b → maximise Σ b
            b_ub = np.full(A.shape[0], M)
            bounds = [(0, None)] * n

            # Give linprog a small internal time budget so we never block too long.
            time_left = deadline - time.time()
            linprog_opts = {"presolve": True}
            if time_left < 1.0:
                linprog_opts["time_limit"] = max(0.1, time_left)

            res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                          method="highs", options=linprog_opts)

            if not res.success:
                # LP failed – abort the inner loop for this size.
                print(f"[n={n}] LP failure: {res.message}")
                break

            b0 = res.x
            sum_b0 = b0.sum()
            if sum_b0 <= 0:
                break

            # ---- Rescale to keep ℓ¹‑norm fixed --------------------------------
            b = b0 * (target_sum / sum_b0)

            # ---- Convex update ------------------------------------------------
            a_new = (1.0 - t) * a + t * b

            # ---- Evaluate new max convolution ---------------------------------
            conv_new = np.convolve(a_new, a_new)
            M_new = conv_new.max()

            # Accept the move if we did not increase the peak.
            if M_new <= M + 1e-14:
                a = a_new
                stagnation = 0
                # Update best candidate if improved globally.
                cand_score = M_new   # because sum is fixed → evaluate_sequence == M_new
                if cand_score < best_score:
                    best_score = cand_score
                    best_seq = a.copy()
                    print(f"[n={n} it={max_iters:04d}] global best = {cand_score:.6f}")
                last_M = M_new
            else:
                # No improvement – jitter occasionally and shrink step size.
                stagnation += 1
                if stagnation % 30 == 0:
                    jitter = rng.normal(scale=0.02 * a.mean(), size=n)
                    a = np.clip(a + jitter, 0.0, None)
                    a = a * (target_sum / a.sum())
                t = max(0.05, t * 0.85)   # slowly reduce step size when stuck

        # Store the sequence for the next (larger) size.
        carry_seq = a.copy()

        # Re‑evaluate with the official scorer (handles clipping, etc.).
        final_score = evaluate_sequence(carry_seq.tolist())
        if final_score < best_score:
            best_score = final_score
            best_seq = carry_seq.copy()
            print(f"[n={n}] final best for this size = {final_score:.6f}")

    # ----------------------------------------------------------------------
    # Fallback – uniform distribution if nothing worked (should never happen).
    # ----------------------------------------------------------------------
    if best_seq is None:
        n_fallback = 1024
        target_sum = math.sqrt(2.0 * n_fallback)
        best_seq = np.full(n_fallback, target_sum / n_fallback)
        best_score = evaluate_sequence(best_seq.tolist())
        print("Fallback uniform sequence used.")

    print(f"Search finished – best score = {best_score:.6f}")
    return best_seq.tolist()