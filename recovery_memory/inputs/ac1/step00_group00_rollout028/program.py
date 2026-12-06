"""
Propose a step‑function (list of non‑negative heights) that minimises

    2 * n * max(conv(a, a)) / (sum(a) ** 2)

The search consists of three stages:

1. **Analytic seed** – a family a_i = (i + 1 + offset) ** (-p) with p≈0.5
   (continuous analogue of 1/√x whose self‑convolution is almost constant).
   We sweep a few offsets and exponents, keep the best seed.

2. **Local hill‑climbing** – repeatedly mutate a few random coordinates
   (multiplicative Gaussian perturbations) and accept the change
   if the evaluation improves.  The step size is adapted on‑the‑fly.
   Convolution is evaluated with an FFT (O(n log n)) for speed.

3. **LP refinement** – once the hill‑climb stalls we solve a single linear
   program to find a direction that can increase the sum without raising
   the current convolution bound, then perform a short line‑search
   between the current point and the LP solution.

All values are kept in [0, 1000]; the algorithm works for any length
(up to a few‑thousand entries) and respects the 1000‑second time budget.
"""

import time
import numpy as np
from scipy import optimize

# ----------------------------------------------------------------------
# Fast evaluation utilities
# ----------------------------------------------------------------------
def _max_conv_fft(seq: np.ndarray, fft_len: int) -> float:
    """Return max value of the linear convolution seq*seq using FFT."""
    # Real FFT is enough because the sequence is real.
    f = np.fft.rfft(seq, n=fft_len)
    conv = np.fft.irfft(f * f, n=fft_len)
    # Only the first 2*len(seq)-1 entries correspond to the linear convolution.
    n = seq.shape[0]
    return float(conv[: 2 * n - 1].max())


def evaluate_fast(seq: np.ndarray, fft_len: int) -> float:
    """Fast replica of evaluate_sequence (without the security checks)."""
    s = float(seq.sum())
    if s < 0.01:
        return np.inf
    n = seq.shape[0]
    maxb = _max_conv_fft(seq, fft_len)
    return 2.0 * n * maxb / (s * s)


# ----------------------------------------------------------------------
# Linear‑programming helper (same as the reference implementation)
# ----------------------------------------------------------------------
def solve_convolution_lp(f_seq: np.ndarray, rhs: float):
    """
    Solve:   maximise   Σ b_i
    subject to   (f * b)_k ≤ rhs   for all k,
               b_i ≥ 0 .
    Returns the optimal b as a NumPy array or None on failure.
    """
    n = f_seq.shape[0]

    # Build the convolution matrix A where (A @ b)_k = (f*b)_k .
    # Row k contains f_{k-i} for those i where 0 ≤ k-i < n.
    k_idx = np.arange(2 * n - 1)[:, None]   # shape (2n-1,1)
    i_idx = np.arange(n)[None, :]           # shape (1,n)
    diff = k_idx - i_idx                    # (2n-1, n)
    mask = (diff >= 0) & (diff < n)

    A_conv = np.zeros((2 * n - 1, n), dtype=np.float64)
    A_conv[mask] = np.take(f_seq, diff[mask])

    # Append non‑negativity constraints: -I b ≤ 0
    A_ub = np.vstack([A_conv, -np.eye(n)])
    b_ub = np.hstack([np.full(2 * n - 1, rhs), np.zeros(n)])

    # Maximise Σ b_i  → minimise -Σ b_i
    c = -np.ones(n, dtype=np.float64)

    # Use the HiGHS solver (fast for dense problems).
    res = optimize.linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=(0, None),
        method="highs",
        options={"presolve": True, "time_limit": 5.0},
    )
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Main candidate generator
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 0, budget_s: float = 990, **kwargs):
    """
    Return a list of non‑negative heights that (hopefully) yields an
    evaluation value below the current best bound (≈2.0).  The routine
    follows the three‑stage strategy described in the module docstring.
    """
    rng = np.random.default_rng(seed)
    deadline = time.time() + budget_s - 2.0   # a tiny safety margin

    # ------------------------------------------------------------------
    # Choose a working length.  Prefer the already‑found sequence if
    # it exists; otherwise fall back to a moderate size (≈4000).
    # ------------------------------------------------------------------
    try:
        n = len(height_sequence_1)               # type: ignore[name-defined]
    except Exception:
        n = 4000

    # FFT length (next power of two ≥ 2n‑1) – reused for all evaluations.
    fft_len = 1 << ((2 * n - 1).bit_length())

    # ------------------------------------------------------------------
    # 1. Analytic grid search over (exponent p, offset c).
    # ------------------------------------------------------------------
    best_seq = None
    best_score = np.inf

    exponents = [0.48, 0.49, 0.5, 0.51, 0.52]
    offsets = np.linspace(0.0, 20.0, 41)   # 0, 0.5, 1.0, …, 20

    print(f"Starting grid search (n={n}) …")
    for p in exponents:
        for off in offsets:
            # a_i = (i + 1 + off) ** (-p)
            idx = np.arange(n, dtype=np.float64) + 1.0 + off
            seq = np.power(idx, -p)
            seq = np.clip(seq, 0.0, 1000.0)
            score = evaluate_fast(seq, fft_len)

            if score < best_score:
                best_score = score
                best_seq = seq.copy()
                print(f"  New grid best: p={p:.3f} off={off:.1f} score={score:.6f}")

            # stop early if we already exceed the time budget
            if time.time() >= deadline:
                break
        if time.time() >= deadline:
            break

    # If, for any reason, the grid failed to produce a sequence, fall back
    # to a simple uniform start.
    if best_seq is None:
        best_seq = np.ones(n, dtype=np.float64) * 0.5
        best_score = evaluate_fast(best_seq, fft_len)

    print(f"Grid search finished. Best score so far = {best_score:.6f}")

    # ------------------------------------------------------------------
    # 2. Hill‑climbing local search
    # ------------------------------------------------------------------
    current_seq = best_seq.copy()
    current_score = best_score
    step_scale = 0.20          # relative mutation size (≈20 %)
    accept_cnt = 0
    iter_cnt = 0

    while time.time() < deadline:
        # propose a perturbation on a few random indices
        new_seq = current_seq.copy()
        k = rng.integers(1, 4)                 # modify 1‑3 entries
        idxs = rng.choice(n, size=k, replace=False)
        for i in idxs:
            delta = rng.normal(0.0, step_scale)      # multiplicative factor
            new_val = new_seq[i] * (1.0 + delta)
            if new_val < 0.0:
                new_val = 0.0
            new_seq[i] = new_val

        new_seq = np.clip(new_seq, 0.0, 1000.0)
        new_score = evaluate_fast(new_seq, fft_len)

        iter_cnt += 1
        if new_score < current_score:
            current_seq = new_seq
            current_score = new_score
            accept_cnt += 1
            if new_score < best_score:
                best_score = new_score
                best_seq = new_seq.copy()
                print(f"Iter {iter_cnt}: NEW GLOBAL BEST = {best_score:.6f}")

        # adapt step size every few hundred iterations
        if iter_cnt % 300 == 0:
            if accept_cnt < 5:
                step_scale *= 0.85          # become more conservative
            else:
                step_scale = min(step_scale * 1.10, 0.5)
            accept_cnt = 0

    print(f"Hill‑climb finished after {iter_cnt} iterations. Best score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # 3. Optional LP refinement (one‑shot)
    # ------------------------------------------------------------------
    # Compute the current convolution bound (max of a*a)
    max_bound = _max_conv_fft(current_seq, fft_len)

    # Try to obtain a direction that raises the sum while respecting this bound.
    g = solve_convolution_lp(current_seq, max_bound)
    if g is not None:
        g = np.clip(g, 0.0, 1000.0)
        # Try a few mixing coefficients α ∈ (0, 1] and keep the best.
        alphas = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
        for a in alphas:
            mixed = (1.0 - a) * current_seq + a * g
            mixed = np.clip(mixed, 0.0, 1000.0)
            mixed_score = evaluate_fast(mixed, fft_len)
            if mixed_score < best_score:
                best_score = mixed_score
                best_seq = mixed.copy()
                print(f"LP mix α={a:.2f}: improved score to {best_score:.6f}")

    # ------------------------------------------------------------------
    # Return the best sequence as a plain Python list.
    # ------------------------------------------------------------------
    print(f"Returning final sequence (length {len(best_seq)}), score = {best_score:.6f}")
    return best_seq.tolist()