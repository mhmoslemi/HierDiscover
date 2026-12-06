"""
Propose a step‑function (list of non‑negative heights) that minimizes
evaluate_sequence().

Algorithm Overview
-----------------
1. **Normalization** – The objective is invariant under scaling, so we
   keep the sum of the heights fixed to √(2 n).  All updates preserve
   this invariant.

2. **Two‑phase optimisation**
   * **Linear‑programming (LP) phase** – For the current vector `a`,
     solve a small LP that maximises the total mass of a partner vector
     `b` while enforcing the convolution bound `a*b ≤ M` (`M` is the
     current maximal self‑convolution).  The LP uses only the *active*
     convolution constraints (those within a small tolerance of `M`);
     this keeps the problem size modest.
   * **Mirror‑descent phase** – After the LP step we perform a few
     exponential‑gradient (mirror‑descent) updates that use *all*
     active constraints.  This flattens the convolution profile more
     aggressively.

   The LP step yields a new direction `g` (the scaled `b`), and we
   take a convex combination `a ← (1‑t)·a + t·g` with a decreasing step
   size `t`.  The combination automatically preserves the sum
   constraint.

3. **Restarts & randomisation** – The whole procedure is run many
   times with different random seeds and slightly different initial
   power‑law shapes.  The best sequence found within the time budget is
   returned.

The method combines the active‑set LP of the reference approach with
the exponential‑gradient updates already proven effective, giving a
better chance to escape local minima and to push the maximal
self‑convolution below the target 1.503.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz


# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _full_convolution(a: np.ndarray) -> np.ndarray:
    """Linear (full) convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    nfft = 1 << ((2 * n - 1).bit_length())
    A = np.fft.rfft(a, n=nfft)
    conv = np.fft.irfft(A * A, n=nfft)[: 2 * n - 1]
    return conv


def _valid_correlation(w: np.ndarray, a: np.ndarray) -> np.ndarray:
    """
    Compute the linear correlation of w (length 2n‑1) with a (length n)
    restricted to the indices where a completely fits inside w.
    Returns an array of length n.
    """
    n = a.shape[0]
    m = w.shape[0]                       # = 2n‑1
    nfft = 1 << ((m + n - 1).bit_length())
    W = np.fft.rfft(w, nfft)
    A_rev = np.fft.rfft(a[::-1], nfft)
    conv_full = np.fft.irfft(W * A_rev, nfft)
    start = n - 1
    return conv_full[start:start + n]


def _initial_powerlaw(n: int, target_sum: float, rng: np.random.Generator) -> np.ndarray:
    """
    Return a non‑negative vector of length n whose entries follow a
    randomised power‑law shape a_i ∝ (i+1+β)^‑γ (γ≈0.5).  The vector is
    scaled to have the prescribed sum.
    """
    gamma = 0.5 + (rng.random() - 0.5) * 0.2   # γ ∈ [0.4, 0.6]
    beta = rng.random() * 5.0                # β ∈ [0, 5]
    i = np.arange(1, n + 1, dtype=float)     # 1 … n
    a = (i + beta) ** (-gamma)
    a = np.clip(a, 0.0, None)
    a *= target_sum / a.sum()
    return a


def _solve_lp_active(a: np.ndarray, M: float, eps_ratio: float = 0.02) -> np.ndarray | None:
    """
    Solve the LP
        maximise    Σ b_j
        subject to  (a * b)_k ≤ M   for all *active* k
                    b_j ≥ 0
    where “active” means the corresponding self‑convolution value is within
    eps_ratio·M of the maximum.
    Returns the optimal vector b (or None on failure).
    """
    n = a.shape[0]

    # 1) identify active convolution indices
    conv_self = _full_convolution(a)
    eps = M * eps_ratio
    active_idx = np.where(conv_self >= M - eps)[0]

    # If the active set is too small we fall back to all constraints.
    if active_idx.size < n:
        active_idx = np.arange(2 * n - 1)

    # 2) build the (active) convolution matrix A where A_{k,i} = a_i if
    #    0 ≤ k-i < n, otherwise 0.  This is a sub‑matrix of the full Toeplitz
    #    matrix that implements the linear convolution a*b.
    col = np.r_[a, np.zeros(n - 1)]
    row = np.r_[a[0], np.zeros(n - 1)]
    T = toeplitz(col, row)                     # shape (2n‑1, n)
    A_active = T[active_idx, :]                # shape (|active|, n)

    # 3) linear programme (maximise sum(b) ↔ minimise –Σ b)
    c = -np.ones(n)                            # minimise –Σ b
    b_ub = np.full(A_active.shape[0], M)
    bounds = [(0, None)] * n

    res = linprog(c, A_ub=A_active, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if res.success:
        return res.x
    else:
        return None


def _mirror_descent_step(a: np.ndarray,
                         target_sum: float,
                         eta: float,
                         eps_ratio: float) -> np.ndarray:
    """
    One exponential‑gradient (mirror‑descent) update that tries to lower
    the maximal entry of the self‑convolution.
    """
    conv = _full_convolution(a)
    M = conv.max()
    active = conv >= (M - eps_ratio * M)
    w = active.astype(float)
    grad = 2.0 * _valid_correlation(w, a)       # sub‑gradient of L∞ objective
    a_new = a * np.exp(-eta * grad)
    # renormalise to keep Σ a = target_sum
    a_new *= target_sum / a_new.sum()
    return a_new


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------


def propose_candidate(budget_s: float = 1000,
                     seed: int = 0,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step‑function that minimises `evaluate_sequence`.
    The routine mixes an active‑set linear‑programming step with
    exponential‑gradient descent, performs many random restarts and returns
    the best sequence found before the time budget expires.
    """
    rng = np.random.default_rng(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 2.0           # safety margin

    # ------------------------------------------------------------------
    # 1. Choose a problem size
    # ------------------------------------------------------------------
    # If a previous solution exists we may reuse its length, otherwise pick
    # a moderately large size that fits comfortably into memory.
    try:
        n0 = len(height_sequence_1)               # type: ignore[name-defined]
    except Exception:
        n0 = 3000
    # Upper bound on n to keep the Toeplitz matrix manageable on a typical
    # platform (≈150 MiB for n≈3000).  We cap at 3500 just to be safe.
    n = min(3500, max(1500, n0))

    target_sum = math.sqrt(2.0 * n)               # Σ a_i = √(2 n)

    # ------------------------------------------------------------------
    # 2. Book‑keeping of the global best
    # ------------------------------------------------------------------
    best_seq: np.ndarray | None = None
    best_score = float("inf")                     # lower is better (equals max conv)

    restart = 0

    # ------------------------------------------------------------------
    # 3. Main optimisation loop – independent random restarts
    # ------------------------------------------------------------------
    while time.time() < deadline:
        restart += 1

        # --------------------------------------------------------------
        # a) Initialise a candidate sequence
        # --------------------------------------------------------------
        # Occasionally start from the previous best (if any) slightly
        # perturbed, otherwise use a fresh random power‑law.
        if best_seq is not None and rng.random() < 0.2:
            a = best_seq.copy()
            a += rng.standard_normal(n) * target_sum * 1e-5
            a = np.clip(a, 0.0, None)
            a *= target_sum / a.sum()
        else:
            a = _initial_powerlaw(n, target_sum, rng)

        # --------------------------------------------------------------
        # b) Local optimisation for this restart
        # --------------------------------------------------------------
        # Schedule parameters
        eta = 0.7                     # initial mirror‑descent step size
        eta_min = 1e-5
        t = 0.18                      # LP convex‑combination weight
        t_min = 0.01
        eps_lp = 0.025                # tolerance for active constraints in LP
        eps_md = 0.02                 # tolerance for active constraints in MD
        md_steps_per_lp = 10          # few mirror‑descent sweeps after each LP
        max_lp_iters = 25             # number of LP updates per restart

        # Record best local solution
        local_best_seq = a.copy()
        local_best_score = _full_convolution(a).max()

        iter_lp = 0
        while time.time() < deadline and iter_lp < max_lp_iters:
            # ---- 1) evaluate current maximum of self‑convolution ----
            conv = _full_convolution(a)
            M = conv.max()
            if M < local_best_score:
                local_best_score = M
                local_best_seq = a.copy()
                if M < best_score:
                    best_score = M
                    best_seq = a.copy()
                    print(f"[restart {restart:02d} LP {iter_lp:02d}] "
                          f"new global best = {best_score:.6f}")

            # ---- 2) linear‑programming step ----
            b = _solve_lp_active(a, M, eps_ratio=eps_lp)
            if b is None or b.sum() == 0.0:
                # LP failed – abort this restart early
                break

            # ---- 3) rescale b to have the correct total mass ----
            scale = target_sum / b.sum()
            g = b * scale

            # ---- 4) convex combination update ----
            a = (1.0 - t) * a + t * g
            a *= target_sum / a.sum()          # re‑normalise (numerical safety)

            # ---- 5) a few mirror‑descent sweeps to flatten ----
            for _ in range(md_steps_per_lp):
                a = _mirror_descent_step(a, target_sum, eta, eps_md)

            # ---- 6) update schedules ----
            t = max(t_min, t * 0.94)           # slowly shrink LP step size
            eta = max(eta_min, eta * 0.97)     # shrink mirror‑descent step
            eps_lp = max(0.005, eps_lp * 0.96) # tighten LP active set
            eps_md = max(0.001, eps_md * 0.96) # tighten MD active set

            iter_lp += 1

        # --------------------------------------------------------------
        # End of this restart – compare local best with global best
        # --------------------------------------------------------------
        if local_best_score < best_score:
            best_score = local_best_score
            best_seq = local_best_seq.copy()
            print(f"[restart {restart:02d}] improved global best = {best_score:.6f}")

    # ------------------------------------------------------------------
    # 4. Fallback safe return
    # ------------------------------------------------------------------
    if best_seq is None:
        # Should never happen – return a flat distribution as a safe default
        best_seq = np.full(n, target_sum / n)

    total_time = time.time() - start_time
    print(f"[done] time = {total_time:.1f}s, restarts = {restart}, "
          f"best max‑conv = {best_score:.6f}")

    # Return a plain Python list as required by the evaluator
    return best_seq.tolist()