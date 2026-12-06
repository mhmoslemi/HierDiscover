"""
Propose a candidate step‑function that (empirically) improves the
previous bound ~1.517.  The search combines three ideas:

1.  A multiplicative mirror‑descent on the probability simplex
    (updates a ← a·exp(−η·gradient) and renormalisation).
    The gradient of a soft‑max approximation of the ℓ∞‑norm of the
    self‑convolution is computed via FFT.  A running exponential average
    of the gradient (β≈0.9) provides a smoother direction and an
    adaptive step size (η decays when no improvement is seen).

2.  Periodic exact “LP‑refinement’’ steps.  For the current distribution
    `f` we solve the linear programme
          maximise   Σ g_i
          subject to conv(f,g) ≤ M   (M = max(conv(f,f)))
                     g_i ≥ 0
    using only the constraints that are active (those attaining the
    maximum up to a small tolerance).  The LP is tiny (a few dozen rows)
    and solved with `scipy.optimize.linprog`.  The resulting `g` is
    mixed with `f` using a small convex‑combination weight `t`; several
    candidate `t` values are tried and the best mixture is kept.

3.  A small set of diverse initialisations (Beta‑shapes, a Dirichlet
    sample, the uniform distribution and – if available – the previous
    best construction `height_sequence_1`).  The optimiser is run on each
    start until the global time budget (≈1000 s) expires, keeping the
    best sequence seen.

All numbers are kept non‑negative and normalised to ℓ₁‑norm = 1,
which is harmless because the evaluation function is homogeneous.
The routine respects the time budget, prints progress and finally
returns the best sequence as a plain Python list.
"""

import time
import numpy as np
from scipy.special import beta as beta_func
from scipy.optimize import linprog
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Low‑level utilities (no closures, no lambdas)
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two not less than x."""
    return 1 << (x - 1).bit_length()


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of a vector onto the simplex
    { x ≥ 0, Σ x = s }.
    Implements the O(n log n) algorithm of Wang & Carreira‑Perpiñán (2013).
    """
    if s < 0:
        raise ValueError("simplex size must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                # descending sort
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    rho = np.where(u - cssv / ind > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


def _softmax_weights(b: np.ndarray, alpha: float) -> np.ndarray:
    """
    Soft‑max weighting of a vector `b`.  The shift by `max(b)` avoids overflow.
    Returns a probability vector (sums to 1).
    """
    b_max = b.max()
    shifted = b - b_max                       # ≤ 0
    exp_vals = np.exp(alpha * shifted)
    total = exp_vals.sum()
    if total == 0.0:                          # all far below the max
        return np.full_like(b, 1.0 / b.size)
    return exp_vals / total


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Linear convolution via FFT (real, fast).  Length of the result
    = len(x) + len(y) - 1.
    """
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Return a * a (linear convolution) using FFT."""
    return _convolution_fft(a, a)


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of Σ_k w_k (a*a)_k w.r.t. `a`.
    It is `2 * conv(a, rev(w))` restricted to the first |a| entries.
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)      # length = n + (2n‑1) -1
    start = w.size - 1
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


def _beta_pdf(alpha: float, n: int) -> np.ndarray:
    """
    Symmetric Beta(α,α) density on the grid {i/(n‑1)}_{i=0}^{n‑1}.
    Endpoints where the density would blow up (α<1) are set to 0.
    The result is normalised to ℓ₁‑norm = 1.
    """
    idx = np.arange(n, dtype=float)
    x = idx / (n - 1)                     # grid in [0,1]
    # avoid exact 0 or 1 for α<1 to keep finite numbers
    eps = 1e-15
    x = np.clip(x, eps, 1.0 - eps)
    pdf = np.power(x, alpha - 1) * np.power(1.0 - x, alpha - 1)
    # normalising constant of the continuous Beta distribution
    norm = beta_func(alpha, alpha)
    pdf = pdf / norm
    pdf_sum = pdf.sum()
    if pdf_sum == 0:
        pdf = np.full_like(pdf, 1.0 / n)
    else:
        pdf = pdf / pdf_sum                # ℓ₁‑norm = 1
    return pdf


# ----------------------------------------------------------------------
# Linear‑programming sub‑routine (active‑set version)
# ----------------------------------------------------------------------


def _solve_lp_for_f(f: np.ndarray, M: float,
                    tol_active: float = 1e-6,
                    max_active_iters: int = 5) -> np.ndarray:
    """
    Solve   maximise Σ g_i   s.t.   (f*g)_k ≤ M  for a *active* set of k.
    The active set starts with all indices where the self‑convolution of f
    is within `tol_active` of its maximum M and is enlarged with any
    violating constraints found after solving.
    Returns a feasible `g` (may be sub‑optimal if the active set is too
    small after the allowed iterations).
    """
    n = f.shape[0]
    # initial active set from the current self‑convolution
    b_self = _self_convolution(f)
    active = np.where(b_self >= M - tol_active)[0]
    if active.size == 0:
        active = np.array([np.argmax(b_self)])  # fallback – at least one row

    for _ in range(max_active_iters):
        # Build sparse constraint matrix A_ub * g ≤ M
        # Row i corresponds to convolution index k = active[i]
        rows = []
        cols = []
        data = []
        for row_idx, k in enumerate(active):
            i_start = max(0, k - (n - 1))
            i_end = min(k, n - 1)
            cols_range = np.arange(i_start, i_end + 1, dtype=int)
            rows_range = np.full(cols_range.shape, row_idx, dtype=int)
            # values are f_{k-i}
            vals = f[k - cols_range]
            rows.append(rows_range)
            cols.append(cols_range)
            data.append(vals)
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        data = np.concatenate(data)
        A_ub = sp.csr_matrix((data, (rows, cols)), shape=(active.size, n))
        b_ub = np.full(active.size, M)

        # Objective: maximise Σ g  → minimise -Σ g
        c = -np.ones(n)

        # Solve LP (highs is fast and accepts sparse A_ub)
        res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                      bounds=(0, None), method='highs')
        if not res.success:
            # If the solver fails, fall back to the current f
            return f.copy()
        g0 = res.x

        # Verify feasibility on the *full* convolution
        conv_fg = _convolution_fft(f, g0)
        max_conv = conv_fg.max()
        if max_conv <= M + 1e-12:
            return g0

        # Add any newly violated constraints to the active set
        viol = np.where(conv_fg > M + 1e-12)[0]
        new_active = set(active.tolist()).union(set(viol.tolist()))
        if len(new_active) == active.size:          # no progress
            return g0
        active = np.array(sorted(new_active))

    return g0  # best effort after limited active‑set expansions


# ----------------------------------------------------------------------
# Core optimisation routine (mirror descent + occasional LP)
# ----------------------------------------------------------------------


def _optimize_sequence(start_a: np.ndarray,
                       n: int,
                       deadline: float,
                       lp_interval: int = 3000) -> tuple[np.ndarray, float]:
    """
    Perform the main search starting from `start_a` (ℓ₁‑norm = 1).
    Returns the best sequence found and its evaluation score.
    """
    a = start_a.copy()
    best_a = a.copy()
    best_score = 2.0 * n * _self_convolution(a).max()

    # Hyper‑parameters
    lr = 0.5                     # learning rate for multiplicative update
    lr_min, lr_max = 0.001, 2.0
    beta_avg = 0.9               # exponential averaging of the gradient
    g_avg = np.zeros_like(a)
    alpha = 1.5                 # start of soft‑max smoothing
    alpha_inc = 1.012           # multiplicative increase per iteration
    alpha_max = 200.0
    no_improve = 0
    jitter_std = 1e-5
    it = 0

    while time.time() < deadline:
        # ---------- a) current objective ----------
        b = _self_convolution(a)
        max_b = b.max()
        cur_score = 2.0 * n * max_b

        # ---------- b) record improvement ----------
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_a = a.copy()
            print(f"[improve] iter {it:6d} | score={best_score:.6f} "
                  f"| max_b={max_b:.6e} | lr={lr:.4f} | alpha={alpha:.2f}")
            # become a bit bolder after success
            lr = min(lr * 1.05, lr_max)
            no_improve = 0
        else:
            lr = max(lr * 0.97, lr_min)
            no_improve += 1

        # ---------- c) early exit ----------
        if best_score < 1.503:
            break

        # ---------- d) construct weighting ----------
        if alpha < alpha_max:
            w = _softmax_weights(b, alpha)
        else:
            mask = (b >= max_b - 1e-12)
            w = mask.astype(float)
            w_sum = w.sum()
            if w_sum > 0:
                w /= w_sum
            else:
                w = np.full_like(b, 1.0 / b.size)

        # ---------- e) gradient (with exponential averaging) ----------
        grad = _gradient(a, w)
        g_avg = beta_avg * g_avg + (1.0 - beta_avg) * grad

        # ---------- f) multiplicative mirror‑descent step ----------
        delta = -lr * g_avg
        # clipping prevents overflow/underflow in the exponent
        delta = np.clip(delta, -20.0, 20.0)
        a = a * np.exp(delta)
        # renormalise to the simplex
        sum_a = a.sum()
        if sum_a == 0.0:
            a = np.full_like(a, 1.0 / n)
        else:
            a = a / sum_a

        # ---------- g) occasional LP refinement ----------
        if (it + 1) % lp_interval == 0:
            # Solve LP to obtain a feasible partner g
            g0 = _solve_lp_for_f(a, max_b,
                                 tol_active=1e-6,
                                 max_active_iters=5)
            sum_g0 = g0.sum()
            if sum_g0 > 0:
                g = g0 / sum_g0          # bring back to ℓ₁‑norm = 1
                # try a few convex‑combination weights
                t_grid = [0.05, 0.1, 0.2, 0.35, 0.5]
                best_local = a.copy()
                best_local_score = cur_score
                for t in t_grid:
                    cand = (1.0 - t) * a + t * g
                    cand = cand / cand.sum()
                    cand_score = 2.0 * n * _self_convolution(cand).max()
                    if cand_score < best_local_score:
                        best_local_score = cand_score
                        best_local = cand
                a = best_local
                # possible tiny improvement – treat as an iteration success
                if best_local_score < cur_score - 1e-12:
                    no_improve = 0
                    lr = min(lr * 1.03, lr_max)

        # ---------- h) jitter to escape plateaus ----------
        if no_improve > 300:
            jitter = np.random.normal(scale=jitter_std, size=n)
            a = a + jitter
            a = np.maximum(a, 0.0)
            a = a / a.sum()
            no_improve = 0
            print(f"[jitter] iter {it:6d}")

        # ---------- i) update soft‑max sharpness ----------
        alpha = min(alpha * alpha_inc, alpha_max)

        it += 1

    return best_a, best_score


# ----------------------------------------------------------------------
# Entry point required by the evaluation harness
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function (list of heights) that
    minimises ``evaluate_sequence``.  The routine respects a time budget,
    prints progress, and finally returns the best sequence found.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5   # small safety margin

    # problem size – a finer grid gives a tighter bound but costs more
    n = 8001
    simplex_sum = 1.0

    # --------------------------------------------------------------
    # 1. Gather a few diverse starting points
    # --------------------------------------------------------------
    start_candidates = []

    # a) previous best (if the global variable exists)
    if 'height_sequence_1' in globals():
        seq = np.asarray(height_sequence_1, dtype=float)
        if seq.size == n:
            start_candidates.append(seq / seq.sum())
        else:
            # resample to current n by linear interpolation
            x_old = np.linspace(0.0, 1.0, seq.size)
            x_new = np.linspace(0.0, 1.0, n)
            seq_resampled = np.interp(x_new, x_old, seq)
            start_candidates.append(seq_resampled / seq_resampled.sum())

    # b) a handful of analytically motivated shapes
    for a in [0.5, 1.0, 2.0, 3.0]:
        start_candidates.append(_beta_pdf(a, n))

    # c) a sparse random Dirichlet (spiky start)
    start_candidates.append(np.random.dirichlet(np.full(n, 0.5)))

    # d) uniform distribution (trivial baseline)
    start_candidates.append(np.full(n, 1.0 / n))

    # ensure all candidates lie on the simplex
    start_candidates = [_project_simplex(c, simplex_sum) for c in start_candidates]

    # --------------------------------------------------------------
    # 2. Run the optimiser on each start, respecting the overall budget
    # --------------------------------------------------------------
    best_seq = None
    best_score = np.inf
    start_idx = 0

    while time.time() < deadline and start_idx < len(start_candidates):
        a0 = start_candidates[start_idx].copy()
        # allocate a modest chunk of the remaining time to this start
        remaining = deadline - time.time()
        # we allow at most 250 seconds per start (or whatever is left)
        per_start_deadline = time.time() + min(250.0, remaining / (len(start_candidates) - start_idx))

        print(f"[start] index={start_idx} | allocated {per_start_deadline - time.time():.1f}s")
        seq_opt, score_opt = _optimize_sequence(a0, n, per_start_deadline, lp_interval=3000)

        if score_opt < best_score:
            best_score = score_opt
            best_seq = seq_opt.copy()
            print(f"[global improve] new best score = {best_score:.6f}")

        start_idx += 1

    # --------------------------------------------------------------
    # 3. Return the best sequence found (as a plain Python list)
    # --------------------------------------------------------------
    if best_seq is None:
        # very unlikely, but keep a safe fallback
        best_seq = np.full(n, 1.0 / n)

    print(f"[final] best_score={best_score:.6f} after {start_idx} starts")
    return best_seq.tolist()