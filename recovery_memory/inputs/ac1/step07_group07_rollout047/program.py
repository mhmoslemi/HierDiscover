"""
Improved step‑function search for the self‑convolution peak.

The search consists of several stages:

1.  A broad sweep of analytic families (uniform, exponential, power‑law,
    half‑cosine, sinusoid, beta‑type, random Gamma).  All candidates are
    normalised to the required ℓ¹‑norm and evaluated via FFT.
2.  A long “exponentiated‑Adam” optimisation on a smooth log‑sum‑exp
    surrogate of the peak.  Several restarts with random jitter are
    performed; each run uses many iterations and a slowly increasing
    temperature (β) to approach the true max.
3.  Projected sub‑gradient descent on the exact max‑convolution (the
    gradient of the active convolution index is 2·reversed f shifted).
4.  One refinement via a linear program:
       maximise Σbₖ   subject to   f * b ≤ M   and   b ≥ 0 .
   The LP solution is blended back into the current vector.
5.  A final hill‑climber that moves tiny masses between coordinates.
   Both a “large‑step” and a “small‑step” phase are used.

All helpers are defined at module level, the search respects the supplied
time budget and returns the best feasible sequence found.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Simplex projection {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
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
# Linear convolution via FFT (full, length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution_fft(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    L = 1 << ((2 * n - 2).bit_length())          # next power of two ≥ 2n‑1
    fx = np.fft.rfft(x, n=L)
    conv = np.fft.irfft(fx * fx, n=L)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
# Normalise a raw vector to the required ℓ¹‑norm and return its max conv
# ----------------------------------------------------------------------
def normalise_and_max(seq_raw: np.ndarray, target_sum: float):
    seq = np.asarray(seq_raw, dtype=float)
    total = seq.sum()
    if total <= 0.0:
        return None, np.inf
    seq = seq * (target_sum / total)
    max_conv = linear_convolution_fft(seq).max()
    return seq, max_conv


# ----------------------------------------------------------------------
# Exponentiated Adam optimiser on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def adam_exponentiated_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 200_000,
    beta_start: float = 2.0,
    beta_end: float = 8000.0,
    alpha: float = 0.12,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    # Adam moments
    m = np.zeros_like(seq)
    v = np.zeros_like(seq)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    best_seq = seq.copy()
    best_max = np.inf

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution_fft(seq)
        cur_max = conv.max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

        # temperature schedule (soft‑max sharpness)
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        # log‑sum‑exp weights
        max_c = cur_max
        w_raw = np.exp(beta * (conv - max_c))
        w_sum = w_raw.sum()
        if w_sum == 0.0:
            w = np.zeros_like(w_raw)
            w[conv.argmax()] = 1.0
        else:
            w = w_raw / w_sum

        # gradient of the surrogate (FFT‑based)
        rev = seq[::-1]
        L = 1 << ((len(rev) + len(w) - 2).bit_length())
        rev_fft = np.fft.rfft(rev, L)
        w_fft = np.fft.rfft(w, L)
        grad_full = np.fft.irfft(rev_fft * w_fft, L)
        grad = 2.0 * grad_full[len(rev) - 1 : len(rev) - 1 + n]

        # Adam update (exponentiated)
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)

        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = -alpha * m_hat / (np.sqrt(v_hat) + eps)
        step = np.clip(step, -10.0, 10.0)

        seq = seq * np.exp(step)
        seq = np.maximum(seq, 0.0)
        total = seq.sum()
        if total > 0.0:
            seq = seq * (target_sum / total)
        else:
            seq = np.full_like(seq, target_sum / n)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple projected sub‑gradient descent on the exact max‑convolution
# ----------------------------------------------------------------------
def projected_subgradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 150_000,
    lr_start: float = 0.5,
    lr_decay: float = 0.9995,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = np.inf

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution_fft(seq)
        cur_max = conv.max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

        max_i = int(conv.argmax())
        # gradient of the active convolution entry
        grad = np.zeros_like(seq)
        idx = max_i - np.arange(n)
        mask = (idx >= 0) & (idx < n)
        grad[mask] = 2.0 * seq[idx[mask]]

        lr = lr_start * (lr_decay ** it)
        seq = seq - lr * grad
        seq = np.maximum(seq, 0.0)
        seq = simplex_projection(seq, target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Linear‑program refinement step (maximising Σb under f * b ≤ M)
# ----------------------------------------------------------------------
def lp_refine(seq: np.ndarray, target_sum: float, deadline: float, blend: float = 0.2):
    n = seq.shape[0]
    m_len = 2 * n - 1
    M = linear_convolution_fft(seq).max()

    # Build the dense constraint matrix A where A[i, j] = f[i‑j] if in range
    A = np.zeros((m_len, n), dtype=float)
    for j in range(n):
        A[j : j + n, j] = seq

    # Linprog: maximise sum b  ⇔ minimise -sum b
    c = -np.ones(n)
    ub = np.full(m_len, M)
    bounds = [(0.0, None)] * n

    # Give the solver at most the remaining time minus a safety margin
    time_left = deadline - time.time()
    options = {"presolve": True}
    if time_left > 2.0:
        options["time_limit"] = max(1.0, time_left - 1.0)

    res = linprog(
        c,
        A_ub=A,
        b_ub=ub,
        bounds=bounds,
        method="highs",
        options=options,
    )
    if not res.success or res.x is None:
        return seq  # fall back to no change

    b = res.x
    sumb = b.sum()
    if sumb <= 0.0:
        return seq
    b = b * (target_sum / sumb)

    # Blending
    seq = (1.0 - blend) * seq + blend * b
    seq = simplex_projection(seq, target_sum)
    return seq


# ----------------------------------------------------------------------
# Tiny random mass transfers (hill climber)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float, step_frac: float = 0.001):
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution_fft(best_seq).max()
    eps = step_frac * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_max = linear_convolution_fft(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
    return best_seq


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence that minimises the
    peak of its self‑convolution under the ℓ¹‑norm constraint Σaᵢ = √(2 n).
    The routine respects the supplied time budget and returns the best
    sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5  # safety margin

    # problem size (2500 gives a good trade‑off between speed and quality)
    n = 2500
    target = math.sqrt(2.0 * n)

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to evaluate and possibly update the global best
    # ------------------------------------------------------------------
    def consider_candidate(seq_raw: np.ndarray, label: str):
        nonlocal best_seq, best_max
        seq, cur_max = normalise_and_max(seq_raw, target)
        if seq is None:
            return
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 0 – extensive analytic families (size n)
    # ------------------------------------------------------------------
    x = np.arange(n, dtype=float) + 0.5

    # Uniform
    consider_candidate(np.full(n, 1.0), "uniform")

    # Exponential decays (left‑to‑right)
    for gamma in np.logspace(-4, -1.5, num=12):
        cand = np.exp(-gamma * np.arange(n))
        consider_candidate(cand, f"exp_left_γ{gamma:.5g}")

    # Exponential increases (right‑to‑left) – just reverse the above
    for gamma in np.logspace(-4, -1.5, num=12):
        cand = np.exp(-gamma * np.arange(n)[::-1])
        consider_candidate(cand, f"exp_right_γ{gamma:.5g}")

    # Power‑law decreasing
    for alpha in np.linspace(0.35, 0.70, 8):
        cand = (np.arange(1, n + 1, dtype=float) ** -alpha)
        consider_candidate(cand, f"power_a{alpha:.2f}")

    # Half‑cosine raised to a power (monotone decreasing)
    for p in (0.5, 1.0, 1.5, 2.0, 3.0):
        cand = (np.cos(np.pi * np.arange(n) / (2 * n - 1)) + 1.0) ** p
        consider_candidate(cand, f"halfcos_p{p}")

    # Sinusoidal rise (smooth monotone)
    cand = np.sin(np.pi * (np.arange(n) + 0.5) / (2 * n))
    consider_candidate(cand, "sin_half")

    # Beta‑type (x^α (L‑x)^β) – asymmetric by shifting the centre
    for α in (0.5, 1.0, 1.5):
        for β in (0.5, 1.0, 1.5):
            cand = (x ** α) * ((n + 0.5 - x) ** β)
            consider_candidate(cand, f"beta_a{α}_b{β}")

    # Random Gamma draws (varying shape)
    for a in (0.3, 0.6, 1.0, 2.0):
        cand = np.random.gamma(a, size=n)
        consider_candidate(cand, f"gamma_a{a}")

    # Pure random vectors
    for i in range(5):
        cand = np.random.rand(n)
        consider_candidate(cand, f"rand{i}")

    # Previous global construction, if available
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        consider_candidate(prev, "prev_global")

    # ------------------------------------------------------------------
    # Phase 1 – exponentiated‑Adam refinement (multiple restarts)
    # ------------------------------------------------------------------
    time_left = deadline - time.time()
    if time_left > 300.0:
        # use the current best as a warm start (or random if none yet)
        if best_seq is not None:
            start_vec = best_seq.copy()
        else:
            start_vec = np.random.rand(n)

        restarts = 0
        max_restarts = 6
        while time.time() < deadline - 30.0 and restarts < max_restarts:
            # small jitter before each restart
            jitter = np.random.randn(n) * (target / n) * 0.03
            init = start_vec + jitter
            init = np.maximum(init, 0.0)

            sub_deadline = min(deadline - 5.0,
                               time.time() + (deadline - time.time()) / (max_restarts - restarts))

            seq_opt, max_opt = adam_exponentiated_descent(
                init,
                target,
                sub_deadline,
                max_iters=180_000,
                beta_start=2.0,
                beta_end=10000.0,
                alpha=0.10,
            )
            if max_opt < best_max:
                best_max = max_opt
                best_seq = seq_opt.copy()
                print(f"[Adam restart {restarts}] new best max={best_max:.8f}")

            restarts += 1

    # ------------------------------------------------------------------
    # Phase 2 – projected sub‑gradient descent on the true max
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 30.0:
        sub_deadline = deadline - 20.0
        seq_opt, max_opt = projected_subgradient_descent(
            best_seq,
            target,
            sub_deadline,
            max_iters=200_000,
            lr_start=0.8,
            lr_decay=0.9996,
        )
        if max_opt < best_max:
            best_max = max_opt
            best_seq = seq_opt.copy()
            print(f"[Sub‑grad] new best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 3 – LP refinement (one or two rounds if time permits)
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 15.0:
        # First LP step
        best_seq = lp_refine(best_seq, target, deadline, blend=0.25)
        cur_max = linear_convolution_fft(best_seq).max()
        if cur_max < best_max:
            best_max = cur_max
            print(f"[LP 1] new best max={best_max:.8f}")

        # Optional second LP step (if still time)
        if time.time() < deadline - 10.0:
            best_seq = lp_refine(best_seq, target, deadline, blend=0.20)
            cur_max = linear_convolution_fft(best_seq).max()
            if cur_max < best_max:
                best_max = cur_max
                print(f"[LP 2] new best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 4 – final hill‑climbing polish (large then small steps)
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 5.0:
        # large‑step pass
        best_seq = hill_climb(best_seq, target, deadline, step_frac=0.01)
        # small‑step pass
        best_seq = hill_climb(best_seq, target, deadline, step_frac=0.001)

    # ------------------------------------------------------------------
    # Final projection onto the simplex and return
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target / n)
    else:
        best_seq = simplex_projection(best_seq, target)

    final_max = linear_convolution_fft(best_seq).max()
    print(f"Search finished – final max={final_max:.8f}, length={n}")

    return best_seq.tolist()