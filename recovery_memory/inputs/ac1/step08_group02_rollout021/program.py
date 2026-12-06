"""
Improved step‑function optimiser.

Strategy
--------
* Warm‑start from a previously found sequence (global `height_sequence_1`).
* Keep the ∑a_i = √(2 n) normalisation – the evaluation reduces to the
  maximal entry of the auto‑convolution.
* Phase 1 – Linear‑programming redistribution:
    – For the current sequence f compute M = max(f*f).
    – Solve the LP  maximise   ∑g_j   subject to   f*g ≤ M  and   g ≥ 0.
      (`f*g` is linear in g, so the LP is cheap.)
    – Scale g to the required sum and mix it with f (line‑search on the
      mixing coefficient).  This strictly reduces the maximal convolution
      value when possible.
* Phase 2 – Adam on a smooth log‑sum‑exp approximation of the max,
  exactly as in the previous state‑of‑the‑art code.
* Phase 3 – Simple hill‑climber that transfers tiny amounts of mass
  between coordinates, accepting only improving moves.
* All steps respect the global 1000 s budget; the best sequence found is
  stored in the global variable `height_sequence_1` for warm‑starting
  future runs.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# ----------------------------------------------------------------------
# Simplex projection (onto {x ≥ 0, Σx = s})
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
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
# Full linear auto‑convolution via FFT (fast)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast objective (max of auto‑convolution) – sum is assumed fixed
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return the maximal entry of the auto‑convolution."""
    s = seq.sum()
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Surrogate gradient based on log‑sum‑exp (soft‑max)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Compute ∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using a single convolution.
    """
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[conv.argmax()] = 1.0
    else:
        w = w_raw / w_sum
    rev = a[::-1]
    m = 2 * n
    fw = np.fft.rfft(w, n=m)
    frev = np.fft.rfft(rev, n=m)
    tmp = np.fft.irfft(fw * frev, n=m)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Adam optimiser on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def adam_optimize(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 60000,
    beta_start: float = 5.0,
    beta_end: float = 200000.0,
    lr0: float = 0.2,
) -> tuple[np.ndarray, float]:
    """
    Adam optimiser for the smooth max‑convolution objective.
    Returns (best_sequence, its max‑convolution value).
    """
    eps_log = 1e-12
    y = np.log(np.maximum(init_seq, eps_log))
    m = np.zeros_like(y)
    v = np.zeros_like(y)
    beta1 = 0.9
    beta2 = 0.999
    eps_adam = 1e-8

    best_seq = None
    best_val = np.inf

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        # exponentiate and enforce the exact sum
        a = np.exp(y)
        sum_a = a.sum()
        if sum_a == 0.0:
            a = np.full_like(a, target_sum / a.size)
            sum_a = target_sum
        a_scaled = a * (target_sum / sum_a)

        conv = linear_convolution(a_scaled)
        cur_val = conv.max()
        if cur_val < best_val:
            best_val = cur_val
            best_seq = a_scaled.copy()

        # exponential beta schedule
        t = it / max_iters
        beta = beta_start * (beta_end / beta_start) ** t

        grad_a = surrogate_gradient(a_scaled, beta, conv)

        # map gradient to log‑space
        weighted_average = np.dot(grad_a, a_scaled) / target_sum
        grad_y = a_scaled * (grad_a - weighted_average)

        # Adam update
        m = beta1 * m + (1.0 - beta1) * grad_y
        v = beta2 * v + (1.0 - beta2) * (grad_y ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        lr_t = lr0 / math.sqrt(it)
        y -= lr_t * m_hat / (np.sqrt(v_hat) + eps_adam)

        # keep y bounded
        y = np.clip(y, -25.0, 25.0)

    if best_seq is None:
        best_seq = simplex_projection(init_seq, target_sum)
        best_val = fast_score(best_seq)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Tiny mass‑transfer hill‑climber
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill‑climbing that keeps improving the max‑convolution."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = fast_score(best_seq)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue

        remaining = deadline - time.time()
        base_eps = 0.003 * target_sum / n
        if random.random() < 0.3:
            eps = min(0.01 * target_sum / n, 0.5 * best_seq[i])
        else:
            eps = min(base_eps, 0.5 * best_seq[i])

        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps

        cur_max = fast_score(cand)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")

    return best_seq


# ----------------------------------------------------------------------
# Light smoothing (3‑point kernel) and re‑projection
# ----------------------------------------------------------------------
def smooth_sequence(seq: np.ndarray, target_sum: float, times: int = 2) -> np.ndarray:
    """Apply a simple 3‑point smoothing a few times (project after each)."""
    kernel = np.array([0.25, 0.5, 0.25])
    cur = seq.copy()
    for _ in range(times):
        cur = np.convolve(cur, kernel, mode="same")
        cur = simplex_projection(cur, target_sum)
    return cur


# ----------------------------------------------------------------------
# Build the convolution matrix A such that A @ g = f * g (full linear)
# ----------------------------------------------------------------------
def conv_matrix(f: np.ndarray) -> np.ndarray:
    """Return the (2n‑1)×n matrix that maps g → f * g (full linear conv)."""
    n = f.shape[0]
    col = np.r_[f, np.zeros(n - 1)]
    row = np.r_[f[0], np.zeros(n - 1)]
    A = toeplitz(col, row)                # shape (2n‑1, n)
    return A


# ----------------------------------------------------------------------
# Optimisation for a single length using LP + Adam + HC
# ----------------------------------------------------------------------
def optimise_length(
    n: int,
    init_seq: np.ndarray | None,
    deadline: float,
) -> tuple[np.ndarray, float]:
    """
    Return the best sequence of length n found before `deadline`,
    together with its max‑convolution value.
    """
    target_sum = math.sqrt(2.0 * n)

    # ---- warm start --------------------------------------------------
    if init_seq is not None:
        seq = simplex_projection(np.asarray(init_seq, dtype=float), target_sum)
    else:
        seq = np.random.gamma(shape=0.5, scale=target_sum / n, size=n)
        seq = simplex_projection(seq, target_sum)

    # occasional symmetrisation (often helpful for convolution)
    seq = (seq + seq[::-1]) / 2.0
    seq = simplex_projection(seq, target_sum)

    best_seq = seq.copy()
    best_val = fast_score(best_seq)

    # ---------------------------------------------------------------
    # Phase 1 – LP redistribution
    # ---------------------------------------------------------------
    lp_iter = 0
    while time.time() < deadline - 5.0:
        M = fast_score(seq)          # current max‑convolution
        A = conv_matrix(seq)         # (2n‑1) × n

        # Linear program: maximise Σ g_j   ⇔   minimise -Σ g_j
        lp_res = linprog(
            c=-np.ones(n),
            A_ub=A,
            b_ub=np.full(2 * n - 1, M),
            bounds=[(0, None)] * n,
            method="highs",
        )
        if not lp_res.success:
            print(f"[LP] iteration {lp_iter} failed: {lp_res.message}")
            break

        g = lp_res.x
        s_g = g.sum()
        if s_g == 0.0:      # degenerate – add a tiny jitter and continue
            seq += 0.001 * np.random.randn(n)
            seq = np.maximum(seq, 0.0)
            seq = simplex_projection(seq, target_sum)
            continue

        # Scale g to the required sum
        g = g * (target_sum / s_g)

        # ---- line search on mixing coefficient --------------------
        improved = False
        mix_factors = (0.5, 0.25, 0.75, 0.1, 0.9)
        for t in mix_factors:
            cand = (1.0 - t) * seq + t * g
            cand = simplex_projection(cand, target_sum)
            cand_val = fast_score(cand)
            if cand_val < best_val - 1e-12:
                best_val = cand_val
                best_seq = cand.copy()
                seq = cand.copy()
                improved = True
                print(f"[LP] iter {lp_iter}, t={t:.2f} → new best max = {best_val:.6f}")
                break

        if not improved:
            # No mixing gave an improvement – fall back to the pure g
            seq = g.copy()
            seq = simplex_projection(seq, target_sum)

        lp_iter += 1
        if lp_iter >= 200:          # safety stop
            break

    # ---------------------------------------------------------------
    # Phase 2 – Adam refinement on smooth max
    # ---------------------------------------------------------------
    if time.time() < deadline - 3.0:
        seq, _ = adam_optimize(
            init_seq=best_seq,
            target_sum=target_sum,
            deadline=deadline - 2.0,
            max_iters=40000,
            beta_start=5.0,
            beta_end=200000.0,
            lr0=0.25,
        )
        best_seq = seq
        best_val = fast_score(best_seq)
        print(f"[Adam] after LP, best max = {best_val:.6f}")

    # ---------------------------------------------------------------
    # Phase 3 – cheap hill‑climber polishing
    # ---------------------------------------------------------------
    if time.time() < deadline - 1.0:
        best_seq = hill_climb(best_seq, target_sum, deadline)
        best_val = fast_score(best_seq)
        print(f"[HC] final best max = {best_val:.6f}")

    # final projection & clipping (just to obey the security checks)
    best_seq = simplex_projection(best_seq, target_sum)
    best_seq = np.clip(best_seq, 0.0, 1000.0)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence` within the allotted time budget.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    # ------------------------------------------------------------------
    # Choose sequence length (reuse the previous length if available)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        n_start = len(globals()["height_sequence_1"])
        prev_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
    else:
        n_start = 2000
        prev_seq = None

    print(f"\n=== Optimising length n = {n_start} ===")

    # ------------------------------------------------------------------
    # Main optimisation driver for the chosen length
    # ------------------------------------------------------------------
    seq_best, score_best = optimise_length(n_start, prev_seq, deadline)

    # ------------------------------------------------------------------
    # Final evaluation with the true (clipped) objective
    # ------------------------------------------------------------------
    try:
        true_score = evaluate_sequence(seq_best.tolist())
    except Exception as exc:
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", exc)

    print(
        f"\nSearch finished – best fast max = {score_best:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {n_start}"
    )

    # make the sequence available for the next run
    globals()["height_sequence_1"] = seq_best.tolist()
    return seq_best.tolist()