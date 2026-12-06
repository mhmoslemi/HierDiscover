"""
Hybrid LP‑guided refinement for the min‑max self‑convolution problem.

The algorithm:
1. Initialise from the best known sequence (height_sequence_1) or from a uniform
   distribution on the simplex Σa = √(2 n).
2. Repeatedly solve a linear programme
      maximise   Σ g_j
      subject to f*g ≤ M   (M = current max‑convolution)
                 g ≥ 0
                 Σ g ≤ Σ f (=√(2n))
   The LP finds a direction that cannot increase the max‑convolution.
   The new point is taken as   f←Π_S((1‑λ)f+λ g)   (projection onto the simplex).
3. After the LP phase, a short projected gradient descent on a smooth
   log‑sum‑exp surrogate sharpens the result, followed by a cheap simulated‑
   annealing and a hill‑climber for final polishing.
All steps respect the global time budget (default 1000 s).
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Simplex projection (onto {x ≥ 0, Σx = s})
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto the simplex."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                # descending sort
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
# Fast full linear convolution (real FFT, length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Build the (2n‑1)×n convolution matrix A such that A @ g = f * g
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Returns a dense matrix A with shape (2n‑1, n) satisfying A @ g = f * g.
    The i‑th row of A contains the coefficients of f that multiply g_j
    to produce the i‑th entry of the linear convolution.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    col = np.concatenate([f, np.zeros(n - 1, dtype=f.dtype)])
    row = np.zeros(n, dtype=f.dtype)
    row[0] = f[0]
    A = toeplitz(col, row)[:rows, :n]
    return A


# ----------------------------------------------------------------------
# Linear programme: maximise Σ g_j  subject to  f*g ≤ M  ,  g ≥ 0 , Σ g ≤ S
# ----------------------------------------------------------------------
def lp_max_sum_under_conv(f: np.ndarray, M: float, S: float) -> np.ndarray:
    """
    Solve the LP described above using scipy.optimize.linprog (HiGHS).
    Returns the optimal g (may be all zeros if the LP fails).
    """
    n = f.shape[0]
    # convolution matrix (2n‑1) × n
    A = build_conv_matrix(f)
    rows = A.shape[0]

    # inequality matrix: first rows enforce f*g ≤ M, last row enforces Σg ≤ S
    A_ub = np.vstack([A, np.ones((1, n))])
    b_ub = np.concatenate([np.full(rows, M), np.array([S])])

    # objective: maximise Σg  → minimise −Σg
    c = -np.ones(n)

    bounds = [(0.0, None)] * n

    # linprog with HiGHS (fast, supports dense matrices)
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if res.success:
        return res.x
    # fallback: interior‑point (rare)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="interior-point")
    if res.success:
        return res.x
    # ultimate fallback: return the current vector (no change)
    return f.copy()


# ----------------------------------------------------------------------
# Surrogate gradient of the smooth log‑sum‑exp approximation to max
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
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
    # gradient = 2 * (reversed a) convolved with weights
    rev = a[::-1]
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected (momentum) gradient descent on the surrogate.
# Returns best sequence seen and its max‑convolution value.
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 25000,
    beta_start: float = 5.0,
    beta_end: float = 3000.0,
    alpha0: float = 0.6,
    mu: float = 0.9,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        # keep sum invariant
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

    # final evaluation
    final_max = linear_convolution(seq).max()
    if final_max < best_max:
        best_max = final_max
        best_seq = seq.copy()
    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny transfers) – cheap final polish.
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best_seq = cand
    return best_seq


# ----------------------------------------------------------------------
# Main optimiser – respects the given budget (seconds).
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 111, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence (i.e. the max self‑convolution).  The routine follows
    the LP‑mixing scheme described above, then refines with gradient descent,
    simulated annealing and hill climbing.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # tiny safety margin

    # ------------------------------------------------------------------
    # Problem size & initial vector
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 1926                     # fall back to a comfortable size
        init_seq = np.full(n, 1.0)

    target_sum = math.sqrt(2.0 * n)   # Σa = √(2n)

    # project initial vector onto simplex (ensures Σ=target)
    seq = simplex_projection(init_seq, target_sum)

    # current best
    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()
    print(f"[INIT] n={n}, initial max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase A – LP‑guided mixing loop
    # ------------------------------------------------------------------
    lp_iter = 0
    while time.time() < deadline - 30.0:   # reserve ~30 s for later phases
        lp_iter += 1
        cur_max = linear_convolution(seq).max()
        # solve LP with current bound M = cur_max
        g = lp_max_sum_under_conv(seq, cur_max, target_sum)

        sum_g = g.sum()
        # If the LP cannot reach the required L1‑norm, we are at a (near) optimum.
        if sum_g < target_sum * 0.999:
            print(f"[LP] iteration {lp_iter}: LP sum {sum_g:.6f} < target → stop LP phase")
            break

        # Mix the new direction; a moderate step size works well.
        lam = 0.5
        seq_mix = (1.0 - lam) * seq + lam * g
        seq = simplex_projection(seq_mix, target_sum)

        new_max = linear_convolution(seq).max()
        if new_max < best_max - 1e-6:
            best_max = new_max
            best_seq = seq.copy()
            print(f"[LP] iter {lp_iter} new best max={best_max:.6f}")

        # occasional gradient‑descent refinement to escape small stalls
        if lp_iter % 3 == 0:
            gd_deadline = min(deadline, time.time() + 8.0)
            seq_gd, max_gd = gradient_descent(
                seq,
                target_sum,
                gd_deadline,
                max_iters=8000,
                beta_start=3.0,
                beta_end=2500.0,
                alpha0=0.5,
                mu=0.92,
            )
            if max_gd < best_max - 1e-6:
                best_max = max_gd
                best_seq = seq_gd.copy()
                seq = seq_gd.copy()
                print(f"[GD] after LP iter {lp_iter} new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase B – short projected gradient descent (fine‑tune)
    # ------------------------------------------------------------------
    if time.time() < deadline - 10.0:
        gd_deadline = deadline - 5.0
        seq_gd, max_gd = gradient_descent(
            best_seq,
            target_sum,
            gd_deadline,
            max_iters=20000,
            beta_start=5.0,
            beta_end=5000.0,
            alpha0=0.7,
            mu=0.95,
        )
        if max_gd < best_max:
            best_max = max_gd
            best_seq = seq_gd.copy()
            print(f"[GD‑final] best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase C – simulated annealing (mass‑transfer moves)
    # ------------------------------------------------------------------
    if time.time() < deadline - 5.0:
        # Simple SA implementation (identical to the one used previously)
        # Re‑use the hill‑climber's O(n) update logic for speed
        seq_sa = best_seq.copy()
        conv = linear_convolution(seq_sa)
        cur_max = conv.max()
        best_sa_seq = seq_sa.copy()
        best_sa_max = cur_max

        T0 = max(0.1, (cur_max - 1.0) * 0.5)
        T = T0
        decay = 0.9993
        base_eps = target_sum / n * 0.025

        while time.time() < deadline - 1.0:
            if cur_max < best_sa_max:
                best_sa_max = cur_max
                best_sa_seq = seq_sa.copy()

            # pick donor proportional to its mass
            if seq_sa.sum() == 0:
                break
            i = np.random.choice(n, p=seq_sa / target_sum)
            j = np.random.randint(0, n)
            if i == j or seq_sa[i] <= 0:
                continue

            eps = min(base_eps * (T / T0), seq_sa[i] * 0.4)
            delta = np.random.rand() * eps
            if delta <= 0:
                continue

            # O(n) convolution update
            new_conv = conv.copy()
            new_conv[i : i + n] += 2.0 * delta * seq_sa
            new_conv[j : j + n] -= 2.0 * delta * seq_sa
            two_delta2 = 2.0 * delta * delta
            if 2 * i < new_conv.size:
                new_conv[2 * i] += delta * delta
            if 2 * j < new_conv.size:
                new_conv[2 * j] += delta * delta
            if i + j < new_conv.size:
                new_conv[i + j] -= two_delta2
            new_conv[new_conv < 0] = 0.0

            new_max = new_conv.max()
            accept = False
            if new_max < cur_max:
                accept = True
            else:
                prob = math.exp(-(new_max - cur_max) / max(T, 1e-12))
                if random.random() < prob:
                    accept = True

            if accept:
                seq_sa[i] -= delta
                seq_sa[j] += delta
                conv = new_conv
                cur_max = new_max

            T *= decay

        # keep the best SA result
        if best_sa_max < best_max:
            best_max = best_sa_max
            best_seq = best_sa_seq.copy()
            print(f"[SA] best max after annealing={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase D – final cheap hill‑climber
    # ------------------------------------------------------------------
    if time.time() < deadline:
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        hc_max = linear_convolution(seq_hc).max()
        if hc_max < best_max:
            best_max = hc_max
            best_seq = seq_hc.copy()
            print(f"[HC] final best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Final projection (numerical safety) and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = final_max  # because Σa = √(2n)
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()