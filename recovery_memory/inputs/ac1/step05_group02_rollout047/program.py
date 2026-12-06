"""
Hybrid optimizer for the max‑convolution problem.

The routine works in four stages:

1. **Initialization** – start from the best known sequence (if any) or a
   smooth analytic shape, interpolate it to a slightly larger support
   (n≈1.2·previous length) and project onto the simplex Σa = √(2 n).

2. **Alternating LP / mixing** – for the current f compute M = max(f*f).
   Solve the linear program
        max Σ b_j   s.t.   f * b ≤ M , b ≥ 0 .
   The LP is built with a sparse Toeplitz matrix (O(n²) non‑zeros) and
   solved with SciPy’s HiGHS interior‑point solver.  The optimal b is
   rescaled to the required sum and mixed into f (f ← (1‑t) f + t b).
   A few iterations (≤15) dramatically reduce the supremum.

3. **Smooth surrogate gradient descent** – minimise the log‑sum‑exp
   approximation of the max‑convolution using projected momentum GD,
   then a short sub‑gradient refinement.  All iterates stay on the
   simplex.

4. **Targeted simulated annealing + hill‑climbing** – final polishing
   moves tiny mass from indices that contribute most to the current
   maximal convolution entry; a cheap hill‑climber finishes the search.

All phases respect the global time budget (default 1000 s).  The function
returns the best sequence found; after the final projection the
evaluation score equals the maximal auto‑convolution value.
"""

import math
import random
import time
from typing import List

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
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
# Fast full linear convolution via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient for the log‑sum‑exp approximation of max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) )."""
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
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected momentum gradient descent on the smooth surrogate.
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20000,
    beta_start: float = 5.0,
    beta_end: float = 1000.0,
    alpha0: float = 0.5,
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

        # schedule β
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        # project gradient onto tangent of the simplex
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter to escape shallow plateaus
        if it % 500 == 0:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient descent on the exact max‑convolution (non‑smooth).
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 5000,
    alpha0: float = 0.3,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()

        # uniform weighting over all maximal indices (sub‑gradient)
        mask = (conv >= max_c - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = seq[::-1]
        tmp = np.convolve(rev, w, mode="full")
        grad = 2.0 * tmp[n - 1 : n - 1 + n]

        direction = -grad
        direction -= direction.mean()
        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * direction
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Targeted simulated‑annealing with exact O(n) convolution updates.
# ----------------------------------------------------------------------
def targeted_simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer SA that preferentially removes mass from indices that
    contribute most to the current maximal convolution entry."""
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    # initialise temperature (a fraction of the excess above 1)
    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9997
    base_eps = target_sum / n * 0.03  # typical transfer size

    while time.time() < deadline:
        # record best
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[TSA] new best max={best_max:.6f}")

        # locate one of the maximal indices
        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # donor selection weighted by contribution to the maximal entry
        start_i = max(0, k - (n - 1))
        end_i = min(n - 1, k)
        idx_range = np.arange(start_i, end_i + 1, dtype=int)
        contrib = seq[idx_range] * seq[k - idx_range]
        total_c = contrib.sum()
        if total_c > 0:
            probs = contrib / total_c
            i = int(np.random.choice(idx_range, p=probs))
        else:
            i = int(random.randrange(n))

        # receiver uniformly (different from i)
        j = int(random.randrange(n - 1))
        if j >= i:
            j += 1

        if seq[i] <= 0:
            continue

        # transfer amount Δ
        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0:
            continue

        # ---------- exact convolution update (O(n)) ----------
        new_conv = conv.copy()

        # cross‑term 2·Δ·a (added at offset i, subtracted at offset j)
        new_conv[i : i + n] += 2.0 * delta * seq
        new_conv[j : j + n] -= 2.0 * delta * seq

        # quadratic term Δ²
        two_delta2 = 2.0 * delta * delta
        if 2 * i < new_conv.size:
            new_conv[2 * i] += delta * delta
        if 2 * j < new_conv.size:
            new_conv[2 * j] += delta * delta
        if i + j < new_conv.size:
            new_conv[i + j] -= two_delta2

        new_conv[new_conv < 0] = 0.0
        new_max = new_conv.max()

        # Metropolis acceptance
        accept = False
        if new_max < cur_max:
            accept = True
        else:
            prob = math.exp(-(new_max - cur_max) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            seq[i] -= delta
            seq[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny mass transfers)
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
            print(f"[HC] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Linear‑program sub‑routine: maximise Σb  s.t.  f * b ≤ M  ,  b ≥ 0
# ----------------------------------------------------------------------
def solve_lp_max_sum(f: np.ndarray, M: float):
    """Return the optimal vector b (length n) for the LP described above.
    If the LP is unbounded or fails, None is returned."""
    n = f.shape[0]
    # Ensure positivity to avoid unbounded columns
    f_pos = np.maximum(f, 1e-12)

    rows = 2 * n - 1

    # Build a sparse Toeplitz matrix: each diagonal d (0..n-1) contains f[d]
    data = [np.full(n, val, dtype=np.float64) for val in f_pos]
    offsets = np.arange(n, dtype=int)
    A = sp.diags(data, offsets, shape=(rows, n), format="csc")

    c = -np.ones(n)                         # minimise –Σb  ⇔ maximise Σb
    b_ub = np.full(rows, M, dtype=np.float64)
    bounds = [(0, None) for _ in range(n)]

    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence().  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # small safety margin

    # --------------------------------------------------------------
    # Choose problem size (slightly larger than any previous construction)
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n0 = prev.size
    else:
        n0 = 2500
    n = max(2500, int(1.2 * n0))          # 20 % larger support gives more freedom
    target_sum = math.sqrt(2.0 * n)       # required L¹‑norm

    # --------------------------------------------------------------
    # Initialise f
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0, 1, prev.size)
            xs_new = np.linspace(0, 1, n)
            f0 = np.interp(xs_new, xs_old, prev)
        else:
            f0 = prev.copy()
    else:
        # a smooth cosine‑power shape – works well as a generic start
        f0 = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** 2
    f = simplex_projection(f0, target_sum)

    best_f = f.copy()
    best_max = linear_convolution(best_f).max()
    print(f"[Init] n={n}, target_sum={target_sum:.4f}, init max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 1 – alternating LP + convex mixing
    # --------------------------------------------------------------
    lp_iter = 0
    while time.time() < deadline - 30.0 and lp_iter < 15:
        conv = linear_convolution(f)
        M = conv.max()

        g = solve_lp_max_sum(f, M)
        if g is None:
            print("[LP] solver failed – exiting LP loop")
            break
        sum_g = g.sum()
        if sum_g <= 0:
            print("[LP] trivial solution – exiting LP loop")
            break

        # Rescale to the required L¹‑norm and enforce symmetry
        g = g * (target_sum / sum_g)
        g = (g + g[::-1]) * 0.5
        g = simplex_projection(g, target_sum)

        # convex combination (t can be tuned; 0.2 works well)
        t = 0.2
        f = (1.0 - t) * f + t * g
        f = simplex_projection(f, target_sum)   # numerical safety
        f = (f + f[::-1]) * 0.5                 # keep symmetry

        cur_max = linear_convolution(f).max()
        if cur_max < best_max:
            best_max = cur_max
            best_f = f.copy()
            print(f"[LP] iter {lp_iter} new best max={best_max:.8f}")

        lp_iter += 1

    # --------------------------------------------------------------
    # Phase 2 – smooth surrogate gradient descent + sub‑gradient refine
    # --------------------------------------------------------------
    if time.time() < deadline - 15.0:
        seq_gd, max_gd = gradient_descent(
            best_f,
            target_sum,
            deadline,
            max_iters=80000,
            beta_start=2.0,
            beta_end=8000.0,
            alpha0=0.3,
            mu=0.95,
        )
        if max_gd < best_max:
            best_max = max_gd
            best_f = seq_gd.copy()
            print(f"[GD] new best max={best_max:.8f}")

        seq_sub, max_sub = subgradient_refine(
            best_f,
            target_sum,
            deadline,
            max_iters=12000,
            alpha0=0.25,
        )
        if max_sub < best_max:
            best_max = max_sub
            best_f = seq_sub.copy()
            print(f"[SubG] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 3 – targeted simulated annealing
    # --------------------------------------------------------------
    if time.time() < deadline - 5.0:
        seq_sa = targeted_simulated_annealing(best_f, target_sum, deadline)
        cur = linear_convolution(seq_sa).max()
        if cur < best_max:
            best_max = cur
            best_f = seq_sa.copy()
            print(f"[TSA] final best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 4 – cheap hill‑climber polishing
    # --------------------------------------------------------------
    if time.time() < deadline:
        best_f = hill_climb(best_f, target_sum, deadline)

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    best_f = simplex_projection(best_f, target_sum)
    final_max = linear_convolution(best_f).max()
    print(
        f"Search finished – best max={final_max:.8f}, length={len(best_f)}"
    )
    return best_f.tolist()