"""
Search for a non‑negative step‑function that minimises the
evaluate_sequence score (the maximum of the self‑convolution).  The
algorithm consists of three stages:

1️⃣  Generate a diverse set of analytic and random initial sequences
    (uniform, V‑shapes, piecewise‑constant, symmetric Gamma draws,
    the previous global best if available).

2️⃣  For each promising start run a linear‑programming based “LP‑mix”
    improvement:
        – compute M = max(f∗f)
        – maximise Σ g_j subject to (f∗g)_k ≤ M (linear constraints)
        – scale g to the required ℓ¹‑norm and replace f ← (1‑t)f + t·g
      with a decreasing step‑size t.  The LP is solved with SciPy’s
      high‑performance “highs” interior‑point method.

3️⃣  Refine the best sequence with a projected gradient descent on a
    smooth log‑sum‑exp surrogate of the max‑convolution, followed by
    a cheap hill‑climber that transfers tiny mass between two positions.

All updates respect the simplex {x ≥ 0, Σx = √(2·n)} and the routine
stops before the supplied time budget (default 1000 s).  The final
sequence is returned as a plain Python list.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
# Simplex projection (Euclidean projection onto {x ≥ 0, sum(x)=s})
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # descending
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
# Fast linear convolution (full length 2n‑1) using FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution x*x using real FFT."""
    n = x.shape[0]
    m = 2 * n                     # zero‑padding length (power of two not required)
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def max_convolution(seq: np.ndarray) -> float:
    """Maximum entry of the self‑convolution of seq."""
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Surrogate (log‑sum‑exp) gradient of max‑convolution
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
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected momentum gradient descent on the smooth surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20000,
    beta_start: float = 5.0,
    beta_end: float = 1000.0,
    alpha0: float = 0.6,
    mu: float = 0.9,
):
    """Projected (momentum) gradient descent on the log‑sum‑exp surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_score = max_convolution(seq)

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_score - 1e-12:
            best_score = cur_max
            best_seq = seq.copy()
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        # descent direction (zero‑mean to keep sum unchanged)
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

        # occasional jitter to escape plateaus
        if it % 500 == 0:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_score


# ----------------------------------------------------------------------
# Simple hill climber: move a tiny amount of mass between two positions
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill climber staying on the simplex."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_score = max_convolution(best_seq)
    eps = 0.005 * target_sum / n          # start with a slightly larger step

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = simplex_projection(cand, target_sum)
        cur = max_convolution(cand)
        if cur < best_score:
            best_score = cur
            best_seq = cand
            print(f"[HC] new best = {best_score:.6f}")
            # after a successful move, reset eps to be a bit larger again
            eps = min(eps * 1.2, 0.02 * target_sum / n)
        else:
            # slowly decay the step size when no improvement
            eps = max(eps * 0.99, 0.001 * target_sum / n)

    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming sub‑routine (maximise Σ g_j subject to f∗g ≤ M)
# ----------------------------------------------------------------------
def solve_lp(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   maximise Σ g_j
            subject to (f∗g)_k ≤ M  (for all k)
               g_j ≥ 0 .
    Returns the optimal g (as a dense vector) or None on failure.
    """
    n = f.shape[0]

    # Build the (2n‑1)×n constraint matrix A where A_{k,j}=f_{k‑j} if 0≤k‑j<n else 0
    # Vectorised construction using broadcasting.
    i = np.arange(n, dtype=np.int32).reshape(-1, 1)   # (n,1)
    j = np.arange(n, dtype=np.int32).reshape(1, -1)  # (1,n)
    rows = (i + j).ravel()                           # length n*n
    cols = np.tile(np.arange(n, dtype=np.int32), n)   # length n*n
    data = np.repeat(f, n)                           # each f_i appears n times
    A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))

    # Linear program data
    c = -np.ones(n, dtype=np.float64)                # maximise Σ g_j  → minimise -Σ g_j
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)
    bounds = [(0, None)] * n

    # Solve with the high‑performance HiGHS interior‑point method
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
# LP‑based improvement of a single seed sequence
# ----------------------------------------------------------------------
def lp_improve(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 30,
    step_start: float = 0.3,
):
    """
    Perform a few LP‑mix iterations starting from `seq`.
    Returns the best sequence found and its max‑convolution value.
    """
    n = seq.shape[0]
    best_seq = seq.copy()
    best_score = max_convolution(best_seq)

    step = step_start
    for it in range(max_iters):
        if time.time() > deadline:
            break
        M = max_convolution(seq)
        g0 = solve_lp(seq, M)
        if g0 is None:
            break
        sum_g0 = g0.sum()
        if sum_g0 <= 0:
            break
        # Scale to the required ℓ¹‑norm and mix
        g = g0 * (target_sum / sum_g0)
        t = step                     # convex combination weight
        seq = simplex_projection((1.0 - t) * seq + t * g, target_sum)

        cur = max_convolution(seq)
        if cur < best_score:
            best_score = cur
            best_seq = seq.copy()
            print(f"[LP] iter {it} new best = {best_score:.6f}")

        # slowly shrink the mixing weight
        step = max(step * 0.85, 0.02)

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point expected by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑function that minimises evaluate_sequence.
    The routine respects the supplied budget (default 1000 s) and returns the
    best sequence discovered.
    """
    import numpy as np
    import random
    import time
    import math

    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # keep a small safety margin for the final return
    deadline = start_time + budget_s - 0.4

    # ------------------------------------------------------------------
    # Determine problem size (use previous best if available)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2000
        init_global = None

    target_sum = math.sqrt(2.0 * n)               # required ℓ¹‑norm

    # ------------------------------------------------------------------
    # Stage 0 – generate diverse seeds
    # ------------------------------------------------------------------
    seeds = []

    # 0. Uniform baseline
    uniform = np.full(n, target_sum / n)
    seeds.append((uniform, "uniform"))

    # 1. Symmetric V‑shaped families a_i = 1 / (1+β·dist_i)^p
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    for p in (1, 2):
        for beta in np.logspace(-3, 1.0, 20):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            seeds.append((cand, f"Vshape p={p} β={beta:.4g}"))

    # 2. Piecewise‑constant outer/inner blocks
    outer_fracs = [0.02, 0.05, 0.08, 0.12]
    outer_masses = [0.6, 0.8]
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz <= 0:
            continue
        for mass in outer_masses:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            seeds.append((cand, f"piecewise outer={outer_sz} mass={mass:.2f}"))

    # 3. Symmetric Gamma draws
    for alpha in [0.2, 0.5, 1.0, 2.0]:
        raw = np.random.gamma(alpha, size=n)
        sym = (raw + raw[::-1]) * 0.5
        seeds.append((sym, f"gamma α={alpha}"))

    # 4. Pure random starts
    for i in range(6):
        cand = np.random.rand(n)
        seeds.append((cand, f"rand{i}"))

    # 5. Previous global best (if any)
    if init_global is not None:
        seeds.append((init_global, "prev_best"))

    # ------------------------------------------------------------------
    # Evaluate all seeds and keep the best one
    # ------------------------------------------------------------------
    best_seq = None
    best_score = np.inf

    def normalise_and_score(raw, label):
        nonlocal best_seq, best_score
        total = raw.sum()
        if total <= 0:
            return
        cand = raw * (target_sum / total)
        score = max_convolution(cand)
        if score < best_score:
            best_score = score
            best_seq = cand.copy()
            print(f"[Init] {label} → score {score:.6f}")

    for raw, lab in seeds:
        normalise_and_score(raw, lab)

    # ------------------------------------------------------------------
    # Stage 1 – LP‑based improvement on a few promising starts
    # ------------------------------------------------------------------
    # Pick the top‑3 seeds (by raw score) for LP refinement
    seed_scores = []
    for raw, lab in seeds:
        total = raw.sum()
        if total == 0:
            continue
        cand = raw * (target_sum / total)
        seed_scores.append((max_convolution(cand), cand, lab))
    seed_scores.sort(key=lambda x: x[0])
    lp_starts = [cand for _, cand, _ in seed_scores[:3]]

    for idx, start in enumerate(lp_starts):
        if time.time() > deadline - 30:
            break
        improved_seq, improved_score = lp_improve(
            start,
            target_sum,
            deadline,
            max_iters=25,
            step_start=0.3,
        )
        if improved_score < best_score:
            best_score = improved_score
            best_seq = improved_seq.copy()
            print(f"[LP] start {idx} new global best = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Stage 2 – fine tune with projected gradient descent
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 20:
        gd_seq, gd_score = gradient_descent(
            best_seq,
            target_sum,
            deadline,
            max_iters=18000,
            beta_start=5.0,
            beta_end=1500.0,
            alpha0=0.7,
            mu=0.9,
        )
        if gd_score < best_score:
            best_score = gd_score
            best_seq = gd_seq.copy()
            print(f"[GD] improved global best = {best_score:.6f}")

        # also try the monotone decreasing rearrangement
        sorted_desc = np.sort(gd_seq)[::-1]
        s_desc = max_convolution(sorted_desc)
        if s_desc < best_score:
            best_score = s_desc
            best_seq = sorted_desc.copy()
            print(f"[GD‑sorted] improved global best = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Stage 3 – final cheap hill‑climbing refinement
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline:
        final_seq = hill_climb(best_seq, target_sum, deadline)
        final_score = max_convolution(final_seq)
        if final_score < best_score:
            best_score = final_score
            best_seq = final_seq
            print(f"[HC] final improvement → {best_score:.6f}")

    # ------------------------------------------------------------------
    # Return the best sequence (plain list)
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    # final projection to remove any numerical drift
    best_seq = simplex_projection(best_seq, target_sum)

    print(f"Search finished – best score = {best_score:.6f} – length = {len(best_seq)}")
    return best_seq.tolist()