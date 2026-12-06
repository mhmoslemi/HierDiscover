"""
Hybrid optimiser for the step‑height problem.

Stages:
  0️⃣ Analytic families → quick initial bounds.
  1️⃣ Linear‑programming update (maximise L1‑norm of g under f∗g≤M),
      followed by convex mixing.
  2️⃣ Projected gradient descent on a log‑sum‑exp surrogate,
      sub‑gradient polishing, simulated‑annealing and deterministic
      hill‑climbing.

All candidates are projected onto the simplex {x ≥ 0, Σx = √(2 n)} after
each update.  The routine respects the supplied time budget (default
1000 s) and returns the best sequence found.
"""

import math
import random
import time
from typing import List

import numpy as np
import scipy.sparse as sp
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
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Linear convolution (full length 2n‑1) via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution of x with itself, using FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def max_convolution(x: np.ndarray) -> float:
    """Maximum entry of the full self‑convolution of x."""
    return float(linear_convolution(x).max())


# ----------------------------------------------------------------------
# Log‑sum‑exp surrogate gradient
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """Gradient of the log‑sum‑exp approximation of max(conv)."""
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
# Projected gradient descent on the surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 120000,
    beta_start: float = 2.0,
    beta_end: float = 20000.0,
    alpha0: float = 0.6,
    mu: float = 0.99,
):
    """Smooth gradient descent with momentum on the log‑sum‑exp surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = max_convolution(seq)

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

        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

    return best_seq, best_max


# ----------------------------------------------------------------------
# Exact sub‑gradient descent on max(conv)
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 15000,
    alpha0: float = 0.35,
):
    """Exact sub‑gradient descent on max(conv)."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = max_convolution(seq)

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()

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

        cur_max = max_convolution(seq)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Deterministic hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Deterministic hill‑climber with a fixed small transfer size."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = max_convolution(best_seq)
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = max_convolution(cand)
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Simulated‑annealing hill‑climber
# ----------------------------------------------------------------------
def annealing_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Annealing‑based hill‑climber that can accept worsening moves."""
    n = seq.shape[0]
    cur_seq = seq.copy()
    cur_max = max_convolution(cur_seq)
    best_seq = cur_seq.copy()
    best_max = cur_max

    start = time.time()
    total = deadline - start
    while time.time() < deadline:
        elapsed = time.time() - start
        T = max(1e-7, 0.02 * (1.0 - elapsed / total))

        i, j = np.random.randint(0, n, size=2)
        if i == j:
            continue
        eps = target_sum / n * (0.003 + 0.017 * random.random())
        if cur_seq[i] < eps:
            continue

        cand = cur_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = simplex_projection(cand, target_sum)

        val = max_convolution(cand)
        delta = val - cur_max
        if delta < 0 or random.random() < math.exp(-delta / T):
            cur_seq = cand
            cur_max = val
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cand.copy()
                print(f"[Anneal] new best max={best_max:.8f}")

    return best_seq


# ----------------------------------------------------------------------
# Analytic families (quick baselines)
# ----------------------------------------------------------------------
def generate_analytic_candidates(n: int) -> List[np.ndarray]:
    """Return a list of candidate arrays produced by a variety of analytic families."""
    candidates = []

    # 1. Uniform
    candidates.append(np.full(n, 1.0))

    # 2. Beta‑shaped (x**α (L‑x)**β), L = n+0.5
    x = np.arange(n, dtype=float) + 0.5
    for α in np.linspace(0.2, 3.0, 7):
        for β in np.linspace(0.2, 3.0, 7):
            cand = (x ** α) * ((n + 0.5 - x) ** β)
            candidates.append(cand)

    # 3. Symmetric cosine‑power
    for p in np.linspace(0.5, 3.0, 8):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** p
        candidates.append(cand)

    # 4. Monotone exponential decay from the left end
    for γ in np.linspace(5e-4, 2e-2, 12):
        cand = np.exp(-γ * np.arange(n))
        candidates.append(cand)

    # 5. Power‑law decay
    for α in np.linspace(0.2, 3.0, 9):
        cand = 1.0 / (np.arange(n) + 1) ** α
        candidates.append(cand)

    # 6. Linear decreasing with a cutoff
    for frac in np.linspace(0.3, 0.9, 7):
        cut = int(frac * n)
        lin = np.concatenate([np.linspace(1.0, 0.0, cut), np.zeros(n - cut)])
        candidates.append(lin)

    # 7. Random smooth shapes (Gaussian kernel smoothing)
    sigma_vals = [2, 4, 8]
    for sigma in sigma_vals:
        raw = np.random.rand(n)
        xl = np.arange(-3 * sigma, 3 * sigma + 1)
        kern = np.exp(-0.5 * (xl / sigma) ** 2)
        kern /= kern.sum()
        smooth = np.convolve(raw, kern, mode="same")
        candidates.append(np.maximum(smooth, 0.0))

    # 8. Mixture of exponential and uniform (convex combination)
    for γ in [0.001, 0.005, 0.01]:
        exp_vec = np.exp(-γ * np.arange(n))
        for w in [0.3, 0.5, 0.7]:
            cand = w * exp_vec + (1 - w) * np.ones(n)
            candidates.append(cand)

    return candidates


# ----------------------------------------------------------------------
# Linear‑programming update: maximise ℓ¹‑norm of g under f∗g ≤ M
# ----------------------------------------------------------------------
def solve_lp_max_l1(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   maximise 1ᵀ g   subject to   f ∗ g ≤ M ,   g ≥ 0.
    Returns the optimal g (as a dense ndarray) or None if the solver fails.
    """
    n = f.shape[0]
    # Build the sparse convolution matrix A (shape (2n‑1, n)).
    # Column i contains f[i] on the diagonal offset i (length n).
    diags = [np.full(n, f_i, dtype=np.float64) for f_i in f]
    offsets = np.arange(n, dtype=int)
    A = sp.diags(diags, offsets, shape=(2 * n - 1, n), format="csr")

    c = -np.ones(n, dtype=np.float64)          # maximise sum(g) → minimise –sum(g)
    bounds = [(0, None)] * n
    b = np.full(2 * n - 1, M, dtype=np.float64)

    # HiGHS (default) works well for this size.
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs", options={"presolve": True})
    if res.success:
        return res.x
    else:
        return None


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises ``evaluate_sequence``.
    The routine runs for at most ``budget_s`` seconds and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin for Python overhead

    # --------------------------------------------------------------
    # Choose problem size (slightly larger than historic 2500)
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(int(prev.size * 1.2), prev.size, 2500)
        # Interpolate previous best onto the new grid as a warm start.
        xs_old = np.linspace(0.0, 1.0, prev.size)
        xs_new = np.linspace(0.0, 1.0, n)
        warm_start = np.interp(xs_new, xs_old, prev)
    else:
        n = 3000
        warm_start = None

    target_sum = math.sqrt(2.0 * n)

    best_seq: np.ndarray | None = None
    best_max = np.inf

    # --------------------------------------------------------------
    # Helper to evaluate a raw candidate (renormalise, compute max conv)
    # --------------------------------------------------------------
    def try_candidate(cand_raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_sum / total)   # enforce ℓ¹‑norm
        cur_max = max_convolution(cand)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 0 – analytic families (quick baselines)
    # --------------------------------------------------------------
    for cand in generate_analytic_candidates(n):
        try_candidate(cand, "analytic")

    if warm_start is not None:
        try_candidate(warm_start, "warm_start")

    # --------------------------------------------------------------
    # Phase 1 – LP‑based global improvement
    # --------------------------------------------------------------
    # Allocate roughly 20 % of the total budget (but at least 80 s) for LP steps.
    lp_budget = max(80.0, 0.20 * budget_s)
    lp_deadline = start_time + lp_budget
    lp_iter = 0
    max_lp_iters = 6
    mix_factor = 0.20           # convex mixing weight t

    while best_seq is not None and time.time() < lp_deadline and lp_iter < max_lp_iters:
        lp_iter += 1
        M = best_max
        g_raw = solve_lp_max_l1(best_seq, M)
        if g_raw is None:
            print("[LP] solver failed – exiting LP phase")
            break
        sum_g = g_raw.sum()
        if sum_g <= 0:
            print("[LP] got zero‑mass solution – exiting LP phase")
            break
        # Normalise g to the required ℓ¹‑norm.
        g = g_raw * (target_sum / sum_g)

        cand = (1 - mix_factor) * best_seq + mix_factor * g
        cand = simplex_projection(cand, target_sum)

        cur_max = max_convolution(cand)
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[LP] iteration {lp_iter}, new best max={best_max:.8f}")

        # If improvement stalls, reduce mixing weight to be more conservative.
        if lp_iter >= 2 and best_max >= max_lp_iters:
            mix_factor *= 0.9

    # --------------------------------------------------------------
    # Phase 2 – gradient‑descent refinement (multi‑start)
    # --------------------------------------------------------------
    gd_deadline = deadline - 30.0   # keep ~30 s for final polishing
    while time.time() < gd_deadline:
        remaining = gd_deadline - time.time()
        if remaining < 5.0:
            break

        # Random start: either jitter around current best or a fresh gamma draw.
        if best_seq is not None and random.random() < 0.5:
            start = best_seq + 0.03 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.1, 0.3, 0.6, 1.0, 2.0])
            start = np.random.gamma(shape, size=n)

        slice_deadline = time.time() + min(20.0, remaining - 5.0)

        seq_gd, max_gd = gradient_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=120000,
            beta_start=2.0,
            beta_end=20000.0,
            alpha0=0.6,
            mu=0.99,
        )
        if max_gd < best_max:
            best_max = max_gd
            best_seq = seq_gd.copy()
            print(f"[GD] new best max={best_max:.8f}")

        # Short sub‑gradient refinement
        sub_deadline = time.time() + min(8.0, gd_deadline - time.time())
        seq_sub, max_sub = subgradient_refine(
            seq_gd,
            target_sum,
            sub_deadline,
            max_iters=15000,
            alpha0=0.35,
        )
        if max_sub < best_max:
            best_max = max_sub
            best_seq = seq_sub.copy()
            print(f"[SubG] new best max={best_max:.8f}")

        # Tiny deterministic hill‑climb for polishing
        hc_dead = time.time() + 4.0
        seq_hc = hill_climb(seq_sub, target_sum, hc_dead)
        cur = max_convolution(seq_hc)
        if cur < best_max:
            best_max = cur
            best_seq = seq_hc.copy()
            print(f"[HC‑postGD] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 3 – simulated‑annealing global polishing
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 10.0:
        anneal_dead = deadline - 5.0
        best_seq = annealing_climb(best_seq, target_sum, anneal_dead)
        best_max = max_convolution(best_seq)
        print(f"[Anneal] post‑anneal best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 4 – final deterministic hill‑climber
    # --------------------------------------------------------------
    if best_seq is not None:
        final_dead = deadline
        best_seq = hill_climb(best_seq, target_sum, final_dead)
        best_max = max_convolution(best_seq)

    # --------------------------------------------------------------
    # Final projection, reporting and return
    # --------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = max_convolution(best_seq)
    print(f"Search finished – best max={final_max:.8f}, length={len(best_seq)}")

    # expose under the conventional name for reuse in subsequent runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()