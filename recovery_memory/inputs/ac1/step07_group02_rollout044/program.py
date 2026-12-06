"""
Hybrid optimizer for the step‑height minimisation problem.

The algorithm proceeds in several stages:
  0️⃣ Analytic families – quick cheap baselines.
  1️⃣ (Optional) Linear‑programming “extreme‑point” boost for a medium‑size
      sequence (≈3000).  This implements the classic LP step of the
      state‑of‑the‑art iterative scheme.
  2️⃣ Upscaling to a larger grid (≈4000–5000) via interpolation.
  3️⃣ Adam‑based projected gradient descent on a log‑sum‑exp surrogate of
      the max‑convolution, with a slowly growing β so that the surrogate
      approaches the exact max.
  4️⃣ Exact sub‑gradient polishing.
  5️⃣ Simulated‑annealing + deterministic hill‑climbing for final polishing.

All updates keep the sequence on the simplex Σa_i = √(2 n) and enforce
non‑negativity.  The routine respects the given time budget and returns the
best sequence found (exposed as the global name ``height_sequence_1``).
"""

import math
import random
import time
from typing import List

import numpy as np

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
# Linear convolution via FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution of x with itself (FFT implementation)."""
    n = x.shape[0]
    m = 2 * n                     # zero‑pad to avoid circular effects
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient for a log‑sum‑exp approximation of max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """Gradient of the log‑sum‑exp surrogate of max(conv)."""
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    # avoid overflow – subtract max before exponentiation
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
# Projected (Adam) gradient descent on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def adam_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 150000,
    beta_start: float = 2.0,
    beta_end: float = 15000.0,
    lr0: float = 0.6,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
):
    """Adam optimiser on the smooth surrogate of max‑convolution."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    m = np.zeros_like(seq)
    v = np.zeros_like(seq)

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

        # linear schedule for beta – slowly tighten the surrogate
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = surrogate_gradient(seq, beta, conv)

        # Adam update (descent)
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = lr0 / (np.sqrt(v_hat) + eps)
        seq_new = seq - step
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

    return best_seq, best_max


# ----------------------------------------------------------------------
# Exact sub‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20000,
    alpha0: float = 0.35,
):
    """Exact sub‑gradient descent on max(conv)."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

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

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple deterministic hill‑climber (tiny mass‑transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Deterministic hill‑climber with a fixed small transfer size."""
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
# Simulated‑annealing hill‑climber (allows occasional uphill moves)
# ----------------------------------------------------------------------
def annealing_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Annealing‑based hill‑climber that can accept worsening moves."""
    n = seq.shape[0]
    cur_seq = seq.copy()
    cur_max = linear_convolution(cur_seq).max()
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

        val = linear_convolution(cand).max()
        delta = val - cur_max
        if delta < 0 or random.random() < math.exp(-delta / T):
            cur_seq = cand
            cur_max = val
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cand.copy()
    return best_seq


# ----------------------------------------------------------------------
# Analytic families – cheap generators of promising shapes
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
# Linear‑programming step (the classic “LP‑extreme‑point” boost)
# ----------------------------------------------------------------------
def _solve_lp_for_g(f_vec: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   maximise  Σ b_j   subject to   b ≥ 0  and  f * b ≤ M .
    Returns the raw optimal b (not yet rescaled) or None on failure.
    """
    # try to import scipy only when needed
    try:
        from scipy.optimize import linprog
    except Exception:
        return None

    n = f_vec.shape[0]
    # Build the (2n‑1)×n Toeplitz matrix representing convolution f*b
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j : j + n, j] = f_vec
    c = -np.ones(n)                     # maximise Σb ⇒ minimise -Σb
    bounds = [(0.0, None) for _ in range(n)]
    res = linprog(c, A_ub=A, b_ub=np.full(rows, M), bounds=bounds, method="highs")
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimizes `evaluate_sequence`.
    The routine respects the supplied budget and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # ------------------------------------------------------------------
    # Phase 0 – determine a modest size for the LP boost (≈3000) and a
    #            larger size for the final polishing (≈4500‑5000).
    # ------------------------------------------------------------------
    n_lp = 3000
    n_big = 4600

    # Warm‑start from a previously stored solution if available
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        # interpolate to the LP size
        xs_old = np.linspace(0.0, 1.0, prev.size)
        xs_lp = np.linspace(0.0, 1.0, n_lp)
        warm_lp = np.interp(xs_lp, xs_old, prev)
        # also prepare an upscaled version for the big stage
        xs_big = np.linspace(0.0, 1.0, n_big)
        warm_big = np.interp(xs_big, xs_old, prev)
    else:
        warm_lp = None
        warm_big = None

    target_lp = math.sqrt(2.0 * n_lp)
    target_big = math.sqrt(2.0 * n_big)

    # ------------------------------------------------------------------
    # Helper to keep the current best sequence (on the appropriate grid)
    # ------------------------------------------------------------------
    best_seq_lp = None
    best_max_lp = np.inf

    def try_candidate_lp(cand_raw: np.ndarray, label: str = ""):
        nonlocal best_seq_lp, best_max_lp
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_lp / total)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max_lp:
            best_max_lp = cur_max
            best_seq_lp = cand.copy()
            print(f"[{label}] LP‑grid new best max={best_max_lp:.8f}")

    # ------------------------------------------------------------------
    # Phase 1 – analytic families on the LP grid
    # ------------------------------------------------------------------
    for cand in generate_analytic_candidates(n_lp):
        try_candidate_lp(cand, "analytic")
        if time.time() >= deadline:
            break

    if warm_lp is not None:
        try_candidate_lp(warm_lp, "warm_start_lp")
    if best_seq_lp is None:
        # fallback: uniform distribution
        best_seq_lp = np.full(n_lp, target_lp / n_lp)
        best_max_lp = linear_convolution(best_seq_lp).max()

    # ------------------------------------------------------------------
    # Phase 2 – LP‑based extreme‑point boost (run a handful of iterations)
    # ------------------------------------------------------------------
    max_lp_iters = 8
    for it in range(max_lp_iters):
        if time.time() >= deadline - 30.0:
            break
        # current max of self‑convolution
        M_cur = linear_convolution(best_seq_lp).max()
        g_raw = _solve_lp_for_g(best_seq_lp, M_cur)
        if g_raw is None:
            print("[LP] solver failed – aborting LP stage")
            break
        sum_g = g_raw.sum()
        if sum_g == 0:
            break
        # rescale to the required ℓ¹‑norm
        g = g_raw * (target_lp / sum_g)
        # convex combination (t controls step size)
        t = 0.2
        new_seq = (1.0 - t) * best_seq_lp + t * g
        new_seq = simplex_projection(new_seq, target_lp)
        cur_max = linear_convolution(new_seq).max()
        if cur_max < best_max_lp:
            best_max_lp = cur_max
            best_seq_lp = new_seq.copy()
            print(f"[LP‑blend {it+1}] new best max={best_max_lp:.8f}")

    # ------------------------------------------------------------------
    # Phase 3 – upscale to a larger grid for finer polishing
    # ------------------------------------------------------------------
    xs_lp = np.linspace(0.0, 1.0, n_lp)
    xs_big = np.linspace(0.0, 1.0, n_big)
    upscale = np.interp(xs_big, xs_lp, best_seq_lp)
    best_seq_big = upscale * (target_big / upscale.sum())
    best_seq_big = simplex_projection(best_seq_big, target_big)
    best_max_big = linear_convolution(best_seq_big).max()

    def try_candidate_big(cand_raw: np.ndarray, label: str = ""):
        nonlocal best_seq_big, best_max_big
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_big / total)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max_big:
            best_max_big = cur_max
            best_seq_big = cand.copy()
            print(f"[{label}] big‑grid new best max={best_max_big:.8f}")

    # incorporate warm‑start from global if present
    if warm_big is not None:
        try_candidate_big(warm_big, "warm_start_big")

    # ------------------------------------------------------------------
    # Phase 4 – Adam‑based surrogate gradient descent on the big grid
    # ------------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 30.0:  # reserve time for final polishing
            break

        # choose a start point
        if best_seq_big is not None and random.random() < 0.5:
            start = best_seq_big + 0.02 * np.random.randn(n_big) * target_big / n_big
        else:
            shape = random.choice([0.1, 0.3, 0.6, 1.0, 2.0, 4.0])
            start = np.random.gamma(shape, size=n_big)

        # allocate a slice of the remaining budget
        slice_deadline = time.time() + min(40.0, remaining - 10.0)

        seq_adam, max_adam = adam_descent(
            start,
            target_big,
            slice_deadline,
            max_iters=200000,
            beta_start=2.0,
            beta_end=20000.0,
            lr0=0.7,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
        )
        if max_adam < best_max_big:
            best_max_big = max_adam
            best_seq_big = seq_adam.copy()
            print(f"[Adam] new best max={best_max_big:.8f}")

        # ------------------------------------------------------------------
        # Sub‑gradient polishing (exact max)
        # ------------------------------------------------------------------
        seq_sub, max_sub = subgradient_refine(
            seq_adam,
            target_big,
            slice_deadline,
            max_iters=25000,
            alpha0=0.35,
        )
        if max_sub < best_max_big:
            best_max_big = max_sub
            best_seq_big = seq_sub.copy()
            print(f"[SubG] after Adam new best max={best_max_big:.8f}")

        # ------------------------------------------------------------------
        # Tiny deterministic hill‑climb (fast polishing)
        # ------------------------------------------------------------------
        hc_dead = time.time() + 5.0
        seq_hc = hill_climb(seq_sub, target_big, hc_dead)
        cur = linear_convolution(seq_hc).max()
        if cur < best_max_big:
            best_max_big = cur
            best_seq_big = seq_hc.copy()
            print(f"[HC‑post] new best max={best_max_big:.8f}")

    # ------------------------------------------------------------------
    # Phase 5 – final simulated‑annealing + deterministic hill‑climb
    # ------------------------------------------------------------------
    if best_seq_big is not None:
        anneal_dead = deadline - 5.0
        if anneal_dead - time.time() > 5.0:
            best_seq_big = annealing_climb(best_seq_big, target_big, anneal_dead)
            best_max_big = linear_convolution(best_seq_big).max()
            print(f"[Anneal‑final] best max={best_max_big:.8f}")

    final_dead = deadline
    best_seq_big = hill_climb(best_seq_big, target_big, final_dead)
    best_max_big = linear_convolution(best_seq_big).max()

    # ------------------------------------------------------------------
    # Final projection onto the simplex and return
    # ------------------------------------------------------------------
    best_seq_big = simplex_projection(best_seq_big, target_big)
    final_max = linear_convolution(best_seq_big).max()
    print(f"Search finished – best max={final_max:.8f}, length={len(best_seq_big)}")

    # expose under the standard name for possible reuse in future calls
    globals()["height_sequence_1"] = best_seq_big.tolist()
    return best_seq_big.tolist()