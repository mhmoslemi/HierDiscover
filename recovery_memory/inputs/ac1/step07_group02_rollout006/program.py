"""
Hybrid optimizer for the step‑height problem.

The search combines three complementary ideas:

1️⃣ **Linear‑programming refinement** – for a current sequence f we solve
   a linear program that maximises the total mass Σg_j under the convex
   constraints (f * g)_k ≤ M (where M = max(f*f)).  Scaling the LP
   solution to the required ℓ¹‑norm and mixing it with f provably lowers
   the peak of the self‑convolution.

2️⃣ **Smooth surrogate gradient descent** – a log‑sum‑exp approximation
   of the max‑convolution with momentum (similar to the previous approach)
   is applied from the LP‑improved point.

3️⃣ **Deterministic & simulated‑annealing hill‑climbers** – final polishing
   that moves tiny amounts of mass between positions, occasionally
   accepting uphill moves.

All candidates are projected onto the simplex
{ x ≥ 0 , Σ x = √(2 n) } after every update.  The routine respects the
budget (default 1000 s) and returns the best sequence found.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy import sparse as sp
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
# Linear convolution via FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution of x with itself using FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def max_convolution(x: np.ndarray) -> float:
    """Maximum entry of the self‑convolution of x."""
    return linear_convolution(x).max()


# ----------------------------------------------------------------------
# Build the convolution matrix A such that (A @ g) == f * g
# ----------------------------------------------------------------------
def convolution_matrix(f: np.ndarray) -> sp.csr_matrix:
    """
    Return the (2n‑1) × n sparse matrix A with rows indexed by k and columns
    by j such that (A @ g)[k] = sum_i f_i g_{k-i}.
    """
    n = f.shape[0]
    # column index repeats each column index n times
    col = np.repeat(np.arange(n, dtype=np.int32), n)
    # row indices: for each column j we have rows j, j+1, ..., j+n‑1
    rows = np.concatenate([np.arange(j, j + n, dtype=np.int32) for j in range(n)])
    data = np.tile(f, n)               # each column carries the whole vector f
    return sp.csr_matrix((data, (rows, col)), shape=(2 * n - 1, n))


# ----------------------------------------------------------------------
# LP‑based refinement of a sequence
# ----------------------------------------------------------------------
def lp_refine(
    f: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 12,
    mix_factor: float = 0.25,
) -> (np.ndarray, float):
    """
    Perform a few iterations of the linear‑programming step described
    in the statement.  Returns the best sequence found and its max‑conv.
    """
    n = f.shape[0]
    best_seq = f.copy()
    best_max = max_convolution(f)

    for it in range(max_iters):
        if time.time() >= deadline - 1.0:
            break

        M = max_convolution(f)

        # Build the constraint matrix for the current f
        A = convolution_matrix(f)

        # Linear program: maximise Σ g_j  (i.e. minimise –Σ g_j)
        c = -np.ones(n, dtype=np.float64)
        bounds = [(0.0, None) for _ in range(n)]
        b_ub = M * np.ones(2 * n - 1, dtype=np.float64)

        res = linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )

        if not res.success:
            # LP failed – abort further LP steps
            print(f"[LP] iteration {it + 1}: solver failed ({res.message})")
            break

        g0 = res.x
        s0 = g0.sum()
        if s0 < 1e-12:
            # No mass can be added under the current bound
            break

        # Scale to the required ℓ¹‑norm
        g = g0 * (target_sum / s0)

        # Convex combination of old f and the new g
        f_new = (1.0 - mix_factor) * f + mix_factor * g
        f_new = simplex_projection(f_new, target_sum)

        cur_max = max_convolution(f_new)

        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = f_new.copy()
            print(f"[LP] iter {it + 1} new best max={best_max:.8f}")

        # prepare for next iteration
        f = f_new

    return best_seq, best_max


# ----------------------------------------------------------------------
# Surrogate gradient utilities (log‑sum‑exp approximation)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """Gradient of the log‑sum‑exp surrogate of max(conv)."""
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


def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 80000,
    beta_start: float = 2.0,
    beta_end: float = 8000.0,
    alpha0: float = 0.6,
    mu: float = 0.99,
):
    """Projected gradient descent on the smooth surrogate."""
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
        direction -= direction.mean()            # keep sum unchanged
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

    return best_seq, best_max


def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 15000,
    alpha0: float = 0.4,
):
    """Exact sub‑gradient descent on the true max‑convolution."""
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

        cur = max_convolution(seq)
        if cur < best_max:
            best_max = cur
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
    return best_seq


# ----------------------------------------------------------------------
# Simulated‑annealing hill‑climber (allows occasional uphill moves)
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
    return best_seq


# ----------------------------------------------------------------------
# Analytic candidate families (quick baselines)
# ----------------------------------------------------------------------
def generate_analytic_candidates(n: int) -> List[np.ndarray]:
    """Produce a list of candidate sequences derived from simple analytic families."""
    candidates = []

    # 1. Uniform
    candidates.append(np.full(n, 1.0))

    # 2. Beta‑shaped
    x = np.arange(n, dtype=float) + 0.5
    for α in np.linspace(0.2, 3.0, 7):
        for β in np.linspace(0.2, 3.0, 7):
            candidates.append((x ** α) * ((n + 0.5 - x) ** β))

    # 3. Symmetric cosine‑power
    for p in np.linspace(0.5, 3.0, 8):
        candidates.append((np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** p)

    # 4. Monotone exponential decay
    for γ in np.linspace(5e-4, 2e-2, 12):
        candidates.append(np.exp(-γ * np.arange(n)))

    # 5. Power‑law decay
    for α in np.linspace(0.2, 3.0, 9):
        candidates.append(1.0 / (np.arange(n) + 1) ** α)

    # 6. Linear decreasing with a cutoff
    for frac in np.linspace(0.3, 0.9, 7):
        cut = int(frac * n)
        lin = np.concatenate([np.linspace(1.0, 0.0, cut), np.zeros(n - cut)])
        candidates.append(lin)

    # 7. Random smooth shapes (Gaussian smoothing)
    sigma_vals = [2, 4, 8]
    for sigma in sigma_vals:
        raw = np.random.rand(n)
        xl = np.arange(-3 * sigma, 3 * sigma + 1)
        kern = np.exp(-0.5 * (xl / sigma) ** 2)
        kern /= kern.sum()
        smooth = np.convolve(raw, kern, mode="same")
        candidates.append(np.maximum(smooth, 0.0))

    # 8. Mixture of exponential and uniform
    for γ in [0.001, 0.005, 0.01]:
        exp_vec = np.exp(-γ * np.arange(n))
        for w in [0.3, 0.5, 0.7]:
            candidates.append(w * exp_vec + (1 - w) * np.ones(n))

    return candidates


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence`` (equivalently the peak of the self‑convolution).
    The routine respects the supplied time budget and returns the best
    sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # ------------------------------------------------------------------
    # Choose a problem size.
    # If a previous solution is available we enlarge it a bit, otherwise
    # we start with n = 3000 (the historic size).
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(int(prev.size * 1.2), prev.size, 2500)
        # interpolate previous best onto a finer grid
        xs_old = np.linspace(0.0, 1.0, prev.size)
        xs_new = np.linspace(0.0, 1.0, n)
        warm_start = np.interp(xs_new, xs_old, prev)
    else:
        n = 3000
        warm_start = None

    target_sum = math.sqrt(2.0 * n)          # ℓ¹‑norm we enforce

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to update the global best
    # ------------------------------------------------------------------
    def try_candidate(cand_raw: np.ndarray, label: str = ""):
        nonlocal best_seq, best_max
        total = cand_raw.sum()
        if total <= 0.0:
            return
        cand = cand_raw * (target_sum / total)   # enforce ℓ¹‑norm
        cur_max = max_convolution(cand)
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 0 – quick analytic baselines
    # ------------------------------------------------------------------
    for cand in generate_analytic_candidates(n):
        try_candidate(cand, "analytic")

    # Warm‑start from the previous run if present
    if warm_start is not None:
        try_candidate(warm_start, "warm_start")

    # ------------------------------------------------------------------
    # Phase 1 – stochastic multi‑start: LP refinement → gradient → sub‑grad → hill‑climb
    # ------------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 40.0:        # reserve time for final polishing
            break

        # ----- pick a start point -------------------------------------------------
        if best_seq is not None and random.random() < 0.45:
            # jitter around current best
            start = best_seq + 0.04 * np.random.randn(n) * target_sum / n
        else:
            # random gamma-like draw
            shape = random.choice([0.1, 0.3, 0.6, 1.0, 2.0])
            start = np.random.gamma(shape, size=n)

        # ----- LP refinement -------------------------------------------------------
        slice_deadline = time.time() + min(30.0, remaining - 10.0)
        seq_lp, max_lp = lp_refine(
            start,
            target_sum,
            slice_deadline,
            max_iters=12,
            mix_factor=0.25,
        )
        try_candidate(seq_lp, "LP")

        # ----- Smooth gradient descent (log‑sum‑exp) -------------------------------
        gd_deadline = time.time() + min(20.0, deadline - time.time() - 5.0)
        seq_gd, max_gd = gradient_descent(
            seq_lp,
            target_sum,
            gd_deadline,
            max_iters=140000,
            beta_start=2.0,
            beta_end=12000.0,
            alpha0=0.6,
            mu=0.99,
        )
        try_candidate(seq_gd, "GD")

        # ----- Exact sub‑gradient refinement ---------------------------------------
        sub_deadline = time.time() + min(12.0, deadline - time.time() - 5.0)
        seq_sub, max_sub = subgradient_refine(
            seq_gd,
            target_sum,
            sub_deadline,
            max_iters=25000,
            alpha0=0.34,
        )
        try_candidate(seq_sub, "SubG")

        # ----- Cheap deterministic hill‑climb --------------------------------------
        hc_dead = time.time() + 5.0
        seq_hc = hill_climb(seq_sub, target_sum, hc_dead)
        try_candidate(seq_hc, "HC‑post")

    # ------------------------------------------------------------------
    # Phase 2 – simulated annealing global polishing
    # ------------------------------------------------------------------
    if best_seq is not None:
        anneal_dead = deadline - 5.0
        if anneal_dead - time.time() > 5.0:
            best_seq = annealing_climb(best_seq, target_sum, anneal_dead)
            best_max = max_convolution(best_seq)
            print(f"[Anneal] post‑anneal best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 3 – final deterministic hill‑climb
    # ------------------------------------------------------------------
    if best_seq is not None:
        final_dead = deadline
        best_seq = hill_climb(best_seq, target_sum, final_dead)
        best_max = max_convolution(best_seq)

    # ------------------------------------------------------------------
    # Final projection onto the simplex (guard against numerical drift)
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = max_convolution(best_seq)
    print(f"Search finished – best max={final_max:.8f}, length={len(best_seq)}")

    # expose name for possible reuse in a subsequent run
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()