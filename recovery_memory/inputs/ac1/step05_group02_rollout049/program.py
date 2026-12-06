"""
Hybrid optimizer for the max‑convolution minimisation problem.

The search proceeds in several stages:

0️⃣  Analytic families (uniform, power‑law, exponential, logistic,
    random draws) are evaluated on a fixed length *n* (taken from the
    previous best or set to 2500). The best candidate is kept.

1️⃣  Exponentiated‑gradient descent on the simplex (multiplicative
    updates with a decreasing step size) is run from several restarts
    (the current best and a few random starts).

2️⃣  A smooth surrogate (log‑sum‑exp) gradient descent with momentum,
    followed by an exact sub‑gradient refinement, is applied to the
    current best solution.

3️⃣  Linear‑programming mixing (the “alternating LP” idea from the
    statement) is performed a few times: for the current vector *f*
    we solve
        max  Σ g_j  s.t.  f∗g ≤ M,  g ≥ 0
    where *M* is the present maximal convolution value.
    The solution *g* is renormalised to the required ℓ¹‑norm and mixed
    with *f* (convex combination with a small mixing factor).

4️⃣  A targeted simulated‑annealing phase moves tiny masses away from
    indices that contribute most to the current peak, in order to
    polish the solution.

5️⃣  A cheap hill‑climber makes final tiny adjustments.

All phases respect the global time budget (default 1000 s) and the
vector is always projected onto the simplex {x≥0, Σx = √(2 n)}.
The routine returns the best sequence found (as a plain Python list).
"""

import math
import random
import time
from typing import List

import numpy as np

# ----------------------------------------------------------------------
# Optional import of scipy for the LP‑mixing stage.
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    _HAS_LP = True
except Exception:  # pragma: no cover
    _HAS_LP = False

# ----------------------------------------------------------------------
# Helper – projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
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
# Fast full linear convolution via real FFT.
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2·n‑1)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Max‑convolution value (used as the objective; sum is kept equal to √(2n)).
# ----------------------------------------------------------------------
def max_convolution(x: np.ndarray) -> float:
    """Return max_i (x*x)[i]."""
    return linear_convolution(x).max()


# ----------------------------------------------------------------------
# Analytic candidate factories
# ----------------------------------------------------------------------
def candidate_uniform(n: int, target_sum: float) -> np.ndarray:
    a = np.full(n, target_sum / n, dtype=np.float64)
    return a


def candidate_power(n: int, target_sum: float, p: float, increasing: bool = True) -> np.ndarray:
    """a_i ∝ (i+1)^p   (or reversed if decreasing)."""
    base = (np.arange(n, dtype=np.float64) + 1.0) ** p
    if not increasing:
        base = base[::-1]
    a = base / base.sum() * target_sum
    return a


def candidate_exponential(n: int, target_sum: float, gamma: float, increasing: bool = True) -> np.ndarray:
    """a_i ∝ exp(gamma·i)."""
    base = np.exp(gamma * np.arange(n, dtype=np.float64))
    if not increasing:
        base = base[::-1]
    a = base / base.sum() * target_sum
    return a


def candidate_logistic(n: int, target_sum: float, gamma: float) -> np.ndarray:
    """Logistic (sigmoid) shape centred in the middle."""
    x = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    base = 1.0 / (1.0 + np.exp(-gamma * x))
    a = base / base.sum() * target_sum
    return a


def candidate_random_gamma(n: int, target_sum: float, shape: float) -> np.ndarray:
    base = np.random.gamma(shape, size=n)
    a = base / base.sum() * target_sum
    return a


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the simplex (sub‑gradient of max‐conv).
# ----------------------------------------------------------------------
def eg_descent(p0: np.ndarray,
               target_sum: float,
               deadline: float,
               max_iters: int = 20000,
               eta0: float = 0.8) -> (np.ndarray, float):
    """Multiplicative updates p ← p·exp(−η·grad), renormalised each step."""
    p = p0.copy()
    n = p.shape[0]
    best_p = p.copy()
    best_val = np.inf
    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        a = p * target_sum
        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_val:
            best_val = cur_max
            best_p = p.copy()
        # sub‑gradient of the max‑convolution w.r.t. p
        eps = 1e-12
        mask = (conv >= cur_max - eps).astype(np.float64)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(mask)
        grad = 2.0 * np.convolve(p[::-1], w, mode="full")[n - 1 : n - 1 + n]
        # multiplicative step (clip to avoid overflow)
        eta = eta0 / math.sqrt(it)
        step = -eta * grad
        step = np.clip(step, -10.0, 10.0)
        p = p * np.exp(step)
        if p.sum() == 0.0:
            p = np.random.rand(n)
        p /= p.sum()
    best_a = best_p * target_sum
    return best_a, best_val


# ----------------------------------------------------------------------
# Smooth surrogate (log‑sum‑exp) gradient descent – same code as the
# earlier reference, but with a few tuned defaults.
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


def gradient_descent(init_seq: np.ndarray,
                     target_sum: float,
                     deadline: float,
                     max_iters: int = 60000,
                     beta_start: float = 2.0,
                     beta_end: float = 5000.0,
                     alpha0: float = 0.6,
                     mu: float = 0.98):
    """Projected momentum GD on the log‑sum‑exp surrogate."""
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

        # project onto tangent of simplex
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

    final_max = max_convolution(best_seq)
    return best_seq, final_max


def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 12000,
                       alpha0: float = 0.4):
    """Exact max‑convolution sub‑gradient descent."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = max_convolution(seq)

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        cur_max = conv.max()
        mask = (conv >= cur_max - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(mask)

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
# Targeted simulated‑annealing (mass transfer) – same idea as previously.
# ----------------------------------------------------------------------
def targeted_simulated_annealing(start_seq: np.ndarray,
                                 target_sum: float,
                                 deadline: float) -> np.ndarray:
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    eps_base = target_sum / n * 0.03

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            # occasional log
            print(f"[TSA] new best max={best_max:.8f}")

        # pick a maximal index
        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # donor selection weighted by contribution to that maximal entry
        i_start = max(0, k - (n - 1))
        i_end = min(n - 1, k)
        idx_range = np.arange(i_start, i_end + 1, dtype=int)
        contrib = seq[idx_range] * seq[k - idx_range]
        total_c = contrib.sum()
        if total_c > 0:
            probs = contrib / total_c
            i = int(np.random.choice(idx_range, p=probs))
        else:
            i = int(random.randrange(n))

        # receiver uniformly, distinct from i
        j = int(random.randrange(n - 1))
        if j >= i:
            j += 1

        if seq[i] <= 0:
            continue

        eps = min(eps_base * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0:
            continue

        # ----- exact O(n) convolution update -----
        new_conv = conv.copy()
        new_conv[i : i + n] += 2.0 * delta * seq
        new_conv[j : j + n] -= 2.0 * delta * seq

        # quadratic terms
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
            seq[i] -= delta
            seq[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑step mass transfers).
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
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
# Linear‑programming mixing (alternating LP scheme).
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """Return dense matrix A with A[k,j] = f_{k-j} (or 0 if out of range)."""
    n = f.shape[0]
    K = 2 * n - 1
    A = np.zeros((K, n), dtype=np.float64)
    for i in range(n):
        rows = i + np.arange(n)
        cols = np.arange(n)
        A[rows, cols] = f[i]
    return A


def lp_mixing(f: np.ndarray,
              target_sum: float,
              deadline: float,
              max_steps: int = 5,
              init_t: float = 0.25) -> np.ndarray:
    """Perform a few LP‑mixing steps on vector f."""
    if not _HAS_LP:
        return f  # LP not available – skip this stage

    n = f.shape[0]
    cur_f = f.copy()
    cur_max = max_convolution(cur_f)
    t = init_t
    step = 0

    while time.time() < deadline and step < max_steps:
        step += 1
        M = max_convolution(cur_f)

        # Build A·g ≤ M
        A = build_conv_matrix(cur_f)
        b = np.full(2 * n - 1, M, dtype=np.float64)
        c = -np.ones(n, dtype=np.float64)  # maximise sum(g)

        res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
        if not res.success:
            print("[LP] problem infeasible or solver failed")
            break

        g0 = res.x
        if g0.sum() == 0:
            break
        g = g0 * (target_sum / g0.sum())
        # convex combination
        new_f = (1.0 - t) * cur_f + t * g
        new_f = np.maximum(new_f, 0.0)
        new_f = simplex_projection(new_f, target_sum)

        new_max = max_convolution(new_f)
        if new_max < cur_max - 1e-12:
            cur_max = new_max
            cur_f = new_f
            print(f"[LPmix] step {step} improved max={cur_max:.8f}")
            t = max(0.05, t * 0.8)      # slowly shrink mixing factor
        else:
            t = max(0.02, t * 0.5)      # if no progress, reduce step size

    return cur_f


# ----------------------------------------------------------------------
# Main entry point required by the competition.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    the evaluation function.  The routine respects the time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3          # safety margin

    # --------------------------------------------------------------
    # Determine problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, prev.size)                   # keep at least 2500 entries
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)                # required ℓ¹‑norm

    best_seq = None
    best_max = np.inf

    # --------------------------------------------------------------
    # Helper to record a candidate (normalises to target_sum first)
    # --------------------------------------------------------------
    def record_candidate(cand_raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        total = cand_raw.sum()
        if total <= 0.0:
            return
        cand = cand_raw * (target_sum / total)     # simplex projection by scaling
        cur = max_convolution(cand)
        if cur < best_max:
            best_max = cur
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 0 – explore analytic families (fast, cheap)
    # --------------------------------------------------------------
    record_candidate(candidate_uniform(n, target_sum), "uniform")

    # Power‑law (increasing and decreasing)
    for p in np.linspace(0.2, 4.0, 12):
        record_candidate(candidate_power(n, target_sum, p, True), f"power_inc p={p:.2f}")
        record_candidate(candidate_power(n, target_sum, p, False), f"power_dec p={p:.2f}")

    # Exponential (increasing and decreasing)
    for g in np.linspace(3e-4, 1.5e-2, 12):
        record_candidate(candidate_exponential(n, target_sum, g, True), f"exp_inc γ={g:.5f}")
        record_candidate(candidate_exponential(n, target_sum, g, False), f"exp_dec γ={g:.5f}")

    # Logistic centred
    for g in np.linspace(0.005, 0.08, 8):
        record_candidate(candidate_logistic(n, target_sum, g), f"logistic γ={g:.4f}")

    # Random Gamma draws
    for shape in [0.2, 0.5, 1.0, 2.0, 5.0]:
        record_candidate(candidate_random_gamma(n, target_sum, shape), f"gamma a={shape}")

    # Pure random vectors
    for i in range(6):
        record_candidate(np.random.rand(n), f"rand{i}")

    # Previous best (if present) – up‑sample / interpolate to current n
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0.0, 1.0, prev.size)
            xs_new = np.linspace(0.0, 1.0, n)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev
        record_candidate(cand, "prev_best")

    # --------------------------------------------------------------
    # Phase 1 – exponentiated‑gradient descent (multiple restarts)
    # --------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 25.0:   # reserve time for later phases
            break

        # choose a start distribution p (sum to 1)
        if best_seq is not None and random.random() < 0.35:
            p0 = best_seq / target_sum
            # add a small noisy perturbation
            p0 = np.maximum(p0 + 0.03 * np.random.randn(n) * (target_sum / n) / target_sum, 0.0)
            p0 = p0 / p0.sum()
        else:
            # random Dirichlet‑like start
            alpha = random.choice([0.2, 0.5, 1.0, 2.0])
            p0 = np.random.gamma(alpha, size=n)
            p0 = p0 / p0.sum()

        slice_deadline = time.time() + min(30.0, remaining - 5.0)

        a_eg, max_eg = eg_descent(p0, target_sum, slice_deadline,
                                  max_iters=18000, eta0=0.9)
        record_candidate(a_eg, "EG")

    # --------------------------------------------------------------
    # Phase 2 – smooth surrogate gradient descent + sub‑gradient refinement
    # --------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 100.0:
            break

        # start point: current best or a fresh random one
        if best_seq is not None and random.random() < 0.5:
            start = best_seq + 0.04 * np.random.randn(n) * target_sum / n
        else:
            start = np.random.gamma(random.choice([0.3, 0.7, 1.2]), size=n)

        slice_deadline = time.time() + min(80.0, remaining - 10.0)

        seq_gd, max_gd = gradient_descent(start, target_sum, slice_deadline,
                                          max_iters=50000,
                                          beta_start=2.0,
                                          beta_end=8000.0,
                                          alpha0=0.7,
                                          mu=0.97)
        record_candidate(seq_gd, "GD")

        seq_sub, max_sub = subgradient_refine(seq_gd, target_sum, slice_deadline,
                                              max_iters=15000,
                                              alpha0=0.35)
        record_candidate(seq_sub, "SubG")

    # --------------------------------------------------------------
    # Phase 3 – LP mixing (if scipy is available)
    # --------------------------------------------------------------
    if best_seq is not None and _HAS_LP:
        seq_lp = lp_mixing(best_seq, target_sum, deadline,
                           max_steps=6,
                           init_t=0.25)
        record_candidate(seq_lp, "LPmix")

    # --------------------------------------------------------------
    # Phase 4 – targeted simulated annealing
    # --------------------------------------------------------------
    if best_seq is not None:
        seq_sa = targeted_simulated_annealing(best_seq, target_sum, deadline)
        record_candidate(seq_sa, "TSA")

    # --------------------------------------------------------------
    # Phase 5 – final cheap hill‑climber
    # --------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # --------------------------------------------------------------
    # Final projection & return
    # --------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = max_convolution(best_seq)
    print(f"Search finished – best max={final_max:.8f}, length={len(best_seq)}")
    return best_seq.tolist()