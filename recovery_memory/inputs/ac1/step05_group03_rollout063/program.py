"""
Search for a non‑negative step‑height sequence that minimises
evaluate_sequence.  The algorithm builds on the previous state‑of‑the‑art
pipeline but adds a dedicated linear‑programming “mass‑transfer” phase
(theoretically justified in the reference paper).  The steps are:

0.  Choose a problem size n (reuse a saved solution if present,
    otherwise n≈2500 balances quality and LP tractability).  All vectors
    are kept on the simplex Σ a_i = √(2·n).

1.  Generate cheap analytic / random seeds (uniform, exponential decay,
    V‑shapes, Gamma draws, random spectral) and keep the best one.

2.  Repeatedly solve the LP

        max   Σ g_i
        s.t.  g_i ≥ 0,
              (f * g)_k ≤ M   (k = 0 … 2·n‑2),

    where M = max(f*f).  The solution g is scaled to the target L¹‑norm
    and mixed with the current f (small convex step).  This step provably
    never increases M and usually drives it down quickly.

3.  Refine the result with exponentiated‑gradient descent on the smooth
    log‑sum‑exp surrogate of max(conv), followed by a short projected
    sub‑gradient descent on the true maximum.

4.  Optional simulated‑annealing and a tiny hill‑climber finish the
    search.

All phases respect the global time budget (default 1000 s).  The routine
returns the best sequence found.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Convolution utilities -------------------------------------------------
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using real FFT (length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution a * b using real FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Simplex projection ----------------------------------------------------
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x ≥ 0, Σx = s}."""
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
# Exponentiated‑gradient descent (smooth max) ---------------------------
# ----------------------------------------------------------------------
def eg_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 25000,
    beta_start: float = 5.0,
    beta_end: float = 80000.0,
    eta0: float = 0.9,
) -> Tuple[np.ndarray, float]:
    """Mirror‑descent on the log‑sum‑exp surrogate of max(conv)."""
    n = init_seq.shape[0]
    a = simplex_projection(init_seq, target_sum)
    best_seq = a.copy()
    best_max = linear_convolution(a).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        # soft‑max weights (numerically stable)
        max_c = conv.max()
        w_raw = np.exp(beta * (conv - max_c))
        w_sum = w_raw.sum()
        if w_sum == 0.0:
            w = np.zeros_like(w_raw)
            w[conv.argmax()] = 1.0
        else:
            w = w_raw / w_sum

        # gradient of the surrogate: 2·rev(a) * w
        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[n - 1 : n - 1 + n]

        eta = eta0 / math.sqrt(it)
        mult = np.exp(np.clip(-eta * grad, -50.0, 50.0))
        a = a * mult
        a = simplex_projection(a, target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient refinement (exact max) -----------------------------------
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 10000,
    alpha0: float = 0.4,
) -> Tuple[np.ndarray, float]:
    """Projected sub‑gradient descent on the true max(convolution)."""
    n = init_seq.shape[0]
    a = simplex_projection(init_seq, target_sum)

    best_seq = a.copy()
    best_max = linear_convolution(a).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(a)
        cur_max = conv.max()

        mask = (conv >= cur_max - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[n - 1 : n - 1 + n]

        step = alpha0 / math.sqrt(it)
        a_new = a - step * grad
        a_new = np.maximum(a_new, 0.0)
        a = simplex_projection(a_new, target_sum)

        cur_max = linear_convolution(a).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Simulated annealing ---------------------------------------------------
# ----------------------------------------------------------------------
def simulated_annealing(
    start_seq: np.ndarray, target_sum: float, deadline: float
) -> np.ndarray:
    """Targeted mass‑transfer SA (same update formula as the reference)."""
    n = start_seq.shape[0]
    a = start_seq.copy()
    conv = linear_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[SA] new best max={best_max:.6f}")

        if a.sum() == 0:
            break
        i = np.random.choice(n, p=a / target_sum)
        j = np.random.randint(0, n)
        if i == j or a[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), a[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        new_conv = conv.copy()
        new_conv[i : i + n] += 2.0 * delta * a
        new_conv[j : j + n] -= 2.0 * delta * a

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
            a[i] -= delta
            a[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber ------------------------------------------------------
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Final cheap local search – transfers a tiny ε from one index to another."""
    n = seq.shape[0]
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Random spectral seed --------------------------------------------------
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Generate a non‑negative sequence whose DFT magnitude is nearly flat."""
    spec_len = n // 2 + 1
    phases = np.exp(1j * np.random.uniform(0.0, 2.0 * np.pi, size=spec_len - 2))
    spec = np.empty(spec_len, dtype=complex)
    spec[0] = 0.0
    spec[1:-1] = phases
    if n % 2 == 0:
        spec[-1] = np.random.uniform(-1.0, 1.0)
    else:
        spec[-1] = 0.0
    seq = np.fft.irfft(spec, n=n)
    seq -= seq.min()
    seq = np.maximum(seq, 0.0)
    if seq.sum() == 0.0:
        seq = np.full(n, 1.0)
    return seq


# ----------------------------------------------------------------------
# Linear‑programming improvement step -----------------------------------
# ----------------------------------------------------------------------
def lp_step(f: np.ndarray, M: float) -> np.ndarray:
    """
    Solve the LP:

        max   Σ g_i
        s.t.  g_i ≥ 0
              (f * g)_k ≤ M   for all k = 0 … 2·n‑2

    Returns the optimal g (or None if the problem is infeasible / fails).
    """
    n = f.shape[0]
    m = 2 * n - 1

    # Build sparse matrix A where A[k, j] = f_{k‑j} if 0 ≤ k‑j < n else 0.
    A = sparse.lil_matrix((m, n), dtype=np.float64)
    for j in range(n):
        A[j : j + n, j] = f  # column j is a shifted copy of f
    A = A.tocsr()

    c = -np.ones(n)                     # maximise sum(g)  → minimise -sum(g)
    b_ub = np.full(m, M, dtype=np.float64)
    bounds = [(0.0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
# Main search entry point -----------------------------------------------
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # safety margin

    # --------------------------------------------------------------
    # Problem size – reuse a previous construction if available,
    # otherwise start with a moderate length (≈2500).
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2500
        init_global = None

    target_sum = math.sqrt(2.0 * n)  # Σa = √(2n)

    best_seq = None
    best_max = np.inf

    # --------------------------------------------------------------
    # Helper: evaluate a raw candidate and possibly update the global best.
    # --------------------------------------------------------------
    def try_candidate(cand_raw: np.ndarray, label: str) -> None:
        nonlocal best_seq, best_max
        cand = np.maximum(cand_raw, 0.0)
        tot = cand.sum()
        if tot <= 0.0:
            return
        cand = cand * (target_sum / tot)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 0 – cheap analytic / random families
    # --------------------------------------------------------------
    try_candidate(np.full(n, 1.0), "uniform")

    # Exponential decay (geometric)
    for alpha in (0.001, 0.003, 0.005, 0.01):
        cand = np.exp(-alpha * np.arange(n))
        try_candidate(cand, f"exp_decay a={alpha}")

    # V‑shapes (parameters similar to the previous code)
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 10):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            try_candidate(cand, f"Vshape p={p} β={beta:.3g}")

    # Random Gamma draws
    for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
        raw = np.random.gamma(alpha, size=n)
        try_candidate(raw, f"gamma α={alpha}")

    # Random spectral seeds
    for i in range(4):
        try_candidate(random_spectral_seq(n), f"spectral{i}")

    # Previous best, if any
    if init_global is not None:
        try_candidate(init_global, "prev_best")

    # --------------------------------------------------------------
    # Phase 1 – linear‑programming (mass‑transfer) refinement
    # --------------------------------------------------------------
    # Keep a few seconds for later phases.
    while time.time() < deadline - 30.0:
        if best_seq is None:
            best_seq = np.full(n, target_sum / n)
        cur_M = linear_convolution(best_seq).max()
        # Perform up to three LP iterations (they become the bottleneck).
        for lp_iter in range(3):
            if time.time() >= deadline - 5.0:
                break
            g = lp_step(best_seq, cur_M)
            if g is None:
                break
            sum_g = g.sum()
            if sum_g <= 0.0:
                break
            # Scale g to the required L¹‑norm.
            g_scaled = g * (target_sum / sum_g)
            # Convex combination (small step guarantees monotonicity).
            t = 0.2
            new_seq = (1.0 - t) * best_seq + t * g_scaled
            new_seq = simplex_projection(new_seq, target_sum)
            new_max = linear_convolution(new_seq).max()
            if new_max < best_max:
                best_max = new_max
                best_seq = new_seq.copy()
                cur_M = new_max
                print(f"[LP iter {lp_iter}] new best max={best_max:.6f}")
            else:
                break  # stop inner LP loop if no progress

    # --------------------------------------------------------------
    # Phase 2 – exponentiated‑gradient descent (smooth surrogate)
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 20.0:
        slice_deadline = time.time() + min(30.0, (deadline - time.time()) / 2.0)
        seq_eg, max_eg = eg_descent(
            best_seq,
            target_sum,
            slice_deadline,
            max_iters=25000,
            beta_start=5.0,
            beta_end=80000.0,
            eta0=0.9,
        )
        if max_eg < best_max:
            best_max = max_eg
            best_seq = seq_eg.copy()
            print(f"[EG] global best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 3 – exact sub‑gradient refinement
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 10.0:
        seq_sub, max_sub = subgradient_refine(
            best_seq, target_sum, deadline, max_iters=10000, alpha0=0.4
        )
        if max_sub < best_max:
            best_max = max_sub
            best_seq = seq_sub.copy()
            print(f"[Sub] global best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 4 – simulated annealing
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 5.0:
        seq_sa = simplex_projection(best_seq, target_sum)
        seq_sa = simulated_annealing(seq_sa, target_sum, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_max:
            best_max = max_sa
            best_seq = seq_sa.copy()
            print(f"[SA] final best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 5 – tiny hill‑climber refinement
    # --------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # --------------------------------------------------------------
    # Final projection, score computation and return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)  # equals final_max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()