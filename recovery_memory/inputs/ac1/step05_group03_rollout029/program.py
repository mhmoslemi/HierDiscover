"""
Hybrid search for a step‑function that minimises `evaluate_sequence`.

The algorithm consists of several stages:

1.  Cheap analytic / random seeds (uniform, V‑shape, piecewise,
    sinusoid, logistic, Gamma, random‑spectral, previous best).

2.  Projected exponentiated‑gradient descent on a smooth
    log‑sum‑exp surrogate of `max(conv(a,a))`.  Multiple short
    restarts are performed.

3.  **Linear‑programming refinement** – following the scheme from the
    reference paper.  Given the current vector `a` and its peak
    `M = max(conv(a,a))` we solve  

        max  Σ g_j
        s.t. g_j ≥ 0,
             (a * g)_k ≤ M   for all k,

    which is a linear program because the convolution is linear in `g`.
    The solution `g` is scaled to the required L¹‑norm and mixed with
    `a` (convex combination with a small step‑size).  Repeating this
    reduces the maximum convolution value.

4.  A brief exact sub‑gradient refinement.

5.  Targeted simulated‑annealing and a tiny hill‑climber for final
    polishing.

All steps respect the global time budget (default 1000 s).  The routine
keeps the best sequence seen (its score equals the maximal auto‑convolution
value when the sum is normalised to `sqrt(2·n)`).  The final sequence is
returned as a plain Python list.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np

# ----------------------------------------------------------------------
# Linear convolution (full) using FFT – O(n log n)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# General real convolution via FFT (used for gradient computation)
# ----------------------------------------------------------------------
def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Convolution a * b (full) using real FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Simplex projection {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto the simplex of sum s."""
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
# Exponentiated‑gradient descent on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def eg_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 12000,
    beta_start: float = 5.0,
    beta_end: float = 30000.0,
    eta0: float = 0.8,
) -> Tuple[np.ndarray, float]:
    """
    Multiplicative (exponentiated) gradient descent on
    fβ(a) = (1/β)·log Σ exp(β·(a*a)_k).
    Returns the best vector seen and its max‑convolution value.
    """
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

        # beta schedule – slowly sharpen the surrogate
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        # soft‑max weights (stable)
        max_c = conv.max()
        w_raw = np.exp(beta * (conv - max_c))
        w_sum = w_raw.sum()
        if w_sum == 0.0:
            w = np.zeros_like(w_raw)
            w[conv.argmax()] = 1.0
        else:
            w = w_raw / w_sum

        # gradient of the surrogate (2·rev(a) * w)
        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[n - 1 : n - 1 + n]

        # multiplicative update, clipped to avoid overflow/under‑flow
        eta = eta0 / math.sqrt(it)
        mult = np.exp(np.clip(-eta * grad, -50.0, 50.0))
        a = a * mult

        # renormalise onto the simplex
        s = a.sum()
        if s <= 0.0:
            a = np.full(n, target_sum / n)
        else:
            a = a * (target_sum / s)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Exact sub‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 8000,
    alpha0: float = 0.3,
) -> Tuple[np.ndarray, float]:
    """Non‑smooth sub‑gradient descent (projection onto the simplex)."""
    n = init_seq.shape[0]
    a = simplex_projection(init_seq, target_sum)

    best_seq = a.copy()
    best_max = linear_convolution(a).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(a)
        cur_max = conv.max()

        # sub‑gradient: average over all indices attaining the max
        mask = (conv >= cur_max - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[n - 1 : n - 1 + n]

        # simple projected sub‑gradient step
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
# Simulated annealing with exact O(n) convolution updates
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

    # initial temperature based on how far we are above the ideal average (=1)
    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9997
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[SA] new best max={best_max:.6f}")

        # pick donor proportionally to its mass, and a random receiver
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

        # ----- O(n) update of the full convolution -----
        new_conv = conv.copy()

        # linear term 2·Δ·a (adds at offset i, subtracts at offset j)
        new_conv[i : i + n] += 2.0 * delta * a
        new_conv[j : j + n] -= 2.0 * delta * a

        # quadratic terms Δ²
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
            a[i] -= delta
            a[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Final cheap local search – moves a tiny ε from one index to another."""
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
# Utility – generate a random “spectral” seed (flat magnitude in Fourier space)
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """
    Create a non‑negative vector whose DFT has (approximately) constant magnitude.
    The spectrum is filled with random phases, the inverse FFT is shifted to be ≥0,
    and finally the vector is normalised to unit sum.
    """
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
# Linear‑programming refinement utilities
# ----------------------------------------------------------------------
def _precompute_conv_matrix_indices(n: int):
    """Return (rows, cols, shifts) representing the convolution matrix."""
    m = 2 * n - 1
    rows = []
    cols = []
    shifts = []
    for k in range(m):
        i_low = max(0, k - (n - 1))
        i_high = min(n - 1, k)
        js = np.arange(i_low, i_high + 1, dtype=np.int32)
        rows.extend([k] * len(js))
        cols.extend(js.tolist())
        shifts.extend((k - js).tolist())
    rows = np.array(rows, dtype=np.int32)
    cols = np.array(cols, dtype=np.int32)
    shifts = np.array(shifts, dtype=np.int32)
    return rows, cols, shifts


def _lp_step(current_a: np.ndarray, M: float, target_sum: float,
             rows: np.ndarray, cols: np.ndarray, shifts: np.ndarray,
             max_g_val: float = 1000.0):
    """
    Solve  max Σ g_j   s.t.   (current_a * g)_k ≤ M  for all k.
    Returns a feasible g (scaled to `target_sum`) or None on failure.
    """
    try:
        import scipy.sparse
        import scipy.optimize
    except Exception:
        return None

    # avoid exact zeros – they would make the LP unbounded
    a_pos = np.maximum(current_a, 1e-9)

    data = a_pos[shifts]                     # coefficient f_{k-j}
    A_ub = scipy.sparse.csr_matrix(
        (data, (rows, cols)), shape=(2 * len(current_a) - 1, len(current_a))
    )
    c = -np.ones(len(current_a))             # maximise sum(g)  => minimise -sum(g)
    b_ub = np.full(2 * len(current_a) - 1, M)
    bounds = [(0, max_g_val) for _ in range(len(current_a))]

    res = scipy.optimize.linprog(
        c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options={"presolve": True}
    )
    if not res.success:
        return None
    g = res.x
    sum_g = g.sum()
    if sum_g <= 0:
        return None
    # scale to the required L1‑norm
    g = g * (target_sum / sum_g)
    return g


# ----------------------------------------------------------------------
# Main search entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑function that minimises
    evaluate_sequence().  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # safety margin

    # ------------------------------------------------------------------
    # Problem size – reuse previous construction if present, otherwise 2000.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2000
        init_global = None

    target_sum = math.sqrt(2.0 * n)      # required L1‑norm (Σa = √(2n))

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper: evaluate a raw candidate (normalise, track best).
    # ------------------------------------------------------------------
    def evaluate_raw(cand_raw: np.ndarray, label: str = "") -> None:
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

    # ------------------------------------------------------------------
    # Phase 0 – cheap analytic / random families
    # ------------------------------------------------------------------
    # 0.1 uniform
    evaluate_raw(np.full(n, 1.0), "uniform")

    # 0.2 V‑shapes
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 15):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            evaluate_raw(cand, f"Vshape p={p} β={beta:.3g}")

    # 0.3 Piecewise constant (large values at the edges)
    for outer_frac in [0.02, 0.04, 0.06, 0.08]:
        outer_sz = max(1, int(round(outer_frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for outer_mass in [0.6, 0.7, 0.8]:
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            evaluate_raw(cand, f"piecewise outer={outer_sz} mass={outer_mass:.2f}")

    # 0.4 Sinusoidal
    cand = np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1
    evaluate_raw(cand, "sinusoid")

    # 0.5 Logistic step
    scale = n / 10.0
    cand = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
    evaluate_raw(cand, "logistic")

    # 0.6 Gamma draws
    for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
        raw = np.random.gamma(alpha, size=n)
        evaluate_raw(raw, f"gamma α={alpha}")

    # 0.7 Pure random vectors
    for i in range(4):
        evaluate_raw(np.random.rand(n), f"rand{i}")

    # 0.8 Random spectral seeds
    for i in range(3):
        evaluate_raw(random_spectral_seq(n), f"spectral{i}")

    # 0.9 Previous best (if any)
    if init_global is not None:
        evaluate_raw(init_global, "prev_best")

    # ------------------------------------------------------------------
    # Phase 1 – projected exponentiated‑gradient descent (multiple restarts)
    # ------------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 30.0:
            break

        # pick a starting vector
        if best_seq is not None and random.random() < 0.35:
            start = best_seq + 0.01 * np.random.randn(n) * target_sum / n
        else:
            choice = random.choice(["uniform", "rand", "spectral", "gamma"])
            if choice == "uniform":
                start = np.full(n, 1.0)
            elif choice == "rand":
                start = np.random.rand(n)
            elif choice == "spectral":
                start = random_spectral_seq(n)
            else:
                start = np.random.gamma(random.choice([0.5, 1.0, 2.0]), size=n)

        slice_deadline = time.time() + min(20.0, remaining - 5.0)

        seq_eg, max_eg = eg_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=15000,
            beta_start=5.0,
            beta_end=30000.0,
            eta0=0.9,
        )
        if max_eg < best_max:
            best_max = max_eg
            best_seq = seq_eg.copy()
            print(f"[EG] global best max={best_max:.6f}")

        if time.time() < deadline - 2.0:
            seq_sub, max_sub = subgradient_refine(
                seq_eg, target_sum, deadline, max_iters=6000, alpha0=0.35
            )
            if max_sub < best_max:
                best_max = max_sub
                best_seq = seq_sub.copy()
                print(f"[Sub] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – linear‑programming refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        rows, cols, shifts = _precompute_conv_matrix_indices(n)

        while True:
            remaining = deadline - time.time()
            if remaining < 15.0:
                break

            cur_conv = linear_convolution(best_seq)
            cur_max = cur_conv.max()

            g = _lp_step(best_seq, cur_max, target_sum, rows, cols, shifts)
            if g is None:
                break

            # convex combination – start with a modest step size
            for step in (0.2, 0.1, 0.05):
                cand = (1.0 - step) * best_seq + step * g
                cand = simplex_projection(cand, target_sum)
                cand_max = linear_convolution(cand).max()
                if cand_max < best_max:
                    best_max = cand_max
                    best_seq = cand.copy()
                    print(f"[LP] new best max={best_max:.6f} (step={step})")
                    break   # accept first improving step

            # short sub‑gradient polishing (optional, cheap)
            if time.time() < deadline - 5.0:
                seq_sub, max_sub = subgradient_refine(
                    best_seq, target_sum, deadline, max_iters=2000, alpha0=0.4
                )
                if max_sub < best_max:
                    best_max = max_sub
                    best_seq = seq_sub.copy()
                    print(f"[LP‑Sub] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – simulated annealing (mass‑transfer moves)
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_sa = simplex_projection(best_seq, target_sum)
        seq_sa = simulated_annealing(seq_sa, target_sum, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_max:
            best_max = max_sa
            best_seq = seq_sa.copy()
            print(f"[SA] final best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – cheap hill‑climber refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final projection & return
    # ------------------------------------------------------------------
    if best_seq is None:                         # fallback (should never happen)
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()