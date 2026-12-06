"""
Propose a step‑function (non‑negative sequence) that minimises
evaluate_sequence() – i.e. the maximal entry of the self‑convolution
under the simplex constraint Σa = √(2·n).

Algorithm
---------
0.  Pick a convenient length n (either the previously discovered one
    or a fresh length ~2500).  Initialise the target L1‑norm
    S = √(2·n).

1.  Cheap analytic / random seeds (uniform, V‑shape, piecewise,
    sinusoid, logistic, Gamma, random spectral).  Keep the best.

2.  Repeated projected exponentiated‑gradient descent (smooth
    log‑sum‑exp surrogate of max(conv)).  Each run starts from a
    randomised version of the current best and is stopped after a
    short time‑slice.

3.  Linear‑programming mixing step (the “LP‑refine” described in the
    statement).  For the current sequence a, solve

        maximise   Σ g_i
        subject to a * g ≤ M   (elementwise, M = max(a*a)),
                   g_i ≥ 0 .

    Rescale g to the simplex, mix a←(1‑t)a + t g (t≈0.2) and keep the
    improvement.  Repeat while time permits.

4.  A short simulated‑annealing phase with O(n) convolution updates
    followed by a tiny hill‑climber.

All phases respect a global time budget (default 1000 s).  The best
sequence found is returned as a plain list of floats.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags

# ----------------------------------------------------------------------
# Linear (full) convolution via FFT – O(n log n)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# General convolution a * b (full) via FFT – used for gradients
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
# Euclidean projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex of sum s."""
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
    max_iters: int = 15000,
    beta_start: float = 5.0,
    beta_end: float = 60000.0,
    eta0: float = 0.9,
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

        eta = eta0 / math.sqrt(it)
        mult = np.exp(np.clip(-eta * grad, -50.0, 50.0))
        a = a * mult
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
    """Projected sub‑gradient descent on max(a*a)."""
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
# Simulated annealing with O(n) convolution updates (mass‑transfer)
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
# Utility – random “spectral” seed (flat magnitude in Fourier space)
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Create a non‑negative vector whose DFT has (approximately) constant magnitude."""
    spec_len = n // 2 + 1
    phases = np.exp(1j * np.random.uniform(0.0, 2.0 * np.pi, size=spec_len - 2))
    spec = np.empty(spec_len, dtype=complex)
    spec[0] = 0.0                                # DC will be shifted later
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
# LP mixing step (the “g‑update” described in the statement)
# ----------------------------------------------------------------------
def lp_mix_step(
    a: np.ndarray,
    target_sum: float,
    deadline: float,
    mix_t: float = 0.2,
) -> Tuple[np.ndarray, float]:
    """
    Solve   max Σ g_i  s.t. a * g ≤ M, g ≥ 0.
    Mix the result back into a and return the new vector and its max‑conv.
    """
    n = a.shape[0]
    M = linear_convolution(a).max()
    rows = 2 * n - 1

    # Build the (dense) Toeplitz‑like matrix for the convolution constraints
    # Column i contains a[i] on the diagonal offset i
    data = []
    offsets = []
    for i in range(n):
        diag_len = rows - i
        data.append(np.full(diag_len, a[i], dtype=np.float64))
        offsets.append(i)
    A = diags(data, offsets, shape=(rows, n), format='csc')

    b = np.full(rows, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)   # maximise Σg_i  → minimise -Σg_i
    bounds = [(0, None)] * n

    remaining = max(0.0, deadline - time.time())
    # give the solver a small time budget (a few seconds)
    options = {"presolve": True, "time_limit": min(8.0, remaining)}

    res = linprog(
        c,
        A_ub=A,
        b_ub=b,
        bounds=bounds,
        method="highs",
        options=options,
    )
    if not res.success:
        # fallback – return the unchanged vector
        return a, M

    g = np.maximum(res.x, 0.0)
    s = g.sum()
    if s > 0.0:
        g = g * (target_sum / s)
    else:
        g = np.full(n, target_sum / n)

    # Simple convex combination
    a_new = (1.0 - mix_t) * a + mix_t * g
    a_new = simplex_projection(a_new, target_sum)
    new_max = linear_convolution(a_new).max()
    return a_new, new_max


# ----------------------------------------------------------------------
# Main search entry point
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
    deadline = start_time + budget_s - 0.5   # small safety margin

    # --------------------------------------------------------------
    # Problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2500
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # required L¹‑norm

    best_seq: np.ndarray | None = None
    best_max = np.inf

    # --------------------------------------------------------------
    # Helper to evaluate a raw candidate (normalisation + max‑conv)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # Phase 0 – cheap analytic / random families
    # --------------------------------------------------------------
    evaluate_raw(np.full(n, 1.0), "uniform")

    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 12):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            evaluate_raw(cand, f"Vshape p={p} β={beta:.3g}")

    for outer_frac in (0.02, 0.04, 0.06, 0.08):
        outer_sz = max(1, int(round(outer_frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for outer_mass in (0.6, 0.7, 0.8):
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            evaluate_raw(cand, f"piecewise outer={outer_sz} mass={outer_mass:.2f}")

    cand = np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1
    evaluate_raw(cand, "sinusoid")

    scale = n / 10.0
    cand = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
    evaluate_raw(cand, "logistic")

    for alpha in (0.2, 0.5, 1.0, 2.0, 5.0):
        raw = np.random.gamma(alpha, size=n)
        evaluate_raw(raw, f"gamma α={alpha}")

    for i in range(3):
        evaluate_raw(np.random.rand(n), f"rand{i}")

    for i in range(3):
        evaluate_raw(random_spectral_seq(n), f"spectral{i}")

    if init_global is not None:
        evaluate_raw(init_global, "prev_best")

    # --------------------------------------------------------------
    # Phase 1 – projected exponentiated‑gradient descent (multiple restarts)
    # --------------------------------------------------------------
    while True:
        rem = deadline - time.time()
        if rem < 35.0:          # reserve time for LP + final polishing
            break

        # Choose a start vector
        if best_seq is not None and random.random() < 0.4:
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

        slice_deadline = time.time() + min(22.0, rem - 7.0)

        seq_eg, max_eg = eg_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=18000,
            beta_start=5.0,
            beta_end=80000.0,
            eta0=1.0,
        )
        evaluate_raw(seq_eg, "EG")

        if time.time() < deadline - 10.0:
            seq_sub, max_sub = subgradient_refine(
                seq_eg, target_sum, deadline, max_iters=6000, alpha0=0.3
            )
            evaluate_raw(seq_sub, "Sub")

    # --------------------------------------------------------------
    # Phase 2 – linear‑programming mixing steps
    # --------------------------------------------------------------
    if best_seq is not None:
        # Perform a few LP‑mix iterations while time permits
        while time.time() < deadline - 20.0:
            a_new, max_new = lp_mix_step(best_seq, target_sum, deadline, mix_t=0.2)
            evaluate_raw(a_new, "LPmix")
            # Occasionally polish the result with a short sub‑gradient run
            if time.time() < deadline - 8.0:
                seq_sub, max_sub = subgradient_refine(
                    a_new, target_sum, deadline, max_iters=3000, alpha0=0.25
                )
                evaluate_raw(seq_sub, "SubLP")
            # Break if no progress for a few rounds
            if max_new >= best_max - 1e-6:
                break

    # --------------------------------------------------------------
    # Phase 3 – simulated annealing + tiny hill‑climber
    # --------------------------------------------------------------
    if best_seq is not None:
        seq_sa = simplex_projection(best_seq, target_sum)
        seq_sa = simulated_annealing(seq_sa, target_sum, deadline)
        evaluate_raw(seq_sa, "SA")

    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = final_max            # evaluate_sequence returns exactly max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()