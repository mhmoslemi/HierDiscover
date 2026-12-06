"""
Propose a low‑score step‑function.

The search runs a three‑phase pipeline on a single (or a few) lengths:

1. **Initialisation** – start from the best global sequence (if any),
   optionally up‑sample it, and also scan a few analytic families.
2. **Refinement** – a long projected‑gradient descent on a log‑sum‑exp
   surrogate of the max‑convolution, followed by a custom linear‑program
   “mass‑filling’’ step (maximise total mass under the current max‑bound)
   and a few cheap blending iterations.
3. **Fine‑tuning** – a simple hill‑climber that moves a tiny amount of mass
   between two positions while staying on the simplex.

All steps respect the overall 1000 s budget and use only non‑negative
vectors projected onto the simplex Σa = √(2 n).  The final sequence is
returned as a plain Python list.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                # descending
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
# Fast linear convolution (real FFT, full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient of (1/β)·log Σ exp(β·(a*a)_i)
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
    rev = a[::-1]
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected (momentum) gradient descent on the surrogate.
# Returns the best raw vector (still on the simplex) and the corresponding max‑conv.
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 30000,
    beta_start: float = 5.0,
    beta_end: float = 3000.0,
    alpha0: float = 0.8,
    mu: float = 0.9,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_max = linear_convolution(seq).max()
    best_seq = seq.copy()
    last_improve = 0

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
            last_improve = it

        # anneal β
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        # gradient of the smooth surrogate
        grad = surrogate_gradient(seq, beta, conv)

        # descent direction (zero‑mean to keep sum unchanged)
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

        # occasional jitter if stuck
        if it % 600 == 0 and it - last_improve > 2000:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:6d} – jitter injected")

    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple hill‑climber – moves a tiny amount of mass between two positions.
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
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Fast evaluation used during the search (scale‑invariant)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    n = len(seq)
    if n == 0:
        return np.inf
    sum_a = np.sum(seq)
    if sum_a <= 0.0:
        return np.inf
    conv = linear_convolution(seq)
    max_b = conv.max()
    return 2.0 * n * max_b / (sum_a * sum_a)


# ----------------------------------------------------------------------
# Generate analytic families (as in the reference code)
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield (candidate_vector, label) pairs for the given length."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential decreasing / increasing
    r_vals = np.concatenate(
        [
            np.linspace(0.4, 0.9, 12, endpoint=False),
            np.linspace(0.9, 0.99, 12, endpoint=False),
            np.linspace(0.99, 0.9995, 6),
        ]
    )
    for r in r_vals:
        yield np.power(r, np.arange(n)), f"exp_dec r={r:.4f}"
        yield np.power(r, np.arange(n)[::-1]), f"exp_inc r={r:.4f}"

    # 3. Power‑law decreasing / increasing
    for p in np.linspace(0.5, 3.0, 12):
        y = 1.0 / np.power(np.arange(1, n + 1), p)
        yield y, f"pow_dec p={p:.2f}"
        yield y[::-1], f"pow_inc p={p:.2f}"

    # 4. Asymmetric V‑shapes  a_i = 1/(1+β·i)^p
    betas = np.logspace(-3, 0.5, 12)
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * np.arange(n), p)
            yield cand, f"Vleft p={p} β={beta:.4f}"

    # 5. Piecewise constant (large block at the beginning)
    outer_fracs = [0.02, 0.05, 0.10, 0.18]
    outer_masses = [0.5, 0.7, 0.9]
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - outer_sz
        for mass in outer_masses:
            outer_val = mass * target_sum / outer_sz
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            yield cand, f"piecewise outer={outer_sz} mass={mass:.2f}"

    # 6. Random draws
    for i in range(6):
        yield np.random.rand(n), f"rand{i}"
    for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
        yield np.random.gamma(alpha, size=n), f"gamma α={alpha}"

    # 7. Global previous best (if same length)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if len(prev) == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Interpolate a sequence to a new length (linear interpolation)
# ----------------------------------------------------------------------
def upsample_sequence(seq: np.ndarray, new_n: int) -> np.ndarray:
    old_n = len(seq)
    if old_n == new_n:
        return seq.copy()
    x_old = np.linspace(0.0, 1.0, old_n)
    x_new = np.linspace(0.0, 1.0, new_n)
    return np.interp(x_new, x_old, seq)


# ----------------------------------------------------------------------
# Linear‑program that maximises total mass under the current max‑bound.
# Returns g and its total mass.
# ----------------------------------------------------------------------
def solve_lp_mass_filling(f: np.ndarray, M: float, target_sum: float):
    n = len(f)
    conv_len = 2 * n - 1

    # Build the Toeplitz matrix that maps g -> f * g
    first_col = np.concatenate([f, np.zeros(n - 1, dtype=float)])
    first_row = np.concatenate([f[:1], np.zeros(n - 1, dtype=float)])
    A_ub = toeplitz(first_col, first_row)          # shape (conv_len, n)

    b_ub = np.full(conv_len, M, dtype=float)

    # Upper bound per entry – we never need more than the total budget
    ub = target_sum
    bounds = [(0.0, ub) for _ in range(n)]

    # maximise sum(g)  <=> minimise -sum(g)
    c = -np.ones(n)

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if not res.success:
        # fallback to a zero vector – the caller will ignore it
        return np.zeros(n), 0.0
    g = res.x
    return g, g.sum()


# ----------------------------------------------------------------------
# Mass‑filling LP improvement loop.
# ----------------------------------------------------------------------
def lp_improvement(f: np.ndarray, target_sum: float, deadline: float, max_iters: int = 5):
    n = len(f)
    best_f = f.copy()
    best_max = linear_convolution(best_f).max()
    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv_f = linear_convolution(best_f)
        M = conv_f.max()
        g, sum_g = solve_lp_mass_filling(best_f, M, target_sum)
        if sum_g <= 0.0:
            break
        scaling = target_sum / sum_g
        g_scaled = g * scaling

        improved = False
        # try a few blending factors
        for t in (0.2, 0.4, 0.6, 0.8, 1.0):
            cand = (1.0 - t) * best_f + t * g_scaled
            # projection only needed for numerical drift
            cand = simplex_projection(cand, target_sum)
            cand_max = linear_convolution(cand).max()
            if cand_max < best_max - 1e-12:
                best_max = cand_max
                best_f = cand
                improved = True
                print(f"[LP] iter {it:2d} – blend t={t:.1f} → max={best_max:.6f}")
                break
        if not improved:
            break
    return best_f, best_max


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # tiny safety margin

    # ------------------------------------------------------------------
    # Pick a target length.
    # We start from the previous global best (if any) and enlarge it a
    # little – longer sequences give more freedom.
    # ------------------------------------------------------------------
    prev_seq = globals().get("height_sequence_1")
    if prev_seq is not None:
        prev_seq = np.asarray(prev_seq, dtype=float)
        n_prev = len(prev_seq)
    else:
        prev_seq = None
        n_prev = 0

    # choose a length; stay ≤ 3000 to keep LP affordable
    n_target = max(2000, n_prev + 300)
    n_target = min(3000, n_target)

    print(f"[INFO] Target length n = {n_target}")

    # ------------------------------------------------------------------
    # Initialise a starting sequence.
    #   – if we have a previous solution, up‑sample it;
    #   – otherwise start from a random vector.
    # ------------------------------------------------------------------
    if prev_seq is not None:
        init_seq = upsample_sequence(prev_seq, n_target)
    else:
        init_seq = np.random.rand(n_target)

    target_sum = math.sqrt(2.0 * n_target)

    # project onto the simplex (ensures correct total mass)
    init_seq = simplex_projection(init_seq, target_sum)

    # ------------------------------------------------------------------
    # Phase 1 – scan a few analytic families for a quick good start.
    # ------------------------------------------------------------------
    best_seq = init_seq.copy()
    best_max = linear_convolution(best_seq).max()
    print(f"[PH1] initial max = {best_max:.6f}")

    for cand_raw, label in generate_families(n_target, target_sum):
        if time.time() >= deadline - 30.0:   # keep some budget for later phases
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        cand_max = linear_convolution(cand).max()
        if cand_max < best_max - 1e-12:
            best_max = cand_max
            best_seq = cand
            print(f"[PH1] {label:30s} → new max = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – long projected‑gradient descent on smooth surrogate.
    # ------------------------------------------------------------------
    if time.time() < deadline - 20.0:
        gd_deadline = deadline - 20.0
        seq_gd, max_gd = gradient_descent(
            init_seq=best_seq,
            target_sum=target_sum,
            deadline=gd_deadline,
            max_iters=30000,
            beta_start=5.0,
            beta_end=3000.0,
            alpha0=0.8,
            mu=0.9,
        )
        if max_gd < best_max - 1e-12:
            best_max = max_gd
            best_seq = seq_gd
            print(f"[PH2‑GD] improved max = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – LP mass‑filling improvement.
    # ------------------------------------------------------------------
    if time.time() < deadline - 5.0:
        lp_deadline = deadline - 5.0
        best_seq, best_max = lp_improvement(
            best_seq, target_sum, lp_deadline, max_iters=8
        )
        print(f"[PH3‑LP] after LP max = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – cheap hill‑climber for final polishing.
    # ------------------------------------------------------------------
    if time.time() < deadline - 1.0:
        final_seq = hill_climb(best_seq, target_sum, deadline)
        if final_seq is not None:
            cand_max = linear_convolution(final_seq).max()
            if cand_max < best_max - 1e-12:
                best_seq = final_seq
                best_max = cand_max
                print(f"[PH4‑HC] final max = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection and evaluation.
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    best_seq = np.clip(best_seq, 0.0, 1000.0)

    true_score = None
    try:
        true_score = evaluate_sequence(best_seq.tolist())
    except Exception:  # pragma: no cover
        true_score = None

    print(
        f"\nSearch finished – best max = {best_max:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {n_target}"
    )
    return best_seq.tolist()