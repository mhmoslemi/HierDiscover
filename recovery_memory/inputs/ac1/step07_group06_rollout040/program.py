"""
Propose a non‑negative step‑function sequence that minimizes the
`evaluate_sequence` score.

Algorithm Overview
------------------
1. **Seed generation** – a small but diverse set of analytic families,
   random draws and the previously best known sequence are created and
   normalised to the required ℓ¹‑norm (Σa = √(2 n)).  The best seed is kept.

2. **Smooth L‑BFGS** – the max‑convolution is approximated by a
   log‑sum‑exp surrogate (soft‑max).  Several β‑values (smoothness
   parameters) are used, from gentle to very sharp (up to 2·10⁵).
   The optimisation is performed from the current best or from a fresh
   random spectral seed.

3. **Exponentiated‑gradient descent (mirror descent)** – a true
   sub‑gradient of the max‑convolution is computed and an
   exponentiated‑gradient step on the simplex is taken, with an
   adaptive learning‑rate schedule.

4. **Linear‑programming mixing** – from the current best sequence *f*
   we solve a linear programme that finds a sequence *g* with maximal
   ℓ¹‑mass under the linear constraints  (f * g) ≤ M, where M is the
   current maximal self‑convolution of *f*.  Because the constraints
   penalise mass where *f* is large, *g* concentrates mass in the
   low‑value region.  A convex combination (1‑t)·f + t·g (t≈0.1–0.3) is
   projected back onto the simplex and kept if it improves the score.
   A short EG refinement follows each successful mixing step.

5. **Tiny hill‑climber** – final local polishing by moving a very small
   ε between two positions.

All phases respect a global 1000 s budget and the best sequence is
returned as a plain list of floats.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize, linprog

# ----------------------------------------------------------------------
# Convolution utilities (FFT based)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using a real FFT (length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())  # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution a * b using a real FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project `v` onto the simplex of non‑negative vectors with sum `s`."""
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
# Random spectral seed (approximately flat magnitude)
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Generate a non‑negative vector with roughly flat spectrum."""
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
# Normalised evaluation of a raw candidate
# ----------------------------------------------------------------------
def evaluate_candidate_raw(cand_raw: np.ndarray, target_sum: float) -> Tuple[np.ndarray, float]:
    """Return a non‑negative, normalised sequence and its convolution maximum."""
    cand = np.maximum(cand_raw, 0.0)
    tot = cand.sum()
    if tot <= 0.0:
        return None, np.inf
    cand = cand * (target_sum / tot)
    cur_max = linear_convolution(cand).max()
    return cand, cur_max


# ----------------------------------------------------------------------
# Smooth surrogate (log‑sum‑exp) for max‑convolution and its gradient
# ----------------------------------------------------------------------
def _smooth_obj_and_grad(z: np.ndarray, target_sum: float, beta: float) -> Tuple[float, np.ndarray]:
    """
    Smooth approximation of max(conv) together with gradient w.r.t. logits `z`.

    a = target_sum·softmax(z)   (exact ℓ¹‑norm)
    smooth = (1/β)·log Σ_k exp(β·conv_k)
    """
    # softmax, numerically stable
    z_shift = z - np.max(z)
    exp_z = np.exp(z_shift)
    a = target_sum * exp_z / exp_z.sum()

    conv = linear_convolution(a)
    max_c = conv.max()

    # log‑sum‑exp
    exp_terms = np.exp(beta * (conv - max_c))
    sum_exp = exp_terms.sum()
    smooth_val = max_c + (np.log(sum_exp) / beta)

    # gradient w.r.t. a
    w = exp_terms / sum_exp
    rev = a[::-1]
    grad_a = 2.0 * fft_convolve(rev, w)[len(a) - 1 : len(a) - 1 + len(a)]

    # chain rule through softmax
    mu = np.dot(grad_a, a) / target_sum
    grad_z = a * (grad_a - mu)
    return float(smooth_val), grad_z.astype(np.float64)


def run_lbfgs(init_a: np.ndarray, target_sum: float, beta: float,
              maxfun: int, deadline: float) -> Tuple[np.ndarray, float]:
    """
    L‑BFGS on the smooth surrogate for a given `beta`.
    Returns the (normalised) sequence and its true max‑convolution.
    """
    eps = 1e-12
    z0 = np.log(np.maximum(init_a, eps))

    def obj(z):
        return _smooth_obj_and_grad(z, target_sum, beta)

    # L‑BFGS with gradient
    opt_res = minimize(obj, z0, method="L-BFGS-B", jac=True,
                       options={"maxfun": maxfun, "ftol": 1e-12, "maxiter": maxfun})
    if not opt_res.success:
        return None, np.inf
    z_opt = opt_res.x
    exp_z = np.exp(z_opt - np.max(z_opt))
    a_opt = target_sum * exp_z / exp_z.sum()
    max_val = linear_convolution(a_opt).max()
    return a_opt, max_val


# ----------------------------------------------------------------------
# Sub‑gradient of the max‑convolution (active constraints)
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Compute a sub‑gradient of max(conv) w.r.t. `a`."""
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    g = np.zeros_like(a)
    for k in active:
        if k < n:
            g[:k + 1] += 2.0 * a[k::-1]
        else:
            start = k - (n - 1)
            length = 2 * n - 1 - k
            g[start:] += 2.0 * a[:length][::-1]
    return g


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the exact max‑convolution
# ----------------------------------------------------------------------
def exponentiated_gradient_descent(a: np.ndarray, target_sum: float,
                                  deadline: float) -> np.ndarray:
    """Mirror‑descent style optimisation on the simplex."""
    best_a = a.copy()
    best_max = linear_convolution(best_a).max()
    eta = 0.3                # initial learning rate
    it = 0

    while time.time() < deadline:
        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = a.copy()
            print(f"[EG] iter {it} new best max={best_max:.6f}")

        grad = max_conv_subgradient(a, conv)

        # multiplicative update (mirror descent on the simplex)
        a_candidate = a * np.exp(-eta * grad)
        a_candidate = simplex_projection(a_candidate, target_sum)
        new_max = linear_convolution(a_candidate).max()

        if new_max < cur_max:
            a = a_candidate
            eta = min(eta * 1.05, 2.0)
        else:
            eta *= 0.5
            if eta < 1e-6:
                a = a + 1e-4 * np.random.randn(len(a))
                a = np.maximum(a, 0.0)
                a = a * (target_sum / a.sum())
                eta = 0.3
        it += 1

    return best_a


# ----------------------------------------------------------------------
# Linear‑programming mixing step: maximise ℓ¹‑mass of g under (f*g) ≤ M
# ----------------------------------------------------------------------
def solve_lp_max_sum(f: np.ndarray, M: float) -> np.ndarray:
    """
    Solve:
        maximise   Σ g_i
        subject to 0 ≤ g_i
                    (f * g)_k ≤ M  for all k = 0 … 2n‑2
    Returns the optimal g (may be None on failure).
    """
    n = f.shape[0]
    rows = 2 * n - 1
    # Build dense matrix A where A[k,i] = f_i if 0 ≤ k-i < n else 0
    A = np.zeros((rows, n), dtype=np.float64)
    for i in range(n):
        A[i:i + n, i] = f
    b = np.full(rows, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)          # maximise Σ g_i  → minimise -Σ g_i
    bounds = [(0, None)] * n
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if not res.success:
        return None
    g = np.maximum(res.x, 0.0)
    return g


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float,
               deadline: float) -> np.ndarray:
    """Fine local optimisation by moving a tiny ε from one index to another."""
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
# Main entry point – respects the overall 1000 s budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # tiny safety margin

    # ------------------------------------------------------------------
    # Problem size (reuse previous best if available)
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        init_global = np.asarray(prev, dtype=float)
    else:
        n = 2000
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # Σa = √(2·n)

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to update the global best
    # ------------------------------------------------------------------
    def consider(candidate: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        cand, cur_max = evaluate_candidate_raw(candidate, target_sum)
        if cand is None:
            return
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – generate a compact but diverse set of seeds
    # ------------------------------------------------------------------
    seeds = []

    # uniform
    seeds.append(np.full(n, 1.0))

    # V‑shapes (distance from edge)
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 8):
            seeds.append(1.0 / np.power(1.0 + beta * dist, p))

    # piecewise edge‑mass
    for outer_frac in [0.04, 0.06]:
        outer_sz = max(1, int(round(outer_frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz <= 0:
            continue
        for outer_mass in [0.65, 0.75]:
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            seeds.append(cand)

    # sinusoid, logistic, exponential decay
    seeds.append(np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1)
    scale = n / 10.0
    seeds.append(1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale)))
    for rate in [0.001, 0.004]:
        seeds.append(np.exp(-rate * np.arange(n)))

    # pure random
    for _ in range(3):
        seeds.append(np.random.rand(n))

    # spectral seeds
    for _ in range(2):
        seeds.append(random_spectral_seq(n))

    # previous best
    if init_global is not None:
        seeds.append(init_global)

    # evaluate all seeds
    for s in seeds:
        consider(s, "seed")

    # ------------------------------------------------------------------
    # Phase 1 – smooth L‑BFGS optimisation with a schedule of β
    # ------------------------------------------------------------------
    betas = [10, 100, 1000, 5000, 20000, 80000, 200000]
    while time.time() < deadline - 250.0:    # keep ~250 s for later phases
        # starting point for this LBFGS run
        if best_seq is not None and random.random() < 0.6:
            start = best_seq + 0.01 * np.random.randn(n) * target_sum / n
        else:
            start = random_spectral_seq(n)
        start = np.maximum(start, 1e-8)

        for beta in betas:
            remaining = deadline - time.time()
            if remaining < 10.0:
                break
            # allocate a modest number of function evaluations
            maxfun = max(30, int(min(200, remaining / 0.02)))
            a_opt, max_opt = run_lbfgs(start, target_sum, beta,
                                       maxfun=maxfun,
                                       deadline=deadline - 5.0)
            if a_opt is not None and max_opt < best_max - 1e-12:
                best_max = max_opt
                best_seq = a_opt.copy()
                print(f"[L‑BFGS β={beta}] new best max={best_max:.6f}")
            start = a_opt if a_opt is not None else start

    # ------------------------------------------------------------------
    # Phase 2 – exponentiated‑gradient descent (full remaining time minus a reserve)
    # ------------------------------------------------------------------
    reserve = 120.0  # seconds saved for LP + final polishing
    if best_seq is not None and time.time() < deadline - reserve:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = exponentiated_gradient_descent(best_seq, target_sum,
                                                  deadline - reserve)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            print(f"[EG] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – LP mixing + short EG polishing (iterated while time allows)
    # ------------------------------------------------------------------
    while time.time() < deadline - 30.0:
        f = best_seq
        conv_f = linear_convolution(f)
        M = conv_f.max()
        g0 = solve_lp_max_sum(f, M)
        if g0 is None or g0.sum() == 0.0:
            break

        # rescale to correct ℓ¹‑norm
        g = g0 * (target_sum / g0.sum())

        improved = False
        for t in [0.05, 0.1, 0.2, 0.3]:
            cand = (1.0 - t) * f + t * g
            cand = simplex_projection(cand, target_sum)
            cand_max = linear_convolution(cand).max()
            if cand_max < best_max - 1e-12:
                best_max = cand_max
                best_seq = cand.copy()
                improved = True
                print(f"[LP‑mix t={t:.2f}] new best max={best_max:.6f}")

        # short EG refinement after a successful mix
        if improved:
            sub_deadline = time.time() + 1.5   # about a second of EG
            best_seq = exponentiated_gradient_descent(best_seq, target_sum, sub_deadline)
            cur_max = linear_convolution(best_seq).max()
            if cur_max < best_max - 1e-12:
                best_max = cur_max
                print(f"[EG after LP] new best max={best_max:.6f}")
        else:
            # if no improvement, exit the LP loop early
            break

    # ------------------------------------------------------------------
    # Phase 4 – tiny hill‑climber refinement (uses whatever time remains)
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final sanity checks and return
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # equals `final_max`
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={len(best_seq)}")
    # expose for possible reuse
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()