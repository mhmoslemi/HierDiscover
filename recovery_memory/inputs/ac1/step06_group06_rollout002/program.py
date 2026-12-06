"""
Non‑negative step‑function optimizer – LP + L‑BFGS + annealing.

The optimizer works in three high‑level stages:

1. **Exploration** – generate a handful of diverse seeds (uniform,
   V‑shapes, piecewise, sinusoid, random, spectral) for several
   candidate lengths (≈1000‑2000).  The best seed (smallest maximal
   self‑convolution) is kept.

2. **Alternating linear programming** – given the current sequence f,
   solve a linear program to find g that maximises its ℓ¹‑norm under the
   constraint (f∗g)≤M (with M = max(f∗f)).  After normalising g to the
   required ℓ¹‑norm we mix f←(1‑t)f+t g (t≈0.5).  A few iterations of
   this *LP‑mix* step usually lower the peak of the self‑convolution.

3. **Refinement** – a multi‑stage soft‑max L‑BFGS optimisation of a
   log‑sum‑exp surrogate for the max, followed by a short simulated‑annealing
   mass‑transfer phase and a tiny hill‑climber.  All phases respect the
   global 1000 s budget.

The final sequence is projected onto the simplex {x≥0, Σx=√(2n)} and
returned as a plain Python list.
"""

import time
import math
import random
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.linalg import toeplitz


# ----------------------------------------------------------------------
# Basic convolution utilities (FFT‑based for speed)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear self‑convolution x∗x using a real FFT."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full linear convolution a∗b via real FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Simplex projection (ℓ¹‑norm = s, non‑negative)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {x≥0, Σx = s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    if s == 0:
        return np.zeros_like(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Random “spectral’’ seed (flat magnitude in Fourier domain)
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Generate a non‑negative vector with an approximately flat Fourier magnitude."""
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
# Simulated annealing (mass‑transfer moves) – O(n) updates
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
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

        # choose donor proportional to its mass
        if a.sum() == 0:
            break
        i = np.random.choice(n, p=a / a.sum())
        j = np.random.randint(0, n)
        if i == j or a[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), a[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        # update convolution efficiently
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
# Smooth surrogate (log‑sum‑exp) for L‑BFGS
# ----------------------------------------------------------------------
def _smooth_obj_and_grad(z: np.ndarray, target_sum: float, beta: float) -> Tuple[float, np.ndarray]:
    """Return (smooth_max, gradient) for a = target_sum·softmax(z)."""
    z_shift = z - np.max(z)
    exp_z = np.exp(z_shift)
    a = target_sum * exp_z / exp_z.sum()

    conv = linear_convolution(a)
    max_c = conv.max()
    # stable log‑sum‑exp
    exp_terms = np.exp(beta * (conv - max_c))
    sum_exp = exp_terms.sum()
    smooth_val = max_c + np.log(sum_exp) / beta

    # gradient w.r.t. a
    w = exp_terms / sum_exp
    rev = a[::-1]
    grad_a = 2.0 * fft_convolve(rev, w)[len(a) - 1 : len(a) - 1 + len(a)]

    # softmax Jacobian chain rule
    mu = np.dot(grad_a, a) / target_sum
    grad_z = a * (grad_a - mu)
    return float(smooth_val), grad_z.astype(np.float64)


def run_lbfgs(init_a: np.ndarray, target_sum: float, beta: float,
              maxfun: int, deadline: float) -> Tuple[np.ndarray, float]:
    """Run L‑BFGS on the smooth surrogate (softmax parametrisation)."""
    eps = 1e-12
    z0 = np.log(np.maximum(init_a, eps))

    def obj(z):
        return _smooth_obj_and_grad(z, target_sum, beta)

    # honor deadline by limiting iterations indirectly
    opts = {"maxfun": maxfun, "maxiter": maxfun, "ftol": 1e-12}
    res = minimize(obj, z0, method="L-BFGS-B", jac=True, options=opts)

    if not res.success:
        return init_a, linear_convolution(init_a).max()

    z_opt = res.x
    exp_z = np.exp(z_opt - np.max(z_opt))
    a_opt = target_sum * exp_z / exp_z.sum()
    max_opt = linear_convolution(a_opt).max()
    return a_opt, max_opt


# ----------------------------------------------------------------------
# Build convolution constraint matrix for a fixed f:
# each row i contains f_j where j contributes to (f∗g)[i].
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    n = f.shape[0]
    col = np.concatenate([f, np.zeros(n - 1)])
    row = np.concatenate([np.array([f[0]]), np.zeros(n - 1)])
    return toeplitz(col, row)   # shape (2n‑1, n)


# ----------------------------------------------------------------------
# One LP‑mix iteration: maximise Σg subject to (f∗g) ≤ M, then mix.
# ----------------------------------------------------------------------
def lp_mix_step(f: np.ndarray, target_sum: float, t: float,
                deadline: float) -> Tuple[np.ndarray, float, bool]:
    """
    Perform a single LP‑mix step.
    Returns (new_f, new_max, improved_flag).
    """
    n = f.shape[0]
    M = linear_convolution(f).max()
    A = build_conv_matrix(f)               # (2n‑1) × n
    b = np.full(2 * n - 1, M)
    c = -np.ones(n)                        # maximise Σg ⇔ minimise –Σg
    bounds = [(0, None)] * n

    # solve LP
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                  method='highs', options={'presolve': True, 'time_limit': max(1, deadline - time.time())})
    if not res.success:
        return f, M, False

    g = res.x
    total_g = g.sum()
    if total_g <= 0:
        return f, M, False
    g = g * (target_sum / total_g)          # rescale to required ℓ¹‑norm

    # convex combination
    f_new = (1.0 - t) * f + t * g
    new_max = linear_convolution(f_new).max()
    improved = new_max < M - 1e-12
    return f_new, new_max, improved


# ----------------------------------------------------------------------
# Global helper: evaluate a raw candidate (normalise then compute max).
# ----------------------------------------------------------------------
def _evaluate_candidate_raw(cand_raw: np.ndarray, n: int,
                            best_max_ref: List[float],
                            best_seq_ref: List[np.ndarray],
                            label: str) -> None:
    # normalise to required ℓ¹‑norm √(2n)
    target_sum = math.sqrt(2.0 * n)
    cand = np.maximum(cand_raw, 0.0)
    total = cand.sum()
    if total == 0.0:
        return
    cand = cand * (target_sum / total)
    cur_max = linear_convolution(cand).max()
    if cur_max < best_max_ref[0]:
        best_max_ref[0] = cur_max
        best_seq_ref[0] = cand.copy()
        print(f"[{label}] new best max={cur_max:.6f}")


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin for the caller

    # ------------------------------------------------------------------
    # Problem size – try a few candidate lengths and keep the best.
    # ------------------------------------------------------------------
    length_candidates = [1024, 1536, 1920]   # modest sizes for LP speed
    global_best_seq = None
    global_best_max = np.inf
    chosen_n = None

    for n in length_candidates:
        if time.time() >= deadline:
            break

        target_sum = math.sqrt(2.0 * n)

        # holder for best seq for this n
        best_seq_n = None
        best_max_n = np.inf

        # simple wrappers for passing by reference
        max_ref = [best_max_n]
        seq_ref = [best_seq_n]

        # ------------------------------------------------------------------
        # Phase 0 – diverse analytic / random seeds (cheap)
        # ------------------------------------------------------------------
        _evaluate_candidate_raw(np.full(n, 1.0), n, max_ref, seq_ref, "uniform")

        # V‑shapes
        idx = np.arange(n)
        dist = np.minimum(idx, n - 1 - idx)
        for p in (0.5, 1.0, 1.5, 2.0):
            for beta in np.logspace(-3, 1.5, 8):
                cand = 1.0 / np.power(1.0 + beta * dist, p)
                _evaluate_candidate_raw(cand, n, max_ref, seq_ref,
                                        f"Vshape p={p} β={beta:.3g}")

        # Piecewise edges
        for outer_frac in [0.02, 0.04, 0.06]:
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
                _evaluate_candidate_raw(cand, n, max_ref, seq_ref,
                                        f"piecewise outer={outer_sz} mass={outer_mass:.2f}")

        # sinusoid
        cand = np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1
        _evaluate_candidate_raw(cand, n, max_ref, seq_ref, "sinusoid")

        # logistic
        scale = n / 10.0
        cand = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
        _evaluate_candidate_raw(cand, n, max_ref, seq_ref, "logistic")

        # random gamma
        for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
            raw = np.random.gamma(alpha, size=n)
            _evaluate_candidate_raw(raw, n, max_ref, seq_ref, f"gamma α={alpha}")

        # pure random
        for i in range(3):
            _evaluate_candidate_raw(np.random.rand(n), n, max_ref, seq_ref, f"rand{i}")

        # spectral seeds
        for i in range(2):
            _evaluate_candidate_raw(random_spectral_seq(n), n, max_ref, seq_ref,
                                    f"spectral{i}")

        # previous global best (if available)
        if "height_sequence_1" in globals():
            prev = np.asarray(globals()["height_sequence_1"], dtype=float)
            if prev.size == n:
                _evaluate_candidate_raw(prev, n, max_ref, seq_ref, "prev_best")

        # Save the best for this length
        best_seq_n = seq_ref[0]
        best_max_n = max_ref[0]

        # ------------------------------------------------------------------
        # Phase 1 – a few LP‑mix iterations (fast, usually improve).
        # ------------------------------------------------------------------
        if best_seq_n is not None:
            f = best_seq_n.copy()
            # up to 6 LP‑mix steps or until time runs out
            for step in range(6):
                if time.time() >= deadline - 30.0:
                    break
                f, new_max, improved = lp_mix_step(
                    f, target_sum, t=0.5, deadline=deadline)
                if improved:
                    print(f"[LP‑mix n={n} step={step}] new max={new_max:.6f}")
                # early stop if no progress
                if not improved:
                    break
            best_seq_n = f
            best_max_n = linear_convolution(best_seq_n).max()

        # ------------------------------------------------------------------
        # Phase 2 – soft‑max L‑BFGS refinement
        # ------------------------------------------------------------------
        if best_seq_n is not None:
            # allocate time roughly half of the remaining budget for L‑BFGS
            remaining = deadline - time.time()
            if remaining > 15.0:
                # schedule increasing β values
                betas = [10.0, 50.0, 200.0, 1000.0, 5000.0, 15000.0, 30000.0]
                # budget for function evaluations (rough estimate)
                maxfun_total = max(200, int(remaining / 0.025))
                maxfun_per = max(30, maxfun_total // len(betas))
                a_cur = best_seq_n
                for beta in betas:
                    if time.time() >= deadline - 15.0:
                        break
                    a_opt, cur_max = run_lbfgs(a_cur, target_sum, beta,
                                               maxfun=maxfun_per,
                                               deadline=deadline - 5.0)
                    if cur_max < best_max_n - 1e-12:
                        best_max_n = cur_max
                        best_seq_n = a_opt.copy()
                        print(f"[L‑BFGS n={n} β={beta}] new best max={best_max_n:.6f}")
                    a_cur = a_opt
        # ------------------------------------------------------------------
        # Phase 3 – annealing + hill‑climb (short, final polishing)
        # ------------------------------------------------------------------
        if best_seq_n is not None:
            if time.time() < deadline - 5.0:
                best_seq_n = simplex_projection(best_seq_n,
                                                target_sum)
                best_seq_n = simulated_annealing(best_seq_n,
                                                target_sum,
                                                deadline)
                best_seq_n = simplex_projection(best_seq_n,
                                                target_sum)
                best_seq_n = hill_climb(best_seq_n,
                                        target_sum,
                                        deadline)

            final_max = linear_convolution(best_seq_n).max()
            if final_max < global_best_max:
                global_best_max = final_max
                global_best_seq = best_seq_n.copy()
                chosen_n = n
                print(f"[GLOBAL] new overall best max={global_best_max:.6f} (n={n})")

    # ------------------------------------------------------------------
    # Fallback – if nothing succeeded, fall back to uniform.
    # ------------------------------------------------------------------
    if global_best_seq is None:
        n = 1500
        target_sum = math.sqrt(2.0 * n)
        global_best_seq = np.full(n, target_sum / n)

    # ------------------------------------------------------------------
    # Final projection onto the simplex (ensures exact ℓ¹‑norm)
    # ------------------------------------------------------------------
    n = global_best_seq.shape[0]
    target_sum = math.sqrt(2.0 * n)
    global_best_seq = simplex_projection(global_best_seq, target_sum)

    # ------------------------------------------------------------------
    # Report final statistics
    # ------------------------------------------------------------------
    final_max = linear_convolution(global_best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={n}"
    )

    # expose the best sequence as a global variable for the next run
    globals()["height_sequence_1"] = global_best_seq.tolist()

    return global_best_seq.tolist()