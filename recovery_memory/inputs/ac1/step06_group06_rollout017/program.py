"""
Step‑function minimax self‑convolution optimiser.

The objective is to minimise  
    score = 2·n·max(conv(a,a)) / (∑a)²
which, after normalising ∑a = √(2·n), reduces to minimising the
maximum entry of the full self‑convolution.  The algorithm proceeds in
four phases:

1. **Diverse initial families** – generate a collection of candidate
   shapes (uniform, V‑shapes, piece‑wise, sinusoid, logistic,
   random gamma, spectral) and keep the best normalised one.

2. **Iterative LP refinement** – given a current shape *f*, solve a
   linear programme that finds a non‑negative *g* with maximal ℓ¹‑norm
   under the constraint `f * g ≤ M` (where *M* is the current
   convolution maximum).  By convex‑combining `f←(1‑t)·f + t·g` the
   max‑convolution value is driven down.  This is a discrete analogue of
   the “alternating LP” method described in the challenge text.

3. **Soft‑max L‑BFGS polishing** – optimise a smooth log‑sum‑exp surrogate
   of the max‑convolution using the logits of a soft‑max
   parametrisation, guaranteeing non‑negativity and exact ℓ¹‑normalisation.

4. **Final local search** – fast simulated‑annealing mass‑transfer
   moves followed by a tiny hill‑climber finish.

All phases respect the global time budget (default 1000 s) and the best
sequence found is returned as a plain ``list[float]``.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog, minimize

# ----------------------------------------------------------------------
# Convolution utilities (full linear convolution)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full self‑convolution of a real vector using NumPy's direct method."""
    return np.convolve(x, x, mode='full')


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution of two real vectors using real FFT (O(n log n))."""
    n = len(a) + len(b) - 1
    m = 1 << ((n - 1).bit_length())          # next power of two
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Build the convolution matrix A so that (A @ g) = f * g   (full)
# ----------------------------------------------------------------------
def conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Construct the (2·n‑1) × n matrix A with entries
        A[k, j] = f_{k‑j}   if 0 ≤ k‑j < n else 0,
    i.e. (A @ g) equals the full convolution f * g.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    for j in range(n):
        A[j:j + n, j] = f
    return A


# ----------------------------------------------------------------------
# Random spectral seed (approximately flat Fourier magnitude)
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Generate a non‑negative sequence with a flat magnitude spectrum."""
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
# Simulated annealing (mass‑transfer moves)
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """
    Gentle annealing that moves a small amount of mass from a donor index
    to a receiver while updating the convolution incrementally.
    """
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
        donor = np.random.choice(n, p=a / target_sum)
        receiver = np.random.randint(0, n)
        if donor == receiver or a[donor] <= 0:
            continue

        eps = min(base_eps * (T / T0), a[donor] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        # Incremental update of the full convolution
        new_conv = conv.copy()
        new_conv[donor: donor + n] += 2.0 * delta * a
        new_conv[receiver: receiver + n] -= 2.0 * delta * a
        two_delta2 = 2.0 * delta * delta
        if 2 * donor < new_conv.size:
            new_conv[2 * donor] += delta * delta
        if 2 * receiver < new_conv.size:
            new_conv[2 * receiver] += delta * delta
        if donor + receiver < new_conv.size:
            new_conv[donor + receiver] -= two_delta2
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
            a[donor] -= delta
            a[receiver] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Very cheap local optimiser that shifts a tiny ε from one index to another."""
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
# Smooth surrogate of max‑convolution (log‑sum‑exp) and its gradient
# ----------------------------------------------------------------------
def _smooth_obj_and_grad(z: np.ndarray, target_sum: float, beta: float) -> Tuple[float, np.ndarray]:
    """
    Returns (smooth_max, gradient) for the soft‑max parametrisation:
        a = target_sum * softmax(z)
    smooth_max = (1/β)·log∑exp(β·conv(a,a)).
    """
    # soft‑max (numerically stable)
    z_shift = z - np.max(z)
    exp_z = np.exp(z_shift)
    a = target_sum * exp_z / exp_z.sum()

    conv = linear_convolution(a)
    max_c = conv.max()

    # log‑sum‑exp (stable)
    exp_terms = np.exp(beta * (conv - max_c))
    sum_exp = exp_terms.sum()
    smooth_val = max_c + np.log(sum_exp) / beta

    # gradient w.r.t. a
    w = exp_terms / sum_exp                           # soft‑weights over convolution entries
    rev = a[::-1]
    # full convolution rev * w; grab central n entries
    grad_full = fft_convolve(rev, w)
    start = len(a) - 1
    grad_a = 2.0 * grad_full[start:start + len(a)]

    # chain rule through the soft‑max (Jacobian of soft‑max)
    mu = np.dot(grad_a, a) / target_sum
    grad_z = a * (grad_a - mu)
    return float(smooth_val), grad_z.astype(np.float64)


def run_lbfgs(init_a: np.ndarray, target_sum: float, beta: float,
              maxfun: int, deadline: float) -> Tuple[np.ndarray, float]:
    """
    L‑BFGS optimisation of the smooth surrogate with a hard ℓ¹‑norm constraint.
    Returns the optimiser’s final vector and its true convolution maximum.
    """
    eps = 1e-12
    z0 = np.log(np.maximum(init_a, eps))

    def obj(z):
        val, grad = _smooth_obj_and_grad(z, target_sum, beta)
        return val, grad

    options = {"maxfun": maxfun, "ftol": 1e-12}
    # Respect the overall time budget by aborting after maxfun evaluations;
    # the remaining time is just monitored by the outer loop.
    res = minimize(obj, z0, method="L-BFGS-B", jac=True, options=options)

    z_opt = res.x
    exp_z = np.exp(z_opt - np.max(z_opt))
    a_opt = target_sum * exp_z / exp_z.sum()
    max_val = linear_convolution(a_opt).max()
    return a_opt, max_val


# ----------------------------------------------------------------------
# LP‑based improvement (alternating convex programme)
# ----------------------------------------------------------------------
def improve_via_lp(start_seq: np.ndarray, target_sum: float,
                   deadline: float, max_iters: int = 12) -> Tuple[np.ndarray, float]:
    """
    Repeatedly solve the linear programme
        maximise   ∑ g_j
        subject to g_j ≥ 0 , (start * g)_k ≤ M
    where M is the current max‑convolution of ``start``.
    The new candidate is the convex combination (1‑t)·start + t·g
    (with t fixed ≈0.3).  The routine returns the best sequence found.
    """
    n = start_seq.shape[0]
    best_seq = start_seq.copy()
    best_max = linear_convolution(best_seq).max()
    t = 0.3                     # blending weight

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        # current bound
        conv = linear_convolution(best_seq)
        M = conv.max()

        # build the convolution matrix for the constraints
        A = conv_matrix(best_seq)
        b = np.full(2 * n - 1, M, dtype=float)

        # linear programme: maximise sum(g)  <=>  minimise -sum(g)
        res = linprog(c=-np.ones(n), A_ub=A, b_ub=b,
                      bounds=[(0, None)] * n, method='highs')
        if not res.success:
            print("[LP] linprog failed – terminating LP phase")
            break

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 <= 0:
            break

        # scale to the required ℓ¹‑norm
        scaling = target_sum / sum_g0
        g = g0 * scaling

        # convex combination
        new_seq = (1.0 - t) * best_seq + t * g

        # evaluate
        new_max = linear_convolution(new_seq).max()
        if new_max < best_max:
            best_max = new_max
            best_seq = new_seq.copy()
            print(f"[LP] iter {it+1}/{max_iters} new best max={best_max:.6f}")

        # stop if we make essentially no progress
        if M - new_max < 1e-6:
            break

        best_seq = new_seq

    return best_seq, best_max


# ----------------------------------------------------------------------
# Main entry point – orchestrates the whole search within the time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence`` (i.e. the maximal self‑convolution entry after
    ℓ¹‑normalisation).  The function respects the supplied time budget
    and returns the best sequence it managed to find.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # tiny safety margin

    # ------------------------------------------------------------------
    # Determine problem size – reuse a previously discovered sequence
    # if available, otherwise fall back to a comfortable default.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2000
        init_global = None

    target_sum = math.sqrt(2.0 * n)          # required ℓ¹‑norm (Σa = √(2·n))

    # ------------------------------------------------------------------
    # Global best bookkeeping
    # ------------------------------------------------------------------
    best_seq = None
    best_max = float('inf')

    # ------------------------------------------------------------------
    # Helper to normalise, evaluate and possibly update the global best
    # ------------------------------------------------------------------
    def consider(candidate: np.ndarray, label: str) -> None:
        nonlocal best_seq, best_max
        cand = np.maximum(candidate, 0.0)
        total = cand.sum()
        if total <= 0.0:
            return
        cand = cand * (target_sum / total)          # enforce the ℓ¹‑norm
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – cheap analytic / random families
    # ------------------------------------------------------------------
    consider(np.full(n, 1.0), "uniform")

    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)

    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 12):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            consider(cand, f"Vshape p={p} β={beta:.3g}")

    # piece‑wise edges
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
            consider(cand, f"piecewise outer={outer_sz} mass={outer_mass:.2f}")

    # sinusoid
    consider(np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1, "sinusoid")

    # logistic
    scale = n / 10.0
    consider(1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale)), "logistic")

    # random gamma families
    for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
        raw = np.random.gamma(alpha, size=n)
        consider(raw, f"gamma α={alpha}")

    # pure random vectors
    for i in range(3):
        consider(np.random.rand(n), f"rand{i}")

    # a couple of spectral seeds
    for i in range(2):
        consider(random_spectral_seq(n), f"spectral{i}")

    # previous best (if any)
    if init_global is not None:
        consider(init_global, "prev_best")

    # ------------------------------------------------------------------
    # Phase 1 – LP‑based alternating refinement
    # ------------------------------------------------------------------
    # allocate roughly half of the remaining budget to the LP stage,
    # but keep a safety buffer for the final polishing phases.
    remaining = deadline - time.time()
    lp_budget = max(30.0, remaining * 0.45)

    # we try the current global best and a fresh spectral seed
    lp_candidates = []
    if best_seq is not None:
        lp_candidates.append(best_seq.copy())
    lp_candidates.append(random_spectral_seq(n))

    for seed_seq in lp_candidates:
        if time.time() >= deadline - 30.0:
            break
        # give each LP run an equal share of the remaining LP budget
        per = (deadline - time.time() - 30.0) / len(lp_candidates)
        per = min(per, lp_budget / len(lp_candidates))
        seq_lp, max_lp = improve_via_lp(seed_seq, target_sum,
                                        deadline=time.time() + per,
                                        max_iters=12)
        if max_lp < best_max:
            best_max = max_lp
            best_seq = seq_lp.copy()
            print(f"[LP‑global] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – soft‑max L‑BFGS polishing (multiple β values)
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 20.0:
        beta_schedule = [20.0, 80.0, 300.0, 1200.0, 5000.0, 18000.0]
        # conservative budgeting: ~0.02 s per L‑BFGS evaluation (empirical)
        maxfun_per_beta = max(30, int((deadline - time.time() - 20.0) / (0.02 * len(beta_schedule))))
        start = best_seq.copy()
        for beta in beta_schedule:
            if time.time() >= deadline - 20.0:
                break
            a_opt, max_opt = run_lbfgs(start, target_sum, beta,
                                      maxfun=maxfun_per_beta,
                                      deadline=deadline - 5.0)
            if max_opt < best_max:
                best_max = max_opt
                best_seq = a_opt.copy()
                print(f"[L‑BFGS β={beta:.0f}] new best max={best_max:.6f}")
            start = a_opt  # continue from the latest iterate

    # ------------------------------------------------------------------
    # Phase 3 – simulated annealing fine‑tuning
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 10.0:
        best_seq = simulated_annealing(best_seq, target_sum, deadline - 5.0)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max:
            best_max = cur_max
            print(f"[SA‑final] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – tiny hill‑climber refinement
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 2.0:
        best_seq = hill_climb(best_seq, target_sum, deadline)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max:
            best_max = cur_max
            print(f"[HC‑final] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Final sanity projection & reporting
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    # final projection onto the ℓ¹‑simplex (guarantees feasibility)
    # simple Euclidean projection (the sum is already correct, but we
    # keep it for numerical safety)
    total = best_seq.sum()
    if total <= 0:
        best_seq = np.full(n, target_sum / n)
    else:
        best_seq = best_seq * (target_sum / total)

    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # should equal final_max
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={n}")

    # expose the result under the expected global name for future runs
    globals()["height_sequence_1"] = best_seq.tolist()

    return best_seq.tolist()