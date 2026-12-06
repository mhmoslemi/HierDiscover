"""
A hybrid search for the step‑function with the smallest
evaluate_sequence score.

The algorithm consists of three phases:

1. **Broad enumeration** – a variety of analytic families
   (uniform, V‑shapes, exponential‑decay, cosine‑bell,
   piecewise‑constant, random Dirichlet draws) are generated,
   normalised to the required ℓ¹‑norm and the best one is kept.

2. **LP‑based alternating optimisation** – starting from a
   candidate f, we repeatedly solve a linear programme
   (maximise ∑g_i subject to (f∗g)(k) ≤ M for all k,
   g_i ≥ 0) where M = max(f∗f). The solution g is rescaled to the
   correct ℓ¹‑norm and mixed with f (f←(1‑t)f+t g).  This step
   drives the maximum self‑convolution down and is repeated
   several times from many random starts until the time budget
   is exhausted.

3. **Final refinement** – a cheap hill‑climber that moves a
   tiny amount of mass between two positions while staying on the
   simplex, accepting any improvement.

All updates respect the simplex {x≥0, Σx = √(2·n)}.
The routine respects the supplied time budget (default 1000 s) and
returns the best sequence discovered.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                # descending order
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
# Fast linear convolution via FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution x∗x using a real FFT."""
    n = x.shape[0]
    m = 2 * n                       # zero‑padding length (power of two not required)
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Normalise a raw vector so that its ℓ¹‑norm equals target_sum.
# ----------------------------------------------------------------------
def normalise_to_sum(vec: np.ndarray, target_sum: float) -> np.ndarray:
    tot = vec.sum()
    if tot == 0:
        return np.zeros_like(vec)
    return vec * (target_sum / tot)


# ----------------------------------------------------------------------
# Evaluate the score of a (already normalised) sequence.
# The value equals evaluate_sequence(seq) because Σa = √(2·n).
# ----------------------------------------------------------------------
def score_of(seq: np.ndarray) -> float:
    n = seq.shape[0]
    conv = linear_convolution(seq)
    max_val = conv.max()
    s = seq.sum()
    if s == 0.0:
        return np.inf
    return 2.0 * n * max_val / (s * s)


# ----------------------------------------------------------------------
# Build the constraint matrix A for the LP:
#   (f ∗ g)(k) = Σ_i f_i g_{k-i} ≤ M   for all k = 0,…,2n‑2 .
# A has shape (2n‑1, n) and rows correspond to k, columns to g_j.
# ----------------------------------------------------------------------
def build_constraint_matrix(f: np.ndarray) -> np.ndarray:
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    for j in range(n):
        A[j:j + n, j] = f
    return A


# ----------------------------------------------------------------------
# One LP‑driven optimisation run.
# Returns the best sequence found during the run and its score.
# ----------------------------------------------------------------------
def lp_optimize(start_seq: np.ndarray,
                target_sum: float,
                deadline: float,
                max_iters: int = 30,
                mix_factor: float = 0.5) -> tuple[np.ndarray, float]:
    """Projected alternating optimisation based on a linear programme."""
    n = start_seq.shape[0]
    f = simplex_projection(start_seq, target_sum).copy()
    best_seq = f.copy()
    best_score = score_of(f)

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1

        # current bound M
        conv = linear_convolution(f)
        M = conv.max()

        # linear programme: maximise Σ g_i  subject to (f∗g) ≤ M, g≥0
        A = build_constraint_matrix(f)
        b = np.full(2 * n - 1, M, dtype=float)
        c = -np.ones(n)                     # maximise sum → minimise –sum
        bounds = [(0, None) for _ in range(n)]

        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                      method='highs', options={'presolve': True})

        if not res.success:
            # LP failed – abort this run
            break

        g = res.x
        sum_g = g.sum()
        if sum_g == 0.0:
            break
        scale = target_sum / sum_g
        g *= scale

        # convex combination and projection back to simplex
        f = (1.0 - mix_factor) * f + mix_factor * g
        f = simplex_projection(f, target_sum)

        # evaluate
        cur_score = score_of(f)
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = f.copy()
            print(f"[LP] iter {it:02d} – new local best = {best_score:.6f}")

        # also test the monotone decreasing rearrangement (often helpful)
        f_desc = np.sort(f)[::-1]
        cur_desc = score_of(f_desc)
        if cur_desc < best_score - 1e-12:
            best_score = cur_desc
            best_seq = f_desc.copy()
            print(f"[LP] iter {it:02d} – new local best (sorted) = {best_score:.6f}")

    return best_seq, best_score


# ----------------------------------------------------------------------
# Tiny mass‑transfer hill‑climber
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
    """Mass‑transfer hill climbing on the simplex."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_score = score_of(best_seq)

    eps = 0.001 * target_sum / n   # typical transfer size

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_score = score_of(cand)
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = cand
            print(f"[HC] new best = {best_score:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: float = 1000.0,
                     **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence discovered.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # reserve a small safety margin for the final return
    deadline = start_time + budget_s - 0.5

    # ------------------------------------------------------------
    # Problem size
    # ------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2000                         # default length
        init_global = None

    target_sum = math.sqrt(2.0 * n)      # required ℓ¹‑norm

    # ------------------------------------------------------------
    # Containers for the overall best solution
    # ------------------------------------------------------------
    best_seq = None
    best_score = np.inf

    # Helper to try a raw candidate (will be normalised)
    def evaluate_and_update(raw_vec: np.ndarray, label: str) -> None:
        nonlocal best_seq, best_score
        cand = normalise_to_sum(raw_vec, target_sum)
        cur = score_of(cand)
        if cur < best_score - 1e-12:
            best_score = cur
            best_seq = cand.copy()
            print(f"[{label}] score = {cur:.6f}")

    # ------------------------------------------------------------
    # Phase 0 – broad families (analytical / random)
    # ------------------------------------------------------------
    # 0.1 Uniform
    evaluate_and_update(np.full(n, 1.0), "uniform")

    # 0.2 Symmetric V‑shapes a_i = 1/(1+β·dist)^p
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    betas = np.logspace(-3, 1.0, 30)
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            evaluate_and_update(cand, f"Vshape p={p} β={beta:.4f}")

    # 0.3 Exponential‑decay centred at the middle
    centre_dist = np.abs(np.arange(n) - (n - 1) / 2.0)
    for beta in np.logspace(-3, 0.0, 25):
        cand = np.exp(-beta * centre_dist)
        evaluate_and_update(cand, f"exp_decay β={beta:.4f}")

    # 0.4 Cosine bell (raised cosine, non‑negative)
    for width in (0.5, 0.6, 0.8, 1.0):
        x = (np.arange(n) - (n - 1) / 2.0) / (width * (n - 1) / 2.0)
        cand = np.clip(0.5 * (1.0 + np.cos(np.pi * np.clip(x, -1, 1))), 0, None)
        evaluate_and_update(cand, f"cosine width={width}")

    # 0.5 Piecewise constant outer/inner blocks
    outer_fracs = [0.02, 0.04, 0.06, 0.08, 0.12]
    outer_masses = [0.5, 0.6, 0.7, 0.8, 0.9]
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for mass in outer_masses:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            evaluate_and_update(cand, f"piecewise outer={outer_sz} mass={mass:.2f}")

    # 0.6 Symmetric Dirichlet / Gamma draws
    for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
        raw = np.random.gamma(alpha, size=n)
        sym = (raw + raw[::-1]) * 0.5
        evaluate_and_update(sym, f"gamma α={alpha}")

    # 0.7 Pure random vectors
    for i in range(12):
        evaluate_and_update(np.random.rand(n), f"rand{i}")

    # 0.8 Include the previous global best if we have one
    if init_global is not None:
        evaluate_and_update(init_global, "prev_global")

    # ------------------------------------------------------------
    # Phase 1 – LP‑based alternating optimisation
    # ------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 30.0:  # keep time for final refinement
            break

        # pick a start point: jittered best or fresh random draw
        if best_seq is not None and random.random() < 0.35:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.1, 0.3, 0.6, 1.0, 2.0])
            start = np.random.gamma(shape, size=n)

        start = simplex_projection(start, target_sum)

        slice_deadline = time.time() + min(20.0, remaining - 8.0)

        local_seq, local_score = lp_optimize(start,
                                             target_sum,
                                             slice_deadline,
                                             max_iters=20,
                                             mix_factor=0.5)

        if local_score < best_score - 1e-12:
            best_score = local_score
            best_seq = local_seq.copy()
            print(f"[LP run] new global best = {best_score:.6f}")

        # also test the sorted version of that run
        seq_desc = np.sort(local_seq)[::-1]
        desc_score = score_of(seq_desc)
        if desc_score < best_score - 1e-12:
            best_score = desc_score
            best_seq = seq_desc.copy()
            print(f"[LP run] new global best (sorted) = {best_score:.6f}")

    # ------------------------------------------------------------
    # Phase 2 – cheap hill‑climbing refinement
    # ------------------------------------------------------------
    if best_seq is not None:
        final_seq = hill_climb(best_seq, target_sum, deadline)
        final_score = score_of(final_seq)
        if final_score < best_score - 1e-12:
            best_seq = final_seq
            best_score = final_score
            print(f"[HC final] new global best = {best_score:.6f}")

    # ------------------------------------------------------------
    # Return the best sequence (plain Python list)
    # ------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    # final projection to eliminate any tiny numerical drift
    best_seq = simplex_projection(best_seq, target_sum)

    print(f"Search finished – best score = {best_score:.6f} – length = {n}")
    return best_seq.tolist()