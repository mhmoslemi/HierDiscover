"""
Improved step‑function optimizer using a linear‑programming refinement.

The algorithm works in three stages:

1.  Scan a large collection of analytic families (uniform, exponentials,
    power‑laws, symmetric blocks, U‑shapes, random draws, …) and keep the
    best candidate after normalising the sum to √(2 n).

2.  Iterate a simple LP‑based Frank–Wolfe step:
        given a current sequence f, compute M = max(f*f).
        maximise Σ g_i   subject to   f * g ≤ M,   g ≥ 0.
    The LP is solved with SciPy’s HiGHS solver (sparse matrix).  The
    solution g is rescaled to the required total mass and mixed back
    into f with a decreasing step‑size t.  This step reliably reduces
    the max‑convolution value.

3.  Finish with a cheap random hill‑climber that moves a tiny amount of
    mass between two positions whenever it improves the max‑convolution.

The routine respects the 1000 s budget, prints progress and finally
stores the best sequence in the global variable `height_sequence_1`.
"""

import math
import random
import time

import numpy as np
from numpy.fft import rfft, irfft

# SciPy is used for the linear program; if unavailable we fall back to the
# previous gradient‑descent code (already present in the environment).
try:
    from scipy import sparse
    from scipy.optimize import linprog
    SCIPY_AVAILABLE = True
except Exception:                     # pragma: no cover
    SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σ x = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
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
    else:            # all entries are zero
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast convolution (full linear convolution) using FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2·len(x)−1)."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast score = max of the convolution (the objective after normalisation)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max(conv) after assuming the sequence already has the correct sum."""
    s = np.sum(seq)
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Analytic families (the same families used in the previous solution)
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield (candidate_vector, label) pairs for a given length n."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential decreasing / increasing
    for r in np.linspace(0.4, 0.99, 12):
        yield np.power(r, np.arange(n)), f"exp_dec r={r:.3f}"
        yield np.power(r, np.arange(n)[::-1]), f"exp_inc r={r:.3f}"

    # 3. Power‑law decreasing / increasing
    for p in np.linspace(0.6, 2.5, 10):
        y = 1.0 / np.power(np.arange(1, n + 1), p)
        yield y, f"pow_dec p={p:.2f}"
        yield y[::-1], f"pow_inc p={p:.2f}"

    # 4. Symmetric high‑mass blocks at both ends
    for frac in [0.02, 0.05, 0.08, 0.12]:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz < 0:
            continue
        for mass in [0.5, 0.65, 0.8]:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / max(1, inner_sz)
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            yield cand, f"sym_piece outer={outer_sz} mass={mass:.2f}"

    # 5. Single‑side heavy block
    for frac in [0.02, 0.05, 0.1, 0.15]:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - outer_sz
        for mass in [0.5, 0.7, 0.9]:
            outer_val = mass * target_sum / outer_sz
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            yield cand, f"piecewise outer={outer_sz} mass={mass:.2f}"

    # 6. Distance‑to‑centre powers (U‑shaped)
    mid = (n - 1) / 2.0
    dist = np.abs(np.arange(n) - mid)
    for p in [0.5, 1.0, 2.0, 3.0]:
        cand = (dist + 1e-9) ** p
        yield cand, f"dist_pow p={p:.1f}"

    # 7. Exponential of distance (strongly U‑shaped)
    for a in [0.01, 0.03, 0.05, 0.07]:
        cand = np.exp(a * dist)
        yield cand, f"exp_dist a={a:.2f}"

    # 8. Symmetric exponential tails
    for r in [0.4, 0.5, 0.6, 0.7]:
        cand = np.power(r, np.arange(n)) + np.power(r, np.arange(n)[::-1])
        yield cand, f"sym_exp_tails r={r:.2f}"

    # 9. Half‑sine and parabola
    i = np.arange(n)
    sin_cand = np.sin(np.pi * (i + 0.5) / n)
    yield sin_cand, "half_sine"
    yield sin_cand[::-1], "half_sine_rev"

    parab = 1.0 - ((2 * i / (n - 1) - 1) ** 2)
    parab = np.maximum(parab, 0.0)
    yield parab, "parabola"
    yield parab[::-1], "parabola_rev"

    # 10. Random draws for diversity
    for _ in range(6):
        yield np.random.rand(n), f"rand{_}"
    for alpha in [0.2, 0.5, 1.0, 2.0]:
        yield np.random.gamma(alpha, size=n), f"gamma α={alpha}"

    # 11. Previous global best (if available)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Build the convolution matrix A such that (A @ g) = f * g (full linear conv)
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> sparse.csr_matrix:
    """
    Build a sparse matrix A of shape (2·n−1, n) with A @ g = f * g.
    Each diagonal d (0 ≤ d < n) contains the constant value f[d].
    """
    n = f.shape[0]
    # constant value on each diagonal → repeat the scalar n times
    diag_data = [np.full(n, f[d]) for d in range(n)]   # each list entry = one diagonal
    offsets = list(range(n))                           # offsets 0 … n‑1
    A = sparse.diags(diag_data, offsets, shape=(2 * n - 1, n), format='csc')
    return A


# ----------------------------------------------------------------------
# LP refinement step (Frank–Wolfe style)
# ----------------------------------------------------------------------
def lp_refine_step(f: np.ndarray, target_sum: float, t: float):
    """
    Perform a single LP refinement:
        max Σ g_i  s.t.  f * g ≤ M,  g ≥ 0
    where M = max(f*f).  The solution g is rescaled to have total mass
    `target_sum` and mixed back into f with mixing weight t.
    Returns the new sequence (projected onto the simplex) and the new
    max‑convolution value.
    """
    n = f.shape[0]

    # 1) compute current bound M
    conv_f = linear_convolution(f)
    M = conv_f.max()

    # 2) build the convolution matrix (sparse)
    A = build_conv_matrix(f)

    # 3) linear program – maximise sum(g)  ⇔ minimise –sum(g)
    c = -np.ones(n)                     # minimise -Σ g_i
    b_ub = np.full(A.shape[0], M)      # RHS = M for each convolution index
    bounds = [(0, None)] * n

    # Solve
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if not res.success:
        # If the LP is unbounded (possible when some f_i == 0) we fall back
        # to a tiny perturbation of f to make it strictly positive.
        # This situation is rare; returning the original f is safe.
        return f, M

    g_opt = res.x
    sum_g = g_opt.sum()
    if sum_g <= 1e-12:
        return f, M

    # 4) rescale to the required total mass
    g_norm = g_opt * (target_sum / sum_g)

    # 5) convex combination
    f_new = (1.0 - t) * f + t * g_norm

    # 6) final projection onto the simplex (numerical drift)
    f_new = simplex_projection(f_new, target_sum)

    # 7) compute new max‑convolution
    new_max = linear_convolution(f_new).max()
    return f_new, new_max


# ----------------------------------------------------------------------
# Cheap random hill‑climber (mass transfer)
# ----------------------------------------------------------------------
def hill_climber(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Randomly move a tiny amount of mass between two positions if it improves the score."""
    n = seq.shape[0]
    best = seq.copy()
    best_val = fast_score(best)
    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] <= 0.0:
            continue
        eps = min(0.001 * target_sum / n, 0.5 * best[i])
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = simplex_projection(cand, target_sum)
        cur = fast_score(cand)
        if cur < best_val - 1e-12:
            best_val = cur
            best = cand
            print(f"[HC] new best max = {best_val:.6f}")
    return best


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget (default 1000 s)
    and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # safety margin

    # --------------------------------------------------------------
    # Choose length n (reuse previous best if present, else 1800)
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        n = len(globals()["height_sequence_1"])
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        print(f"Re‑using previous sequence of length {n}")
    else:
        n = 1800
        init_seq = np.random.rand(n)
        print(f"Starting from a fresh random sequence of length {n}")

    target_sum = math.sqrt(2.0 * n)

    # --------------------------------------------------------------
    # Phase 1 – exhaustive scan of analytic families
    # --------------------------------------------------------------
    best_seq = simplex_projection(np.clip(init_seq, 0.0, 1000.0), target_sum)
    best_val = fast_score(best_seq)
    print(f"[Phase 1] initial fast score = {best_val:.6f}")

    print("[Phase 1] scanning analytic families")
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= deadline - 5.0:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        sc = fast_score(cand)
        if sc < best_val - 1e-12:
            best_val = sc
            best_seq = cand.copy()
            print(f"[{label}] improved fast score = {sc:.6f}")

    # --------------------------------------------------------------
    # Phase 2 – LP refinement (Frank–Wolfe style)
    # --------------------------------------------------------------
    if SCIPY_AVAILABLE:
        print("[Phase 2] LP refinement")
        t0 = 0.6                     # first mixing weight
        it = 0
        while time.time() < deadline - 6.0 and it < 30:
            it += 1
            # guarantee strict positivity (prevents unbounded LP)
            eps = 1e-12 * target_sum / n
            f_pos = np.maximum(best_seq, eps)
            f_pos = simplex_projection(f_pos, target_sum)

            # gradually shrink the mixing weight
            t = max(0.05, t0 * (0.85 ** (it - 1)))

            new_seq, new_max = lp_refine_step(f_pos, target_sum, t)

            new_val = fast_score(new_seq)
            if new_val < best_val - 1e-12:
                best_val = new_val
                best_seq = new_seq.copy()
                print(f"[LP iter {it:2d}] improved max = {new_val:.6f} (t={t:.3f})")
            else:
                # if no progress, slightly increase mixing weight to escape plateaus
                t0 = min(0.9, t0 * 1.05)
    else:
        print("[Phase 2] SciPy not available – skipping LP refinement")

    # --------------------------------------------------------------
    # Phase 3 – cheap hill climbing to polish the result
    # --------------------------------------------------------------
    print("[Phase 3] hill climbing")
    best_seq = hill_climber(best_seq, target_sum, deadline)

    # --------------------------------------------------------------
    # Final safety projection & evaluation
    # --------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    best_seq = np.clip(best_seq, 0.0, 1000.0)

    try:
        true_score = evaluate_sequence(best_seq.tolist())
    except Exception as e:                     # pragma: no cover
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", e)

    print("\n=== Search finished ===")
    print(f"Best fast score  = {fast_score(best_seq):.6f}")
    print(f"True eval score  = {true_score}")
    print(f"Sequence length  = {n}")

    # store for possible reuse in a later run
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()