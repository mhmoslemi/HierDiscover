"""
Hybrid optimizer for the max‑convolution objective.

The score 2·n·max(conv(a,a)) / (sum(a)²) is scale‑invariant, so we keep
the coefficients on the probability simplex (sum=1, a_i≥0).  The algorithm
has two stages for a fixed length ``n``:

1. **LP‑driven mixing** – for the current peak  M = max(conv(a,a)) we solve
   the linear program

        maximise   1ᵀg
        subject to  a∗g ≤ M ,  g ≥ 0 .

   The solution g has a larger ℓ₁‑norm than a, which gives a chance to
   lower the peak when g is mixed back into a.  We rescale g to the simplex,
   try a few convex‑combination factors ``t`` and keep the first mix that
   strictly reduces the peak.  Repeating this step quickly drives the
   max‑convolution down.

2. **Fine‑grained projected sub‑gradient refinement** – after the LP
   phase we perform many iterations of a sub‑gradient method that uses
   *all* near‑maximal convolution entries (not only the single worst one)
   to compute a smoother descent direction.  Momentum and occasional random
   kicks help to escape flat regions.

The routine runs several random restarts (bounded by the global time
budget) for the lengths 2000 and 3000, keeps the best sequence found and
finally returns it as a plain Python list.  The final score is obtained
by calling the provided ``evaluate_sequence`` function.
"""

import time
import numpy as np

# ----------------------------------------------------------------------
# Optional SciPy import (used for the linear programmes)
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    _SCIPY_AVAILABLE = True
except Exception:               # pragma: no cover – SciPy may be missing
    _SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v: np.ndarray) -> np.ndarray:
    """Project vector v onto the simplex {x | x_i ≥ 0, Σ x_i = 1}."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    rho = np.where(u - cssv / ind > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Convolution utilities (fast enough for n ≲ 3000)
# ----------------------------------------------------------------------
def _full_conv(a: np.ndarray) -> np.ndarray:
    """Full linear convolution a*a (real output)."""
    return np.convolve(a, a)


def _max_conv(a: np.ndarray) -> float:
    """Maximum entry of the full self‑convolution."""
    return _full_conv(a).max()


# ----------------------------------------------------------------------
# Multi‑active sub‑gradient (all entries near the maximum)
# ----------------------------------------------------------------------
def _subgrad_multi(a: np.ndarray, conv: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """
    Sub‑gradient of the max‑convolution term.
    All indices whose convolution value is within ``eps`` relative distance
    from the maximum are treated as active.
    """
    n = a.shape[0]
    maxc = conv.max()
    active = np.where(conv >= maxc * (1.0 - eps))[0]
    grad = np.zeros_like(a)
    idx = np.arange(n)
    for k in active:
        j = k - idx
        mask = (j >= 0) & (j < n)
        grad[mask] += 2.0 * a[j[mask]]
    if active.size:
        grad /= float(active.size)
    return grad


# ----------------------------------------------------------------------
# Projected sub‑gradient refinement (with momentum)
# ----------------------------------------------------------------------
def _refine_subgradient(a: np.ndarray, deadline: float,
                        max_iters: int = 20000) -> tuple[np.ndarray, float]:
    """
    Fast projected sub‑gradient descent using the multi‑active gradient.
    Returns the best sequence seen and its cheap score (2·n·max(conv)).
    """
    n = a.shape[0]
    best = a.copy()
    best_score = 2.0 * n * _max_conv(a)

    momentum = np.zeros_like(a)
    beta = 0.9               # momentum factor
    eta0 = 0.5               # initial step size
    stagnation = 0
    patience = 2000

    it = 0
    while time.time() < deadline and it < max_iters:
        conv = _full_conv(a)
        maxc = conv.max()
        score = 2.0 * n * maxc

        if score < best_score:
            best_score = score
            best = a.copy()
            stagnation = 0
        else:
            stagnation += 1

        # gradient from all near‑max entries
        g = _subgrad_multi(a, conv, eps=1e-4)

        # momentum update
        momentum = beta * momentum + (1.0 - beta) * g

        # diminishing step size
        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * momentum
        a_next = _simplex_projection(a_next)

        a = a_next
        it += 1

        if stagnation >= patience:
            # small random perturbation to jump out of flat regions
            delta = 0.02 * (np.random.rand(n) - 0.5)
            a = _simplex_projection(a + delta)
            stagnation = 0

    return best, best_score


# ----------------------------------------------------------------------
# Linear‑programming step (maximise ℓ₁‑norm under a∗g ≤ M)
# ----------------------------------------------------------------------
def _lp_step(a: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   maximise 1ᵀg   s.t.   a∗g ≤ M , g ≥ 0.
    Returns the optimal g (not yet normalised) or ``None`` on failure.
    """
    if not _SCIPY_AVAILABLE:                # pragma: no cover
        return None

    n = a.shape[0]
    m = 2 * n - 1

    # Build the convolution matrix A (size m × n)
    # Row k contains a[i] whenever a[i] participates in (a∗g)[k].
    A = np.zeros((m, n), dtype=float)
    for i in range(n):
        A[i:i + n, i] = a[i]

    c = -np.ones(n, dtype=float)            # minimise –∑g  ⇔ maximise ∑g
    b = M * np.ones(m, dtype=float)

    res = linprog(c, A_ub=A, b_ub=b,
                  bounds=[(0, None)] * n,
                  method='highs',
                  options={'presolve': True})
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
# Hybrid optimisation for a fixed length
# ----------------------------------------------------------------------
def _optimise_length_hybrid(n: int, deadline: float) -> tuple[np.ndarray, float]:
    """
    Perform several random restarts of the LP‑mixing + sub‑gradient pipeline.
    Returns the best sequence and its official evaluation score.
    """
    global_best_seq = None
    global_best_score = float('inf')
    restart = 0

    while time.time() < deadline and restart < 12:
        # --------------------------------------------------------------
        # 1️⃣  Initialise a point on the simplex
        # --------------------------------------------------------------
        if restart == 0 and 'height_sequence_1' in globals():
            init = np.array(height_sequence_1, dtype=float)
            if init.size != n:
                init = np.random.rand(n)
        else:
            init = np.random.rand(n)
        a = init / init.sum()

        # --------------------------------------------------------------
        # 2️⃣  LP‑driven mixing phase
        # --------------------------------------------------------------
        lp_iter = 0
        while time.time() < deadline and lp_iter < 15:
            M = _max_conv(a)
            g = _lp_step(a, M)
            if g is None:
                break
            sum_g = g.sum()
            if sum_g <= 1.0 + 1e-12:
                break                     # LP cannot increase ℓ₁‑norm

            # Scale g back onto the simplex
            g_scaled = g / sum_g

            # Try a few mixing factors – keep the first that lowers the peak
            mixed = False
            for t in (0.5, 0.25, 0.125, 0.0625, 0.03125):
                a_candidate = (1.0 - t) * a + t * g_scaled
                M_candidate = _max_conv(a_candidate)
                if M_candidate < M - 1e-12:
                    a = a_candidate
                    mixed = True
                    break
            if not mixed:
                break
            lp_iter += 1

        # --------------------------------------------------------------
        # 3️⃣  Fine‑grained sub‑gradient refinement (30 s max per restart)
        # --------------------------------------------------------------
        sub_deadline = min(deadline, time.time() + 30.0)
        a_refined, cheap_score = _refine_subgradient(a, sub_deadline, max_iters=15000)

        # --------------------------------------------------------------
        # 4️⃣  Evaluate with the official evaluator
        # --------------------------------------------------------------
        official_score = evaluate_sequence(a_refined.tolist())
        print(f"[n={n} restart={restart}] cheap={cheap_score:.6f} "
              f"official={official_score:.6f}")

        if official_score < global_best_score:
            global_best_score = official_score
            global_best_seq = a_refined.copy()
        restart += 1

    # fallback – uniform distribution if nothing succeeded
    if global_best_seq is None:
        global_best_seq = np.full(n, 1.0 / n)
        global_best_score = evaluate_sequence(global_best_seq.tolist())

    print(f"Best official score for length {n}: {global_best_score:.6f}")
    return global_best_seq, global_best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000, **kwargs):
    """
    Search for a step‑function (non‑negative list) with a low evaluation
    score.  The routine tries a couple of lengths (2000 and 3000) and
    applies the hybrid optimiser described above.  The best sequence found
    before the time budget expires is returned.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + float(budget_s) - 0.5   # safety margin

    lengths = [2000, 3000]                     # 2000 is the size that gave 1.54 before
    overall_best = None
    overall_best_score = float('inf')

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length {n} ===")
        seq, score = _optimise_length_hybrid(n, deadline)
        if seq is None:
            continue
        if score < overall_best_score:
            overall_best_score = score
            overall_best = seq.copy()
        # early exit if we comfortably beat the target
        if overall_best_score < 1.48:
            break

    if overall_best is None:
        # final safeguard – small uniform vector
        n = 2000
        overall_best = np.full(n, 1.0 / n)

    print(f"\nOverall best official score: {overall_best_score:.6f}")
    return overall_best.tolist()