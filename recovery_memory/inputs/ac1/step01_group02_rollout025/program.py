"""
Search for a non‑negative step function that minimises

    2·n·max(conv(a,a)) / (sum(a)^2)

The routine combines three ideas:

1. **Adam‑style projected sub‑gradient descent** on the probability simplex.
   The sub‑gradient of the worst convolution entry is
   g[i] = 2·a[k−i] (zero when the index is out of range).

2. **Gradient‑guided local pairwise mass transfer** – repeatedly move a small
   amount of probability from the index with the largest gradient to the one
   with the smallest.  This reduces the maximal convolution value more
   directly than a generic step‑size schedule.

3. **A cheap linear‑programming refinement** (when SciPy is available).  For the
   current vector a we solve

        maximise   Σ b_j
        subject to conv(a,b) ≤ M  (M = max(conv(a,a)))
                     b ≥ 0

   The solution b is scaled to unit sum and, if it improves the objective,
   replaces a.  Only a few LP steps are performed because they are the most
   expensive part of the algorithm.

The search runs several restarts for a few problem sizes (500‑2500) until the
global 1000 s deadline is reached.  The best sequence found is returned as a
plain Python list – the evaluator will call `evaluate_sequence` on it.
"""

import time
import numpy as np

# ----------------------------------------------------------------------
# Optional SciPy import for the LP refinement
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    _HAS_LP = True
except Exception:  # pragma: no cover – SciPy may be unavailable
    _HAS_LP = False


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
# Pure‑Python evaluation (faster than the provided function for internal use)
# ----------------------------------------------------------------------
def _score(a: np.ndarray) -> float:
    n = a.shape[0]
    s = a.sum()
    if s < 0.01:
        return float("inf")
    conv = np.convolve(a, a)
    max_b = conv.max()
    return float(2.0 * n * max_b / (s * s))


# ----------------------------------------------------------------------
# Adam‑style projected sub‑gradient descent on the simplex
# ----------------------------------------------------------------------
def _adam_optimize(a0: np.ndarray,
                   max_iters: int,
                   deadline: float) -> tuple[np.ndarray, float]:
    """Run Adam on the sub‑gradient of max(conv(a,a))."""
    a = a0.copy()
    n = a.shape[0]
    m = np.zeros(n)
    v = np.zeros(n)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    eta0 = 0.12                         # initial learning rate
    best_a = a.copy()
    best_sc = _score(a)
    no_improve = 0

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = np.convolve(a, a)
        max_val = conv.max()
        # random tie‑breaking if the maximum is attained at several positions
        ks = np.flatnonzero(conv == max_val)
        k = np.random.choice(ks)

        # sub‑gradient of the active convolution entry
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        # Adam update
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)
        step = eta0 * m_hat / (np.sqrt(v_hat) + eps)

        a = a - step
        a = _simplex_projection(a)

        sc = _score(a)
        if sc < best_sc - 1e-12:
            best_sc = sc
            best_a = a.copy()
            no_improve = 0
        else:
            no_improve += 1

        # occasional perturbation to escape flat plateaus
        if no_improve >= 300:
            delta = 0.02 * (np.random.rand(n) - 0.5)
            a = a + delta
            a = _simplex_projection(a)
            no_improve = 0

    return best_a, best_sc


# ----------------------------------------------------------------------
# Gradient‑guided local search (pairwise mass transfer)
# ----------------------------------------------------------------------
def _local_search(a: np.ndarray,
                  cur_sc: float,
                  deadline: float,
                  moves: int = 8000,
                  step_frac: float = 0.06) -> tuple[np.ndarray, float]:
    """Try cheap pairwise transfers guided by the current sub‑gradient."""
    n = a.shape[0]
    best_a = a.copy()
    best_sc = cur_sc
    performed = 0

    while time.time() < deadline and performed < moves:
        # gradient for the current worst convolution index
        conv = np.convolve(best_a, best_a)
        max_val = conv.max()
        ks = np.flatnonzero(conv == max_val)
        k = np.random.choice(ks)

        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(best_a)
        g[mask] = 2.0 * best_a[j[mask]]

        src = int(np.argmax(g))   # mass will leave this position
        tgt = int(np.argmin(g))   # mass will go here
        if src == tgt or best_a[src] < 1e-12:
            # fallback to a random pair
            src = np.random.randint(n)
            tgt = np.random.randint(n)
            if src == tgt or best_a[src] < 1e-12:
                performed += 1
                continue

        delta = step_frac * best_a[src]
        a2 = best_a.copy()
        a2[src] -= delta
        a2[tgt] += delta
        # renormalise (tiny rounding errors may appear)
        a2 = np.maximum(a2, 0.0)
        s = a2.sum()
        if s <= 0.0:
            performed += 1
            continue
        a2 /= s

        sc = _score(a2)
        if sc < best_sc:
            best_sc = sc
            best_a = a2
        performed += 1

    return best_a, best_sc


# ----------------------------------------------------------------------
# Linear‑programming refinement (only when SciPy is present)
# ----------------------------------------------------------------------
def _lp_refine(a: np.ndarray,
               cur_sc: float,
               deadline: float,
               max_iter: int = 2) -> tuple[np.ndarray, float]:
    """Solve a small LP to increase Σ a_i while keeping conv(a,·) ≤ M."""
    if not _HAS_LP:
        return a, cur_sc

    n = a.shape[0]
    best_a = a.copy()
    best_sc = cur_sc

    # pre‑allocate the convolution matrix shape
    rows = 2 * n - 1
    while time.time() < deadline and max_iter > 0:
        max_iter -= 1
        conv = np.convolve(best_a, best_a)
        M = conv.max()

        # Build the (2n‑1)×n matrix representing conv(best_a, b)
        A = np.zeros((rows, n))
        for i in range(n):
            A[i:i + n, i] = best_a[i]

        # Linear program: maximise Σ b   ⇔   minimise –Σ b
        c = -np.ones(n)
        bounds = [(0.0, None)] * n
        res = linprog(c, A_ub=A, b_ub=M * np.ones(rows), bounds=bounds,
                      method="highs", options={"presolve": True, "time_limit": 30})

        if not res.success or res.x is None:
            break

        b_opt = res.x
        sum_b = b_opt.sum()
        if sum_b <= 1.0 + 1e-12:            # no potential improvement
            break

        # Scale to unit sum
        b_scaled = b_opt / sum_b
        cand_sc = _score(b_scaled)

        if cand_sc < best_sc:
            best_a = b_scaled
            best_sc = cand_sc
            print(f"[LP] improvement to {best_sc:.6f}")
            continue

        # Try a convex combination if the pure replacement does not help
        for t in (0.3, 0.5, 0.7):
            mix = (1.0 - t) * best_a + t * b_scaled
            mix_sc = _score(mix)
            if mix_sc < best_sc:
                best_a = mix
                best_sc = mix_sc
                print(f"[LP‑mix t={t:.1f}] improvement to {best_sc:.6f}")
                break

    return best_a, best_sc


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs) -> list[float]:
    """
    Search for a step‑function (non‑negative list) with a low evaluation score.

    The routine explores several problem sizes, runs an Adam‑based projected
    sub‑gradient descent, refines the result with a gradient‑guided local search,
    and finally applies a tiny linear‑programming polishing step (when SciPy is
    available).  The best sequence seen before the time budget expires is
    returned.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + float(budget_s) - 0.5   # a small safety margin

    # Problem sizes – start cheap, finish with a larger one if time permits
    lengths = [500, 1000, 1500, 2000, 2500]

    overall_best_seq = None
    overall_best_sc = float("inf")
    TARGET = 1.503                      # early‑stop target

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length {n} ===")

        # How many restarts can we afford?  Roughly allocate 15 % of the remaining
        # time to a single length and perform as many 10 s restarts as possible.
        while time.time() < deadline:
            # quit the length early if we have already beaten the target
            if overall_best_sc < TARGET:
                break

            # random start on the simplex
            a0 = np.random.rand(n)
            a0 /= a0.sum()

            # ---- Adam optimisation ----
            a_opt, sc_opt = _adam_optimize(a0, max_iters=15000, deadline=deadline)

            # ---- Local pairwise refinement ----
            a_opt, sc_opt = _local_search(a_opt, sc_opt, deadline=deadline,
                                          moves=8000, step_frac=0.06)

            # ---- Optional LP polishing ----
            if n <= 1500:                     # keep LP cheap
                a_opt, sc_opt = _lp_refine(a_opt, sc_opt, deadline=deadline,
                                           max_iter=2)

            if sc_opt < overall_best_sc:
                overall_best_sc = sc_opt
                overall_best_seq = a_opt.copy()
                print(f"[n={n}] new overall best = {overall_best_sc:.6f}")

        if overall_best_sc < TARGET:
            print("Target achieved – exiting early.")
            break

    # Fallback (should never be needed)
    if overall_best_seq is None:
        n = 500
        overall_best_seq = np.full(n, 1.0 / n)
        overall_best_sc = _score(overall_best_seq)

    print(f"\nFinal best score: {overall_best_sc:.6f} (length {len(overall_best_seq)})")
    return overall_best_seq.tolist()