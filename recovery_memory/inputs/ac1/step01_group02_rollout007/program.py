"""
Propose a step‑function (non‑negative list) with a low value of

    2·n·max(conv(a,a)) / (sum(a)**2)

The objective is scale‑invariant, therefore we work on the probability
simplex (sum = 1).  The algorithm is an iterative “LP‑mixing” scheme:

1. Start from a distribution `f` (uniform, a random Dirichlet draw or the
   previously discovered sequence ``height_sequence_1`` if it exists).

2. Let `M = max(conv(f,f))`.  Solve the linear program

        maximize   1ᵀ g
        subject to conv(f,g) ≤ M   (point‑wise)
                    g ≥ 0

   The constraints are linear because `f` is fixed; we build the
   (2n‑1) × n convolution matrix with a sparse representation and call
   ``scipy.optimize.linprog`` (HiGHS).

3. Normalise the LP solution to a probability vector `ĝ = g / sum(g)`.

4. Form a convex combination `h(t) = (1‑t)·f + t·ĝ` for a few trial
   values `t ∈ {0.1,0.2,…,1.0}` and keep the one that yields the smallest
   `max(conv(h,h))`.  If no trial improves `M` we apply a small random
   perturbation to `f` to escape flat regions.

5. Repeat steps 2‑4 until the time budget is exhausted or the improvement
   stalls.  The best distribution seen (lowest objective) is recorded.

The LP‑mixing step is able to move weight away from the peaks of `f`
while respecting the current worst‑case convolution bound, which is a
different search heuristic from the plain projected sub‑gradient method
used previously.  Multiple restarts (different lengths, different initial
points) are performed; the overall best sequence is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _conv_max(x: np.ndarray) -> float:
    """Return max element of the full convolution x*x."""
    return np.convolve(x, x).max()


def _build_conv_matrix(f: np.ndarray) -> "scipy.sparse.csr_matrix":
    """
    Build the (2n‑1) × n matrix A with A[k, j] = f[k‑j] if 0≤k‑j<n else 0.
    This matrix represents the linear map g ↦ conv(f,g).
    """
    n = f.shape[0]
    # Offsets for diags: row – col = d  ⇒  col = row – d  ⇒  offset = –d
    offsets = -np.arange(n, dtype=int)
    # Each diagonal consists of n entries equal to the corresponding f[d]
    data = [np.full(n, f[d], dtype=float) for d in range(n)]
    A = diags(data, offsets, shape=(2 * n - 1, n), format="csr")
    return A


def _solve_lp_for_g(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   max 1ᵀ g   s.t.  conv(f,g) ≤ M , g ≥ 0 .
    Returns the optimal `g` (not normalised) or ``None`` if the solver fails.
    """
    n = f.shape[0]
    A = _build_conv_matrix(f)
    b = np.full(2 * n - 1, M, dtype=float)
    c = -np.ones(n, dtype=float)          # minimise -1ᵀg  ⇔ maximise 1ᵀg

    # HiGHS is fast and handles sparse matrices directly.
    res = linprog(
        c,
        A_ub=A,
        b_ub=b,
        bounds=(0, None),
        method="highs",
        options={"presolve": True, "time_limit": 30},
    )
    if not res.success:
        return None
    return res.x


def _mix_improve(f: np.ndarray, g_norm: np.ndarray) -> tuple[np.ndarray, float] | None:
    """
    Try a handful of mixture weights `t` and keep the one that lowers the
    maximal auto‑convolution.  Returns (new_f, new_M) if an improvement is
    found, otherwise ``None``.
    """
    cur_M = _conv_max(f)
    best_t = None
    best_M = cur_M
    best_f = None

    # trial values – we start with a coarse grid and finish with a finer one
    trial_ts = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    for t in trial_ts:
        h = (1.0 - t) * f + t * g_norm
        # re‑normalise (numerical drift)
        h = np.maximum(h, 0.0)
        if h.sum() == 0:
            continue
        h /= h.sum()
        M_h = _conv_max(h)
        if M_h < best_M - 1e-14:
            best_M = M_h
            best_t = t
            best_f = h

    if best_f is not None:
        return best_f, best_M
    return None


def _random_perturb(f: np.ndarray, strength: float = 0.02) -> np.ndarray:
    """Add a small random perturbation and re‑project onto the simplex."""
    n = f.shape[0]
    delta = strength * (np.random.rand(n) - 0.5)
    g = f + delta
    g = np.maximum(g, 0.0)
    if g.sum() == 0:
        g = np.full(n, 1.0 / n)
    else:
        g /= g.sum()
    return g


def _improve_distribution(
    init_f: np.ndarray, deadline: float, max_iters: int = 120
) -> tuple[np.ndarray, float]:
    """
    Run the LP‑mixing improvement loop for a single length.
    Returns the best vector found (normalized to sum‑1) and its score.
    """
    n = init_f.shape[0]
    f = init_f.copy()
    if f.sum() == 0:
        f = np.full(n, 1.0 / n)
    else:
        f /= f.sum()

    cur_M = _conv_max(f)
    best_f = f.copy()
    best_score = 2.0 * n * cur_M

    it = 0
    no_improve = 0
    while time.time() < deadline and it < max_iters:
        # --------------------------------------------------------------
        # 1) linear programme to obtain a large feasible g
        # --------------------------------------------------------------
        g = _solve_lp_for_g(f, cur_M)
        if g is None:
            # LP failed – fall back to a random perturbation
            f = _random_perturb(f, strength=0.03)
            cur_M = _conv_max(f)
            it += 1
            continue

        sum_g = g.sum()
        if sum_g <= 0:
            # degenerate solution – perturb and continue
            f = _random_perturb(f, strength=0.03)
            cur_M = _conv_max(f)
            it += 1
            continue

        g_norm = g / sum_g

        # --------------------------------------------------------------
        # 2) try convex combinations of f and g_norm
        # --------------------------------------------------------------
        mixed = _mix_improve(f, g_norm)
        if mixed is not None:
            f, cur_M = mixed
            no_improve = 0
        else:
            # no improvement – random kick
            f = _random_perturb(f, strength=0.02)
            cur_M = _conv_max(f)
            no_improve += 1

        # --------------------------------------------------------------
        # 3) keep the global best
        # --------------------------------------------------------------
        score = 2.0 * n * cur_M
        if score < best_score:
            best_score = score
            best_f = f.copy()
            no_improve = 0

        # optional early stop if stagnating too long
        if no_improve >= 30:
            # small perturbation to shake the process
            f = _random_perturb(f, strength=0.01)
            cur_M = _conv_max(f)
            no_improve = 0

        if it % 10 == 0:
            print(
                f"[n={n}] iter={it:3d}  cur_score={score:.6f}  best_score={best_score:.6f}"
            )
        it += 1

        # stop if we already beat the target
        if best_score < 1.503:
            break

    return best_f, best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Search for a non‑negative sequence with the smallest evaluation score.

    Several sequence lengths are tried; for each length the LP‑mixing
    optimisation described above is run from a few random restarts as well
    as from the previously discovered construction (if available).  The
    best sequence found before the time budget expires is returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5  # safety margin

    # lengths to explore – medium to large give more freedom but cost more time
    lengths = [200, 500, 1000, 1500, 2000]

    overall_best_seq = None
    overall_best_score = float("inf")

    # helper to obtain a starting vector for a given length
    def _initial_vector(n: int, kind: str) -> np.ndarray:
        if kind == "uniform":
            return np.full(n, 1.0 / n, dtype=float)
        if kind == "previous" and "height_sequence_1" in globals():
            seq = np.asarray(height_sequence_1, dtype=float)
            if seq.size > n:
                seq = seq[:n]
            elif seq.size < n:
                seq = np.concatenate([seq, np.zeros(n - seq.size, dtype=float)])
            seq = np.maximum(seq, 0.0)
            s = seq.sum()
            if s < 1e-12:
                return np.full(n, 1.0 / n, dtype=float)
            return seq / s
        # Dirichlet draw
        vec = np.random.rand(n)
        return vec / vec.sum()

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length {n} ===")
        # three restarts: uniform, previous (if any), random Dirichlet
        restart_kinds = ["uniform", "previous", "random"]
        for kind in restart_kinds:
            if time.time() >= deadline:
                break
            init = _initial_vector(n, kind)
            seq, score = _improve_distribution(init, deadline, max_iters=150)
            print(
                f"Restart {kind!r}: best score for length {n} = {score:.6f}"
            )
            if score < overall_best_score:
                overall_best_score = score
                overall_best_seq = seq.copy()
                print(
                    f"**** New overall best: {overall_best_score:.6f} (len={n})"
                )
            if overall_best_score < 1.503:
                # target already reached – we can stop early
                break

    if overall_best_seq is None:
        # fallback – a plain uniform distribution of modest size
        n = 200
        overall_best_seq = np.full(n, 1.0 / n, dtype=float)

    print(
        f"\nFinished search. Overall best score = {overall_best_score:.6f} "
        f"(length {len(overall_best_seq)})"
    )
    # The evaluator expects a plain Python list
    return overall_best_seq.tolist()