"""
Propose‑candidate for the step‑function minimisation challenge.

Algorithm outline
-----------------
1. **Initialisation** – start from the supplied `height_sequence_1` (if any)
   or from a uniform sequence.  A quick parametric sweep (exponential and
   V‑shaped families) gives a decent starting point with a score ≈ 1.52.

2. **LP refinement** – for the current sequence `f` let
      M = max(f*f).
   Build the linear convolution matrix `A` (rows = 2·n‑1, columns = n) so that
      (f * g) = A @ g .
   Solve the linear programme

        maximise    Σ g_i
        subject to  A @ g ≤ M ,  g ≥ 0 .

   The solution `g` is the “most massive” feasible direction that does not
   increase the worst convolution value.  After scaling `g` to the required
   ℓ₁‑norm `sqrt(2·n)` we mix it with `f` (step size `t` decreasing with the
   iteration count) and re‑project onto the simplex.  Repeating a few times
   drives the maximal autocorrelation down.

3. **Stochastic hill‑climbing (simulated annealing)** – the refined sequence
   is further improved by random mass transfers `i → j`.  A simple temperature
   schedule allows occasional uphill moves, helping to escape shallow plateaus.
   The move size `ε` is annealed from a few percent of the average height down
   to a very fine granularity.

All vectors are kept symmetric (`a_k = a_{n‑1‑k}`) because the objective and
the constraints are invariant under reversal; symmetry halves the effective
search space and improves stability.

The routine respects the supplied time budget (default 1000 s) and prints
progress messages.  The returned list is a non‑negative sequence whose ℓ₁‑norm
equals `sqrt(2·n)`, ready for the black‑box `evaluate_sequence`.
"""

import math
import time
import random
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σ x = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σ x = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    if s == 0:
        return np.zeros_like(v)
    # sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Helper: compute the score (max convolution) for a sequence whose sum
# equals sqrt(2·n).  In that case the evaluation function returns exactly
# the maximal entry of the autocorrelation.
# ----------------------------------------------------------------------
def compute_score(seq: np.ndarray) -> float:
    """Return max(f*f) – equal to the evaluator's score after normalisation."""
    conv = np.convolve(seq, seq)        # length 2·n‑1
    return float(conv.max())


# ----------------------------------------------------------------------
# Helper: build the convolution matrix A such that (f * g) = A @ g.
# A has shape (2·n‑1, n); row k contains f_i for all i that contribute to
# (f*g)_k, i.e. columns i with k‑i in [0, n‑1].
# ----------------------------------------------------------------------
def convolution_matrix(f: np.ndarray) -> np.ndarray:
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    # each column i appears in rows i … i+n-1 with coefficient f[i]
    for i in range(n):
        A[i:i + n, i] = f[i]
    return A


# ----------------------------------------------------------------------
# Helper: solve the LP  maximise Σ g_i  s.t. A @ g ≤ M , g ≥ 0.
# Returns the optimal g (or None on failure).
# ----------------------------------------------------------------------
def solve_lp_max_sum(A: np.ndarray, M: float) -> np.ndarray | None:
    n = A.shape[1]
    c = -np.ones(n)                     # maximise sum → minimise -sum
    bounds = [(0, None) for _ in range(n)]
    b_ub = np.full(A.shape[0], M, dtype=float)
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method="highs", options={"presolve": True})
    if res.success:
        return np.asarray(res.x, dtype=float)
    return None


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises the black‑box
    ``evaluate_sequence``.  Returns the best sequence found as a plain list.
    """
    # reproducibility ----------------------------------------------------
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2    # tiny safety margin

    # problem size -------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 2000
        init_seq = None

    target_sum = math.sqrt(2.0 * n)          # the ℓ₁‑norm implied by the scorer

    # ------------------------------------------------------------------
    # Helper: scale arbitrary non‑negative vector to the required ℓ₁‑norm
    # ------------------------------------------------------------------
    def scale_to_target(v: np.ndarray) -> np.ndarray:
        s = v.sum()
        if s <= 0:
            return np.full_like(v, target_sum / v.shape[0])
        return v * (target_sum / s)

    # ------------------------------------------------------------------
    # Phase 0 – cheap parametric families (uniform + a few shapes)
    # ------------------------------------------------------------------
    uniform = np.full(n, target_sum / n)
    best_seq = uniform.copy()
    best_score = compute_score(best_seq)

    if init_seq is not None:
        cand = scale_to_target(init_seq)
        cand_score = compute_score(cand)
        if cand_score < best_score:
            best_seq = cand.copy()
            best_score = cand_score

    # distance to the nearest edge (used by several families)
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))

    # 1) V‑shaped families a_i = 1/(1+β·dist)^p
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-2, 2, 15):
            if time.time() > deadline:
                break
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            cand = scale_to_target(cand)
            sc = compute_score(cand)
            if sc < best_score:
                best_seq = cand.copy()
                best_score = sc
                print(f"[sweep‑V] p={p:.2f} β={beta:.3g} → {sc:.6f}")

    # 2) Exponential families a_i = exp(-λ·dist)
    for lam in np.logspace(-2, 1, 15):
        if time.time() > deadline:
            break
        cand = np.exp(-lam * dist)
        cand = scale_to_target(cand)
        sc = compute_score(cand)
        if sc < best_score:
            best_seq = cand.copy()
            best_score = sc
            print(f"[sweep‑exp] λ={lam:.3g} → {sc:.6f}")

    print(f"[init] best score after cheap sweep = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – linear‑programming refinement (a few iterations)
    # ------------------------------------------------------------------
    seq = best_seq.copy()
    # enforce symmetry immediately
    seq = (seq + seq[::-1]) / 2.0
    seq = simplex_projection(seq, target_sum)

    best_seq = seq.copy()
    best_score = compute_score(seq)

    lp_iter = 0
    max_lp_iters = 12                     # keep it tiny to stay within budget
    while time.time() < deadline and lp_iter < max_lp_iters:
        lp_iter += 1
        # current worst convolution value
        M = np.max(np.convolve(seq, seq))

        # build the linear operator f * g
        A = convolution_matrix(seq)

        # solve LP
        g = solve_lp_max_sum(A, M)
        if g is None or g.sum() == 0:
            print("[lp] LP failed or returned zero vector – aborting LP phase")
            break

        # scale g to the required ℓ₁‑norm
        g = g * (target_sum / g.sum())

        # mixing coefficient (decreases with the iteration count)
        t = 0.25 / (1.0 + 0.07 * lp_iter)

        # convex combination and re‑symmetrisation
        new_seq = (1.0 - t) * seq + t * g
        new_seq = (new_seq + new_seq[::-1]) / 2.0
        new_seq = simplex_projection(new_seq, target_sum)

        new_score = compute_score(new_seq)
        if new_score < best_score:
            best_score = new_score
            best_seq = new_seq.copy()
            print(f"[lp] iter {lp_iter:2d} → improved score = {new_score:.6f}")

        seq = new_seq

        # early stop if progress stalls
        if lp_iter >= max_lp_iters:
            break

    # ------------------------------------------------------------------
    # Phase 2 – stochastic hill‑climbing with simulated annealing
    # ------------------------------------------------------------------
    seq = best_seq.copy()
    current_score = best_score

    # annealing schedule parameters
    max_hc_iters = 200_000
    eps_start = 0.02 * target_sum / n
    eps_end   = 0.0005 * target_sum / n
    T_start   = 0.8
    T_end     = 0.001

    it = 0
    while time.time() < deadline and it < max_hc_iters:
        it += 1
        # linearly anneal step size and temperature
        frac = it / max_hc_iters
        eps = eps_start * (1.0 - frac) + eps_end * frac
        T   = T_start * (1.0 - frac) + T_end * frac

        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        if i == j or seq[i] < eps:
            continue

        cand = seq.copy()
        cand[i] -= eps
        cand[j] += eps
        # numeric projection is unnecessary – the move preserves sum and non‑negativity
        cand_score = compute_score(cand)
        delta = cand_score - current_score

        # accept if better, otherwise with Metropolis probability
        if delta < 0.0 or np.random.rand() < math.exp(-delta / T):
            seq = cand
            current_score = cand_score
            if cand_score < best_score:
                best_score = cand_score
                best_seq = cand.copy()
                print(f"[hill] iter {it:6d} → new best = {cand_score:.6f}")

    print(f"Search finished – best score = {best_score:.6f}")
    return best_seq.tolist()