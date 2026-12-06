"""
Propose a step‑function sequence that minimises the given evaluation function.

Algorithm (alternating LP + simplex updates)
------------------------------------------------
1.  Work on the ℓ₁–simplex {x≥0, Σx = √(2 n)}.  With this normalisation the
    score returned by ``evaluate_sequence`` equals the maximal entry of the
    self‑convolution (hence we merely minimise the L∞‑norm of the autocorrelation).

2.  Initialise the vector either from the provided ``height_sequence_1`` or from
    a random point on the simplex.

3.  Main loop (until the time budget expires):
        a) Compute the current maximal convolution entry M.
        b) Build the linear‑programming matrix that maps a candidate vector g
           to its convolution with the current a:
              (A·g)[k] = Σ_i a_i·g_{k‑i}   (the usual linear‑convolution matrix).
        c) Solve the LP
               maximise Σ g_i
               s.t.   A·g ≤ M·1 ,   g ≥ 0
           The solution g₀ is the direction that can add the most ℓ₁‑mass
           without increasing the current peak M.
        d) Rescale g₀ to the required ℓ₁‑norm and move a towards it:
               a ← (1‑t)·a + t·g   (mixing factor t∈(0,1)).
           Because both a and g have the same ℓ₁‑norm, the constraint Σa = √(2 n)
           is preserved automatically.
        e) Occasionally perform a small random “mass‑transfer’’ move to escape
           possible stagnation.
        f) Keep the best sequence seen so far.

4.  After the LP phase, perform a short gradient‑descent / simplex‑projection
   refinement (identical to the previous baseline) – this cleans up any tiny
   remaining peaks.

All heavy work is done within the allocated time (default 1000 s).  The
function returns a plain Python list as required by the evaluation harness.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x ≥ 0, Σx = z}."""
    if z < 0:
        raise ValueError("Target simplex sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    # Enforce exact sum (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


def _random_simplex_point(n: int, target_sum: float) -> np.ndarray:
    """Return a random point on the simplex of dimension n with sum=target_sum."""
    rnd = np.random.rand(n)
    return _project_to_simplex(rnd, target_sum)


def _build_conv_matrix(a: np.ndarray) -> np.ndarray:
    """
    Build the (2n‑1) × n convolution matrix A such that A @ g = a * g.
    Row k contains the coefficients a_i for the term g_{k‑i}.
    """
    n = a.shape[0]
    # First column: a padded with zeros; first row: a[0] followed by zeros.
    col = np.concatenate([a, np.zeros(n - 1, dtype=a.dtype)])
    row = np.concatenate(([a[0]], np.zeros(n - 1, dtype=a.dtype)))
    return toeplitz(col, row)


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises ``evaluate_sequence``.
    Returns the best sequence found as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a small safety margin for final clean‑up
    deadline = start_time + budget_s - 5.0

    # ------------------------------------------------------------------
    # Problem size (use the global reference if available)
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000          # fallback size
        base_seq = None

    target_sum = math.sqrt(2.0 * n)        # ℓ₁‑norm we keep throughout

    # ------------------------------------------------------------------
    # Initialise a (on the simplex)
    if base_seq is not None and np.random.rand() < 0.5:
        a = base_seq.copy()
        s = a.sum()
        if s > 0:
            a = a * (target_sum / s)
        else:
            a = _random_simplex_point(n, target_sum)
    else:
        a = _random_simplex_point(n, target_sum)

    # best solution so far
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # Hyper‑parameters
    t = 0.5                     # convex‑combination mixing factor
    max_no_improve = 2500       # restart after this many non‑improving steps
    random_move_prob = 0.08     # probability of a random mass‑transfer move
    iteration = 0
    no_improve = 0

    # ------------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # --------------------------------------------------------------
        # 1) current maximal self‑convolution entry M
        conv_self = np.convolve(a, a)
        M = float(conv_self.max())

        # --------------------------------------------------------------
        # 2) solve LP: maximise Σ g_i  subject to  A·g ≤ M, g ≥ 0
        A = _build_conv_matrix(a)                      # shape (2n‑1, n)
        b_ub = np.full(A.shape[0], M, dtype=float)
        c = -np.ones(n, dtype=float)                   # linprog minimises c·g

        # bounds g_i ≥ 0
        bounds = [(0.0, None)] * n

        # Solve – we give the remaining time as a crude limit
        time_left = deadline - time.time()
        if time_left <= 0:
            break
        # ``linprog`` does not expose a time limit, but the problem size is modest.
        res = linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )

        # --------------------------------------------------------------
        if not res.success or res.x is None:
            # Fallback: a cheap random move
            i, j = np.random.choice(n, 2, replace=False)
            eps = (np.random.rand() - 0.5) * a[i] * 0.2
            if eps > 0:
                delta = min(eps, a[i])
                a[i] -= delta
                a[j] += delta
            else:
                delta = min(-eps, a[j])
                a[j] -= delta
                a[i] += delta
        else:
            g0 = res.x
            sum_g0 = g0.sum()
            if sum_g0 > 0:
                # Rescale to the required ℓ₁‑norm
                g = g0 * (target_sum / sum_g0)
                # Convex combination – keeps Σa constant
                a = (1.0 - t) * a + t * g
            # Occasionally add a tiny random perturbation
            if np.random.rand() < random_move_prob:
                i, j = np.random.choice(n, 2, replace=False)
                eps = a[i] * 0.05
                a[i] -= eps
                a[j] += eps

        # --------------------------------------------------------------
        # 3) evaluate and keep the best
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 100 == 0:
                print(f"[{iteration:06d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # --------------------------------------------------------------
        # 4) restart if stuck for a while
        if no_improve >= max_no_improve:
            a = _random_simplex_point(n, target_sum)
            no_improve = 0
            t = 0.5
            print(f"[{iteration:06d}] RESTART (no improvement)")

        # --------------------------------------------------------------
        # 5) slowly decay the mixing factor to allow fine‑tuning later
        if iteration % 1500 == 0:
            t = max(0.05, t * 0.85)

        # --------------------------------------------------------------
        # occasional progress report
        if iteration % 500 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final refinement using the classic sub‑gradient / simplex projection
    # (cheap hill‑climbing).  Run only for the remaining time budget.
    remaining = deadline - time.time()
    refine_iters = int(min(20000, remaining * 2000))  # generous but time‑aware
    a = best_seq.copy()
    for _ in range(refine_iters):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01
        if eps <= 0:
            continue
        cand = a.copy()
        cand[i] -= eps
        cand[j] += eps
        cand_score = evaluate_sequence(cand.tolist())
        if cand_score < best_score - 1e-12:
            a = cand
            best_seq = cand.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] total_time={total_time:.1f}s, iterations={iteration}, best_score={best_score:.6f}")

    # Return plain Python list
    return best_seq.tolist()