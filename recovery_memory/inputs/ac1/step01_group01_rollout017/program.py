"""
Propose‑candidate optimizer for the max‑self‑convolution problem.

The algorithm is a hybrid of:
  • Sub‑gradient descent on the active (near‑maximal) convolution entries.
  • Random mass‑transfer moves for exploration.
  • Periodic linear‑programming “push‑away” steps (if SciPy is available)
    that compute a feasible distribution g with the same L1‑norm bound
    and combine it with the current point.
  • Simple restart logic and a final hill‑climbing refinement.

The LP uses the Sidon‑set‑style idea that the convolution
(a * g)_k ≤ M must hold for all k and maximises Σ g_i.
A convex combination with the current a reduces the peak
while keeping the L1‑norm fixed (≈√(2 n)).
The whole search runs for at most ``budget_s`` seconds and
returns the best sequence seen.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x) = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # enforce exact sum (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
# Optional LP utilities (only used when SciPy is present)
try:
    import scipy.sparse as _sp
    from scipy.optimize import linprog as _linprog
    _HAVE_SCIENTIFIC = True
except Exception:                     # pragma: no cover
    _HAVE_SCIENTIFIC = False


def _solve_lp_max_sum(a: np.ndarray, M: float,
                      row_idx: np.ndarray, col_idx: np.ndarray) -> np.ndarray:
    """
    Solve   max Σ g_i   s.t.  a * g ≤ M  (convolution) , g ≥ 0.
    Returns the optimal g (may be all zeros if the LP fails).
    """
    n = a.shape[0]
    # Build the sparse constraint matrix A where (A g)_k = (a*g)_k
    data = np.repeat(a, n)                     # a_i repeated for each j
    A = _sp.csr_matrix((data, (row_idx, col_idx)),
                       shape=(2 * n - 1, n))
    ub = np.full(2 * n - 1, M, dtype=float)

    # linprog solves a minimisation problem; maximise Σg_i  → minimise -Σg_i
    c = -np.ones(n, dtype=float)
    bounds = [(0.0, None)] * n

    # Use HiGHS (fast, robust)
    res = _linprog(c, A_ub=A, b_ub=ub, bounds=bounds,
                   method='highs', options={'presolve': True})
    if not res.success:
        # fallback – return zero vector (feasible but not improving)
        return np.zeros_like(a)
    return res.x


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs):
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    ``evaluate_sequence``.  The routine runs for at most ``budget_s`` seconds
    and returns the best sequence found.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0       # keep a small safety margin

    # --------------------------------------------------------------
    # Problem size – reuse the provided construction if present
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    target_l1 = math.sqrt(2.0 * n)               # required L1‑norm (≈√(2 n))

    # --------------------------------------------------------------
    # Initial point on the simplex
    if base_seq is not None and np.random.rand() < 0.5:
        a = base_seq.copy()
        s = a.sum()
        if s == 0:
            a = np.full(n, target_l1 / n)
        else:
            a = a * (target_l1 / s)
    else:
        # Random point on the simplex (simplex projection of uniform draws)
        a = _project_to_simplex(np.random.rand(n), target_l1)

    # Ensure strict non‑negativity (projection already does it)
    a = np.maximum(a, 0.0)

    # --------------------------------------------------------------
    # Best‑so‑far bookkeeping
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # --------------------------------------------------------------
    # Pre‑compute static index arrays for the LP (if we will use it)
    if _HAVE_SCIENTIFIC:
        i = np.arange(n, dtype=np.int32)[:, None]          # (n,1)
        j = np.arange(n, dtype=np.int32)[None, :]          # (1,n)
        row_idx = (i + j).ravel()                         # shape (n*n,)
        col_idx = np.tile(j, (n, 1)).ravel()
        # ``row_idx`` contains values from 0 … 2n‑2, ``col_idx`` from 0 … n‑1
    else:
        row_idx = col_idx = None   # never used

    # --------------------------------------------------------------
    # Hyper‑parameters
    iteration = 0
    no_improve = 0
    step_factor = 0.8               # initial step‑size multiplier
    decay = 5e-4                    # slow decay of step size
    prob_random_move = 0.12         # chance to perform a pure random transfer
    restart_threshold = 2500        # restart if no improvement for this many iters
    lp_interval = 15000             # how often to run the LP (iterations)
    lp_mix = 0.25                   # convex‑combination weight when mixing g
    final_refine_iters = 3000       # hill‑climbing steps after time is almost up

    # --------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # --------------------------------------------------------------
        # Random mass‑transfer exploration
        if np.random.rand() < prob_random_move:
            i_src, i_dst = np.random.choice(n, 2, replace=False)
            # move up to 10 % of the source mass (sign can be negative to allow reverse)
            eps = (np.random.rand() - 0.5) * a[i_src] * 0.2
            if eps > 0:
                delta = min(eps, a[i_src])
                a[i_src] -= delta
                a[i_dst] += delta
            else:
                delta = min(-eps, a[i_dst])
                a[i_dst] -= delta
                a[i_src] += delta
            # No projection required – L1 norm unchanged and all entries stay ≥0
        else:
            # ----------------------------------------------------------
            # Gradient descent on the active (near‑maximal) convolution entries
            b = np.convolve(a, a)               # length 2n‑1
            max_b = float(b.max())
            # indices whose value is close to the maximum (within 3 %)
            active_idx = np.where(b >= max_b * 0.97)[0]
            # limit to a reasonable number for speed
            if active_idx.size > 15:
                active_idx = np.array([int(np.argmax(b))])

            grad = np.zeros_like(a)

            for k in active_idx:
                lo = max(0, k - (n - 1))
                hi = min(k, n - 1)
                idx = np.arange(lo, hi + 1, dtype=int)
                # sub‑gradient of b_k = Σ a_i a_{k-i}
                grad[idx] += 2.0 * a[k - idx]

            # Step size (decays with iterations)
            eta = step_factor / (1.0 + iteration * decay)
            a_candidate = a - eta * grad

            # Project back onto the feasible simplex
            a = _project_to_simplex(a_candidate, target_l1)

        # --------------------------------------------------------------
        # Periodic LP “push‑away” step (if SciPy is available)
        if _HAVE_SCIENTIFIC and iteration % lp_interval == 0:
            # recompute the current maximal convolution value
            b = np.convolve(a, a)
            cur_max = float(b.max())

            g = _solve_lp_max_sum(a, cur_max, row_idx, col_idx)
            sum_g = g.sum()
            if sum_g > 1e-12:                         # to avoid division by zero
                # Scale g to have the required L1‑norm
                g = g * (target_l1 / sum_g)
                # Convex combination – move partway towards the LP solution
                a = (1.0 - lp_mix) * a + lp_mix * g
                # Project again to be safe (numerical drift)
                a = _project_to_simplex(a, target_l1)

        # --------------------------------------------------------------
        # Evaluate current candidate
        cur_score = evaluate_sequence(a.tolist())

        if cur_score < best_score - 1e-9:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 200 == 0:
                print(f"[{iteration:07d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # --------------------------------------------------------------
        # Restart if stuck for too long
        if no_improve >= restart_threshold:
            a = _project_to_simplex(np.random.rand(n), target_l1)
            no_improve = 0
            step_factor = 0.8
            print(f"[{iteration:07d}] RESTART (no improvement)")

        # Occasionally shrink the base step factor to fine‑tune later
        if iteration % 5000 == 0:
            step_factor *= 0.85
            print(f"[{iteration:07d}] step_factor -> {step_factor:.4f}")

        # Light progress output
        if iteration % 2000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:07d}] elapsed={elapsed:.1f}s  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final local refinement (hill‑climbing / tiny mass moves)
    a = best_seq.copy()
    for _ in range(final_refine_iters):
        i_src, i_dst = np.random.choice(n, 2, replace=False)
        eps = a[i_src] * 0.01                     # move 1 % of source mass
        if eps <= 0:
            continue
        a_candidate = a.copy()
        a_candidate[i_src] -= eps
        a_candidate[i_dst] += eps
        cand_score = evaluate_sequence(a_candidate.tolist())
        if cand_score < best_score - 1e-12:
            a = a_candidate
            best_seq = a_candidate.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list as required by the external harness
    return best_seq.tolist()