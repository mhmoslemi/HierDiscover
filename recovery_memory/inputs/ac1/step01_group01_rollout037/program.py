"""
LP‑guided alternating optimisation for the step‑function problem.

The algorithm follows the “alternating linear program” idea:
* Keep a non‑negative vector `f` with ℓ1‑norm √(2 n).
* Let M = max(f*f) (the quantity we want to minimise).
* Solve a linear programme that finds a vector `g` (also non‑negative)
  maximising its ℓ1‑norm while respecting the *active* convolution
  constraints  f*g ≤ M.
* Rescale `g` to the required ℓ1‑norm and replace `f` by a convex
  combination (1‑t)·f + t·g.
* Repeat while time permits, restarting if no improvement is seen.
* A cheap hill‑climbing refinement is performed at the end.

The score of a sequence is simply max(f*f) because the evaluation function
returns 2 n·max/(∑a)² and the ℓ1‑norm is fixed to √(2 n).  All
operations stay in the feasible region (non‑negative, bounded, ℓ1‑norm)
and therefore the external `evaluate_sequence` can be called only for the
final answer (the intermediate scores are computed directly).
"""

import time
import math
import random
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x ≥ 0, sum(x)=z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # Enforce exact sum for numerical safety
    w *= z / (w.sum() + 1e-20)
    return w


def _max_convolution(a: np.ndarray) -> float:
    """Return max_k (a*a)[k] – the quantity we are minimising."""
    return float(np.max(np.convolve(a, a)))


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step sequence that minimises
    `evaluate_sequence`.  The method uses an alternating LP/convex‑combination
    scheme described in the docstring above.  It runs for at most
    `budget_s` seconds and returns the best sequence found.
    """
    # --------------------------------------------------------------
    # Imports that may be optional
    try:
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix
        SCIPY_AVAILABLE = True
    except Exception:                  # pragma: no cover
        SCIPY_AVAILABLE = False
        print("[INFO] SciPy not available – falling back to simple random search.")

    # --------------------------------------------------------------
    # Reproducibility
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # a few seconds margin

    # --------------------------------------------------------------
    # Problem size
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        # fallback – a modest size that still yields a decent bound
        n = 1800
        base_seq = None

    target_l1 = math.sqrt(2.0 * n)

    # --------------------------------------------------------------
    # Initialise a feasible point on the ℓ1‑simplex
    if base_seq is not None and np.random.rand() < 0.7:
        f = base_seq.astype(float).copy()
        s = f.sum()
        if s > 0:
            f *= (target_l1 / s)
        else:
            f = np.full(n, target_l1 / n)
    else:
        rnd = np.random.rand(n)
        f = _project_to_simplex(rnd, target_l1)

    f = np.maximum(f, 0.0)                      # safety

    best_seq = f.copy()
    best_score = _max_convolution(best_seq)
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # --------------------------------------------------------------
    # Hyper‑parameters
    max_outer_iters = 3000                      # generous upper bound
    t_step = 0.20                               # mixing weight
    min_active = max(30, int(0.015 * n))        # at least a few constraints
    no_improve_limit = 1500                     # restart after this many bad iters
    prob_random_move = 0.08                     # sporadic exploratory move
    iteration = 0
    no_improve = 0

    # --------------------------------------------------------------
    while time.time() < deadline and iteration < max_outer_iters:
        iteration += 1

        # ----------------------------------------------------------
        # Current convolution peak
        conv_f = np.convolve(f, f)
        M = float(conv_f.max())

        # Record improvement
        if M < best_score - 1e-12:
            best_score = M
            best_seq = f.copy()
            no_improve = 0
            if iteration % 20 == 0:
                print(f"[{iteration:05d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # ----------------------------------------------------------
        # Occasionally perform a cheap random mass‑transfer (exploration)
        if np.random.rand() < prob_random_move:
            i, j = np.random.choice(n, 2, replace=False)
            eps = f[i] * 0.1 * (np.random.rand() - 0.5)   # up to ±5 % of a_i
            if eps > 0:
                delta = min(eps, f[i])
                f[i] -= delta
                f[j] += delta
            else:
                delta = min(-eps, f[j])
                f[j] -= delta
                f[i] += delta
            # (ℓ1‑norm unchanged, non‑negativity preserved)
            continue

        # ----------------------------------------------------------
        # Build the active set of constraints (indices where the peak is tight)
        thresh = M * 0.99
        active_idx = np.where(conv_f >= thresh)[0]

        # Ensure a minimal number of constraints – take the global top values
        if active_idx.size < min_active:
            L = min(min_active * 2, conv_f.size)
            top_idx = np.argpartition(conv_f, -L)[-L:]
            active_idx = np.unique(np.concatenate([active_idx, top_idx]))

        # ----------------------------------------------------------
        # Linear programme: maximise sum(g)  subject  f * g ≤ M  ,  g ≥ 0
        # Build a sparse constraint matrix A where A[k, j] = f[k‑j] (if in range)
        if SCIPY_AVAILABLE:
            rows = []
            cols = []
            data = []
            for row_id, k in enumerate(active_idx):
                lo = max(0, k - (n - 1))
                hi = min(k, n - 1)
                # j runs over the admissible g‑indices
                for j in range(lo, hi + 1):
                    rows.append(row_id)
                    cols.append(j)
                    data.append(f[k - j])          # coefficient f_i with i = k‑j
            A = csr_matrix((data, (rows, cols)), shape=(len(active_idx), n))
            b = np.full(len(active_idx), M, dtype=float)

            # maximise sum(g)  →  minimise -1·g
            c = -np.ones(n, dtype=float)

            # Solve – using the high‑performance HiGHS interior‑point solver
            res = linprog(c, A_ub=A, b_ub=b,
                          bounds=[(0, None)] * n,
                          method='highs',
                          options={'presolve': True, 'time_limit': 10})
            if res.success:
                g0 = res.x
                sum_g0 = g0.sum()
                if sum_g0 > 0:
                    # Rescale to the required ℓ1‑norm
                    scale = target_l1 / sum_g0
                    g = g0 * scale

                    # Convex combination and re‑projection for safety
                    f = (1.0 - t_step) * f + t_step * g
                    f = _project_to_simplex(f, target_l1)
                else:
                    # Fallback – tiny random redistribution
                    i, j = np.random.choice(n, 2, replace=False)
                    eps = f[i] * 0.05
                    f[i] = max(0.0, f[i] - eps)
                    f[j] += eps
            else:
                # LP failed – use a simple random move
                i, j = np.random.choice(n, 2, replace=False)
                eps = f[i] * 0.05
                f[i] = max(0.0, f[i] - eps)
                f[j] += eps
        else:
            # SciPy unavailable – plain random redistribution
            i, j = np.random.choice(n, 2, replace=False)
            eps = f[i] * 0.05
            f[i] = max(0.0, f[i] - eps)
            f[j] += eps

        # ----------------------------------------------------------
        # Small numerical clean‑up (the projection already guarantees sum)
        f = np.maximum(f, 0.0)
        s = f.sum()
        if abs(s - target_l1) > 1e-8:
            f = f * (target_l1 / s)

        # ----------------------------------------------------------
        # Restart if we have been stuck for a long time
        if no_improve >= no_improve_limit:
            rnd = np.random.rand(n)
            f = _project_to_simplex(rnd, target_l1)
            no_improve = 0
            print(f"[{iteration:05d}] RESTART (no improvement)")

        # ----------------------------------------------------------
        # Slowly decay the mixing weight – helps fine‑tuning later
        t_step = max(0.05, t_step * 0.9995)

        # Light progress report every few thousand iterations
        if iteration % 1000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:05d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final cheap hill‑climbing refinement (still respects ℓ1‑norm)
    # --------------------------------------------------------------
    remaining = deadline - time.time()
    if remaining > 0.5:
        refine_iters = int(min(10000, remaining * 1500))   # ≈1500 trials per second
        a = best_seq.copy()
        for _ in range(refine_iters):
            i, j = np.random.choice(n, 2, replace=False)
            eps = a[i] * 0.01
            if eps <= 0:
                continue
            a_candidate = a.copy()
            a_candidate[i] -= eps
            a_candidate[j] += eps
            cand_score = _max_convolution(a_candidate)
            if cand_score < best_score - 1e-12:
                a = a_candidate
                best_seq = a_candidate
                best_score = cand_score
        # ensure exact ℓ1‑norm after the refinement
        best_seq = _project_to_simplex(best_seq, target_l1)

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list – the external harness will feed it to
    # `evaluate_sequence`.
    return best_seq.tolist()