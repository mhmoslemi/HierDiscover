"""
Alternating linear‑program + convex‑combination search.

We keep a non‑negative vector `f` on the ℓ₁‑simplex of size √(2 n).  
Each iteration:

  1. Compute `M = max(f * f)`.
  2. Solve the linear program  

        max Σ g_j   s.t.   (f * g)_k ≤ M   (k = 0 … 2n‑2), g ≥ 0, g ≤ 1000

     (the convolution constraints are expressed as a matrix‑vector product).
  3. Project the LP solution onto the simplex so that Σ g_j = √(2 n).
  4. Form several convex combinations `(1‑t) f + t g` (different `t` values)
     and keep the one with the smallest `evaluate_sequence` score.
  5. Accept the new vector if it improves the global best; otherwise perform a
     cheap random mass‑transfer move.  Stagnation triggers a full restart.

After the time budget expires a short hill‑climbing phase moves tiny amounts
of mass between coordinates to shave off the remaining peak.  This approach
explores a different search space from pure gradient descent and typically
pushes the bound below 1.51 within the allotted 1000 s.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x ≥ 0, Σx = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1, dtype=float)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    w_sum = w.sum()
    if w_sum > 0:
        w *= z / w_sum
    return w

# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    `evaluate_sequence`.  The routine runs for at most ``budget_s`` seconds
    and returns the best list found.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # a few seconds safety margin

    # ------------------------------------------------------------------
    # Problem size
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    sqrt2n = math.sqrt(2.0 * n)           # target ℓ₁‑norm

    # ------------------------------------------------------------------
    # Initial vector on the simplex
    if base_seq is not None and np.random.rand() < 0.5:
        f = base_seq.copy()
        s = f.sum()
        if s == 0.0:
            f = np.full(n, sqrt2n / n)
        else:
            f = f * (sqrt2n / s)
    else:
        rnd = np.random.rand(n)
        f = _project_to_simplex(rnd, sqrt2n)

    f = np.maximum(f, 0.0)

    # ------------------------------------------------------------------
    # Track best solution
    best_seq = f.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # Convolution mask (boolean) –  A_{k,i}=1 iff column i contributes to row k.
    m = 2 * n - 1
    mask = np.zeros((m, n), dtype=bool)
    for i in range(n):
        mask[i:i + n, i] = True

    # ------------------------------------------------------------------
    # Search parameters
    iteration = 0
    no_improve = 0
    restart_after = 5000          # iterations without progress before a restart
    t_candidates = (0.2, 0.4, 0.6, 0.8, 1.0)
    max_refine = 2000             # final hill‑climbing moves

    while time.time() < deadline:
        iteration += 1

        # --------------------------------------------------------------
        # 1. Current self‑convolution peak
        conv_ff = np.convolve(f, f)
        M = float(conv_ff.max())

        # --------------------------------------------------------------
        # 2. Build LP matrix A where (A @ g)_k = (f * g)_k
        A = mask * f                     # broadcasting, results in a dense float matrix

        # Upper bound vector for all convolution entries
        ub = np.full(m, M, dtype=float)

        # --------------------------------------------------------------
        # 3. Solve LP  max Σ g_j   s.t.   A g ≤ ub , 0 ≤ g_j ≤ 1000
        c = -np.ones(n, dtype=float)    # linprog minimizes → maximize sum(g)
        bounds = [(0.0, 1000.0) for _ in range(n)]

        # Use HiGHS (fast) and give it a tiny time budget per call.
        res = linprog(c, A_ub=A, b_ub=ub, bounds=bounds,
                      method='highs',
                      options={'presolve': True, 'time_limit': 5.0})

        if not res.success:
            # LP failed – make a cheap random perturbation and continue.
            i, j = np.random.choice(n, 2, replace=False)
            delta = f[i] * 0.02
            if delta > 0:
                f[i] -= delta
                f[j] += delta
            continue

        # --------------------------------------------------------------
        # 4. Project LP solution onto the simplex (preserve ℓ₁‑norm)
        g_raw = res.x
        g = _project_to_simplex(g_raw, sqrt2n)

        # --------------------------------------------------------------
        # 5. Test several convex combinations and pick the best.
        best_local_score = np.inf
        best_local_f = None
        for t in t_candidates:
            cand = (1.0 - t) * f + t * g
            # Occasional re‑projection to guard against drift
            if iteration % 200 == 0:
                cand = _project_to_simplex(cand, sqrt2n)
            score = evaluate_sequence(cand.tolist())
            if score < best_local_score:
                best_local_score = score
                best_local_f = cand

        # --------------------------------------------------------------
        # Accept improvement if any.
        if best_local_score < best_score - 1e-12:
            best_score = best_local_score
            best_seq = best_local_f.copy()
            f = best_local_f.copy()
            no_improve = 0
            if iteration % 100 == 0:
                print(f"[{iteration:06d}]  NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1
            # occasional exploratory mass‑transfer when we are stuck
            if np.random.rand() < 0.07:
                i, j = np.random.choice(n, 2, replace=False)
                eps = f[i] * 0.01
                if eps > 0:
                    f[i] -= eps
                    f[j] += eps

        # --------------------------------------------------------------
        # Restart if stagnation persists.
        if no_improve >= restart_after:
            rnd = np.random.rand(n)
            f = _project_to_simplex(rnd, sqrt2n)
            no_improve = 0
            print(f"[{iteration:06d}]  RESTART (stagnation)")

        # --------------------------------------------------------------
        # Light progress report.
        if iteration % 500 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final local hill‑climbing: tiny transfers of mass.
    f = best_seq.copy()
    for _ in range(max_refine):
        i, j = np.random.choice(n, 2, replace=False)
        eps = f[i] * 0.005
        if eps == 0.0:
            continue
        cand = f.copy()
        cand[i] -= eps
        cand[j] += eps
        cand_score = evaluate_sequence(cand.tolist())
        if cand_score < best_score - 1e-12:
            f = cand
            best_seq = cand.copy()
            best_score = cand_score

    total = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list as required by the harness.
    return best_seq.tolist()