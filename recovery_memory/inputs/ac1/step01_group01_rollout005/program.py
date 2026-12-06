"""
Hybrid optimisation for the step‑function minimisation problem.

The algorithm blends three ideas:
  1. Projected gradient descent where the sub‑gradient is the sum of
     contributions from *all* convolution entries that are within a
     tiny tolerance of the current maximum.
  2. Every few thousand iterations a linear programme is solved:
     maximise the ℓ₁‑mass of a new vector g under the linear constraints
     (f * g)≤M, where M is the present convolution peak.  The solution
     is scaled to the target ℓ₁‑norm and mixed into the current point.
  3. Random mass‑transfer moves, occasional restarts and a final
     tiny‑transfer hill‑climb polish the solution.

The search runs for at most ``budget_s`` seconds and returns the best
sequence (as a plain Python list) found during the run.
"""

import time
import math
import numpy as np

# SciPy is permitted in the competition environment.
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """
    Euclidean projection of a vector onto the simplex
    { x ≥ 0, sum(x) = z }.
    """
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    # sort in descending order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    w_sum = w.sum()
    if w_sum > 0:
        w *= z / w_sum  # enforce exact sum (numeric safety)
    return w


def _solve_lp_max_sum(f: np.ndarray, M: float, target_sum: float):
    """
    Linear programme:
        maximise   sum(g)
        subject to conv(f,g) ≤ M   (element‑wise)
                   g ≥ 0
    Returns a scaled feasible g with ℓ₁‑norm = target_sum,
    or ``None`` if the solver fails.
    """
    n = f.shape[0]
    rows = []
    cols = []
    data = []
    # Build sparse constraint matrix A_ub where (A_ub @ g)_k = (f * g)_k
    for k in range(2 * n - 1):
        lo = max(0, k - (n - 1))
        hi = min(k, n - 1)
        for j in range(lo, hi + 1):
            rows.append(k)
            cols.append(j)
            data.append(f[k - j])
    A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    b_ub = np.full(2 * n - 1, M, dtype=float)
    c = -np.ones(n)               # minimise -sum(g)  → maximise sum(g)
    bounds = [(0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        return None
    g = np.maximum(res.x, 0.0)
    s = g.sum()
    if s <= 0:
        return None
    scale = target_sum / s
    return g * scale


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function minimising ``evaluate_sequence``.
    The routine respects the time budget and returns the best sequence found.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # small safety margin

    # ------------------------------------------------------------------
    # Problem size (use the provided baseline if available)
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.shape[0]
    else:
        n = 2000
        base_seq = None

    target_sum = math.sqrt(2.0 * n)    # desired ℓ₁‑norm (≈√(2n))

    # ------------------------------------------------------------------
    # Initialise a point on the simplex
    if base_seq is not None and np.random.rand() < 0.5:
        a = base_seq.copy()
        s = a.sum()
        if s == 0:
            a = np.full(n, target_sum / n)
        else:
            a = a * (target_sum / s)
    else:
        a = _project_to_simplex(np.random.rand(n), target_sum)

    a = np.maximum(a, 0.0)

    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, init_score={best_score:.6f}")

    # ------------------------------------------------------------------
    # Hyper‑parameters
    iteration = 0
    no_improve = 0
    step_factor = 1.0          # base step size multiplier
    decay = 5e-5               # decays step size slowly
    prob_random_move = 0.07    # frequency of pure random transfers
    restart_threshold = 8000   # iterations without improvement before restart
    lp_interval = 4000         # how often to invoke the LP refinement
    mix_t = 0.3                # convex‑mixing weight for the LP result
    eps_grad_rel = 1e-12       # tolerance for “near‑maximal” convolution entries

    # ------------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # --------------------------------------------------------------
        # 1️⃣ Random exploratory mass transfer
        if np.random.rand() < prob_random_move:
            i, j = np.random.choice(n, 2, replace=False)
            if a[i] > 0:
                delta = a[i] * (np.random.rand() * 0.2)   # up to 20 % of source
                a[i] -= delta
                a[j] += delta
        else:
            # ----------------------------------------------------------
            # 2️⃣ Projected gradient step (aggregated over all near‑max peaks)
            b = np.convolve(a, a)
            max_b = b.max()
            tol = max_b * eps_grad_rel
            ks = np.where(b >= max_b - tol)[0]

            grad = np.zeros_like(a)
            for k in ks:
                lo = max(0, k - (n - 1))
                hi = min(k, n - 1)
                idx = np.arange(lo, hi + 1)
                grad[idx] += 2.0 * a[k - idx]

            eta = step_factor / (1.0 + iteration * decay)
            a_candidate = a - eta * grad
            a = _project_to_simplex(a_candidate, target_sum)

        # --------------------------------------------------------------
        # Evaluate current point
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-9:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 100 == 0:
                print(f"[{iteration:06d}] NEW BEST score={best_score:.6f}")
        else:
            no_improve += 1

        # --------------------------------------------------------------
        # 3️⃣ Periodic LP refinement
        if iteration % lp_interval == 0:
            M = np.convolve(a, a).max()
            g_scaled = _solve_lp_max_sum(a, M, target_sum)
            if g_scaled is not None:
                a = (1.0 - mix_t) * a + mix_t * g_scaled
                a = _project_to_simplex(a, target_sum)

                cur_score = evaluate_sequence(a.tolist())
                if cur_score < best_score - 1e-9:
                    best_score = cur_score
                    best_seq = a.copy()
                    no_improve = 0
                    print(f"[{iteration:06d}] LP‑MIX improved score={best_score:.6f}")

        # --------------------------------------------------------------
        # Restart if stuck for a long time
        if no_improve >= restart_threshold:
            a = _project_to_simplex(np.random.rand(n), target_sum)
            no_improve = 0
            step_factor = 1.0
            print(f"[{iteration:06d}] RESTART due to stagnation")

        # --------------------------------------------------------------
        # Decay the step factor periodically (fine‑tuning)
        if iteration % 5000 == 0:
            step_factor *= 0.85
            print(f"[{iteration:06d}] step_factor decayed to {step_factor:.4f}")

        # Light progress output
        if iteration % 2000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final intensive hill‑climbing: tiny deterministic transfers
    a = best_seq.copy()
    for _ in range(500):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.005   # move 0.5 % of the source entry
        if eps <= 0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps
        cand_score = evaluate_sequence(a_candidate.tolist())
        if cand_score < best_score - 1e-12:
            a = a_candidate
            best_seq = a_candidate.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s best_score={best_score:.6f}")
    return best_seq.tolist()