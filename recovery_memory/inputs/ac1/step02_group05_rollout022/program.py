"""
Propose a step‑function with a low ℓ∞‑convolution bound.

The evaluation function returns the maximum entry of the self‑convolution
(the ℓ∞‑norm of a ⊛ a) once the sequence is normalised to an ℓ¹‑norm of
√(2 n).  The algorithm is an iterative “LP‑driven” improvement:

*   Start from a feasible non‑negative sequence a (uniform or the previous
    best `height_sequence_1`), projected onto the simplex
    {x≥0, Σx = √(2 n)}.

*   For the current a compute M = max_k (a ⊛ a)_k.

*   Solve the linear program
        maximise   1ᵀg
        s.t.       a ⊛ g ≤ M        (component‑wise)
                   g ≥ 0
  The constraint matrix for the convolution is a simple Toeplitz matrix;
  it is built once (row/col indices) and only the data vector (the
  coefficients a_i) changes each iteration.

*   The LP solution g₀ typically has a larger ℓ¹‑mass than a.  Rescale it to
    the required total mass:
        g = (√(2 n) / Σg₀) · g₀ .
    By construction a ⊛ g ≤ M, so using g cannot increase the bound.

*   Update a by a back‑tracking line search on the convex combination
        aᵐᵒₙₑ = (1‑τ)a + τg  (τ∈(0,1]),
    accepting the largest τ that does **not** increase the current bound.
    This guarantees a monotone non‑increase of the objective.

*   Occasionally perform cheap random mass‑transfer moves and restart from
    the best‑known sequence when stagnation is observed.

*   After the time budget is exhausted, a short deterministic hill‑climbing
    phase (pairwise ε‑transfers) is applied to shave off any remaining
    slack.

The routine returns the best sequence seen within the allotted time.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """
    Euclidean projection of v onto the simplex {x≥0, Σx = z}.
    """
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
    theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    # enforce exact sum (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Search for a non‑negative step function minimising `evaluate_sequence`.
    The search runs for at most `budget_s` seconds and returns the best
    sequence found.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a safety buffer for clean termination
    deadline = start_time + budget_s - 5.0

    # --------------------------------------------------------------
    # Problem size --------------------------------------------------
    if 'height_sequence_1' in globals():
        base = np.asarray(height_sequence_1, dtype=float)
        n = base.size
        a = np.maximum(base, 0.0)
        # normalise to the required ℓ¹‑norm √(2 n)
        target_sum = math.sqrt(2.0 * n)
        a = a * target_sum / a.sum()
    else:
        # default: 2000 entries, uniform start
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        a = np.full(n, target_sum / n, dtype=float)
        # add a tiny perturbation to break perfect symmetry
        a += np.random.randn(n) * (target_sum * 1e-4)
        a = np.maximum(a, 0.0)
        a = a * target_sum / a.sum()

    # --------------------------------------------------------------
    # Pre‑compute the sparse structure of the convolution matrix ---
    #   rows[i*n:(i+1)*n] = i, i+1, …, i+n‑1
    #   cols[i*n:(i+1)*n] = i repeated n times
    rows = np.empty(n * n, dtype=int)
    cols = np.empty(n * n, dtype=int)
    for i in range(n):
        start = i * n
        end = start + n
        rows[start:end] = np.arange(i, i + n, dtype=int)
        cols[start:end] = i
    shape = (2 * n - 1, n)          # convolution length × n

    # --------------------------------------------------------------
    # Book‑keeping --------------------------------------------------
    best_seq = a.copy()
    best_M = float(np.max(np.convolve(a, a)))
    best_score = evaluate_sequence(best_seq.tolist())

    print(f"[INIT] n={n}, initial max‑conv={best_M:.6f}")

    iteration = 0
    no_improve = 0
    restart_patience = 1500          # iterations without improvement → restart
    random_move_prob = 0.07          # probability of a random mass‑transfer
    max_line_search_iters = 12       # back‑tracking depth

    # --------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # ----- 1) current bound ------------------------------------
        conv = np.convolve(a, a)
        M = float(conv.max())

        # store best if improved
        if M < best_M - 1e-12:
            best_M = M
            best_seq = a.copy()
            best_score = evaluate_sequence(best_seq.tolist())
            no_improve = 0
            if iteration % 50 == 0:
                print(f"[{iteration:06d}] NEW BEST   max‑conv={best_M:.6f}")
        else:
            no_improve += 1

        # ----- 2) build the LP matrix (data changes each iteration) ---
        # data = repeat each a[i] exactly n times, respecting the order
        data = np.repeat(a, n)
        A = csr_matrix((data, (rows, cols)), shape=shape)

        # ----- 3) solve the linear program -------------------------
        # maximise 1ᵀg  <=> minimise -1ᵀg
        c = -np.ones(n, dtype=float)
        b_ub = np.full(shape[0], M, dtype=float)
        # use HiGHS (fast, supports sparse matrices)
        res = linprog(c, A_ub=A, b_ub=b_ub,
                      bounds=[(0, None)] * n,
                      method='highs',
                      options={'presolve': True, 'time_limit': max(0.0, deadline - time.time())})
        if not res.success:
            # fallback: skip this iteration (very rare)
            continue

        g0 = res.x
        sum_g0 = np.sum(g0)
        if sum_g0 <= 1e-12:
            continue

        # ----- 4) rescale to the required ℓ¹‑norm --------------------
        scale = target_sum / sum_g0
        g = g0 * scale          # now Σg = target_sum and a⊛g ≤ M

        # ----- 5) convex combination with back‑tracking -------------
        # we look for the largest τ ∈ (0,1] such that the bound does not increase
        tau = 1.0
        for _ in range(max_line_search_iters):
            a_candidate = (1.0 - tau) * a + tau * g
            conv_cand = np.convolve(a_candidate, a_candidate)
            M_cand = float(conv_cand.max())
            if M_cand <= M + 1e-12:          # accept (allow tiny numerical rise)
                a = a_candidate
                break
            tau *= 0.5                         # back‑track
        # if τ becomes very small we leave a unchanged

        # ----- 6) occasional random mass‑transfer move -------------
        if np.random.rand() < random_move_prob:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * (np.random.rand() * 0.12)   # up to 12 % of source
            a[i] -= delta
            a[j] += delta
            # total mass unchanged, non‑negativity preserved

        # ----- 7) stagnation handling -------------------------------
        if no_improve >= restart_patience:
            # perturb the best solution slightly and resume
            noise = np.random.randn(n) * (target_sum * 0.01)
            a = best_seq + noise
            a = np.maximum(a, 0.0)
            a = a * target_sum / a.sum()
            no_improve = 0
            print(f"[{iteration:06d}] RESTART (stagnation)")

        # ----- 8) progress report ----------------------------------
        if iteration % 200 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s, best={best_M:.6f}")

    # ------------------------------------------------------------------
    # Final deterministic hill‑climbing phase
    a = best_seq.copy()
    for _ in range(3000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01         # move 1 % of source mass
        if eps <= 0.0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps
        cand_M = float(np.max(np.convolve(a_candidate, a_candidate)))
        if cand_M < best_M - 1e-12:
            a = a_candidate
            best_M = cand_M
            best_seq = a.copy()
            best_score = evaluate_sequence(best_seq.tolist())

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best max‑conv={best_M:.6f}")

    # Return a plain Python list as required by the external harness
    return best_seq.tolist()