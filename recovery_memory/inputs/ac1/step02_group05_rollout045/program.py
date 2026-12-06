"""
Propose a step‑function that minimizes ``evaluate_sequence``.

Algorithm (high‑level)
----------------------
1. **Initialization** – start from the previously discovered sequence
   ``height_sequence_1`` if it exists, otherwise from a random vector.
   The vector is projected onto the simplex
   {x≥0, Σx = √(2 n)} (the normalization used by ``evaluate_sequence``).

2. **Iterative LP‑based smoothing** – at each iteration:
   * compute the self‑convolution b = a ⊛ a and its peak M = max(b);
   * build the linear system A·g ≤ M which encodes the constraints
     (a * g)_k ≤ M for all k (the convolution is linear in g);
   * solve the LP  ``max Σ g_j``  subject to  ``A·g ≤ M``  and  ``g≥0``.
     The LP solution g tries to place as much mass as possible while
     respecting the current worst‑case convolution value M.
   * scale g to the required ℓ₁‑norm (√(2 n)) and mix it with the
     current iterate a: ``a ← (1‑t)·a + t·g``.  The mixing coefficient t
     starts at 0.5 and slowly decays – this guarantees a monotone
     non‑increase of the peak M (the classic “alternating minimisation”
     described in the statement).

3. **Stagnation handling** – if the best peak has not improved for a
   configurable number of iterations we perturb the current best
   solution by Gaussian noise and restart the mixing coefficient.

4. **Final hill‑climbing** – after the time budget is exhausted we perform
   a cheap deterministic local search: repeatedly transfer a small
   fraction of mass from one index to another and keep the move if it
   strictly lowers the evaluation score.

All operations are vectorised with NumPy; the convolution required by
the LP is built once per iteration using a simple Toeplitz‑like layout.
The LP is solved with SciPy’s high‑performance “highs” solver.
The whole procedure runs for at most ``budget_s`` seconds and returns
the best sequence found.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x≥0, Σx = z}."""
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
    # Numerical guard – enforce exact sum
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _conv_self(a: np.ndarray) -> np.ndarray:
    """Linear self‑convolution a ⊛ a (full length)."""
    return np.convolve(a, a)


# ----------------------------------------------------------------------
def _make_conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build the matrix A such that (f * g)_k = (A @ g)_k.
    For each column j, rows j … j+len(f)-1 contain f.
    """
    n = f.size
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j:j + n, j] = f
    return A


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 123, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises ``evaluate_sequence``.
    The routine runs for at most ``budget_s`` seconds and returns the best
    sequence (as a plain Python list) discovered.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a small safety margin so we finish cleanly
    deadline = start_time + budget_s - 2.0

    # --------------------------------------------------------------
    # Problem size – reuse previous construction if available
    if "height_sequence_1" in globals():
        base = np.asarray(height_sequence_1, dtype=float)
        n = base.size
        a = base.copy()
    else:
        n = 2000                # a comfortable size for the LP approach
        a = np.random.rand(n)

    # Normalise to the required ℓ₁‑norm (√(2 n))
    target_sum = math.sqrt(2.0 * n)
    a = _project_to_simplex(a, target_sum)

    # --------------------------------------------------------------
    # Book‑keeping
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # Mixing coefficient (how much of the LP solution we accept each step)
    t_mix = 0.5
    t_min = 0.05
    t_decay = 0.995

    # Stagnation detection
    no_improve = 0
    patience = 2200            # iterations without improvement → restart

    iteration = 0

    # --------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # ----- (1) current convolution peak ---------------------------------
        b = _conv_self(a)
        M = float(b.max())
        cur_score = M  # because sum(a)=√(2n) ⇒ evaluate_sequence returns max(b)

        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 100 == 0:
                print(f"[{iteration:06d}] NEW BEST  max={best_score:.6f}")
        else:
            no_improve += 1

        # ----- (2) build LP matrix (A·g ≤ M) --------------------------------
        A = _make_conv_matrix(a)               # shape (2n‑1, n)

        # ----- (3) solve LP: maximise Σg  subject to  A·g ≤ M, g≥0 ----------
        c = -np.ones(n, dtype=np.float64)      # linprog minimises c·g ⇒ maximise Σg
        bounds = [(0, None)] * n
        res = linprog(c,
                      A_ub=A,
                      b_ub=np.full(2 * n - 1, M, dtype=np.float64),
                      bounds=bounds,
                      method='highs',
                      options={'presolve': True, 'time_limit': 60})

        if not res.success:
            # LP should always succeed (g = a is feasible).  If it does not,
            # fall back to a tiny random mass‑transfer to keep the process alive.
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * 0.1
            a[i] -= delta
            a[j] += delta
            a = _project_to_simplex(a, target_sum)
        else:
            g = res.x
            sum_g = g.sum()
            if sum_g > 0:
                # rescale to the required ℓ₁‑norm
                g = g * (target_sum / sum_g)

                # ----- (4) convex mixing (guarantees non‑increase of M) -----
                a = (1.0 - t_mix) * a + t_mix * g
                a = _project_to_simplex(a, target_sum)

                # decay the mixing weight – we move less aggressively as we converge
                t_mix = max(t_min, t_mix * t_decay)

        # ----- (5) restart if we are stuck -----------------------------------
        if no_improve >= patience:
            # perturb the current best solution; keep the total mass exactly target_sum
            noise = np.random.randn(n) * (target_sum * 0.02)
            a = best_seq + noise
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            t_mix = 0.5
            no_improve = 0
            print(f"[{iteration:06d}] RESTART (stagnation)")

        # occasional progress report
        if iteration % 250 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s best={best_score:.6f}")

    # ----------------------------------------------------------------------
    # Final local refinement – cheap deterministic hill‑climbing
    a = best_seq.copy()
    refine_iters = 3000
    for _ in range(refine_iters):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01
        if eps <= 0.0:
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
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, final_score={best_score:.6f}")

    # Return a plain Python list as required by the external harness
    return best_seq.tolist()