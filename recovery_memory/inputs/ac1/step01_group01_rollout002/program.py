"""
Propose a step‑function sequence that minimizes ``evaluate_sequence``.

Algorithm
---------
* Initialise a non‑negative vector ``a`` on the simplex
  (ℓ₁‑norm = √(2·n)).  If ``height_sequence_1`` exists we start from it,
  otherwise we use a random simplex point.

* The main loop alternates two complementary moves:

  1. **Linear‑programming (LP) move** – given the current
     sequence ``a`` with maximal self‑convolution value ``M``,
     solve the LP

         maximise   Σ g_j
         subject to g_j ≥ 0
                    (a * g)_k ≤ M   for all k

     (the constraints are linear in ``g``).  The LP is built once
     using a sparse convolution matrix; on each iteration we only
     replace the data block of that matrix with the current ``a``.
     The LP solution ``g₀`` is rescaled to the required ℓ₁‑norm
     ``√(2·n)`` producing ``g``.  ``g`` (and a few convex blends of
     ``a`` and ``g``) are evaluated – any improvement replaces the
     current best sequence.

  2. **Projected gradient / random mass‑transfer move** – if the LP
     does not improve the best score, we take a cheap exploratory step:
     either a random transfer of a small amount of mass between two
     positions or a sub‑gradient step that reduces the current peak of
     ``a*a``.  The result is projected back onto the simplex.

* If the algorithm makes no progress for many iterations a full
  random restart is performed.

* After the time budget is almost exhausted a short hill‑climbing
  phase makes tiny mass‑transfer moves to polish the solution.

The loop respects the 1000 s time budget (a 5 s safety margin) and
always returns the best sequence (as a plain list) found so far.
"""

import time
import math
import random
import numpy as np

# ----------------------------------------------------------------------
# Simplex projection (used for initialisation, random moves and gradient steps)
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = z}."""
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
    # enforce exact sum (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
# Pre‑compute the sparsity pattern of the convolution constraints:
#   (a * g)_k = Σ_i a_i * g_{k-i}
def _prepare_convolution_indices(n: int):
    """Return row indices, column indices and the index of a_i needed for each entry."""
    rows = []
    cols = []
    a_idx = []      # i = k - j
    for k in range(2 * n - 1):
        j_start = max(0, k - (n - 1))
        j_end = min(k, n - 1)
        for j in range(j_start, j_end + 1):
            rows.append(k)
            cols.append(j)
            a_idx.append(k - j)
    rows = np.array(rows, dtype=np.int32)
    cols = np.array(cols, dtype=np.int32)
    a_idx = np.array(a_idx, dtype=np.int32)
    return rows, cols, a_idx


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 12345, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative sequence that minimises ``evaluate_sequence``.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    budget_s : int
        Time budget in seconds (the function will stop a few seconds
        before this deadline).

    Returns
    -------
    list[float]
        The best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # keep a safety margin

    # ------------------------------------------------------------------
    # Determine problem size
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        # Reasonable fallback – a few thousand entries give enough freedom
        n = 2000
        base_seq = None

    target_l1 = math.sqrt(2.0 * n)          # required ℓ₁‑norm

    # ------------------------------------------------------------------
    # Initial vector on the simplex
    if base_seq is not None and np.random.rand() < 0.5:
        a = base_seq.copy()
        s = a.sum()
        a = a * (target_l1 / s) if s > 0 else np.full(n, target_l1 / n)
    else:
        a = _project_to_simplex(np.random.rand(n), target_l1)

    # ------------------------------------------------------------------
    # Keep track of best solution
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # Try to import SciPy – needed for the LP move
    try:
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix
        SCIPY_OK = True
        # Pre‑compute convolution matrix pattern (rows, cols, a‑indices)
        rows, cols, a_idx = _prepare_convolution_indices(n)
        # Placeholder data array – will be overwritten each iteration
        data_placeholder = np.empty_like(a_idx, dtype=np.float64)
        A_template = csr_matrix((data_placeholder, (rows, cols)),
                                shape=(2 * n - 1, n))
        c_obj = -np.ones(n, dtype=np.float64)          # maximise Σ g_j  → minimise -Σ g_j
        bounds = [(0, None)] * n
    except Exception as exc:  # pragma: no cover
        SCIPY_OK = False
        print("[WARN] SciPy not available – LP moves disabled:", exc)

    # ------------------------------------------------------------------
    # Parameters for the search
    iter_no = 0
    no_improve = 0
    restart_thresh = 4000
    grad_step_factor = 0.6
    grad_decay = 1e-3
    prob_random_move = 0.15
    max_blend_trials = 4          # how many convex blends to test after LP
    # ------------------------------------------------------------------
    while time.time() < deadline:
        iter_no += 1

        # --------------------------------------------------------------
        # Current maximal self‑convolution (M) – also the evaluation value
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iter_no % 100 == 0:
                print(f"[{iter_no:06d}] NEW BEST  score={best_score:.6f}")

        # --------------------------------------------------------------
        # Decide whether to attempt an LP move (more expensive) or a cheap move
        do_lp = SCIPY_OK and (np.random.rand() < 0.6)   # 60 % of iterations try LP
        improved_this_iter = False

        if do_lp:
            # ---- LP MOVE ------------------------------------------------
            # Update the data block of the convolution matrix with the current a
            A_template.data = a[a_idx]

            # Right‑hand side: all constraints must be ≤ M (=cur_score)
            b_ub = np.full(2 * n - 1, cur_score, dtype=np.float64)

            # Solve LP
            res = linprog(c_obj, A_ub=A_template, b_ub=b_ub,
                          bounds=bounds, method='highs', options={'presolve': True})
            if res.success:
                g0 = res.x
                sum_g0 = g0.sum()
                if sum_g0 > 0:
                    # Rescale to the required ℓ₁‑norm
                    g = g0 * (target_l1 / sum_g0)

                    # Evaluate plain g
                    cand_score = evaluate_sequence(g.tolist())
                    if cand_score < best_score - 1e-12:
                        best_score = cand_score
                        best_seq = g.copy()
                        a = g.copy()
                        improved_this_iter = True
                        no_improve = 0
                        if iter_no % 100 == 0:
                            print(f"[{iter_no:06d}] LP‑gain  score={best_score:.6f}")
                    else:
                        # Try a few convex blends (1‑t)*a + t*g
                        for t in np.linspace(0.15, 0.6, max_blend_trials):
                            cand = (1.0 - t) * a + t * g
                            cand_score = evaluate_sequence(cand.tolist())
                            if cand_score < best_score - 1e-12:
                                best_score = cand_score
                                best_seq = cand.copy()
                                a = cand.copy()
                                improved_this_iter = True
                                no_improve = 0
                                if iter_no % 100 == 0:
                                    print(f"[{iter_no:06d}] blend t={t:.2f}  score={best_score:.6f}")
                                break
            # if LP fails or no improvement, fall back to cheap move below

        # --------------------------------------------------------------
        # Cheap exploratory move (random mass transfer or gradient step)
        if not improved_this_iter:
            if np.random.rand() < prob_random_move:
                # ----- Random mass transfer ---------------------------------
                i, j = np.random.choice(n, 2, replace=False)
                # Transfer up to ±10 % of the source entry
                eps = (np.random.rand() - 0.5) * a[i] * 0.2
                if eps > 0:
                    delta = min(eps, a[i])
                    a[i] -= delta
                    a[j] += delta
                else:
                    delta = min(-eps, a[j])
                    a[j] -= delta
                    a[i] += delta
                # No projection needed – ℓ₁‑norm unchanged, non‑negativity kept
            else:
                # ----- Gradient step aimed at the current peak ---------------
                b = np.convolve(a, a)
                k_max = int(np.argmax(b))
                # Sub‑gradient of the peak: (∇b)_i = 2·a_{k_max-i}
                grad = np.zeros_like(a)
                lo = max(0, k_max - (n - 1))
                hi = min(k_max, n - 1)
                idx = np.arange(lo, hi + 1, dtype=int)
                grad[idx] = 2.0 * a[k_max - idx]
                # Step size with a gentle decay
                eta = grad_step_factor / (1.0 + iter_no * grad_decay)
                a_candidate = a - eta * grad
                a = _project_to_simplex(a_candidate, target_l1)

            # Evaluate the candidate after the cheap move
            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score - 1e-12:
                best_score = cur_score
                best_seq = a.copy()
                no_improve = 0
                if iter_no % 100 == 0:
                    print(f"[{iter_no:06d}] cheap move improved  score={best_score:.6f}")
            else:
                no_improve += 1

        # --------------------------------------------------------------
        # Restart if we have been stuck for a long time
        if no_improve >= restart_thresh:
            a = _project_to_simplex(np.random.rand(n), target_l1)
            no_improve = 0
            grad_step_factor = 0.6
            print(f"[{iter_no:06d}] RESTART (no improvement)")

        # Periodic diagnostics
        if iter_no % 2000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iter_no:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final polishing – tiny random transfers (hill‑climbing)
    a = best_seq.copy()
    remaining = deadline - time.time()
    # Use any leftover time (up to ~5 s) for polishing
    if remaining > 1.0:
        refine_iters = int(min(3000, remaining * 200))   # a few thousand cheap steps
        for _ in range(refine_iters):
            i, j = np.random.choice(n, 2, replace=False)
            if a[i] == 0:
                continue
            eps = a[i] * 0.01               # move 1 % of source
            a_candidate = a.copy()
            a_candidate[i] -= eps
            a_candidate[j] += eps
            cand_score = evaluate_sequence(a_candidate.tolist())
            if cand_score < best_score - 1e-13:
                best_score = cand_score
                best_seq = a_candidate.copy()
                a = a_candidate

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iter_no}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list as required by the harness
    return best_seq.tolist()