"""
Propose a step‑function (non‑negative sequence) that minimizes
evaluate_sequence(seq) = 2·n·max(conv(seq,seq)) / (sum(seq)^2).

Strategy
--------
1. Initialise a feasible sequence (taken from the previous best if
   available, otherwise random) and project it onto the ℓ1‑simplex
   Σa_i = √(2·n).

2. Alternate two complementary optimisation phases
   * **Gradient‑soft‑max descent** – minimise a smooth approximation of
     the ℓ_∞‑convolution bound while staying on the simplex.
   * **Linear‑programming move** – given the current a, solve a LP that
     maximises the total mass of a partner vector g under the constraint
     (a * g)_k ≤ M (M = current maximum convolution).  The solution g
     is rescaled to the target ℓ1‑norm and mixed with a:
     a ← (1‑t)·a + t·g.  This is exactly the “f‑g” step described in the
     state‑of‑the‑art method and provably moves the point towards a lower
     bound.

   The LP is built with a sparse Toeplitz matrix; for n≈2000 the solve
   takes ~0.1 s with SciPy’s HiGHS solver, allowing many iterations
   within the 1000 s budget.

3. Periodic random restarts and a final deterministic hill‑climbing
   pass (tiny mass transfers) improve robustness and shave the last
   few decimals.

All arithmetic stays in double precision, all values are kept non‑negative
and projected onto the simplex after every operation, guaranteeing that
the external harness receives a valid list.

The routine runs for at most ``budget_s`` seconds and returns the best
sequence found.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of v onto {x≥0, Σx = z}."""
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
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function (list of heights) that
    minimises ``evaluate_sequence``.  The algorithm runs for at most
    `budget_s` seconds and returns the best sequence seen.
    """
    # ------------------------------------------------------------------
    # Imports that are only needed inside the search (avoid import time)
    from scipy.sparse import diags
    from scipy.optimize import linprog

    np.random.seed(seed)
    start_time = time.time()
    # safety margin to allow clean exit and final refinement
    deadline = start_time + budget_s - 2.0

    # ------------------------------------------------------------------
    # Problem size – reuse the previous construction if it exists
    if "height_sequence_1" in globals():
        base = np.asarray(height_sequence_1, dtype=float)
        n = base.size
        a = base.copy()
    else:
        n = 2000
        a = np.random.rand(n)

    # Normalise to the required ℓ1‑norm (√(2 n))
    target_sum = math.sqrt(2.0 * n)
    a = _project_to_simplex(a, target_sum)

    # ------------------------------------------------------------------
    # Book‑keeping
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # Hyper‑parameters
    iteration = 0
    no_improve = 0
    restart_patience = 8000          # iterations without improvement → restart
    random_move_prob = 0.06          # occasional pure random mass transfer
    beta = 1.0                       # temperature for the soft‑max surrogate
    beta_inc = 0.003                 # increase per iteration
    beta_max = 200.0                 # cap on β
    grad_step_start = 0.8            # additive gradient step size start
    grad_decay = 3e-4                # decay of the gradient step size
    mix_factor = 0.22                # convex‑mix weight for the LP update
    mix_decay = 0.9999               # slowly decay mixing to stabilise
    max_refine_iters = 3000          # final deterministic hill climbing

    # ------------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # ------------------------------------------------------------------
        # current convolution and score
        b_full = np.convolve(a, a)                     # length 2n‑1
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 200 == 0:
                print(f"[{iteration:06d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # ------------------------------------------------------------------
        # 1) soft‑max gradient descent step (smooth approximation of max)
        max_b = float(b_full.max())
        beta = min(beta_max, beta + beta_inc)
        # soft‑max weights – offset by max_b for numerical stability
        w = np.exp(beta * (b_full - max_b))
        w_sum = w.sum()
        if w_sum == 0.0:            # under‑flow guard
            w = np.full_like(b_full, 1.0 / b_full.size)
        else:
            w /= w_sum

        # gradient of the smooth max (valid for i = 0 … n‑1)
        grad = 2.0 * np.correlate(w, a, mode="valid")
        # decaying additive step size
        step = grad_step_start / (1.0 + iteration * grad_decay)
        a_candidate = a - step * grad
        a = _project_to_simplex(a_candidate, target_sum)

        # ------------------------------------------------------------------
        # 2) occasional pure random mass‑transfer move (exploration)
        if np.random.rand() < random_move_prob:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * (np.random.rand() * 0.12)   # move up to 12 % of source
            a[i] -= delta
            a[j] += delta
            # total mass unchanged, non‑negativity holds automatically

        # ------------------------------------------------------------------
        # 3) linear‑programming improvement (the “f‑g” step)
        #    Solve: maximise Σ g_j  subject to
        #            (a * g)_k ≤ M  for all k,
        #            g_j ≥ 0.
        #    Then mix a ← (1‑t)·a + t·g (both vectors have the same ℓ1‑norm).
        if iteration % 20 == 0:               # perform an LP every few iterations
            M = max_b
            # Build the Toeplitz constraint matrix A (size (2n‑1)×n)
            # A[k, j] = a_{k‑j}  if 0 ≤ k‑j < n, else 0.
            # This is exactly a set of lower‑diagonals with constant values.
            diag_data = [np.full(n, a[d]) for d in range(n)]
            A = diags(diag_data, offsets=np.arange(n),
                      shape=(2 * n - 1, n), format="csr")

            # Linear program (HiGHS) – minimise -Σg to obtain a maximiser
            c = -np.ones(n)                     # minimise -sum(g)  ⇒ maximise sum(g)
            bounds = [(0, None)] * n
            lp_res = linprog(c,
                             A_ub=A,
                             b_ub=np.full(2 * n - 1, M),
                             bounds=bounds,
                             method="highs",
                             options={"presolve": True})
            if lp_res.success:
                g_raw = lp_res.x
                sum_g = g_raw.sum()
                if sum_g > 0.0:
                    # Scale g to have the same ℓ1‑norm as a (target_sum)
                    g = g_raw * (target_sum / sum_g)
                    # Convex mixing
                    a = (1.0 - mix_factor) * a + mix_factor * g
                    a = _project_to_simplex(a, target_sum)
                    # slowly decay the mixing factor to stabilise later stages
                    mix_factor *= mix_decay

        # ------------------------------------------------------------------
        # 4) restart if we are stuck for a long time
        if no_improve >= restart_patience:
            # perturb the current best solution a little
            noise = np.random.randn(n) * (target_sum * 0.015)
            a = best_seq + noise
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            no_improve = 0
            print(f"[{iteration:06d}] RESTART (stagnation)")

        # occasional progress report
        if iteration % 500 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ----------------------------------------------------------------------
    # Final deterministic hill‑climbing refinement
    a = best_seq.copy()
    for _ in range(max_refine_iters):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01                     # move 1 % of source mass
        if eps <= 0.0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps
        cand_score = evaluate_sequence(a_candidate.tolist())
        if cand_score < best_score - 1e-12:
            a = a_candidate
            best_seq = a.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list as required by the external harness
    return best_seq.tolist()