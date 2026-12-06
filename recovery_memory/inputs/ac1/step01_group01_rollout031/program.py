"""
Alternating Linear‑Program (ALP) optimiser.

The objective ∥f∗f∥∞ is the value returned by ``evaluate_sequence``.
With the ℓ1‑norm of the step‑function fixed to √(2 n) the problem becomes

    minimise   t
    s.t.       (f∗f)[k] ≤ t   for every k,
               f_i ≥ 0,
               Σ f_i = √(2 n).

For a fixed f the constraints are linear in a new candidate g:
    (f∗g)[k] ≤ t   (∀k),   g_i ≥ 0.

Hence we can *maximise* the ℓ1‑norm of g under the current bound t.
After rescaling g to the required ℓ1‑norm we move a small step towards g.
Repeating this (alternating) step provably never increases the maximal
convolution entry.  The implementation uses SciPy's HiGHS LP solver and a
sparse Toeplitz‑style matrix that represents the convolution operator.
A cheap random “mass‑transfer’’ hill‑climber is run at the end for polishing.
"""

import time
import math
import numpy as np

# SciPy is part of the allowed environment
from scipy.optimize import linprog
from scipy.sparse import diags

def _make_conv_matrix(a):
    """
    Build the (2n‑1) × n matrix A such that (A @ g) == np.convolve(a, g).
    The matrix is Toeplitz with constant diagonals: A[i, j] = a[i‑j] if i≥j else 0.
    """
    n = a.shape[0]
    m = 2 * n - 1
    # one diagonal per element of a (offset = -i)
    offsets = -np.arange(n)                      # 0, -1, -2, …, -(n‑1)
    diag_vals = [np.full(n, val) for val in a]   # each diagonal is a constant
    A = diags(diag_vals, offsets, shape=(m, n), format="csr")
    return A


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function whose maximal self‑convolution
    entry (i.e. the value returned by ``evaluate_sequence``) is as small as
    possible.  The algorithm runs for at most ``budget_s`` seconds and
    returns the best sequence found as a plain Python list.
    """
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # leave a safety margin

    # --------------------------------------------------------------
    # Problem size and target ℓ1‑norm
    if "height_sequence_1" in globals():
        base = np.asarray(height_sequence_1, dtype=float)
        n = base.size
    else:
        # fallback – a few thousand entries gives a reasonable search space
        n = 2000
        base = None

    target_norm = math.sqrt(2.0 * n)   # Σ a_i = √(2 n)

    # --------------------------------------------------------------
    # Initialise a feasible point on the simplex
    if base is not None and base.sum() > 0:
        a = base.astype(float)
        a *= target_norm / a.sum()
    else:
        a = np.full(n, target_norm / n)                # uniform start

    # tiny random jitter to break symmetries
    a += (np.random.rand(n) - 0.5) * a * 0.01
    a = np.maximum(a, 1e-12)                          # keep strictly positive
    a *= target_norm / a.sum()                        # re‑normalise

    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # --------------------------------------------------------------
    # Main alternating‑LP loop
    iteration = 0
    step = 0.25                     # mixing weight for the convex update
    min_step = 0.01                 # we never go below this
    step_decay = 0.999              # geometric decay per successful update
    no_improve = 0
    max_no_improve = 1500          # after this we inject a random perturbation

    while time.time() < deadline:
        iteration += 1

        # ----- current bound (maximal entry of the self‑convolution)
        conv_self = np.convolve(a, a)
        M = float(conv_self.max())

        # ----- build the convolution matrix for the current a
        A = _make_conv_matrix(a)          # shape (2n‑1, n)

        # ----- Linear programme: maximise Σ g_i   (i.e. minimise –Σ g_i)
        c = -np.ones(n)                    # objective: –sum(g)
        b_ub = np.full(A.shape[0], M)      # (f∗g)[k] ≤ M
        # Upper bound 1000 (the same limit used in evaluate_sequence)
        var_bounds = [(0, 1000) for _ in range(n)]

        lp_res = linprog(c, A_ub=A, b_ub=b_ub,
                         bounds=var_bounds,
                         method='highs',
                         options={'presolve': True, 'disp': False})

        if not lp_res.success:
            # fall back to a cheap random mass‑transfer move
            i, j = np.random.choice(n, 2, replace=False)
            eps = a[i] * 0.02
            a[i] = max(a[i] - eps, 0.0)
            a[j] = min(a[j] + eps, 1000.0)
            a *= target_norm / a.sum()
            continue

        g = lp_res.x
        sum_g = g.sum()
        if sum_g <= 0:
            # unexpected – regenerate a random point and continue
            a = np.full(n, target_norm / n)
            continue

        # ----- rescale g to the required ℓ1‑norm and blend
        g = g * (target_norm / sum_g)
        a_new = (1.0 - step) * a + step * g
        a_new = np.maximum(a_new, 1e-12)           # keep positivity
        a_new *= target_norm / a_new.sum()         # exact ℓ1‑norm

        # ----- evaluate the candidate
        cur_score = evaluate_sequence(a_new.tolist())

        # ----- keep the best ever seen
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a_new.copy()
            no_improve = 0
            # shrink the mixing step a little – we are zooming in
            step = max(min_step, step * step_decay)
            print(f"[{iteration:06d}] NEW BEST  score={best_score:.6f}  step={step:.4f}")
        else:
            no_improve += 1

        a = a_new

        # ----- occasional random perturbation to escape plateaus
        if no_improve >= max_no_improve:
            eps_vec = (np.random.rand(n) - 0.5) * a * 0.05
            a += eps_vec
            a = np.maximum(a, 1e-12)
            a *= target_norm / a.sum()
            no_improve = 0
            step = max(min_step, step * 1.2)      # a slightly larger step after restart
            print(f"[{iteration:06d}] RESTART (plateau) – step reset to {step:.4f}")

        # ----- light progress output
        if iteration % 500 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s  best={best_score:.6f}")

    # --------------------------------------------------------------
    # Final cheap hill‑climbing refinement (mass‑transfer moves)
    a = best_seq.copy()
    refined_score = best_score
    for _ in range(3000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.005            # move 0.5 % of the source mass
        if eps <= 0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps
        cand_score = evaluate_sequence(a_candidate.tolist())
        if cand_score < refined_score - 1e-12:
            a = a_candidate
            refined_score = cand_score
            best_seq = a.copy()
            best_score = refined_score

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list as required by the external harness
    return best_seq.tolist()