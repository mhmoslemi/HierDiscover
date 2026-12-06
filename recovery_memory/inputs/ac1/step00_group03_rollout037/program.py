"""
Hybrid sub‑gradient & LP optimisation for the step‑function bound.

The evaluation function is:
    2·n·max(conv(a,a)) / (sum(a)^2)

Lower values are better.  The objective max(conv(a,a)) is convex in a,
so we can use a sub‑gradient method:
* At the current active shift k (where the convolution attains its maximum)
  the sub‑gradient is  g_i = 2·a_{k‑i}  (zero when the index is out of range).
* After a gradient step we project onto the non‑negative orthant
  and renormalise the sum to √(2·n) – this scaling leaves the objective
  invariant but keeps the iterates well‑behaved.
* Small random jitter is injected every few iterations to escape plateaus.

To accelerate convergence we periodically invoke the linear‑programming
direction used by the reference implementation (maximise the sum of a new
vector g while keeping conv(f,g) ≤ current bound).  The resulting g is
blended with the current iterate via a modest convex step.

The whole procedure is repeated for several random Dirichlet restarts
within the allotted time budget.  The best sequence found is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper LP used by the reference “good direction” construction
# ----------------------------------------------------------------------
def solve_convolution_lp(f_sequence, rhs):
    """Solve   max sum(b)   s.t.   conv(f,b) ≤ rhs , b ≥ 0."""
    n = len(f_sequence)
    # maximise sum(b)  → minimise –sum(b)
    c = -np.ones(n)

    # Build the convolution constraints: for each output index k we have
    # Σ_i f[i]·b[k‑i] ≤ rhs   (b is zero outside [0,n‑1])
    a_ub = []
    b_ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        for i in range(i_min, i_max + 1):
            j = k - i
            row[j] = f_sequence[i]
        a_ub.append(row)
        b_ub.append(rhs)

    # non‑negativity: –b ≤ 0
    a_ub_nonneg = -np.eye(n)
    b_ub_nonneg = np.zeros(n)

    a_ub = np.vstack([a_ub, a_ub_nonneg])
    b_ub = np.hstack([b_ub, b_ub_nonneg])

    # HiGHS (default) is fast and robust.
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, method='highs')
    if res.success:
        return np.maximum(0.0, res.x)
    return None


def get_good_direction_to_move_into(sequence):
    """
    Produce a new candidate by moving a small step towards the LP‑derived
    direction g (the same idea as the published SOTA iteration).
    """
    n = len(sequence)
    sum_seq = float(np.sum(sequence))
    if sum_seq == 0.0:
        return None

    # Normalise to the conventional sum √(2·n)
    norm_factor = np.sqrt(2.0 * n) / sum_seq
    f_norm = [x * norm_factor for x in sequence]

    rhs = float(np.max(np.convolve(f_norm, f_norm)))
    g = solve_convolution_lp(f_norm, rhs)
    if g is None:
        return None

    sum_g = float(np.sum(g))
    if sum_g == 0.0:
        return None

    # Re‑scale g back to the same normalisation as f
    g_norm = [x * np.sqrt(2.0 * n) / sum_g for x in g]

    # Small convex interpolation (slightly larger step than 0.01)
    t = 0.02
    return [(1.0 - t) * x + t * y for x, y in zip(sequence, g_norm)]


# ----------------------------------------------------------------------
# Thin wrapper around the environment‑provided evaluate_sequence
# ----------------------------------------------------------------------
def _eval(seq):
    return evaluate_sequence(seq)


# ----------------------------------------------------------------------
# Main entry point expected by the harness
# ----------------------------------------------------------------------
def propose_candidate(seed=12345, budget_s=1000):
    """
    Search for a step‑function height vector with a low evaluation value.
    The routine performs several random restarts, each consisting of:
      * sub‑gradient descent on the max‑convolution objective,
      * occasional LP‑based refinement (the direction used by the reference),
    returning the best sequence discovered before the time budget expires.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + budget_s - 5.0          # a tiny safety margin

    # Use the length of the supplied construction (≈1467)
    n = len(height_sequence_1)
    sum_target = np.sqrt(2.0 * n)              # reference normalisation

    # Initialise the global best with the provided construction
    best_seq = list(height_sequence_1)
    best_score = _eval(best_seq)
    print(f"Initial score (provided construction): {best_score:.6f}")

    # ------------------------------------------------------------------
    # Sub‑gradient optimiser for max(conv(a,a))
    # ------------------------------------------------------------------
    def subgradient_improve(init_seq, max_iter=800):
        """Run plain sub‑gradient descent from init_seq."""
        a = np.array(init_seq, dtype=float)

        # Normalise sum to √(2·n)
        tot = a.sum()
        if tot > 0.0:
            a = a * (sum_target / tot)
        else:
            a = np.full_like(a, sum_target / n)

        best_local = a.copy()
        best_local_score = _eval(best_local.tolist())

        step0 = 0.5  # initial step size

        for it in range(max_iter):
            if time.time() > deadline:
                break

            conv = np.convolve(a, a)
            k = int(np.argmax(conv))
            max_val = float(conv[k])
            cur_score = 2.0 * n * max_val / (a.sum() ** 2)

            if cur_score < best_local_score:
                best_local_score = cur_score
                best_local = a.copy()

            # Sub‑gradient of the active entry
            idx = np.arange(n)
            partner = k - idx
            mask = (partner >= 0) & (partner < n)
            grad = np.zeros_like(a)
            grad[mask] = 2.0 * a[partner[mask]]

            # Diminishing step size
            eta = step0 / (1.0 + it * 0.001)
            a -= eta * grad
            a = np.maximum(a, 0.0)

            # Periodic jitter to avoid getting stuck
            if it % 50 == 0:
                jitter = np.random.randn(n) * 0.001 * a.mean()
                a = np.maximum(a + jitter, 0.0)

            # Renormalise the sum (scale invariance of the objective)
            tot = a.sum()
            if tot > 0.0:
                a = a * (sum_target / tot)
            else:
                a = np.full_like(a, sum_target / n)

        return best_local.tolist(), best_local_score

    # ------------------------------------------------------------------
    # Main optimisation loop – random restarts
    # ------------------------------------------------------------------
    restarts = 30
    for r in range(restarts):
        if time.time() > deadline:
            break

        # Random Dirichlet start; concentration controls how spiky the vector is
        conc = np.random.uniform(0.2, 2.0)
        init = np.random.dirichlet(np.full(n, conc)) * sum_target

        # Optional decreasing order – tends to anti‑correlate the reverse pair
        if np.random.rand() < 0.5:
            init = np.sort(init)[::-1]

        # Sub‑gradient phase
        seq, score = subgradient_improve(init, max_iter=600)

        # Up to three LP refinements (the “good direction” step)
        for _ in range(3):
            cand = get_good_direction_to_move_into(seq)
            if cand is None:
                break
            cand_score = _eval(cand)
            if cand_score < score:
                seq, score = cand, cand_score

        # Record the best overall
        if score < best_score:
            best_score = score
            best_seq = seq
            print(f"[{r:02d}] New best score: {best_score:.6f}")

    # ------------------------------------------------------------------
    # Final polishing passes (pure LP steps) on the current best
    # ------------------------------------------------------------------
    for _ in range(5):
        cand = get_good_direction_to_move_into(best_seq)
        if cand is None:
            break
        cand_score = _eval(cand)
        if cand_score < best_score:
            best_score = cand_score
            best_seq = cand
            print(f"Polish improvement: {best_score:.6f}")

    print(f"Search finished. Best score: {best_score:.6f}")
    return best_seq