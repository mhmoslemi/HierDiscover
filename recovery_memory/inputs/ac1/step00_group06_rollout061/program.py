"""
Propose a better step‑function (height) sequence.

The evaluation metric is scale‑invariant:
    Q = 2·n·max(conv(a,a)) / (sum(a))**2
so we can fix the L1‑norm of the sequence without loss of optimality.
The algorithm works with a fixed norm √(2·n) (the normalisation used in the
reference implementation).

The core optimisation is an iterative linear‑programming step:
for a current sequence f we maximise ∑g_j under the linear constraints
    (f * g)[k] ≤ M   for all k,
where M = max(f*f).  The optimiser (scipy.linprog) returns a direction g.
A convex combination (1‑t)·f + t·g (with a small step size t) preserves the
norm and never increases the maximal convolution value, while the total
mass stays constant.  Repeating this step reduces the ratio
max(conv)/average(conv) and therefore lowers the evaluated score.

The routine runs several restarts with different lengths, adapts the step
size, and falls back to tiny random perturbations when the LP fails.
It stops as soon as the time budget expires (or the target value 1.503 is
reached) and returns the best sequence found.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: solve the LP   maximise 1·b   s.t.  conv(f,b) ≤ rhs ,  b ≥ 0
# ----------------------------------------------------------------------
def _solve_convolution_lp(f, rhs):
    """Return a feasible g (numpy array) or None."""
    n = len(f)
    # objective: maximise sum(b)  -> minimise -sum(b)
    c = -np.ones(n)

    # Build A_ub x ≤ b_ub  for each convolution index k.
    rows = []
    b = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # indices j with 0 ≤ j < n and 0 ≤ k-j < n
        lo = max(0, k - (n - 1))
        hi = min(k, n - 1)
        idx = np.arange(lo, hi + 1)
        row[idx] = f[k - idx]          # coefficient f_i where i = k-j
        rows.append(row)
        b.append(rhs)

    # non‑negativity of b:  -b ≤ 0
    A_ub = np.vstack([rows, -np.eye(n)])
    b_ub = np.hstack([b, np.zeros(n)])

    # use the modern HiGHS solver (fast and reliable)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, method="highs")
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Main entry point expected by the runner.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a sequence with a low evaluation score.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    budget_s : float
        Time budget in seconds.
    kwargs
        Ignored (kept for compatibility).

    Returns
    -------
    list[float]
        The best sequence found within the time limit.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 2.0          # spare a moment for cleanup

    best_seq = None
    best_score = float("inf")

    # Try a few different lengths; smaller lengths are cheaper to optimise.
    # The evaluation is scale‑invariant, so any length works.
    lengths = [180, 250, 320, 400]                    # adjust if needed

    for n in lengths:
        target_sum = np.sqrt(2.0 * n)                # fixed L1‑norm

        # ---- initialise a random feasible vector (positive, correct norm) ----
        f = np.random.rand(n)
        f = f * target_sum / f.sum()                 # normalise to √(2n)

        cur_score = evaluate_sequence(f.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_seq = f.copy()
            print(f"[init] n={n} score={cur_score:.6f}")

        # ---- main optimisation loop ----
        step = 0.25                                   # initial mixing weight
        it = 0
        while time.time() < deadline and it < 3000:
            it += 1

            # current maximal convolution value M
            conv_f = np.convolve(f, f)
            M = conv_f.max()

            # solve the LP to obtain a direction g
            g = _solve_convolution_lp(f, M)

            if g is None:                            # LP failed – random jitter
                i = np.random.randint(n)
                delta = (np.random.rand() - 0.5) * 0.02 * f[i]
                f[i] = max(0.0, f[i] + delta)
                # re‑normalise (preserves the chosen sum)
                f = f * target_sum / f.sum()
                continue

            # re‑normalise g to the same L1‑norm
            g = g * target_sum / g.sum()

            # try a few mixing coefficients, favour larger steps when
            # they give improvement
            improved = False
            for t in (step, step * 0.5, step * 0.25):
                new_f = (1.0 - t) * f + t * g
                # keep the exact norm (numerical drift)
                new_f = new_f * target_sum / new_f.sum()
                new_score = evaluate_sequence(new_f.tolist())
                if new_score < cur_score:
                    f = new_f
                    cur_score = new_score
                    improved = True
                    # enlarge step a little after a success
                    step = min(0.5, step * 1.08)
                    break

            if not improved:
                # no progress – shrink the step size and inject a tiny random move
                step = max(0.001, step * 0.85)
                if np.random.rand() < 0.15:
                    i = np.random.randint(n)
                    f[i] = max(0.0, f[i] + np.random.randn() * 0.01)
                    f = f * target_sum / f.sum()

            # record the best overall sequence
            if cur_score < best_score:
                best_score = cur_score
                best_seq = f.copy()
                print(f"[update] n={n} iter={it} best={best_score:.6f}")

            # early exit if the target is already beaten
            if best_score < 1.503:
                deadline = time.time()
                break

    # Return the best sequence discovered (as a plain Python list)
    return best_seq.tolist()