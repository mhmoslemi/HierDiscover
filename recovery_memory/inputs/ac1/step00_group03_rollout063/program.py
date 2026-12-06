"""
Propose a sequence that (hopefully) improves the evaluation score.
The algorithm mixes simple random search, a cheap hill‑climbing
procedure and the LP‑direction step used in the reference code.
It works for any length up to a few thousand elements and stays
well within the 1000 s time budget.

The main ideas are:
* generate many random candidates (Dirichlet distributed) of
  different lengths,
* improve each candidate by a few greedy swaps that keep the
  sequence non‑negative and renormalise the sum,
* occasionally use the LP “move” (max‑convolution staying bounded)
  to obtain a direction that increases the total sum while keeping
  the maximal auto‑convolution unchanged,
* keep the best sequence seen so far and return it at the end.
"""

import time
import numpy as np
from scipy import optimize

# -------------------------------------------------------------------------
# Helper: linear programme used in the original code (unchanged)
# -------------------------------------------------------------------------
def solve_convolution_lp(f_sequence, rhs):
    """Solve LP: maximise Σ b_j  s.t.  (f * b)_k ≤ rhs  and  b_j ≥ 0."""
    n = len(f_sequence)
    # maximise sum(b)  → minimise -1·b
    c = -np.ones(n)

    # build inequality matrix for the convolution constraints
    a_ub = []
    b_ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        for i in range(n):
            j = k - i
            if 0 <= j < n:
                row[j] = f_sequence[i]
        a_ub.append(row)
        b_ub.append(rhs)

    # non‑negativity constraints  -b ≤ 0
    a_ub.extend(-np.eye(n))
    b_ub.extend(np.zeros(n))

    a_ub = np.vstack(a_ub)
    b_ub = np.array(b_ub)

    # solve – the time limit prevents occasional stalls
    result = optimize.linprog(
        c, A_ub=a_ub, b_ub=b_ub,
        bounds=(0, None),
        method="highs",
        options={"time_limit": 5.0, "disp": False},
    )
    if result.success:
        return result.x
    return None


def get_good_direction_to_move_into(sequence):
    """
    Return a new sequence that follows the LP direction used in the SOTA
    algorithm (increase the sum while keeping the maximal convolution ≤ M).
    If the LP fails, return None.
    """
    n = len(sequence)
    sum_seq = np.sum(sequence)
    if sum_seq == 0:
        return None
    # normalise to the convention of the original method
    seq_norm = (np.array(sequence) * np.sqrt(2 * n) / sum_seq).tolist()
    rhs = np.max(np.convolve(seq_norm, seq_norm))
    g = solve_convolution_lp(seq_norm, rhs)
    if g is None:
        return None
    # rescale back to the original total mass
    sum_g = np.sum(g)
    if sum_g == 0:
        return None
    g_norm = (np.array(g) * np.sqrt(2 * n) / sum_g).tolist()
    # small convex combination – the step size is a tunable parameter
    t = 0.02
    new_seq = [(1 - t) * x + t * y for x, y in zip(sequence, g_norm)]
    return new_seq


# -------------------------------------------------------------------------
# Core optimiser
# -------------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a sequence of non‑negative numbers that minimises
    evaluate_sequence.  The function respects the time budget (seconds)
    and returns the best sequence found.
    """
    rng = np.random.default_rng(seed)
    deadline = time.time() + budget_s - 5.0   # a small safety margin

    best_seq = None
    best_score = np.inf

    # -------------------------------------------------------------
    # 1.  Deterministic families (quick baseline)
    # -------------------------------------------------------------
    for n in (50, 100, 200, 400):
        # uniform
        cand = np.ones(n).tolist()
        score = evaluate_sequence(cand)
        if score < best_score:
            best_score, best_seq = score, cand

        # symmetric triangular (increasing then decreasing)
        half = n // 2
        tri = list(range(1, half + 1)) + list(range(half, 0, -1))
        cand = (np.array(tri[:n]) / np.sum(tri[:n])).tolist()
        score = evaluate_sequence(cand)
        if score < best_score:
            best_score, best_seq = score, cand

        # sine‑shape (non‑negative half‑wave)
        x = np.arange(n) / (n - 1)
        sine = np.sin(np.pi * x)
        cand = (sine / np.sum(sine)).tolist()
        score = evaluate_sequence(cand)
        if score < best_score:
            best_score, best_seq = score, cand

        # exponential decay
        expo = rng.exponential(scale=1.0, size=n)
        cand = (expo / expo.sum()).tolist()
        score = evaluate_sequence(cand)
        if score < best_score:
            best_score, best_seq = score, cand

    # -------------------------------------------------------------
    # 2.  Random hill‑climbing with occasional LP refinement
    # -------------------------------------------------------------
    while time.time() < deadline:
        # pick a random length (30 … 500) – larger lengths give more
        # freedom but are slower to evaluate
        n = rng.integers(30, 401)

        # initialise from a Dirichlet distribution (guaranteed positive,
        # sum = 1).  Scaling is irrelevant because the objective is
        # homogeneous.
        cur = rng.random(n)
        cur = cur / cur.sum()
        cur_score = evaluate_sequence(cur.tolist())

        # keep a copy of the best point found in this local run
        local_best_seq = cur.copy()
        local_best_score = cur_score

        # simple annealing schedule – start with a larger step size,
        # shrink it as we progress.
        step = 0.2
        it = 0
        max_iter = 2000
        while it < max_iter and time.time() < deadline:
            it += 1
            # ---- perturbation -------------------------------------------------
            # pick two positions and exchange a small amount of mass
            i, j = rng.integers(0, n, size=2)
            if i == j:
                continue
            eps = step * cur[i] * (rng.random() - 0.5)   # signed change
            new = cur.copy()
            new[i] = max(0.0, new[i] - eps)
            new[j] = max(0.0, new[j] + eps)

            # re‑normalise to keep the total sum constant (the objective is
            # scale‑invariant, but a stable norm helps the optimiser)
            s = new.sum()
            if s == 0:
                continue
            new = new / s

            new_score = evaluate_sequence(new.tolist())

            # accept if we improve; otherwise keep the old point
            if new_score < cur_score:
                cur, cur_score = new, new_score
                if new_score < local_best_score:
                    local_best_seq, local_best_score = new.copy(), new_score
            else:
                # occasional uphill move to escape plateaus
                if rng.random() < 0.001:
                    cur, cur_score = new, new_score

            # gradually shrink the step size
            step *= 0.9995

            # every few hundred iterations try the LP “direction” step
            if it % 300 == 0:
                lp_seq = get_good_direction_to_move_into(cur.tolist())
                if lp_seq is not None:
                    lp_score = evaluate_sequence(lp_seq)
                    if lp_score < cur_score:
                        cur = np.array(lp_seq)
                        cur_score = lp_score
                        if lp_score < local_best_score:
                            local_best_seq, local_best_score = cur.copy(), lp_score

        # update the global best if this run found something better
        if local_best_score < best_score:
            best_score, best_seq = local_best_score, local_best_seq.tolist()
            print(
                f"[{time.time():.1f}] New best score: {best_score:.6f} "
                f"(length {len(best_seq)})"
            )
            # early exit if we already beat the target comfortably
            if best_score < 1.505:
                break

    # final sanity: guarantee non‑negative entries and a non‑zero sum
    best_seq = [max(0.0, float(x)) for x in best_seq]
    if sum(best_seq) < 1e-8:
        best_seq[0] = 1.0

    return best_seq