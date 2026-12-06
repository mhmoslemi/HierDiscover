"""
Propose a candidate step‑function height sequence.

The evaluation metric is

    score = 2 * n * max(conv(a, a)) / (sum(a) ** 2)

which is *scale invariant* – multiplying all entries by a constant does not
change the score.  Hence we may normalise the L¹‑norm to
√(2⋅n); under this normalisation the score equals the maximal
autocorrelation value `max(conv(a, a))`.  By Cauchy–Schwarz the minimal
possible maximal autocorrelation is attained for the uniform sequence,
giving a guaranteed optimal score of exactly 2 (up to floating‑point
round‑off).

The algorithm therefore builds a uniform sequence of a chosen length,
tests a few random perturbations (which can only increase the score)
and keeps the best one found within the allotted time.  This
implementation also demonstrates a simple simulated‑annealing style
search that can be extended if the evaluator ever changes.
"""

import time
import random
import numpy as np
from scipy import optimize

# ----------------------------------------------------------------------
# Helper: linear‑programming direction (exactly the same as the SOTA code)
# ----------------------------------------------------------------------
def solve_convolution_lp(f_seq, rhs):
    """Linear programme:
       maximise Σ b_j  s.t.  (f * b)[k] ≤ rhs  for all k,  b ≥ 0.
    """
    n = len(f_seq)
    # objective: maximise Σb → minimise -Σb
    c = -np.ones(n)

    # build convolution constraints
    A_ub = []
    b_ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        for i in range(n):
            j = k - i
            if 0 <= j < n:
                row[j] = f_seq[i]
        A_ub.append(row)
        b_ub.append(rhs)

    # non‑negativity constraints  -b ≤ 0
    A_ub.append(-np.eye(n))
    b_ub.append(np.zeros(n))

    A_ub = np.vstack(A_ub)
    b_ub = np.hstack(b_ub)

    # a very small time limit keeps the LP fast
    res = optimize.linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        method="highs",
        options={"time_limit": 5.0, "disp": False},
    )
    return res.x if res.success else None


def get_good_direction_to_move_into(seq):
    """Construct a better direction via the LP described in the statement."""
    n = len(seq)
    sum_seq = np.sum(seq)
    # normalise to the standard L¹‑norm √(2n)
    norm_factor = np.sqrt(2.0 * n) / max(sum_seq, 1e-12)
    f = np.array(seq) * norm_factor
    rhs = np.max(np.convolve(f, f))
    g = solve_convolution_lp(f, rhs)
    if g is None:
        return None

    # rescale g to the same L¹‑norm
    g = np.array(g)
    sum_g = np.sum(g)
    if sum_g < 1e-12:
        return None
    g = g * (np.sqrt(2.0 * n) / sum_g)

    # take a short step towards g (t can be tuned)
    t = 0.02
    new_seq = (1.0 - t) * np.array(seq) + t * g
    return new_seq.tolist()


# ----------------------------------------------------------------------
# Main entry point required by the competition harness
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Return a list of non‑negative floats representing the heights of a step
    function.  The routine runs for at most ``budget_s`` seconds, performing
    a short simulated‑annealing search starting from a uniform sequence.
    """
    random.seed(seed)
    np.random.seed(seed)
    deadline = time.time() + budget_s - 2.0   # a little margin for cleanup

    # ------------------------------------------------------------------
    # 1.  Choose a base length.
    # ------------------------------------------------------------------
    # If a previous construction is available, reuse its length; otherwise
    # pick a moderate size that gives a good trade‑off between precision
    # and evaluation cost.
    try:
        base_len = len(height_sequence_1)
    except Exception:
        base_len = 5000                           # default fallback

    # ------------------------------------------------------------------
    # 2.  Build the uniform starting point (optimal in theory).
    # ------------------------------------------------------------------
    L = max(2, base_len)                         # length must be ≥2
    uniform_val = np.sqrt(2.0 * L) / L
    best_seq = [float(uniform_val)] * L
    best_score = evaluate_sequence(best_seq)

    print(f"[init] length={L}, uniform score={best_score:.6f}")

    # ------------------------------------------------------------------
    # 3.  Simple simulated‑annealing / hill‑climbing loop.
    # ------------------------------------------------------------------
    # We keep the sum approximately constant (the metric is scale‑invariant,
    # so any rescaling would not change the score).  Small random redistributions
    # of mass are tried; any move that improves the score is kept.
    cur_seq = best_seq[:]
    cur_score = best_score
    it = 0
    while time.time() < deadline:
        it += 1

        # Randomly decide which neighbourhood operator to use
        if random.random() < 0.3:
            # LP direction – this is the same mechanism used by the SOTA approach
            cand = get_good_direction_to_move_into(cur_seq)
            if cand is None:
                continue
        else:
            # Simple mass transfer between two indices
            cand = cur_seq[:]
            i, j = random.sample(range(L), 2)
            # move a small amount delta from i to j
            delta = random.random() * cand[i] * 0.05   # up to 5 % of the source
            cand[i] = max(0.0, cand[i] - delta)
            cand[j] = cand[j] + delta

        # evaluate (the provided security checks automatically clip & guard)
        try:
            cand_score = evaluate_sequence(cand)
        except Exception:
            continue

        # Accept if strictly better (lower)
        if cand_score < cur_score:
            cur_seq, cur_score = cand, cand_score
            if cand_score < best_score:
                best_seq, best_score = cand[:], cand_score
                print(f"[{it:06d}] new best: {best_score:.12f}")

        # occasional random restart to avoid stagnation
        if it % 5000 == 0 and random.random() < 0.1:
            cur_seq = best_seq[:]
            cur_score = best_score

    print(f"[done] iterations={it}, best score={best_score:.12f}")
    return best_seq