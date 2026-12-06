"""
Propose a better step‑function sequence.

The algorithm mixes two simple ideas:

1.  **Asymmetric hill‑climbing** – starting from the uniform
    distribution (which gives the trivial bound `2.0`), we repeatedly move a
    small amount of mass from a position in the right half of the array to
    its mirror position in the left half.  This operation reduces the
    contributions to the central convolution peak without increasing any
    other peak too much, and therefore usually lowers the evaluation score.

2.  **LP‑based boost** – every few hundred hill‑climb steps we solve a
    linear program that finds a direction `g` with a larger ℓ¹‑norm while
    keeping the convolution with the current sequence bounded by the same
    peak value.  By blending a little of `g` into the current sequence we
    increase the total sum and consequently shrink the score
    `2·n·max(conv)/sum²`.

The two phases are alternated until the time budget (≈ 1000 s) is exhausted.
The best sequence found is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: linear program – maximise the sum of a non‑negative vector `b`
# subject to  conv(f, b) ≤ rhs   (componentwise).
# ----------------------------------------------------------------------
def solve_convolution_lp(f_seq: np.ndarray, rhs: float) -> np.ndarray | None:
    """
    Solve   max 1ᵀb   s.t.   conv(f_seq, b) ≤ rhs,  b ≥ 0.
    Returns the optimal `b` (numpy array) or None if the LP fails.
    """
    n = f_seq.size
    # objective: minimise -sum(b)  → maximise sum(b)
    c = -np.ones(n)

    # build the matrix for the convolution constraints
    # each row corresponds to a fixed k = 0 … 2n‑2
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        for i in range(i_min, i_max + 1):
            j = k - i                     # index of the partner in `b`
            row[j] = f_seq[i]             # contribution f[i]·b[j]
        rows.append(row)
    A_ub = np.vstack(rows)
    b_ub = np.full(2 * n - 1, rhs)

    # bounds enforce b ≥ 0
    bounds = [(0.0, None)] * n

    # use HiGHS – fast and reliable
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method='highs')
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 123, budget_s: int = 1000) -> list[float]:
    """
    Return a list of non‑negative heights that (hopefully) beats the
    current bound of ~2.0.  The routine runs for at most `budget_s`
    seconds and prints simple progress information.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5   # a small safety margin

    # ---- problem size -------------------------------------------------
    # a moderate length makes the LP cheap while still allowing
    # a good improvement of the bound.
    n = 400                    # you may increase this if you have time

    # ---- initial sequence (uniform, sum = 1) -------------------------
    a = np.full(n, 1.0 / n, dtype=float)   # sum(a) = 1
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"Start – length {n}, score {best_score:.6f}")

    # parameters controlling the hill‑climb
    move_fraction = 0.05          # fraction of the source entry moved each trial
    steps_since_lp = 0
    lp_interval = 300            # solve LP after this many successful moves

    while time.time() < deadline:
        # ---- 1) hill‑climb step --------------------------------------
        # pick a source index from the right half and its mirror on the left
        i = np.random.randint(n // 2, n)          # right side
        j = n - 1 - i                               # mirror on the left
        if i == j:                                 # shouldn't happen, but guard
            continue

        # amount to transfer – never exceed the source entry
        delta = min(a[i], move_fraction * a[i])
        if delta <= 0:
            continue

        a_candidate = a.copy()
        a_candidate[i] -= delta
        a_candidate[j] += delta

        # evaluate the candidate
        cand_score = evaluate_sequence(a_candidate.tolist())
        if cand_score < best_score:
            # improvement – keep it
            a = a_candidate
            best_seq = a_candidate.copy()
            best_score = cand_score
            steps_since_lp = 0
            print(f"[+] Improved to {best_score:.6f} (move {i}->{j})")
            continue

        # ---- 2) occasional LP boost ---------------------------------
        steps_since_lp += 1
        if steps_since_lp >= lp_interval:
            steps_since_lp = 0
            # normalise the current vector to the “sqrt(2n)” convention
            sum_a = np.sum(a)
            if sum_a == 0:
                continue
            f_norm = a * (np.sqrt(2.0 * n) / sum_a)

            # bound coming from the current sequence
            M = float(np.max(np.convolve(f_norm, f_norm)))

            g = solve_convolution_lp(f_norm, M)
            if g is None:
                continue

            # re‑normalise g to the same ℓ¹‑norm as the uniform sequence
            sum_g = np.sum(g)
            if sum_g == 0:
                continue
            g_norm = g * (np.sqrt(2.0 * n) / sum_g)

            # line‑search over mixing coefficients
            best_t, best_t_score = None, best_score
            # try a handful of mixing proportions
            for t in np.linspace(0.02, 0.5, 13)[1:]:
                mixed = (1.0 - t) * a + t * g_norm
                sc = evaluate_sequence(mixed.tolist())
                if sc < best_t_score:
                    best_t_score = sc
                    best_t = t
                    best_mixed = mixed.copy()
            if best_t is not None and best_t_score < best_score:
                a = best_mixed
                best_seq = best_mixed.copy()
                best_score = best_t_score
                print(f"[LP] Mixed (t={best_t:.3f}) → score {best_score:.6f}")

    # final report
    print(f"Finished – best score {best_score:.6f}")
    return best_seq.tolist()