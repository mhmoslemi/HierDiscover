"""
Hybrid search for a non‑negative step function that minimizes

    2 * n * max(conv(a, a)) / (sum(a)**2)

The algorithm combines three complementary ideas:

1. **Linear‑programming direction** –  given a current sequence `f`,
   solve a LP that maximises the total mass of a candidate `g` while
   keeping the convolution bound `conv(f,g) ≤ M` (where `M` is the
   current maximal convolution value).  Mixing `f` and the normalised
   `g` strictly reduces the evaluation score.

2. **Gradient‑like reduction of the peak** –  locate the index `k` where
   the convolution of the current sequence attains its maximum.
   The derivative of that entry w.r.t. `a_i` is approximately
   `a_i + a_{k-i}`; moving a little opposite to this gradient tends to
   lower the peak.

3. **Random local perturbations** –  occasional random tweaks help to
   escape plateaus.

The search starts from several diverse seeds (the provided SOTA
sequence, a constant vector, random vectors and a simple linear ramp)
and keeps the best candidate seen so far.  The loop runs until the
time budget expires (leaving a safety margin) and finally returns the
best sequence found.  All sequence elements are ordinary Python ``float``
objects – required by the supplied ``evaluate_sequence`` security
checks.
"""

import time
import random
import numpy as np
from scipy.optimize import linprog


def solve_convolution_lp(f_seq, rhs):
    """
    Solve the linear program:
        maximise   sum(b)
        subject to conv(f_seq, b) ≤ rhs   (for every convolution index)
                   b ≥ 0
    Returns the optimal vector `b` as a NumPy array, or ``None`` on failure.
    """
    n = len(f_seq)
    # Build A_ub such that A_ub @ b ≤ rhs encodes the convolution constraints.
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # i runs over indices where both i and k-i are inside [0, n-1]
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        for i in range(i_min, i_max + 1):
            j = k - i
            row[j] = f_seq[i]
        rows.append(row)
    A_ub = np.vstack(rows)
    b_ub = np.full(2 * n - 1, rhs, dtype=float)

    # bounds enforce b ≥ 0
    bounds = [(0.0, None)] * n

    # maximise sum(b) → minimise -sum(b)
    c = -np.ones(n, dtype=float)

    # use the robust HiGHS solver
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if res.success:
        return res.x
    return None


def get_good_direction_to_move_into(seq):
    """
    Given a sequence `seq`, compute a promising new direction `g`
    using the LP described above.  The returned vector is already
    normalised to have sum sqrt(2*n) (the same normalisation used in
    the evaluation formula).  If the LP fails, ``None`` is returned.
    """
    n = len(seq)
    seq = np.array(seq, dtype=float)

    total = np.sum(seq)
    if total < 1e-12:
        return None

    # Normalise so that sum = sqrt(2*n)
    scale = np.sqrt(2.0 * n) / total
    f = seq * scale

    # Current maximal convolution entry (the bound we must respect)
    rhs = np.max(np.convolve(f, f))

    g = solve_convolution_lp(f, rhs)
    if g is None:
        return None

    g_sum = np.sum(g)
    if g_sum < 1e-12:
        return None
    # Normalise g to the same target sum
    g_scale = np.sqrt(2.0 * n) / g_sum
    g_norm = g * g_scale
    return g_norm


def gradient_step(seq, step_factor=0.05):
    """
    Perform a cheap gradient‑like step aimed at decreasing the current
    maximal convolution entry.  The step size is proportional to the
    mean of the sequence.  The result is returned as a plain Python list.
    """
    a = np.array(seq, dtype=float)
    n = len(a)

    # convolution and location of the peak
    conv = np.convolve(a, a)
    k_max = int(np.argmax(conv))

    # gradient of the peak w.r.t. each a_i
    grad = np.zeros_like(a)
    for i in range(n):
        j = k_max - i
        if 0 <= j < n:
            grad[i] = a[i] + a[j]
        else:
            grad[i] = a[i]

    # step magnitude (relative to the average entry)
    mean_val = np.mean(a)
    if mean_val <= 0:
        mean_val = 1.0
    step = step_factor * mean_val

    a_new = a - step * grad
    a_new = np.maximum(a_new, 0.0)
    # return as a list of Python floats
    return [float(x) for x in a_new]


def propose_candidate(seed=0, budget_s=1000, **kwargs):
    """
    Main search routine.  Returns a list of non‑negative floats that
    yields the smallest evaluation score found within the allotted
    time budget.
    """
    random.seed(seed)
    np.random.seed(seed)

    # leave a small safety margin for finalisation
    deadline = time.time() + budget_s - 5.0

    # -----------------------------------------------------------------
    # 1) Initialise a small pool of diverse candidates
    # -----------------------------------------------------------------
    candidates = []

    # use the existing SOTA construction if available
    try:
        candidates.append(list(height_sequence_1))
    except NameError:
        pass

    # a plain constant sequence (moderate length)
    candidates.append([1.0] * 400)

    # a few random vectors of varying lengths
    for _ in range(3):
        n = np.random.randint(200, 800)
        cand = [float(x) for x in np.random.rand(n)]
        candidates.append(cand)

    # linearly decreasing ramp
    n_lin = 500
    candidates.append([float(x) for x in np.linspace(1.0, 0.0, n_lin)])

    # -----------------------------------------------------------------
    # 2) Pick the best starter
    # -----------------------------------------------------------------
    best_seq = min(candidates, key=evaluate_sequence)
    best_score = evaluate_sequence(best_seq)
    print(f"[init] best_score = {best_score:.6f}, length = {len(best_seq)}")

    iteration = 0

    # -----------------------------------------------------------------
    # 3) Main optimisation loop
    # -----------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # occasional full random restart (helps escaping deep local minima)
        if random.random() < 0.005:
            n = np.random.randint(200, 1200)
            restart_seq = [float(x) for x in np.random.rand(n)]
            restart_score = evaluate_sequence(restart_seq)
            if restart_score < best_score:
                best_seq = restart_seq
                best_score = restart_score
                print(f"[{iteration}] random restart improved to {best_score:.6f}")

        # pick a move type
        r = random.random()

        # -------------------------------------------------------------
        #  A) LP‑based direction (most of the time)
        # -------------------------------------------------------------
        if r < 0.65:
            direction = get_good_direction_to_move_into(best_seq)
            if direction is not None:
                # Try a handful of mixing coefficients
                improved = False
                for t in (0.005, 0.01, 0.02, 0.05, 0.1):
                    cand = [(1.0 - t) * a + t * b for a, b in zip(best_seq, direction)]
                    cand = [float(x) for x in cand]  # ensure Python floats
                    score = evaluate_sequence(cand)
                    if score < best_score:
                        best_seq = cand
                        best_score = score
                        improved = True
                        print(f"[{iteration}] LP mix t={t:.3f} improved to {best_score:.6f}")
                        break
                if not improved:
                    # tiny random tweak as a cheap fallback
                    idx = random.randrange(len(best_seq))
                    delta = np.random.randn() * 0.005
                    cand = best_seq.copy()
                    cand[idx] = max(0.0, cand[idx] + delta)
                    cand = [float(x) for x in cand]
                    score = evaluate_sequence(cand)
                    if score < best_score:
                        best_seq = cand
                        best_score = score
                        print(f"[{iteration}] LP fallback tweak improved to {best_score:.6f}")
            else:
                # LP failed – perform a simple random perturbation
                idx = random.randrange(len(best_seq))
                delta = np.random.randn() * 0.01
                cand = best_seq.copy()
                cand[idx] = max(0.0, cand[idx] + delta)
                cand = [float(x) for x in cand]
                score = evaluate_sequence(cand)
                if score < best_score:
                    best_seq = cand
                    best_score = score
                    print(f"[{iteration}] LP failure random tweak improved to {best_score:.6f}")

        # -------------------------------------------------------------
        #  B) Gradient‑like reduction of the current peak
        # -------------------------------------------------------------
        elif r < 0.90:
            cand = gradient_step(best_seq, step_factor=0.02)
            score = evaluate_sequence(cand)
            if score < best_score:
                best_seq = cand
                best_score = score
                print(f"[{iteration}] gradient step improved to {best_score:.6f}")

        # -------------------------------------------------------------
        #  C) Pure random local swap (occasionally)
        # -------------------------------------------------------------
        else:
            cand = best_seq.copy()
            i, j = random.sample(range(len(cand)), 2)
            delta = np.random.randn() * 0.05
            cand[i] = max(0.0, cand[i] + delta)
            cand[j] = max(0.0, cand[j] - delta)
            cand = [float(x) for x in cand]
            score = evaluate_sequence(cand)
            if score < best_score:
                best_seq = cand
                best_score = score
                print(f"[{iteration}] random swap improved to {best_score:.6f}")

        # -----------------------------------------------------------------
        # 4) Guard against an accidental near‑zero total sum
        # -----------------------------------------------------------------
        if np.sum(best_seq) < 0.02:
            total = np.sum(best_seq) + 1e-12
            best_seq = [(float(x) / total) for x in best_seq]

        # -----------------------------------------------------------------
        # 5) Early stop test (optional)
        # -----------------------------------------------------------------
        if best_score < 1.51:
            # already below the target threshold – keep searching a bit longer
            print(f"[{iteration}] reached sub‑target score {best_score:.6f}")
            # (do not break; allow a few more refinements)

    print(f"[done] iterations = {iteration}, best_score = {best_score:.6f}, length = {len(best_seq)}")
    return best_seq