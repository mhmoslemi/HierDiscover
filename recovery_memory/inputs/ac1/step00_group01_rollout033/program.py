"""
Heuristic optimizer for the “step‑function” score
    score = 2 * n * max(conv(a, a)) / (sum(a) ** 2)

The optimizer works in two stages:

1.  A linear programme finds a non‑negative direction `g` that can increase
    the total sum of the coefficients while respecting the current
    convolution bound `M = max(conv(f, f))`.  The LP solves

        maximise   sum(g)
        subject to conv(f, g)[k] ≤ M  for all k
                    g ≥ 0

    This is exactly the “good direction” used in the reference implementation,
    but the mixing factor `α` is chosen adaptively (large steps are tried
    first).

2.  If the LP does not improve the score, a cheap local move is attempted:
    the pair of indices that contributes most to the current maximal
    convolution entry is weakened and a small amount of mass is transferred to
    a random position.  The move is accepted only when it lowers the score.

The algorithm repeats the two stages until the time budget (≈ 1000 s) is
exhausted, keeping the best sequence found.  The final sequence is returned
as a plain list of floats – exactly the format expected by ``evaluate_sequence``.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Linear programme: maximise sum(g) under conv(f, g) ≤ M and g ≥ 0
# ----------------------------------------------------------------------
def solve_convolution_lp(f, M):
    """Return a vector g (numpy array) or None if the LP fails."""
    n = len(f)
    # objective: maximise sum(g)  →  minimise -sum(g)
    c = -np.ones(n)

    # build inequality matrix for each convolution index k
    rows = []
    ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # conv(f,g)[k] = Σ_i f[i] * g[k-i]  (g outside the range is 0)
        for i in range(n):
            j = k - i
            if 0 <= j < n:
                row[j] = f[i]
        rows.append(row)
        ub.append(M)

    A_ub = np.vstack(rows)
    b_ub = np.array(ub)

    # solve with the HiGHS interior‑point method (fast for medium sized LPs)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * n,
                  method="highs")
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Main entry point required by the competition harness
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Return a list of non‑negative heights that (hopefully) yields a low
    evaluation score.  The routine runs for at most ``budget_s`` seconds
    and prints a few progress messages.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5.0       # a tiny safety margin

    # --------------- initial sequence ---------------------------------
    try:
        # use the provided construction if it exists
        base = list(height_sequence_1)            # noqa: F821  (global var)
        print("Starting from supplied height_sequence_1")
    except Exception:
        # otherwise start from a random short vector
        length = np.random.randint(200, 800)
        base = np.random.rand(length).tolist()
        print(f"Random start – length {length}")

    cur = np.array(base, dtype=float)
    n = len(cur)
    # normalise to the conventional scale (sum = sqrt(2n));
    # this makes the score equal to max(conv) and keeps numbers modest.
    if cur.sum() == 0:
        cur += 1.0
    cur = cur * (np.sqrt(2 * n) / cur.sum())

    best = cur.copy()
    best_score = evaluate_sequence(best.tolist())
    cur_score = best_score
    print(f"Initial score {best_score:.6f}")

    # mixing factors that will be tried (large steps first)
    alphas = [0.9, 0.7, 0.5, 0.3, 0.15, 0.05]

    iteration = 0
    while time.time() < deadline:
        iteration += 1
        n = len(cur)

        # ---- current convolution bound --------------------------------
        conv_cur = np.convolve(cur, cur)
        M = conv_cur.max()

        # ---- LP direction ----------------------------------------------
        g = solve_convolution_lp(cur, M)

        improved = False
        if g is not None:
            # try a few aggressive mixtures; the first that improves the score
            # is accepted (we start with the biggest step).
            for alpha in alphas:
                cand = (1.0 - alpha) * cur + alpha * g
                # keep the sum fixed (scale back to sqrt(2n))
                cand = cand * (np.sqrt(2 * n) / cand.sum())
                cand_score = evaluate_sequence(cand.tolist())
                if cand_score < best_score:
                    best_score = cand_score
                    best = cand.copy()
                    cur = cand
                    improved = True
                    print(f"Iter {iteration:5d} – α {alpha:4.2f} – new best {best_score:.6f}")
                    break
        # ----------------------------------------------------------------
        if not improved:
            # ---- local “max‑pair” move ---------------------------------
            # locate the index k where the convolution is maximal
            k_max = int(np.argmax(conv_cur))
            # contributions a_i * a_{k_max-i}
            contrib = np.zeros(n)
            for i in range(n):
                j = k_max - i
                if 0 <= j < n:
                    contrib[i] = cur[i] * cur[j]
            # pick the position with the largest contribution
            i_src = int(np.argmax(contrib))
            j_src = k_max - i_src
            # choose a destination far from the active pair
            dst = np.random.randint(n)
            while dst == i_src or dst == j_src:
                dst = np.random.randint(n)

            # move a small fraction of mass from the larger of the pair
            src = i_src if cur[i_src] > cur[j_src] else j_src
            transfer = min(cur[src], cur[src] * 0.04)   # 4 % of the source
            if transfer > 0:
                cur[src] -= transfer
                cur[dst] += transfer
                # re‑normalise the sum (keeps the score comparable)
                cur = cur * (np.sqrt(2 * n) / cur.sum())
                new_score = evaluate_sequence(cur.tolist())
                if new_score < best_score:
                    best_score = new_score
                    best = cur.copy()
                    print(f"Iter {iteration:5d} – local move – new best {best_score:.6f}")

        # occasional tiny random jitter to escape plateaus
        if iteration % 50 == 0 and not improved:
            i, j = np.random.choice(n, size=2, replace=False)
            eps = np.random.randn() * 0.01 * cur[i]
            eps = np.clip(eps, -cur[i], cur[i])      # keep non‑negative
            cur[i] -= eps
            cur[j] += eps
            cur = cur * (np.sqrt(2 * n) / cur.sum())

    print(f"Finished after {iteration} iterations – best score {best_score:.6f}")
    return best.tolist()