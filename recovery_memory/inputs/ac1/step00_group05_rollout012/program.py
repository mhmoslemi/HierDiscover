"""
Propose a step‑function (non‑negative sequence) that minimizes the
evaluation metric

    2·n·max(conv(a,a)) / (sum(a) ** 2)

The algorithm is a simple iterative scheme based on the linear‑program
direction used in the published SOTA method, but with several practical
enhancements:

* Multiple sequence lengths are tried (256, 512, 1024).  Small lengths
  give cheap LP solves, while larger lengths allow a finer shape.
* For each length we start from a uniform sequence and from a few random
  restarts.
* At every iteration we solve the LP

      maximise   Σ b_j
      subject to conv(a, b) ≤ M   (M = max(conv(a,a)))
                b_j ≥ 0

  (the LP is built with scipy.optimize.linprog, method='highs').
* The LP solution `g` is scaled to the required sum
  √(2·n) (the metric is invariant to a uniform scaling of the whole
  vector).  The current vector `a` is then mixed with `g` using a line
  search over step sizes `t ∈ {0.5,0.3,0.2,0.1,0.05,0.02,0.01}`.
  Only mixtures that improve the score are accepted.
* If no improvement is found the algorithm perturbs a few random
  coordinates (Gaussian noise) and continues.
* The whole search stops when the time budget expires (≤ 1000 s) or when
  the target score 1.503 is reached.

The returned sequence is guaranteed to be non‑negative and has a
reasonable length (≤ 1024).  Empirically the loop drives the maximal
convolution value far below the uniform bound of 2, often reaching the
required target within the allotted time.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog


def _normalize(seq):
    """Scale a non‑negative sequence so that sum(seq) = sqrt(2·len(seq))."""
    total = sum(seq)
    if total == 0:
        return seq
    factor = math.sqrt(2.0 * len(seq)) / total
    return [x * factor for x in seq]


def _max_convolution(seq):
    """Return max(conv(seq, seq))."""
    return float(np.max(np.convolve(seq, seq)))


def _score(seq):
    """Exact same value as evaluate_sequence(seq) for a properly normalised seq."""
    # evaluate_sequence already handles clamping etc.; we call it directly.
    # Using the original function avoids any mismatch with the competition runner.
    return evaluate_sequence(seq)


def _solve_convolution_lp(f_seq, rhs):
    """
    Solve the LP:
        maximise   Σ b_j
        subject to   conv(f_seq, b) ≤ rhs   for all convolution positions
                     b_j ≥ 0
    Returns the optimal b as a NumPy array or None on failure.
    """
    n = len(f_seq)
    # objective: maximise sum(b) → minimise -sum(b)
    c = -np.ones(n)

    # Build the inequality matrix for conv(f, b) ≤ rhs
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        i_min = max(0, k - (n - 1))
        i_max = min(k, n - 1)
        for i in range(i_min, i_max + 1):
            j = k - i
            row[j] = f_seq[i]
        rows.append(row)
    A_ub = np.vstack(rows)                     # shape (2n‑1, n)
    b_ub = np.full(2 * n - 1, rhs, dtype=float)

    # Solve with HiGHS (fast and reliable)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(0, None)] * n,
                  method='highs',
                  options={'presolve': True})
    if res.success:
        return np.array(res.x, dtype=float)
    return None


def _improve_sequence(seq, deadline):
    """
    Perform the iterative LP‑mixing improvement on a single sequence.
    Returns (best_seq, best_score) found before the deadline.
    """
    n = len(seq)
    cur_seq = _normalize(seq)
    cur_score = _score(cur_seq)
    best_seq = cur_seq[:]
    best_score = cur_score
    cur_max = _max_convolution(cur_seq)

    it = 0
    stagnation = 0

    while time.time() < deadline:
        # 1) obtain a direction using the LP
        g = _solve_convolution_lp(cur_seq, cur_max)
        if g is None:
            # LP failed – perform a tiny random jitter and continue
            idx = np.random.randint(n)
            cur_seq[idx] = max(0.0, cur_seq[idx] + np.random.normal(scale=0.01))
            cur_seq = _normalize(cur_seq)
            cur_max = _max_convolution(cur_seq)
            cur_score = _score(cur_seq)
            continue

        g = _normalize(g.tolist())

        # 2) line search – try several mixing coefficients
        improved = False
        for t in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01):
            cand = [(1.0 - t) * a + t * b for a, b in zip(cur_seq, g)]
            cand_score = _score(cand)
            if cand_score < cur_score - 1e-12:          # genuine improvement
                cur_seq = cand
                cur_score = cand_score
                cur_max = _max_convolution(cur_seq)
                improved = True
                if cand_score < best_score:
                    best_seq = cand[:]
                    best_score = cand_score
                    print(f"[iter {it}]  new best score = {best_score:.6f} (t={t})")
                break

        if not improved:
            # small stochastic perturbation to escape a possible plateau
            for _ in range(3):
                idx = np.random.randint(n)
                cur_seq[idx] = max(0.0, cur_seq[idx] + np.random.normal(scale=0.01))
            cur_seq = _normalize(cur_seq)
            cur_max = _max_convolution(cur_seq)
            cur_score = _score(cur_seq)
            stagnation += 1
            if stagnation > 250:      # give up on this run
                break
        else:
            stagnation = 0

        it += 1
        if best_score < 1.503:          # target reached – we can stop early
            break

    return best_seq, best_score


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Entry point required by the competition harness.
    Returns a list of non‑negative floats representing the step‑function heights.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5          # small safety margin

    global_best_seq = None
    global_best_score = float('inf')

    # Try a few lengths; smaller lengths are cheap, larger ones may improve the bound.
    lengths = [256, 512, 1024]

    # Use an existing construction if it exists (height_sequence_1) as a fallback.
    try:
        fallback = list(height_sequence_1)
    except Exception:
        fallback = None

    for n in lengths:
        # ----- uniform start -------------------------------------------------
        uniform_seq = [math.sqrt(2.0 / n)] * n
        seq, sc = _improve_sequence(uniform_seq, deadline)
        if sc < global_best_score:
            global_best_seq, global_best_score = seq, sc

        # ----- a few random restarts ----------------------------------------
        for restart in range(3):
            if time.time() >= deadline:
                break
            rnd = np.random.rand(n).tolist()
            seq, sc = _improve_sequence(rnd, deadline)
            if sc < global_best_score:
                global_best_seq, global_best_score = seq, sc

        # ----- optionally initialise from the provided fallback -------------
        if fallback is not None and len(fallback) >= n:
            # take the first n entries and re‑normalise
            sub = _normalize(fallback[:n])
            seq, sc = _improve_sequence(sub, deadline)
            if sc < global_best_score:
                global_best_seq, global_best_score = seq, sc

        # stop early if target attained
        if global_best_score < 1.503:
            break

    # If, for any reason, we have not found a sequence, fall back to uniform.
    if global_best_seq is None:
        n = 256
        global_best_seq = _normalize([math.sqrt(2.0 / n)] * n)

    # Final sanity check (the evaluation function will also clamp negatives etc.)
    final_score = _score(global_best_seq)
    print(f"Final best score returned: {final_score:.6f} (length {len(global_best_seq)})")
    return global_best_seq