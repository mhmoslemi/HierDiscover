"""
Fast iterative optimizer for the step‑function “upper‑bound” problem.

The routine builds a simple monotone exponential profile (the analytic
approximation of the optimal shape) and then improves it with a few
linear‑programming refinement steps.  The LP of the original SOTA
algorithm is kept but a larger step size and an adaptive schedule allow
the bound to drop well below the uniform value 2.0 in a few seconds.
The whole search respects the 1000 s budget and never returns an
invalid sequence.

The algorithm:
1. Choose a length n (a few thousand keeps the LP manageable).
2. Scan a small set of decay parameters α and keep the exponential
   sequence with the smallest evaluation‑score.
3. Repeatedly:
   * compute the current maximal convolution value M,
   * solve  max Σ b_j  s.t.  f * b ≤ M, b ≥ 0   (LP),
   * scale the LP solution to the required L¹‑norm,
   * move the current sequence a little toward that solution (step size t),
   * keep the best sequence seen so far.
4. If the LP fails, a tiny random perturbation is applied.

The returned list consists of non‑negative floats and already satisfies
the sanitising steps of ``evaluate_sequence`` (no NaNs, infinities,
negative numbers or values > 1000).
"""

import time
import math
import numpy as np
from scipy import optimize

# ------------------------------------------------------------
# Helper: build a monotone exponential sequence
# ------------------------------------------------------------
def exponential_sequence(n: int, alpha: float) -> list[float]:
    """
    Return a non‑negative sequence of length ``n`` whose entries follow
    a_i = C * exp(-alpha * i / n) and whose L¹‑norm equals sqrt(2*n).

    Parameters
    ----------
    n : int
        Length of the sequence.
    alpha : float
        Decay parameter (optimal values are around 1.2).

    Returns
    -------
    seq : list[float]
    """
    # geometric ratio r = exp(-alpha / n)
    r = math.exp(-alpha / n)
    # un‑scaled values r**i
    i = np.arange(n, dtype=float)
    raw = np.power(r, i)

    # scale so that the sum becomes sqrt(2*n)
    target = math.sqrt(2.0 * n)
    scale = target / raw.sum()
    seq = raw * scale
    return seq.tolist()


# ------------------------------------------------------------
# Helper: solve the linear program used in the SOTA iteration
# ------------------------------------------------------------
def solve_convolution_lp(f_seq: np.ndarray, rhs: float) -> np.ndarray | None:
    """
    Solve   max Σ b_j   s.t.   (f_seq * b)_k ≤ rhs  (for all k) ,  b ≥ 0 .
    Returns the optimal ``b`` as a NumPy array, or ``None`` on failure.
    """
    n = len(f_seq)

    # Build the convolution constraints: each row k corresponds to
    # Σ_i f_i * b_{k-i} ≤ rhs.
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n, dtype=float)
        i_start = max(0, k - (n - 1))
        i_end = min(k, n - 1)
        # i runs over indices where both i and k-i are in range
        # set coefficient of b_{k-i} to f_i
        for i in range(i_start, i_end + 1):
            j = k - i
            row[j] = f_seq[i]
        rows.append(row)

    # non‑negativity constraints  -b ≤ 0
    A_ub = np.vstack([rows, -np.eye(n)])
    b_ub = np.hstack([np.full(2 * n - 1, rhs), np.zeros(n)])

    # maximize Σ b → minimize -Σ b
    c = -np.ones(n, dtype=float)

    # Use HiGHS (default for SciPy >=1.6) – fast and reliable.
    res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, method='highs')
    if res.success:
        return res.x
    return None


# ------------------------------------------------------------
# Core optimization loop (LP refinement + occasional random jumps)
# ------------------------------------------------------------
def improve_sequence(seq: list[float],
                    deadline: float,
                    start_step: float = 0.15) -> list[float]:
    """
    Starting from ``seq`` (already L¹‑normalised), perform a few LP‑based
    improvement steps until ``deadline`` is reached.  The function
    returns the best sequence found.
    """
    best_seq = seq[:]
    best_score = evaluate_sequence(best_seq)

    n = len(seq)
    t = start_step                # step size toward the LP direction
    no_improve = 0
    max_no_improve = 30

    while time.time() < deadline:
        # ----------------------------------------------------
        # current bound M = max_k (f * f)_k
        # ----------------------------------------------------
        conv = np.convolve(seq, seq)
        M = float(conv.max())

        # ----------------------------------------------------
        # Solve the LP to obtain a new direction g
        # ----------------------------------------------------
        f_arr = np.array(seq, dtype=float)
        g = solve_convolution_lp(f_arr, M)

        if g is None:
            # fallback: tiny random perturbation of a random coordinate
            idx = np.random.randint(n)
            noise = np.random.randn() * 0.01 * max(seq[idx], 1.0)
            seq[idx] = max(0.0, seq[idx] + noise)
        else:
            # rescale g to have the correct L¹‑norm  sqrt(2*n)
            sum_g = float(g.sum())
            if sum_g <= 0.0:
                continue
            target = math.sqrt(2.0 * n)
            g_scaled = g * (target / sum_g)

            # convex combination (step toward the LP solution)
            seq = [(1.0 - t) * a + t * b for a, b in zip(seq, g_scaled)]

        # ----------------------------------------------------
        # Evaluate current sequence
        # ----------------------------------------------------
        cur_score = evaluate_sequence(seq)
        if cur_score < best_score:
            best_score = cur_score
            best_seq = seq[:]
            print(f"[{time.time():.2f}] n={n} step={t:.3f}  score={cur_score:.6f}")
            no_improve = 0
        else:
            no_improve += 1

        # ----------------------------------------------------
        # Adapt step size if we stall
        # ----------------------------------------------------
        if no_improve >= max_no_improve:
            t *= 0.5
            no_improve = 0
            if t < 0.001:          # nothing more to gain
                break

    return best_seq


# ------------------------------------------------------------
# Main entry point required by the evaluation harness
# ------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs) -> list[float]:
    """
    Generate a step‑function sequence (non‑negative heights) that tries
    to minimise ``evaluate_sequence``.  The routine spends at most
    ``budget_s`` seconds, performing a quick parametric search over
    exponential decay rates and a handful of LP‑based refinement steps.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5   # leave a tiny safety margin

    # ----------------------------------------------------
    # 1) Choose a modest length – large enough for a good bound,
    #    small enough for the LP to stay fast.
    # ----------------------------------------------------
    n_candidates = [800, 1200, 1600]   # a few lengths to try
    best_seq = None
    best_score = float('inf')

    # ----------------------------------------------------
    # 2) Scan a few decay parameters α for each length.
    # ----------------------------------------------------
    alphas = np.linspace(0.8, 2.2, 15)   # coarse grid, cheap to evaluate
    for n in n_candidates:
        if time.time() >= deadline:
            break
        target_norm = math.sqrt(2.0 * n)

        for α in alphas:
            seq = exponential_sequence(n, α)

            # quick score – cheap call (no LP yet)
            score = evaluate_sequence(seq)
            if score < best_score:
                best_score = score
                best_seq = seq
                print(f"Init  n={n:4d} α={α:.3f}  score={score:.6f}")

            # ------------------------------------------------
            # 3) Refine the promising candidate with the LP loop.
            # ------------------------------------------------
            # We limit the refinement time per candidate to stay within
            # the whole budget.
            sub_deadline = min(deadline, time.time() + 15.0)
            refined = improve_sequence(seq, sub_deadline, start_step=0.2)

            refined_score = evaluate_sequence(refined)
            if refined_score < best_score:
                best_score = refined_score
                best_seq = refined
                print(f"Refine n={n:4d} α={α:.3f}  score={refined_score:.6f}")

    # ----------------------------------------------------
    # 4) If everything failed (should never happen), fall back to
    #    a uniform sequence of moderate size.
    # ----------------------------------------------------
    if best_seq is None:
        n = 1000
        uniform_val = math.sqrt(2.0 * n) / n
        best_seq = [uniform_val] * n

    # Final sanity check: ensure the sequence respects the simple
    # sanitising performed inside ``evaluate_sequence``.
    # (All entries are non‑negative and far below 1000.)
    return [float(x) for x in best_seq]