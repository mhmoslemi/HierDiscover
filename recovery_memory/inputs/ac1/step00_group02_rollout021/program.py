"""
Propose a step‑function sequence that lowers the evaluation metric.

The algorithm is a fast variant of the published LP‑based iterative scheme:

1. Fix a length `n` and a target ℓ₁‑norm `S = sqrt(2*n)`.  
   All candidate vectors are renormalised to this sum, therefore the
   evaluation score equals the maximal entry of the self‑convolution.

2. Start from the uniform vector `f`.

3. In each iteration:
   * Compute the current maximum convolution value `M`.
   * Solve a linear program that **maximises the sum** of a new vector
     `g` under the linear constraints `conv(f, g) ≤ M`.  Because `f` has
     most of its mass in the centre, the LP moves mass toward the ends
     where the convolution window is short, raising the total sum without
     increasing the bound `M`.
   * Scale `g` back to the target sum `S`.  
   * Try several convex combinations `h = (1‑α)·f + α·g` (α ∈ {0.05,…,0.7})
     and keep the one with the **lowest evaluation score**.
   * If no combination improves the score, apply a tiny random perturb‑
     ation and re‑normalise.

4. Keep the best vector ever seen.  If the algorithm stagnates for a while
   it restarts from a fresh random point.

The loop runs until the allocated time budget (≈ 1000 s) is exhausted.
The final best vector is returned as a plain Python list of floats.
"""

import time
import math

import numpy as np
from scipy.optimize import linprog


def _max_convolution(seq: np.ndarray) -> float:
    """Return max_{k} (seq * seq)[k] using an FFT (linear convolution)."""
    n = seq.shape[0]
    size = 1 << (2 * n - 1).bit_length()          # next power of two
    fft_seq = np.fft.rfft(seq, size)
    conv = np.fft.irfft(fft_seq * fft_seq, size)
    # only the first 2*n‑1 entries belong to the linear convolution
    return float(np.max(conv[: 2 * n - 1]))


def _direction_lp(f_seq: np.ndarray, bound: float) -> np.ndarray | None:
    """
    Solve   max  Σ b_j   s.t.   (f_seq * b)_k ≤ bound   for all k,
    and   b_j ≥ 0.
    Returns the optimal vector `b` or None if the LP fails.
    """
    n = f_seq.shape[0]
    # objective: maximise sum(b)  →  minimise −1ᵀb
    c = -np.ones(n)

    # build the (2n‑1) convolution constraints
    rows = []
    rhs = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        # for each i in the feasible range set coefficient of b_{k‑i}
        for i in range(i_min, i_max + 1):
            j = k - i
            row[j] = f_seq[i]
        rows.append(row)
        rhs.append(bound)

    # non‑negativity:  -b ≤ 0
    A_ub = np.vstack([rows, -np.eye(n)])
    b_ub = np.hstack([rhs, np.zeros(n)])

    # use HiGHS (fast, reliable) – we cap the LP time to a few seconds
    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  bounds=(0, None), method='highs',
                  options={'presolve': True, 'time_limit': 5.0, 'disp': False})
    if res.success:
        return res.x
    return None


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a sequence of non‑negative heights that minimises
    `evaluate_sequence`.  The function runs for at most `budget_s`
    seconds and returns the best sequence found.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 4.0          # keep a small safety margin

    # ------------------------------------------------------------------
    # 1. Choose a modest length – large enough to have flexibility but
    #    small enough to keep the LP cheap.
    # ------------------------------------------------------------------
    n = 1000                                          # can be tuned
    target_sum = math.sqrt(2.0 * n)

    # start with the uniform vector (already at the target ℓ₁‑norm)
    f = np.full(n, target_sum / n, dtype=np.float64)

    # ------------------------------------------------------------------
    # 2. Book‑keeping of the best solution discovered so far
    # ------------------------------------------------------------------
    best_seq = f.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[init] n = {n}, initial score = {best_score:.6f}")

    # a few α‑values that will be tried in every iteration
    alphas = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70)

    it = 0
    stagnated = 0                                      # number of non‑improving steps

    while time.time() < deadline:
        it += 1

        # ------------------------------------------------------------------
        # 3. Current bound M = max convolution of the present vector
        # ------------------------------------------------------------------
        M = _max_convolution(f)

        # occasional bookkeeping
        cur_score = evaluate_sequence(f.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_seq = f.copy()
            print(f"[iter {it:4d}]  new best score = {best_score:.6f}")

        # ------------------------------------------------------------------
        # 4. Obtain a direction g by solving the LP
        # ------------------------------------------------------------------
        g = _direction_lp(f, M)

        if g is None:                                 # LP failed – random jitter
            idx = np.random.randint(n)
            f[idx] = max(0.0, f[idx] + np.random.randn() * 0.03 * f[idx])
            f *= target_sum / f.sum()
            stagnated += 1
            continue

        # Normalise g to the same ℓ₁‑norm as f (the mixing keeps the sum fixed)
        g *= target_sum / g.sum()

        # ------------------------------------------------------------------
        # 5. Try several convex combinations and keep the best one.
        # ------------------------------------------------------------------
        improved = False
        for alpha in alphas:
            cand = (1.0 - alpha) * f + alpha * g
            cand_score = evaluate_sequence(cand.tolist())
            if cand_score < best_score:
                best_score = cand_score
                best_seq = cand.copy()
                f = cand                                 # accept the improvement
                improved = True
                stagnated = 0
                print(f"[iter {it:4d}]  α={alpha:.2f} → score {best_score:.6f}")
                break

        if not improved:
            # tiny random tweak – helps escaping shallow plateaux
            idx = np.random.randint(n)
            f[idx] = max(0.0, f[idx] + np.random.randn() * 0.02 * f[idx])
            f *= target_sum / f.sum()
            stagnated += 1

        # ------------------------------------------------------------------
        # 6. If we have been stuck for a while, restart from a fresh random point.
        # ------------------------------------------------------------------
        if stagnated >= 80 and time.time() < deadline - 5:
            f = np.random.rand(n) * target_sum / np.sum(np.random.rand(n))
            stagnated = 0
            print(f"[iter {it:4d}]  restart due to stagnation")

    print(f"[done] iterations = {it}, best score = {best_score:.6f}")
    return best_seq.tolist()