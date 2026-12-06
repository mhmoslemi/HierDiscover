"""
Simple gradient‐guided local search for the step–function bound.

The objective to minimise is
    Q(a) = 2 * n * max_k (a * a)_k / (sum a)^2 .
Because the expression is scale‑invariant we normalise the
sequence to sum to 1 at every step.

Idea
----
* Start from a random (Dirichlet) sequence of the same length as the
  reference sequence `height_sequence_1`.  The reference is also tried
  as a starting point.
* At each iteration compute the self‑convolution `c = a * a`,
  locate the index/indices where the maximum is attained and
  evaluate the sub‑gradient of the max‑convolution:
        g_i = 2 * Σ_{k∈Kmax} a_{k‑i}   (0 ≤ i < n)
  (the derivative of (a*a)_k w.r.t. a_i is 2·a_{k‑i} when the term
  contributes to the current maximum).
* Transfer a small amount of mass from a “high‑gradient’’ coordinate
  (large g_i) to a “low‑gradient’’ coordinate (small g_i).  This
  strictly reduces the maximal convolution value in first order.
* Occasionally apply a tiny random perturbation and, with a modest
  probability, invoke the LP‑based direction from the previous
  state‑of‑the‑art code (it sometimes escapes flat regions).
* Keep the best sequence seen during the allotted time.

The algorithm works entirely with NumPy, respects all constraints
(`evaluate_sequence` caps negatives and very large numbers) and fits
well within the 1000 s time budget.
"""

import time
import numpy as np
from scipy import optimize

# ----------------------------------------------------------------------
# Helper: sub‑gradient of the maximal convolution entry
def _max_conv_gradient(a: np.ndarray, max_idx: np.ndarray) -> np.ndarray:
    """Return ∂/∂a_i max_k (a*a)_k  (sub‑gradient) as a 1‑D array."""
    n = a.shape[0]
    g = np.zeros_like(a)
    for k in max_idx:
        # i ranges over all positions where a_{k-i} is defined
        start = max(0, k - (n - 1))
        end = min(k, n - 1)
        i = np.arange(start, end + 1, dtype=int)
        j = k - i
        g[i] += 2.0 * a[j]
    return g


# ----------------------------------------------------------------------
# Optional LP direction taken from the original code (kept for occasional use)
def _solve_convolution_lp(f_sequence, rhs):
    """Solve  max Σ b_j   s.t.  (f * b)_k ≤ rhs,  b ≥ 0."""
    n = len(f_sequence)
    c = -np.ones(n)                     # maximise Σ b_j   → minimise -Σ b_j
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
    a_ub = np.vstack([a_ub, -np.eye(n)])   # also enforce b ≥ 0
    b_ub = np.hstack([b_ub, np.zeros(n)])
    # tiny time limit so that a single LP never stalls
    res = optimize.linprog(c, A_ub=a_ub, b_ub=b_ub,
                          method='highs',
                          options={'time_limit': 5.0, 'disp': False})
    if res.success:
        return res.x
    return None


def _lp_improvement_step(seq: np.ndarray) -> np.ndarray | None:
    """One LP‑based improvement step (the SOTA direction)."""
    n = seq.shape[0]
    s = seq.sum()
    if s < 1e-12:
        return None
    # normalise to the standard ℓ₁–norm √(2n)
    seq_norm = seq * (np.sqrt(2.0 * n) / s)
    rhs = np.max(np.convolve(seq_norm, seq_norm))
    g = _solve_convolution_lp(seq_norm, rhs)
    if g is None:
        return None
    # re‑normalise g to the same ℓ₁–norm
    g = g * (np.sqrt(2.0 * n) / g.sum())
    # small convex combination (the original algorithm used t = 0.01)
    t = 0.02
    new_seq = (1.0 - t) * seq + t * g
    # keep sum = 1 for our own bookkeeping
    new_seq = np.maximum(new_seq, 0.0)
    new_seq /= new_seq.sum()
    return new_seq


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Return a list of non‑negative heights (float) that (hopefully)
    lowers the evaluation function below the current bound 2.0.

    The routine performs a short gradient‑guided hill‑climb with
    occasional random perturbations and a fallback LP step.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0            # a tiny safety margin

    # ------------------------------------------------------------------
    # Problem size – we honour the length of the reference construction
    # (height_sequence_1) but also allow the optimiser to use a shorter
    # vector for speed if the reference is extremely long.
    # ------------------------------------------------------------------
    n = len(height_sequence_1) if 'height_sequence_1' in globals() else 2000
    if n > 5000:                     # keep the search reasonably fast
        n = 3000

    # ------------------------------------------------------------------
    # Two possible seeds: the provided reference and a fresh random one.
    # ------------------------------------------------------------------
    candidates = []
    if 'height_sequence_1' in globals():
        ref = np.array(height_sequence_1[:n], dtype=float)
        # normalise to sum 1 (evaluate_sequence is scale‑invariant)
        ref = np.maximum(ref, 0.0)
        if ref.sum() == 0:
            ref = np.ones_like(ref) / n
        else:
            ref = ref / ref.sum()
        candidates.append(ref)

    # random Dirichlet start
    rand_start = np.random.rand(n)
    rand_start /= rand_start.sum()
    candidates.append(rand_start)

    best_seq = None
    best_score = np.inf

    # ------------------------------------------------------------------
    # Main optimisation loop – we iterate over the two starts for a while
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # pick which starting point to use (alternating)
        start_vec = candidates[0] if (np.random.rand() < 0.5) else candidates[1]
        a = start_vec.copy()
        cur_score = float('inf')

        # inner loop for a single trajectory
        inner_deadline = time.time() + 0.75 * (deadline - time.time())
        while time.time() < inner_deadline:
            # ------------------------------------------------------------------
            # 1) current score & convolution
            # ------------------------------------------------------------------
            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.copy()
                print(f"[{time.time():.1f}] New best score: {best_score:.6f}")

            # ------------------------------------------------------------------
            # 2) gradient of the maximal convolution entry
            # ------------------------------------------------------------------
            c = np.convolve(a, a)
            M = c.max()
            # consider all indices that are within a tiny tolerance of the max
            max_idx = np.where(c >= M - 1e-12)[0]
            g = _max_conv_gradient(a, max_idx)

            # ------------------------------------------------------------------
            # 3) pick a high‑gradient and a low‑gradient coordinate
            # ------------------------------------------------------------------
            # percentile based thresholds (tunable)
            high_thresh = np.percentile(g, 90)
            low_thresh = np.percentile(g, 10)
            high_candidates = np.where(g >= high_thresh)[0]
            low_candidates = np.where(g <= low_thresh)[0]

            if high_candidates.size == 0 or low_candidates.size == 0:
                # fall back to a tiny random perturbation
                pert = (np.random.rand(n) - 0.5) * 1e-4
                a = np.maximum(a + pert, 0.0)
                a /= a.sum()
                continue

            i = np.random.choice(high_candidates)
            j = np.random.choice(low_candidates)
            # transfer a fraction of the mass at i to j
            frac = 0.12                     # step size (tunable)
            delta = frac * a[i]
            if delta <= 0:
                continue
            a[i] -= delta
            a[j] += delta

            # ------------------------------------------------------------------
            # 4) occasional random shake‑up (helps escape plateaus)
            # ------------------------------------------------------------------
            if np.random.rand() < 0.03:
                shake = (np.random.rand(n) - 0.5) * 5e-3
                a = np.maximum(a + shake, 0.0)

            # ------------------------------------------------------------------
            # 5) occasional LP improvement step (the original approach)
            # ------------------------------------------------------------------
            if np.random.rand() < 0.02:
                lp_seq = _lp_improvement_step(a)
                if lp_seq is not None:
                    a = lp_seq

            # ------------------------------------------------------------------
            # 6) re‑normalise to keep sum = 1 (scale invariant)
            # ------------------------------------------------------------------
            a = np.maximum(a, 0.0)
            s = a.sum()
            if s == 0:
                a = np.ones_like(a) / n
            else:
                a /= s

        # after the inner trajectory we keep the refined version as a new start
        candidates.append(a.copy())
        # keep only the two most promising starting points
        if len(candidates) > 5:
            # evaluate each and keep the two with lowest score
            scores = [evaluate_sequence(x.tolist()) for x in candidates]
            keep_idx = np.argsort(scores)[:2]
            candidates = [candidates[i] for i in keep_idx]

    # ------------------------------------------------------------------
    # Return the best sequence found (as a plain Python list)
    # ------------------------------------------------------------------
    if best_seq is None:
        # as a safeguard – should never happen
        return [1.0]
    # final safety: ensure the list complies with the evaluator’s caps
    best_seq = np.clip(best_seq, 0.0, 1000.0)
    return best_seq.tolist()