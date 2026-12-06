"""
search_step_heights.py

Search for a non‑negative step‑function (a list of heights) that minimizes

    2 * n * max(conv(a, a)) / (sum(a) ** 2)

where `conv` is the full (linear) convolution.  The code follows the
state‑of‑the‑art iterative scheme that alternates between a linear‑program
direction (maximising the total mass while keeping the current convolution
bound) and a line‑search over the mixing coefficient.  Several small
enhancements are added:

*   Start from a few diverse initial sequences (the provided SOTA sequence
    and a few random Dirichlet draws) and keep the best.
*   For every LP direction try a set of mixing factors
    ``t ∈ {0.01,0.05,0.1,0.2,0.4,0.6,0.8}`` and keep the one that gives the
    largest improvement – this replaces the fixed tiny step used previously.
*   If the LP fails or no mixing improves the score, a tiny random
    perturbation is applied to avoid stagnation.
*   The loop runs until the allotted time (default 1000 s) is exhausted,
    constantly updating the best sequence seen.

The function `propose_candidate` returns the best list of floats
found within the time budget.
"""

import time
import numpy as np
from scipy import optimize

# ----------------------------------------------------------------------
# Helper: solve the LP  max  Σ b_j   s.t.   (f * b)_k ≤ M   and   b ≥ 0
# ----------------------------------------------------------------------
def solve_convolution_lp(f, M):
    """
    Solve the linear program that maximises the sum of the new sequence `b`
    while keeping its convolution with a fixed sequence `f` bounded by `M`.

    Parameters
    ----------
    f : sequence of float
        Normalised sequence (sum = sqrt(2*n)).
    M : float
        Current upper bound on the convolution (max value of f*f).

    Returns
    -------
    np.ndarray or None
        The optimiser `b` (still un‑normalised) if successful, otherwise None.
    """
    n = len(f)
    # maximise Σ b_j  → minimise −Σ b_j
    c = -np.ones(n)

    # Build the convolution constraints: (f * b)_k ≤ M  for k = 0 … 2n‑2
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # (f * b)_k = Σ_i f_i * b_{k-i}
        # fill the appropriate coefficient
        i_min = max(0, k - (n - 1))
        i_max = min(k, n - 1)
        # i runs over indices of f that contribute to this k
        # then j = k - i is the index of b
        for i in range(i_min, i_max + 1):
            j = k - i
            row[j] = f[i]
        rows.append(row)

    # Non‑negativity:  -b ≤ 0
    rows.append(-np.eye(n))
    A_ub = np.vstack(rows)
    b_ub = np.hstack([np.full(2 * n - 1, M), np.zeros(n)])

    # Use the HiGHS solver – fast and reliable
    res = optimize.linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        method="highs",
        # give the solver a modest per‑call time limit (seconds)
        options={"time_limit": 8.0, "presolve": True},
    )
    if res.success:
        # ensure a clean Python list of floats
        return np.array([float(x) for x in res.x])
    return None


# ----------------------------------------------------------------------
# Core optimisation loop
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Return a list of non‑negative heights that (hopefully) yields a
    low value of `evaluate_sequence`.  The algorithm respects the time
    budget and prints progress information.

    Parameters
    ----------
    seed : int, optional
        Random seed for reproducibility.
    budget_s : float, optional
        Maximum time (seconds) allowed for the search.
    **kwargs : dict
        Ignored – kept for compatibility with the testing harness.

    Returns
    -------
    list[float]
        The best sequence discovered.
    """
    rng = np.random.default_rng(seed)
    deadline = time.time() + budget_s - 0.5   # keep a small safety margin

    # ------------------------------------------------------------------
    # 1. Prepare a few diverse starting points (including the provided one)
    # ------------------------------------------------------------------
    try:
        # `height_sequence_1` is provided in the execution environment
        seq_sota = list(height_sequence_1)      # existing construction
    except NameError:
        seq_sota = None

    n = len(seq_sota) if seq_sota is not None else 1467   # fall back length
    # normalisation used by the LP routine (sum = sqrt(2*n))
    target_sum = np.sqrt(2.0 * n)

    initial_seqs = []

    if seq_sota is not None:
        initial_seqs.append(seq_sota.copy())

    # a few random Dirichlet‑like starts (exponential draws, then normalised)
    for _ in range(4):
        rand = rng.exponential(scale=1.0, size=n)
        if rand.sum() == 0:
            rand[0] = 1.0
        rand = rand * (target_sum / rand.sum())
        initial_seqs.append(rand.tolist())

    # ------------------------------------------------------------------
    # 2. Pick the best initial sequence according to the evaluation
    # ------------------------------------------------------------------
    best_seq = None
    best_score = float("inf")

    def evaluate_and_update(seq):
        """Helper – evaluate a candidate and keep it if it improves."""
        nonlocal best_seq, best_score
        # evaluate_sequence expects a Python list of pure floats
        sc = evaluate_sequence([float(x) for x in seq])
        if sc < best_score:
            best_score = sc
            best_seq = seq.copy()
            print(f"[{time.time():.2f}] New best score: {best_score:.6f}")
        return sc

    for s in initial_seqs:
        evaluate_and_update(s)

    # Safety: if all initial attempts failed, fall back to a uniform vector
    if best_seq is None:
        best_seq = [target_sum / n] * n
        best_score = evaluate_and_update(best_seq)

    current_seq = best_seq.copy()

    # ------------------------------------------------------------------
    # 3. Main optimisation loop
    # ------------------------------------------------------------------
    iteration = 0
    while time.time() < deadline:
        iteration += 1

        # Normalise the current sequence to the LP-friendly scale
        cur_sum = sum(current_seq)
        if cur_sum < 1e-12:                # should never happen, but guard
            break
        norm_factor = target_sum / cur_sum
        f_norm = [x * norm_factor for x in current_seq]

        # Current convolution bound (the maximum entry of f*f)
        conv_full = np.convolve(f_norm, f_norm)
        M = float(conv_full.max())

        # --------------------------------------------------------------
        # 3a. Solve the LP to obtain a promising direction g
        # --------------------------------------------------------------
        g = solve_convolution_lp(f_norm, M)

        if g is None:
            # LP failed – perform a tiny random shuffle to leave the
            # current neighbourhood.
            i, j = rng.integers(0, n, size=2)
            delta = current_seq[i] * 0.02
            current_seq[i] = max(0.0, current_seq[i] - delta)
            current_seq[j] = current_seq[j] + delta
            continue

        # Re‑normalise g so that its sum equals the LP target (sqrt(2*n))
        g_sum = float(g.sum())
        if g_sum == 0:
            continue
        g_norm = (g * (target_sum / g_sum)).tolist()

        # --------------------------------------------------------------
        # 3b. Line‑search over several mixing coefficients
        # --------------------------------------------------------------
        t_candidates = [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
        best_mix_seq = None
        best_mix_score = float("inf")

        for t in t_candidates:
            mixed = [(1.0 - t) * a + t * b for a, b in zip(current_seq, g_norm)]
            sc = evaluate_sequence([float(x) for x in mixed])
            if sc < best_mix_score:
                best_mix_score = sc
                best_mix_seq = mixed

        # --------------------------------------------------------------
        # 3c. Accept the best mixing if it improves the global best.
        # --------------------------------------------------------------
        if best_mix_score < best_score:
            current_seq = best_mix_seq
            evaluate_and_update(current_seq)
            continue
        else:
            # No improvement – use a very small step to keep moving,
            # otherwise we may get stuck.
            t = 0.01
            current_seq = [(1.0 - t) * a + t * b for a, b in zip(current_seq, g_norm)]

        # --------------------------------------------------------------
        # 3d. Occasional random perturbation to shake out of plateaus
        # --------------------------------------------------------------
        if rng.random() < 0.015:
            idx = rng.integers(0, n)
            # add a tiny Gaussian bump, keep non‑negativity
            bump = max(0.0, current_seq[idx] + rng.normal(scale=0.01))
            current_seq[idx] = bump

        # occasional sanity print
        if iteration % 30 == 0:
            print(f"[{time.time():.2f}] Iter {iteration}, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Return the best sequence we have found (as a plain Python list of floats)
    # ------------------------------------------------------------------
    print(f"Finished after {iteration} iterations, best score = {best_score:.6f}")
    # Ensure the output conforms to the required type
    return [float(x) for x in best_seq]