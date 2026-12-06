"""
Hybrid local‐search for the step–function inequality.

The objective to minimise is

    score = 2 * n * max(conv(a, a)) / (sum(a) ** 2)

where `conv` is the ordinary (linear) convolution of a non‑negative
sequence with itself.  The value is invariant under a global scaling of
`a`, therefore the search works with an arbitrary normalisation
(e.g. sum(a) = 1).

The algorithm proceeds in three stages:

1. **Initialisation** – several different start vectors are created:
   – a slice of the previously known best sequence `height_sequence_1`,
   – a plain uniform vector,
   – a random Dirichlet vector (random positive numbers normalised to sum = 1),
   – a few classic spectral windows (Hann, Hamming, Blackman).

2. **LP direction step** – for the current vector `f` we solve the linear
   program

        maximise  Σ b_j
        subject to  (f * b)_k ≤ M   for all k          (M = max(f*f))
                    b_j ≥ 0

   The solution `g` is a feasible direction that raises the total weight
   while keeping the convolution bound `M`.  A small convex combination
   `new = (1‑t)·f + t·g` (t≈0.1..0.02) is tested and accepted if it
   improves the score.

3. **Random perturbations** – when the LP fails (or very rarely) a random
   move that preserves the total sum is performed:
   two indices i≠j are chosen and a random amount δ is transferred from
   i to j (always keeping entries ≥0).  Afterwards the new sequence is
   evaluated.

The loop is run until the time budget (default 1000 s, with a 5 s safety
margin) expires.  The best sequence found over all restarts is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: linear programme that tries to increase the total sum
# while keeping the convolution with the current sequence ≤ rhs.
# ----------------------------------------------------------------------
def solve_convolution_lp(f_seq, rhs, time_limit=0.5):
    """Return a feasible vector `b` (as np.ndarray) with maximal sum
    under the constraint (f_seq * b)_k ≤ rhs for all k.
    Returns None if the LP fails or exceeds the time limit."""
    n = len(f_seq)
    # Objective: maximise sum(b)  → minimise -sum(b)
    c = -np.ones(n)

    # Build convolution constraints for each offset k = 0 … 2n-2
    a_ub = []
    b_ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # row[j] = f_seq[i] where i + j = k  ⇔  i = k - j
        for j in range(n):
            i = k - j
            if 0 <= i < n:
                row[j] = f_seq[i]
        a_ub.append(row)
        b_ub.append(rhs)

    # Non‑negativity constraints (already implied by bounds but added for safety)
    a_ub = np.vstack([a_ub, -np.eye(n)])
    b_ub = np.hstack([b_ub, np.zeros(n)])

    # The high‑level API of `linprog` does not expose a per‑call time limit
    # in all SciPy versions, therefore we enforce a very small `max_iter`
    # and rely on the fact that the problem is tiny (n ≤ 2000).
    try:
        res = linprog(
            c,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=[(0, None)] * n,
            method="highs",
            options={"presolve": True, "time_limit": time_limit},
        )
    except Exception:   # pragma: no cover
        return None

    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Random perturbation that keeps the total sum constant.
# ----------------------------------------------------------------------
def random_perturb(seq, sigma=0.1):
    """Transfer a small random amount of mass between two positions."""
    n = len(seq)
    i, j = np.random.choice(n, 2, replace=False)

    # amount we try to move – a fraction of the source entry
    delta = (np.random.rand() - 0.5) * sigma * seq[i]
    # keep both entries non‑negative
    delta = np.clip(delta, -seq[j], seq[i])

    new_seq = seq.copy()
    new_seq[i] -= delta
    new_seq[j] += delta
    return new_seq


# ----------------------------------------------------------------------
# Generate a few classic window shapes (all are non‑negative).
# ----------------------------------------------------------------------
def make_window(n, kind):
    t = np.arange(n, dtype=float)
    if kind == "hann":
        w = 0.5 * (1 - np.cos(2 * np.pi * t / (n - 1)))
    elif kind == "hamming":
        w = 0.54 - 0.46 * np.cos(2 * np.pi * t / (n - 1))
    elif kind == "blackman":
        w = (
            0.42
            - 0.5 * np.cos(2 * np.pi * t / (n - 1))
            + 0.08 * np.cos(4 * np.pi * t / (n - 1))
        )
    else:                   # fallback – uniform
        w = np.ones(n)
    # Normalise to keep the invariant sum = 1 (any scaling works)
    w_sum = w.sum()
    if w_sum == 0:
        w = np.ones(n) / n
    else:
        w = w / w_sum
    return w.tolist()


# ----------------------------------------------------------------------
# Core improvement routine – one attempt for a fixed length.
# ----------------------------------------------------------------------
def improve_sequence(start_seq, deadline):
    """Iteratively improve `start_seq` until the time budget expires.
    Returns the best sequence (list) seen during this attempt."""
    best_seq = start_seq.copy()
    best_score = evaluate_sequence(best_seq)

    curr_seq = start_seq.copy()
    curr_score = best_score

    # small step size schedule for the LP mixing
    step_schedule = [0.12, 0.07, 0.04, 0.02, 0.01]

    while time.time() < deadline:
        # ---- 1. LP direction -------------------------------------------------
        conv = np.convolve(curr_seq, curr_seq)
        M = conv.max()
        g = solve_convolution_lp(curr_seq, M, time_limit=0.2)

        if g is not None:
            # Try a few mixing factors; accept the first improvement.
            for t in step_schedule:
                cand = (1.0 - t) * np.array(curr_seq) + t * g
                cand = cand.tolist()
                score = evaluate_sequence(cand)
                if score < curr_score:
                    curr_seq = cand
                    curr_score = score
                    break
        else:
            # ---- 2. Random perturbation --------------------------------------
            cand = random_perturb(curr_seq, sigma=0.15)
            score = evaluate_sequence(cand)
            if score < curr_score:
                curr_seq = cand
                curr_score = score

        # keep the overall best
        if curr_score < best_score:
            best_seq = curr_seq.copy()
            best_score = curr_score
            # occasional log
            print(
                f"[{time.time():.1f}] New best score = {best_score:.6f} (len={len(best_seq)})"
            )

        # Occasionally restart from a fresh random vector (helps escape plateaus)
        if np.random.rand() < 0.001:
            n = len(curr_seq)
            rnd = np.random.dirichlet(np.ones(n)).tolist()
            curr_seq = rnd
            curr_score = evaluate_sequence(curr_seq)

    return best_seq


# ----------------------------------------------------------------------
# Main entry point required by the evaluator.
# ----------------------------------------------------------------------
def propose_candidate(seed=0, budget_s=1000, **kwargs):
    """
    Search for a step‑function (list of non‑negative heights) that yields a low
    evaluation score.  The method runs several independent restarts with modest
    sequence lengths (50‑800) and combines a linear‑programming direction step
    with simple random perturbations.  The best sequence found before the time
    limit is returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0    # small safety margin

    best_overall_seq = None
    best_overall_score = float("inf")

    # ------------------------------------------------------------------
    # 1. Prepare a pool of initial candidates (different lengths & shapes)
    # ------------------------------------------------------------------
    init_candidates = []

    # a) a slice of the historic solution (if present)
    if "height_sequence_1" in globals():
        hs = height_sequence_1
        # try a few different lengths obtained by truncation / padding
        for L in [200, 400, 800]:
            if len(hs) >= L:
                init_candidates.append(hs[:L])
            else:
                # pad with zeros to reach L
                pad = [0.0] * (L - len(hs))
                init_candidates.append(hs + pad)

    # b) uniform vectors of various lengths
    for L in [64, 128, 256, 512]:
        init_candidates.append([1.0 / L] * L)

    # c) random Dirichlet vectors
    for _ in range(5):
        L = np.random.randint(80, 300)
        init_candidates.append(np.random.dirichlet(np.ones(L)).tolist())

    # d) classic spectral windows
    for kind in ["hann", "hamming", "blackman"]:
        for L in [120, 240, 480]:
            init_candidates.append(make_window(L, kind))

    # ------------------------------------------------------------------
    # 2. Run independent improvement attempts until time runs out.
    # ------------------------------------------------------------------
    for cand in init_candidates:
        if time.time() >= deadline:
            break
        # normalise to have sum = 1 (any scale works, but prevents
        # accidental near‑zero sums which would cause INF)
        cand = np.array(cand, dtype=float)
        if cand.sum() == 0:
            cand = np.ones_like(cand) / len(cand)
        else:
            cand = cand / cand.sum()
        cand = cand.tolist()

        # allocate a small slice of the remaining time to this run
        remaining = deadline - time.time()
        run_deadline = time.time() + min(remaining, 30.0)   # at most 30 s per run

        improved = improve_sequence(cand, run_deadline)
        score = evaluate_sequence(improved)

        if score < best_overall_score:
            best_overall_seq = improved
            best_overall_score = score
            print(
                f"[{time.time():.1f}] Global best updated: score={best_overall_score:.6f}, len={len(best_overall_seq)}"
            )

    # ------------------------------------------------------------------
    # 3. If nothing succeeded (unlikely), fall back to a simple uniform vector.
    # ------------------------------------------------------------------
    if best_overall_seq is None:
        n = 200
        best_overall_seq = [1.0 / n] * n
        best_overall_score = evaluate_sequence(best_overall_seq)
        print("Fallback to uniform sequence.")

    print(
        f"Finished search. Best score = {best_overall_score:.6f} with length {len(best_overall_seq)}"
    )
    return best_overall_seq