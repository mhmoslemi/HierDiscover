"""
Hybrid optimisation for the step‑function bound.

The objective to minimise is
    2·n·max(conv(a,a)) / (sum(a)^2)

After normalising the sum to √(2n) this reduces to minimising the
ℓ∞‑norm of the self‑convolution.
The algorithm combines two complementary strategies:

1.  Gradient‑like moves that transfer a small amount of mass from indices
    that contribute most to the current maximal convolution value toward
    far‑away indices (edges).  This is a cheap, locality‑aware descent step.

2.  An occasional linear‑programming (LP) step that finds a new feasible
    vector `g` with a larger ℓ1‑norm while respecting the same convolution
    bound.  Mixing the current vector with `g` (with several step sizes)
    can give a strong global improvement.

A simulated‑annealing style acceptance rule allows occasional uphill
moves to escape plateaus.  The search runs until the allotted budget is
exhausted (default ≈ 950 s, leaving a safety margin) and returns the
best sequence discovered.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _fast_eval(seq: np.ndarray) -> float:
    """Fast surrogate of evaluate_sequence: returns the exact objective."""
    n = seq.size
    if seq.sum() < 0.01:
        return float("inf")
    conv = np.convolve(seq, seq)
    max_conv = conv.max()
    return 2.0 * n * max_conv / (seq.sum() ** 2)


def _clip_and_normalise(seq: np.ndarray, target_sum: float) -> np.ndarray:
    """Clip to the allowed range and scale to the required total sum."""
    seq = np.clip(seq, 0.0, 1000.0)
    current = seq.sum()
    if current == 0:
        return seq
    return seq * (target_sum / current)


def _solve_convolution_lp(f: np.ndarray, rhs: float) -> np.ndarray | None:
    """
    Solve the LP:
        maximise   sum(b)
        subject to   conv(f, b) <= rhs   (for every convolution entry)
                     b >= 0
    Returns the optimal `b` (numpy array) or None on failure.
    """
    n = f.size
    # Objective: maximise sum(b)  →  minimise -1·b
    c = -np.ones(n)

    # Build the convolution constraints: for each k, sum_i f[i] * b[k-i] <= rhs
    rows = []
    rhs_vec = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # i runs over indices where 0 <= k-i < n  ⇔ i ∈ [max(0,k-(n-1)), min(n-1,k)]
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        # For each i, the corresponding coefficient for b[j] (j = k-i) is f[i]
        for i in range(i_min, i_max + 1):
            j = k - i
            row[j] += f[i]
        rows.append(row)
        rhs_vec.append(rhs)

    A_ub = np.vstack(rows)
    b_ub = np.array(rhs_vec)

    # Bounds: b >= 0
    bounds = [(0.0, None)] * n

    # Use the high‑performance HiGHS interior‑point solver
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method="highs", options={"presolve": True, "time_limit": 5.0})
    if res.success:
        return np.array(res.x)
    return None


def _gradient_move(seq: np.ndarray, step_frac: float) -> np.ndarray:
    """
    One gradient‑like move:
    * locate the convolution index k where the max occurs,
    * find the pair (i, j=k-i) that contributes most to that max,
    * transfer a fraction of a[i] to a far‑away index.
    """
    n = seq.size
    conv = np.convolve(seq, seq)
    k_max = int(np.argmax(conv))

    # compute contributions a[i]*a[k_max-i] for all feasible i
    i_vals = np.arange(n)
    j_vals = k_max - i_vals
    mask = (j_vals >= 0) & (j_vals < n)
    prod = np.zeros_like(seq)
    prod[mask] = seq[i_vals[mask]] * seq[j_vals[mask]]

    # source index: the one with the largest contribution
    i_src = int(np.argmax(prod))
    if seq[i_src] <= 0.0:
        # fallback to a random centre index
        centre = int((n - 1) / 2)
        i_src = centre

    # target index: bias strongly towards the edges
    distances = np.abs(i_vals - (n - 1) / 2)
    probs = distances / distances.sum()
    i_tgt = int(np.random.choice(n, p=probs))

    # amount to move
    delta = step_frac * seq[i_src]
    if delta > seq[i_src]:
        delta = seq[i_src]

    new_seq = seq.copy()
    new_seq[i_src] -= delta
    new_seq[i_tgt] += delta
    return new_seq


# ----------------------------------------------------------------------
# Main candidate generator
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a low‑value step‑function sequence.

    Parameters
    ----------
    seed: int
        Random seed for reproducibility.
    budget_s: float
        Time budget in seconds (the caller reserves a safety margin).

    Returns
    -------
    list[float]
        The best sequence found within the time limit.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + max(0.0, budget_s - 5.0)   # keep a few seconds margin

    # ------------------------------------------------------------------
    # Choose problem size and initial sequence
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.array(height_sequence_1, dtype=float)
        n = init.size
    else:
        n = 500
        init = np.random.rand(n)

    # Normalise the sum to sqrt(2n) – the same scaling used by the SOTA code.
    target_sum = np.sqrt(2.0 * n)
    init = _clip_and_normalise(init, target_sum)

    # Keep a copy of the best solution found so far
    best_seq = init.copy()
    best_score = _fast_eval(best_seq)

    # Current working sequence (may wander away from the best)
    cur_seq = best_seq.copy()
    cur_score = best_score

    # ------------------------------------------------------------------
    # Hyper‑parameters
    # ------------------------------------------------------------------
    # probability of invoking the LP step on an iteration
    lp_prob = 0.12
    # step fractions for the gradient moves (decays over time)
    step_frac = 0.06
    # mixtures to try when we have a candidate `g` from the LP
    mix_fractions = (0.01, 0.04, 0.10, 0.20, 0.35)
    # simple temperature schedule for occasional uphill acceptance
    temp_start = 0.1
    temp_end = 1e-4

    it = 0
    last_print = time.time()
    while time.time() < deadline:
        it += 1
        # Linear‑programming refinement
        if np.random.rand() < lp_prob:
            # Normalise the current vector to the target sum
            cur_norm = cur_seq * (target_sum / cur_seq.sum())
            rhs = np.max(np.convolve(cur_norm, cur_norm))
            g = _solve_convolution_lp(cur_norm, rhs)

            if g is not None:
                # Scale g back to the same sum as cur_norm
                g = g * (target_sum / g.sum())
                # Try several mixing coefficients
                for t in mix_fractions:
                    new_seq = (1.0 - t) * cur_seq + t * g
                    new_seq = _clip_and_normalise(new_seq, target_sum)
                    new_score = _fast_eval(new_seq)

                    # Accept if it improves the current sequence
                    if new_score < cur_score:
                        cur_seq = new_seq
                        cur_score = new_score
                        # Update global best as well
                        if new_score < best_score:
                            best_seq = new_seq.copy()
                            best_score = new_score
                            print(f"[{it}] LP mix t={t:.2f} → score={best_score:.6f}")
                        break   # stop trying larger t's for this LP

        else:
            # Gradient‑like local move
            new_seq = _gradient_move(cur_seq, step_frac)
            new_seq = _clip_and_normalise(new_seq, target_sum)
            new_score = _fast_eval(new_seq)

            # Simulated‑annealing acceptance
            temperature = temp_start * ((deadline - time.time()) / (deadline - start_time))
            temperature = max(temperature, temp_end)
            accept = False
            if new_score < cur_score:
                accept = True
            else:
                prob = np.exp((cur_score - new_score) / temperature)
                if np.random.rand() < prob:
                    accept = True

            if accept:
                cur_seq = new_seq
                cur_score = new_score
                if new_score < best_score:
                    best_seq = new_seq.copy()
                    best_score = new_score
                    print(f"[{it}] grad move → score={best_score:.6f}")

        # Decay the step size slowly so we get finer adjustments later
        if it % 4000 == 0:
            step_frac = max(step_frac * 0.85, 0.005)

        # Periodic progress report (once per ~2 seconds)
        if time.time() - last_print > 2.0:
            elapsed = time.time() - start_time
            print(f"Time {elapsed:.1f}s | iter {it} | best {best_score:.6f}")
            last_print = time.time()

    # ------------------------------------------------------------------
    # Final sanitisation and return
    # ------------------------------------------------------------------
    best_seq = np.clip(best_seq, 0.0, 1000.0).tolist()

    # One final call to the official evaluator for sanity‑checking (may be skipped)
    try:
        final_val = evaluate_sequence(best_seq)
        print(f"Final evaluated score = {final_val:.6f}")
    except Exception as exc:
        print("Final evaluation failed:", exc)

    return best_seq