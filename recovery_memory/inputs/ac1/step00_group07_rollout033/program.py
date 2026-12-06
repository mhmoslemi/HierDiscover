"""
Propose a candidate step‑function sequence.

The algorithm mixes three ideas:
1.  A deterministic “zig‑zag” re‑ordering of the initial values – large
    values are placed at the beginning, the next largest at the end,
    and so on.  This often reduces the central convolution peak.
2.  An LP‑based improvement step that is the same idea as the published
    SOTA but with a larger mixing factor and a simple step‑size schedule.
    The LP maximises the total mass of a new sequence `g` while keeping
    the convolution with the current sequence bounded by the current
    maximum.  A convex combination `(1‑t)·f + t·g` reduces the maximum
    convolution.
3.  A cheap stochastic local search (small mass transfers between two
    coordinates) that fine‑tunes the sequence after the LP phase.

The whole search runs inside the allotted time budget and returns the
best sequence found.  All numbers are non‑negative, the sequence length
is inherited from the provided `height_sequence_1` (or chosen at random)
and the routine never exceeds the security checks in `evaluate_sequence`.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _normalize(seq):
    """Scale the sequence so that its sum equals sqrt(2·len(seq))."""
    seq = np.asarray(seq, dtype=float)
    s = seq.sum()
    if s == 0:
        return seq.tolist()
    target = np.sqrt(2.0 * len(seq))
    seq = seq * (target / s)
    return seq.tolist()


def _max_convolution(seq):
    """Return max of the aperiodic convolution a*a."""
    # np.convolve uses a fast FFT implementation for large arrays.
    b = np.convolve(seq, seq)
    return float(b.max())


def _lp_direction(f_seq, rhs):
    """
    Solve the LP:
        maximise   sum(b)
        subject to  conv(f, b) <= rhs   (for every shift)
                    b >= 0
    Returns the optimal b as a NumPy array or ``None`` on failure.
    """
    n = len(f_seq)
    # objective: minimise -sum(b)  (= maximise sum(b))
    c = -np.ones(n)

    # Build the convolution constraints: each row k contains f_i
    # at column j where i + j = k.
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n, dtype=float)
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        # for i in [i_min, i_max] we have j = k - i
        # row[j] = f_i
        indices_i = np.arange(i_min, i_max + 1)
        indices_j = k - indices_i
        row[indices_j] = f_seq[indices_i]
        rows.append(row)

    # non‑negativity constraints ( -b <= 0 )
    A_ub = np.vstack([rows, -np.eye(n)])
    b_ub = np.hstack([np.full(2 * n - 1, rhs, dtype=float), np.zeros(n, dtype=float)])

    # Solve with the HiGHS solver (fast and reliable)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, method='highs')
    if res.success:
        return res.x
    return None


def _lp_improve(seq, step):
    """
    One LP‑based improvement step.
    ``step`` is the mixing coefficient t in (1‑t)·f + t·g.
    Returns the mixed sequence (still a Python list).
    """
    n = len(seq)
    s = np.sum(seq)
    if s == 0:
        return seq

    # Normalise to the canonical sum sqrt(2n) – required by the LP.
    f = np.array(seq, dtype=float) * (np.sqrt(2.0 * n) / s)

    # Current maximum convolution (rhs of the LP).
    rhs = _max_convolution(f)

    # Find the g with the largest possible total mass that respects the bound.
    g = _lp_direction(f, rhs)
    if g is None:
        return seq

    # Re‑normalise g to the canonical sum as well.
    g = np.array(g, dtype=float)
    g = g * (np.sqrt(2.0 * n) / g.sum())

    # Convex combination.
    new_seq = (1.0 - step) * f + step * g
    # Return a plain Python list (evaluate_sequence works with that).
    return new_seq.tolist()


# ----------------------------------------------------------------------
# Main entry point required by the framework
# ----------------------------------------------------------------------


def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a sequence with a low value of ``evaluate_sequence``.

    Parameters
    ----------
    seed : int, optional
        Random seed for reproducibility.
    budget_s : float, optional
        Time budget in seconds.
    **kwargs : dict
        Ignored – present for API compatibility.

    Returns
    -------
    list[float]
        The best sequence discovered within the time limit.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 2.0   # leave a small safety margin

    # ------------------------------------------------------------------
    # 1) Initialise – use the supplied SOTA sequence if available.
    # ------------------------------------------------------------------
    try:
        init_seq = list(height_sequence_1)   # global provided by the harness
        n = len(init_seq)
    except Exception:
        # Fallback: a random starting point with a reasonable length.
        n = np.random.randint(1500, 3000)
        init_seq = np.random.random(n).tolist()

    # Normalise once (objective is scale‑invariant).
    curr_seq = _normalize(init_seq)
    best_seq = curr_seq[:]
    best_score = evaluate_sequence(best_seq)
    print(f"[init] len={n}, score={best_score:.6f}")

    # ------------------------------------------------------------------
    # 2) Deterministic “zig‑zag” re‑ordering.
    # ------------------------------------------------------------------
    values_desc = np.sort(best_seq)[::-1]            # descending order
    zz = np.empty_like(values_desc)
    left, right = 0, n - 1
    toggle = True
    for v in values_desc:
        if toggle:
            zz[left] = v
            left += 1
        else:
            zz[right] = v
            right -= 1
        toggle = not toggle
    zz = _normalize(zz.tolist())
    zz_score = evaluate_sequence(zz)
    if zz_score < best_score:
        best_seq = zz[:]
        best_score = zz_score
        print(f"[zigzag] improved to {best_score:.6f}")

    # ------------------------------------------------------------------
    # 3) LP‑based improvement with a decreasing mixing factor.
    # ------------------------------------------------------------------
    step = 0.25                      # start with a relatively large step
    while time.time() < deadline and step > 0.001:
        cand = _lp_improve(best_seq, step)
        cand = _normalize(cand)
        cand_score = evaluate_sequence(cand)
        if cand_score < best_score:
            best_seq = cand[:]
            best_score = cand_score
            print(f"[LP] step={step:.4f} -> new best {best_score:.6f}")
        # geometric decay of the mixing factor
        step *= 0.85

    # ------------------------------------------------------------------
    # 4) Stochastic local refinement (small mass transfers).
    # ------------------------------------------------------------------
    seq = best_seq[:]
    curr_score = best_score
    temperature = 0.1
    it = 0
    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j:
            continue

        # Transfer a modest fraction of mass from i to j.
        delta = 0.05 * seq[i]                     # 5 % of the donor
        if delta <= 0:
            continue
        new_seq = seq[:]
        new_seq[i] -= delta
        new_seq[j] += delta

        # Guard against negative values (should not happen with the 5 % rule).
        if new_seq[i] < 0:
            continue

        new_score = evaluate_sequence(new_seq)
        # Accept if better, otherwise with a Metropolis probability.
        if new_score < curr_score or np.random.rand() < np.exp((curr_score - new_score) / (temperature + 1e-12)):
            seq = new_seq
            curr_score = new_score
            if new_score < best_score:
                best_seq = new_seq[:]
                best_score = new_score
                print(f"[SA] iter={it} -> improved {best_score:.6f}")

        # Simple cooling schedule.
        temperature *= 0.9999
        it += 1
        if it % 5000 == 0:
            print(f"[SA] iter={it}, cur={curr_score:.6f}, best={best_score:.6f}")

    print(f"[final] best score = {best_score:.6f} (length {len(best_seq)})")
    return best_seq