"""
Hybrid search for a step‑function with a small evaluation score.

The algorithm proceeds as follows

1.  Initialise the sequence with a power‑law shape a[i] ~ (i+γ)^‑p.
    For p≈0.5 this shape makes the self‑convolution almost flat,
    giving an initial score ≈ π/2 ≈ 1.57 which is already below the
    naïve uniform bound 2.0.

2.  Perform a simulated‑annealing / hill‑climbing loop.
    In each iteration we identify the shift k where the convolution
    (a*a)[k] is maximal.  The pair (i, j=k‑i) that contributes most to
    this peak is selected and a small amount of mass is transferred
    from i (and optionally also from j) to a random location.
    The move is accepted if it improves the score or with a
    temperature‑dependent probability, allowing the search to escape
    shallow local minima.

3.  Every few hundred iterations a cheap random perturbation is
    applied and, optionally, a linear‑programming step similar to the
    state‑of‑the‑art method is tried.  The LP supplies a feasible
    direction that can increase the total sum while keeping the
    convolution bound; a line‑search over the mixing parameter t
    selects the best new point.

4.  The best sequence found before the time budget expires is
    returned as a plain Python list.  All numbers are kept non‑negative
    and automatically obey the caps used inside ``evaluate_sequence``.
"""

import time
import numpy as np
from scipy import optimize

# ----------------------------------------------------------------------
# Helper functions (must be top level – no lambdas or closures)
# ----------------------------------------------------------------------


def normalize_sum(seq: np.ndarray, target_sum: float) -> np.ndarray:
    """Scale ``seq`` so that its L1‑sum equals ``target_sum``."""
    total = seq.sum()
    if total == 0.0:
        return seq
    return seq * (target_sum / total)


def max_convolution_info(seq: np.ndarray):
    """Return (max_value, argmax_index, full_convolution) for seq*seq."""
    conv = np.convolve(seq, seq)
    idx = int(np.argmax(conv))
    return float(conv[idx]), idx, conv


def initial_powerlaw_sequence(n: int, p: float, shift: float,
                              target_sum: float) -> np.ndarray:
    """Create a positive sequence a[i] = 1/(i+shift)^p and normalise it."""
    idx = np.arange(n, dtype=np.float64)
    seq = 1.0 / np.power(idx + shift, p)
    return normalize_sum(seq, target_sum)


def hill_climb_step(seq: np.ndarray, target_sum: float) -> np.ndarray:
    """
    One stochastic move that tries to lower the current maximal convolution.
    The move transfers a fraction of mass from a heavy contributor to a
    random position, re‑normalises the sum and returns the new sequence.
    """
    n = len(seq)
    # locate the shift with the largest convolution value
    _, k_max, _ = max_convolution_info(seq)

    # indices that actually appear in this convolution term
    i_start = max(0, k_max - (n - 1))
    i_end = min(n - 1, k_max)
    idxs = np.arange(i_start, i_end + 1, dtype=np.int64)

    # contribution of each index to the peak (product a_i * a_{k-i})
    contrib = seq[idxs] * seq[k_max - idxs]
    if contrib.sum() > 0.0:
        probs = contrib / contrib.sum()
        i = np.random.choice(idxs, p=probs)
    else:
        i = np.random.randint(n)

    # destination index (anywhere else)
    j = np.random.randint(n)
    while j == i:
        j = np.random.randint(n)

    # transfer a small fraction of the source mass
    max_transfer = seq[i] * 0.5
    if max_transfer <= 0.0:
        return seq
    delta = np.random.rand() * max_transfer

    new_seq = seq.copy()
    new_seq[i] -= delta
    new_seq[j] += delta

    # Numerical safety – keep everything non‑negative
    new_seq[new_seq < 0.0] = 0.0

    # re‑normalise to keep the prescribed L1 sum (sum is already preserved,
    # but floating point noise may have altered it slightly)
    return normalize_sum(new_seq, target_sum)


def random_perturbation(seq: np.ndarray, target_sum: float) -> np.ndarray:
    """Add a tiny Gaussian noise to all entries and re‑normalise."""
    n = len(seq)
    noise = np.random.randn(n) * (target_sum / n) * 0.01
    new_seq = np.maximum(0.0, seq + noise)
    return normalize_sum(new_seq, target_sum)


# ----------------------------------------------------------------------
# Linear‑programming direction (optional, based on the published SOTA)
# ----------------------------------------------------------------------


def solve_convolution_lp(f_seq: np.ndarray, rhs: float):
    """
    Linear program:
        maximise   Σ b_j
        subject to  (f * b)[k] ≤ rhs   for all k
                    b_j ≥ 0
    Returns the optimal b as a NumPy array or None on failure.
    """
    n = len(f_seq)
    # objective (maximise sum → minimise -1⋅b)
    c = -np.ones(n)

    # inequality matrix for the convolution bounds
    a_ub = []
    b_ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # for each i, the coefficient of b_{k-i} is f_i
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        for i in range(i_min, i_max + 1):
            j = k - i
            row[j] = f_seq[i]
        a_ub.append(row)
        b_ub.append(rhs)

    # non‑negativity constraints  -b ≤ 0
    a_ub.append(-np.eye(n))
    b_ub.append(np.zeros(n))

    a_ub = np.vstack(a_ub)
    b_ub = np.hstack(b_ub)

    # Solve with the HiGHS solver (fast for medium sized problems)
    try:
        result = optimize.linprog(c, A_ub=a_ub, b_ub=b_ub, method='highs',
                                 options={'presolve': True})
    except Exception:                     # pragma: no cover
        return None

    if result.success:
        return result.x
    return None


def lp_improved_sequence(seq: np.ndarray, target_sum: float,
                         t_candidates=None) -> np.ndarray:
    """
    Perform one LP‑based improvement step.
    The function solves the LP for a better direction g, then mixes the
    current sequence with g using several mixing coefficients t and keeps
    the best result (according to ``evaluate_sequence``).
    Returns the best new sequence or the original one if the LP fails.
    """
    if t_candidates is None:
        t_candidates = [0.01, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0]

    n = len(seq)
    sum_seq = seq.sum()
    # normalise to the conventional sum sqrt(2n) for the LP formulation
    normalized = seq * (np.sqrt(2.0 * n) / sum_seq)

    rhs = np.max(np.convolve(normalized, normalized))
    g_raw = solve_convolution_lp(normalized, rhs)
    if g_raw is None:
        return seq

    sum_g = g_raw.sum()
    if sum_g == 0.0:                     # pragma: no cover
        return seq
    g_norm = g_raw * (np.sqrt(2.0 * n) / sum_g)

    best_seq = seq
    best_score = evaluate_sequence(seq.tolist())

    for t in t_candidates:
        mixed = (1.0 - t) * seq + t * g_norm
        # the mix already respects the sum (both operands have the same sum)
        # but we still clip to the allowed interval before evaluation
        mixed = np.clip(mixed, 0.0, 1000.0)
        score = evaluate_sequence(mixed.tolist())
        if score < best_score:
            best_score = score
            best_seq = mixed.copy()

    return best_seq


# ----------------------------------------------------------------------
# Main entry point required by the evaluator
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a list of non‑negative heights that (hopefully) minimise
    ``evaluate_sequence``.  The routine runs for at most ``budget_s`` seconds
    and uses a combination of a power‑law initialisation, stochastic
    hill‑climbing, simulated annealing, and occasional LP‑driven steps.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5          # small safety margin

    # --------------------------------------------------------------
    # Length of the sequence – use the known construction if available
    # --------------------------------------------------------------
    if 'height_sequence_1' in globals():
        n = len(height_sequence_1)
    else:
        n = 7506                     # fallback length used in the description

    target_sum = np.sqrt(2.0 * n)    # the normalisation used in the paper

    # --------------------------------------------------------------
    # Build a few simple candidates and keep the best as a start
    # --------------------------------------------------------------
    candidates = []

    # (i) power‑law candidates with exponents around the theoretically optimal 0.5
    for p in [0.45, 0.48, 0.50, 0.52, 0.55]:
        seq = initial_powerlaw_sequence(n, p, shift=1.0, target_sum=target_sum)
        candidates.append(seq)

    # (ii) the supplied SOTA sequence (if present)
    if 'height_sequence_1' in globals():
        candidates.append(np.array(height_sequence_1, dtype=np.float64))

    # (iii) a completely random normalised vector
    rand_seq = np.random.rand(n)
    rand_seq = normalize_sum(rand_seq, target_sum)
    candidates.append(rand_seq)

    # evaluate all starters and keep the best
    best_seq = candidates[0]
    best_score = evaluate_sequence(best_seq.tolist())
    for seq in candidates[1:]:
        sc = evaluate_sequence(seq.tolist())
        if sc < best_score:
            best_score = sc
            best_seq = seq.copy()

    print(f"Initial best score: {best_score:.6f}")

    # --------------------------------------------------------------
    # Main optimisation loop
    # --------------------------------------------------------------
    current_seq = best_seq.copy()
    current_score = best_score

    temperature = 0.5          # for the Metropolis acceptance rule
    cooling = 0.9995

    iteration = 0
    while time.time() < deadline:
        iteration += 1

        # ----- stochastic hill‑climbing step -----
        new_seq = hill_climb_step(current_seq, target_sum)
        new_score = evaluate_sequence(new_seq.tolist())

        # Metropolis acceptance
        if new_score < current_score or \
           np.random.rand() < np.exp(-(new_score - current_score) / (temperature + 1e-12)):
            current_seq = new_seq
            current_score = new_score
            if new_score < best_score:
                best_score = new_score
                best_seq = new_seq.copy()
                print(f"[{iteration}] New best (hill‑climb): {best_score:.6f}")

        # ----- occasional random perturbation to escape plateaus -----
        if iteration % 5000 == 0:
            perturbed = random_perturbation(current_seq, target_sum)
            pert_score = evaluate_sequence(perturbed.tolist())
            if pert_score < best_score:
                best_score = pert_score
                best_seq = perturbed.copy()
                print(f"[{iteration}] New best (perturb): {best_score:.6f}")
            if pert_score < current_score:
                current_seq = perturbed
                current_score = pert_score

        # ----- occasional LP‑based direction (more expensive) -----
        if iteration % 2000 == 0:
            lp_seq = lp_improved_sequence(current_seq, target_sum)
            lp_score = evaluate_sequence(lp_seq.tolist())
            if lp_score < best_score:
                best_score = lp_score
                best_seq = lp_seq.copy()
                print(f"[{iteration}] New best (LP step): {best_score:.6f}")
            if lp_score < current_score:
                current_seq = lp_seq
                current_score = lp_score

        # ----- temperature decay -----
        temperature *= cooling

    print(f"Finished after {iteration} iterations. Best score = {best_score:.6f}")
    return best_seq.tolist()