"""
Optimisation of the step‑function evaluation.

We start from several random initial vectors (all non‑negative,
normalised to unit sum).  For each length we iteratively improve the
vector by a two‑phase scheme:

1.  Linear‑programming direction:
    *  Normalise the current vector `f` to have sum = sqrt(2·n)
       (the normalisation used in the reference algorithm).
    *  Compute its maximal convolution value `M`.
    *  Solve the LP
           maximise   Σ b_j
           subject to conv(f, b) ≤ M , b ≥ 0
      (the same LP as in the state‑of‑the‑art code).  The solution `g`
      is a feasible direction that can increase the ℓ₁‑norm without
      raising the convolution bound.
    *  Rescale `g` to the same ℓ₁‑norm as `f` and mix the two vectors.
       Several mixing factors `t` are tried and the best improvement is kept.

2.  Random local perturbations:
    *  Pick two different indices `i, j`.
    *  Transfer a small fraction of the mass from `i` to `j`
       (the total ℓ₁‑norm stays unchanged).
    *  Accept the move if it improves the objective or with a probability
       that follows a simple annealing schedule.

Both phases are run for a fixed time budget; the best vector found over
all lengths and random restarts is returned.  The objective is computed
directly (the same formula used by `evaluate_sequence`) but without the
extra safety cuts – the search works with normalised vectors, so the
cuts cannot be triggered.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper functions – all are top‑level, no closures or lambdas
# ----------------------------------------------------------------------


def _objective(seq):
    """
    Compute the value returned by `evaluate_sequence` for a given sequence.
    The formula is 2·n·max(conv(seq,seq)) / (sum(seq)**2).
    """
    seq = np.asarray(seq, dtype=float)
    s = np.sum(seq)
    if s < 0.01:
        return np.inf
    # convolution via FFT (fast for the lengths we use)
    n = seq.size
    m = 1 << ((2 * n - 1).bit_length())   # next power of two
    fft = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fft * fft, n=m)[: 2 * n - 1]
    max_conv = float(np.max(conv))
    return float(2.0 * n * max_conv / (s * s))


def _normalise_to_sqrt2n(seq):
    """
    Scale a non‑negative vector so that its ℓ₁‑norm becomes sqrt(2·n).
    """
    n = seq.size
    total = np.sum(seq)
    if total == 0:
        return seq.copy()
    factor = np.sqrt(2.0 * n) / total
    return seq * factor


def _solve_lp(f, rhs, time_limit=4.0):
    """
    Solve
        maximise   Σ b_j
        subject to conv(f, b) ≤ rhs   (for each convolution index)
                   b ≥ 0
    Returns the optimal b (as a NumPy array) or None on failure.
    """
    n = f.size
    c = -np.ones(n)                     # maximise Σb ⇒ minimise -Σb
    # build the inequality matrix A_ub · b ≤ rhs
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        j_min = max(0, k - (n - 1))
        j_max = min(k, n - 1)
        # the coefficient of b_j is f_{k-j}
        for j in range(j_min, j_max + 1):
            i = k - j
            row[j] = f[i]
        rows.append(row)
    A_ub = np.vstack([rows, -np.eye(n)])      # also b ≥ 0
    b_ub = np.hstack([np.full(2 * n - 1, rhs), np.zeros(n)])

    try:
        # use the HiGHS interior‑point solver; time limit avoids hangs
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=(0, None),
            method="highs",
            options={"time_limit": time_limit},
        )
        if res.success:
            return res.x
    except Exception:
        pass
    return None


def _lp_direction(seq, mix_factor=0.05):
    """
    One LP‑driven improvement step.
    Returns a new sequence (mixed with the LP direction) or None if the LP fails.
    """
    n = seq.size
    # normalise to the convention used by the paper (sum = sqrt(2·n))
    f = _normalise_to_sqrt2n(seq)
    # maximal convolution value for the normalised vector
    rhs = float(np.max(np.convolve(f, f)))
    g_raw = _solve_lp(f, rhs)
    if g_raw is None:
        return None

    # re‑normalise g to the same ℓ₁‑norm as f
    g = _normalise_to_sqrt2n(g_raw)

    # try several mixing rates and keep the best improvement
    best = None
    best_val = _objective(seq)
    for t in (mix_factor, mix_factor * 2, mix_factor * 5, 0.2, 0.4):
        cand = (1.0 - t) * seq + t * g
        val = _objective(cand)
        if val < best_val:
            best_val = val
            best = cand
    return best


def _random_perturb(seq, step=0.15):
    """
    Perform a small random transfer of mass between two positions,
    keeping the total ℓ₁‑norm unchanged.
    """
    n = seq.size
    i, j = np.random.choice(n, size=2, replace=False)
    if seq[i] == 0:
        return seq.copy()       # nothing to move
    # fraction of the mass at i to transfer (could be negative → opposite direction)
    frac = (np.random.rand() - 0.5) * step
    delta = frac * seq[i]
    # keep both entries non‑negative
    if delta > seq[i]:
        delta = seq[i]
    if seq[j] - delta < 0:
        delta = seq[j]
    new_seq = seq.copy()
    new_seq[i] -= delta
    new_seq[j] += delta
    # renormalise to unit sum (does not change the objective)
    total = np.sum(new_seq)
    if total == 0:
        return seq.copy()
    return new_seq / total


# ----------------------------------------------------------------------
# Main entry point required by the competition
# ----------------------------------------------------------------------


def propose_candidate(seed=0, budget_s=1000, **_):
    """
    Search for a step‑function (list of non‑negative heights) that minimises
    the supplied `evaluate_sequence` function.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    budget_s : float
        Time budget in seconds.  The routine stops a few seconds before the
        deadline to avoid a hard termination.

    Returns
    -------
    List[float]
        The best sequence discovered within the time limit.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # safety margin

    # ------------------------------------------------------------------
    # 1) Choose a set of problem sizes.  Small sizes are cheap for the LP,
    #    larger sizes give a better final bound (the objective scales with n).
    # ------------------------------------------------------------------
    sizes = [300, 600, 900]          # all comfortably fit into the LP solver

    global_best_seq = None
    global_best_val = np.inf

    # ------------------------------------------------------------------
    # 2) Run an independent optimisation for each length.
    # ------------------------------------------------------------------
    for n in sizes:
        # allocate a fraction of the total budget to this size
        size_deadline = start_time + (budget_s - 5.0) * (sizes.index(n) + 1) / len(sizes)

        # two kinds of initialisations – uniform and a random Dirichlet vector
        for init_type in ("uniform", "random"):
            if time.time() >= size_deadline:
                break

            if init_type == "uniform":
                cur_seq = np.full(n, 1.0 / n)
            else:
                # Dirichlet with concentration 1 (flat random simplex point)
                cur_seq = np.random.rand(n)
                cur_seq /= np.sum(cur_seq)

            cur_val = _objective(cur_seq)
            best_seq = cur_seq.copy()
            best_val = cur_val

            # annealing schedule parameters
            t0 = 0.3
            mix_factor = 0.03

            while time.time() < size_deadline:
                # ---------------------------------------------------------
                # LP driven step (takes the majority of the progress)
                # ---------------------------------------------------------
                lp_candidate = _lp_direction(cur_seq, mix_factor=mix_factor)
                if lp_candidate is not None:
                    new_val = _objective(lp_candidate)
                    cur_seq, cur_val = lp_candidate, new_val
                else:
                    # fall back to a cheap random move if LP fails
                    cur_seq = _random_perturb(cur_seq, step=0.2)
                    cur_val = _objective(cur_seq)

                # ---------------------------------------------------------
                # Keep local best for this run
                # ---------------------------------------------------------
                if cur_val < best_val:
                    best_val = cur_val
                    best_seq = cur_seq.copy()
                    # print progress for the current size
                    print(
                        f"[{time.time() - start_time:6.2f}s] n={n} "
                        f"init={init_type}  best={best_val:.6f}"
                    )
                    # early stop if we beat the target
                    if best_val < 1.503:
                        break

                # ---------------------------------------------------------
                # Simple simulated‑annealing perturbation (occasionally)
                # ---------------------------------------------------------
                if np.random.rand() < 0.1:
                    cand = _random_perturb(cur_seq, step=0.1)
                    cand_val = _objective(cand)
                    # simple Metropolis acceptance
                    temperature = t0 * (size_deadline - time.time()) / (size_deadline - start_time)
                    if cand_val < cur_val or np.random.rand() < np.exp(-(cand_val - cur_val) / max(temperature, 1e-12)):
                        cur_seq, cur_val = cand, cand_val

                # -----------------------------------------------------------------
                # decay the mixing factor slowly – helps to converge
                # -----------------------------------------------------------------
                mix_factor = max(0.001, mix_factor * 0.999)

                # safety break if global budget is exhausted
                if time.time() >= deadline:
                    break

            # -----------------------------------------------------------------
            # Record the best sequence for this size
            # -----------------------------------------------------------------
            if best_val < global_best_val:
                global_best_val = best_val
                global_best_seq = best_seq.copy()
                print(f"*** New global best: {global_best_val:.6f} (length {n}) ***")
                if global_best_val < 1.503:
                    # sufficient improvement – stop early
                    break

        if time.time() >= deadline:
            break

    # ------------------------------------------------------------------
    # Fallback – if for some reason nothing was found (should never happen)
    # ------------------------------------------------------------------
    if global_best_seq is None:
        global_best_seq = np.full(100, 1.0 / 100)

    # Return a plain Python list as required by the competition harness
    return [float(x) for x in global_best_seq]