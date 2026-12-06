"""
Propose a step‑height sequence that minimizes the peak of its
self‑convolution (i.e. the value returned by `evaluate_sequence`).
The search consists of three stages:

1.  Initialise from the previous best or from a uniform simplex vector.
2.  Repeatedly solve a small linear programme that moves mass from
    indices that contribute most to the current maximal convolution
    entry (active‑set LP).  The new vector is mixed with the old one
    and projected onto the simplex.
3.  Polishing: a short simulated‑annealing pass followed by a tiny
    hill‑climber.  All updates keep the vector non‑negative and its
    ℓ¹‑norm equal to √(2 n).

The routine respects the supplied time budget (default 1000 s) and
stores the best sequence found in the global variable
`height_sequence_1` for use by later runs.
"""

import math
import random
import time
import numpy as np

# ----------------------------------------------------------------------
# Simple utilities
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project a vector onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    rho = np.nonzero(u - cssv / np.arange(1, n + 1) > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of a vector with itself (real FFT)."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def update_best(cand_raw, target_sum, best_seq, best_val, label):
    """Normalise a raw candidate onto the simplex and keep it if it improves."""
    cand = np.asarray(cand_raw, dtype=float)
    cand = simplex_projection(cand, target_sum)
    cur = linear_convolution(cand).max()
    if cur < best_val:
        print(f"[{label}] new best max={cur:.8f}")
        return cand, cur
    return best_seq, best_val


# ----------------------------------------------------------------------
# Simulated annealing (exact O(n) update) – same as in the reference code
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray,
                        target_sum: float,
                        deadline: float) -> np.ndarray:
    """Mass‑transfer SA that moves mass away from indices dominating the max entry."""
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)   # initial temperature
    T = T0
    decay = 0.9997
    base_eps = target_sum / n * 0.03

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.8f}")

        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # donor – weighted by contribution to the dominant shift
        start_i = max(0, k - (n - 1))
        end_i = min(n - 1, k)
        idx_range = np.arange(start_i, end_i + 1, dtype=int)
        contrib = seq[idx_range] * seq[k - idx_range]
        total = contrib.sum()
        if total > 0:
            probs = contrib / total
            i = int(np.random.choice(idx_range, p=probs))
        else:
            i = random.randrange(n)

        # receiver uniformly, different from i
        j = random.randrange(n - 1)
        if j >= i:
            j += 1

        if seq[i] <= 0.0:
            continue

        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0.0:
            continue

        # ----- exact O(n) convolution update -----
        new_conv = conv.copy()
        new_conv[i : i + n] -= 2.0 * delta * seq
        new_conv[j : j + n] += 2.0 * delta * seq
        ii = 2 * i
        if ii < new_conv.size:
            new_conv[ii] += delta * delta
        jj = 2 * j
        if jj < new_conv.size:
            new_conv[jj] += delta * delta
        ij = i + j
        if ij < new_conv.size:
            new_conv[ij] -= 2.0 * delta * delta
        new_conv[new_conv < 0] = 0.0

        new_max = new_conv.max()

        # Metropolis acceptance
        if new_max < cur_max or random.random() < math.exp(-(new_max - cur_max) / max(T, 1e-12)):
            seq[i] -= delta
            seq[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay
        if T < 1e-5:
            T = T0 * 0.1   # gentle reheating

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
    """Fine‑grained hill climbing that shifts a tiny amount of mass."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.8f}")

    return best_seq


# ----------------------------------------------------------------------
# Main search routine – LP‑driven mass relocation + polishing
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence that minimises the
    peak of its self‑convolution (the value returned by
    `evaluate_sequence`).  The routine respects the given time budget
    (default 1000 s) and writes the best sequence to the global variable
    `height_sequence_1`.
    """
    import math, random, time
    import numpy as np
    try:
        from scipy.optimize import linprog
    except Exception as e:
        linprog = None
        print("SciPy linprog not available – LP phase will be skipped.")

    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # safety margin

    # --------------------------------------------------------------
    # Choose problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2000, int(prev.size))
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)          # required ℓ¹‑norm

    # --------------------------------------------------------------
    # Initialise best sequence
    # --------------------------------------------------------------
    best_seq = np.full(n, target_sum / n)    # uniform start
    best_seq = simplex_projection(best_seq, target_sum)
    best_val = linear_convolution(best_seq).max()

    if "height_sequence_1" in globals():
        cand = np.asarray(globals()["height_sequence_1"], dtype=float)
        if cand.size != n:
            xs_old = np.linspace(0.0, 1.0, cand.size, endpoint=False)
            xs_new = np.linspace(0.0, 1.0, n, endpoint=False)
            cand = np.interp(xs_new, xs_old, cand)
        best_seq, best_val = update_best(cand, target_sum, best_seq, best_val, "prev")
        # also try a descending sort (often useful)
        best_seq, best_val = update_best(np.sort(cand)[::-1], target_sum,
                                         best_seq, best_val, "prev_desc")

    # --------------------------------------------------------------
    # Phase 1 – active‑set linear‑programming mass relocation
    # --------------------------------------------------------------
    if linprog is not None:
        t = 0.25                     # mixing ratio
        min_t = 0.02
        eps_factor = 0.005           # relative tolerance for active set
        while time.time() < deadline - 15.0:
            conv = linear_convolution(best_seq)
            M = conv.max()
            eps = max(1e-12, eps_factor * M)
            active = np.where(conv >= M - eps)[0]
            # always keep the extreme ends (they bound the squares)
            active = np.unique(np.concatenate((active, [0, 2 * n - 2])))
            m = active.size

            # Build constraint matrix A (shape m × n)
            A = np.zeros((m, n), dtype=np.float64)
            for row, k in enumerate(active):
                i_start = max(0, k - (n - 1))
                i_end = min(n - 1, k)
                i_vals = np.arange(i_start, i_end + 1, dtype=int)
                A[row, i_vals] = best_seq[k - i_vals]

            # Linear programme: maximise Σ b_i   ⇔   minimise -Σ b_i
            c = -np.ones(n, dtype=np.float64)
            # upper bound each variable by target_sum (guarantees boundedness)
            bounds = [(0.0, target_sum) for _ in range(n)]

            res = linprog(c,
                          A_ub=A,
                          b_ub=np.full(m, M, dtype=np.float64),
                          bounds=bounds,
                          method='highs')
            if not res.success:
                # Occasionally jitter the current vector to escape stagnation
                jitter = 0.001 * target_sum / n * np.random.randn(n)
                best_seq = simplex_projection(np.maximum(best_seq + jitter, 0.0),
                                              target_sum)
                continue

            b0 = res.x
            # Mix and re‑project onto the simplex
            cand = (1.0 - t) * best_seq + t * b0
            cand = simplex_projection(cand, target_sum)

            cand_max = linear_convolution(cand).max()
            if cand_max < best_val - 1e-12:
                best_val = cand_max
                best_seq = cand
                print(f"[LP] new best max={best_val:.8f}")

            # Schedule updates
            t = max(min_t, t * 0.998)
            eps_factor = max(0.001, eps_factor * 0.9995)

    # --------------------------------------------------------------
    # Phase 2 – simulated annealing refinement
    # --------------------------------------------------------------
    if time.time() < deadline - 5.0:
        sa_seq = simulated_annealing(best_seq, target_sum, deadline)
        sa_val = linear_convolution(sa_seq).max()
        if sa_val < best_val:
            best_val = sa_val
            best_seq = sa_seq
            print(f"[SA] final best max={best_val:.8f}")

    # --------------------------------------------------------------
    # Phase 3 – final tiny hill‑climber
    # --------------------------------------------------------------
    if time.time() < deadline - 1.0:
        hc_seq = hill_climb(best_seq, target_sum, deadline)
        hc_val = linear_convolution(hc_seq).max()
        if hc_val < best_val:
            best_val = hc_val
            best_seq = hc_seq
            print(f"[HC] final best max={best_val:.8f}")

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_val = linear_convolution(best_seq).max()
    print(f"Search finished – best max={final_val:.8f}, length={len(best_seq)}")

    # expose to subsequent runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()