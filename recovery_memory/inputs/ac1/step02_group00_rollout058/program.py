"""
Propose a step‑function sequence with a low evaluation score.

The algorithm consists of two phases:

1. **Iterative linear‑program improvement** (the method described in the
   statement).  Starting from a normalized non‑negative vector `f`,
   we repeatedly solve the LP

        max   Σ b_j
        s.t.  (f * b)_k ≤ M   for all k
              b_j ≥ 0

   where `M = max_k (f*f)_k`.  The solution `b` is scaled to the
   required ℓ₁‑norm `√(2n)` and mixed with `f` (step size `t`).
   Each iteration never increases the maximal self‑convolution and
   normally reduces it.

2. **Fast simulated‑annealing refinement**.  After the LP phase we
   perform a simple SA on the simplex (mass is transferred between two
   coordinates while keeping the ℓ₁‑norm fixed).  Acceptance follows the
   Metropolis rule with an exponential cooling schedule.  The evaluation
   used during the optimisation is the maximal convolution value
   (equal to the scorer’s value when the sequence is ℓ₁‑normalised).

Both phases run under the 1000 s budget; the best sequence found is
returned as a plain Python list.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def _precompute_conv_indices(n: int):
    """Return row, column and offset arrays that describe the convolution
    matrix A where (A @ b)[k] = (f * b)[k] for a given f of length n.
    Offsets contain the index i such that the coefficient is f[i] for the
    entry (row k, column j) with j = k - i.
    """
    rows = []
    cols = []
    offs = []
    for k in range(2 * n - 1):
        lo = max(0, k - (n - 1))
        hi = min(k, n - 1)
        for i in range(lo, hi + 1):
            rows.append(k)
            cols.append(k - i)          # column index = b_j where j = k-i
            offs.append(i)              # coefficient comes from f[i]
    return (
        np.asarray(rows, dtype=np.int32),
        np.asarray(cols, dtype=np.int32),
        np.asarray(offs, dtype=np.int32),
    )


def _max_convolution_fft(a: np.ndarray) -> float:
    """Return max_k (a * a)[k] using an FFT (O(n log n)).  The result is
    clipped at zero to avoid tiny negative values caused by rounding.
    """
    n = a.shape[0]
    m = 2 * n - 1
    # length for FFT – next power of two for speed
    size = 1 << ((m - 1).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[:m]
    # tiny negative values can appear; they must be ignored
    conv = np.maximum(conv, 0.0)
    return float(conv.max())


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑function sequence that minimises
    ``evaluate_sequence``.  The routine first applies a few LP‑based
    updates (the classic “maximize sum under convolution bound” step)
    and then refines the result with a fast simulated‑annealing loop.
    The best sequence found before the time budget expires is returned.
    """
    rng = np.random.default_rng(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.2  # safety margin

    # ------------------------------------------------------------------
    # Problem size and initialisation
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init.size
        target_sum = math.sqrt(2.0 * n)
        total = init.sum()
        if total > 0:
            f = init * (target_sum / total)
        else:
            # fall back to a uniform start
            f = np.full(n, target_sum / n, dtype=float)
    else:
        n = 800                     # a modest size that keeps LP cheap
        target_sum = math.sqrt(2.0 * n)
        # start from a random Dirichlet distribution (Gamma(1) variables)
        x = rng.gamma(shape=1.0, size=n)
        f = x / x.sum() * target_sum

    # pre‑compute the convolution‑matrix sparsity pattern for the LP step
    rows, cols, offsets = _precompute_conv_indices(n)

    # ------------------------------------------------------------------
    # Helper closures (kept minimal – no closures are required by the rules)
    # ------------------------------------------------------------------
    def max_conv(v):
        return _max_convolution_fft(v)

    # ------------------------------------------------------------------
    # Phase 1 – LP based improvement
    # ------------------------------------------------------------------
    best_seq = f.copy()
    best_M = max_conv(f)
    print(f"[init] n={n}  score={best_M:.6f}")

    t_mix = 0.2               # mixing coefficient (1‑t)·f + t·g
    max_lp_iters = 80        # enough for a noticeable improvement
    lp_iter = 0

    while time.time() < deadline and lp_iter < max_lp_iters:
        lp_iter += 1
        M = max_conv(f)

        # Build the matrix A where each row k encodes (f * b)_k ≤ M
        data = f[offsets]                      # coefficient for each stored entry
        A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))

        # Linprog formulation: maximise Σ b_j  ⇔ minimise -Σ b_j
        c = -np.ones(n, dtype=float)
        b_ub = np.full(2 * n - 1, M, dtype=float)
        bounds = [(0.0, None)] * n

        # Solve – HiGHS is fast for this size
        res = linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            # LP failed – abort the LP phase
            print(f"[LP {lp_iter}] linprog failure: {res.message}")
            break

        b = res.x
        sum_b = b.sum()
        if sum_b <= 1e-12:
            print(f"[LP {lp_iter}] trivial solution (sum≈0)")
            break

        # Scale to the required ℓ₁‑norm
        g = b * (target_sum / sum_b)

        # Decide whether to take g directly or a convex combination
        M_g = max_conv(g)
        if M_g < M:
            f_candidate = g
            M_candidate = M_g
        else:
            f_candidate = (1.0 - t_mix) * f + t_mix * g
            M_candidate = max_conv(f_candidate)

        # Accept if we have made progress
        if M_candidate < best_M - 1e-9:
            best_M = M_candidate
            best_seq = f_candidate.copy()
            print(f"[LP {lp_iter}] new best M = {best_M:.6f}")

        # Update the current vector – keep improvement, otherwise shrink step
        if M_candidate <= M:
            f = f_candidate
        else:
            t_mix *= 0.5
            if t_mix < 1e-6:
                break   # step size too tiny – stop LP phase

    # ------------------------------------------------------------------
    # Phase 2 – Simulated annealing fine‑tuning
    # ------------------------------------------------------------------
    if time.time() < deadline:
        # start SA from the best sequence obtained so far
        cur = best_seq.copy()
        cur_M = best_M
        T = 0.1                     # initial temperature
        Tmin = 1e-6
        decay = 0.9995
        sa_iter = 0

        while time.time() < deadline:
            sa_iter += 1

            # pick a source index with positive mass
            src = rng.integers(0, n)
            if cur[src] <= 0.0:
                continue
            dst = rng.integers(0, n)
            while dst == src:
                dst = rng.integers(0, n)

            # move a random fraction of the source mass
            eps = rng.uniform(0.0, min(cur[src], 0.5 * cur[src]))
            if eps == 0.0:
                continue

            cur[src] -= eps
            cur[dst] += eps

            new_M = max_conv(cur)
            delta = new_M - cur_M

            if delta < 0.0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
                # accept
                cur_M = new_M
                if new_M < best_M:
                    best_M = new_M
                    best_seq = cur.copy()
                    print(f"[SA {sa_iter}] improved M = {best_M:.6f}")
            else:
                # reject – revert the move
                cur[src] += eps
                cur[dst] -= eps

            # exponential cooling
            T = max(Tmin, T * decay)

            # occasional large jitter to shake the system if stalled
            if sa_iter % 20000 == 0 and (sa_iter - np.argmax(best_seq) > 10000):
                jitter = rng.normal(scale=cur.mean() * 0.1, size=n)
                cur = np.maximum(0.0, cur + jitter)
                cur = cur * (target_sum / cur.sum())
                cur_M = max_conv(cur)

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------
    print(f"Finished – best score (max conv) = {best_M:.6f}")
    # The returned list will be scored by the external ``evaluate_sequence``.
    return best_seq.tolist()