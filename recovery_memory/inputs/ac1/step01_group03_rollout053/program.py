"""
Hybrid LP + Adam optimizer for the step‑function minimisation problem.

The objective (with sum(a)=1) reduces to minimise  max(conv(a,a)).
We use two complementary ideas:

1. **Linear‑programming step** (originating from the paper’s LP update):
   Fix the current maximal auto‑convolution M = max(conv(a,a)).
   Solve the LP
        maximise   Σ b_j
        subject to  (a * b)_k ≤ M  for all k,
                    b_j ≥ 0 .
   The solution b tries to add as much mass as possible without
   increasing the maximal convolution.  After normalising b we
   convex‑combine it with a (mixing factor t).

2. **Adam‑based projected sub‑gradient descent**:
   Starting from the LP‑improved vector we run an Adam optimiser on the
   sub‑gradient of max(conv).  The sub‑gradient at a is
        g_i = 2·a_{k*‑i}   (averaged over all active indices k* where the
   maximum is attained).  After each Adam step we re‑scale to the
   probability simplex (non‑negative, sum = 1).

The outer loop performs many restarts (random Dirichlet starts or a
perturbed best solution).  All intermediate scores are computed
directly as 2·n·max(conv) (the same value returned by
`evaluate_sequence` for sum = 1), avoiding the overhead of the security
checks.  The routine stops a few seconds before the allotted budget
and returns the best sequence discovered.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: convolution of a vector with itself (full length)
# ----------------------------------------------------------------------
def _conv_self(a: np.ndarray) -> np.ndarray:
    """Return the full discrete convolution a * a using FFT."""
    n = a.shape[0]
    size = 2 * n - 1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)
    return conv


# ----------------------------------------------------------------------
# Helper: sub‑gradient of max(conv) (averaged over all active maxima)
# ----------------------------------------------------------------------
def _subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Sub‑gradient of max(conv) w.r.t. a (averaged over all tie indices)."""
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    idx = np.arange(n)
    grad = np.zeros_like(a)
    for k in active:
        partner = k - idx
        mask = (partner >= 0) & (partner < n)
        grad[mask] += a[partner[mask]]
    if active.size > 0:
        grad = 2.0 * grad / float(active.size)
    return grad


# ----------------------------------------------------------------------
# Helper: simple projection onto the probability simplex (scaling)
# ----------------------------------------------------------------------
def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Scale non‑negative vector to sum to one (zeroes stay zero)."""
    v = np.maximum(v, 0.0)
    s = v.sum()
    if s == 0.0:
        return np.full_like(v, 1.0 / v.shape[0])
    return v / s


# ----------------------------------------------------------------------
# Core optimisation for a single restart
# ----------------------------------------------------------------------
def _optimise_restart(
    n: int,
    t_mix: float,
    lp_iters: int,
    adam_iters: int,
    best_score: float,
    best_seq: np.ndarray,
    deadline: float,
) -> tuple[np.ndarray, float]:
    """Run LP + Adam on a freshly initialised vector."""
    # ------------------------------------------------------------------
    # Random Dirichlet start (exponential) – 30 % of the time we seed from
    # the current best to encourage refinement.
    # ------------------------------------------------------------------
    if np.random.rand() < 0.3 and best_seq is not None:
        a = best_seq.copy() + 0.01 * np.random.randn(n)
    else:
        a = np.random.exponential(scale=1.0, size=n)
    a = _project_simplex(a)

    # ------------------------------------------------------------------
    # 1. Linear‑programming phase
    # ------------------------------------------------------------------
    for _ in range(lp_iters):
        conv = _conv_self(a)
        M = conv.max()

        # Build matrix A (size (2n‑1) × n) with A[k, j] = a_{k‑j} when defined.
        rows = 2 * n - 1
        A = np.zeros((rows, n), dtype=np.float64)
        # column j contributes a to rows j … j+n‑1
        for j in range(n):
            A[j : j + n, j] = a

        # Solve maximise Σ b_j  <=> minimise –Σ b_j
        c = -np.ones(n, dtype=np.float64)          # objective
        b_ub = np.full(rows, M, dtype=np.float64)  # RHS for all rows
        bounds = [(0, None)] * n                    # b_j ≥ 0

        # HiGHS is fast; we give it a tiny time reserve.
        time_left = max(0.0, deadline - time.time() - 0.1)
        opts = {"disp": False, "time_limit": time_left}
        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method="highs", options=opts)

        if not res.success or res.x is None:
            # LP failed – exit early from this phase.
            break

        b = res.x
        sum_b = b.sum()
        if sum_b <= 0.0:
            break
        g = b / sum_b            # normalise to the simplex
        a = (1.0 - t_mix) * a + t_mix * g
        a = _project_simplex(a)

        # Update best score if we have an improvement.
        cur_score = 2.0 * n * np.max(_conv_self(a))
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"  LP update → new best {best_score:.6f}")

        if time.time() > deadline:
            break

    # ------------------------------------------------------------------
    # 2. Adam sub‑gradient phase (fine‑tuning)
    # ------------------------------------------------------------------
    m = np.zeros_like(a)
    v = np.zeros_like(a)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    lr0 = 0.5

    for it in range(1, adam_iters + 1):
        conv = _conv_self(a)
        grad = _subgradient(a, conv)

        # Adam update
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)
        step = lr0 * m_hat / (np.sqrt(v_hat) + eps)

        a = a - step
        a = _project_simplex(a)

        # Periodic evaluation
        if (it & 31) == 0:
            cur_score = 2.0 * n * np.max(_conv_self(a))
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.copy()
                print(f"  Adam iter {it:4d} → new best {best_score:.6f}")

        if time.time() > deadline:
            break

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point required by the evaluation harness
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Return a non‑negative step‑function (list of heights) that gives a low
    `evaluate_sequence` value.

    The method combines a linear‑programming update (as described in the
    problem statement) with an Adam optimiser on the sub‑gradient of
    max(conv).  Multiple restarts are performed until the time budget
    expires; the best sequence seen is returned.
    """
    np.random.seed(seed)
    # Small safety margin before the harness kills the process.
    deadline = time.time() + budget_s - 5.0

    # ------------------------------------------------------------------
    # Choose a problem size.  If a previous construction is present we
    # reuse its length but cap it to keep the LP manageable.
    # ------------------------------------------------------------------
    try:
        base_seq = [float(x) for x in height_sequence_1]  # type: ignore
        n = len(base_seq)
    except Exception:
        base_seq = None
        n = 2000

    # Limit n for the LP stage (memory / speed trade‑off).
    MAX_N_FOR_LP = 2500
    if n > MAX_N_FOR_LP:
        n = MAX_N_FOR_LP
        base_seq = None

    # Initialise the best solution with the provided construction if any.
    if base_seq is not None:
        best_seq = np.array(base_seq[:n], dtype=np.float64)
        best_seq = _project_simplex(best_seq)
        best_score = 2.0 * n * np.max(_conv_self(best_seq))
        print(f"Initial provided score: {best_score:.6f} (n={n})")
    else:
        best_seq = np.full(n, 1.0 / n, dtype=np.float64)
        best_score = 2.0 * n * np.max(_conv_self(best_seq))
        print(f"Initial uniform score: {best_score:.6f} (n={n})")

    # ------------------------------------------------------------------
    # Hyper‑parameters
    # ------------------------------------------------------------------
    t_mix = 0.3            # mixing factor for LP → a
    lp_iters = 6           # LP updates per restart
    adam_iters = 2000      # Adam steps per restart
    restart = 0

    while time.time() < deadline:
        restart += 1
        # Run a full optimisation round (LP + Adam) starting from a fresh
        # random point (occasionally seeded from the current best).
        best_seq, best_score = _optimise_restart(
            n=n,
            t_mix=t_mix,
            lp_iters=lp_iters,
            adam_iters=adam_iters,
            best_score=best_score,
            best_seq=best_seq,
            deadline=deadline,
        )
        print(f"[Restart {restart}] best score so far {best_score:.6f}")

    print(f"Search finished. Best score found: {best_score:.6f}")
    # Return a plain Python list – the harness expects a list, not an ndarray.
    return [float(x) for x in best_seq]