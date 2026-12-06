"""
Optimise a step‑function via alternating linear‑programming updates and
projected sub‑gradient descent.

*LP phase* – for the current sequence f compute M = max(conv(f,f)).
Solve the linear program

    maximise   Σ g_j
    subject to f * g ≤ M      (convolution is linear in g)
               g_j ≥ 0.

The optimal g has a larger total mass than f while respecting the same
convolution bound M.  Mixing f with the normalised g (f←(1‑t)f + t·g)
strictly reduces the objective
    2·n·max(conv(f,f))/sum(f)^2
if the step size t is small enough.  Repeating the LP + mixing step
produces a monotone descent.

After a few LP iterations a short projected sub‑gradient descent (the
baseline method) is applied to fine‑tune the solution.  Several problem
sizes and random restarts are tried within the allotted time budget; the
best sequence found is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _conv_max(a: np.ndarray) -> float:
    """Maximum entry of the autocorrelation of a."""
    return np.max(np.convolve(a, a))


def _objective(a) -> float:
    """Exact evaluation used by the competition (scale‑invariant)."""
    a = np.asarray(a, dtype=float)
    n = a.shape[0]
    conv = np.convolve(a, a)
    max_b = np.max(conv)
    sum_a = np.sum(a)
    if sum_a < 0.01:
        return np.inf
    return 2.0 * n * max_b / (sum_a ** 2)


def _simplex_projection(v):
    """Euclidean projection of a vector onto the probability simplex."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    rho = np.where(u - cssv / ind > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


def _build_constraint_matrix(f: np.ndarray) -> np.ndarray:
    """
    Return a matrix A such that (A @ g)[k] = (f * g)[k] for all
    k = 0 … 2·len(f)‑2.  The matrix has shape (2·n‑1, n).
    """
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    # Column j contributes f[i] to row i+j.
    for j in range(n):
        A[j:j + n, j] = f
    return A


def _lp_step(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve the linear programme
        maximise Σ g_j
        s.t.      f * g ≤ M
                  g ≥ 0
    returning the optimal g (or None on failure).
    """
    n = f.shape[0]
    A = _build_constraint_matrix(f)               # (2n‑1)×n
    b = np.full(2 * n - 1, M, dtype=float)
    c = -np.ones(n, dtype=float)                  # minimise –Σg  → maximise Σg
    res = linprog(c, A_ub=A, b_ub=b,
                  bounds=[(0, None)] * n,
                  method='highs')
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Alternating LP + mixing phase
# ----------------------------------------------------------------------
def _lp_improve(initial: np.ndarray,
                deadline: float,
                max_iters: int = 30,
                t0: float = 0.4) -> tuple[np.ndarray, float]:
    """
    Starting from *initial*, repeatedly solve the LP and blend the result
    into the current sequence.  Returns the best sequence seen and its
    score before the *deadline*.
    """
    f = np.asarray(initial, dtype=float)
    f = f / f.sum()                     # enforce sum = 1 (scale‑invariance)
    cur_score = _objective(f)
    best_f = f.copy()
    best_score = cur_score

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        M = _conv_max(f)
        g = _lp_step(f, M)
        if g is None:
            break
        sum_g = g.sum()
        if sum_g == 0.0:
            break

        # Normalise g to the simplex.
        g_norm = g / sum_g

        # Mixing factor decreasing with the iteration count.
        t = max(0.05, t0 / it)
        f_new = (1.0 - t) * f + t * g_norm
        f_new = f_new / f_new.sum()
        new_score = _objective(f_new)

        if new_score < best_score:
            best_score = new_score
            best_f = f_new.copy()

        # Accept only improvements – guarantees monotone descent.
        if new_score < cur_score:
            f = f_new
            cur_score = new_score

        # Early exit if we have already crossed the target.
        if best_score < 1.503:
            break

    return best_f, best_score


# ----------------------------------------------------------------------
# Projected sub‑gradient descent (baseline refinement)
# ----------------------------------------------------------------------
def _subgradient_descent(initial: np.ndarray,
                         deadline: float,
                         max_iters: int = 20000,
                         eta0: float = 0.3,
                         stagnation_patience: int = 200,
                         perturb_strength: float = 0.01) -> tuple[np.ndarray, float]:
    """
    Classic projected sub‑gradient method on the probability simplex.
    Used after the LP phase to polish the solution.
    """
    a = np.asarray(initial, dtype=float)
    a = a / a.sum()
    cur_score = _objective(a)

    best_seq = a.copy()
    best_score = cur_score
    no_improve = 0
    n = len(a)

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))                 # index of the active constraint

        # Sub‑gradient of the active quadratic term.
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        eta = eta0 / np.sqrt(it)
        a_next = a - eta * g
        a_next = _simplex_projection(a_next)

        score = _objective(a_next)

        if score < best_score:
            best_score = score
            best_seq = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        if score < cur_score:
            a = a_next
            cur_score = score

        if no_improve >= stagnation_patience:
            # Small random kick to get out of flat regions.
            delta = perturb_strength * (np.random.rand(n) - 0.5)
            a = a + delta
            a = _simplex_projection(a)
            cur_score = _objective(a)
            no_improve = 0

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function with a low evaluation score.

    The routine tries a handful of lengths, performs a short LP‑mixing
    phase followed by a projected sub‑gradient finetuning, and returns
    the best sequence discovered within the allotted time budget.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + float(budget_s) - 0.5   # small safety margin

    # Problem sizes – we balance exploration and runtime.
    lengths = [200, 500, 1000, 1500, 2000]

    overall_best_seq = None
    overall_best_score = float('inf')

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length {n} ===")
        # Number of independent restarts for a given length.
        restarts = 3 if n <= 1000 else 2
        for r in range(restarts):
            if time.time() >= deadline:
                break
            print(f"  Restart {r + 1}/{restarts}")

            # ---- Initialisation ------------------------------------------------
            if r == 0:
                a0 = np.random.rand(n)
            else:
                # Exponential seed: a_i ∝ q^i, q a little below 1.
                q = 0.98 + 0.02 * np.random.rand()
                a0 = q ** np.arange(n)
            a0 = a0 / a0.sum()

            # ---- LP‑mixing phase -----------------------------------------------
            seq_lp, score_lp = _lp_improve(a0, deadline,
                                           max_iters=30, t0=0.4)

            # ---- Sub‑gradient polishing -----------------------------------------
            seq_fine, score_fine = _subgradient_descent(seq_lp, deadline,
                                                        max_iters=20000,
                                                        eta0=0.4,
                                                        stagnation_patience=300,
                                                        perturb_strength=0.02)

            # Record the best sequence discovered so far.
            if score_fine < overall_best_score:
                overall_best_score = score_fine
                overall_best_seq = seq_fine.copy()
            if score_lp < overall_best_score:
                overall_best_score = score_lp
                overall_best_seq = seq_lp.copy()

            print(f"    best this run: {min(score_lp, score_fine):.6f}")

            # Early exit if we already beat the target.
            if overall_best_score < 1.503:
                print("    Target achieved – terminating early.")
                deadline = time.time()        # force loops to stop
                break

    # Fallback in the unlikely event that nothing succeeded.
    if overall_best_seq is None:
        overall_best_seq = np.full(200, 1.0 / 200)

    print(f"\nOverall best score: {overall_best_score:.6f} "
          f"(length {len(overall_best_seq)})")
    return overall_best_seq.tolist()