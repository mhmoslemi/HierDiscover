"""
Propose a candidate step–function (list of non‑negative heights).

The algorithm performs a multi‑stage stochastic search:

1. Initialise a population of candidates:
   * the known construction ``height_sequence_1`` (if present);
   * a symmetric “U‑shaped” exponential ansatz;
   * random Dirichlet vectors.
   All vectors are normalised to sum = 1 (the evaluation metric is
   scale‑invariant).

2. For each candidate run a short local optimiser consisting of three
   possible moves (chosen randomly at each inner iteration):
   * **LP move** – solve a linear programme that maximises the total
     mass while keeping the convolution with the current vector bounded.
     The solution is mixed with the current vector; the mixing weight
     *t* is chosen by a cheap grid search, always improving the score.
   * **Gradient step** – compute the index `k_max` where the self‑convolution
     attains its maximum.  The gradient of ``max(conv)`` w.r.t. the vector is
     `g_i = 2 * a_{k_max-i}` for the admissible indices.
     Moving a small step opposite to this gradient flattens the peak.
   * **Random perturbation** – move a tiny amount of mass between two
     random positions; useful to escape plateaux.

   After each move the vector is projected onto the feasible set:
   non‑negative entries and sum = 1.

3. Keep the best sequence across all runs (according to a fast internal
   score `2 * n * max(conv) / sum(a)^2`).  The final list is returned.
   The function respects the time budget (default 1000 s) and prints
   intermediate progress.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def fast_score(a: np.ndarray) -> float:
    """Return the evaluation metric without the heavy Python checks."""
    total = a.sum()
    if total < 0.01:            # reproduces the guards in evaluate_sequence
        return np.inf
    conv = np.convolve(a, a)
    return 2.0 * len(a) * conv.max() / (total * total)


def build_conv_matrix(a: np.ndarray) -> sparse.csr_matrix:
    """
    Build the Toeplitz convolution matrix T such that T @ x = conv(a, x).
    For each diagonal d (0 ≤ d < n) the diagonal entries are constant a[d].
    The matrix has shape (2*n-1, n) and is returned as CSR.
    """
    n = a.shape[0]
    # each diagonal d is a constant vector of length n equal to a[d]
    diags = np.broadcast_to(a[:, None], (n, n))
    offsets = np.arange(n)                # row - col = d
    return sparse.diags(diags, offsets, shape=(2 * n - 1, n), format="csr")


def solve_convolution_lp(a: np.ndarray, M: float) -> np.ndarray | None:
    """
    Maximise sum(b) subject to conv(a, b) ≤ M and b ≥ 0.
    Returns the optimal b (may be different from a) or None on failure.
    """
    n = a.shape[0]
    # Convolution constraints
    A_conv = build_conv_matrix(a)                     # (2n-1) × n
    # Non‑negativity constraints: -I·b ≤ 0
    A_nonneg = -sparse.identity(n, format="csr")
    # Stack the two parts
    A_ub = sparse.vstack([A_conv, A_nonneg], format="csr")
    b_ub = np.concatenate([np.full(2 * n - 1, M), np.zeros(n)])
    c = -np.ones(n)                                   # maximise sum(b) ≡ minimise -sum(b)

    # Use the high‑performance HiGHS solver
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, method="highs")
    if res.success:
        return res.x
    return None


def gradient_step(a: np.ndarray, lr: float = 0.01) -> np.ndarray:
    """
    One gradient descent step that reduces the maximal convolution value.
    The step size `lr` is multiplied with the analytical gradient.
    """
    n = a.shape[0]
    conv = np.convolve(a, a)
    k_max = int(conv.argmax())

    # indices that actually participate in the max entry
    i_start = max(0, k_max - (n - 1))
    i_end = min(n - 1, k_max)

    idx = np.arange(i_start, i_end + 1)
    grad = np.zeros_like(a)
    grad[idx] = 2.0 * a[k_max - idx]          # d/d a_i of conv_kmax

    a_new = a - lr * grad
    a_new = np.maximum(a_new, 0.0)
    s = a_new.sum()
    if s == 0.0:
        return a
    return a_new / s


def random_u_shape(n: int, decay: float) -> np.ndarray:
    """
    Symmetric U‑shaped distribution: a_i ∝ exp(-decay*i) + exp(-decay*(n-1-i)).
    """
    i = np.arange(n)
    a = np.exp(-decay * i) + np.exp(-decay * (n - 1 - i))
    a = np.maximum(a, 0.0)
    s = a.sum()
    return a / s if s > 0 else np.full(n, 1.0 / n)


# ----------------------------------------------------------------------
# Main entry point required by the framework
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 0, budget_s: int = 1000, **kwargs):
    """
    Search for a step‑function that minimises `evaluate_sequence`.
    Returns the best list of heights found before the time budget expires.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 2.0   # safety margin

    # ------------------------------------------------------------------
    # Choose problem size – use the length of the known construction if it exists
    # ------------------------------------------------------------------
    try:
        n = len(height_sequence_1)
        base = np.array(height_sequence_1, dtype=float)
    except Exception:
        n = 800                               # fall‑back size
        base = np.full(n, 1.0 / n)

    # Normalise to sum = 1 (scale does not affect the score)
    if base.sum() > 0:
        base = base / base.sum()
    else:
        base = np.full_like(base, 1.0 / n)

    best_seq = base.copy()
    best_sc = fast_score(best_seq)

    iter_outer = 0
    while time.time() < deadline:
        iter_outer += 1

        # ------------------------------------------------------------------
        # pick a fresh start vector
        # ------------------------------------------------------------------
        r = np.random.rand()
        if r < 0.4:
            a = best_seq.copy()                     # continue from the current best
        elif r < 0.7:
            # symmetric exponential U‑shape with random decay
            decay = np.random.uniform(0.0005, 0.02)
            a = random_u_shape(n, decay)
        else:
            # pure random Dirichlet vector (uniform on the simplex)
            a = np.random.dirichlet(np.ones(n))

        # ------------------------------------------------------------------
        # inner optimisation loop (limited number of iterations)
        # ------------------------------------------------------------------
        for _ in range(40):               # a modest inner budget
            # decide which move to try
            move_type = np.random.rand()
            if move_type < 0.55:
                # ----- LP based move -----
                conv = np.convolve(a, a)
                M = conv.max()
                g = solve_convolution_lp(a, M)
                if g is not None and g.sum() > 0:
                    g = g / g.sum()                # keep normalisation
                    # line‑search for the best mixing weight t ∈ (0,1]
                    best_local = fast_score(a)
                    best_t = 0.0
                    # coarse grid, refined a little later if needed
                    for t in np.linspace(0.0, 1.0, 11)[1:]:
                        h = (1.0 - t) * a + t * g
                        h = np.maximum(h, 0.0)
                        if h.sum() == 0:
                            continue
                        h = h / h.sum()
                        sc = fast_score(h)
                        if sc < best_local:
                            best_local = sc
                            best_t = t
                    if best_t > 0.0:
                        a = (1.0 - best_t) * a + best_t * g
                        a = a / a.sum()
                        continue                    # go to next inner iteration

                # If LP failed or gave no improvement, fall back to a perturbation
                move_type = 0.9               # jump to a random tweak

            if move_type < 0.9:
                # ----- Gradient descent step -----
                a = gradient_step(a, lr=0.02)
            else:
                # ----- Small random perturbation (mass transfer) -----
                i, j = np.random.choice(n, 2, replace=False)
                eps = np.random.randn() * 0.005
                a[i] = max(0.0, a[i] + eps)
                a[j] = max(0.0, a[j] - eps)
                a = a / a.sum()

        # ------------------------------------------------------------------
        # evaluate the candidate produced by this outer round
        # ------------------------------------------------------------------
        sc = fast_score(a)
        if sc < best_sc:
            best_sc = sc
            best_seq = a.copy()
            print(
                f"[{time.time():.1f}] New best score {best_sc:.6f} "
                f"after outer iteration {iter_outer}"
            )
        # occasional status report
        if iter_outer % 10 == 0:
            print(f"Outer iteration {iter_outer}, best score so far {best_sc:.6f}")

    # Return a plain Python list – the caller will feed it to evaluate_sequence
    return best_seq.tolist()