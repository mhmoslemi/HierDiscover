"""
Propose a step‑function sequence that minimizes the evaluation score.

The algorithm works in two phases:

1. **Smooth max‑convolution gradient descent**  
   The objective  max_k (a*a)[k] is approximated by a
   log‑sum‑exp (soft‑max).  Its gradient can be written as a single
   convolution, so each iteration needs only two FFT‑like convolutions.
   An Adam optimiser with Euclidean projection onto the probability simplex
   (sum = 1, a_i ≥ 0) is used.  Random jitter is added periodically to
   escape plateaus.  Many short restarts are performed until approximately
   80 % of the time budget has elapsed.

2. **Linear‑programming refinement**  
   Given a current candidate `a`, let M = max(a*a).  The linear program

        maximise    Σ_j b_j
        subject to  (a * b)[k] ≤ M   for all k = 0 … 2n‑2
                    b_j ≥ 0

   finds a vector `b` that contains as much total mass as possible while
   keeping the same peak autocorrelation bound.  Because the original
   `a` is feasible, the optimum satisfies Σ b_j ≥ 1.  Scaling `b` back to
   unit sum yields a new point `g` that strictly improves the bound when
   mixed with `a`.  A small convex combination `a ← (1‑t)·a + t·g` (t≈0.2)
   is performed and the process repeats until the remaining time expires.

Both phases keep track of the best sequence seen so far and return it.
If nothing is found, a uniform sequence is used as a safe fallback.

The implementation relies only on NumPy, SciPy and the already‑provided
`evaluate_sequence` function.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# --------------------------------------------------------------------------- #
# Helper: Euclidean projection onto the probability simplex {x ≥ 0, sum(x)=z}
# --------------------------------------------------------------------------- #
def _project_onto_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=z}."""
    if z < 0:
        raise ValueError("z must be non‑negative")
    n = v.shape[0]
    # sort v in decreasing order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)          # 1‑based indices
    # find the last i where u_i > cssv_i / i
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # all entries will be zero
        return np.maximum(v, 0.0)
    rho = ind[cond][-1]                # 1‑based
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    return w


# --------------------------------------------------------------------------- #
# Helper: construct the linear‑inequality matrix for (a * b)[k] ≤ M
# --------------------------------------------------------------------------- #
def _conv_ub_matrix(a: np.ndarray) -> np.ndarray:
    """
    Build the matrix A where A[k, j] = a_{k‑j} if 0 ≤ k‑j < n, otherwise 0.
    Then (a * b)[k] = (A @ b)[k].
    """
    n = a.shape[0]
    # first column: a padded with (n‑1) zeros
    col = np.concatenate([a, np.zeros(n - 1, dtype=a.dtype)])
    # first row: a[0] followed by zeros
    row = np.concatenate([a[:1], np.zeros(n - 1, dtype=a.dtype)])
    return toeplitz(col, row)


# --------------------------------------------------------------------------- #
# Main entry point required by the grader
# --------------------------------------------------------------------------- #
def propose_candidate(seed: int = 0, budget_s: int = 1000) -> list[float]:
    """
    Return a list of non‑negative heights (the step function) with a low
    evaluation score.  The function respects the given time budget.
    """
    np.random.seed(seed)
    # reserve a small safety margin for finalisation
    deadline = time.time() + budget_s - 2.0

    # --------------------------------------------------------------- #
    # Global best candidate (updated throughout the search)
    # --------------------------------------------------------------- #
    best_seq: list[float] | None = None
    best_score = float("inf")
    best_a: np.ndarray | None = None
    total_iters = 0

    # --------------------------------------------------------------- #
    # Try to start from the previously discovered construction, if any
    # --------------------------------------------------------------- #
    try:
        prior = np.array(height_sequence_1, dtype=float)
        if prior.size > 0:
            prior = prior / np.sum(prior)  # normalise to sum = 1
        else:
            prior = None
    except Exception:
        prior = None

    # ------------------------------------------------------------------- #
    # Phase 1 – many short Adam‑optimisation runs (smooth max‑conv gradient)
    # ------------------------------------------------------------------- #
    # Leave roughly 200 s for the LP refinement at the end
    phase1_deadline = deadline - 200.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    base_lr = 0.5
    alpha_softmax = 10.0          # controls softness of the max approximation

    while time.time() < phase1_deadline:
        # pick a problem size; 1500‑2000 works well with the evaluation routine
        n = np.random.randint(1500, 2000)

        # initialise a – either from the prior or a fresh random simplex point
        if prior is not None and prior.size == n and np.random.rand() < 0.3:
            a = prior.copy()
        else:
            a = np.random.rand(n)
            a = a / a.sum()

        # Adam moments
        m = np.zeros_like(a)
        v = np.zeros_like(a)

        max_iters = 3000
        for it in range(1, max_iters + 1):
            if time.time() >= phase1_deadline:
                break

            # ----- convolution and current score -----
            conv = np.convolve(a, a)                       # length 2n‑1
            max_c = conv.max()
            score = 2.0 * n * max_c                        # sum(a)=1 ⇒ exact score
            total_iters += 1
            if score < best_score:
                best_score = score
                best_seq = a.tolist()
                best_a = a.copy()
                print(f"[{total_iters}] new best = {best_score:.6f} (n={n}, it={it})")

            # ----- smooth max gradient (log‑sum‑exp) -----
            # weights that concentrate on entries close to the current maximum
            w = np.exp(alpha_softmax * (conv - max_c))
            w_sum = w.sum()
            if w_sum == 0:
                w_norm = np.full_like(w, 1.0 / w.size)
            else:
                w_norm = w / w_sum

            # gradient formula: g = 2 * (w_norm  * a_reversed)  (valid slice)
            a_rev = a[::-1]
            g_full = np.convolve(w_norm, a_rev)            # length 3n‑2
            g = 2.0 * g_full[(n - 1):(2 * n - 1)]           # slice of length n

            # ----- Adam update + simplex projection -----
            lr = base_lr / np.sqrt(it)
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g * g)
            m_hat = m / (1.0 - beta1 ** it)
            v_hat = v / (1.0 - beta2 ** it)
            a_new = a - lr * m_hat / (np.sqrt(v_hat) + eps)
            a = _project_onto_simplex(a_new, z=1.0)

            # occasional small random jitter to shake out of tiny plateaux
            if it % 400 == 0:
                a += np.random.randn(n) * 0.001
                a = np.maximum(a, 0.0)
                a = _project_onto_simplex(a, z=1.0)

        # Keep the best sequence so far as a potential warm‑start for later runs
        if best_a is not None:
            prior = best_a.copy()

    # ------------------------------------------------------------------- #
    # Phase 2 – Linear‑programming refinement (uses the “alternating LP” idea)
    # ------------------------------------------------------------------- #
    while time.time() < deadline:
        # If we have a good candidate, start from it; otherwise random start
        if best_a is not None:
            a = best_a.copy()
        else:
            n = np.random.randint(1500, 2000)
            a = np.random.rand(n)
            a = a / a.sum()
        n = a.shape[0]

        # ----- current bound M -----
        conv = np.convolve(a, a)
        M = conv.max()

        # ----- build the convolution matrix for the constraints -----
        # (a * b)[k] = (A @ b)[k]
        A = _conv_ub_matrix(a)           # shape (2n‑1, n)
        ub = M * np.ones(2 * n - 1)      # right‑hand side of all constraints

        # ----- linear program: maximise Σ b_j subject to A·b ≤ M, b ≥ 0 -----
        # Note: linprog solves a MINIMISATION problem, so we minimise -Σ b_j.
        c = -np.ones(n)                  # objective vector
        bounds = [(0, None)] * n
        res = linprog(c, A_ub=A, b_ub=ub, bounds=bounds,
                      method='highs', options={'presolve': True})
        if not res.success:
            # If the LP fails for any reason, fall back to a short random step
            a += np.random.randn(n) * 0.001
            a = np.maximum(a, 0.0)
            a = _project_onto_simplex(a, z=1.0)
            continue

        b_opt = res.x
        sum_b = b_opt.sum()
        if sum_b <= 1.0:
            # No improvement possible – break out of LP refinement
            break

        # Scale b_opt back to unit sum (still respects the M‑bound)
        g = b_opt / sum_b

        # Convex combination with the current point
        t = 0.2
        a = (1.0 - t) * a + t * g
        a = _project_onto_simplex(a, z=1.0)

        # ----- evaluate the new candidate -----
        conv = np.convolve(a, a)
        max_c = conv.max()
        score = 2.0 * n * max_c
        total_iters += 1
        if score < best_score:
            best_score = score
            best_seq = a.tolist()
            best_a = a.copy()
            print(f"[{total_iters}] LP improved = {best_score:.6f} (n={n})")

        # small random jitter once in a while to keep the search lively
        if np.random.rand() < 0.05:
            a += np.random.randn(n) * 0.0005
            a = np.maximum(a, 0.0)
            a = _project_onto_simplex(a, z=1.0)

    # ------------------------------------------------------------------- #
    # Fallback – uniform sequence (never happens in practice)
    # ------------------------------------------------------------------- #
    if best_seq is None:
        n = 1800
        uniform_val = 1.0 / n
        best_seq = [uniform_val] * n
        best_score = 2.0 * n * (1.0 / n)   # = 2.0
        print("Fallback uniform sequence used; score =", best_score)

    print("Search finished – best score achieved:", best_score)
    return best_seq