"""
propose_candidate
-----------------
A simple stochastic search that combines random Dirichlet starts, a few
projected‑gradient steps on the “max‑convolution” objective and, when
useful, the LP‑based improvement from the original reference implementation.

The objective that we try to minimise is

    score = 2 * n * max(conv(a, a)) / (sum(a) ** 2)

where ``conv`` is the aperiodic convolution (numpy.convolve).  The score is
scale‑invariant, therefore we work on probability vectors (sum == 1) and
project back onto the simplex after each update.

Gradient of a single maximal convolution entry  (index k) :

    d/da_i  Σ_j a_j a_{k‑j} = 2 * a_{k‑i}      (i ≠ k‑i)
    d/da_i  a_i * a_i           = a_i       (i = k‑i)

We move a small step opposite to that gradient, clip negatives and project
onto the simplex.  A few hundred cheap iterations already reduce the score
below the uniform‑sequence value 2 for modest dimensions (n≈200–1000).

The routine runs as many independent restarts as time permits (default
budget 1000 s) and keeps the best sequence found.  If the LP step succeeds
it is used as an extra refinement.

The returned list is directly usable with ``evaluate_sequence``.
"""

import time
import numpy as np
from scipy import optimize

# ----------------------------------------------------------------------
# Helper: projection onto the probability simplex (sum == 1, all >= 0)
def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x>=0, sum(x)=1}."""
    if v.ndim != 1:
        raise ValueError("simplex projection works on 1‑D arrays")
    n = v.shape[0]
    # sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    # find the rho index
    rho = np.where(u + (1.0 - cssv) / np.arange(1, n + 1) > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = (cssv[rho] - 1.0) / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Gradient descent on the maximal convolution entry
def _gradient_descent_step(seq: np.ndarray,
                           steps: int = 300,
                           lr: float = 0.05) -> np.ndarray:
    """
    Perform a short projected gradient descent to reduce
    max_k conv(seq, seq)_k.
    """
    n = seq.shape[0]
    a = seq.astype(float)

    for _ in range(steps):
        # convolution and index of the current maximum
        b = np.convolve(a, a)
        k_max = int(np.argmax(b))

        # gradient of the maximal term (see docstring)
        idx = np.arange(n)
        j = k_max - idx
        valid = (j >= 0) & (j < n)
        grad = np.zeros_like(a)
        # off‑diagonal contributions (appear twice)
        grad[valid] = 2.0 * a[j[valid]]
        # diagonal (i == j) appears only once
        diag = valid & (2 * idx == k_max)
        grad[diag] = a[diag]

        # gradient step
        a -= lr * grad

        # keep non‑negative, project back onto the simplex
        a = np.maximum(a, 0.0)
        s = a.sum()
        if s <= 0.0:
            # re‑initialise if we lost all mass
            a = np.random.rand(n)
            s = a.sum()
        a = a / s

    return a


# ----------------------------------------------------------------------
# Optional LP improvement (same code as the reference but in a function)
def _solve_convolution_lp(f_seq: np.ndarray, rhs: float):
    """Linear program: maximise Σ b_j  s.t. conv(f, b) ≤ rhs,  b ≥ 0."""
    n = f_seq.shape[0]
    c = -np.ones(n)                 # maximise sum(b)  ⇔ minimise –sum(b)
    # build A_ub for every convolution index
    rows = []
    ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        for i in range(n):
            j = k - i
            if 0 <= j < n:
                row[j] = f_seq[i]
        rows.append(row)
        ub.append(rhs)
    # non‑negativity constraints  -b ≤ 0
    A_ub = np.vstack([rows, -np.eye(n)])
    b_ub = np.hstack([ub, np.zeros(n)])

    res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          method="highs", options={"time_limit": 5.0})
    if res.success:
        return res.x
    return None


def _lp_refine(seq: np.ndarray) -> np.ndarray:
    """
    One LP‑based refinement step (the “good direction” from the paper).
    Returns a new sequence or the original one if the LP did not succeed.
    """
    n = seq.shape[0]
    sum_seq = np.sum(seq)
    if sum_seq == 0.0:
        return seq
    # normalise to the “standard” ℓ1‑norm used in the paper
    norm_seq = seq * np.sqrt(2.0 * n) / sum_seq
    rhs = np.max(np.convolve(norm_seq, norm_seq))
    g = _solve_convolution_lp(norm_seq, rhs)
    if g is None:
        return seq
    # rescale g to the same ℓ1‑norm as seq
    sum_g = np.sum(g)
    if sum_g == 0.0:
        return seq
    norm_g = g * np.sqrt(2.0 * n) / sum_g
    # convex combination with a small mixing factor
    t = 0.01
    new_seq = (1.0 - t) * seq + t * norm_g
    # project back onto the simplex (the scaling in the paper keeps the sum)
    new_seq = _project_simplex(new_seq)
    return new_seq


# ----------------------------------------------------------------------
def propose_candidate(budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Search for a step‑function height sequence with a low evaluation score.
    The function runs for ``budget_s`` seconds and returns the best sequence
    found.  It uses a mixture of random restarts, gradient descent and the
    LP refinement from the reference implementation.
    """
    deadline = time.time() + budget_s - 1.0   # leave a tiny head‑room

    # keep the current best
    best_seq = None
    best_score = float("inf")

    # optionally start from the previously known construction
    if "height_sequence_1" in globals():
        try:
            init = np.array(height_sequence_1, dtype=float)
            init = _project_simplex(init)          # ensure proper normalisation
            best_seq = init.tolist()
            best_score = evaluate_sequence(best_seq)
            print(f"Started from existing solution – score {best_score:.6f}")
        except Exception:
            best_seq = None
            best_score = float("inf")

    # ------------------------------------------------------------------
    # main stochastic loop
    while time.time() < deadline:
        # --- pick a random problem size (moderate to keep convolutions cheap) ---
        n = np.random.randint(200, 1200)          # 200 … 1199
        # random Dirichlet / Gamma start (concentration controls sparsity)
        concentration = np.random.uniform(0.05, 5.0)
        seq = np.random.gamma(concentration, 1.0, size=n)
        seq = _project_simplex(seq)

        # --- a few gradient‑descent refinements ---
        steps = np.random.randint(150, 400)
        lr = np.random.uniform(0.02, 0.12)
        seq = _gradient_descent_step(seq, steps=steps, lr=lr)

        # --- occasional LP refinement (cheap, just one call) ---
        if np.random.rand() < 0.3:
            seq = _lp_refine(seq)

        # --- evaluate ---
        try:
            score = evaluate_sequence(seq.tolist())
        except Exception:
            continue

        if score < best_score:
            best_score = score
            best_seq = seq.tolist()
            print(f"[{time.time():.2f}] New best: {best_score:.6f} (n={n})")
            # if we have already beaten the target we can stop early
            if best_score < 1.503:
                break

    # Fallback – should never happen, but keep the runner happy.
    if best_seq is None:
        best_seq = [1.0, 1.0]

    return best_seq