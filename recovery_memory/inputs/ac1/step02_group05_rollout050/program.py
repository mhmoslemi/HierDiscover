"""
Alternating LP‑refinement for the ℓ∞‑convolution bound.

The algorithm starts from the best known sequence (if supplied via the
global variable ``height_sequence_1``) and repeatedly solves a linear
program

    max   Σ g_i          (i.e. minimise –Σ g_i)
    s.t.  (f * g)_k ≤ M   for all k,
          g_i ≥ 0,

where ``f`` is the current step‑function, ``M = max(f*f)`` and ``*``
denotes discrete convolution.  The LP moves mass towards indices that
contribute little to the current worst convolution entry.  The resulting
vector is rescaled to the required ℓ₁‑norm and mixed into ``f`` with a
small convex‑combination weight.  Each successful mix strictly lowers the
objective (the maximal convolution value).  When the LP stops giving
improvements we fall back to a simple random mass‑transfer hill‑climb.

The whole procedure runs for at most ``budget_s`` seconds and returns
the best sequence found.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of v onto {x ≥ 0, Σx = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    # enforce exact sum (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> float:
    """Return max_k (a ⊛ a)_k."""
    b = np.convolve(a, a)
    return float(b.max())


# ----------------------------------------------------------------------
def _convolution_matrix(f: np.ndarray):
    """
    Build the matrix A (size (2n‑1) × n) such that A @ g = f * g,
    where * is discrete convolution with zero padding.
    Uses a dense construction via NumPy broadcasting and returns a CSR
    matrix suitable for ``scipy.optimize.linprog`` (method='highs').
    """
    n = f.shape[0]
    # row indices: i + j for all i,j ∈ [0,n)
    rows = (np.arange(n, dtype=np.int32)[:, None] + np.arange(n, dtype=np.int32)[None, :]).ravel()
    # column indices: repeat 0..n‑1 for each i
    cols = np.tile(np.arange(n, dtype=np.int32), n)
    # data: f_i repeated n times (once per column)
    data = np.repeat(f, n)
    shape = (2 * n - 1, n)
    # import locally to avoid a hard dependency when SciPy is absent
    import scipy.sparse as sp
    return sp.csr_matrix((data, (rows, cols)), shape=shape)


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises
    ``evaluate_sequence`` within the given time budget.

    The routine uses an alternating linear‑program refinement (when
    SciPy is available) and finishes with a lightweight hill‑climbing
    phase.  It returns the best sequence as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a tiny safety margin so we can finish cleanly
    deadline = start_time + budget_s - 2.0

    # ------------------------------------------------------------------
    # 1) initialise the working sequence -------------------------------------------------
    if "height_sequence_1" in globals():
        f = np.asarray(height_sequence_1, dtype=float)
    else:
        # fall back to a random start if no previous construction is given
        n = 2000
        f = np.random.rand(n)

    n = f.shape[0]
    target_sum = math.sqrt(2.0 * n)
    f = _project_to_simplex(f, target_sum)

    best_seq = f.copy()
    best_score = _max_convolution(best_seq)
    print(f"[INIT] n={n}, initial max={best_score:.6f}")

    # ------------------------------------------------------------------
    # 2) check for SciPy – the LP based method is optional
    try:
        from scipy.optimize import linprog
        from scipy.linalg import toeplitz  # just to confirm SciPy is functional
        import scipy.sparse as sp
        SCIPY_OK = True
    except Exception as exc:
        SCIPY_OK = False
        print("[INFO] SciPy not available – will use simple stochastic hill‑climb.")

    # ------------------------------------------------------------------
    # 3) main optimisation loop ---------------------------------------------------------
    iteration = 0
    no_improve = 0
    # mixing weight for the convex combination (starts moderately large)
    mix_weight = 0.20

    while time.time() < deadline:
        iteration += 1
        cur_M = _max_convolution(f)

        # best‑record handling
        if cur_M < best_score - 1e-12:
            best_score = cur_M
            best_seq = f.copy()
            no_improve = 0
            print(f"[{iteration:06d}] NEW BEST  max={best_score:.6f}")
        else:
            no_improve += 1

        # ------------------------------------------------------------------
        # 3a) LP refinement (if SciPy is present)
        if SCIPY_OK:
            # Build the convolution matrix A  (A @ g = f * g)
            A = _convolution_matrix(f)                # (2n‑1) × n sparse matrix
            b_ub = np.full(2 * n - 1, cur_M, dtype=float)

            # Maximise Σ g_i  → minimise −Σ g_i
            c_obj = -np.ones(n, dtype=float)

            # Solve the LP; use HiGHS for speed and robustness
            res = linprog(
                c=c_obj,
                A_ub=A,
                b_ub=b_ub,
                bounds=(0, None),
                method='highs',
                options={'presolve': True, 'time_limit': max(deadline - time.time(), 0.0)}
            )

            if not res.success:
                # If the solver fails we simply skip this iteration.
                print(f"[{iteration}] LP failed: {res.message}")
                continue

            g0 = np.maximum(res.x, 0.0)               # eliminate tiny negatives
            sum_g0 = g0.sum()
            if sum_g0 < 1e-12:                         # degenerate case – nothing to move
                continue

            # Scale to the required ℓ₁‑norm
            g = g0 * (target_sum / sum_g0)

            # ------------------------------------------------------------------
            # 3b) convex combination with line search on the mixing weight
            t = mix_weight
            improved = False
            while t > 1e-6:
                f_candidate = (1.0 - t) * f + t * g
                M_candidate = _max_convolution(f_candidate)
                if M_candidate < cur_M - 1e-12:       # strict improvement
                    f = f_candidate
                    improved = True
                    break
                t *= 0.5

            # adapt the mixing weight for the next LP round
            if improved:
                mix_weight = min(mix_weight * 1.05, 0.5)   # a bit more aggressive
            else:
                mix_weight = max(mix_weight * 0.90, 1e-4)  # become more cautious

        else:
            # ------------------------------------------------------------------
            # 3c) Very simple random mass‑transfer moves (fallback)
            i, j = np.random.choice(n, 2, replace=False)
            delta = f[i] * np.random.rand() * 0.01
            f[i] -= delta
            f[j] += delta

        # ------------------------------------------------------------------
        # 4) stagnation handling – occasional random perturbation
        if no_improve >= 8000:
            # add a small Gaussian noise and re‑project onto the simplex
            noise = np.random.randn(n) * (target_sum * 0.005)
            f = best_seq + noise
            f = np.maximum(f, 0.0)
            f = _project_to_simplex(f, target_sum)
            no_improve = 0
            print(f"[{iteration:06d}] RESTART (stagnation)")

        # occasional progress report
        if iteration % 200 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s, cur max={cur_M:.6f}, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # 5) Final deterministic hill‑climbing refinement
    a = best_seq.copy()
    for _ in range(2000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.02                           # move 2 % of source mass
        if eps <= 0.0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps
        cand_M = _max_convolution(a_candidate)
        if cand_M < best_score - 1e-12:
            a = a_candidate
            best_seq = a_candidate.copy()
            best_score = cand_M

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best max={best_score:.6f}")

    # return a plain Python list
    return best_seq.tolist()