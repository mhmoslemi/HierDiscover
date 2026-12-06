"""
Propose a step‐function sequence that minimises the provided evaluation
function.  The method alternates between:

1.  Solving a small linear program:
        min   t
        s.t.  (f * g)_k ≤ t   for all k         (convolution bound)
              Σ g_i   = S    (the ℓ1‑norm, S = sqrt(2·n))
              g_i    ≥ 0

    The optimal t is the smallest possible bound for the convolution of the
    current iterate f with any feasible g of the same mass.  The corresponding
    g is returned.

2.  Blending the current iterate with the LP solution:
        f_new = (1‑α)·f + α·g        with α ∈ {0.1,0.25,0.5,0.75,1.0}
    The α giving the lowest objective is kept.

If the LP does not improve the bound (t ≈ current max), a tiny random
mass‑transfer move is performed to escape stagnation.  The process repeats
until the time budget expires, after which a deterministic hill‑climbing
post‑process shaves the final score further.

The algorithm works entirely with NumPy, SciPy (sparse matrices and the
high‑performance “highs” LP solver) and never touches the filesystem.
"""

import time
import math
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x≥0, Σx = z}."""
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
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # Numerical safety – enforce exact sum
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _score_of(seq: np.ndarray, target_sum: float) -> float:
    """Fast replica of evaluate_sequence for a valid (non‑negative) sequence."""
    n = seq.size
    conv = np.convolve(seq, seq)
    max_b = conv.max()
    s = seq.sum()
    if s < 0.01:
        return float('inf')
    return float(2.0 * n * max_b / (s * s))


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 12345, budget_s: int = 1000) -> list[float]:
    """Search for a low‑score non‑negative step function within the time budget."""
    np.random.seed(seed)
    start = time.time()
    # keep a safety margin so we exit cleanly
    deadline = start + budget_s - 2.0

    # ------------------------------------------------------------------
    # 1) Initialise – use the provided construction if present
    if 'height_sequence_1' in globals():
        f = np.asarray(globals()['height_sequence_1'], dtype=float)
    else:
        # default size used by the previous run
        n = 2000
        f = np.random.rand(n)

    n = f.size
    target_sum = math.sqrt(2.0 * n)
    f = _project_to_simplex(f, target_sum)

    best_seq = f.copy()
    best_score = _score_of(best_seq, target_sum)
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # 2) Main LP‑driven optimisation loop
    alphas = np.array([0.1, 0.25, 0.5, 0.75, 1.0])
    stagnation = 0          # counts iterations without improvement
    it = 0
    max_stagnation = 3000   # when to trigger a random restart

    while time.time() < deadline:
        it += 1

        # ----- current convolution bound -------------------------------------------------
        conv_ff = np.convolve(f, f)
        M = float(conv_ff.max())

        # ----- build the sparse convolution matrix A (shape (2n‑1, n)) --------------------
        # column i of A contains f[i] on rows i … i+n‑1
        # we construct it via diags with constant diagonals.
        diag_data = np.tile(f[:, None], (1, n))               # shape (n, n), each row i = f[i]
        A = sp.diags(diag_data, offsets=np.arange(n), shape=(2 * n - 1, n), format='csc')

        # ----- augment with the scalar variable t (the bound) ---------------------------
        t_col = sp.csc_matrix(-np.ones((2 * n - 1, 1), dtype=float))
        A_aug = sp.hstack([A, t_col], format='csc')

        # ----- linear program: minimise t -------------------------------------------------
        c = np.zeros(n + 1, dtype=float)
        c[-1] = 1.0                     # objective: minimise t

        b_ub = np.zeros(2 * n - 1, dtype=float)   # A·g - t ≤ 0
        # Equality: sum(g) = target_sum
        A_eq = sp.csc_matrix(np.hstack([np.ones((1, n), dtype=float), np.zeros((1, 1), dtype=float)]))
        b_eq = np.array([target_sum], dtype=float)

        bounds = [(0.0, None)] * n + [(0.0, None)]   # g_i ≥ 0, t ≥ 0

        res = opt.linprog(c,
                          A_ub=A_aug, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True})

        if not res.success:
            # Linear programme failed – fall back to a tiny random perturbation
            print(f"[{it:06d}] LP failed (status {res.status}); applying random move.")
            i, j = np.random.choice(n, 2, replace=False)
            delta = f[i] * (np.random.rand() * 0.1)
            f[i] -= delta
            f[j] += delta
            f = _project_to_simplex(f, target_sum)
            stagnation += 1
            continue

        x = res.x
        g = np.maximum(x[:n], 0.0)          # feasibility guarantees non‑negativity
        t_opt = float(x[-1])

        # ----- if LP gives no improvement, inject a random mass transfer -----------------
        if t_opt >= M - 1e-12:
            # No progress – perform a small random move to escape
            i, j = np.random.choice(n, 2, replace=False)
            delta = f[i] * (np.random.rand() * 0.07)
            f[i] -= delta
            f[j] += delta
            f = _project_to_simplex(f, target_sum)
            stagnation += 1
            if it % 200 == 0:
                elapsed = time.time() - start
                print(f"[{it:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f} (no LP gain)")
            continue

        # ----- blend f with the LP solution g – try several mixing coefficients --------
        best_local_score = float('inf')
        best_local_f = None
        for alpha in alphas:
            f_candidate = (1.0 - alpha) * f + alpha * g
            # Projection to the simplex removes accumulated numerical drift
            f_candidate = _project_to_simplex(f_candidate, target_sum)
            cand_score = _score_of(f_candidate, target_sum)
            if cand_score < best_local_score:
                best_local_score = cand_score
                best_local_f = f_candidate

        f = best_local_f

        # ----- update global best --------------------------------------------------------
        if best_local_score + 1e-12 < best_score:
            best_score = best_local_score
            best_seq = f.copy()
            stagnation = 0
            print(f"[{it:06d}] NEW BEST score={best_score:.6f}")
        else:
            stagnation += 1

        # ----- occasional restart when we stagnate too long -----------------------------
        if stagnation >= max_stagnation:
            print(f"[{it:06d}] Stagnation {stagnation} – restarting from best.")
            noise = np.random.randn(n) * (target_sum * 0.02)
            f = best_seq + noise
            f = np.maximum(f, 0.0)
            f = _project_to_simplex(f, target_sum)
            stagnation = 0

        # ----- lightweight progress report ------------------------------------------------
        if it % 200 == 0:
            elapsed = time.time() - start
            print(f"[{it:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # 3) Final deterministic hill‑climbing refinement
    f = best_seq.copy()
    hill_iters = 4000
    for _ in range(hill_iters):
        i, j = np.random.choice(n, 2, replace=False)
        eps = f[i] * 0.01
        if eps <= 0:
            continue
        cand = f.copy()
        cand[i] -= eps
        cand[j] += eps
        cand_score = _score_of(cand, target_sum)
        if cand_score + 1e-12 < best_score:
            f = cand
            best_seq = cand.copy()
            best_score = cand_score

    total_time = time.time() - start
    print(f"[DONE] iterations={it}, total_time={total_time:.1f}s, best_score={best_score:.6f}")
    # Return a plain Python list as required by the external harness
    return best_seq.tolist()