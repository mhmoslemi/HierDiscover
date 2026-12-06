"""
Propose a step‑function (non‑negative list) with a low score for

    score = 2·n·max(conv(a,a)) / (sum(a)^2)

The algorithm combines two ideas:

1. **Alternating linear program** –  given a current sequence *f*,
   we compute its worst autocorrelation M = ‖f*f‖∞ and solve the LP

        max    Σ g_i
        s.t.   (f * g)_k ≤ M   for all k
               g_i ≥ 0

   The LP is a standard “increase the ℓ1‑norm while keeping the
   convolution bounded”.  After solving we renormalise *g* to have
   unit sum and take a convex combination

        f ← (1‑t)·f + t·g    (t a small mixing factor)

   This step never increases the score and typically reduces it.
   We repeat it for a few dozen iterations.

2. **Optional projected sub‑gradient polish** – after the LP stage we
   run a cheap projected sub‑gradient descent (the method that achieved
   1.542257 before) for a short time to escape possible tiny local
   plateaus.

The whole search stays inside the supplied time budget (default 1000 s)
and returns the best sequence found.
"""

import time
import math
import numpy as np
import scipy.linalg
import scipy.optimize

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v: np.ndarray) -> np.ndarray:
    """Project a real vector onto the probability simplex."""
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


# ----------------------------------------------------------------------
# Build the dense Toeplitz matrix that encodes the convolution constraints
# ----------------------------------------------------------------------
def _build_toeplitz(f: np.ndarray) -> np.ndarray:
    """
    Return the matrix A (shape (2n‑1, n)) such that
        (A @ g)[k] = (f * g)[k]
    for a full convolution of two length‑n vectors.
    """
    n = f.shape[0]
    col = np.concatenate([f, np.zeros(n - 1, dtype=np.float64)])
    row = np.concatenate([f[:1], np.zeros(n - 1, dtype=np.float64)])
    return scipy.linalg.toeplitz(col, row)


# ----------------------------------------------------------------------
# Solve the LP  max Σ g_i  s.t.  (f * g) ≤ M,  g ≥ 0
# ----------------------------------------------------------------------
def _lp_max_sum(f: np.ndarray, M: float) -> np.ndarray:
    """
    For a fixed non‑negative vector f (∑ f = 1) and a bound M,
    solve the linear program that maximises the ℓ1‑norm of g
    while keeping every entry of the convolution f*g below M.
    Returns the optimal g (not normalised).
    """
    n = f.shape[0]
    A = _build_toeplitz(f)                     # (2n‑1) × n
    b_ub = np.full(A.shape[0], M, dtype=np.float64)

    # linprog minimises; to maximise Σg we minimise the negative sum.
    c = -np.ones(n, dtype=np.float64)

    bounds = [(0.0, None)] * n
    # the HiGHS interior‑point method is fast for medium‑size LPs
    res = scipy.optimize.linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": 5.0},
    )
    if not res.success:
        # fall back to a uniform vector – never raises infeasibility
        return np.full(n, 1.0 / n, dtype=np.float64)
    return res.x


# ----------------------------------------------------------------------
# Core optimisation for a chosen length n
# ----------------------------------------------------------------------
def _optimize_length(
    n: int,
    init_f: np.ndarray,
    deadline: float,
    max_iters: int = 120,
    init_step: float = 0.25,
) -> tuple[np.ndarray, float]:
    """
    Run the alternating LP scheme for a fixed length ``n`` starting
    from ``init_f`` (already normalised to sum‑1).  Returns the best
    sequence seen and its score.
    """
    f = np.maximum(init_f, 0.0)
    s = f.sum()
    if s == 0:
        f = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        f /= s

    best_f = f.copy()
    best_score = evaluate_sequence(f.tolist())

    t = init_step                     # mixing factor
    no_improve = 0
    it = 0

    while time.time() < deadline and it < max_iters:
        # ----- 1) current worst convolution value -----
        conv = np.convolve(f, f)
        M = conv.max()

        # ----- 2) linear programme to enlarge the ℓ1‑norm -----
        g = _lp_max_sum(f, M)

        # ----- 3) normalise g (sum = 1) -----
        sum_g = g.sum()
        if sum_g <= 0:
            g = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            g /= sum_g

        # ----- 4) convex combination and re‑normalisation -----
        f_new = (1.0 - t) * f + t * g
        f_new = np.maximum(f_new, 0.0)
        f_new /= f_new.sum()

        # ----- 5) evaluate -----
        cur_score = evaluate_sequence(f_new.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_f = f_new.copy()
            no_improve = 0
        else:
            no_improve += 1

        f = f_new
        it += 1

        # occasional progress report
        if it % 5 == 0:
            print(
                f"[n={n}] iter={it:3d} best={best_score:.6f} cur={cur_score:.6f} t={t:.3f}"
            )

        # ----- 6) adapt mixing factor if we stagnate -----
        if no_improve >= 15:
            # shrink the step size, add a tiny random kick
            t = max(t * 0.7, 0.02)
            delta = 0.01 * (np.random.rand(n) - 0.5)
            f = np.maximum(f + delta, 0.0)
            f /= f.sum()
            no_improve = 0

    return best_f, best_score


# ----------------------------------------------------------------------
# Optional short projected sub‑gradient polish (the older method)
# ----------------------------------------------------------------------
def _polish_subgradient(
    a: np.ndarray,
    deadline: float,
    max_iters: int = 5000,
    eta0: float = 0.5,
) -> tuple[np.ndarray, float]:
    """
    A cheap projected sub‑gradient descent on the simplex.
    Used as a final polish after the LP phase.
    """
    n = a.shape[0]
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())

    it = 0
    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        eta = eta0 / math.sqrt(it + 1.0)
        a_next = a - eta * g
        a_next = _simplex_projection(a_next)

        score = evaluate_sequence(a_next.tolist())
        if score < best_score:
            best_score = score
            best_seq = a_next.copy()
        a = a_next
        it += 1

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Search for a low‑score non‑negative sequence.
    The routine tries several lengths (500‑2000) and uses the
    alternating LP method followed by a brief sub‑gradient polish.
    The best sequence found before the time limit is returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5  # small safety margin

    # ------------------------------------------------------------------
    # Prepare an initial guess from the global variable if present
    # ------------------------------------------------------------------
    init_global = None
    if "height_sequence_1" in globals():
        try:
            tmp = np.asarray(height_sequence_1, dtype=np.float64)
            if tmp.size > 0:
                init_global = tmp / tmp.sum()
        except Exception:
            init_global = None

    # ------------------------------------------------------------------
    # Lengths we will explore – larger lengths give more flexibility
    # ------------------------------------------------------------------
    lengths = [500, 1000, 1500, 2000]

    overall_best_seq = None
    overall_best_score = float("inf")

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length n={n} ===")

        # ----- build a few starting points -----
        starters = []

        if init_global is not None:
            if init_global.size == n:
                starters.append(init_global.copy())
            else:
                # linear interpolation to the new size
                x_old = np.linspace(0, 1, init_global.size)
                x_new = np.linspace(0, 1, n)
                interp = np.interp(x_new, x_old, init_global)
                starters.append(interp / interp.sum())

        # uniform start
        starters.append(np.full(n, 1.0 / n, dtype=np.float64))

        # a couple of Dirichlet random starts
        for _ in range(2):
            rand = np.random.rand(n)
            starters.append(rand / rand.sum())

        # ----- run the alternating‑LP optimiser for each start -----
        for init_f in starters:
            if time.time() >= deadline:
                break
            seq, score = _optimize_length(
                n=n,
                init_f=init_f,
                deadline=deadline,
                max_iters=120,          # enough for noticeable progress
                init_step=0.25,
            )
            print(f"  LP phase finished (len={n}) – score={score:.6f}")

            # ----- short sub‑gradient polish (optional, cheap) -----
            if time.time() < deadline:
                seq, score = _polish_subgradient(
                    a=seq,
                    deadline=deadline,
                    max_iters=2000,
                    eta0=0.3,
                )
                print(f"  Polished – score={score:.6f}")

            if score < overall_best_score:
                overall_best_score = score
                overall_best_seq = seq.copy()
                print(f"  *** New overall best: {overall_best_score:.6f}")

            # early exit if we already beat the target
            if overall_best_score < 1.503:
                break
        if overall_best_score < 1.503:
            break

    # ------------------------------------------------------------------
    # Fallback – should never happen but keep the pipeline safe
    # ------------------------------------------------------------------
    if overall_best_seq is None:
        n = 500
        overall_best_seq = np.full(n, 1.0 / n, dtype=np.float64)
        overall_best_score = evaluate_sequence(overall_best_seq.tolist())

    print(
        f"\n=== Finished search ===\nBest score = {overall_best_score:.6f} "
        f"with length {len(overall_best_seq)}"
    )
    # Convert to plain Python list as required by the evaluator
    return overall_best_seq.tolist()