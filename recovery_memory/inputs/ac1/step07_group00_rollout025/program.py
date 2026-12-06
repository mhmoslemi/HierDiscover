"""
Step‑function optimisation for the max‑convolution objective.

The search proceeds in three stages for each chosen length `n`.

1. Initialise from the previously stored best sequence (or a uniform start)
   and run a short projected‑gradient descent on a smooth log‑sum‑exp
   surrogate of the objective.

2. Repeatedly solve a linear program that maximises the total mass
   `∑ b_j` under the constraint `conv(a, b) ≤ M` where `M` is the current
   best max‑convolution value.  The optimiser `b` is rescaled to the required
   `ℓ₁`‑norm and mixed with the current solution (`a ← (1‑t) a + t b`).

3. A cheap hill‑climber moves tiny amounts of mass between two positions
   until the deadline.

All vectors are kept non‑negative and projected onto the simplex
`{x ≥ 0, Σ x = √(2 n)}`.  The routine respects the 1000 s budget and stores
the final sequence in the global `height_sequence_1` for reuse.
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import math
import random
import time
import numpy as np
from numpy.fft import rfft, irfft

import scipy.optimize

# ----------------------------------------------------------------------
# Helpers: simplex projection, fast convolution and fast score
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σ x = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fast_score(seq: np.ndarray) -> float:
    """Return max entry of the self‑convolution (the quantity we minimise)."""
    if seq.size == 0:
        return np.inf
    s = np.sum(seq)
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Surrogate gradient (log‑sum‑exp) – used by the L‑BFGS‑style GD
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Compute ∇_a  ( (1/β)·log Σ_i exp(β·(a*a)_i) ).
    """
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[conv.argmax()] = 1.0
    else:
        w = w_raw / w_sum

    # gradient of a*a wrt a:
    rev = a[::-1]
    msize = 2 * n
    fw = rfft(w, n=msize)
    frev = rfft(rev, n=msize)
    tmp = irfft(fw * frev, n=msize)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected gradient descent on the surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 60000,
    beta_start: float = 5.0,
    beta_end: float = 5000.0,
    alpha0: float = 0.6,
    mu: float = 0.93,
):
    """Projected gradient descent on the smooth log‑sum‑exp surrogate."""
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = fast_score(seq)
    last_improve = 0

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
            last_improve = it

        # β schedule (exponential growth)
        t = it / max_iters
        beta = beta_start * (beta_end / beta_start) ** t

        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()               # keep sum unchanged
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it + 1.0)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter if stagnating
        if it % 500 == 0 and it - last_improve > 1500:
            eps = 0.0006 * target_sum / len(seq)
            jitter = np.random.randn(len(seq)) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:6d} – injected jitter")
    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Monotone hill‑climbing by moving a tiny amount of mass."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = fast_score(best_seq)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue
        eps = min(0.002 * target_sum / n, 0.5 * best_seq[i])
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = simplex_projection(cand, target_sum)
        cur_max = fast_score(cand)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming step (maximise total mass under convolution bound)
# ----------------------------------------------------------------------
def solve_lp(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve  max ∑ b_j   s.t.  conv(f, b) ≤ M , b ≥ 0.
    Returns the optimal b (or None on failure).
    """
    n = f.shape[0]
    # Build dense constraint matrix A where A @ b = conv(f, b)
    A = np.zeros((2 * n - 1, n), dtype=np.float64)
    for j in range(n):
        A[j : j + n, j] = f
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)   # minimise –sum(b)  → maximise sum(b)

    try:
        res = scipy.optimize.linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=[(0, None)] * n,
            method="highs",
            options={"presolve": True},
        )
    except Exception:                     # pragma: no cover
        # fallback to interior‑point if highs fails
        res = scipy.optimize.linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=[(0, None)] * n,
            method="interior-point",
            options={"maxiter": 5000},
        )
    if not res.success:
        return None
    return np.maximum(res.x, 0.0)


def lp_iter(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 15,
    t_initial: float = 0.2,
) -> tuple[np.ndarray, float]:
    """
    Repeatedly improve `seq` by solving the LP described above,
    mixing a fraction `t` of the LP‑solution into the current vector.
    """
    best_seq = seq.copy()
    best_val = fast_score(best_seq)
    t = t_initial

    for it in range(max_iters):
        if time.time() >= deadline:
            break
        M = best_val
        b_opt = solve_lp(best_seq, M)
        if b_opt is None:
            print("[LP] LP failed – terminating")
            break
        sum_b = b_opt.sum()
        if sum_b < 1e-12:
            print("[LP] LP returned zero mass – terminating")
            break
        # Rescale to the correct ℓ₁‑norm
        g = b_opt * (target_sum / sum_b)

        # Convex combination
        new_seq = (1.0 - t) * best_seq + t * g
        new_seq = np.clip(new_seq, 0.0, 1000.0)
        new_seq = simplex_projection(new_seq, target_sum)

        new_val = fast_score(new_seq)
        if new_val < best_val - 1e-12:
            best_val = new_val
            best_seq = new_seq
            print(f"[LP] iter {it} improved max to {best_val:.6f}")
            t = min(t * 1.1, 0.5)          # grow step a little when successful
        else:
            t *= 0.7                       # otherwise shrink step size
            print(f"[LP] iter {it} no improvement, t={t:.4f}")
            if t < 1e-4:
                print("[LP] step size tiny – stopping")
                break
    return best_seq, best_val


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    # ------------------------------------------------------------------
    # Pick a few lengths to try – start from previously found best.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        base_n = prev.shape[0]
    else:
        base_n = 2000
        prev = np.full(base_n, math.sqrt(2.0 * base_n) / base_n)

    lengths = [base_n, base_n + 200, base_n + 500]
    lengths = [int(x) for x in lengths if x > 0]
    lengths = list(dict.fromkeys(lengths))   # keep order, drop duplicates

    best_global_seq = None
    best_global_val = np.inf

    # ------------------------------------------------------------------
    # Optimise each chosen length in turn.
    # ------------------------------------------------------------------
    for n in lengths:
        if time.time() >= deadline - 5.0:
            break
        print(f"\n=== Optimising length n = {n} ===")
        target_sum = math.sqrt(2.0 * n)

        # Initialise – stretch or truncate the previous best to the new length
        if prev.shape[0] == n:
            seq0 = prev.copy()
        elif prev.shape[0] > n:
            seq0 = prev[:n].copy()
        else:
            repeats = n // prev.shape[0] + 1
            seq0 = np.tile(prev, repeats)[:n].copy()

        # Normalise onto the simplex
        seq0 = simplex_projection(seq0, target_sum)

        # --------------------------------------------------------------
        # Phase 1 – short projected gradient descent
        # --------------------------------------------------------------
        gd_deadline = time.time() + min(80.0, deadline - time.time() - 40.0)
        seq_gd, _ = gradient_descent(
            init_seq=seq0,
            target_sum=target_sum,
            deadline=gd_deadline,
            max_iters=50000,
            beta_start=5.0,
            beta_end=5000.0,
            alpha0=0.6,
            mu=0.93,
        )

        # --------------------------------------------------------------
        # Phase 2 – hill climbing
        # --------------------------------------------------------------
        hc_deadline = time.time() + min(80.0, deadline - time.time() - 20.0)
        seq_hc = hill_climb(seq_gd, target_sum, hc_deadline)

        # --------------------------------------------------------------
        # Phase 3 – linear‑programming refinement
        # --------------------------------------------------------------
        lp_deadline = time.time() + max(0.0, deadline - time.time() - 2.0)
        seq_lp, val_lp = lp_iter(
            seq_hc,
            target_sum,
            lp_deadline,
            max_iters=20,
            t_initial=0.2,
        )

        # Record the best result for this length
        final_val = fast_score(seq_lp)
        print(f"[RESULT] length {n} best max = {final_val:.6f}")

        if final_val < best_global_val:
            best_global_val = final_val
            best_global_seq = seq_lp.copy()
            print(f"[GLOBAL] new best across lengths n={n} val={final_val:.6f}")

    # ------------------------------------------------------------------
    # Fallback in the extremely unlikely case that nothing was found.
    # ------------------------------------------------------------------
    if best_global_seq is None:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        best_global_seq = np.full(n, target_sum / n)
        best_global_val = fast_score(best_global_seq)

    # Final safety projection (clip to the limits of `evaluate_sequence`)
    n_best = best_global_seq.shape[0]
    target_sum = math.sqrt(2.0 * n_best)
    best_global_seq = simplex_projection(best_global_seq, target_sum)
    best_global_seq = np.clip(best_global_seq, 0.0, 1000.0)

    # ------------------------------------------------------------------
    # True evaluation (the “real” score)
    # ------------------------------------------------------------------
    try:
        true_score = evaluate_sequence(best_global_seq.tolist())
    except Exception as e:                       # pragma: no cover
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", e)

    print(
        f"\nSearch finished – fast max = {best_global_val:.6f} – "
        f"true evaluate_sequence = {true_score} – length = {n_best}"
    )

    # Store for possible reuse by a next run
    globals()["height_sequence_1"] = best_global_seq.tolist()
    return best_global_seq.tolist()