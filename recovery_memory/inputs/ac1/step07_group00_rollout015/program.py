"""
Optimise a non‑negative step‑function to minimise
    2·n·max(conv(a,a)) / (sum(a)^2)

Since the constraint sum(a)=√(2n) is enforced, the objective reduces to
minimising the maximum entry of the linear convolution a*a.
The algorithm proceeds in several light‑weight phases:

1.  Analytic families – a quick scan of simple hand‑crafted
    sequences (uniform, exponentials, power‑laws, random).
2.  LP refinement – given the current f, solve a linear programme
    maximise Σ g_j   subject to   f∗g ≤ M (where M = max(f∗f)),
    then rescale g to the required ℓ₁‑norm and mix f←(1‑t)f+t g.
    Repeating a few times provably never increases the
    maximum convolution value.
3.  Sub‑gradient descent – the exact sub‑gradient of the
    max‑convolution (a piecewise linear function) is applied
    with a diminishing step size and a simplex projection.
4.  Hill‑climbing – tiny random mass transfers improve the solution
    monotonically until the time budget expires.

All heavy work respects the supplied time budget (default 1000 s) and
the final sequence is stored in the global variable `height_sequence_1`
for reuse in subsequent runs.
"""

# ----------------------------------------------------------------------
# Imports and optional SciPy detection
# ----------------------------------------------------------------------
import math
import random
import time
import numpy as np
from numpy.fft import rfft, irfft

try:
    import scipy.optimize
    _SCIPY_OK = True
except Exception:  # pragma: no cover
    _SCIPY_OK = False

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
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


# ----------------------------------------------------------------------
# Fast linear convolution (full length 2n‑1) via real FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast evaluation of the objective (max of the convolution)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max(conv(seq,seq)).  Assumes seq is non‑negative."""
    s = np.sum(seq)
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Analytic families (light‑weight)
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield (candidate_vector, label) pairs for a given length."""
    # 1. Uniform
    yield np.full(n, target_sum / n), "uniform"

    # 2. Exponential decreasing / increasing
    for r in (0.5, 0.7, 0.85, 0.95):
        cand = np.power(r, np.arange(n))
        yield cand, f"exp_dec r={r}"
        yield cand[::-1], f"exp_inc r={r}"

    # 3. Power‑law decreasing / increasing
    for p in (0.5, 1.0, 1.5, 2.0):
        cand = 1.0 / np.power(np.arange(1, n + 1), p)
        yield cand, f"pow_dec p={p}"
        yield cand[::-1], f"pow_inc p={p}"

    # 4. Random draws for diversity
    for _ in range(5):
        cand = np.random.rand(n)
        yield cand, f"rand{_}"

    # 5. Re‑use previous global best of same length (if any)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Sub‑gradient of the max‑convolution (exact)
# ----------------------------------------------------------------------
def subgradient_max(seq: np.ndarray):
    """Return the sub‑gradient of max(conv(seq,seq)) and the arg‑max index."""
    conv = linear_convolution(seq)
    k = int(conv.argmax())
    n = seq.shape[0]
    lo = max(0, k - (n - 1))
    hi = min(n - 1, k)
    idx = np.arange(lo, hi + 1, dtype=int)
    grad = np.zeros_like(seq)
    grad[idx] = 2.0 * seq[k - idx]            # g_i = 2·a_{k‑i} where defined
    return grad, k


# ----------------------------------------------------------------------
# Sub‑gradient descent on the exact max‑convolution
# ----------------------------------------------------------------------
def subgradient_descent(seq: np.ndarray, target_sum: float,
                        deadline: float, max_iters: int = 20000) -> np.ndarray:
    """Simple diminishing‑step sub‑gradient descent with simplex projection."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_val = fast_score(best_seq)
    step0 = target_sum / n                     # typical magnitude of an entry
    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        grad, _ = subgradient_max(best_seq)
        step = step0 / math.sqrt(it)
        cand = simplex_projection(best_seq - step * grad, target_sum)
        cur = fast_score(cand)
        if cur < best_val:
            best_val = cur
            best_seq = cand
    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming refinement (classic alternating scheme)
# ----------------------------------------------------------------------
def lp_refine(seq: np.ndarray, target_sum: float,
              deadline: float, max_iters: int = 6,
              mix_factor: float = 0.25) -> np.ndarray:
    """
    Given a feasible sequence f, perform up to max_iters iterations:
    1. M ← max(f∗f)
    2. maximise Σ g_j subject to f∗g ≤ M, g ≥ 0
    3. rescale g to the required ℓ₁‑norm
    4. set f ← (1‑t)·f + t·g
    Returns the best f found (or the original if SciPy is unavailable).
    """
    if not _SCIPY_OK:
        return seq

    n = seq.shape[0]
    best_seq = seq.copy()
    best_val = fast_score(best_seq)

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        M = fast_score(best_seq)

        # Build the dense constraint matrix A where
        #   (A @ g)[k] = Σ_i f_i·g_{k‑i} = (f∗g)[k]
        A = np.zeros((2 * n - 1, n), dtype=float)
        for i in range(n):
            A[i:i + n, i] = best_seq[i]

        # Linear programme: maximise Σ g   → minimise −Σ g
        c = -np.ones(n)
        bounds = [(0.0, None)] * n
        res = scipy.optimize.linprog(c, A_ub=A,
                                     b_ub=np.full(2 * n - 1, M),
                                     bounds=bounds,
                                     method='highs',
                                     options={'presolve': True, 'disp': False})
        if not res.success:
            break

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 <= 0.0:
            break

        # Rescale to the required ℓ₁‑norm
        g = g0 * (target_sum / sum_g0)

        # Convex combination
        new_seq = (1.0 - mix_factor) * best_seq + mix_factor * g
        new_val = fast_score(new_seq)

        if new_val < best_val - 1e-12:
            best_val = new_val
            best_seq = new_seq
        else:
            # No improvement – shrink the mixing factor and try once more
            mix_factor *= 0.5
            if mix_factor < 0.01:
                break
    return best_seq


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny random mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float,
               deadline: float) -> np.ndarray:
    """Monotone hill‑climbing by moving a small amount of mass."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_val = fast_score(best_seq)
    base_eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        if i == j or best_seq[i] <= 0.0:
            continue
        eps = min(base_eps, 0.5 * best_seq[i])
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = fast_score(cand)
        if cur < best_val:
            best_val = cur
            best_seq = cand
    return best_seq


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0,
                     **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # safety margin

    # ------------------------------------------------------------------
    # Initialise a feasible sequence (reuse previous global if possible)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init.shape[0]
    else:
        n = 2000
        init = None

    target_sum = math.sqrt(2.0 * n)

    if init is None:
        init = np.full(n, target_sum / n, dtype=float)
    else:
        # Ensure the length matches the target sum constraint
        init = simplex_projection(init, target_sum)

    best_seq = init.copy()
    best_val = fast_score(best_seq)
    print(f"[Init] length={n}, fast_score={best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – scan a few analytic families (very cheap)
    # ------------------------------------------------------------------
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= deadline - 5.0:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        val = fast_score(cand)
        if val < best_val:
            best_val = val
            best_seq = cand.copy()
            print(f"[Family {label}] new best fast_score={val:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – LP based refinement (classic alternating scheme)
    # ------------------------------------------------------------------
    if time.time() < deadline - 5.0:
        print("[LP] start refinement")
        best_seq = lp_refine(best_seq, target_sum, deadline,
                             max_iters=6, mix_factor=0.25)
        best_val = fast_score(best_seq)
        print(f"[LP] post‑refine fast_score={best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – Sub‑gradient descent on the exact max‑convolution
    # ------------------------------------------------------------------
    if time.time() < deadline - 10.0:
        print("[SubGrad] start descent")
        best_seq = subgradient_descent(best_seq, target_sum,
                                       deadline, max_iters=20000)
        best_val = fast_score(best_seq)
        print(f"[SubGrad] post‑descent fast_score={best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – cheap hill‑climbing for final polishing
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        print("[HillClimb] start")
        best_seq = hill_climb(best_seq, target_sum, deadline)
        best_val = fast_score(best_seq)
        print(f"[HillClimb] final fast_score={best_val:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection & clipping (mandatory for the evaluator)
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    best_seq = np.clip(best_seq, 0.0, 1000.0)

    # ------------------------------------------------------------------
    # Evaluate with the provided (security‑hardened) function.
    # ------------------------------------------------------------------
    try:
        true_score = evaluate_sequence(best_seq.tolist())
    except Exception as e:  # pragma: no cover
        true_score = None
        print("Warning: evaluate_sequence raised:", e)

    print(f"\nSearch finished – best fast_score={best_val:.6f}"
          f" – true evaluate_sequence score={true_score}"
          f" – length={n}")

    # Store for potential reuse in later runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()