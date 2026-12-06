"""
Step‑function optimizer for `evaluate_sequence`.

The search consists of four stages for each candidate length `n`:

1. **Quick analytic families** – a few handcrafted patterns (uniform,
   exponentials, U‑shapes, etc.) seed the optimisation.
2. **Alternating LP‑updates** – following the “alternating LP” idea from
   the paper: for a current sequence `f` we solve a linear program that
   maximises the total mass of a new sequence `g` under the constraint
   `f * g ≤ M` where `M = max(f*f)`.  After solving we convex‑combine
   `f` and a rescaled `g`.  Repeating this step with a decreasing step‑size
   quickly drives down `max(f*f)`.
3. **Projected gradient descent** – a smooth log‑sum‑exp surrogate is
   minimised with L‑BFGS‑B (if SciPy is present) to fine‑tune the
   solution.
4. **Hill‑climbing** – tiny random mass transfers improve the best
   solution monotonically until the time budget expires.

The objective of `evaluate_sequence` reduces (when the total sum equals
√(2 n)) to the maximum entry of the self‑convolution, so the whole
procedure aims at minimising `max(conv(f,f))`.

The function `propose_candidate` respects the total time budget (default
1000 s) and returns the best sequence found.  The global variable
`height_sequence_1` stores the current best for reuse in later runs.
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import math
import random
import time
import numpy as np
from numpy.fft import rfft, irfft

# SciPy (optional)
try:
    import scipy.optimize
    from scipy.optimize import linprog
    _SCIPY_OK = True
except Exception:  # pragma: no cover
    _SCIPY_OK = False

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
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
# Fast linear convolution via real FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast score (maximum of the convolution) – the quantity we minimise.
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max entry of the auto‑convolution."""
    if seq.size == 0:
        return np.inf
    s = np.sum(seq)
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Analytic families (a small subset – enough to get a decent seed)
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield (candidate_vector, label) pairs for a given length."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential decreasing
    for r in np.linspace(0.4, 0.9, 6):
        yield np.power(r, np.arange(n)), f"exp_dec r={r:.2f}"
        yield np.power(r, np.arange(n)[::-1]), f"exp_inc r={r:.2f}"

    # 3. U‑shaped (distance to centre)
    mid = (n - 1) / 2.0
    dist = np.abs(np.arange(n) - mid)
    for p in [0.5, 1.0, 2.0]:
        cand = (dist + 1e-9) ** p
        yield cand, f"dist_pow p={p:.1f}"

    # 4. Random draws (for diversity)
    rng = np.random.default_rng()
    for _ in range(3):
        yield rng.random(n), f"rand{_}"

    # 5. Previous global best of the same length (if any)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Linear‑programming step (alternating “LP‑update”)
# ----------------------------------------------------------------------
def lp_update_step(f: np.ndarray, target_sum: float, t: float) -> tuple[np.ndarray, float]:
    """
    Perform one LP‑update:
        * M = max(f*f)
        * maximise Σ g_j   s.t.  g ≥ 0,  f * g ≤ M
        * rescale g to the target simplex sum
        * convex‑combine f and g with weight t
    Returns the new sequence and its new max‑convolution value.
    """
    n = f.shape[0]

    # current bound
    conv_f = linear_convolution(f)
    M = conv_f.max()

    # Build the convolution matrix A (size (2n‑1) × n) such that A @ g = f*g.
    # Using a sparse representation keeps memory manageable.
    data = []
    rows = []
    cols = []
    max_row = 2 * n - 1
    for i in range(n):
        length = min(n, max_row - i)          # number of rows this column touches
        # Use the first `length` entries of f (they are the overlapping part)
        data.extend(f[:length])
        rows.extend(range(i, i + length))
        cols.extend([i] * length)
    from scipy.sparse import csr_matrix
    A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))

    # Linear program: maximise sum(g)  ⇔ minimise –sum(g)
    c = -np.ones(n)
    bounds = [(0.0, 1000.0) for _ in range(n)]
    b = np.full(2 * n - 1, M)

    # Solve with HiGHS (fast for medium sized problems)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs',
                  options={'presolve': True, 'time_limit': 5.0})
    if not res.success:
        # LP failed – fall back to the original sequence
        return f, M

    g0 = res.x
    sum_g0 = g0.sum()
    if sum_g0 < 1e-12:
        return f, M

    # Scale g0 to the target simplex sum.
    g = g0 * (target_sum / sum_g0)

    # Convex combination (keeps the total sum exactly target_sum).
    f_new = (1.0 - t) * f + t * g
    f_new = np.clip(f_new, 0.0, 1000.0)
    f_new = simplex_projection(f_new, target_sum)

    # New maximal convolution value.
    new_M = linear_convolution(f_new).max()
    return f_new, new_M


# ----------------------------------------------------------------------
# Projected gradient descent on the log‑sum‑exp surrogate (same as
# in the previous state‑of‑the‑art implementation)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """Gradient of the log‑sum‑exp surrogate w.r.t. a."""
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

    rev = a[::-1]
    msize = 2 * n
    fw = rfft(w, n=msize)
    frev = rfft(rev, n=msize)
    tmp = irfft(fw * frev, n=msize)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


def gradient_descent(init_seq: np.ndarray, target_sum: float,
                    deadline: float,
                    max_iters: int = 60000,
                    beta_start: float = 5.0,
                    beta_end: float = 5000.0,
                    alpha0: float = 0.7,
                    mu: float = 0.93) -> tuple[np.ndarray, float]:
    """
    Projected momentum gradient descent on the smooth surrogate.
    Returns (best_seq, best_max_convolution).
    """
    n = init_seq.shape[0]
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

        # increasing β to approach the true max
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
            eps = 0.0006 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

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
        cur_max = fast_score(cand)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
    return best_seq


# ----------------------------------------------------------------------
# Search a single length n
# ----------------------------------------------------------------------
def search_length_n(n: int, overall_deadline: float) -> tuple[np.ndarray, float]:
    """Optimise a sequence of length n within the given deadline."""
    target_sum = math.sqrt(2.0 * n)
    best_seq = None
    best_val = np.inf

    # ---------- Phase 1 – analytic families ----------
    print(f"[Phase 1] scanning analytic families for n={n}")
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= overall_deadline - 5.0:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        val = fast_score(cand)
        if val < best_val:
            best_val = val
            best_seq = cand.copy()
            print(f"  [{label}] new best max = {val:.6f}")

    # ---------- Phase 2 – alternating LP updates ----------
    if _SCIPY_OK and time.time() < overall_deadline - 5.0:
        print("[Phase 2] alternating LP updates")
        # Use a decreasing step size schedule.
        t_vals = [0.25, 0.15, 0.08, 0.04, 0.02]
        for t in t_vals:
            if time.time() >= overall_deadline - 5.0:
                break
            new_seq, new_max = lp_update_step(best_seq, target_sum, t)
            if new_max < best_val - 1e-6:
                best_val = new_max
                best_seq = new_seq.copy()
                print(f"    [LP t={t:.3f}] improved max = {best_val:.6f}")

    # ---------- Phase 3 – projected gradient descent ----------
    if _SCIPY_OK and time.time() < overall_deadline - 8.0:
        print("[Phase 3] gradient descent fine‑tuning")
        # a few short GD runs from slightly perturbed starts
        for _ in range(3):
            if time.time() >= overall_deadline - 5.0:
                break
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
            start = np.clip(start, 0.0, 1000.0)
            local_seq, _ = gradient_descent(
                init_seq=start,
                target_sum=target_sum,
                deadline=overall_deadline,
                max_iters=40000,
                beta_start=5.0,
                beta_end=5000.0,
                alpha0=0.6,
                mu=0.93,
            )
            local_val = fast_score(local_seq)
            if local_val < best_val:
                best_val = local_val
                best_seq = local_seq.copy()
                print(f"    [GD] improved max = {best_val:.6f}")

    # ---------- Phase 4 – hill climbing ----------
    if time.time() < overall_deadline - 2.0:
        print("[Phase 4] hill climbing")
        best_seq = hill_climb(best_seq, target_sum, overall_deadline)
        best_val = fast_score(best_seq)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # Choose a set of lengths to explore.
    lengths = []
    if "height_sequence_1" in globals():
        base_n = len(globals()["height_sequence_1"])
        lengths = [base_n, base_n + 200, base_n + 500, base_n + 800]
    else:
        lengths = [1500, 1800, 2100, 2500]

    lengths = [int(x) for x in lengths if x > 0]
    lengths = list(dict.fromkeys(lengths))   # preserve order, drop duplicates

    best_global_seq = None
    best_global_val = np.inf

    for n in lengths:
        if time.time() >= deadline - 5.0:
            break
        print(f"\n=== Optimising length n = {n} ===")
        seq, val = search_length_n(n, deadline)
        if seq is not None and val < best_global_val:
            best_global_val = val
            best_global_seq = seq.copy()
            print(f"[GLOBAL] new best across lengths: n={n}  max={val:.6f}")

    # Final safety projection (keeps us inside the evaluator's clipping bounds)
    if best_global_seq is not None:
        target_sum = math.sqrt(2.0 * best_global_seq.shape[0])
        best_global_seq = simplex_projection(best_global_seq, target_sum)
        best_global_seq = np.clip(best_global_seq, 0.0, 1000.0)
    else:   # pragma: no cover
        # Fallback – uniform sequence (should never happen)
        n_fallback = 2000
        target_sum = math.sqrt(2.0 * n_fallback)
        best_global_seq = np.full(n_fallback, target_sum / n_fallback)

    # Evaluate with the provided (security‑hardened) function.
    try:
        true_score = evaluate_sequence(best_global_seq.tolist())
    except Exception as e:  # pragma: no cover
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", e)

    print(
        f"\nSearch finished – best fast max = {best_global_val:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {best_global_seq.shape[0]}"
    )

    # Store for potential reuse in later runs.
    globals()["height_sequence_1"] = best_global_seq.tolist()
    return best_global_seq.tolist()