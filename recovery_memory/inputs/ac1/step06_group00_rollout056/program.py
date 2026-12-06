"""
A robust search for a non‑negative step‑height sequence that minimizes
evaluate_sequence (i.e. minimises the maximum value of the self‑convolution
after normalising the sum to sqrt(2·n)).  The algorithm consists of:

1.  Exhaustive scan of many analytic families (uniform, exponentials,
    power‑laws, beta‑shapes, piecewise blocks, etc.).
2.  A linear‑programming refinement that solves the LP
       maximise  Σ b_j  subject to  f * b ≤ M,  b ≥ 0
    where M = max(f*f).  This is the same “g₀” step described in the
    reference paper and often yields a strong improvement.
3.  Projected (momentum) gradient descent on the smooth log‑sum‑exp
    surrogate of the max‑convolution.
4.  A simulated‑annealing stage that moves small amounts of mass
    between two random positions with a Metropolis acceptance rule.
5.  A cheap hill‑climber that transfers a tiny fraction of mass
    between random indices.

All steps respect the time budget (default 1000 s) and keep the
sequence inside the feasible simplex (non‑negative, prescribed sum).
The best sequence found (as a plain Python list) is returned.
"""

import math
import random
import time
import numpy as np
from numpy.fft import rfft, irfft
from scipy.optimize import linprog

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
# Fast linear convolution (full length 2n‑1) using real FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast score (max of convolution) – after normalising the sum to √(2n)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max convolution value (assumes sum already normalised)."""
    if seq.size == 0:
        return np.inf
    s = np.sum(seq)
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Analytic families (extended w.r.t. the previous version)
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield (candidate_vector, label) pairs for a given length."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential decreasing / increasing
    for r in np.linspace(0.3, 0.97, 14):
        yield np.power(r, np.arange(n)), f"exp_dec r={r:.3f}"
        yield np.power(r, np.arange(n)[::-1]), f"exp_inc r={r:.3f}"

    # 3. Power‑law decreasing / increasing
    for p in np.linspace(0.5, 3.0, 12):
        y = 1.0 / np.power(np.arange(1, n + 1), p)
        yield y, f"pow_dec p={p:.2f}"
        yield y[::-1], f"pow_inc p={p:.2f}"

    # 4. Beta‑shaped (i^(α)·(n‑i)^(β))
    for a in [0.2, 0.5, 1.0, 2.0]:
        for b in [0.2, 0.5, 1.0, 2.0]:
            i = np.arange(n)
            shape = (i + 1) ** a * (n - i) ** b
            yield shape, f"beta_shape a={a} b={b}"

    # 5. Symmetric high‑mass blocks at both ends
    for frac in [0.02, 0.04, 0.07, 0.11]:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz < 0:
            continue
        for mass in [0.5, 0.7, 0.85]:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / max(1, inner_sz)
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            yield cand, f"sym_piece outer={outer_sz} mass={mass:.2f}"

    # 6. One‑side heavy block (as before)
    for frac in [0.02, 0.04, 0.09, 0.14]:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - outer_sz
        for mass in [0.5, 0.75, 0.9]:
            outer_val = mass * target_sum / outer_sz
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            yield cand, f"piecewise outer={outer_sz} mass={mass:.2f}"

    # 7. Distance‑to‑centre powers (U‑shaped)
    mid = (n - 1) / 2.0
    dist = np.abs(np.arange(n) - mid)
    for p in [0.5, 1.0, 1.5, 2.0, 3.0]:
        cand = (dist + 1e-9) ** p
        yield cand, f"dist_pow p={p:.1f}"

    # 8. Exponential of distance (strongly U‑shaped)
    for a in [0.01, 0.03, 0.05, 0.07]:
        cand = np.exp(a * dist)
        yield cand, f"exp_dist a={a:.2f}"

    # 9. Half‑sine and parabolic (already useful)
    i = np.arange(n)
    sin_cand = np.sin(np.pi * (i + 0.5) / n)
    yield sin_cand, "half_sine"
    yield sin_cand[::-1], "half_sine_rev"

    parab = 1.0 - ((2 * i / (n - 1) - 1) ** 2)
    parab = np.maximum(parab, 0.0)
    yield parab, "parabola"
    yield parab[::-1], "parabola_rev"

    # 10. Random draws for diversity
    rng = np.random.default_rng()
    for _ in range(8):
        yield rng.random(n), f"rand{_}"
    for alpha in [0.2, 0.5, 1.0, 2.0]:
        yield rng.gamma(alpha, size=n), f"gamma α={alpha}"

    # 11. Previous global best of same length (if available)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Surrogate gradient of the log‑sum‑exp approximation to max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) )."""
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
    m = 2 * n
    fw = rfft(w, n=m)
    frev = rfft(rev, n=m)
    tmp = irfft(fw * frev, n=m)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected (momentum) gradient descent on the surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 120000,
    beta_start: float = 5.0,
    beta_end: float = 10000.0,
    alpha0: float = 0.8,
    mu: float = 0.95,
):
    """
    Projected gradient descent on the log‑sum‑exp surrogate.
    β grows exponentially from beta_start to beta_end.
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

        # β schedule (exponential)
        t = it / max_iters
        beta = beta_start * (beta_end / beta_start) ** t

        grad = surrogate_gradient(seq, beta, conv)

        # keep the sum unchanged: subtract the mean component
        direction = -grad - grad.mean()

        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it + 1.0)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter if stagnating
        if it % 800 == 0 and it - last_improve > 3000:
            eps = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:6d} – injected jitter")
    return best_seq, best_max


# ----------------------------------------------------------------------
# Simulated annealing (mass‑transfer moves) – cheap but often effective
# ----------------------------------------------------------------------
def simulated_annealing(seq: np.ndarray, target_sum: float, deadline: float,
                       max_iters: int = 300000) -> tuple[np.ndarray, float]:
    """Mass‑transfer annealing starting from seq (already normalised)."""
    n = seq.shape[0]
    cur_seq = seq.copy()
    cur_val = fast_score(cur_seq)
    best_seq = cur_seq.copy()
    best_val = cur_val

    # temperature start proportional to current value
    T0 = max(1e-6, cur_val * 0.04)
    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        # exponential cooling
        T = T0 * (0.9995 ** it)

        i, j = np.random.randint(0, n, size=2)
        if i == j or cur_seq[i] <= 0.0:
            continue
        # maximum amount we are willing to move
        max_move = 0.02 * target_sum / n
        delta = min(max_move, cur_seq[i]) * np.random.rand()
        cand = cur_seq.copy()
        cand[i] -= delta
        cand[j] += delta

        val = fast_score(cand)
        if val < cur_val:
            cur_seq, cur_val = cand, val
            if val < best_val:
                best_val, best_seq = val, cand.copy()
                print(f"[SA] iter {it:6d} new best max = {best_val:.6f}")
        else:
            # Metropolis acceptance
            if np.random.rand() < math.exp(-(val - cur_val) / max(T, 1e-12)):
                cur_seq, cur_val = cand, val

        # re‑project every few thousand steps to avoid drift
        if it % 5000 == 0:
            cur_seq = simplex_projection(cur_seq, target_sum)
            cur_val = fast_score(cur_seq)
    return best_seq, best_val


# ----------------------------------------------------------------------
# Cheap hill‑climber (tiny transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Local hill‑climbing by moving a tiny fraction of mass."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = fast_score(best_seq)
    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue
        eps = min(0.001 * target_sum / n, 0.5 * best_seq[i])
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_max = fast_score(cand)
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming refinement (the “g₀” step from the paper)
# ----------------------------------------------------------------------
def lp_refine(f: np.ndarray, target_sum: float, deadline: float,
              max_iters: int = 5, t: float = 0.22) -> np.ndarray:
    """
    Perform up to max_iters LP refinements.
    Each iteration solves   maximise Σ b_j
                            s.t.   f * b ≤ M, b ≥ 0,
    rescales the solution to the target sum, and mixes it with f.
    """
    n = f.shape[0]
    best_f = f.copy()
    best_val = fast_score(best_f)

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(f)
        M = conv.max()
        # Build convolution matrix A (size (2n‑1)×n)
        rows = 2 * n - 1
        A = np.zeros((rows, n), dtype=np.float64)
        for col in range(n):
            A[col:col + n, col] = f
        c = -np.ones(n)                # maximise Σ b  <=> minimise -Σ b
        ub = np.full(rows, M)

        # Solve LP with HiGHS (fast and can handle dense matrices)
        res = linprog(c, A_ub=A, b_ub=ub,
                      bounds=[(0, None)] * n,
                      method='highs',
                      options={"disp": False})
        if not res.success:
            print(f"[LP] iteration {it} failed: {res.message}")
            break

        b = res.x
        sum_b = b.sum()
        if sum_b == 0.0:
            break
        g = b * (target_sum / sum_b)

        # Convex combination with mixing parameter t
        f = (1.0 - t) * f + t * g
        f = simplex_projection(f, target_sum)  # numerical clean‑up

        cur_val = fast_score(f)
        if cur_val < best_val - 1e-12:
            best_val = cur_val
            best_f = f.copy()
            print(f"[LP] iter {it} – new best max = {best_val:.6f}")
        else:
            # If no improvement, we still continue a few more iterations
            pass
    return best_f


# ----------------------------------------------------------------------
# Search a single length n
# ----------------------------------------------------------------------
def search_length_n(n: int, overall_deadline: float) -> tuple[list, float]:
    """
    Optimise a sequence of length n under the global time budget.
    Returns (best_sequence_as_np_array, best_fast_score).
    """
    target_sum = math.sqrt(2.0 * n)
    best_seq = None
    best_val = np.inf

    # --------------------------- Phase 1 : families ---------------------------
    print(f"[Phase 1] scanning analytic families for n={n}")
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= overall_deadline - 5.0:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        score = fast_score(cand)
        if score < best_val:
            best_val = score
            best_seq = cand.copy()
            print(f"[{label}] new best fast score = {score:.6f}")

    # --------------------------- Phase 2 : LP refinement ----------------------
    if best_seq is not None and n <= 3000:
        print("[Phase 2] linear‑programming refinement")
        lp_deadline = overall_deadline - 8.0
        best_seq = lp_refine(best_seq, target_sum, lp_deadline, max_iters=7, t=0.22)
        best_val = fast_score(best_seq)

    # --------------------------- Phase 3 : gradient descent -------------------
    print("[Phase 3] gradient descent")
    while time.time() < overall_deadline - 8.0:
        slice_deadline = time.time() + min(28.0, overall_deadline - time.time() - 5.0)

        # start point: perturb current best or random
        if best_seq is not None and random.random() < 0.48:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.15, 0.3, 0.6, 1.0, 1.8])
            start = np.random.gamma(shape, size=n)

        local_seq, _ = gradient_descent(
            init_seq=start,
            target_sum=target_sum,
            deadline=slice_deadline,
            max_iters=90000,
            beta_start=5.0,
            beta_end=12000.0,
            alpha0=0.85,
            mu=0.96,
        )
        local_score = fast_score(local_seq)
        if local_score < best_val - 1e-12:
            best_val = local_score
            best_seq = local_seq.copy()
            print(f"[GD] improved best fast score = {best_val:.6f}")

        # Try ordering the sequence decreasingly (often helps)
        sorted_desc = np.sort(local_seq)[::-1]
        sorted_score = fast_score(sorted_desc)
        if sorted_score < best_val - 1e-12:
            best_val = sorted_score
            best_seq = sorted_desc.copy()
            print(f"[GD‑sorted] new best fast score = {best_val:.6f}")

    # --------------------------- Phase 4 : simulated annealing ----------------
    print("[Phase 4] simulated annealing")
    if best_seq is not None:
        sa_deadline = overall_deadline - 4.0
        best_seq, best_val = simulated_annealing(best_seq, target_sum, sa_deadline)

    # --------------------------- Phase 5 : hill climber -----------------------
    print("[Phase 5] hill climbing")
    if best_seq is not None:
        best_seq = hill_climb(best_seq, target_sum, overall_deadline)
        best_val = fast_score(best_seq)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Main entry point required by the platform.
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
    deadline = start_time + budget_s - 0.6   # safety margin

    # Choose a base length.  If a previous construction exists, reuse its size.
    if "height_sequence_1" in globals():
        n_start = len(globals()["height_sequence_1"])
    else:
        n_start = 2000

    # We will try the original length and one larger (≈1.7×) if time permits.
    lengths = [n_start]
    if n_start < 3000 and (deadline - time.time()) > 300:
        lengths.append(min(3500, int(n_start * 1.7)))

    best_overall_seq = None
    best_overall_val = np.inf

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length n = {n} ===")
        seq, val = search_length_n(n, deadline)
        if val < best_overall_val:
            best_overall_val = val
            best_overall_seq = seq.copy()
            print(f"[Overall] New best across lengths (n={n}) score = {val:.6f}")

    # Final safety projection (clip to the evaluator's bounds)
    if best_overall_seq is not None:
        n_final = len(best_overall_seq)
        target_sum = math.sqrt(2.0 * n_final)
        best_overall_seq = simplex_projection(best_overall_seq, target_sum)
        best_overall_seq = np.clip(best_overall_seq, 0.0, 1000.0)

    # True evaluation (uses the same clipping internally)
    try:
        true_score = evaluate_sequence(best_overall_seq.tolist())
    except Exception as e:
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", e)

    print(
        f"\nSearch finished – best fast score = {best_overall_val:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {len(best_overall_seq)}"
    )
    # Export for possible reuse in later runs
    globals()["height_sequence_1"] = best_overall_seq.tolist()
    return best_overall_seq.tolist()