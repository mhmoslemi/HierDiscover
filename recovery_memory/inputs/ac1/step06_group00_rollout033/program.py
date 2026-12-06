"""
Proposes a near‑optimal step‑function (non‑negative heights) for the
evaluate_sequence() objective.

The search follows four stages:

1. **Analytic families** – quick exhaustive scan of many parametric
   shapes (uniform, exponentials, power‑laws, blocks, U‑shapes,
   sines, random draws).  The best candidate is kept.

2. **Gradient‑based optimisation** – several restarts of projected
   gradient descent (momentum) **and** Adam on the log‑sum‑exp surrogate
   of the max‑convolution.  Each run respects the simplex
   ∑a_i=√(2 n) and the non‑negativity constraints.

3. **Linear‑programming refinement** – a Frank‑Wolfe‑style LP that
   maximises the total mass of a vector *b* under the constraint
   (a * b)≤M, where M is the current max‑convolution of *a*.  The
   solution is scaled to the target sum and mixed with *a*.

4. **Simulated‑annealing fine‑tuning** – tiny mass transfers between
   random positions are accepted with a Metropolis rule, allowing the
   algorithm to escape shallow local minima.

All phases respect the global 1000 s budget, keep the sequence on the
simplex, clip to the evaluator’s [0,1000] range and finally return the
best sequence found.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from numpy.fft import rfft, irfft
from scipy.optimize import linprog
from scipy.linalg import toeplitz


# ----------------------------------------------------------------------
# Simplex projection (Euclidean projection onto {x ≥ 0, Σx = s})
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
# Fast linear convolution (full length 2n‑1) via real FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution x*x (real‑FFT implementation)."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast score: given a *normalized* sequence (∑=√(2 n)), return max(conv)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Max value of the (self) convolution – assumes sum(seq)>0."""
    if seq.size == 0:
        return np.inf
    if np.sum(seq) <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Surrogate gradient of the log‑sum‑exp max‑convolution smoothing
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
# Projected momentum gradient descent (as in the reference code)
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 80000,
    beta_start: float = 5.0,
    beta_end: float = 5000.0,
    alpha0: float = 0.7,
    mu: float = 0.95,
) -> Tuple[np.ndarray, float]:
    """Projected gradient descent on the log‑sum‑exp surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_max = fast_score(seq)
    best_seq = seq.copy()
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

        direction = -grad
        direction -= direction.mean()          # keep the sum unchanged
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it + 1.0)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter when stagnating
        if it % 500 == 0 and it - last_improve > 1500:
            eps = 0.0006 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
    return best_seq, best_max


# ----------------------------------------------------------------------
# Adam optimiser on the same surrogate
# ----------------------------------------------------------------------
def adam_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 60000,
    beta_start: float = 5.0,
    beta_end: float = 5000.0,
    lr0: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, float]:
    """Adam optimisation of the log‑sum‑exp surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    m = np.zeros_like(seq)
    v = np.zeros_like(seq)

    best_max = fast_score(seq)
    best_seq = seq.copy()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        t = it / max_iters
        beta = beta_start * (beta_end / beta_start) ** t
        grad = surrogate_gradient(seq, beta, conv)

        # Adam updates (minimise)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)
        m_hat = m / (1 - beta1 ** it)
        v_hat = v / (1 - beta2 ** it)

        step = -lr0 * m_hat / (np.sqrt(v_hat) + eps)
        step -= step.mean()                     # keep sum unchanged
        seq_new = seq + step
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter
        if it % 500 == 0:
            eps_j = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps_j
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Analytic families generator (same as the reference, with a few extras)
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield (candidate_vector, label) pairs for a given length."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential decreasing / increasing
    for r in np.linspace(0.4, 0.99, 12):
        yield np.power(r, np.arange(n)), f"exp_dec r={r:.3f}"
        yield np.power(r, np.arange(n)[::-1]), f"exp_inc r={r:.3f}"

    # 3. Power‑law decreasing / increasing
    for p in np.linspace(0.6, 2.5, 10):
        y = 1.0 / np.power(np.arange(1, n + 1), p)
        yield y, f"pow_dec p={p:.2f}"
        yield y[::-1], f"pow_inc p={p:.2f}"

    # 4. Symmetric high‑mass blocks at both ends
    for frac in [0.02, 0.05, 0.08, 0.12]:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz < 0:
            continue
        for mass in [0.5, 0.65, 0.8]:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / max(1, inner_sz)
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            yield cand, f"sym_piece outer={outer_sz} mass={mass:.2f}"

    # 5. Single‑side heavy block
    for frac in [0.02, 0.05, 0.1, 0.15]:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - outer_sz
        for mass in [0.5, 0.7, 0.9]:
            outer_val = mass * target_sum / outer_sz
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            yield cand, f"piecewise outer={outer_sz} mass={mass:.2f}"

    # 6. Distance‑to‑centre powers (U‑shaped)
    mid = (n - 1) / 2.0
    dist = np.abs(np.arange(n) - mid)
    for p in [0.5, 1.0, 2.0, 3.0]:
        cand = (dist + 1e-9) ** p
        yield cand, f"dist_pow p={p:.1f}"

    # 7. Exponential of distance (strongly U‑shaped)
    for a in [0.01, 0.03, 0.05, 0.07]:
        cand = np.exp(a * dist)
        yield cand, f"exp_dist a={a:.2f}"

    # 8. Symmetric exponential tails: r**i + r**(n‑1‑i)
    for r in [0.4, 0.5, 0.6, 0.7]:
        cand = np.power(r, np.arange(n)) + np.power(r, np.arange(n)[::-1])
        yield cand, f"sym_exp_tails r={r:.2f}"

    # 9. Half‑sine and parabola
    i = np.arange(n)
    sin_cand = np.sin(np.pi * (i + 0.5) / n)
    yield sin_cand, "half_sine"
    yield sin_cand[::-1], "half_sine_rev"

    parab = 1.0 - ((2 * i / (n - 1) - 1) ** 2)
    parab = np.maximum(parab, 0.0)
    yield parab, "parabola"
    yield parab[::-1], "parabola_rev"

    # 10. Random draws for diversity
    for _ in range(6):
        yield np.random.rand(n), f"rand{_}"
    for alpha in [0.2, 0.5, 1.0, 2.0]:
        yield np.random.gamma(alpha, size=n), f"gamma α={alpha}"

    # 11. Previous global best (if available)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Linear‑programming refinement (single Frank‑Wolfe style step)
# ----------------------------------------------------------------------
def lp_refine_step(seq: np.ndarray, target_sum: float, deadline: float, t: float = 0.25) -> np.ndarray:
    """
    Solve the LP  max Σ b_j  s.t.  b_j≥0, (seq * b)_i ≤ M,
    where M = max(seq*seq).  Return the convex combination
    (1‑t)·seq + t·g, where g is the scaled LP solution.
    """
    n = seq.shape[0]
    M = fast_score(seq)

    # Build the convolution constraint matrix A (shape (2n‑1, n))
    # Toeplitz: first column = [seq, 0,…,0], first row = [seq[0], 0,…,0]
    col = np.concatenate([seq, np.zeros(n - 1, dtype=float)])
    row = np.zeros(n, dtype=float)
    row[0] = seq[0]
    A = toeplitz(col, row)   # dense, size (2n‑1)×n

    # Linear programme: maximise Σ b  (i.e. minimise –Σ b)
    c = -np.ones(n, dtype=float)
    bounds = [(0.0, 1000.0) for _ in range(n)]
    b_ub = np.full(A.shape[0], M, dtype=float)

    # Solve with HiGHS (fast for medium‑size dense problems)
    res = linprog(
        c=c,
        A_ub=A,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": max(0.0, deadline - time.time())},
    )

    if not res.success:
        # If the LP fails, simply return the input unchanged.
        return seq

    b = res.x
    sum_b = b.sum()
    if sum_b <= 0.0:
        return seq

    # Scale to the required sum and mix with the current sequence.
    g = b * (target_sum / sum_b)
    new_seq = (1.0 - t) * seq + t * g
    new_seq = simplex_projection(new_seq, target_sum)
    new_seq = np.clip(new_seq, 0.0, 1000.0)
    return new_seq


# ----------------------------------------------------------------------
# Simulated‑annealing / hill‑climber with Metropolis acceptance
# ----------------------------------------------------------------------
def simulated_annealing(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Fine‑tune a sequence by stochastic mass transfers."""
    n = seq.shape[0]
    cur_seq = seq.copy()
    cur_max = fast_score(cur_seq)
    best_seq = cur_seq.copy()
    best_max = cur_max
    start = time.time()

    while time.time() < deadline:
        # linear cooling schedule (temperature proportional to remaining improvement)
        elapsed = time.time() - start
        total = deadline - start
        T = max(1e-4, best_max * (1.0 - elapsed / total))

        i, j = np.random.randint(0, n, size=2)
        if i == j or cur_seq[i] <= 0.0:
            continue

        eps = min(0.001 * target_sum / n, 0.4 * cur_seq[i])  # move up to 40 % of the source mass
        cand = cur_seq.copy()
        cand[i] -= eps
        cand[j] += eps

        # Non‑negativity is already enforced by the choice of eps
        cand_max = fast_score(cand)
        delta = cand_max - cur_max

        if delta < 0.0 or np.exp(-delta / (T + 1e-12)) > random.random():
            cur_seq = cand
            cur_max = cand_max
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cur_seq.copy()
                print(f"[SA] new best max = {best_max:.6f}")

    return best_seq


# ----------------------------------------------------------------------
# Main search routine for a fixed length n
# ----------------------------------------------------------------------
def search_length_n(n: int, overall_deadline: float) -> Tuple[np.ndarray, float]:
    """Optimise a sequence of length n within the allotted time."""
    target_sum = math.sqrt(2.0 * n)
    best_seq = None
    best_val = np.inf

    # ------------------------------------------------------------------
    # Phase 0 – initialise from previous run (if any)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
        init = np.clip(init, 0.0, 1000.0)
        init = simplex_projection(init, target_sum)
        best_seq = init
        best_val = fast_score(init)
        print(f"[Init] previous best fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – scan analytic families (quick)
    # ------------------------------------------------------------------
    print("[Phase 1] scanning analytic families")
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= overall_deadline - 260:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        score = fast_score(cand)
        if score < best_val:
            best_val = score
            best_seq = cand.copy()
            print(f"[{label}] new best fast score = {score:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – gradient‑based optimisation (multiple restarts)
    # ------------------------------------------------------------------
    print("[Phase 2] gradient optimisation")
    while time.time() < overall_deadline - 180:  # keep time for later phases
        slice_deadline = time.time() + min(30.0, overall_deadline - time.time() - 150.0)
        if slice_deadline - time.time() < 5.0:
            break

        # pick a start point (mix of noise & fresh gamma draws)
        if best_seq is not None and random.random() < 0.55:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.2, 0.5, 1.0, 1.5, 2.0])
            start = np.random.gamma(shape, size=n)

        # randomly choose optimiser
        if random.random() < 0.6:
            local_seq, _ = gradient_descent(
                init_seq=start,
                target_sum=target_sum,
                deadline=slice_deadline,
                max_iters=80000,
                beta_start=5.0,
                beta_end=5000.0,
                alpha0=0.7,
                mu=0.95,
            )
        else:
            local_seq, _ = adam_descent(
                init_seq=start,
                target_sum=target_sum,
                deadline=slice_deadline,
                max_iters=60000,
                beta_start=5.0,
                beta_end=5000.0,
                lr0=0.1,
                beta1=0.9,
                beta2=0.999,
                eps=1e-8,
            )

        local_score = fast_score(local_seq)
        if local_score < best_val:
            best_val = local_score
            best_seq = local_seq.copy()
            print(f"[GD] improved best fast score = {best_val:.6f}")

        # deterministic sorting often helps
        sorted_desc = np.sort(local_seq)[::-1]
        sorted_desc = simplex_projection(sorted_desc, target_sum)
        sorted_score = fast_score(sorted_desc)
        if sorted_score < best_val:
            best_val = sorted_score
            best_seq = sorted_desc.copy()
            print(f"[Sort] improved best fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – linear‑programming refinement (few Frank‑Wolfe steps)
    # ------------------------------------------------------------------
    if time.time() < overall_deadline - 60:
        print("[Phase 3] linear‑programming refinement")
        lp_deadline = overall_deadline - 55.0
        seq_lp = best_seq if best_seq is not None else np.full(n, target_sum / n)
        for step in range(5):
            if time.time() >= lp_deadline:
                break
            seq_lp = lp_refine_step(seq_lp, target_sum, lp_deadline, t=0.25)
            cur_val = fast_score(seq_lp)
            if cur_val < best_val:
                best_val = cur_val
                best_seq = seq_lp.copy()
                print(f"[LP step {step+1}] new best fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – simulated annealing fine‑tuning
    # ------------------------------------------------------------------
    if time.time() < overall_deadline - 10:
        print("[Phase 4] simulated‑annealing fine‑tuning")
        sa_deadline = overall_deadline - 5.0
        seq_sa = best_seq.copy()
        seq_sa = simulated_annealing(seq_sa, target_sum, sa_deadline)
        final_val = fast_score(seq_sa)
        if final_val < best_val:
            best_val = final_val
            best_seq = seq_sa.copy()
            print(f"[SA] final best fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)
    best_seq = simplex_projection(best_seq, target_sum)
    best_seq = np.clip(best_seq, 0.0, 1000.0)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence().  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5  # safety margin

    # Choose a length (reuse previous length if possible)
    if "height_sequence_1" in globals():
        n = len(globals()["height_sequence_1"])
    else:
        n = 2000

    print(f"\n=== Optimising length n = {n} ===")
    seq_best, fast_best = search_length_n(n, deadline)

    # Final evaluation with the provided evaluate_sequence()
    try:
        true_score = evaluate_sequence(seq_best.tolist())
    except Exception as exc:
        true_score = None
        print("Error during final evaluation:", exc)

    print(
        f"\nSearch finished – best fast score = {fast_best:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {n}"
    )

    # Store for possible reuse in a subsequent run
    globals()["height_sequence_1"] = seq_best.tolist()
    return seq_best.tolist()