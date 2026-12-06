"""
Propose a high‑quality step‑function for the “max‑convolution” benchmark.

Approach
--------
1. Keep the whole run inside the 1000 s budget and use the clock to stop
   gracefully.
2. Start from the best sequence known so far (global ``height_sequence_1``)
   or from a uniform distribution.
3. **Phase A – Analytic families** – scan a rich collection of hand‑crafted
   shapes (exponential tails, power‑laws, U‑shapes, blocks …) and keep the
   best one.
4. **Phase B – Massive random Dirichlet sampling** – draw millions of
   vectors from Dirichlet distributions with many concentration parameters
   (log‑uniform in [0.01, 10]) and keep the one with the smallest
   convolution maximum.  All vectors are projected onto the simplex
   ``Σa=√(2·n)`` so the evaluation reduces to comparing the raw
   convolution maximum.
5. **Phase C – Projected (Adam‑style) gradient descent** on the
   log‑sum‑exp surrogate of the max‑convolution.  The schedule for the
   smoothing parameter β grows from 5 to 5·10⁴ exponentially.
6. **Phase D – Linear‑program refinement** – solve the LP
   ``max Σg   s.t.  f∗g ≤ M,  g≥0`` (where M is the current maximal
   convolution value) and move a fraction of the mass toward the optimal
   g.
7. **Phase E – Simple hill‑climber** – tiny mass‑transfer moves that
   exploit any remaining slack.
8. Return the best discovered sequence after a final projection onto the
   feasible set (non‑negative, sum fixed, values ≤ 1000).

The implementation is deliberately self‑contained, uses only NumPy,
SciPy and the supplied ``evaluate_sequence`` function and prints a short
progress log.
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
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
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
# Fast linear convolution using real FFT (full, length 2·n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast evaluation (max of the auto‑convolution).  All candidates are kept
# on the simplex Σa = target_sum, therefore the objective is proportional
# to this max value.
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max entry of a*a (seq already normalised)."""
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Log‑sum‑exp surrogate of the max (smooth approximation).  Used for the
# gradient‑based phase.
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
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
# Adam‑style projected gradient descent on the log‑sum‑exp surrogate.
# ----------------------------------------------------------------------
def adam_descent(init_seq: np.ndarray, target_sum: float,
                 deadline: float,
                 max_iters: int = 120000,
                 beta_start: float = 5.0,
                 beta_end: float = 5e4,
                 lr0: float = 1.0,
                 eps: float = 1e-8,
                 beta1: float = 0.9,
                 beta2: float = 0.999):
    """Return a refined sequence and its max‑convolution."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    m = np.zeros_like(seq)          # 1st moment
    v = np.zeros_like(seq)          # 2nd moment
    best_seq = seq.copy()
    best_max = fast_score(seq)

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        # exponential schedule for β
        t = it / max_iters
        beta = beta_start * (beta_end / beta_start) ** t

        grad = surrogate_gradient(seq, beta, conv)

        # Adam update (projected)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)
        m_hat = m / (1 - beta1 ** it)
        v_hat = v / (1 - beta2 ** it)

        step = lr0 / (np.sqrt(v_hat) + eps)
        seq_new = seq - step * m_hat
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

    return best_seq, best_max


# ----------------------------------------------------------------------
# Linear‑program refinement (Frank‑Wolfe style): maximise Σg under the
# constraint f∗g ≤ current max.
# ----------------------------------------------------------------------
def lp_refine(f: np.ndarray, target_sum: float,
              deadline: float, max_steps: int = 4, t: float = 0.4):
    """Perform a few LP‑based improvement steps."""
    n = f.shape[0]
    M = fast_score(f)

    # Build the convolution matrix A (size (2n‑1) × n)
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    for i in range(n):
        A[i : i + n, i] = f
    # upper‑bound vector
    b = np.full(rows, M - 1e-12)

    # maximise Σg  <=> minimise -Σg
    c = -np.ones(n, dtype=np.float64)

    for step in range(max_steps):
        if time.time() >= deadline:
            break
        res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None),
                      method='highs', options={'presolve': True})
        if not res.success:
            break
        g = res.x
        if g.sum() == 0:
            break
        # bring g to the correct total mass
        g = g * (target_sum / g.sum())
        # convex combination
        f = (1.0 - t) * f + t * g
        f = simplex_projection(f, target_sum)
        M = fast_score(f)
        # tighten constraints for the next LP
        b = np.full(rows, M - 1e-12)

    return f, M


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill‑climber on the current best sequence."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = fast_score(best_seq)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue
        # step size – occasionally allow a larger jump
        if random.random() < 0.3:
            eps = min(0.01 * target_sum / n, 0.5 * best_seq[i])
        else:
            eps = min(0.002 * target_sum / n, 0.5 * best_seq[i])
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_max = fast_score(cand)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")

    return best_seq


# ----------------------------------------------------------------------
# Analytic families (kept for a quick warm‑start)
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield candidate vectors from a collection of hand‑crafted families."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential tails
    for r in np.linspace(0.4, 0.96, 12):
        yield np.power(r, np.arange(n)), f"exp_dec r={r:.3f}"
        yield np.power(r, np.arange(n)[::-1]), f"exp_inc r={r:.3f}"

    # 3. Power‑law tails
    for p in np.linspace(0.6, 2.5, 10):
        y = 1.0 / np.power(np.arange(1, n + 1), p)
        yield y, f"pow_dec p={p:.2f}"
        yield y[::-1], f"pow_inc p={p:.2f}"

    # 4. Symmetric outer blocks
    for frac in [0.02, 0.05, 0.08, 0.12]:
        outer = max(1, int(round(frac * n)))
        inner = n - 2 * outer
        if inner < 0:
            continue
        for mass in [0.5, 0.7, 0.85]:
            outer_val = mass * target_sum / (2 * outer)
            inner_val = (1.0 - mass) * target_sum / max(1, inner)
            cand = np.full(n, inner_val)
            cand[:outer] = outer_val
            cand[-outer:] = outer_val
            yield cand, f"sym_outer outer={outer} mass={mass:.2f}"

    # 5. Single‑sided heavy block
    for frac in [0.02, 0.05, 0.1, 0.15]:
        sz = max(1, int(round(frac * n)))
        inner = n - sz
        for mass in [0.5, 0.75, 0.9]:
            outer_val = mass * target_sum / sz
            inner_val = (1.0 - mass) * target_sum / inner
            cand = np.full(n, inner_val)
            cand[:sz] = outer_val
            yield cand, f"one_side sz={sz} mass={mass:.2f}"

    # 6. U‑shaped power of distance to centre
    mid = (n - 1) / 2.0
    dist = np.abs(np.arange(n) - mid)
    for p in np.linspace(0.2, 3.0, 15):
        cand = (dist + 1e-9) ** p
        yield cand, f"dist_pow p={p:.2f}"

    # 7. Exponential of distance
    for a in np.linspace(0.01, 0.07, 7):
        cand = np.exp(a * dist)
        yield cand, f"exp_dist a={a:.3f}"

    # 8. Random block‑wise piecewise‑constant shapes
    for _ in range(8):
        B = random.randint(2, 6)
        lengths = np.random.dirichlet(np.ones(B)) * n
        lens = np.maximum(np.round(lengths).astype(int), 1)
        # fix rounding error
        diff = n - lens.sum()
        while diff != 0:
            idx = random.randint(0, B - 1)
            if diff > 0:
                lens[idx] += 1
                diff -= 1
            else:
                if lens[idx] > 1:
                    lens[idx] -= 1
                    diff += 1
        heights = np.random.rand(B) + 0.1
        seq = np.repeat(heights, lens)[:n]
        yield seq, f"rand_blocks B={B}"

    # 9. Previous global best (if any)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: float = 1000.0,
                     **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget (default
    1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # a tiny safety margin

    # ------------------------------------------------------------------
    # Choose length
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        n = len(globals()["height_sequence_1"])
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
    else:
        n = 2000
        init = np.full(n, 1.0)   # temporary, will be normalised later

    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Phase 0 – initialise a feasible point (uniform if nothing better)
    # ------------------------------------------------------------------
    best_seq = simplex_projection(init, target_sum)
    best_max = fast_score(best_seq)
    print(f"[Init] length={n}, initial max conv = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – scan analytic families
    # ------------------------------------------------------------------
    print("[Phase 1] scanning analytic families")
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= deadline - 10.0:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        cur_max = fast_score(cand)
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – massive random Dirichlet sampling
    # ------------------------------------------------------------------
    print("[Phase 2] random Dirichlet sampling")
    samples = 0
    while time.time() < deadline - 30.0:
        # concentration parameter sampled log‑uniformly
        alpha = 10 ** random.uniform(-2.0, 1.0)   # 0.01 … 10
        # Dirichlet via Gamma draws
        draws = np.random.gamma(alpha, 1.0, size=n)
        if draws.sum() == 0:
            continue
        cand = draws / draws.sum() * target_sum
        cur_max = fast_score(cand)
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[Dirichlet α={alpha:.3f}] new best max = {best_max:.6f}")
        samples += 1
        # every few thousand samples run a quick gradient refinement
        if samples % 5000 == 0 and time.time() < deadline - 25.0:
            refined, refined_max = adam_descent(best_seq, target_sum,
                                                deadline - 5.0,
                                                max_iters=20000,
                                                beta_end=2e4,
                                                lr0=0.8)
            if refined_max < best_max - 1e-12:
                best_max = refined_max
                best_seq = refined.copy()
                print(f"[Refine after sampling] new best max = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – long gradient descent from the current best
    # ------------------------------------------------------------------
    print("[Phase 3] long Adam‑style gradient descent")
    if time.time() < deadline - 20.0:
        gd_deadline = deadline - 10.0
        refined_seq, refined_max = adam_descent(best_seq, target_sum,
                                                gd_deadline,
                                                max_iters=120000,
                                                beta_end=5e4,
                                                lr0=1.0)
        if refined_max < best_max - 1e-12:
            best_max = refined_max
            best_seq = refined_seq.copy()
            print(f"[GD] new best max = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – LP‑based Frank‑Wolfe style refinement
    # ------------------------------------------------------------------
    print("[Phase 4] LP refinement")
    if time.time() < deadline - 8.0:
        lp_deadline = deadline - 5.0
        refined_seq, refined_max = lp_refine(best_seq, target_sum,
                                             lp_deadline,
                                             max_steps=3, t=0.4)
        if refined_max < best_max - 1e-12:
            best_max = refined_max
            best_seq = refined_seq.copy()
            print(f"[LP] new best max = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 5 – cheap hill‑climber for the final polish
    # ------------------------------------------------------------------
    print("[Phase 5] hill climbing")
    if time.time() < deadline - 2.0:
        best_seq = hill_climb(best_seq, target_sum, deadline)
        best_max = fast_score(best_seq)

    # ------------------------------------------------------------------
    # Final safety projection & evaluation
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    best_seq = np.clip(best_seq, 0.0, 1000.0)

    try:
        true_score = evaluate_sequence(best_seq.tolist())
    except Exception as e:
        true_score = None
        print("Warning: evaluate_sequence raised:", e)

    print(
        f"\nSearch finished – best fast max = {best_max:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {n}"
    )

    # expose for possible reuse in later runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()