"""
Search for a non‑negative step‑function that minimizes the provided
evaluate_sequence() objective.

Algorithm
---------

* Enumerate a rich set of analytic families (uniform, exponential,
  power‑law, V‑shape, piecewise‑constant, linear ramp, etc.) for a few
  candidate lengths n (default 1800‑2800).  Fast evaluation
  (2·n·max(conv)/(sum²)) is scale‑invariant, so candidates are used as‑is.

* Keep the best few candidates and refine each of them with an
  *linear‑programming* step:  for a fixed vector f we solve
      max Σ g_j  s.t.  g ≥ 0  and  (f ∗ g)[k] ≤ M  (M = max(f∗f)).
  This LP (variables = g, constraints = 2·n‑1) finds a new direction that
  pushes as much mass as possible without increasing the current worst
  convolution.  The solution g is rescaled to the target sum and mixed
  with f (f ← (1‑t)·f + t·g, t≈0.2).  Repeating a handful of times yields a
  strict decrease of M.

* After the LP phase we run a few iterations of projected gradient descent
  on a smooth log‑sum‑exp surrogate of the max‑convolution (the same
  surrogate as the reference implementation).  This removes the remaining
  “raggedness’’ of the LP solution.

* Finally a cheap hill‑climber performs tiny mass transfers between two
  positions while staying on the simplex.

All steps respect a global 1000 s budget; the best sequence found is
projected onto the simplex and returned.  The true objective value is
computed with evaluate_sequence() only at the very end.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog
import scipy.sparse as sp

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
# Fast convolution using FFT (real, length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast evaluation (scale‑invariant) used during the search.
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return 2·n·max(a*a)/(sum(a)²) for a non‑negative vector."""
    n = seq.size
    if n == 0:
        return np.inf
    sum_a = np.sum(seq)
    if sum_a <= 0.0:
        return np.inf
    conv = linear_convolution(seq)
    max_b = conv.max()
    return 2.0 * n * max_b / (sum_a * sum_a)


# ----------------------------------------------------------------------
# Build the (2n‑1) × n matrix that maps g → f∗g (linear convolution).
# ----------------------------------------------------------------------
def conv_matrix(f: np.ndarray) -> sp.csr_matrix:
    """Return sparse matrix A such that A @ g == linear_convolution(f*g)."""
    n = f.size
    A = sp.lil_matrix((2 * n - 1, n), dtype=float)
    for i in range(n):
        A[i : i + n, i] = f[i]          # column i contributes f[i] on a diagonal strip
    return A.tocsr()


# ----------------------------------------------------------------------
# Linear‑programming refinement (maximise Σg under the convolution bound).
# ----------------------------------------------------------------------
def lp_refine(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_outer_iters: int = 12,
    mix_coeff: float = 0.2,
) -> Tuple[np.ndarray, float]:
    """
    Perform a few LP steps starting from ``seq``.
    Returns the refined sequence and the corresponding max‑convolution value.
    """
    f = simplex_projection(seq.astype(float), target_sum)
    best_f = f.copy()
    best_max = linear_convolution(f).max()

    n = f.size
    for it in range(max_outer_iters):
        if time.time() >= deadline - 1.0:
            break

        # Build constraint matrix for (f ∗ g) ≤ best_max
        A = conv_matrix(f)
        b = np.full(2 * n - 1, best_max, dtype=float)

        # Linear program: maximise Σ g_i   → minimise -Σ g_i
        c = -np.ones(n, dtype=float)
        res = linprog(
            c=c,
            A_ub=A,
            b_ub=b,
            bounds=[(0.0, None)] * n,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            # LP failed – abort the refinement loop
            print("[LP] failed:", res.message)
            break

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 <= 1e-12:
            break

        # Rescale to the target sum and mix with the current vector
        g = g0 * (target_sum / sum_g0)
        f = (1.0 - mix_coeff) * f + mix_coeff * g
        f = np.maximum(f, 0.0)
        f = simplex_projection(f, target_sum)

        cur_max = linear_convolution(f).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_f = f.copy()
        else:
            # No improvement – stop early
            break

    return best_f, best_max


# ----------------------------------------------------------------------
# Gradient descent on the smooth log‑sum‑exp surrogate.
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using a single convolution."""
    n = a.size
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
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 15000,
    beta_start: float = 5.0,
    beta_end: float = 1500.0,
    alpha0: float = 0.6,
    mu: float = 0.9,
):
    """Projected gradient descent on the log‑sum‑exp surrogate."""
    n = init_seq.size
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    conv = linear_convolution(seq)
    best_max = conv.max()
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

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()                      # keep sum unchanged
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

        # occasional jitter if stuck
        if it % 500 == 0 and it - last_improve > 2000:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:6d} – injected jitter")
    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple hill‑climber on the simplex.
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill climbing on the current best sequence."""
    n = seq.size
    best_seq = seq.copy()
    best_conv = linear_convolution(best_seq)
    best_max = best_conv.max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Generate a rich collection of candidate families for a given length n.
# ----------------------------------------------------------------------
def generate_families_extended(n: int, target_sum: float):
    """Yield (candidate_vector, label) pairs with many parameter sweeps."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential decreasing – dense sweep of r
    for r in np.linspace(0.90, 0.9999, 120):
        yield np.power(r, np.arange(n)), f"exp_dec r={r:.5f}"
        yield np.power(r, np.arange(n)[::-1]), f"exp_inc r={r:.5f}"

    # 3. Power‑law decreasing / increasing
    for p in np.linspace(0.5, 4.0, 30):
        y = 1.0 / np.power(np.arange(1, n + 1, dtype=float), p)
        yield y, f"pow_dec p={p:.2f}"
        yield y[::-1], f"pow_inc p={p:.2f}"

    # 4. V‑shapes a_i = 1/(1+β·i)^p
    betas = np.logspace(-3, 0.5, 20)
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * np.arange(n), p)
            yield cand, f"Vleft p={p} β={beta:.4f}"

    # 5. Piecewise constant (large block at the beginning)
    outer_fracs = np.linspace(0.002, 0.05, 12)      # finer sweep
    outer_masses = np.linspace(0.80, 0.99, 10)     # high mass on the block
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - outer_sz
        for mass in outer_masses:
            outer_val = mass * target_sum / outer_sz
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            yield cand, f"piecewise outer={outer_sz} mass={mass:.2f}"

    # 6. Linear decreasing ramp (full support)
    for L_frac in np.linspace(0.5, 1.0, 10):
        L = int(round(L_frac * n))
        ramp = np.arange(L, 0, -1, dtype=float)
        if L < n:
            ramp = np.concatenate([ramp, np.zeros(n - L)])
        yield ramp, f"linear_ramp L={L}"

    # 7. Random draws
    for _ in range(15):
        yield np.random.rand(n), "rand_uniform"
    for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
        yield np.random.gamma(alpha, size=n), f"rand_gamma α={alpha}"

    # 8. Global previous best (if same length)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Search for the best sequence of a given length n.
# ----------------------------------------------------------------------
def search_length_n(n: int, overall_deadline: float):
    target_sum = math.sqrt(2.0 * n)
    best_seq = None
    best_val = np.inf

    # ----- Phase 1: enumeration of families -----
    candidates = []
    for cand_raw, label in generate_families_extended(n, target_sum):
        cand = np.clip(cand_raw, 0.0, 1000.0)
        candidates.append((cand, label))

    # evaluate quickly
    for cand, label in candidates:
        if time.time() >= overall_deadline - 15.0:
            break
        sc = fast_score(cand)
        if sc < best_val:
            best_val = sc
            best_seq = cand.copy()
            print(f"[n={n} {label}] fast score = {sc:.6f}")

    # keep a few top candidates for deeper optimisation
    candidates.sort(key=lambda x: fast_score(x[0]))
    top_k = min(5, len(candidates))
    top_candidates = [candidates[i][0] for i in range(top_k)]

    # ----- Phase 2: LP based refinement -----
    for idx, start_seq in enumerate(top_candidates):
        if time.time() >= overall_deadline - 10.0:
            break
        seq_lp, max_lp = lp_refine(start_seq, target_sum, overall_deadline)
        sc_lp = fast_score(seq_lp)
        if sc_lp < best_val:
            best_val = sc_lp
            best_seq = seq_lp.copy()
            print(f"[n={n} LP #{idx}] improved fast score = {sc_lp:.6f}")

        # ----- Phase 3: Gradient descent from the LP result -----
        if time.time() < overall_deadline - 5.0:
            seq_gd, max_gd = gradient_descent(
                init_seq=seq_lp,
                target_sum=target_sum,
                deadline=overall_deadline,
                max_iters=12000,
                beta_start=5.0,
                beta_end=1500.0,
                alpha0=0.6,
                mu=0.9,
            )
            sc_gd = fast_score(seq_gd)
            if sc_gd < best_val:
                best_val = sc_gd
                best_seq = seq_gd.copy()
                print(f"[n={n} GD after LP #{idx}] improved fast score = {sc_gd:.6f}")

    # ----- Phase 4: final hill‑climbing -----
    if best_seq is not None and time.time() < overall_deadline - 2.0:
        final_seq = hill_climb(best_seq, target_sum, overall_deadline)
        if final_seq is not None:
            sc_final = fast_score(final_seq)
            if sc_final < best_val:
                best_val, best_seq = sc_final, final_seq.copy()
                print(f"[n={n} HC final] improved fast score = {sc_final:.6f}")

    return best_seq, best_val


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # tiny safety margin

    # lengths to explore – start with previous best if available
    n_candidates = []
    if "height_sequence_1" in globals():
        n_prev = len(globals()["height_sequence_1"])
        n_candidates.append(n_prev)

    # a ladder of moderate lengths (larger lengths give a bigger search space)
    for n in [1800, 2000, 2200, 2500, 2800]:
        if n not in n_candidates:
            n_candidates.append(n)

    global_best_seq = None
    global_best_score = np.inf
    global_best_n = None

    for n in n_candidates:
        if time.time() >= deadline - 5.0:
            break
        print(f"\n=== Searching length n = {n} ===")
        seq_n, score_n = search_length_n(n, deadline)
        if seq_n is None:
            continue
        if score_n < global_best_score:
            global_best_score = score_n
            global_best_seq = seq_n.copy()
            global_best_n = n
            print(f"[GLOBAL] new best for n={n}: fast score = {score_n:.6f}")

    # final safety projection onto the simplex (helps avoid tiny drift)
    if global_best_seq is not None:
        target_sum = math.sqrt(2.0 * global_best_n)
        global_best_seq = simplex_projection(np.asarray(global_best_seq, dtype=float), target_sum)
        global_best_seq = np.clip(global_best_seq, 0.0, 1000.0)

    # compute the true score using the provided evaluator
    try:
        true_score = evaluate_sequence(global_best_seq.tolist())
    except Exception as exc:  # pragma: no cover
        true_score = None
        print("Evaluation error:", exc)

    print(
        f"\nSearch finished – best fast score = {global_best_score:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {global_best_n}"
    )
    return global_best_seq.tolist()