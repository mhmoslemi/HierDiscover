"""
Propose a step‑function (non‑negative vector) that minimizes
evaluate_sequence().  The algorithm builds on the previous
exponentiated‑gradient / sub‑gradient pipeline but adds a
linear‑programming refinement (maximising the total mass that can be
added without exceeding the current peak of the autocorrelation) and
runs a short line‑search to mix the LP solution with the current
vector.  Several simple analytic seeds are tried, the best
intermediate vector is improved by EG, sub‑gradient, LP‑refine,
simulated‑annealing and a tiny hill‑climber.  The routine respects
the global time budget (default 1000 s) and returns the best sequence
found.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Linear convolution (full) using real FFT – O(n log n)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# General real convolution via FFT (used for gradient computation)
# ----------------------------------------------------------------------
def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Convolution a * b (full) using real FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Euclidean projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex of non‑negative vectors with sum s."""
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
# Analytic seeds
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Spectral‑random seed with flat magnitude in Fourier domain."""
    spec_len = n // 2 + 1
    phases = np.exp(1j * np.random.uniform(0.0, 2.0 * np.pi, size=spec_len - 2))
    spec = np.empty(spec_len, dtype=complex)
    spec[0] = 0.0
    spec[1:-1] = phases
    if n % 2 == 0:
        spec[-1] = np.random.uniform(-1.0, 1.0)
    else:
        spec[-1] = 0.0
    seq = np.fft.irfft(spec, n=n)
    seq -= seq.min()
    seq = np.maximum(seq, 0.0)
    if seq.sum() == 0.0:
        seq = np.full(n, 1.0)
    return seq


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the smooth log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def eg_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 15000,
    beta_start: float = 5.0,
    beta_end: float = 50000.0,
    eta0: float = 0.9,
) -> Tuple[np.ndarray, float]:
    """Multiplicative gradient descent on fβ(a) = (1/β) log Σ exp(β·(a*a)_k)."""
    n = init_seq.shape[0]
    a = simplex_projection(init_seq, target_sum)
    best_seq = a.copy()
    best_max = linear_convolution(a).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        # soft‑max weights (stable)
        max_c = conv.max()
        w_raw = np.exp(beta * (conv - max_c))
        w_sum = w_raw.sum()
        if w_sum == 0.0:
            w = np.zeros_like(w_raw)
            w[conv.argmax()] = 1.0
        else:
            w = w_raw / w_sum

        # gradient of surrogate: 2·rev(a) * w
        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[n - 1 : n - 1 + n]

        # multiplicative update
        eta = eta0 / math.sqrt(it)
        mult = np.exp(np.clip(-eta * grad, -50.0, 50.0))
        a = a * mult

        # renorm onto simplex
        s = a.sum()
        if s <= 0.0:
            a = np.full(n, target_sum / n)
        else:
            a = a * (target_sum / s)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Exact sub‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 8000,
    alpha0: float = 0.3,
) -> Tuple[np.ndarray, float]:
    """Projected sub‑gradient descent on the true max‑convolution."""
    n = init_seq.shape[0]
    a = simplex_projection(init_seq, target_sum)

    best_seq = a.copy()
    best_max = linear_convolution(a).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(a)
        cur_max = conv.max()

        # sub‑gradient: average over indices attaining the max
        mask = (conv >= cur_max - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[n - 1 : n - 1 + n]

        step = alpha0 / math.sqrt(it)
        a_new = a - step * grad
        a_new = np.maximum(a_new, 0.0)
        a = simplex_projection(a_new, target_sum)

        cur_max = linear_convolution(a).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Simulated annealing (mass‑transfer moves) – O(n) convolution updates
# ----------------------------------------------------------------------
def simulated_annealing(
    start_seq: np.ndarray, target_sum: float, deadline: float
) -> np.ndarray:
    """Targeted SA using exact O(n) update of the full convolution."""
    n = start_seq.shape[0]
    a = start_seq.copy()
    conv = linear_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[SA] new best max={best_max:.6f}")

        if a.sum() == 0:
            break
        i = np.random.choice(n, p=a / target_sum)
        j = np.random.randint(0, n)
        if i == j or a[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), a[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        new_conv = conv.copy()
        new_conv[i : i + n] += 2.0 * delta * a
        new_conv[j : j + n] -= 2.0 * delta * a

        two_delta2 = 2.0 * delta * delta
        if 2 * i < new_conv.size:
            new_conv[2 * i] += delta * delta
        if 2 * j < new_conv.size:
            new_conv[2 * j] += delta * delta
        if i + j < new_conv.size:
            new_conv[i + j] -= two_delta2

        new_conv[new_conv < 0] = 0.0
        new_max = new_conv.max()

        accept = False
        if new_max < cur_max:
            accept = True
        else:
            prob = math.exp(-(new_max - cur_max) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            a[i] -= delta
            a[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Cheap local search – moves a tiny ε from one index to another."""
    n = seq.shape[0]
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Linear‑programming refinement
# ----------------------------------------------------------------------
def solve_lp(a: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve  max Σ b_j  s.t.  b_j ≥ 0  and  conv(a, b) ≤ M (full convolution).
    Returns the optimal b or None on failure.
    """
    n = a.shape[0]
    # Build sparse convolution matrix A (shape (2n‑1, n))
    # Each diagonal i (0 ≤ i < n) is constant a[i].
    diags = [np.full(n, a_i) for a_i in a]
    offsets = np.arange(n)                     # 0,1,…,n‑1
    A = sp.diags(diags, offsets, shape=(2 * n - 1, n), format="csr")

    b_ub = np.full(2 * n - 1, M)
    c = -np.ones(n)                            # maximise Σb → minimise –Σb
    bounds = [(0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success:
        return res.x
    return None


def lp_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_rounds: int = 3,
) -> Tuple[np.ndarray, float]:
    """
    Repeatedly solve the LP above and mix the solution with the current
    sequence (line‑search on the mixing weight).  Returns the improved
    sequence and its max‑convolution value.
    """
    seq = init_seq.copy()
    best_val = linear_convolution(seq).max()
    n = seq.shape[0]

    for _ in range(max_rounds):
        if time.time() >= deadline:
            break
        M = best_val
        b_opt = solve_lp(seq, M)
        if b_opt is None:
            break
        sum_b = b_opt.sum()
        # Scale only if it does not break the bound
        if sum_b >= target_sum:
            g = b_opt * (target_sum / sum_b)
        else:
            # keep the raw vector – mixing + projection will restore the sum
            g = b_opt

        # Simple line‑search on t∈(0,1]  (5 trial points)
        t_vals = np.linspace(0.0, 1.0, 9)[1:]          # skip t=0
        best_t = 0.0
        best_t_val = best_val
        for t in t_vals:
            cand = (1.0 - t) * seq + t * g
            cand = simplex_projection(cand, target_sum)
            cand_max = linear_convolution(cand).max()
            if cand_max < best_t_val:
                best_t_val = cand_max
                best_t = t
        if best_t == 0.0:
            break
        seq = (1.0 - best_t) * seq + best_t * g
        seq = simplex_projection(seq, target_sum)
        best_val = best_t_val

    return seq, best_val


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence().  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3          # safety margin

    # ------------------------------------------------------------------
    # Choose problem size(s).  Prefer a size close to any previously
    # discovered best, otherwise start with n≈2000 and also try a
    # moderately larger size.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n0 = prev.size
    else:
        n0 = 2000
    n1 = int(1.25 * n0)  # a larger trial size
    lengths = [n0, n1]

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to evaluate a raw candidate (projects onto required simplex)
    # ------------------------------------------------------------------
    def evaluate_raw(cand_raw: np.ndarray, label: str) -> None:
        nonlocal best_seq, best_max
        cand = np.maximum(cand_raw, 0.0)
        total = cand.sum()
        if total <= 0.0:
            return
        target = math.sqrt(2.0 * cand.shape[0])
        cand = cand * (target / total)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Main loop over chosen lengths
    # ------------------------------------------------------------------
    for n in lengths:
        if time.time() >= deadline - 5.0:
            break
        target_sum = math.sqrt(2.0 * n)

        # ---- generate a few diverse seeds ---------------------------------
        seed_vectors = []

        # a) previous best (interpolated if size differs)
        if "height_sequence_1" in globals():
            prev = np.asarray(globals()["height_sequence_1"], dtype=float)
            if prev.size == n:
                seed_vectors.append(prev)
            else:
                # linear interpolation to new size
                x_old = np.linspace(0.0, 1.0, prev.size)
                x_new = np.linspace(0.0, 1.0, n)
                seed_vectors.append(np.interp(x_new, x_old, prev))

        # b) uniform
        seed_vectors.append(np.full(n, 1.0))

        # c) spectral random
        for _ in range(2):
            seed_vectors.append(random_spectral_seq(n))

        # d) pure random
        seed_vectors.append(np.random.rand(n))

        # e) Gamma‑distributed
        for alpha in (0.3, 0.7, 1.5):
            seed_vectors.append(np.random.gamma(alpha, size=n))

        # f) simple V‑shape (more mass in the centre)
        idx = np.arange(n)
        dist = np.minimum(idx, n - 1 - idx)
        seed_vectors.append(1.0 / (1.0 + 4.0 * dist))

        # ------------------------------------------------------------------
        # Process each seed
        # ------------------------------------------------------------------
        for raw in seed_vectors:
            if time.time() >= deadline - 2.0:
                break

            # Normalise onto the target simplex
            seq = np.maximum(raw, 0.0)
            if seq.sum() == 0.0:
                seq = np.full(n, target_sum / n)
            else:
                seq = seq * (target_sum / seq.sum())

            # ---- EG descent ------------------------------------------------
            seq, cur_max = eg_descent(
                seq,
                target_sum,
                deadline,
                max_iters=20000,
                beta_start=5.0,
                beta_end=70000.0,
                eta0=0.9,
            )
            if cur_max < best_max:
                best_max = cur_max
                best_seq = seq.copy()
                print(f"[EG n={n}] new global best max={best_max:.6f}")

            # ---- Sub‑gradient refinement -----------------------------------
            seq, cur_max = subgradient_refine(
                seq,
                target_sum,
                deadline,
                max_iters=8000,
                alpha0=0.35,
            )
            if cur_max < best_max:
                best_max = cur_max
                best_seq = seq.copy()
                print(f"[Sub n={n}] new global best max={best_max:.6f}")

            # ---- LP refinement ---------------------------------------------
            if time.time() < deadline - 2.0:
                seq, cur_max = lp_refine(seq, target_sum, deadline, max_rounds=3)
                if cur_max < best_max:
                    best_max = cur_max
                    best_seq = seq.copy()
                    print(f"[LP n={n}] new global best max={best_max:.6f}")

            # ---- Simulated annealing ----------------------------------------
            if time.time() < deadline - 2.0:
                seq_sa = simulated_annealing(best_seq, target_sum, deadline)
                max_sa = linear_convolution(seq_sa).max()
                if max_sa < best_max:
                    best_max = max_sa
                    best_seq = seq_sa.copy()
                    print(f"[SA n={n}] new global best max={best_max:.6f}")

            # ---- Tiny hill‑climber -----------------------------------------
            if time.time() < deadline - 1.0:
                seq_hc = hill_climb(best_seq, target_sum, deadline)
                max_hc = linear_convolution(seq_hc).max()
                if max_hc < best_max:
                    best_max = max_hc
                    best_seq = seq_hc.copy()
                    print(f"[HC n={n}] new global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Final cleanup and return
    # ------------------------------------------------------------------
    if best_seq is None:
        # safety net – uniform vector of some reasonable size
        n = 2000
        best_seq = np.full(n, 1.0)
        best_seq = simplex_projection(best_seq, math.sqrt(2.0 * n))

    final_n = best_seq.shape[0]
    final_target = math.sqrt(2.0 * final_n)
    best_seq = simplex_projection(best_seq, final_target)

    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * final_n * final_max / (final_target ** 2)   # equals final_max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={final_n}"
    )
    return best_seq.tolist()