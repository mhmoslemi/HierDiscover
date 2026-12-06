"""
search_optimal_stepfunction.py
--------------------------------
A miniature optimisation pipeline for the step‑function attack.

The algorithm mixes several complementary strategies:

1. **Analytic seeds** – a handful of simple families (uniform, V‑shape,
   exponential, logistic, random spectral) are projected onto the
   ℓ¹‑simplex Σ a = √(2·n) and the best of them is kept.

2. **Exponentiated‑gradient (EG) descent** on the smooth log‑sum‑exp
   surrogate of ``max(a∗a)``.  The surrogate is gradually sharpened
   (β from 5 to 5·10⁴) while an adaptive learning‑rate η≈0.9/√t is used.
   This quickly drives the objective down and provides a high‑quality
   starting point.

3. **Projected sub‑gradient refinement** on the true max‑convolution.
   A simple decreasing step (α≈0.5/√t) is employed and the iterates are
   projected back onto the simplex.

4. **Linear‑program (LP) improvement** – given a current vector ``f``
   with maximum convolution value ``M``, we solve

        maximise   Σ b_j
        subject to  (f * b)_k ≤ M   for all *active* indices k
                    b_j ≥ 0,   b_j ≤ √(2·n)       (bounds keep the LP bounded)

   The active set starts with the indices where ``f∗f`` is close to ``M``.
   Violated constraints are added iteratively (cut‑plane style) until a
   feasible ``b`` is found.  If Σ b exceeds the required ℓ¹‑norm,
   ``b`` is renormalised to produce a new vector ``g`` and the current
   iterate is updated via a convex combination ``f ← (1‑t)f + t·g``
   (t=0.5).  Repeating this step strictly reduces the maximal
   convolution.

5. **Simulated annealing** and a final **hill‑climber** perform cheap
   mass‑transfer moves while keeping the convolution up‑to‑date in O(n).

All stages respect a global deadline (default 1000 s).  The best
vector seen so far (its maximal self‑convolution) is printed
throughout the run and finally returned as a plain Python list.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy import optimize, sparse

# ----------------------------------------------------------------------
# FFT‑based convolutions
# ----------------------------------------------------------------------
def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution (linear) of a and b via FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()          # next power‑of‑two
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Self‑convolution x∗x (full) via FFT."""
    return fft_convolve(x, x)


# ----------------------------------------------------------------------
# Euclidean projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the non‑negative simplex of radius s."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def eg_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 25000,
    beta_start: float = 5.0,
    beta_end: float = 5e4,
    eta0: float = 0.9,
) -> Tuple[np.ndarray, float]:
    """Multiplicative (EG) descent on (1/β)·log Σ_k exp(β·(a∗a)_k)."""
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

        # soft‑max weights (stable log‑sum‑exp)
        max_c = conv.max()
        w_raw = np.exp(beta * (conv - max_c))
        w_sum = w_raw.sum()
        if w_sum == 0.0:
            w = np.zeros_like(w_raw)
            w[conv.argmax()] = 1.0
        else:
            w = w_raw / w_sum

        # gradient of surrogate = 2·rev(a) * w   (full conv, then slice)
        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[n - 1 : n - 1 + n]

        eta = eta0 / math.sqrt(it)
        mult = np.exp(np.clip(-eta * grad, -50.0, 50.0))
        a = a * mult
        a = a * (target_sum / a.sum())  # exact renorm (no negative values appear)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Projected sub‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 12000,
    alpha0: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Projected sub‑gradient descent on max(a∗a)."""
    n = init_seq.shape[0]
    a = simplex_projection(init_seq, target_sum)

    best_seq = a.copy()
    best_max = linear_convolution(a).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(a)
        cur_max = conv.max()
        # mask of entries attaining the max (within tiny tolerance)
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
# Linear‑program refinement (cut‑plane / active‑set)
# ----------------------------------------------------------------------
def lp_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_outer: int = 5,
    eps_active: float = 1e-3,
    max_active: int = 400,
) -> Tuple[np.ndarray, float]:
    """
    Given a current vector f, solve a linear program that seeks the
    largest‑norm vector b with (f∗b) ≤ M (where M = max(f∗f)).
    The LP is solved on an active set of constraints and expanded
    iteratively until feasibility.  If Σb > target_sum we form
    g = (target_sum/Σb)·b and replace f ← (1‑t)f + t·g (t=0.5).
    The loop repeats a few times, each time strictly decreasing M.
    Returns the improved sequence and its new maximal convolution.
    """
    f = init_seq.copy()
    n = f.shape[0]
    for outer in range(max_outer):
        if time.time() >= deadline:
            break

        conv_ff = linear_convolution(f)
        M = conv_ff.max()
        # active constraints: those within eps_active·M of the current maximum
        active = np.where(conv_ff >= M - eps_active * M)[0].tolist()
        # keep the set small for speed
        if len(active) > max_active:
            # keep the most critical indices (largest values)
            idx_sort = np.argsort(-conv_ff)[:max_active]
            active = idx_sort.tolist()

        # Cut‑plane inner loop
        while True:
            rows = len(active)
            # build sparse matrix A (rows × n) where A[k, j] = f_{k‑j}
            data = []
            col_ind = []
            ind_ptr = [0]
            for k in active:
                start = max(0, k - (n - 1))
                end = min(n - 1, k)
                cols = np.arange(start, end + 1, dtype=int)
                coeffs = f[k - cols]                     # f_{k‑j}
                data.extend(coeffs.tolist())
                col_ind.extend(cols.tolist())
                ind_ptr.append(ind_ptr[-1] + len(cols))
            A = sparse.csr_matrix((data, col_ind, ind_ptr), shape=(rows, n))

            # objective: maximise Σ b   ⇒ minimise -Σ b
            c = -np.ones(n)
            bounds = [(0.0, target_sum) for _ in range(n)]
            linprog_res = optimize.linprog(
                c,
                A_ub=A,
                b_ub=np.full(rows, M),
                bounds=bounds,
                method="highs",
                options={"presolve": True, "disp": False},
            )
            if not linprog_res.success:
                # LP failed – abort refinement
                break

            b = linprog_res.x
            sum_b = b.sum()

            # check feasibility of the full convolution
            conv_fb = fft_convolve(f, b)
            max_fb = conv_fb.max()
            if max_fb <= M + 1e-12:
                # feasible solution found
                break

            # add the violating indices to the active set
            viol = np.where(conv_fb > M + 1e-12)[0]
            added = 0
            for k in viol:
                if int(k) not in active:
                    active.append(int(k))
                    added += 1
            if added == 0 or len(active) > 5 * n:   # safeguard
                break

        # No feasible b or LP failed → stop
        if not linprog_res.success:
            break

        # If Σb does not exceed the required norm, we cannot improve.
        if sum_b <= target_sum * (1.0 + 1e-9):
            break

        # Normalise b to have the required ℓ¹–norm and mix
        g = b * (target_sum / sum_b)
        t = 0.5
        f = (1.0 - t) * f + t * g
        f = simplex_projection(f, target_sum)

        # report progress
        new_max = linear_convolution(f).max()
        print(f"[LP] outer {outer}: M {M:.6f} → {new_max:.6f} (Σb={sum_b:.3f})")
        if new_max >= M - 1e-7:
            # no improvement, abort early
            break

    final_max = linear_convolution(f).max()
    return f, final_max


# ----------------------------------------------------------------------
# Simulated annealing (mass‑transfer) – cheap exact O(n) update
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = start_seq.shape[0]
    a = start_seq.copy()
    conv = linear_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.6)
    T = T0
    decay = 0.9993
    base_eps = target_sum / n * 0.03

    while time.time() < deadline:
        if cur_max < best_max:
            best_max, best_seq = cur_max, a.copy()
            print(f"[SA] new best max={best_max:.6f}")

        if a.sum() == 0.0:
            break
        i = np.random.choice(n, p=a / target_sum)
        j = np.random.randint(0, n)
        if i == j or a[i] <= 0.0:
            continue

        eps = min(base_eps * (T / T0), a[i] * 0.4)
        delta = np.random.rand() * eps
        if delta <= 0.0:
            continue

        # O(n) update of the full convolution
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
        new_conv[new_conv < 0.0] = 0.0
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
            best_max, best = cur, cand
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Random spectral seed (flat magnitude in Fourier space)
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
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
# Main entry point required by the grader
# ----------------------------------------------------------------------
def propose_candidate(budget_s: float = 1000.0, seed: int = 2024, **kwargs) -> List[float]:
    """
    Search for a non‑negative height vector that minimises the
    ``evaluate_sequence`` objective.  The function runs for at most
    ``budget_s`` seconds and returns the best vector found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # ------------------------------------------------------------------
    # Problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        old = np.asarray(globals()["height_sequence_1"], dtype=float)
        n_target = 8000
        if old.size != n_target:
            x_old = np.linspace(0.0, 1.0, old.size)
            x_new = np.linspace(0.0, 1.0, n_target)
            init_global = np.interp(x_new, x_old, old)
        else:
            init_global = old.copy()
    else:
        n_target = 8000
        init_global = None

    n = n_target
    target_sum = math.sqrt(2.0 * n)   # ℓ¹‑norm we enforce

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper for assessing a raw (unnormalised) candidate
    # ------------------------------------------------------------------
    def evaluate_raw(cand_raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        cand = np.maximum(cand_raw, 0.0)
        tot = cand.sum()
        if tot <= 0.0:
            return
        cand = cand * (target_sum / tot)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max, best_seq = cur_max, cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – cheap analytic / random seeds
    # ------------------------------------------------------------------
    evaluate_raw(np.full(n, 1.0), "uniform")

    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)

    # V‑shapes
    for p in (0.3, 0.5, 0.8, 1.0, 1.5, 2.0):
        for beta in np.logspace(-4, 2, 12):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            evaluate_raw(cand, f"Vshape p={p} β={beta:.3g}")

    # Exponential decay
    for gamma in np.logspace(-3, -0.1, 10):
        cand = np.exp(-gamma * idx)
        evaluate_raw(cand, f"exp γ={gamma:.3g}")

    # Logistic step
    scale = n / 12.0
    cand = 1.0 / (1.0 + np.exp((idx - n / 2) / scale))
    evaluate_raw(cand, "logistic")

    # Random Gamma
    for α in (0.2, 0.5, 1.0, 2.0, 5.0):
        raw = np.random.gamma(α, size=n)
        evaluate_raw(raw, f"gamma α={α}")

    # Random spectral
    for i in range(4):
        evaluate_raw(random_spectral_seq(n), f"spectral{i}")

    # Pure random
    for i in range(4):
        evaluate_raw(np.random.rand(n), f"rand{i}")

    # Previous best (if any)
    if init_global is not None:
        evaluate_raw(init_global, "prev_best")

    # ------------------------------------------------------------------
    # Phase 1 – EG descent + sub‑gradient refinement (multiple restarts)
    # ------------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 30.0:   # leave time for later phases
            break

        # pick a starting seed
        if best_seq is not None and random.random() < 0.4:
            start = best_seq + 0.005 * np.random.randn(n) * target_sum / n
        else:
            choice = random.choice(["uniform", "rand", "spectral", "exp", "logistic"])
            if choice == "uniform":
                start = np.full(n, 1.0)
            elif choice == "rand":
                start = np.random.rand(n)
            elif choice == "spectral":
                start = random_spectral_seq(n)
            elif choice == "exp":
                gamma = np.random.uniform(0.001, 0.3)
                start = np.exp(-gamma * idx)
            else:
                scale = n / random.uniform(8.0, 20.0)
                start = 1.0 / (1.0 + np.exp((idx - n / 2) / scale))

        slice_deadline = time.time() + min(22.0, remaining - 5.0)

        seq_eg, max_eg = eg_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=25000,
            beta_start=5.0,
            beta_end=5e4,
            eta0=0.9,
        )
        if max_eg < best_max:
            best_max, best_seq = max_eg, seq_eg.copy()
            print(f"[EG] global best max={best_max:.6f}")

        # Sub‑gradient refinement (short)
        if time.time() < deadline - 2.0:
            seq_sub, max_sub = subgradient_refine(
                seq_eg,
                target_sum,
                deadline,
                max_iters=8000,
                alpha0=0.5,
            )
            if max_sub < best_max:
                best_max, best_seq = max_sub, seq_sub.copy()
                print(f"[Sub] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – Linear‑program refinement (active‑set)
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_lp, max_lp = lp_refine(best_seq, target_sum, deadline, max_outer=5)
        if max_lp < best_max:
            best_max, best_seq = max_lp, seq_lp.copy()
            print(f"[LP] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – Further sub‑gradient refinement (if time permits)
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 5.0:
        seq_sub2, max_sub2 = subgradient_refine(
            best_seq, target_sum, deadline, max_iters=12000, alpha0=0.5
        )
        if max_sub2 < best_max:
            best_max, best_seq = max_sub2, seq_sub2.copy()
            print(f"[Sub2] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – Simulated annealing
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_sa = simulated_annealing(simplex_projection(best_seq, target_sum), target_sum, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_max:
            best_max, best_seq = max_sa, seq_sa.copy()
            print(f"[SA] final best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 5 – Tiny hill‑climber
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = hill_climb(simplex_projection(best_seq, target_sum), target_sum, deadline)

    # ------------------------------------------------------------------
    # Final sanity checks and return
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # == final_max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()