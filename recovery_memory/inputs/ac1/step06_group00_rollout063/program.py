"""
Improved step‑function optimiser.

The algorithm works in four stages for a given length n:

1. Scan a wide collection of analytic families (uniform, exponentials,
   power‑laws, blocks, U‑shapes, sine, random draws) and keep the best
   candidate after projecting onto the ℓ₁‑simplex Σa_i = √(2 n).

2. Repeatedly run projected momentum gradient descent on the
   log‑sum‑exp surrogate of the self‑convolution (β grows from 5 to 20000).
   This smoothes the max‑operator and yields strong local improvement.

3. Perform a few LP‑based refinement steps inspired by the classic
   alternating‑LP scheme: for the current max M solve
       maximise Σ b_j  subject to  f * b ≤ M,  b ≥ 0
   (the convolution matrix is built as a sparse Toeplitz matrix).
   Scale the LP solution to the required ℓ₁‑norm and move a fraction of the
   mass toward it.  Symmetrisation is applied after each move.

4. Finish with a cheap hill‑climber that transfers a tiny amount of mass
   between random positions.

All phases respect the overall time budget (default 1000 s) and the final
sequence is projected onto the evaluator’s clipping box.  The routine
stores the best sequence in the global name ``height_sequence_1`` so that
later runs can reuse it.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags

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
        theta = cssv[rho] / (rho + 1.0)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast linear convolution using real FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast score (max convolution) – the quantity we minimise after normalising
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max convolution value when the ℓ₁‑norm of seq equals √(2n)."""
    if seq.size == 0:
        return np.inf
    s = seq.sum()
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Surrogate gradient (log‑sum‑exp) – used in gradient descent
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Compute ∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using a single convolution.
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
    rev = a[::-1]
    m = 2 * n
    fw = np.fft.rfft(w, n=m)
    frev = np.fft.rfft(rev, n=m)
    tmp = np.fft.irfft(fw * frev, n=m)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected momentum gradient descent on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 150000,
    beta_start: float = 5.0,
    beta_end: float = 20000.0,
    alpha0: float = 0.8,
    mu: float = 0.92,
):
    """Run projected gradient descent on the smoothed max‑convolution."""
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

        # exponential β schedule
        t = it / max_iters
        beta = beta_start * (beta_end / beta_start) ** t

        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()          # keep total mass unchanged
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it + 1.0)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter if we seem stuck
        if it % 600 == 0 and it - last_improve > 2000:
            eps = 0.0008 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:6d} – injected jitter")
    return best_seq, best_max


# ----------------------------------------------------------------------
# Linear‑programming based refinement (alternating‑LP idea)
# ----------------------------------------------------------------------
def lp_refinement(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_steps: int = 25,
    t_initial: float = 0.30,
) -> np.ndarray:
    """
    Perform a few LP‑based refinement steps.
    Each step solves   maximise Σ b_j  s.t.  seq * b ≤ M,  b ≥ 0,
    rescales the LP solution to the required ℓ₁‑norm and moves a fraction
    of the mass toward it.  Symmetrisation is applied after each move.
    """
    n = seq.shape[0]
    best_seq = seq.copy()
    best_val = fast_score(best_seq)

    for step in range(max_steps):
        if time.time() >= deadline:
            break

        conv = linear_convolution(seq)
        M = conv.max()

        # Build the (2n‑1)×n convolution matrix as a sparse Toeplitz matrix.
        # Each diagonal k (k = 0..n‑1) is filled with the constant seq[k].
        diag_data = [np.full(n, seq[k]) for k in range(n)]
        A = diags(diag_data, offsets=range(n), shape=(2 * n - 1, n), format="csr")

        max_f = np.max(seq)
        if max_f < 1e-12:
            max_f = 1e-12
        ub = M / max_f
        bounds = [(0.0, ub) for _ in range(n)]

        # maximise sum(b)  ⇔ minimise -sum(b)
        obj = -np.ones(n)

        res = linprog(
            obj,
            A_ub=A,
            b_ub=np.full(2 * n - 1, M),
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            print("[LP] linprog failed:", res.message)
            break

        b = res.x
        sum_b = b.sum()
        if sum_b <= 0.0:
            break

        # Scale to the required ℓ₁‑norm and symmetrise
        g = b * (target_sum / sum_b)
        g = (g + g[::-1]) * 0.5
        g = simplex_projection(g, target_sum)

        # Try a few step‑sizes and keep the best improvement
        improved = False
        best_local_seq = seq
        best_local_max = M
        for t in (t_initial, t_initial * 0.6, t_initial * 0.3, 0.10, 0.05):
            cand = (1.0 - t) * seq + t * g
            cand = simplex_projection(cand, target_sum)
            cand_max = linear_convolution(cand).max()
            if cand_max < best_local_max - 1e-12:
                best_local_max = cand_max
                best_local_seq = cand
                improved = True

        if not improved:
            break

        seq = best_local_seq
        if best_local_max < best_val - 1e-12:
            best_val = best_local_max
            best_seq = seq.copy()
            print(f"[LP] step {step+1:2d} – new best max = {best_val:.6f}")

    return best_seq


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill climbing on the current best sequence."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue
        eps = min(0.001 * target_sum / n, 0.5 * best_seq[i])
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand_max = linear_convolution(cand).max()
        if cand_max < best_max - 1e-12:
            best_max = cand_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Analytic families (extended) used for the initial scan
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

    # 8. Symmetric exponential tails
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
    for _ in range(8):
        yield np.random.rand(n), f"rand{_}"
    for alpha in [0.2, 0.5, 1.0, 2.0]:
        yield np.random.gamma(alpha, size=n), f"gamma α={alpha}"

    # 11. Use the previously found global best of the same length
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Optimisation for a single length n
# ----------------------------------------------------------------------
def search_length_n(n: int, overall_deadline: float):
    """Return a near‑optimal sequence of length n within the allotted time."""
    target_sum = math.sqrt(2.0 * n)
    best_seq = None
    best_val = np.inf

    # ---- Phase 1 : scan analytic families ---------------------------------
    print(f"[Phase 1] scanning families for n={n}")
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= overall_deadline - 8.0:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        score = fast_score(cand)
        if score < best_val - 1e-12:
            best_val = score
            best_seq = cand.copy()
            print(f"[{label}] new best fast score = {score:.6f}")

    # ---- Phase 2 : projected gradient descent -----------------------------
    print("[Phase 2] projected gradient descent")
    while time.time() < overall_deadline - 12.0:
        slice_deadline = time.time() + min(25.0, overall_deadline - time.time() - 12.0)

        # Choose a start point: noisy copy of current best or fresh random draw
        if best_seq is not None and random.random() < 0.5:
            start = best_seq + 0.04 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.2, 0.5, 1.0, 1.5, 2.5])
            start = np.random.gamma(shape, size=n)

        local_seq, _ = gradient_descent(
            init_seq=start,
            target_sum=target_sum,
            deadline=slice_deadline,
            max_iters=120000,
            beta_start=5.0,
            beta_end=20000.0,
            alpha0=0.8,
            mu=0.92,
        )
        local_score = fast_score(local_seq)
        if local_score < best_val - 1e-12:
            best_val = local_score
            best_seq = local_seq.copy()
            print(f"[GD] improved best fast score = {best_val:.6f}")

        # deterministic descending sort often helps flatten the convolution
        sorted_desc = np.sort(local_seq)[::-1]
        sorted_score = fast_score(sorted_desc)
        if sorted_score < best_val - 1e-12:
            best_val = sorted_score
            best_seq = sorted_desc.copy()
            print(f"[GD‑sorted] improved best fast score = {best_val:.6f}")

    # ---- Phase 3 : LP‑based refinement ------------------------------------
    print("[Phase 3] linear‑programming refinement")
    if best_seq is not None:
        lp_deadline = overall_deadline - 6.0
        best_seq = lp_refinement(best_seq, target_sum, lp_deadline, max_steps=30, t_initial=0.30)
        best_val = fast_score(best_seq)

    # ---- Phase 4 : cheap hill‑climbing ------------------------------------
    print("[Phase 4] hill climbing")
    if best_seq is not None:
        best_seq = hill_climb(best_seq, target_sum, overall_deadline)
        best_val = fast_score(best_seq)

    return best_seq.tolist(), best_val


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises evaluate_sequence.
    The routine respects the given time budget (default 1000 s) and returns the best.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.4   # safety margin

    # ------------------------------------------------------------------
    # Determine the primary length to optimise.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        n_start = len(height_sequence_1)
        init_seq = np.asarray(height_sequence_1, dtype=float)
    else:
        n_start = 2500
        init_seq = None

    best_seq = None
    best_score = np.inf

    # ---- First pass: optimise the current length ------------------------
    print(f"\n=== Optimising length n = {n_start} ===")
    seq, score = search_length_n(n_start, deadline)
    if score < best_score:
        best_score = score
        best_seq = seq
        print(f"[Overall] best after length {n_start} = {best_score:.6f}")

    # ---- Second pass (if time permits): try a slightly larger length ----
    remaining = deadline - time.time()
    if remaining > 250.0:
        n2 = n_start + 300
        print(f"\n=== Trying larger length n = {n2} ===")
        seq2, score2 = search_length_n(n2, deadline)
        if score2 < best_score:
            best_score = score2
            best_seq = seq2
            print(f"[Overall] best after length {n2} = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection and reporting
    # ------------------------------------------------------------------
    if best_seq is not None:
        n_final = len(best_seq)
        target_sum = math.sqrt(2.0 * n_final)
        best_arr = np.asarray(best_seq, dtype=float)
        best_arr = simplex_projection(best_arr, target_sum)
        best_arr = np.clip(best_arr, 0.0, 1000.0)

        # True evaluation (includes the evaluator's internal clipping)
        try:
            true_score = evaluate_sequence(best_arr.tolist())
        except Exception as e:
            true_score = None
            print("Warning: evaluate_sequence raised an exception:", e)

        print(
            f"\nSearch finished – best fast score = {best_score:.6f} – "
            f"true evaluate_sequence score = {true_score} – length = {n_final}"
        )
        globals()["height_sequence_1"] = best_arr.tolist()
        return best_arr.tolist()

    # Should never happen
    raise RuntimeError("No feasible sequence found within the time budget.")