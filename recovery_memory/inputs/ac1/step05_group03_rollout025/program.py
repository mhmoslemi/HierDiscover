"""
A mixed optimisation for the self‑convolution max‑norm problem.

The routine combines:
* cheap analytic/random seeds,
* projected exponentiated‑gradient descent on the log‑sum‑exp surrogate,
* a small exact sub‑gradient polish,
* a *linear‑program* based “partner‑vector” step (the method from the
  reference paper), and
* final simulated‑annealing + hill‑climbing refinements.

All work is performed on the simplex Σ a_i = √(2·n) with a_i ≥ 0,
which is exactly the normalisation required by ``evaluate_sequence``.
The LP step is the main novelty over the previous state‑of‑the‑art
search and typically yields a few‑thousandths improvement in the max
convolution value.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np

# optional SciPy – used only for the LP improvement step
try:
    from scipy.optimize import linprog
except Exception:  # pragma: no cover
    linprog = None

# ----------------------------------------------------------------------
# Fast linear convolution (full) using real FFT – O(n log n)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Convolution a * b (full) – used for gradient computation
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
    """Project v onto the simplex of non‑negative entries with sum s."""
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
# Exponentiated‑gradient descent on the log‑sum‑exp surrogate of max(conv)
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
    """Multiplicative gradient descent on the smooth surrogate."""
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

        # β schedule – slowly sharpen the surrogate
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        # soft‑max weights (stable)
        max_c = cur_max
        w_raw = np.exp(beta * (conv - max_c))
        w_sum = w_raw.sum()
        if w_sum == 0.0:
            w = np.zeros_like(w_raw)
            w[conv.argmax()] = 1.0
        else:
            w = w_raw / w_sum

        # gradient of the surrogate: 2·rev(a) * w
        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[a.shape[0] - 1 : a.shape[0] - 1 + a.shape[0]]

        # multiplicative update, clipped to avoid overflow/under‑flow
        eta = eta0 / math.sqrt(it)
        mult = np.exp(np.clip(-eta * grad, -50.0, 50.0))
        a = a * mult

        # renormalise onto the simplex
        s = a.sum()
        if s <= 0.0:
            a = np.full_like(a, target_sum / a.shape[0])
        else:
            a = a * (target_sum / s)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Exact non‑smooth sub‑gradient refinement (max(conv) surrogate)
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 6000,
    alpha0: float = 0.35,
) -> Tuple[np.ndarray, float]:
    """Projected sub‑gradient descent on the true max‑convolution."""
    a = simplex_projection(init_seq, target_sum)

    best_seq = a.copy()
    best_max = linear_convolution(a).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(a)
        cur_max = conv.max()

        # sub‑gradient: average over all maximisers
        mask = (conv >= cur_max - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = a[::-1]
        grad = 2.0 * fft_convolve(rev, w)[a.shape[0] - 1 : a.shape[0] - 1 + a.shape[0]]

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
# Simulated annealing with O(n) convolution updates (mass transfer)
# ----------------------------------------------------------------------
def simulated_annealing(
    start_seq: np.ndarray, target_sum: float, deadline: float
) -> np.ndarray:
    """Targeted mass‑transfer SA (same update formula as the reference)."""
    n = start_seq.shape[0]
    a = start_seq.copy()
    conv = linear_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max

    # initialise temperature from how far we are above the trivial bound = 1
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
        i = np.random.choice(n, p=a / target_sum)  # donor weighted by mass
        j = np.random.randint(0, n)               # random receiver
        if i == j or a[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), a[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        # O(n) update of the full convolution
        new_conv = conv.copy()
        new_conv[i : i + n] += 2.0 * delta * a
        new_conv[j : j + n] -= 2.0 * delta * a

        # quadratic terms Δ²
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
    """Final cheap local search – moves a tiny ε from one index to another."""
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
# Random “spectral” seed (flat magnitude in Fourier space)
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Create a non‑negative vector whose DFT has (approximately) constant magnitude."""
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
# Linear‑program partner‑vector refinement (reference method)
# ----------------------------------------------------------------------
def lp_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 12,
    step: float = 0.2,
) -> Tuple[np.ndarray, float]:
    """
    Perform a few iterations of the LP partner‑vector step described
    in the reference.  Each iteration solves

        maximise  Σ g_j
        subject to g ≥ 0, (f * g)_k ≤ M   (for all k)

    where M = max(f * f).  The solution g is rescaled to satisfy
    Σ g_j = target_sum and blended with the current f.
    """
    if linprog is None:            # SciPy unavailable – skip LP phase
        return init_seq, linear_convolution(init_seq).max()

    f = simplex_projection(init_seq, target_sum)
    best_f = f.copy()
    best_max = linear_convolution(f).max()
    n = f.shape[0]

    # Pre‑compute the index matrix used to build the constraint matrix efficiently.
    rows = np.arange(2 * n - 1)[:, None]   # shape (2n‑1,1)
    cols = np.arange(n)[None, :]           # shape (1,n)
    mask_template = (rows - cols >= 0) & (rows - cols < n)   # boolean (2n‑1, n)

    it = 0
    while it < max_iters and time.time() < deadline:
        M = best_max

        # Build A_ub = mask * f (broadcasted)
        A_ub = mask_template.astype(np.float64) * f[None, :]
        b_ub = np.full(2 * n - 1, M)

        c = -np.ones(n)                     # maximise Σ g  → minimise -Σ g
        bounds = [(0, None)] * n

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            print("[LP] linprog failed – exiting LP refinement")
            break

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 < 1e-12:
            break

        # Rescale to the required L¹ norm
        g = g0 * (target_sum / sum_g0)

        # Blend with a small step size
        f_new = (1.0 - step) * f + step * g
        f_new = simplex_projection(f_new, target_sum)

        cur_max = linear_convolution(f_new).max()
        if cur_max < best_max - 1e-8:
            best_max = cur_max
            best_f = f_new.copy()
            f = f_new
            # optionally shrink the step if we are already improving fast
            step = min(0.5, step * 1.05)
        else:
            # no improvement – reduce step and try again
            step *= 0.5
            if step < 0.02:
                break
        it += 1

    return best_f, best_max


# ----------------------------------------------------------------------
# Main entry point – searched sequence generator
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑function minimising ``evaluate_sequence``.
    The routine respects the given time budget (default 1000 s) and returns
    the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.4   # safety margin for the final projection

    # --------------------------------------------------------------
    # Determine problem size – reuse a previously found construction
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2000
        init_global = None

    target_sum = math.sqrt(2.0 * n)      # required L¹‑norm (Σ a = √(2n))

    best_seq = None
    best_max = np.inf

    # --------------------------------------------------------------
    # Local helper – evaluate a raw candidate (normalises internally)
    # --------------------------------------------------------------
    def evaluate_raw(cand_raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        cand = np.maximum(cand_raw, 0.0)
        tot = cand.sum()
        if tot <= 0.0:
            return
        cand = cand * (target_sum / tot)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 0 – cheap analytic / random families
    # --------------------------------------------------------------
    evaluate_raw(np.full(n, 1.0), "uniform")

    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 12):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            evaluate_raw(cand, f"Vshape p={p} β={beta:.3g}")

    for outer_frac in (0.02, 0.04, 0.06):
        outer_sz = max(1, int(round(outer_frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz <= 0:
            continue
        for outer_mass in (0.6, 0.7, 0.8):
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            evaluate_raw(cand, f"piecewise outer={outer_sz} mass={outer_mass:.2f}")

    cand = np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1
    evaluate_raw(cand, "sinusoid")

    scale = n / 10.0
    cand = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
    evaluate_raw(cand, "logistic")

    for alpha in (0.2, 0.5, 1.0, 2.0, 5.0):
        raw = np.random.gamma(alpha, size=n)
        evaluate_raw(raw, f"gamma α={alpha}")

    for i in range(3):
        evaluate_raw(np.random.rand(n), f"rand{i}")

    for i in range(2):
        evaluate_raw(random_spectral_seq(n), f"spectral{i}")

    if init_global is not None:
        evaluate_raw(init_global, "prev_best")

    # --------------------------------------------------------------
    # Phase 1 – projected exponentiated‑gradient descent (restarts)
    # --------------------------------------------------------------
    while time.time() < deadline - 120.0:   # keep ~2 min for later phases
        remaining = deadline - time.time()
        slice_deadline = time.time() + min(15.0, remaining - 20.0)

        # Pick a start vector
        if best_seq is not None and random.random() < 0.4:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            choice = random.choice(["uniform", "rand", "spectral", "gamma"])
            if choice == "uniform":
                start = np.full(n, 1.0)
            elif choice == "rand":
                start = np.random.rand(n)
            elif choice == "spectral":
                start = random_spectral_seq(n)
            else:  # gamma
                start = np.random.gamma(random.choice([0.5, 1.0, 2.0]), size=n)

        seq_eg, max_eg = eg_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=15000,
            beta_start=5.0,
            beta_end=60000.0,
            eta0=0.9,
        )
        if max_eg < best_max:
            best_max = max_eg
            best_seq = seq_eg.copy()
            print(f"[EG] global best max={best_max:.6f}")

        # A short sub‑gradient polishing round
        if time.time() < deadline - 30.0:
            seq_sub, max_sub = subgradient_refine(
                seq_eg, target_sum, deadline, max_iters=4000, alpha0=0.35
            )
            if max_sub < best_max:
                best_max = max_sub
                best_seq = seq_sub.copy()
                print(f"[Sub] global best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 2 – LP‑partner refinement (reference method)
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 60.0:
        seq_lp, max_lp = lp_refine(best_seq, target_sum, deadline, max_iters=15, step=0.2)
        if max_lp < best_max:
            best_max = max_lp
            best_seq = seq_lp.copy()
            print(f"[LP] global best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 3 – simulated annealing (mass‑transfer moves)
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 30.0:
        seq_sa = simulated_annealing(best_seq, target_sum, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_max:
            best_max = max_sa
            best_seq = seq_sa.copy()
            print(f"[SA] global best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 4 – cheap hill‑climber refinement
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 5.0:
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # --------------------------------------------------------------
    # Final projection onto the simplex (just in case) and return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # should equal final_max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )

    # expose the result globally for possible reuse in subsequent runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()