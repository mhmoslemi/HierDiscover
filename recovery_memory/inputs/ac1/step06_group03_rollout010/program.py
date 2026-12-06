"""
Improved step‑function optimizer.

The algorithm works as follows:
1. Scan a range of lengths (including the previous best) and a
   diverse set of analytic families (uniform, sine, cosine, parabola,
   Gaussian, exponential, power‑law, Dirichlet, Gamma).  Each candidate
   is projected onto the simplex Σa = √(2 n) and symmetrised.
   The length with the smallest fast score (max convolution) is kept.

2. For the chosen length a deep optimisation is performed:
   * Optional LP refinement (max‑convolution partner vector) using
     cvxpy when available.
   * Projected gradient descent on a log‑sum‑exp surrogate of the
     max‑convolution.  The schedule for the smoothing parameter β is
     exponential, the step size decays like 1/√t, and a momentum term
     is used.  After each projection the vector is forced to be
     symmetric (a_i = a_{n‑1‑i}) and re‑projected onto the simplex.
   * Multi‑scale hill‑climbing with decreasing ε‑values that also
     respects symmetry.

3. A final LP refinement is attempted if time permits and the result
   is re‑projected onto the feasible set.

All operations respect the constraints a_i ≥ 0, a_i ≤ 1000 and
Σa_i = √(2 n).  The best sequence found is returned as a plain list.
"""

import math
import random
import time
import numpy as np
from scipy.linalg import toeplitz

# ----------------------------------------------------------------------
# Simplex projection – Wang & Carreira‑Perpiñán (2013)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, Σx = s}."""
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
# Linear convolution via real FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast score used during search (max convolution, sum already fixed)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    if seq.size == 0:
        return np.inf
    total = np.sum(seq)
    if total <= 0.0:
        return np.inf
    conv = linear_convolution(seq)
    return conv.max()


# ----------------------------------------------------------------------
# Generate a collection of analytic / random families for a given n
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    i = np.arange(n, dtype=float)
    families = []

    # 1. Uniform
    families.append((np.ones(n), "uniform"))

    # 2. Half‑sine
    families.append((np.sin(np.pi * (i + 0.5) / n), "half_sine"))

    # 3. Raised cosine (half cosine on (0,π))
    families.append((0.5 - 0.5 * np.cos(np.pi * (i + 0.5) / n), "raised_cosine"))

    # 4. Parabolic (inverted)
    parab = 1.0 - ((2.0 * i / (n - 1) - 1.0) ** 2)
    parab = np.maximum(parab, 0.0)
    families.append((parab, "parabola"))

    # 5. Triangular (tent) shape
    tri = 1.0 - np.abs(2.0 * i / (n - 1) - 1.0)
    families.append((tri, "triangular"))

    # 6. Exponential decreasing
    r = 0.9
    families.append((r ** i, f"exp_dec_r{r}"))

    # 7. Power‑law decreasing
    p = 1.5
    families.append((1.0 / ((i + 1) ** p), f"pow_dec_p{p}"))

    # 8. Gaussian bell
    sigma = n / 5.0
    gauss = np.exp(-0.5 * ((i - (n - 1) / 2.0) / sigma) ** 2)
    families.append((gauss, "gaussian"))

    # 9. Dirichlet draws (various α)
    for alpha in (0.2, 0.5, 1.0, 2.0):
        d = np.random.dirichlet([alpha] * n) * target_sum
        families.append((d, f"dirichlet_a{alpha}"))

    # 10. Gamma draws (various shapes)
    for shape in (0.2, 0.5, 1.0, 2.0, 5.0):
        g = np.random.gamma(shape, 1.0, size=n)
        families.append((g, f"gamma_shape{shape}"))

    # 11. Previous best if same length
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            families.append((prev, "prev_best"))

    return families


# ----------------------------------------------------------------------
# Surrogate gradient of the log‑sum‑exp smooth max
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using a single FFT."""
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    # stability shift
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[conv.argmax()] = 1.0
    else:
        w = w_raw / w_sum
    # gradient = 2·rev(a) * w (convolution)
    rev = a[::-1]
    m = 2 * n
    fw = np.fft.rfft(w, n=m)
    frev = np.fft.rfft(rev, n=m)
    tmp = np.fft.irfft(fw * frev, n=m)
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
    beta_start: float = 20.0,
    beta_end: float = 50000.0,
    alpha0: float = 1.0,
    mu: float = 0.9,
):
    """
    Projected gradient descent on the log‑sum‑exp surrogate of max‑convolution.
    Enforces symmetry a_i = a_{n‑1‑i} after each projection.
    """
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    # enforce symmetry
    seq = (seq + seq[::-1]) / 2.0
    seq = simplex_projection(seq, target_sum)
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
        ratio = min(1.0, it / max_iters)
        beta = beta_start * (beta_end / beta_start) ** ratio

        grad = surrogate_gradient(seq, beta, conv)

        # momentum update
        direction = -grad
        # keep zero‑mean direction (sum will be fixed by simplex projection)
        direction -= direction.mean()
        momentum = mu * momentum + direction

        # diminishing step size
        step = alpha0 / math.sqrt(it + 1.0)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)

        # symmetry enforcement
        seq_new = (seq_new + seq_new[::-1]) / 2.0

        # simplex projection
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter when stagnating
        if it % 500 == 0 and it - last_improve > 1500:
            eps = 0.0008 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            seq = (seq + seq[::-1]) / 2.0
            seq = simplex_projection(seq, target_sum)
            print(f"[GD] iter {it:6d} – injected jitter")

    return best_seq, best_max


# ----------------------------------------------------------------------
# Build convolution matrix A such that (f * g) = A @ g   (used by LP)
# ----------------------------------------------------------------------
def conv_matrix(f: np.ndarray) -> np.ndarray:
    n = f.shape[0]
    col = np.concatenate([f, np.zeros(n - 1)])
    row = np.concatenate([f[:1], np.zeros(n - 1)])
    A = toeplitz(col, row)[: 2 * n - 1, :]
    return A


# ----------------------------------------------------------------------
# One LP improvement step (optional – works if cvxpy is installed)
# ----------------------------------------------------------------------
def lp_improve_step(f: np.ndarray, target_sum: float, cur_M: float, t: float = 0.25):
    """Solve a small LP to enlarge a partner vector while keeping f⋆g ≤ cur_M."""
    try:
        import cvxpy as cp
    except Exception:
        return f

    n = f.shape[0]
    A = conv_matrix(f)

    g = cp.Variable(n, nonneg=True)
    constraints = [A @ g <= cur_M]
    prob = cp.Problem(cp.Maximize(cp.sum(g)), constraints)
    prob.solve(solver=cp.ECOS, warm_start=True, max_iters=20000)

    if g.value is None:
        return f
    g_val = np.maximum(g.value, 0.0)
    s = g_val.sum()
    if s <= 0.0:
        return f
    g_scaled = target_sum * g_val / s
    new_f = (1 - t) * f + t * g_scaled
    new_f = simplex_projection(new_f, target_sum)
    # enforce symmetry
    new_f = (new_f + new_f[::-1]) / 2.0
    new_f = simplex_projection(new_f, target_sum)
    return new_f


# ----------------------------------------------------------------------
# Multi‑scale hill climbing (decreasing ε) – respects symmetry
# ----------------------------------------------------------------------
def multi_epsilon_hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Hill‑climb with a sequence of decreasing ε values, keeping symmetry."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = fast_score(best_seq)
    eps_factors = [0.02, 0.01, 0.005, 0.001, 0.0005, 0.0001]

    for factor in eps_factors:
        eps = factor * target_sum / n
        while time.time() < deadline - 0.5:
            i, j = np.random.randint(0, n, size=2)
            if i == j or best_seq[i] < eps:
                continue
            cand = best_seq.copy()
            cand[i] -= eps
            cand[j] += eps
            # re‑symmetrise
            cand = (cand + cand[::-1]) / 2.0
            cand = simplex_projection(cand, target_sum)
            cur_max = fast_score(cand)
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cand
    print(f"[HC] final max after multi‑scale = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Deep optimisation for a fixed length
# ----------------------------------------------------------------------
def search_length_deep(
    n: int,
    overall_deadline: float,
    init_seq: np.ndarray = None,
) -> tuple[np.ndarray, float]:
    """Perform a full optimisation pipeline for a specific length n."""
    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Phase 0 – initialise (use supplied start or quick analytic scan)
    # ------------------------------------------------------------------
    best_seq = None
    best_val = np.inf

    if init_seq is not None:
        cand = np.clip(init_seq, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        cand = (cand + cand[::-1]) / 2.0
        cand = simplex_projection(cand, target_sum)
        best_seq = cand
        best_val = fast_score(cand)
        print(f"[init] supplied start – fast score = {best_val:.6f}")
    else:
        for cand_raw, label in generate_families(n, target_sum):
            if time.time() >= overall_deadline - 5.0:
                break
            cand = np.clip(cand_raw, 0.0, 1000.0)
            cand = simplex_projection(cand, target_sum)
            cand = (cand + cand[::-1]) / 2.0
            cand = simplex_projection(cand, target_sum)
            score = fast_score(cand)
            if score < best_val:
                best_val = score
                best_seq = cand.copy()
                print(f"[init {label}] new best fast score = {score:.6f}")

    if best_seq is None:
        best_seq = simplex_projection(np.ones(n), target_sum)
        best_seq = (best_seq + best_seq[::-1]) / 2.0
        best_seq = simplex_projection(best_seq, target_sum)
        best_val = fast_score(best_seq)

    # ------------------------------------------------------------------
    # Phase 1 – LP refinement loop (quick, strong drops)
    # ------------------------------------------------------------------
    while time.time() < overall_deadline - 20.0:
        cur_M = fast_score(best_seq)
        new_seq = lp_improve_step(best_seq, target_sum, cur_M, t=0.25)
        new_val = fast_score(new_seq)
        if new_val < best_val - 1e-8:
            best_val = new_val
            best_seq = new_seq
            print(f"[LP] improved fast score = {best_val:.6f}")
        else:
            break

    # ------------------------------------------------------------------
    # Phase 2 – intensive projected gradient descent with restarts
    # ------------------------------------------------------------------
    while time.time() < overall_deadline - 10.0:
        slice_deadline = min(overall_deadline - 2.0,
                             time.time() + min(30.0, overall_deadline - time.time() - 2.0))

        # pick a start point for this slice
        r = random.random()
        if r < 0.35:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        elif r < 0.7:
            shape = random.choice([0.2, 0.5, 1.0, 2.0, 5.0])
            start = np.random.gamma(shape, 1.0, size=n)
        else:
            alpha = random.choice([0.2, 0.5, 1.0, 2.0])
            start = np.random.dirichlet([alpha] * n) * target_sum

        start = np.clip(start, 0.0, 1000.0)
        start = (start + start[::-1]) / 2.0
        start = simplex_projection(start, target_sum)

        local_seq, _ = gradient_descent(
            init_seq=start,
            target_sum=target_sum,
            deadline=slice_deadline,
            max_iters=120000,
            beta_start=20.0,
            beta_end=50000.0,
            alpha0=1.0,
            mu=0.9,
        )
        local_seq = (local_seq + local_seq[::-1]) / 2.0
        local_seq = simplex_projection(local_seq, target_sum)
        local_score = fast_score(local_seq)

        if local_score < best_val - 1e-8:
            best_val = local_score
            best_seq = local_seq.copy()
            print(f"[GD] improved fast score = {best_val:.6f}")

        # try monotone decreasing reorder (often beneficial)
        sorted_desc = np.sort(best_seq)[::-1]
        sorted_desc = simplex_projection(sorted_desc, target_sum)
        sorted_desc = (sorted_desc + sorted_desc[::-1]) / 2.0
        sorted_desc = simplex_projection(sorted_desc, target_sum)
        sorted_score = fast_score(sorted_desc)
        if sorted_score < best_val - 1e-8:
            best_val = sorted_score
            best_seq = sorted_desc.copy()
            print(f"[GD‑sorted] improved fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – multi‑scale hill climbing
    # ------------------------------------------------------------------
    if time.time() < overall_deadline - 5.0:
        best_seq = multi_epsilon_hill_climb(best_seq, target_sum, overall_deadline)
        best_val = fast_score(best_seq)

    # ------------------------------------------------------------------
    # Phase 4 – final LP refinement (if any time left)
    # ------------------------------------------------------------------
    while time.time() < overall_deadline - 2.0:
        cur_M = fast_score(best_seq)
        new_seq = lp_improve_step(best_seq, target_sum, cur_M, t=0.25)
        new_val = fast_score(new_seq)
        if new_val < best_val - 1e-8:
            best_val = new_val
            best_seq = new_seq
            print(f"[LP‑final] improved fast score = {best_val:.6f}")
        else:
            break

    return best_seq, best_val


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the time budget (default 1000 s)
    and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5  # safety margin

    # ------------------------------------------------------------------
    # Choose candidate lengths (include previous best if available)
    # ------------------------------------------------------------------
    candidate_lengths = [800, 1000, 1200, 1500, 1800, 2000, 2400, 2800, 3200, 3600, 4000, 4400]
    if "height_sequence_1" in globals():
        candidate_lengths.append(len(globals()["height_sequence_1"]))
    candidate_lengths = sorted(set(candidate_lengths))

    # ------------------------------------------------------------------
    # Quick scan of lengths (≈30 s)
    # ------------------------------------------------------------------
    scan_deadline = min(deadline - 10.0, start_time + 30.0)
    best_len = None
    best_seq_len = None
    best_score_len = np.inf

    for n in candidate_lengths:
        if time.time() >= scan_deadline:
            break
        target_sum = math.sqrt(2.0 * n)
        for cand_raw, label in generate_families(n, target_sum):
            if time.time() >= scan_deadline:
                break
            cand = np.clip(cand_raw, 0.0, 1000.0)
            cand = simplex_projection(cand, target_sum)
            cand = (cand + cand[::-1]) / 2.0
            cand = simplex_projection(cand, target_sum)
            score = fast_score(cand)
            if score < best_score_len:
                best_score_len = score
                best_seq_len = cand.copy()
                best_len = n
                print(f"[scan n={n} {label}] fast score = {score:.6f}")

    # Fallback in the extremely unlikely case that nothing was evaluated
    if best_seq_len is None:
        best_len = 2000
        target_sum = math.sqrt(2.0 * best_len)
        best_seq_len = simplex_projection(np.ones(best_len), target_sum)
        best_seq_len = (best_seq_len + best_seq_len[::-1]) / 2.0
        best_seq_len = simplex_projection(best_seq_len, target_sum)
        best_score_len = fast_score(best_seq_len)

    print(f"\n=== Selected length n = {best_len} (initial fast score = {best_score_len:.6f}) ===")

    # ------------------------------------------------------------------
    # Deep optimisation for the selected length.
    # ------------------------------------------------------------------
    seq_best, score_best = search_length_deep(best_len, deadline, init_seq=best_seq_len)

    # Final safety projection onto the simplex and clipping to allowed range
    target_sum = math.sqrt(2.0 * best_len)
    seq_best = np.clip(seq_best, 0.0, 1000.0)
    seq_best = simplex_projection(seq_best, target_sum)

    # ------------------------------------------------------------------
    # Compute the true score using the provided evaluator.
    # ------------------------------------------------------------------
    try:
        true_score = evaluate_sequence(seq_best.tolist())
    except Exception as exc:
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", exc)

    print(
        f"\nSearch finished – fast score = {score_best:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {best_len}"
    )
    return seq_best.tolist()