"""
Propose a step‑function with a minimal max‑convolution value.

Algorithm
---------
1. Scan a rich collection of analytic families (uniform, exponentials,
   power‑laws, block‑shapes, U‑shapes, sine, parabola, random draws).
   The best candidate seeds later optimisation.

2. (Optional) Smooth optimisation via L‑BFGS on a soft‑max
   parametrisation – this quickly finds good dense patterns.

3. Projected gradient descent on a log‑sum‑exp surrogate.
   Small amounts of momentum and occasional jitter escape shallow minima.

4. **Linear‑programming improvement** – given a current sequence f,
   solve the LP  max Σ g_i   s.t.  (f∗g)_k ≤ M (M = max (f∗f)),
   g_i ≥ 0.  The optimum g has a larger total mass while respecting the
   same peak M.  Scaling g back to the required ℓ₁‑norm lowers the peak.
   Repeating this step yields a monotone decrease of the objective.

5. Final hill‑climbing with tiny random mass transfers.

All steps respect the simplex constraint Σ a_i = √(2 n) and non‑negativity.
The routine respects the 1000 s budget and returns the best sequence found
across several lengths.  A global variable ``height_sequence_1`` stores the
best sequence for reuse in later runs.
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import math
import random
import time
import numpy as np
from numpy.fft import rfft, irfft

# SciPy optional – L‑BFGS, linear programming and sparse matrices are used
# if the library is available.
try:
    import scipy.optimize
    import scipy.sparse as sp
    _SCIPY_OK = True
except Exception:  # pragma: no cover
    _SCIPY_OK = False

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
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
    """Return max convolution value (the sum is assumed normalised)."""
    if seq.size == 0:
        return np.inf
    s = np.sum(seq)
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Analytic families (extended)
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
    for _ in range(6):
        yield np.random.rand(n), f"rand{_}"
    for alpha in [0.2, 0.5, 1.0, 2.0]:
        yield np.random.gamma(alpha, size=n), f"gamma α={alpha}"

    # 11. Re‑use previous global best of same length (if any)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Soft‑max re‑parameterisation (enforces non‑negativity & simplex)
# ----------------------------------------------------------------------
def softmax_transform(v: np.ndarray, target_sum: float) -> np.ndarray:
    """Map unconstrained v to a simplex vector a."""
    m = np.max(v)
    exps = np.exp(v - m)
    p = exps / exps.sum()
    return p * target_sum


# ----------------------------------------------------------------------
# Surrogate gradient (log‑sum‑exp) – used by L‑BFGS and GD
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Compute ∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ).
    Returns a vector of length n.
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
    msize = 2 * n
    fw = rfft(w, n=msize)
    frev = rfft(rev, n=msize)
    tmp = irfft(fw * frev, n=msize)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected (momentum) gradient descent on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 60000,
    beta_start: float = 5.0,
    beta_end: float = 5000.0,
    alpha0: float = 0.6,
    mu: float = 0.93,
):
    """Projected gradient descent on the smooth surrogate."""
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

        # β schedule (exponential growth)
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
            print(f"[GD] iter {it:6d} – injected jitter")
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
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Objective + gradient for L‑BFGS (soft‑max parameterisation)
# ----------------------------------------------------------------------
def lbfgs_obj_and_grad(v: np.ndarray, target_sum: float, beta: float):
    """Smooth surrogate objective and its gradient w.r.t. v."""
    a = softmax_transform(v, target_sum)
    conv = linear_convolution(a)
    max_c = conv.max()
    exp_vals = np.exp(beta * (conv - max_c))          # stable exponentials
    w_sum = exp_vals.sum()
    f = max_c + np.log(w_sum) / beta                  # log‑sum‑exp value

    grad_a = surrogate_gradient(a, beta, conv)       # ∂f/∂a
    avg = np.dot(grad_a, a) / target_sum
    grad_v = a * (grad_a - avg)                       # chain rule through soft‑max
    return f, grad_v


# ----------------------------------------------------------------------
# L‑BFGS optimisation (multiple restarts)
# ----------------------------------------------------------------------
def lbfgs_optimize(start_a: np.ndarray, target_sum: float,
                   deadline: float, beta: float = 5000.0,
                   max_iter: int = 250, max_restarts: int = 5):
    """
    Run L‑BFGS‑B on the soft‑max parametrisation.
    Returns (best_seq, best_val) where best_val = max convolution.
    """
    if not _SCIPY_OK:
        return None, np.inf

    n = start_a.shape[0]
    best_seq = None
    best_val = np.inf
    eps = 1e-12

    for restart in range(max_restarts):
        if time.time() >= deadline:
            break

        if restart == 0:
            a0 = start_a.copy()
        else:
            a0 = np.random.rand(n)
            a0 = target_sum * a0 / a0.sum()

        v0 = np.log(a0 + eps)  # soft‑max inverse

        def _callback(vk):
            nonlocal best_seq, best_val
            ak = softmax_transform(vk, target_sum)
            cur = fast_score(ak)
            if cur < best_val:
                best_val = cur
                best_seq = ak.copy()

        try:
            res = scipy.optimize.minimize(
                fun=lbfgs_obj_and_grad,
                x0=v0,
                args=(target_sum, beta),
                method='L-BFGS-B',
                jac=True,
                callback=_callback,
                options={'maxiter': max_iter, 'ftol': 1e-13, 'disp': False}
            )
        except Exception as e:                         # pragma: no cover
            print("L‑BFGS error:", e)
            continue

        a_opt = softmax_transform(res.x, target_sum)
        val_opt = fast_score(a_opt)
        if val_opt < best_val:
            best_val = val_opt
            best_seq = a_opt.copy()
        print(f"[L‑BFGS run {restart}] best max = {best_val:.6f}")

    return best_seq, best_val


# ----------------------------------------------------------------------
# Build the sparse matrix representing (f * g)_k  as a linear map of g.
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> sp.csr_matrix:
    """Return sparse matrix A with A·g = f∗g (full length 2n‑1)."""
    n = f.shape[0]
    # Each diagonal offset j carries the constant f[j] for the whole column.
    data = [np.full(n, f[j]) for j in range(n)]
    offsets = list(range(n))
    A = sp.diags(data, offsets, shape=(2 * n - 1, n), format='csr')
    return A


# ----------------------------------------------------------------------
# Linear‑programming improvement of the peak bound.
# ----------------------------------------------------------------------
def lp_improve(seq: np.ndarray, target_sum: float,
               deadline: float, max_iter: int = 5):
    """
    Given a feasible sequence seq (Σseq = target_sum),
    repeatedly solve the LP
        max Σ g_i  s.t. (seq ∗ g)_k ≤ M,  g_i ≥ 0,
    where M = max(seq ∗ seq).
    If the LP yields a larger total mass, scale back to target_sum,
    which strictly reduces the peak.  Iterate a few times.
    Returns the improved sequence and its max‑convolution value.
    """
    if not _SCIPY_OK:
        return seq, fast_score(seq)

    n = seq.shape[0]
    S = target_sum
    best_seq = seq.copy()
    best_M = fast_score(best_seq)

    for it in range(max_iter):
        if time.time() >= deadline - 0.5:
            break
        M = best_M
        A = build_conv_matrix(best_seq)          # (2n‑1) × n
        c = -np.ones(n)                          # maximise Σg ⇔ minimise –Σg
        bounds = [(0, None)] * n
        b_ub = np.full(2 * n - 1, M)

        res = scipy.optimize.linprog(c, A_ub=A, b_ub=b_ub,
                                     bounds=bounds, method='highs')
        if not res.success:
            print(f"[LP] iteration {it} failed: {res.message}")
            break

        g = res.x
        sum_g = g.sum()
        if sum_g <= S * (1.0 + 1e-6):
            # No opportunity to increase mass → stop.
            print(f"[LP] iteration {it}: sum_g={sum_g:.6f} ≤ target ({S:.6f})")
            break

        scale = S / sum_g
        g_scaled = g * scale
        new_M = fast_score(g_scaled)
        print(f"[LP] iteration {it}: sum_g={sum_g:.6f}, scale={scale:.6f}, new_M={new_M:.6f}")

        if new_M < best_M - 1e-12:
            best_seq = g_scaled
            best_M = new_M
        else:
            print("[LP] scaling did not improve peak – terminating")
            break
    return best_seq, best_M


# ----------------------------------------------------------------------
# Search a single length n
# ----------------------------------------------------------------------
def search_length_n(n: int, overall_deadline: float):
    """Optimise a sequence of length n within the given deadline."""
    target_sum = math.sqrt(2.0 * n)
    best_seq = None
    best_val = np.inf

    # ---------- Phase 1 – scan analytic families ----------
    print(f"[Phase 1] scanning families for n={n}")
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

    # ---------- Phase 2 – L‑BFGS (optional) ----------
    if _SCIPY_OK and time.time() < overall_deadline - 5.0:
        print("[Phase 2] L‑BFGS optimisation")
        slice_deadline = time.time() + min(60.0,
                                          overall_deadline - time.time() - 5.0)
        seq_lbfgs, val_lbfgs = lbfgs_optimize(
            start_a=best_seq if best_seq is not None else np.full(n, target_sum / n),
            target_sum=target_sum,
            deadline=slice_deadline,
            beta=5000.0,
            max_iter=250,
            max_restarts=6,
        )
        if seq_lbfgs is not None and val_lbfgs < best_val:
            best_val = val_lbfgs
            best_seq = seq_lbfgs.copy()
            print(f"[LBFGS] improved best max = {best_val:.6f}")

    # ---------- Phase 3 – projected gradient descent ----------
    while time.time() < overall_deadline - 8.0:
        slice_deadline = time.time() + min(25.0,
                                          overall_deadline - time.time() - 5.0)
        if best_seq is not None and random.random() < 0.45:
            start = best_seq + 0.03 * np.random.randn(n) * target_sum / n
        else:
            start = np.random.rand(n)
        start = target_sum * start / start.sum()

        local_seq, _ = gradient_descent(
            init_seq=start,
            target_sum=target_sum,
            deadline=slice_deadline,
            max_iters=60000,
            beta_start=5.0,
            beta_end=5000.0,
            alpha0=0.6,
            mu=0.93,
        )
        local_score = fast_score(local_seq)
        if local_score < best_val:
            best_val = local_score
            best_seq = local_seq.copy()
            print(f"[GD] improved best max = {best_val:.6f}")

        # Try descending‑sorted version (often beneficial)
        sorted_desc = np.sort(local_seq)[::-1]
        sorted_score = fast_score(sorted_desc)
        if sorted_score < best_val:
            best_val = sorted_score
            best_seq = sorted_desc.copy()
            print(f"[GD‑sorted] improved best max = {best_val:.6f}")

    # ---------- Phase 4 – linear‑programming refinement ----------
    if best_seq is not None and time.time() < overall_deadline - 3.0:
        print("[Phase 4] LP refinement")
        seq_lp, val_lp = lp_improve(best_seq, target_sum, overall_deadline, max_iter=5)
        if val_lp < best_val:
            best_val = val_lp
            best_seq = seq_lp.copy()
            print(f"[LP] improved best max = {best_val:.6f}")

    # ---------- Phase 5 – hill climbing ----------
    if best_seq is not None and time.time() < overall_deadline - 2.0:
        print("[Phase 5] hill climbing")
        best_seq = hill_climb(best_seq, target_sum, overall_deadline)
        best_val = fast_score(best_seq)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given budget (default 1000 s)
    and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5  # safety margin

    # Determine candidate lengths.
    if "height_sequence_1" in globals():
        base_n = len(globals()["height_sequence_1"])
        lengths = [base_n, base_n + 200, base_n + 500, base_n + 800]
    else:
        lengths = [1800, 2000, 2500, 3000]

    lengths = [int(x) for x in lengths if x > 0]
    # Preserve order and remove duplicates.
    lengths = list(dict.fromkeys(lengths))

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
            print(f"[GLOBAL] new best across lengths n={n} val={val:.6f}")

    # Final safety projection.
    if best_global_seq is not None:
        n_best = best_global_seq.shape[0]
        target_sum = math.sqrt(2.0 * n_best)
        best_global_seq = simplex_projection(best_global_seq, target_sum)
        best_global_seq = np.clip(best_global_seq, 0.0, 1000.0)
    else:  # pragma: no cover
        # Fallback – uniform distribution
        n_best = 2000
        target_sum = math.sqrt(2.0 * n_best)
        best_global_seq = np.full(n_best, target_sum / n_best)

    # Evaluate with the protected function (for logging only).
    try:
        true_score = evaluate_sequence(best_global_seq.tolist())
    except Exception as e:  # pragma: no cover
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", e)

    print(
        f"\nSearch finished – best fast score = {best_global_val:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {n_best}"
    )

    # Store for reuse in subsequent runs.
    globals()["height_sequence_1"] = best_global_seq.tolist()
    return best_global_seq.tolist()