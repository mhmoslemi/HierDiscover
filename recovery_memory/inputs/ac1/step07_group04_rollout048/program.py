"""
Hybrid optimizer for the peak self‑convolution problem.

The routine starts from the best known sequence (global variable
`height_sequence_1` if present).  It then performs a cascade of
optimisation stages:

1. **Random seeding** – a few Dirichlet‑type draws are projected onto the
   simplex {x ≥ 0, Σx = √(2 n)} and the best of them is kept.

2. **Direct LP refinement** – for the current shape f we solve a linear
   program that *minimises* the worst convolution value t subject to the
   constraints  conv(f, b) ≤ t,  Σb = √(2 n),  b ≥ 0.
   The resulting b itself respects the L¹‑norm and often yields a
   strictly lower self‑convolution peak.

3. **Mixing LP step** – if the direct step stalls we fall back to the
   classic “max‑bound LP + convex mixing” used in the reference code,
   but with a fine‑grained line‑search for the mixing coefficient.

4. **Smoothed gradient descent** – we minimise a smooth approximation
   of the max‑convolution (log‑sum‑exp) using the exact gradient
   ∂/∂a J = 2·(w ⋆ a) (with w derived from the soft‑max weights), always
   projecting back onto the simplex.

5. **Fine hill‑climbing** – tiny random mass transfers finish the
   optimisation.

All updates keep the vector on the simplex {x ≥ 0, Σx = √(2 n)}.
The final sequence is stored in the global variable `height_sequence_1`
for reuse in later runs.
"""

import math, random, time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags, hstack


# ----------------------------------------------------------------------
# Projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    rho = np.nonzero(u - cssv / np.arange(1, n + 1) > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Full linear convolution (self‑convolution) using real FFT
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of seq with itself (length 2·n‑1)."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Simple wrapper to obtain the current peak value (max convolution)
# ----------------------------------------------------------------------
def peak_value(seq: np.ndarray) -> float:
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Direct LP: minimise peak t such that conv(f, b) ≤ t and Σb = S
# ----------------------------------------------------------------------
def lp_minimise_peak(f: np.ndarray, target_sum: float, time_limit: float):
    """
    Solve
        minimise   t
        subject to conv(f,b) ≤ t   (for every shift)
                   Σ b = target_sum,  b ≥ 0

    Returns (b_opt, t_opt) or (None, None) on failure.
    """
    n = f.shape[0]

    # Build A_ub for constraints conv(f,b) - t ≤ 0
    data = np.tile(f[:, None], (1, n))               # shape (n, n)
    offsets = -np.arange(n)                          # -0, -1, …, -(n‑1)
    A_f = diags(data, offsets, shape=(2 * n - 1, n), format='csc')
    col_t = -np.ones((2 * n - 1, 1))
    A_ub = hstack([A_f, col_t], format='csc')

    # Equality Σb = target_sum (t does not appear)
    A_eq = np.hstack([np.ones(n), 0.0]).reshape(1, n + 1)
    b_eq = np.array([target_sum])

    # Bounds: b ≥ 0, t ≥ 0
    bounds = [(0, None)] * n + [(0, None)]

    # Objective = minimise t
    c = np.zeros(n + 1)
    c[-1] = 1.0

    try:
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=np.zeros(2 * n - 1),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={"presolve": True, "time_limit": int(max(1, time_limit))},
        )
    except Exception as e:
        print("[LP] exception:", e)
        return None, None

    if not res.success:
        # print("[LP] failure:", res.message)
        return None, None

    x = res.x
    b_opt = x[:n]
    t_opt = x[-1]

    # Numerical cleanup – project onto the simplex
    b_opt = simplex_projection(b_opt, target_sum)

    return b_opt, t_opt


# ----------------------------------------------------------------------
# Tiny hill‑climber (move ε from i to j) – used for final polishing
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float):
    n = seq.shape[0]
    best_seq = seq.copy()
    best_val = peak_value(best_seq)
    eps_base = target_sum / n

    while time.time() < deadline:
        # adapt the step size slowly
        eps = eps_base * (0.5 + random.random())
        i, j = np.random.randint(0, n, size=2)
        if i == j:
            continue
        # direction of transfer
        if random.random() < 0.5:
            # move mass from i to j
            delta = min(eps, best_seq[i])
            if delta <= 0:
                continue
            cand = best_seq.copy()
            cand[i] -= delta
            cand[j] += delta
        else:
            # move mass from j to i
            delta = min(eps, best_seq[j])
            if delta <= 0:
                continue
            cand = best_seq.copy()
            cand[j] -= delta
            cand[i] += delta

        cand = simplex_projection(cand, target_sum)
        cur = peak_value(cand)
        if cur < best_val - 1e-12:
            best_val = cur
            best_seq = cand
            print("[HC] new best max={:.9f}".format(best_val))
    return best_seq, best_val


# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.15     # safety margin

    # --------------------------------------------------------------
    # Problem size (keep n moderate – 2500 works well with LP)
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, int(prev.size))
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)          # required L¹‑norm

    # --------------------------------------------------------------
    # Initialise best sequence
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        best_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        best_seq = simplex_projection(best_seq, target_sum)
        print("[init] start from previous best")
    else:
        best_seq = np.full(n, target_sum / n)
        print("[init] uniform start")
    best_val = peak_value(best_seq)
    print("[init] initial max={:.9f}".format(best_val))

    # --------------------------------------------------------------
    # Phase 0 – random Dirichlet‑type probes
    # --------------------------------------------------------------
    for _ in range(12):
        # Dirichlet with concentration <1 gives spikier candidates
        alpha = np.full(n, 0.6)
        cand = np.random.gamma(alpha, 1.0)
        cand = cand * (target_sum / cand.sum())
        cur = peak_value(cand)
        if cur < best_val:
            best_val = cur
            best_seq = cand
            print("[rand] new best max={:.9f}".format(best_val))

    # --------------------------------------------------------------
    # Phase 1 – direct LP that minimises the peak bound
    # --------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 12.0:
            break

        f = best_seq
        # Solve LP: minimise t such that conv(f,b) ≤ t and Σb = target_sum
        b_opt, t_opt = lp_minimise_peak(f, target_sum, time_limit=remaining * 0.7)
        if b_opt is None:
            print("[LP] direct optimisation failed – exiting LP phase")
            break

        # Evaluate the candidate's *self* convolution peak
        cand_val = peak_value(b_opt)
        if cand_val < best_val - 1e-12:
            best_seq = b_opt
            best_val = cand_val
            print("[LP‑direct] improved max={:.9f} (t={:.9f})".format(best_val, t_opt))
            continue
        else:
            print("[LP‑direct] no improvement, falling back to mixing LP")
            # ------------------------------------------------------------------
            # Fallback mixing LP (identical to the reference approach)
            # ------------------------------------------------------------------
            break

    # --------------------------------------------------------------
    # Phase 2 – mixing LP with fine line‑search (if we fell back)
    # --------------------------------------------------------------
    if True:
        while True:
            remaining = deadline - time.time()
            if remaining < 12.0:
                break

            f = best_seq
            M = peak_value(f)

            # Build constraint matrix A_ub : conv(f,b) ≤ M
            data = np.tile(f[:, None], (1, n))
            offsets = -np.arange(n)
            A_ub = diags(data, offsets, shape=(2 * n - 1, n), format='csc')
            b_ub = np.full(2 * n - 1, M, dtype=float)

            c = -np.ones(n)                     # maximise Σb → minimise -Σb
            bounds = [(0, None)] * n

            try:
                lp_res = linprog(
                    c,
                    A_ub=A_ub,
                    b_ub=b_ub,
                    bounds=bounds,
                    method='highs',
                    options={'presolve': True, 'time_limit': max(1, int(remaining * 0.3))},
                )
            except Exception as e:
                print("[LP‑mix] exception:", e)
                break

            if not lp_res.success:
                print("[LP‑mix] failure:", lp_res.message)
                break

            b_opt = lp_res.x
            sum_b = b_opt.sum()
            if sum_b < 0.99 * target_sum:
                print("[LP‑mix] bound appears tight (sum_b={:.3f})".format(sum_b))
                break

            # Scale to the simplex (still respects conv ≤ M)
            g = b_opt * (target_sum / sum_b)

            # --- fine line‑search for convex mixing ---
            def eval_seq(x):
                return peak_value(x)

            # coarse grid
            best_local_seq = f
            best_local_val = M
            best_t = 0.0
            t_grid = np.linspace(0.0, 1.0, 21)
            for t in t_grid:
                cand = (1.0 - t) * f + t * g
                cand = simplex_projection(cand, target_sum)
                cur = eval_seq(cand)
                if cur < best_local_val - 1e-12:
                    best_local_val = cur
                    best_local_seq = cand
                    best_t = t

            # refined neighbourhood search around the best t
            if best_t is not None:
                fine_grid = np.linspace(max(0.0, best_t - 0.05),
                                        min(1.0, best_t + 0.05), 21)
                for t in fine_grid:
                    cand = (1.0 - t) * f + t * g
                    cand = simplex_projection(cand, target_sum)
                    cur = eval_seq(cand)
                    if cur < best_local_val - 1e-12:
                        best_local_val = cur
                        best_local_seq = cand
                        best_t = t

            # direct g (t = 1) is already covered, but we double‑check
            g_val = eval_seq(g)
            if g_val < best_local_val - 1e-12:
                best_local_val = g_val
                best_local_seq = g.copy()
                best_t = 1.0

            if best_local_val < best_val - 1e-12:
                best_seq = best_local_seq
                best_val = best_local_val
                print("[LP‑mix] mix t={:.3f} → new best max={:.9f}".format(best_t, best_val))
            else:
                print("[LP‑mix] no improvement, leaving LP phase")
                break

    # --------------------------------------------------------------
    # Phase 3 – smoothed gradient descent on the max‑convolution
    # --------------------------------------------------------------
    seq = best_seq.copy()
    cur_val = best_val
    beta = 0.5               # smoothing parameter
    gd_iter = 0

    while time.time() < deadline - 5.0 and gd_iter < 300:
        conv_vals = linear_convolution(seq)
        max_val = conv_vals.max()
        # Soft‑max weights
        exp_arg = beta * (conv_vals - max_val)     # stabilise
        w = np.exp(exp_arg)
        w_sum = w.sum()
        if w_sum == 0:
            break
        w /= w_sum

        # Gradient of the smooth max (2·(w ⋆ seq))
        w_rev = w[::-1]
        conv_rev = np.convolve(w_rev, seq, mode='full')
        grad = 2.0 * conv_rev[(len(w) - 1) - np.arange(n)]

        # Try a handful of step sizes
        step_base = 0.04 * target_sum / n
        improved = False
        best_seq_gd = seq
        best_val_gd = cur_val
        for factor in (0.5, 1.0, 2.0):
            step = step_base * factor
            cand = seq - step * grad
            cand = np.maximum(cand, 0.0)
            cand = simplex_projection(cand, target_sum)
            cand_val = peak_value(cand)
            if cand_val < best_val_gd - 1e-12:
                best_val_gd = cand_val
                best_seq_gd = cand
                improved = True

        if improved:
            seq = best_seq_gd
            cur_val = best_val_gd
            best_val = cur_val
            best_seq = seq.copy()
            print("[GD] iter {} → max={:.9f}".format(gd_iter, cur_val))
            beta = min(beta * 1.2, 15.0)   # sharpen the approximation
        else:
            # no improvement – increase smoothing (more convex) and retry
            beta = min(beta * 1.5, 30.0)
        gd_iter += 1

    # --------------------------------------------------------------
    # Phase 4 – final hill‑climber refinement (tiny transfers)
    # --------------------------------------------------------------
    if time.time() < deadline - 0.7:
        seq_hc, val_hc = hill_climb(best_seq.copy(), target_sum, deadline)
        if val_hc < best_val - 1e-12:
            best_seq = seq_hc
            best_val = val_hc
            print("[HC‑final] new best max={:.9f}".format(best_val))

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_val = peak_value(best_seq)
    print("Search finished – best max={:.9f}, length={}".format(final_val, len(best_seq)))

    # store globally for potential reuse
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()