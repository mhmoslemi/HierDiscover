import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1. Euclidean projection onto {0≤x≤1, Σx = S}
def proj_capsimplex(v: np.ndarray, S: float) -> np.ndarray:
    """Project v onto the capped simplex {0≤x≤1, Σx = S}."""
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) * 0.5
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > S:
            lo = lam
        else:
            hi = lam
    lam = (lo + hi) * 0.5
    return np.clip(v - lam, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2. Correlation helpers
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full linear correlation  m_k = Σ_i h_i·(1‑h_{i+k}) ."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Discrete C₅ for a step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Linearisation of the quadratic autocorrelation
def linear_program_step(h: np.ndarray, S: float):
    """
    One majorisation step:
    maximise the lower bound t on   min_k  c_k(h)
    subject to the linearised constraints
    -b_k·h + t ≤ -c_{-k}   (see derivation in the analysis).
    Returns the new h and its C₅ value.
    """
    n = h.shape[0]
    # full auto‑correlation of the current h
    c_full = np.correlate(h, h, mode="full")          # length 2n‑1, index = shift + n‑1
    rows = np.empty((2 * n - 1, n + 1), dtype=float)
    rhs  = np.empty(2 * n - 1, dtype=float)

    # build every row (one per shift)
    for idx, shift in enumerate(range(-n + 1, n)):
        # gradient b_k = (h_{i+shift}+h_{i-shift})  (zero outside)
        b = np.zeros(n, dtype=float)
        if shift >= 0:
            b[:n - shift] = h[shift:]                # h_{i+shift}
            b[shift:]    += h[:n - shift]            # h_{i-shift}
        else:
            s = -shift
            b[s:]        = h[:n - s]                 # h_{i+shift}
            b[:n - s]   += h[s:]                     # h_{i-shift}

        # row = [ -b   ,  1 ]  (coefficients for h_0…h_{n‑1},t )
        rows[idx, :n] = -b
        rows[idx,  n] = 1.0

        # RHS = -c_{-shift}
        rhs[idx] = -c_full[(n - 1) - shift]

    # equality: Σ h_i = S
    A_eq = np.zeros((1, n + 1), dtype=float)
    A_eq[0, :n] = 1.0
    b_eq = np.array([S], dtype=float)

    # bounds 0≤h_i≤1 , 0≤t≤S
    bounds = [(0.0, 1.0)] * n + [(0.0, S)]

    # maximise t  → minimise -t
    c_obj = np.zeros(n + 1, dtype=float)
    c_obj[n] = -1.0

    res = opt.linprog(c_obj,
                      A_ub=rows, b_ub=rhs,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds,
                      method='highs',
                      options={'presolve': True, 'time_limit': 30})

    if not res.success:
        # fall back to the input vector (should be rare)
        return h, compute_c5(h)

    h_new = np.clip(res.x[:n], 0.0, 1.0)
    # enforce the sum exactly (tiny numerical drift)
    h_new = proj_capsimplex(h_new, S)

    return h_new, compute_c5(h_new)


# ----------------------------------------------------------------------
# 4. Iterated linear‑programming refinement
def lp_iterative_opt(h0: np.ndarray, S: float,
                    time_budget: float, rng: np.random.RandomState):
    """Repeatedly solve the linearisation LP until time runs out."""
    h = h0.copy()
    best_h = h.copy()
    best_val = compute_c5(h)
    start = time.time()
    while time.time() - start < time_budget:
        h_next, val_next = linear_program_step(h, S)
        if val_next < best_val - 1e-13:
            best_val = val_next
            best_h = h_next.copy()
        # stop if improvement vanished
        if abs(val_next - best_val) < 1e-12:
            break
        h = h_next
    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Rounding helper (binary vector with the same total mass)
def round_to_binary(h: np.ndarray, S: float) -> np.ndarray:
    """Round a feasible vector to a binary one keeping Σh = S."""
    n = h.shape[0]
    k = int(round(S))
    order = np.argsort(-h)                # descending
    h_bin = np.zeros_like(h)
    h_bin[order[:k]] = 1.0
    return h_bin


# ----------------------------------------------------------------------
# 6. Tiny random local search (already present in the reference code)
def random_local_search(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """Randomly move a small amount of mass between two positions."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12
    while time.time() - t0 < budget_sec:
        src_candidates = np.where(best_h > eps)[0]
        tgt_candidates = np.where(best_h < 1.0 - eps)[0]
        if src_candidates.size == 0 or tgt_candidates.size == 0:
            break
        src = rng.choice(src_candidates)
        tgt = rng.choice(tgt_candidates)
        if src == tgt:
            continue
        delta_max = min(best_h[src], 1.0 - best_h[tgt])
        if delta_max <= eps:
            continue
        delta = rng.uniform(0.0, delta_max)
        new_h = best_h.copy()
        new_h[src] -= delta
        new_h[tgt] += delta
        new_val = compute_c5(new_h)
        if new_val < best_val - 1e-13:
            best_h, best_val = new_h, new_val
    return best_h, best_val


# ----------------------------------------------------------------------
# 7. Main driver – returns (h, C₅, n_points)
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) that respects the
    constraints and (hopefully) beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 7.1 Discretisation
    n = 800                     # number of sample points on [0,2]
    S = n / 2.0                 # required integral = 1  →  Σh = S

    # --------------------------------------------------------------
    # 7.2 Warm‑start from the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        # linear interpolation to the required size
        dx_old = 2.0 / init.shape[0]
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx_old / 2.0
        dx_new = 2.0 / n
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx_new / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, S)

    # --------------------------------------------------------------
    # 7.3 Additional starting points (random binary / random continuous)
    starts = [init]

    # random binary start
    binary = np.zeros(n, dtype=float)
    idx = rng.choice(n, int(S), replace=False)
    binary[idx] = 1.0
    starts.append(binary)

    # random continuous start
    rnd = rng.rand(n)
    rnd = proj_capsimplex(rnd, S)
    starts.append(rnd)

    best_h = None
    best_val = np.inf

    # --------------------------------------------------------------
    # 7.4 Optimisation loop (one pass per start, time‑sharing)
    for h0 in starts:
        elapsed = time.time() - start
        if elapsed >= budget_s - 5.0:      # keep a tiny guard margin
            break

        remaining = budget_s - elapsed - 5.0

        # ------- Phase 1 : repeated LP refinement (≈60 % of the time) -------
        t_phase1 = remaining * 0.6
        h_lp, v_lp = lp_iterative_opt(h0.copy(), S, t_phase1, rng)

        # ------- Phase 2 : binary rounding and possible improvement ----------
        h_bin = round_to_binary(h_lp, S)
        v_bin = compute_c5(h_bin)

        # keep the better of the two
        if v_bin < v_lp:
            h_best_phase = h_bin
            v_best_phase = v_bin
        else:
            h_best_phase = h_lp
            v_best_phase = v_lp

        # ------- Phase 3 : cheap random local moves (remaining budget) -------
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 0.5
        if remaining > 0.1:
            h_final, v_final = random_local_search(h_best_phase,
                                                   v_best_phase,
                                                   remaining,
                                                   rng)
        else:
            h_final, v_final = h_best_phase, v_best_phase

        if v_final < best_val:
            best_h, best_val = h_final, v_final

    # ------------------------------------------------------------------
    # 7.5 Final safety projection (tiny numerical drift may appear)
    if best_h is None:
        best_h = init
        best_val = compute_c5(best_h)
    best_h = proj_capsimplex(best_h, S)
    final_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 7.6 Return the result
    return best_h, final_c5, n