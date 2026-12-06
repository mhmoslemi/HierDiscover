# --------------  imports  ----------------------------------------------
import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# 1 – projection onto the capped simplex
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of a vector onto the set
        {x | 0 ≤ x ≤ 1,  Σ x = s }.
    """
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) * 0.5
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    lam = (lo + hi) * 0.5
    return np.clip(v - lam, 0.0, 1.0)

# ----------------------------------------------------------------------
# 2 – mismatch (cross‑correlation) and the discrete C5 value
def mismatches(h: np.ndarray) -> np.ndarray:
    """
    Full discrete cross‑correlation of h with (1‑h).
    Returns a vector of length 2·n‑1,
    where the centre element corresponds to shift ℓ = 0.
    """
    return np.correlate(h, 1.0 - h, mode='full')

def compute_c5(h: np.ndarray) -> float:
    """
    Exact discrete C5 for the step‑function defined by the samples in h.
    """
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx

# ----------------------------------------------------------------------
# 3 – smooth approximation of the maximum (used for the outer optimiser)
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """
    β·log‑sum‑exp provides a smooth approximation to max ℓ m_ℓ .
    """
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta

# ----------------------------------------------------------------------
# 4 – simulated‑annealing hill‑climbing (larger budget version)
def hill_climb_sa(h: np.ndarray,
                  cur_val: float,
                  budget_sec: float,
                  rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Random‑mass‑transfer hill‑climbing with occasional uphill moves
    (simulated annealing).  The feasibility (0 ≤ h ≤ 1,
    Σh = n/2) is preserved by construction.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val

    cur_h = h.copy()
    cur_val = cur_val

    # annealing parameters
    T = 1.0e-3                # initial temperature
    Tmin = 1.0e-9
    decay = 0.9999

    t0 = time.time()
    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue

        # always move mass from the larger entry to the smaller one
        if cur_h[i] < cur_h[j]:
            i, j = j, i

        max_transfer = min(cur_h[i], 1.0 - cur_h[j])
        if max_transfer <= 0.0:
            continue

        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta

        val = compute_c5(trial)
        diff = val - cur_val

        if diff < 0.0 or rng.rand() < np.exp(-diff / max(T, Tmin)):
            # accept move
            cur_h = trial
            cur_val = val
            if val < best_val:
                best_h = trial.copy()
                best_val = val

        # cool down
        T = max(T * decay, Tmin)

    # final safety projection (should be unnecessary but keeps the guarantees)
    best_h = np.clip(best_h, 0.0, 1.0)
    best_h = proj_capsimplex(best_h, target_sum)
    best_val = compute_c5(best_h)
    return best_h, best_val


# ----------------------------------------------------------------------
# 5 – gradient‑swap local improvement (targeting the worst shift)
def gradient_swap_local(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Transfer mass from positions that increase the worst overlap
    to positions that decrease it (using the sub‑gradient of the max).
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)
        max_val = m.max()
        # pick one of the maximal shifts (deterministic – fine)
        idx = np.flatnonzero(m == max_val)[0]
        ell = idx - (n - 1)               # integer shift ℓ

        # sub‑gradient of the worst shift
        g = np.zeros_like(best_h)
        if ell >= 0:
            g[:n - ell] += (1.0 - best_h[ell:])
            g[ell:]    -= best_h[:n - ell]
        else:
            a = -ell
            g[a:]      += (1.0 - best_h[:n - a])
            g[:n - a]  -= best_h[a:]

        donor_mask = (g > 1e-12) & (best_h > 1e-12)
        recv_mask  = (g < -1e-12) & (best_h < 1.0 - 1e-12)

        if not donor_mask.any() or not recv_mask.any():
            break

        donors = np.flatnonzero(donor_mask)
        recvs  = np.flatnonzero(recv_mask)

        donor = donors[np.argmax(g[donors])]
        recv  = recvs[np.argmin(g[recvs])]

        max_transfer = min(best_h[donor], 1.0 - best_h[recv])
        if max_transfer <= 0.0:
            continue

        delta = rng.rand() * max_transfer
        trial = best_h.copy()
        trial[donor] -= delta
        trial[recv]  += delta

        val = compute_c5(trial)
        if val < best_val - 1e-13:
            best_h = trial
            best_val = val

    best_h = np.clip(best_h, 0.0, 1.0)
    best_h = proj_capsimplex(best_h, target_sum)
    best_val = compute_c5(best_h)
    return best_h, best_val


# ----------------------------------------------------------------------
# 6 – projected gradient descent on the smooth max (large β)
def projected_gradient_smooth(h: np.ndarray,
                              beta: float,
                              max_iter: int,
                              init_step: float,
                              rng: np.random.RandomState) -> np.ndarray:
    """PGD on β·log‑sum‑exp; after each step we project onto the capped simplex."""
    n = h.shape[0]
    target_sum = n / 2.0
    x = h.copy()
    step = init_step

    for _ in range(max_iter):
        m = mismatches(x)
        scaled = beta * m
        scaled_max = np.max(scaled)
        w = np.exp(scaled - scaled_max)
        w /= w.sum()

        grad = np.zeros_like(x)
        for ell in range(-(n - 1), n):
            w_ell = w[ell + (n - 1)]
            if w_ell == 0.0:
                continue
            if ell >= 0:
                grad[:n - ell] += w_ell * (1.0 - x[ell:])
                grad[ell:]    -= w_ell * x[:n - ell]
            else:
                a = -ell
                grad[a:]      += w_ell * (1.0 - x[:n - a])
                grad[:n - a]  -= w_ell * x[a:]

        y = proj_capsimplex(x - step * grad, target_sum)

        if smooth_max_obj(y, beta) < smooth_max_obj(x, beta):
            x = y
            step = min(step * 1.3, 1.0)
        else:
            step *= 0.5
            if step < 1e-8:
                break
    return proj_capsimplex(x, target_sum)


# ----------------------------------------------------------------------
# 7 – linear‑programming based descent (new)
def lp_descent_local(h: np.ndarray,
                     cur_val: float,
                     budget_sec: float,
                     rng: np.random.RandomState,
                     max_step: float = 0.07) -> (np.ndarray, float):
    """
    Linear‑programming improvement.
    We linearise every overlap and minimise the worst one by solving a small LP.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    # pre‑allocate coefficient matrix to avoid repeated allocation if we only
    # change a few rows – here we rebuild each iteration because the gradient
    # changes, but the shape stays the same.
    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)                # shape (2n‑1,)
        # build gradient matrix G (rows = shifts, cols = variables)
        G = np.zeros((2 * n - 1, n), dtype=np.float64)
        for ell in range(-(n - 1), n):
            row = ell + (n - 1)
            if ell >= 0:
                # left part: ∂/∂h_i of h_i·(1‑h_{i+ℓ})
                G[row, :n - ell] += (1.0 - best_h[ell:])
                # right part: ∂/∂h_{i+ℓ}
                G[row, ell:]      -= best_h[:n - ell]
            else:
                a = -ell
                G[row, a:]        += (1.0 - best_h[:n - a])
                G[row, :n - a]    -= best_h[a:]

        # ---- LP formulation  -------------------------------------------------
        # variables: Δ_0 … Δ_{n‑1},  t
        # minimise t
        c = np.concatenate([np.zeros(n), [1.0]])

        # inequalities:  G·Δ  - t ≤ -m
        A_ub = np.hstack([G, -np.ones((2 * n - 1, 1))])
        b_ub = -m

        # equality: sum Δ_i = 0   (preserve total mass)
        A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
        b_eq = np.array([0.0])

        # bounds for Δ_i  (respect box constraints and optional max_step)
        bounds = []
        for i in range(n):
            lo = max(-best_h[i], -max_step)
            hi = min(1.0 - best_h[i], max_step)
            bounds.append((lo, hi))
        bounds.append((None, None))       # t is free (no upper bound)

        # solve the LP
        res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds,
                      method='highs',
                      options={'presolve': True, 'time_limit': int(budget_sec)})
        if not res.success:
            # LP failed – exit the loop
            break

        delta = res.x[:n]
        t_candidate = res.x[-1]

        # if the linearised bound does not improve, stop early
        if t_candidate >= best_val - 1e-12:
            break

        # try the full step first
        trial = best_h + delta
        trial = np.clip(trial, 0.0, 1.0)
        trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)

        improved = False
        if val < best_val:
            best_h, best_val = trial, val
            improved = True
        else:
            # backtrack with a simple line‑search
            for alpha in (0.5, 0.25, 0.125, 0.0625):
                trial2 = best_h + alpha * delta
                trial2 = np.clip(trial2, 0.0, 1.0)
                trial2 = proj_capsimplex(trial2, target_sum)
                val2 = compute_c5(trial2)
                if val2 < best_val:
                    best_h, best_val = trial2, val2
                    improved = True
                    break

        if not improved:
            # No improvement – stop the LP refinement
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 8 – main entry point
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) where
        h_values – a feasible 1‑D numpy array,
        c5_bound – the achieved upper bound on C₅,
        n_points – the discretisation size.
    """
    rng = np.random.RandomState(seed)
    t_start = time.time()

    # --------------------------------------------------------------
    # 1. discretisation
    # use the size of the supplied initial vector if it exists, else 400
    try:
        init_vec = np.asarray(initial_h_values, dtype=float)
        n = init_vec.shape[0]
    except Exception:
        n = 400
        init_vec = None

    target_sum = n / 2.0
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 2. build a collection of feasible starting points (box‑constraints only)
    init_candidates = []

    # 2a) supplied construction (if any)
    if init_vec is not None and init_vec.shape[0] == n:
        init_candidates.append(init_vec.copy())
    else:
        # nothing usable – generate a few random feasible vectors
        pass

    # 2b) simple analytic shape – linear decrease from 1 to 0
    lin = np.linspace(1.0, 0.0, n)
    lin = proj_capsimplex(lin, target_sum)
    init_candidates.append(lin)

    # 2c) a cosine bump
    xs = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
    cos = 0.5 * (1.0 + np.cos(np.pi * (xs - 1.0)))
    cos = proj_capsimplex(cos, target_sum)
    init_candidates.append(cos)

    # 2d) a few random feasible vectors
    for _ in range(3):
        rnd = rng.rand(n)
        rnd = proj_capsimplex(rnd, target_sum)
        init_candidates.append(rnd)

    # --------------------------------------------------------------
    # 3. quick SLSQP optimisation on the smooth objective (few β’s, few iter.)
    betas = [5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0]
    best_h = None
    best_c5 = np.inf

    # safety margin for the intensive search later
    safety_margin = 60.0
    time_limit = budget_s - safety_margin

    bounds = [(0.0, 1.0)] * n
    eq_cons = ({
        'type': 'eq',
        'fun': lambda x: np.sum(x) - target_sum
    },)

    for beta in betas:
        if time.time() - t_start > time_limit:
            break
        starts = init_candidates if best_h is None else [best_h]
        for start in starts:
            if time.time() - t_start > time_limit:
                break
            res = opt.minimize(lambda x: smooth_max_obj(x, beta),
                               start,
                               method='SLSQP',
                               bounds=bounds,
                               constraints=eq_cons,
                               options={'maxiter': 800,
                                        'ftol': 1e-9,
                                        'disp': False})
            if not res.success:
                continue
            h_opt = proj_capsimplex(res.x, target_sum)
            c5_val = compute_c5(h_opt)
            if c5_val < best_c5:
                best_c5 = c5_val
                best_h = h_opt.copy()

    # fallback – should never happen
    if best_h is None:
        best_h = proj_capsimplex(rng.rand(n), target_sum)
        best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 4. intensive local optimisation – gradient‑swap + PGD
    remaining = max(0.0, budget_s - (time.time() - t_start) - 25.0)
    if remaining > 0.0:
        # first a short gradient‑swap phase
        best_h, best_c5 = gradient_swap_local(best_h, best_c5,
                                              remaining * 0.4, rng)
        # then a few PGD steps with very large β
        remain2 = max(0.0, budget_s - (time.time() - t_start) - 15.0)
        if remain2 > 0.0:
            for beta_pg in [2000.0, 5000.0, 10000.0]:
                if time.time() - t_start > budget_s - 5.0:
                    break
                best_h = projected_gradient_smooth(best_h, beta_pg,
                                                   max_iter=300,
                                                   init_step=0.5,
                                                   rng=rng)
                best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 5. long simulated‑annealing hill‑climbing (the main work‑horse)
    remaining = max(0.0, budget_s - (time.time() - t_start) - 2.0)
    if remaining > 0.0:
        while time.time() - t_start < budget_s - 2.0:
            slice_budget = min(remaining, 30.0)   # at most 30 s per SA run
            if slice_budget <= 0.0:
                break
            best_h, best_c5 = hill_climb_sa(best_h, best_c5,
                                            slice_budget, rng)
            # a tiny perturbation step helps to escape deep plateaux
            pert = best_h + 0.02 * (rng.rand(n) - 0.5)   # ±1 %
            pert = np.clip(pert, 0.0, 1.0)
            pert = proj_capsimplex(pert, target_sum)
            pert_val = compute_c5(pert)
            if pert_val < best_c5:
                best_h, best_c5 = pert, pert_val

            remaining = max(0.0, budget_s - (time.time() - t_start) - 2.0)

    # --------------------------------------------------------------
    # 6. final fine‑tuning (gradient‑swap)
    remaining = max(0.0, budget_s - (time.time() - t_start) - 0.5)
    if remaining > 0.0:
        best_h, best_c5 = gradient_swap_local(best_h, best_c5,
                                              remaining * 0.5, rng)

    # --------------------------------------------------------------
    # 7. new LP‑based refinement
    remaining = max(0.0, budget_s - (time.time() - t_start) - 0.2)
    if remaining > 0.0:
        best_h, best_c5 = lp_descent_local(best_h, best_c5,
                                           remaining, rng,
                                           max_step=0.07)

    # --------------------------------------------------------------
    # 8. final projection & return
    best_h = np.clip(best_h, 0.0, 1.0)
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n