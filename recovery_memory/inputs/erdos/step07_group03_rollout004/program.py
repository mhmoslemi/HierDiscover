import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s} (bisection on λ)."""
    lo = -np.max(v) - 1.0
    hi = np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) / 2.0
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) / 2.0, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2.  Correlation and C5 evaluation
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full correlation vector m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C5 for the step‑function h."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Smooth approximation of the max (used for an SLSQP warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Deterministic gradient hill‑climb (original, but top_k is a parameter)
def improved_gradient_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
    top_k: int = 20,
) -> (np.ndarray, float):
    """
    Moves mass from a source with a positive gradient of the worst shift
    to a destination with a negative gradient.  For each (src,dst) pair the
    optimal transfer amount δ is computed analytically.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    step = 0.4                # maximal allowed transfer in one move
    eps = 1e-14
    t0 = time.time()
    pad_len = n                # padding length for convenient slicing

    while time.time() - t0 < budget_sec:
        # --------------------------------------------------------------
        # 1) current mismatch vector and worst shift
        m = mismatches(cur_h)                 # length 2n‑1
        worst_idx = int(np.argmax(m))
        worst_shift = worst_idx - (n - 1)     # ℓ* in [-(n‑1),(n‑1)]

        # --------------------------------------------------------------
        # 2) sub‑gradient of the worst shift (eq. (2) of the write‑up)
        if worst_shift >= 0:
            h_plus = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[: n - worst_shift]])
        else:
            s = -worst_shift
            h_plus = np.concatenate([np.zeros(s), cur_h[: n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus          # shape (n,)

        # --------------------------------------------------------------
        # 3) candidate source / target indices
        src_cand = np.where((grad > 1e-9) & (cur_h > 1e-12))[0]
        dst_cand = np.where((grad < -1e-9) & (cur_h < 1.0 - 1e-12))[0]

        if src_cand.size == 0 or dst_cand.size == 0:
            # fallback: random transfer
            i, j = rng.randint(n, size=2)
            if i == j:
                continue
            max_transfer = min(step, cur_h[i], 1.0 - cur_h[j])
            if max_transfer <= 0.0:
                continue
            delta = rng.rand() * max_transfer
            trial = cur_h.copy()
            trial[i] -= delta
            trial[j] += delta
            val = compute_c5(trial)
            if val < cur_val - eps:
                cur_h, cur_val = trial, val
                if val < best_val:
                    best_h, best_val = trial.copy(), val
                step = min(0.5, step * 1.05)
            else:
                step *= 0.93
            continue

        # keep only the most extreme candidates (speed vs quality)
        src_sorted = src_cand[np.argsort(-grad[src_cand])]
        dst_sorted = dst_cand[np.argsort(grad[dst_cand])]
        src_top = src_sorted[:top_k]
        dst_top = dst_sorted[:top_k]

        if src_cand.size > top_k and rng.rand() < 0.3:
            extra_src = rng.choice(src_cand, size=min(5, src_cand.size), replace=False)
            src_top = np.unique(np.concatenate([src_top, extra_src]))
        if dst_cand.size > top_k and rng.rand() < 0.3:
            extra_dst = rng.choice(dst_cand, size=min(5, dst_cand.size), replace=False)
            dst_top = np.unique(np.concatenate([dst_top, extra_dst]))

        # --------------------------------------------------------------
        # 4) padded version of the current vector – enables O(1) slice access
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        best_pair_val = cur_val
        best_pair_src = -1
        best_pair_dst = -1
        best_pair_delta = 0.0

        # --------------------------------------------------------------
        # 5) evaluate every candidate (src,dst) pair
        for src in src_top:
            src_vec = pad[src + 1 : src + 2 * n]           # h_{src+ℓ}
            src_sum = src_vec + src_vec[::-1]             # h_{src+ℓ}+h_{src-ℓ}
            for dst in dst_top:
                if src == dst:
                    continue
                max_transfer = min(step, cur_h[src], 1.0 - cur_h[dst])
                if max_transfer <= 0.0:
                    continue
                dst_vec = pad[dst + 1 : dst + 2 * n]
                dst_sum = dst_vec + dst_vec[::-1]

                # slope of each shift when moving δ from src to dst
                slope = src_sum - dst_sum                # length 2n‑1

                # ------------------------------------------------------
                # optimal δ for this pair (piecewise‑linear max)
                b_star = m[worst_idx]                    # current worst value
                s_star = slope[worst_idx]                # its slope (≤0)

                cand = [0.0, max_transfer]               # always check the ends

                # intersections where another shift overtakes the current worst
                mask = (slope > s_star) & (m < b_star)
                if np.any(mask):
                    numer = m[mask] - b_star
                    denom = s_star - slope[mask]          # negative numbers
                    inter = numer / denom                 # positive intersection values
                    good = (inter > 0.0) & (inter < max_transfer)
                    if np.any(good):
                        cand.extend(inter[good].tolist())

                cand = np.unique(cand)
                # new maximum for each candidate δ
                new_vals = np.max(m[None, :] + slope[None, :] * cand[:, None], axis=1)
                idx_best = np.argmin(new_vals)
                new_val = new_vals[idx_best]
                delta = cand[idx_best]

                if new_val < best_pair_val - eps:
                    best_pair_val = new_val
                    best_pair_src = src
                    best_pair_dst = dst
                    best_pair_delta = delta

        # --------------------------------------------------------------
        # 6) apply the best improving pair (if any)
        if best_pair_val < cur_val - eps:
            cur_h[best_pair_src] -= best_pair_delta
            cur_h[best_pair_dst] += best_pair_delta
            cur_val = best_pair_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
            step = min(0.5, step * 1.07)   # be a little bolder after success
        else:
            step *= 0.90                 # shrink step if no improvement

        # occasional re‑projection to stay feasible
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Light generic hill‑climb (kept for the final polishing stage)
def generic_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """Random transfer of a small amount of mass between two coordinates."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    step = 0.25
    eps = 1e-14
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_transfer = min(step, cur_h[i], 1.0 - cur_h[j])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < cur_val - eps:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.4, step * 1.03)
        else:
            step *= 0.97
    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Simulated‑annealing fine‑tuning (unchanged, kept for safety)
def simulated_annealing(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Simple SA: repeatedly move a small amount of mass from a source
    (where decreasing h reduces the worst shift) to a destination
    (where increasing h reduces the worst shift).  Worsening moves are
    accepted with a temperature that decays logarithmically.
    """
    n = h.shape[0]
    target_sum = n // 2
    cur_h = h.copy()
    cur_val = cur_val
    best_h = h.copy()
    best_val = cur_val

    # SA schedule
    T0 = 0.02                       # initial temperature
    T = T0
    decay = 0.9995                  # per‑iteration decay
    max_step = 0.5                  # maximal transfer in one move
    min_step = 0.005                # lower bound for the step size
    step = max_step
    eps = 1e-14
    t0 = time.time()
    it = 0

    while time.time() - t0 < budget_sec:
        # current worst shift and its gradient
        m = mismatches(cur_h)
        worst_idx = int(np.argmax(m))
        shift = worst_idx - (n - 1)

        # gradient of the worst shift
        if shift >= 0:
            h_plus = np.concatenate([cur_h[shift:], np.zeros(shift)])
            h_minus = np.concatenate([np.zeros(shift), cur_h[: n - shift]])
        else:
            s = -shift
            h_plus = np.concatenate([np.zeros(s), cur_h[: n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus      # shape (n,)

        # source = positive gradient (decreasing it would raise the max,
        # therefore we *remove* mass from a positive‑gradient point)
        src_cand = np.where((grad > 1e-9) & (cur_h > 1e-12))[0]
        # destination = negative gradient (increasing it would lower the max)
        dst_cand = np.where((grad < -1e-9) & (cur_h < 1.0 - 1e-12))[0]

        if src_cand.size == 0 or dst_cand.size == 0:
            # fall back to completely random pair
            src = rng.randint(n)
            dst = rng.randint(n)
            while dst == src:
                dst = rng.randint(n)
        else:
            # bias the random choice by the magnitude of the gradient
            ws = grad[src_cand]
            ws = ws / ws.sum()
            src = rng.choice(src_cand, p=ws)
            wd = -grad[dst_cand]
            wd = wd / wd.sum()
            dst = rng.choice(dst_cand, p=wd)

        max_transfer = min(step, cur_h[src], 1.0 - cur_h[dst])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer

        trial = cur_h.copy()
        trial[src] -= delta
        trial[dst] += delta
        if rng.rand() < 0.001:                # occasional re‑projection
            trial = proj_capsimplex(trial, target_sum)

        new_val = compute_c5(trial)
        dE = new_val - cur_val
        if dE < 0 or rng.rand() < np.exp(-dE / max(T, 1e-12)):
            cur_h, cur_val = trial, new_val
            if new_val < best_val:
                best_h, best_val = trial.copy(), new_val

        # schedule updates
        T *= decay
        it += 1
        if it % 1000 == 0:
            step = max(min_step, step * 0.98)

    return best_h, best_val


# ----------------------------------------------------------------------
# 7.  Linear‑programming based refinement
def build_lp_matrices(h: np.ndarray):
    """
    Build the matrices for the linear‑approximation LP.
    For each shift ℓ∈[−(n‑1),…,n‑1] we have a constraint
        Σ_i (1−h_{i+ℓ}−h_{i‑ℓ})·h_i  –  t  ≤  – Σ_i h_i·h_{i+ℓ}
    which linearises the max‑overlap objective around the current point.
    Returns (A_ub, b_ub) ready for scipy.optimize.linprog.
    """
    n = h.shape[0]
    # self‑correlation of h (used on the right‑hand side)
    corr = np.correlate(h, h, mode="full")           # length 2n‑1, index ℓ+(n‑1)

    rows = 2 * n - 1
    G = np.empty((rows, n), dtype=np.float64)

    # build the gradient rows
    for idx, shift in enumerate(range(-(n - 1), n)):
        if shift >= 0:
            forward = np.concatenate([h[shift:], np.zeros(shift)])
            backward = np.concatenate([np.zeros(shift), h[: n - shift]])
        else:
            s = -shift
            forward = np.concatenate([np.zeros(s), h[: n - s]])
            backward = np.concatenate([h[s:], np.zeros(s)])
        G[idx, :] = 1.0 - forward - backward

    # A_ub has an extra column for the variable t (coefficient –1)
    A_ub = np.hstack([G, -np.ones((rows, 1), dtype=np.float64)])
    b_ub = -corr                     # right‑hand side (negative self‑correlation)
    return A_ub, b_ub


def lp_refine(
    h: np.ndarray,
    target_sum: int,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Repeatedly solve a linear‑program that linearises the max‑overlap
    constraints around the current point.  If the LP does not improve,
    a short line‑search or a tiny random perturbation is tried.
    """
    n = len(h)
    cur_h = h.copy()
    cur_val = compute_c5(cur_h)
    start = time.time()
    eps = 1e-12

    while time.time() - start < budget_sec:
        A_ub, b_ub = build_lp_matrices(cur_h)

        # objective: minimise t
        c = np.zeros(n + 1, dtype=np.float64)
        c[-1] = 1.0

        # bounds for h_i and t
        bounds = [(0.0, 1.0)] * n + [(0.0, None)]

        # equality Σ h_i = target_sum
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([target_sum], dtype=np.float64)

        # solve
        res = opt.linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            break

        new_h = res.x[:-1]                     # ignore the t‑variable
        new_val = compute_c5(new_h)

        if new_val < cur_val - eps:
            cur_h, cur_val = new_h, new_val
            continue

        # line‑search between the two points
        direction = new_h - cur_h
        improved = False
        for alpha in (0.5, 0.25, 0.125, 0.0625):
            cand = cur_h + alpha * direction
            cand = np.clip(cand, 0.0, 1.0)
            cand = proj_capsimplex(cand, target_sum)
            val = compute_c5(cand)
            if val < cur_val - eps:
                cur_h, cur_val = cand, val
                improved = True
                break
        if improved:
            continue

        # tiny random jitter – occasionally helps escape a stall
        i = rng.randint(n)
        delta = (rng.rand() - 0.5) * 0.02
        cand = cur_h.copy()
        cand[i] = np.clip(cand[i] + delta, 0.0, 1.0)
        cand = proj_capsimplex(cand, target_sum)
        val = compute_c5(cand)
        if val < cur_val - eps:
            cur_h, cur_val = cand, val
            continue

        # nothing helped – stop
        break

    return cur_h, cur_val


# ----------------------------------------------------------------------
# 8.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) satisfying the
    Erdős minimum‑overlap constraints and (hopefully) beating the target
    0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 8.1 Discretisation – 600 points (the original grid)
    n = 600
    if n % 2 != 0:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 8.2 Warm start – use the supplied construction (or interpolate)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 8.3 Light SLSQP warm‑up (smooth max) – 15 % of the total budget
    time_for_slsqp = min(budget_s * 0.15, 30.0)
    betas = [30.0, 100.0, 500.0, 2000.0, 8000.0,
             20000.0, 50000.0, 100000.0, 200000.0]

    t0 = time.time()
    for beta in betas:
        if time.time() - start_time > budget_s - 70.0:   # keep margin
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({"type": "eq", "fun": lambda x: np.sum(x) - target_sum},)
        bounds = [(0.0, 1.0)] * n
        opts = {"maxiter": 4000, "ftol": 1e-12, "disp": False}
        try:
            res = opt.minimize(
                obj,
                best_h,
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options=opts,
            )
        except Exception:
            continue

        if res.success:
            cand = proj_capsimplex(res.x, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < best_c5:
                best_h, best_c5 = cand, cand_val

    # --------------------------------------------------------------
    # 8.4 Main deterministic gradient hill‑climb (few restarts)
    elapsed = time.time() - start_time
    time_left = budget_s - elapsed - 25.0          # reserve for LP + final polishing
    if time_left > 5.0:
        n_restarts = max(1, int(time_left // 30.0))
        per_restart = time_left / n_restarts
        cur_h = best_h.copy()
        cur_val = best_c5

        for _ in range(n_restarts):
            h_opt, val_opt = improved_gradient_hill_climb(
                cur_h, cur_val, per_restart, rng, top_k=70
            )
            if val_opt < best_c5:
                best_h, best_c5 = h_opt.copy(), val_opt
                cur_h, cur_val = best_h.copy(), best_c5
            else:
                # fresh random start for the next restart
                rand_vec = rng.rand(n)
                cur_h = proj_capsimplex(rand_vec, target_sum)
                cur_val = compute_c5(cur_h)

    # --------------------------------------------------------------
    # 8.5 Linear‑programming refinement (the new ingredient)
    elapsed = time.time() - start_time
    time_left = budget_s - elapsed - 8.0
    if time_left > 5.0:
        best_h, best_c5 = lp_refine(best_h, target_sum, time_left, rng)

    # --------------------------------------------------------------
    # 8.6 Light generic hill‑climb for the final few seconds
    leftover = max(0.0, budget_s - (time.time() - start_time) - 1.0)
    if leftover > 2.0:
        best_h, best_c5 = generic_hill_climb(best_h, best_c5, leftover, rng)

    # --------------------------------------------------------------
    # 8.7 Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 8.8 Return the solution
    return best_h, final_c5, n