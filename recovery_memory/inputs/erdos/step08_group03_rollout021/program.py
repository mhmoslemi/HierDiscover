# --------------------------------------------------------------
#  Erdős minimum‑overlap C5 optimisation driver (augmented)
# --------------------------------------------------------------

import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s}."""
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
# 3.  Smoothed maximum (β·log‑sum‑exp) – used by SLSQP
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Deterministic gradient hill‑climb (pairwise mass transfer)
def improved_gradient_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
    top_k: int = 80,
) -> (np.ndarray, float):
    """
    Pairwise mass‑transfer hill‑climb.
    For every (src,dst) pair the optimal transfer δ is found
    analytically (piecewise‑linear max of the overlap vector).
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    step = 0.45                # maximal allowed transfer in one move
    eps = 1e-14
    t0 = time.time()
    pad_len = n                # amount of zero‑padding on each side

    while time.time() - t0 < budget_sec:
        # --------------------------------------------------------------
        # (1) mismatch vector and the current worst shift
        m = mismatches(cur_h)                     # length 2n‑1
        worst_idx = int(np.argmax(m))
        worst_shift = worst_idx - (n - 1)         # ℓ* ∈ [-(n‑1),(n‑1)]

        # --------------------------------------------------------------
        # (2) sub‑gradient of the worst shift
        if worst_shift >= 0:
            h_plus = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[: n - worst_shift]])
        else:
            s = -worst_shift
            h_plus = np.concatenate([np.zeros(s), cur_h[: n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus          # shape (n,)

        # --------------------------------------------------------------
        # (3) source / destination candidates
        src_cand = np.where((grad > 1e-9) & (cur_h > 1e-12))[0]
        dst_cand = np.where((grad < -1e-9) & (cur_h < 1.0 - 1e-12))[0]

        if src_cand.size == 0 or dst_cand.size == 0:
            # random fallback (as in the original code)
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
                step = min(0.5, step * 1.07)
            else:
                step *= 0.93
            continue

        # keep only the most extreme candidates
        src_sorted = src_cand[np.argsort(-grad[src_cand])]
        dst_sorted = dst_cand[np.argsort(grad[dst_cand])]
        src_top = src_sorted[:top_k]
        dst_top = dst_sorted[:top_k]

        # occasional extra random diversification
        if src_cand.size > top_k and rng.rand() < 0.25:
            extra_src = rng.choice(src_cand, size=min(5, src_cand.size), replace=False)
            src_top = np.unique(np.concatenate([src_top, extra_src]))
        if dst_cand.size > top_k and rng.rand() < 0.25:
            extra_dst = rng.choice(dst_cand, size=min(5, dst_cand.size), replace=False)
            dst_top = np.unique(np.concatenate([dst_top, extra_dst]))

        # --------------------------------------------------------------
        # (4) padded version of the current vector – enables O(1) slice access
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        best_pair_val = cur_val
        best_pair_src = -1
        best_pair_dst = -1
        best_pair_delta = 0.0

        # --------------------------------------------------------------
        # (5) evaluate every candidate (src,dst) pair
        for src in src_top:
            src_vec = pad[src + 1 : src + 1 + 2 * n - 1]        # h_{src+ℓ}
            src_sum = src_vec + src_vec[::-1]                 # h_{src+ℓ}+h_{src‑ℓ}
            for dst in dst_top:
                if src == dst:
                    continue
                max_transfer = min(step, cur_h[src], 1.0 - cur_h[dst])
                if max_transfer <= 0.0:
                    continue
                dst_vec = pad[dst + 1 : dst + 1 + 2 * n - 1]
                dst_sum = dst_vec + dst_vec[::-1]

                # slope of each shift when moving δ from src to dst
                slope = src_sum - dst_sum                    # length 2n‑1

                # ------------------------------------------------------
                # optimal δ for this pair (piecewise‑linear max)
                b_star = m[worst_idx]                        # current worst value
                s_star = slope[worst_idx]                    # its slope (≤0)

                cand = [0.0, max_transfer]                   # always check the ends

                # intersections where another shift overtakes the current worst
                mask = (slope > s_star) & (m < b_star)
                if np.any(mask):
                    numer = m[mask] - b_star
                    denom = s_star - slope[mask]            # negative numbers
                    inter = numer / denom                    # positive intersections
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
        # (6) apply the best improving pair (if any)
        if best_pair_val < cur_val - eps:
            cur_h[best_pair_src] -= best_pair_delta
            cur_h[best_pair_dst] += best_pair_delta
            cur_val = best_pair_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
            step = min(0.5, step * 1.07)   # be a little bolder after success
        else:
            step *= 0.90                 # shrink step if no improvement

        # occasional re‑projection to keep feasibility
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Light generic hill‑climb (pure random transfers)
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
# 6.  Construction utilities
def random_binary_start(n: int, rng: np.random.RandomState) -> np.ndarray:
    """Binary vector with exactly n/2 ones (shuffled)."""
    half = n // 2
    v = np.zeros(n)
    v[:half] = 1.0
    rng.shuffle(v)
    return v


def smooth_cosine_start(n: int) -> np.ndarray:
    """Smooth cosine start:   h(x)=½(1+cos(π(x‑1)))   sampled on the grid."""
    x = np.linspace(0.0, 2.0, n, endpoint=False)
    h = 0.5 * (1.0 + np.cos(np.pi * (x - 1.0)))
    target = n // 2
    return proj_capsimplex(h, target)


def legendre_start(n: int) -> np.ndarray:
    """
    Legendre (quadratic‑residue) construction.
    Works when n‑1 is an odd prime (n is even).  The Legendre vector
    has exactly n/2 ones, we simply pad a trailing zero.
    """
    p = n - 1                      # prime length of the Legendre part
    residues = {pow(a, 2, p) for a in range(p)}
    leg = np.zeros(p, dtype=float)
    for i in range(p):
        if i in residues:
            leg[i] = 1.0
    h = np.concatenate([leg, np.zeros(1, dtype=float)])
    target = n // 2
    return proj_capsimplex(h, target)


# ----------------------------------------------------------------------
# 7.  LP refinement (global coordinated move)
def lp_refine(h: np.ndarray, step: float, target_sum: float) -> (np.ndarray, float, bool):
    """
    One linear‑programming refinement step.
    Solves
        min t
        s.t.  G·δ - t ≤ -m
              Σδ = 0
              -step ≤ δ_i ≤ step ,  -h_i ≤ δ_i ≤ 1‑h_i
    where G_{k,i}=1‑h_{i+k}‑h_{i‑k}.
    Returns the new vector, its C₅ value and a flag indicating improvement.
    """
    n = h.shape[0]
    m = mismatches(h)                     # length 2n‑1
    # ---- build the gradient matrix G (shape (2n‑1, n)) ----------
    idx = np.arange(n)[:, None]           # (n,1)
    shifts = np.arange(-(n - 1), n)       # (2n‑1,)
    # i+ℓ
    plus = idx + shifts
    valid_plus = (plus >= 0) & (plus < n)
    h_plus = np.zeros_like(plus, dtype=float)
    h_plus[valid_plus] = h[plus[valid_plus]]
    # i‑ℓ
    minus = idx - shifts
    valid_minus = (minus >= 0) & (minus < n)
    h_minus = np.zeros_like(minus, dtype=float)
    h_minus[valid_minus] = h[minus[valid_minus]]
    G = (1.0 - h_plus - h_minus).T        # (2n‑1, n)

    # ---- linear programme ------------------------------------
    # variables: δ_0 … δ_{n‑1} , t
    c = np.concatenate([np.zeros(n), [1.0]])                     # minimise t
    A_ub = np.hstack([G, -np.ones((2 * n - 1, 1))])              # G·δ - t ≤ -m
    b_ub = -m
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])       # Σδ = 0
    b_eq = np.array([0.0])

    # bounds for δ_i respecting both the step‑size and box constraints
    lower = np.maximum(-h, -step)
    upper = np.minimum(1.0 - h, step)
    bounds = [(float(lower[i]), float(upper[i])) for i in range(n)]
    bounds.append((None, None))                                 # t unrestricted

    # solve with HiGHS (fast and reliable)
    res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                     A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds, method='highs')
    if not res.success:
        return h, compute_c5(h), False

    delta = res.x[:n]
    t_val = res.x[-1]

    # apply the move, project back onto the capped simplex to clean up numerical drift
    new_h = proj_capsimplex(h + delta, target_sum)
    new_val = compute_c5(new_h)

    improved = new_val < compute_c5(h) - 1e-12
    return new_h, new_val, improved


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
    # ------------------------------------------------------------------
    # 8.1 Choose grid sizes – include several Legendre‑compatible sizes.
    prime_candidates = [
        599, 601, 607, 613, 617, 619, 631, 641, 643,
        647, 653, 659, 661, 673, 677, 683, 691, 701,
        709, 719, 727, 733, 739, 743, 751, 757, 761,
        769, 773, 787, 797, 809
    ]
    sizes = []
    for p in prime_candidates:
        n = p + 1
        if n <= 800:          # stay well below the 1 k sample limit
            sizes.append(n)
    # add a couple of modest even sizes for sanity checks
    sizes.extend([600, 620, 640])
    sizes = sorted(set(sizes))

    best_overall_h = None
    best_overall_val = np.inf
    best_n = None

    # ------------------------------------------------------------------
    # 8.2 Loop over chosen sizes (keep the best overall)
    for n in sizes:
        # early exit if time is almost exhausted
        if time.time() - start_time > budget_s - 5.0:
            break

        target_sum = n // 2
        dx = 2.0 / n

        # --------------------------------------------------------------
        # 8.3 Build a set of promising initial vectors
        initials = []

        # a) binary random start
        initials.append(random_binary_start(n, rng))

        # b) smooth cosine start
        initials.append(smooth_cosine_start(n))

        # c) Legendre start – only if n‑1 is prime
        if (n - 1) in set(prime_candidates):
            try:
                initials.append(legendre_start(n))
            except Exception:
                pass

        # d) pre‑supplied initial_h_values (if it matches the current size)
        try:
            init_h = np.asarray(initial_h_values, dtype=float)
            if init_h.shape[0] == n:
                initials.append(np.clip(init_h, 0.0, 1.0))
        except NameError:
            pass

        # --------------------------------------------------------------
        # 8.4 Project every start onto the feasible set and keep the best
        best_h = None
        best_val = np.inf
        for h0 in initials:
            h0 = proj_capsimplex(np.clip(h0, 0.0, 1.0), target_sum)
            val = compute_c5(h0)
            if val < best_val:
                best_h, best_val = h0, val

        # --------------------------------------------------------------
        # 8.5 Short SLSQP smoothing phase (10 % of remaining budget)
        elapsed = time.time() - start_time
        time_left = budget_s - elapsed - 30.0            # keep a safety margin
        time_for_slsqp = min(time_left * 0.10, 120.0)
        betas = [30.0, 200.0, 1000.0, 5000.0, 20000.0]

        t0 = time.time()
        for beta in betas:
            if time.time() - start_time > budget_s - 30.0:
                break
            if time.time() - t0 > time_for_slsqp:
                break

            def obj(x, b=beta):
                return smooth_max_obj(x, b)

            cons = ({"type": "eq", "fun": lambda x: np.sum(x) - target_sum},)
            bounds = [(0.0, 1.0)] * n
            try:
                res = opt.minimize(
                    obj,
                    best_h,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=cons,
                    options={"maxiter": 2000, "ftol": 1e-12, "disp": False},
                )
            except Exception:
                continue

            if res.success:
                cand = proj_capsimplex(res.x, target_sum)
                cand_val = compute_c5(cand)
                if cand_val < best_val:
                    best_h, best_val = cand, cand_val

        # --------------------------------------------------------------
        # 8.6 Main deterministic hill‑climb (dominant part of the budget)
        elapsed = time.time() - start_time
        time_left = budget_s - elapsed - 30.0
        if time_left > 0:
            best_h, best_val = improved_gradient_hill_climb(
                best_h,
                best_val,
                time_left,
                rng,
                top_k=120,                 # a slightly larger candidate set
            )

        # --------------------------------------------------------------
        # 8.7 Global LP refinement – iterate until improvement stalls
        lp_step = 0.30
        while True:
            if time.time() - start_time > budget_s - 15.0:
                break
            new_h, new_val, improved = lp_refine(best_h, lp_step, target_sum)
            if improved:
                best_h, best_val = new_h, new_val
                # keep the step size for the next LP (it worked)
                continue
            # no improvement – shrink the trust region
            lp_step *= 0.5
            if lp_step < 1e-5:
                break

        # --------------------------------------------------------------
        # 8.8 A few short random restarts to shake out remaining local minima
        while True:
            elapsed = time.time() - start_time
            time_left = budget_s - elapsed - 10.0
            if time_left < 8.0:
                break

            # fresh start: either binary random or a perturbed copy
            if rng.rand() < 0.7:
                h0 = random_binary_start(n, rng)
            else:
                noise = rng.normal(scale=0.03, size=n)
                h0 = best_h + noise
                h0 = np.clip(h0, 0.0, 1.0)

            h0 = proj_capsimplex(h0, target_sum)
            cur_val = compute_c5(h0)

            # brief hill‑climb (5 s) and then LP refinement
            h_tmp, val_tmp = improved_gradient_hill_climb(
                h0, cur_val, min(5.0, time_left * 0.5), rng, top_k=80
            )
            h_tmp, val_tmp, _ = lp_refine(h_tmp, lp_step, target_sum)

            if val_tmp < best_val - 1e-12:
                best_h, best_val = h_tmp, val_tmp

        # --------------------------------------------------------------
        # 8.9 Final polishing – a short generic hill‑climb
        leftover = max(0.0, budget_s - (time.time() - start_time) - 5.0)
        if leftover > 5.0:
            best_h, best_val = generic_hill_climb(best_h, best_val, leftover, rng)

        # --------------------------------------------------------------
        # 8.10 Clean‑up and store the best result for this grid size
        best_h = proj_capsimplex(best_h, target_sum)
        final_c5 = compute_c5(best_h)

        if final_c5 < best_overall_val:
            best_overall_h, best_overall_val, best_n = best_h, final_c5, n

    # ------------------------------------------------------------------
    # 8.11 Fallback (should never be needed)
    if best_overall_h is None:
        n = 600
        best_overall_h = random_binary_start(n, rng)
        best_overall_h = proj_capsimplex(best_overall_h, n // 2)
        best_overall_val = compute_c5(best_overall_h)
        best_n = n

    # ------------------------------------------------------------------
    # 8.12 Return the best construction found
    best_overall_h = proj_capsimplex(best_overall_h, best_n // 2)
    return best_overall_h, best_overall_val, best_n