"""
propose_candidate – hybrid optimizer for the step‑function attack.

The optimiser works in three stages:

1. **Diverse warm‑starts** – a small library of parametric families
   (uniform, V‑shaped, piecewise‑constant, Dirichlet / Gamma draws,
   pure random vectors) is evaluated and the best vector is kept as
   the initial point.

2. **Projected sub‑gradient descent on the true max‑convolution**.
   The exact sub‑gradient of  max_i (a∗a)_i  is obtained by a
   binary mask of the maximal entries and a single convolution.
   The descent direction is projected onto the hyper‑plane
   Σa = √(2·n) and onto the non‑negative simplex.
   Momentum, a diminishing step‑size schedule and occasional jitter
   help to escape plateaus.

   Every few hundred iterations a *partner* linear programme is solved:
   maximise Σ g_j  subject to g≥0 and (a∗g)_i ≤ M  (M = current max‑convolution).
   The solution g is renormalised and mixed with the current a –
   this is exactly the LP step described in the state‑of‑the‑art paper
   and often yields a significant drop in the objective.

3. **Cheap mass‑transfer hill climbing** – the remaining time budget is
   spent moving a tiny amount of mass from one index to another.
   Improvements are kept.

All steps respect the 1000 s budget, print occasional progress messages
and finally return the best sequence (as a plain ``list[float]``) found.
"""

import math
import time
import random
import numpy as np

# --------------------------------------------------------------------
# Helper – projection onto the simplex {x ≥ 0, Σx = s}
# --------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    # sort v in descending order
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


# --------------------------------------------------------------------
# Helper – evaluate a candidate (scales to the required L1‑norm first)
# --------------------------------------------------------------------
def eval_candidate(raw: np.ndarray, target_sum: float) -> float:
    """Scale ``raw`` to have L1‑norm ``target_sum`` and evaluate it."""
    total = raw.sum()
    if total <= 0.0:
        return float("inf")
    cand = raw * (target_sum / total)
    return evaluate_sequence(cand.tolist())   # evaluate_sequence is provided by the platform


# --------------------------------------------------------------------
# Helper – exact sub‑gradient of the max‑convolution
# --------------------------------------------------------------------
def subgradient_max(seq: np.ndarray) -> np.ndarray:
    """
    Compute a sub‑gradient of  max_i (seq∗seq)_i .
    The gradient is 2·(rev(seq)∗w) where w is a binary mask of the
    maximal convolution entries.
    """
    n = seq.size
    conv = np.convolve(seq, seq)               # length 2n‑1
    max_val = conv.max()
    mask = (conv == max_val).astype(float)     # binary mask (may have several max positions)
    # convolution rev(seq) * mask
    rev = seq[::-1]
    tmp = np.convolve(rev, mask, mode="full")  # length n+(2n‑1)‑1 = 3n‑2
    grad = 2.0 * tmp[n - 1:n - 1 + n]          # extract the n relevant entries
    return grad


# --------------------------------------------------------------------
# Helper – linear‑programming partner (maximise Σg_j  s.t.  a∗g ≤ M)
# --------------------------------------------------------------------
def lp_partner(a: np.ndarray, M: float):
    """
    Solve   maximise Σ g_j
            subject to g ≥ 0, (a∗g)_i ≤ M  for all i.
    Returns the optimal g (or ``None`` if the solver fails).
    """
    from scipy.optimize import linprog
    from scipy.linalg import toeplitz

    n = a.size
    # Build the convolution matrix (2n‑1) × n  :  (a∗g)_i = Σ_j A[i,j]·g_j
    # Using a Toeplitz matrix with the first column = a padded with zeros,
    # and the first row = [a[0], 0, 0, …].
    col = np.r_[a, np.zeros(n - 1)]
    row = np.r_[a[0], np.zeros(2 * n - 2)]
    A = toeplitz(col, row)[: 2 * n - 1, :n]

    c = -np.ones(n)                         # maximise Σg  <=> minimise -Σg
    b_ub = np.full(2 * n - 1, M)
    bounds = [(0, None)] * n                 # g_j ≥ 0

    # Highs is fast and robust for modest‑size LPs
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method="highs", options={"presolve": True})
    if res.success:
        return res.x
    return None


# --------------------------------------------------------------------
# Main optimiser – the function required by the framework
# --------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: float = 1000.0,
                     **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence``.  Returns the best sequence found as a plain list.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2          # tiny safety margin

    # ----------------------------------------------------------------
    # Choose a problem size.  1500 gives a good trade‑off between
    # expressive power and LP solve time.
    # ----------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 1500
        init_seq = None

    target_sum = math.sqrt(2.0 * n)                # the L1‑norm used by the scorer

    # ----------------------------------------------------------------
    # Phase 1 – generate a pool of warm‑starts and pick the best one
    # ----------------------------------------------------------------
    best_seq = None
    best_score = float("inf")

    def try_candidate(cand: np.ndarray, label: str = "") -> None:
        """Scale ``cand`` to the target L1‑norm, evaluate it and keep it if it improves."""
        nonlocal best_seq, best_score
        score = eval_candidate(cand, target_sum)
        if score < best_score:
            best_score = score
            best_seq = cand * (target_sum / cand.sum())    # store the normalised version
            print(f"[{label}] new best = {score:.6f}")

    # 1. Uniform baseline
    uniform = np.full(n, target_sum / n)
    try_candidate(uniform, "uniform")

    # 2. V‑shaped families   a_i = 1/(1+β·dist_i)^p
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    betas = np.logspace(-3, 1.0, 40)     # 0.001 … 10  (more fine‑grained than before)
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            try_candidate(cand, f"Vshape p={p} β={beta:.4f}")

    # 3. Piecewise constant (large outer blocks, small inner block)
    outer_fracs = [0.02, 0.04, 0.07, 0.10, 0.15]
    outer_masses = [0.5, 0.7, 0.85]
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for mass in outer_masses:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            try_candidate(cand, f"piecewise outer={outer_sz} mass={mass:.2f}")

    # 4. Symmetrised Dirichlet / Gamma draws
    alphas = [0.1, 0.3, 0.7, 1.0, 2.0, 5.0]
    for alpha in alphas:
        raw = np.random.gamma(alpha, size=n)
        sym = (raw + raw[::-1]) * 0.5          # enforce exact symmetry
        try_candidate(sym, f"gamma α={alpha}")

    # 5. Pure random starts (help escaping local minima)
    for i in range(12):
        cand = np.random.rand(n)
        try_candidate(cand, f"rand{i}")

    # 6. Include the previous best if available
    if init_seq is not None:
        try_candidate(init_seq, "prev_best")

    # Fallback safety
    if best_seq is None:
        best_seq = uniform.copy()
        best_score = eval_candidate(best_seq, target_sum)

    # ----------------------------------------------------------------
    # Phase 2 – projected sub‑gradient descent with occasional LP updates
    # ----------------------------------------------------------------
    seq = best_seq.copy()
    momentum = np.zeros_like(seq)

    it = 0
    last_improve = 0
    mu = 0.9                     # momentum coefficient
    alpha0 = 0.7                 # initial step‑size factor

    while time.time() < deadline:
        it += 1

        # ---------- sub‑gradient step on the true max‑convolution ----------
        grad = subgradient_max(seq)                     # shape (n,)
        # keep the update inside the hyper‑plane Σa = const
        direction = -grad
        direction -= direction.mean()                    # zero‑mean direction
        momentum = mu * momentum + direction
        step = alpha0 / math.sqrt(it)

        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        # ---------- evaluate ----------
        score = eval_candidate(seq_new, target_sum)
        if score < best_score:
            best_score = score
            best_seq = seq_new.copy()
            last_improve = it
            print(f"Iter {it:6d} – improved score = {score:.6f}")

        seq = seq_new

        # ---------- occasional LP partner update ----------
        if it % 250 == 0:
            # compute the current maximal convolution value
            M = np.convolve(seq, seq).max()
            g = lp_partner(seq, M)
            if g is not None:
                g = g * (target_sum / g.sum())          # renormalise
                # convex mixing – a small step keeps us stable
                t = 0.15
                seq = (1 - t) * seq + t * g
                seq = simplex_projection(seq, target_sum)

        # ---------- jitter to shake off stagnation ----------
        if it % 400 == 0 and it - last_improve > 800:
            eps = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"Iter {it:6d} – injected jitter (stagnation)")

        # safety break
        if it >= 300000:        # absurdly large cap – real stop is time‑driven
            break

    # ----------------------------------------------------------------
    # Phase 3 – cheap mass‑transfer hill climbing (use up remaining time)
    # ----------------------------------------------------------------
    seq = best_seq.copy()
    epsilon = 0.0008 * target_sum / n   # a tiny amount of mass
    hill_it = 0
    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or seq[i] < epsilon:
            continue
        cand = seq.copy()
        cand[i] -= epsilon
        cand[j] += epsilon
        # sum is unchanged, non‑negativity already guaranteed
        score = eval_candidate(cand, target_sum)
        if score < best_score:
            best_score = score
            best_seq = cand.copy()
            seq = cand
            print(f"Hill‑climb {hill_it:6d} – new best = {score:.6f}")
        hill_it += 1

    # ----------------------------------------------------------------
    # Return the best sequence found.
    # ----------------------------------------------------------------
    print(f"Search finished after {it} gradient iterations "
          f"+ {hill_it} hill‑climb steps – best score = {best_score:.6f}")
    return best_seq.tolist()