# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ---------- Sylvester Hadamard utilities ----------
def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least ``limit`` (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester matrices for quick sub‑matrix extraction.
_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

# ---------- Seed constructions ----------
def legendre_matrix(p, diag=-1):
    """Paley (Legendre) matrix for a prime p.
    Off‑diagonal entries are 1 if (i‑j) is a quadratic residue, else -1.
    ``diag`` specifies the diagonal entry (±1)."""
    qr = {(i * i) % p for i in range(1, p)}   # quadratic residues modulo p (excluding 0)
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            if i == j:
                M[i, j] = diag
            else:
                diff = (i - j) % p
                M[i, j] = 1 if diff in qr else -1
    return M

def sub_hadamard(m):
    """Return a random m×m sub‑matrix taken from a pre‑computed Sylvester Hadamard."""
    src = _FULL_HADAMARD_64 if m > 32 else _FULL_HADAMARD_32
    rows = random.sample(range(src.shape[0]), m)
    cols = random.sample(range(src.shape[0]), m)
    return src[np.ix_(rows, cols)].astype(np.int8)

def circulant_matrix(v):
    """Build a circulant ±1 matrix from a vector v (length n)."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

# ---------- Core optimiser ----------
def steepest_ascent(mat, max_iters=None, tol=1e-12):
    """
    Greedy hill‑climbing using Sherman‑Morrison updates.
    Flips the entry giving the biggest absolute‑determinant improvement.
    Returns the locally optimal matrix and its absolute determinant.
    """
    n = mat.shape[0]
    mat = mat.copy()
    try:
        invA = np.linalg.inv(mat.astype(float))
        cur_det_abs = abs(np.linalg.det(mat.astype(float)))
    except np.linalg.LinAlgError:
        invA = None
        cur_det_abs = abs(np.linalg.det(mat.astype(float)))
    if max_iters is None:
        max_iters = n * n * 200   # generous upper bound
    for _ in range(max_iters):
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break
        # determinant change factor for flipping each entry
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break
        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        f = factor[i, j]                 # signed factor
        # Apply the flip
        mat[i, j] = -aij
        cur_det_abs *= abs(f)
        # Sherman‑Morrison rank‑1 update of the inverse
        delta = -2.0 * aij
        denom = f
        if abs(denom) < 1e-12:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])
    # Re‑compute absolute determinant for safety
    try:
        final_det = abs(np.linalg.det(mat.astype(float)))
    except Exception:
        final_det = 0.0
    return mat, final_det

def pair_flip_optimize(mat, attempts=300):
    """
    Attempt a random two‑entry flip that improves the absolute determinant.
    Returns the possibly‑modified matrix and a flag indicating whether an
    improving pair was applied.
    """
    n = mat.shape[0]
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        return mat, False
    best_imp = 0.0
    best_pair = None
    for _ in range(attempts):
        i1 = random.randrange(n)
        j1 = random.randrange(n)
        i2 = random.randrange(n)
        j2 = random.randrange(n)
        if i1 == i2 and j1 == j2:
            continue
        a1 = mat[i1, j1]
        a2 = mat[i2, j2]
        # 2×2 matrix K = I + Vᵀ A⁻¹ U
        k11 = 1.0 - 2.0 * a1 * invA[j1, i1]
        k22 = 1.0 - 2.0 * a2 * invA[j2, i2]
        k12 = -2.0 * a2 * invA[j1, i2]
        k21 = -2.0 * a1 * invA[j2, i1]
        detK = k11 * k22 - k12 * k21
        imp = abs(detK) - 1.0
        if imp > best_imp:
            best_imp = imp
            best_pair = (i1, j1, i2, j2)
    if best_pair and best_imp > 1e-12:
        i1, j1, i2, j2 = best_pair
        mat[i1, j1] = -mat[i1, j1]
        mat[i2, j2] = -mat[i2, j2]
        return mat, True
    return mat, False

def escape_and_optimize(mat, attempts=4, flips_per_attempt=3):
    """
    Perform a few random perturbations followed by a steepest‑ascent optimisation.
    Returns the best matrix found and its absolute determinant.
    """
    best = mat.copy()
    best_val = abs(np.linalg.det(best.astype(float)))
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = steepest_ascent(pert)
        if val > best_val:
            best_val = val
            best = pert.copy()
    return best, best_val

def simulated_annealing_optimize(start_mat, time_budget):
    """
    Simulated‑annealing refinement starting from ``start_mat``.
    Runs for ``time_budget`` seconds and returns the best matrix discovered.
    """
    n = start_mat.shape[0]
    mat = start_mat.copy()
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))
    cur_det_abs = abs(np.linalg.det(mat.astype(float)))
    cur_logdet = np.log(cur_det_abs) if cur_det_abs > 0 else -np.inf
    best_mat = mat.copy()
    best_val = cur_det_abs
    best_logdet = cur_logdet
    iter_count = 0
    sa_start = time.time()
    while time.time() - sa_start < time_budget:
        elapsed = time.time() - sa_start
        fraction = elapsed / time_budget
        T = 2.0 * (1.0 - fraction) + 0.01   # temperature from ~2 down to 0.01
        i = random.randrange(n)
        j = random.randrange(n)
        aij = mat[i, j]
        delta = -2.0 * aij
        denom = 1.0 + delta * invA[j, i]   # signed factor
        if abs(denom) < 1e-12:
            # Re‑compute inverse if numerically unstable
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))
            continue
        factor_abs = abs(denom)
        log_factor_abs = np.log(factor_abs)
        # Acceptance test (Metropolis)
        if log_factor_abs > 0:
            accept = True
        else:
            prob = np.exp(log_factor_abs / T)
            accept = random.random() < prob
        if accept:
            mat[i, j] = -aij
            cur_det_abs *= factor_abs
            cur_logdet += log_factor_abs
            # Update inverse via Sherman‑Morrison
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])
            if cur_det_abs > best_val:
                best_val = cur_det_abs
                best_mat = mat.copy()
                best_logdet = cur_logdet
        # Every few thousand steps perform a deterministic greedy ascent to lock‑in a local optimum
        if iter_count % 2000 == 0:
            mat_opt, val_opt = steepest_ascent(mat)
            if val_opt > best_val:
                best_val = val_opt
                best_mat = mat_opt.copy()
                best_logdet = np.log(val_opt) if val_opt > 0 else -np.inf
            mat = mat_opt
            cur_det_abs = val_opt
            cur_logdet = np.log(cur_det_abs) if cur_det_abs > 0 else -np.inf
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))
        iter_count += 1
    return best_mat, best_val

# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """
    Search for a ±1 matrix of order n (default 29) with a large absolute determinant.
    The algorithm blends deterministic seeds, aggressive hill‑climbing,
    two‑entry escape moves and a time‑limited multi‑restart stochastic search,
    followed by a final simulated‑annealing refinement.
    """
    start_time = time.time()
    total_budget = 490.0   # seconds, leave margin for I/O

    # ---- Deterministic seeds -------------------------------------------------
    seeds = [
        legendre_matrix(n, diag=-1),                     # classic Paley matrix (diag –1)
        legendre_matrix(n, diag=1),                      # same construction with diag +1
        sub_hadamard(n),                                 # random sub‑matrix of a Sylvester Hadamard
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),  # random circulant
        np.random.choice([-1, 1], size=(n, n)).astype(np.int8)                # pure random
    ]

    best_mat = None
    best_val = -1.0
    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # ---- Multi‑restart stochastic search -------------------------------------
    prob_random = 0.18
    prob_sub    = 0.13
    prob_leg    = 0.13
    prob_leg1   = 0.07   # Legendre with diagonal +1
    prob_circ   = 0.07
    prob_perturb = 0.20
    prob_pairflip = 0.09
    prob_escape   = 0.08

    while time.time() - start_time < total_budget * 0.6:   # allocate ~60 % of budget to broad search
        r = random.random()
        if r < prob_random:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < prob_random + prob_sub:
            cand = sub_hadamard(n)
        elif r < prob_random + prob_sub + prob_leg:
            cand = legendre_matrix(n, diag=-1)
        elif r < prob_random + prob_sub + prob_leg + prob_leg1:
            cand = legendre_matrix(n, diag=1)
        elif r < prob_random + prob_sub + prob_leg + prob_leg1 + prob_circ:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < prob_random + prob_sub + prob_leg + prob_leg1 + prob_circ + prob_perturb:
            # Small perturbation of the current best
            cand = best_mat.copy()
            flips = max(1, int(0.04 * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        elif r < prob_random + prob_sub + prob_leg + prob_leg1 + prob_circ + prob_perturb + prob_pairflip:
            cand = best_mat.copy()
            cand, _ = pair_flip_optimize(cand, attempts=400)
        else:
            cand, _ = escape_and_optimize(best_mat, attempts=2, flips_per_attempt=3)

        # Local optimisation
        cand, cand_val = steepest_ascent(cand)
        # Occasionally try a pair‑flip improvement
        if random.random() < 0.25:
            cand, improved = pair_flip_optimize(cand, attempts=300)
            if improved:
                cand, cand_val = steepest_ascent(cand)

        # Occasionally perform a small escape routine
        if random.random() < 0.18:
            cand, cand_val = escape_and_optimize(cand, attempts=1, flips_per_attempt=4)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()

        # Early exit if a very high proportion of the Hadamard bound has been reached
        bound = n ** (n / 2.0)
        if best_val > 0.985 * bound:
            break

    # ---- Simulated‑annealing refinement on the remaining time ---------------
    remaining = total_budget - (time.time() - start_time)
    if remaining > 20.0 and best_mat is not None:
        best_mat, best_val = simulated_annealing_optimize(best_mat, remaining)

    # Final deterministic hill‑climb to polish the result
    best_mat, best_val = steepest_ascent(best_mat)

    return best_mat.astype(np.int8)
# EVOLVE-BLOCK-END


# Fixed API for evaluator
def run_code():
    """
    Run the Hadamard matrix constructor for n=29.
    
    Returns:
        Tuple of (matrix,) where matrix is an (29, 29) array with entries ±1
    """
    matrix = construct_hadamard_matrix(n=29)
    return (matrix,)


if __name__ == "__main__":
    matrix = run_code()[0]
    print(f"Constructed Hadamard matrix of size {matrix.shape[0]}x{matrix.shape[1]}")
    # Calculate determinant for verification
    det_val = np.linalg.det(matrix.astype(float))
    print(f"Determinant: {abs(det_val):.2e}")
