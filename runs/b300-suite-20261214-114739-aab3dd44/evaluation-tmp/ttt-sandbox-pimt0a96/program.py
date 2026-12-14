# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import itertools

# ---------- Sylvester Hadamard utilities ----------
def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit` (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester matrix (size 32) for fast sub‑matrix extraction.
_FULL_HADAMARD_32 = _sylvester_hadamard(32)

# ---------- Seed constructions ----------
def legendre_matrix(p, diag=-1):
    """Paley (Legendre) matrix for a prime p.
    Off‑diagonal entries are 1 if (i‑j) is a quadratic residue, else -1.
    `diag` specifies the diagonal entry (±1)."""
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

def circulant_matrix(v):
    """Build a circulant ±1 matrix from a vector v (length n)."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

# ---------- Local optimisation ----------
def steepest_ascent(mat, max_iters=None, tol=1e-12):
    """
    Greedy hill‑climbing by flipping single entries.
    Returns the locally optimal matrix and its absolute determinant.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(float)
    cur_det = float(np.linalg.det(A))
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        invA = None

    if max_iters is None:
        max_iters = n * n * 500   # generous upper bound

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
        f = factor[i, j]

        # Apply the flip
        mat[i, j] = -aij
        cur_det *= f

        # Sherman‑Morrison rank‑1 update of the inverse
        delta = -2.0 * aij
        denom = f
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    # Final absolute determinant (re‑computed for safety)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def pair_flip_optimize(mat, attempts=2000):
    """
    Randomly search for a pair of entries whose simultaneous flip improves
    the absolute determinant. Returns the possibly‑modified matrix and a flag.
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

        # 2×2 determinant lemma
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

def anneal_optimize(mat, cur_det=0.0, max_steps=2000, start_T=0.6, end_T=0.001):
    """
    Simulated‑annealing style random walk that occasionally accepts
    detrimental flips. Returns the (potentially) modified matrix and |det|.
    """
    n = mat.shape[0]
    # Initialise inverse & determinant from the current matrix.
    try:
        invA = np.linalg.inv(mat.astype(float))
        cur_det = float(np.linalg.det(mat.astype(float)))
    except np.linalg.LinAlgError:
        invA = np.linalg.inv(mat.astype(float) + 1e-9)
        cur_det = float(np.linalg.det(mat.astype(float)))

    for step in range(max_steps):
        T = start_T + (end_T - start_T) * (step / max_steps)
        i = random.randrange(n)
        j = random.randrange(n)
        aij = mat[i, j]
        f = 1.0 - 2.0 * aij * invA[j, i]
        new_det = cur_det * f

        accept = False
        if abs(new_det) > abs(cur_det):
            accept = True
        else:
            if T > 0:
                log_ratio = np.log(abs(new_det) + 1e-18) - np.log(abs(cur_det) + 1e-18)
                prob = np.exp(log_ratio / T)
                if random.random() < prob:
                    accept = True

        if accept:
            mat[i, j] = -aij
            cur_det = new_det
            delta = -2.0 * aij
            denom = f
            if abs(denom) < 1e-12:
                invA = np.linalg.inv(mat.astype(float))
            else:
                invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    return mat, abs(cur_det)

def best_submatrix_from_hadamard(H, target):
    """
    Exhaustively search for the `target`×`target` principal sub‑matrix
    of H with the largest absolute determinant.
    """
    size = H.shape[0]
    drop = size - target
    idx_all = list(range(size))
    best = None
    best_val = -1.0
    for rows_to_drop in itertools.combinations(idx_all, drop):
        keep = [i for i in idx_all if i not in rows_to_drop]
        sub = H[np.ix_(keep, keep)].astype(np.int8)
        det_val = abs(float(np.linalg.det(sub.astype(float))))
        if det_val > best_val:
            best_val = det_val
            best = sub.copy()
    return best, best_val

# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """
    Search for a ±1 matrix of order n (default 29) with a large absolute determinant.
    Combines an exhaustive Sylvester sub‑matrix search with aggressive hill‑climbing,
    pair‑flip refinement, and a lightweight simulated‑annealing escape phase.
    """
    start_time = time.time()
    time_budget = 470.0   # stay comfortably below the 500 s per‑run limit

    # 1️⃣  Exhaustive principal sub‑matrix of the 32×32 Sylvester matrix.
    best_sub, _ = best_submatrix_from_hadamard(_FULL_HADAMARD_32, n)

    # 2️⃣  Deterministic seeds.
    seeds = [
        legendre_matrix(n, diag=-1),
        legendre_matrix(n, diag=1),
        best_sub,
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),
        np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
    ]

    best_mat = None
    best_val = -1.0

    # Optimise each seed once.
    for seed in seeds:
        mat, val = steepest_ascent(seed, max_iters=n * n * 500)
        mat, improved = pair_flip_optimize(mat, attempts=2000)
        if improved:
            mat, _ = steepest_ascent(mat, max_iters=n * n * 500)
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # 3️⃣  Main stochastic multi‑restart loop.
    prob_random = 0.18
    prob_sub    = 0.18
    prob_leg    = 0.12
    prob_circ   = 0.12
    prob_perturb = 0.20
    prob_best   = 0.20

    # Barba bound for early stopping.
    barba_bound = (n - 1) ** ((n - 1) / 2) * (n ** 0.5)

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < prob_random + prob_sub:
            cand = best_sub.copy()
        elif r < prob_random + prob_sub + prob_leg:
            cand = legendre_matrix(n, diag=-1)
        elif r < prob_random + prob_sub + prob_leg + prob_circ:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < prob_random + prob_sub + prob_leg + prob_circ + prob_perturb:
            # Slight perturbation of the current global best.
            cand = best_mat.copy()
            flip_frac = random.uniform(0.02, 0.06)   # flip 2‑6 % of entries
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        else:
            cand = best_mat.copy()

        # Steepest‑ascent hill‑climbing.
        cand, _ = steepest_ascent(cand, max_iters=n * n * 500)

        # Simulated‑annealing escape phase.
        cand, _ = anneal_optimize(cand, max_steps=1500,
                                  start_T=0.6, end_T=0.001)

        # Optional pair‑flip refinement.
        if random.random() < 0.3:
            cand, improved = pair_flip_optimize(cand, attempts=2500)
            if improved:
                cand, _ = steepest_ascent(cand, max_iters=n * n * 500)

        # Evaluate determinant.
        try:
            cand_val = abs(float(np.linalg.det(cand.astype(float))))
        except Exception:
            cand_val = 0.0

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()
            if best_val > 0.99 * barba_bound:
                break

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
