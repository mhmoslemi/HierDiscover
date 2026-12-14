# EVOLVE-BLOCK-START
import numpy as np
import random
import time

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

# Pre‑compute a Sylvester Hadamard of size 64 for submatrix extraction.
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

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

def sub_hadamard(m):
    """Return a random m×m sub‑matrix taken from a pre‑computed Sylvester Hadamard."""
    src = _FULL_HADAMARD_64
    rows = random.sample(range(src.shape[0]), m)
    cols = random.sample(range(src.shape[0]), m)
    return src[np.ix_(rows, cols)].astype(np.int8)

def circulant_matrix(v):
    """Build a circulant ±1 matrix from a vector v (length n)."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

def orthogonal_sign_matrix(n):
    """Generate a ±1 matrix from the sign of a random orthogonal matrix (via QR)."""
    A = np.random.normal(size=(n, n))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1
    Q = Q * signs
    M = np.where(Q >= 0, 1, -1).astype(np.int8)
    return M

def balanced_random_matrix(n):
    """Generate a ±1 matrix where each row contains exactly (n+1)//2 ones."""
    ones_per_row = (n + 1) // 2
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        row = np.full(n, -1, dtype=np.int8)
        idxs = random.sample(range(n), ones_per_row)
        row[idxs] = 1
        M[i] = row
    return M

# ---------- Optimisation primitives ----------
def steepest_ascent(mat, max_iters=None, tol=1e-12):
    """
    Greedy hill‑climbing using Sherman‑Morrison updates.
    Flips the entry giving the biggest absolute‑determinant improvement.
    Returns the locally optimal matrix and its absolute determinant.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(float)
    try:
        invA = np.linalg.inv(A)
        cur_det = float(np.linalg.det(A))
    except np.linalg.LinAlgError:
        cur_det = float(np.linalg.det(A))
        invA = None

    if max_iters is None:
        max_iters = n * n * 200   # generous upper bound

    for _ in range(max_iters):
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break

        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        f = factor[i, j]
        mat[i, j] = -aij
        cur_det *= f

        delta = -2.0 * aij
        denom = 1.0 + delta * invA[j, i]   # = factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def pair_flip_optimize(mat, attempts=1200):
    """
    Attempt a random two‑entry flip that improves the absolute determinant.
    Uses a 2×2 determinant lemma evaluated via the current inverse.
    Returns the possibly‑modified matrix and a flag indicating whether an improving pair was applied.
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

def full_optimize(mat):
    """
    Perform an aggressive local optimisation:
    greedy ascent, optional 2‑flip moves, and re‑ascent until no further gain.
    Returns the improved matrix and its absolute determinant.
    """
    mat, cur_val = steepest_ascent(mat)
    improved = True
    while improved:
        mat, changed = pair_flip_optimize(mat, attempts=1500)
        if changed:
            mat, new_val = steepest_ascent(mat)
            if new_val > cur_val + 1e-9:
                cur_val = new_val
                improved = True
            else:
                improved = False
        else:
            improved = False
    try:
        cur_val = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        cur_val = 0.0
    return mat, cur_val

# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """
    Stochastic multi‑restart search for a ±1 matrix of order n with a large absolute determinant.
    The routine mixes deterministic seeds (Legendre, Sylvester sub‑matrices, circulants,
    orthogonal‑sign and balanced random matrices) with aggressive hill‑climbing,
    two‑entry escape moves and perturbations of the current best solution.
    """
    start_time = time.time()
    time_budget = 470.0   # seconds, leaves a safety margin for the wrapper

    # ----- Deterministic seeds -----
    seeds = [
        legendre_matrix(n, diag=-1),
        legendre_matrix(n, diag=1),
        sub_hadamard(n),
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),
        orthogonal_sign_matrix(n),
        balanced_random_matrix(n),
    ]

    best_mat = None
    best_val = -1.0

    # Evaluate each seed once.
    for seed in seeds:
        mat, val = full_optimize(seed)
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # ----- Multi‑restart stochastic search -----
    prob_random   = 0.12
    prob_sub      = 0.12
    prob_leg_m    = 0.08
    prob_leg_p    = 0.08
    prob_circ     = 0.08
    prob_ortho    = 0.08
    prob_balanced = 0.08
    prob_perturb  = 0.20
    prob_reuse    = 0.16   # reuse best matrix directly

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < prob_random + prob_sub:
            cand = sub_hadamard(n)
        elif r < prob_random + prob_sub + prob_leg_m:
            cand = legendre_matrix(n, diag=-1)
        elif r < prob_random + prob_sub + prob_leg_m + prob_leg_p:
            cand = legendre_matrix(n, diag=1)
        elif r < prob_random + prob_sub + prob_leg_m + prob_leg_p + prob_circ:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < prob_random + prob_sub + prob_leg_m + prob_leg_p + prob_circ + prob_ortho:
            cand = orthogonal_sign_matrix(n)
        elif r < prob_random + prob_sub + prob_leg_m + prob_leg_p + prob_circ + prob_ortho + prob_balanced:
            cand = balanced_random_matrix(n)
        elif r < prob_random + prob_sub + prob_leg_m + prob_leg_p + prob_circ + prob_ortho + prob_balanced + prob_perturb:
            # Perturb the current best matrix.
            if best_mat is None:
                cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
            else:
                cand = best_mat.copy()
                flip_frac = random.uniform(0.04, 0.06)
                flips = max(1, int(flip_frac * n * n))
                idxs = random.sample(range(n * n), flips)
                for idx in idxs:
                    i, j = divmod(idx, n)
                    cand[i, j] = -cand[i, j]
        else:
            # Re‑use the best matrix directly (may still improve after a fresh optimisation pass).
            cand = best_mat.copy() if best_mat is not None else np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

        cand_opt, cand_val = full_optimize(cand)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand_opt.copy()

        # Early exit if we are extremely close to the Hadamard bound.
        bound = float(n) ** (n / 2.0)
        if best_val > 0.998 * bound:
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
