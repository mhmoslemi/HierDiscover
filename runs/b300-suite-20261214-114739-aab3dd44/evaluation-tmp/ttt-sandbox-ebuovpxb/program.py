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

# Pre‑compute large Hadamard matrices for fast sub‑matrix extraction.
_FULL_HADAMARD_64  = _sylvester_hadamard(64)
_FULL_HADAMARD_128 = _sylvester_hadamard(128)

def sub_hadamard(m):
    """Return a random m×m sub‑matrix taken from a pre‑computed Sylvester Hadamard."""
    src = _FULL_HADAMARD_128 if m > 64 else _FULL_HADAMARD_64
    rows = random.sample(range(src.shape[0]), m)
    cols = random.sample(range(src.shape[0]), m)
    return src[np.ix_(rows, cols)].astype(np.int8)

def legendre_matrix(p):
    """Paley (Legendre) matrix for a prime p ≡ 1 (mod 4). Diagonal entries are –1."""
    qr = {(i * i) % p for i in range(1, p)}
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            M[i, j] = 1 if diff in qr else -1
    return M

def circulant_matrix(v):
    """Build a circulant ±1 matrix from a vector v (length n)."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

def qr_sign_matrix(n):
    """Generate a ±1 matrix by taking the sign of a random orthogonal matrix."""
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    return np.where(Q >= 0, 1, -1).astype(np.int8)

def normalize_matrix(mat):
    """Fix the signs of the first row and first column to +1 (doesn't affect |det|)."""
    n = mat.shape[0]
    # Fix the first column.
    for i in range(n):
        if mat[i, 0] == -1:
            mat[i, :] = -mat[i, :]
    # Fix the first row.
    for j in range(n):
        if mat[0, j] == -1:
            mat[:, j] = -mat[:, j]
    return mat

def greedy_hill_climb(mat, max_iters=None, recompute_interval=20, tol=1e-12):
    """
    Greedy hill‑climbing by repeatedly flipping the entry that most
    increases |det|. Sherman‑Morrison updates keep the inverse and determinant
    up‑to‑date in O(n²) per flip.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)

    try:
        invA = np.linalg.inv(A)
        cur_det = np.linalg.det(A)
    except np.linalg.LinAlgError:
        invA = None
        cur_det = np.linalg.det(A)

    flips = 0
    while True:
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(np.float64))
            except np.linalg.LinAlgError:
                break

        # Factor for flipping each entry.
        factor = 1.0 - 2.0 * mat.astype(np.float64) * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]

        # Apply the flip.
        mat[i, j] = -aij
        f = factor[i, j]
        cur_det *= f

        # Sherman‑Morrison update of the inverse.
        delta = -2.0 * aij
        denom = f
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(np.float64))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

        flips += 1
        if max_iters is not None and flips >= max_iters:
            break
        if flips % recompute_interval == 0:
            A = mat.astype(np.float64)
            invA = np.linalg.inv(A)
            cur_det = np.linalg.det(A)

    # Normalise to a canonical sign pattern (does not change |det|).
    mat = normalize_matrix(mat)

    try:
        final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def perturb_matrix(mat, flip_frac):
    """Flip a given fraction of entries chosen uniformly at random."""
    n = mat.shape[0]
    total = n * n
    flips = max(1, int(flip_frac * total))
    idxs = random.sample(range(total), flips)
    for idx in idxs:
        i, j = divmod(idx, n)
        mat[i, j] = -mat[i, j]
    return mat

def construct_hadamard_matrix(n=29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    Combines deterministic seeds, aggressive hill‑climbing,
    and a time‑limited multi‑restart stochastic search.
    """
    start_time = time.time()
    time_budget = 475.0   # keep a safety margin below the 500 s per‑run limit.

    # ---- Initial seeds (each locally optimised) ----
    best_mat, best_val = greedy_hill_climb(legendre_matrix(n))
    sub_mat, sub_val = greedy_hill_climb(sub_hadamard(n))
    if sub_val > best_val:
        best_mat, best_val = sub_mat, sub_val

    circ_v = np.random.choice([-1, 1], size=n).astype(np.int8)
    circ_mat, circ_val = greedy_hill_climb(circulant_matrix(circ_v))
    if circ_val > best_val:
        best_mat, best_val = circ_mat, circ_val

    qr_mat, qr_val = greedy_hill_climb(qr_sign_matrix(n))
    if qr_val > best_val:
        best_mat, best_val = qr_mat, qr_val

    # ---- Probabilistic multi‑restart loop ----
    # Probabilities (sum < 1, remainder falls back to copying the best matrix)
    prob_random   = 0.25
    prob_sub      = 0.20
    prob_circ     = 0.15
    prob_qr       = 0.10
    prob_legendre = 0.10
    prob_perturb  = 0.15

    bound = n ** (n / 2.0)   # Hadamard bound for early exit.

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < prob_random + prob_sub:
            cand = sub_hadamard(n)
        elif r < prob_random + prob_sub + prob_circ:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < prob_random + prob_sub + prob_circ + prob_qr:
            cand = qr_sign_matrix(n)
        elif r < prob_random + prob_sub + prob_circ + prob_qr + prob_legendre:
            cand = legendre_matrix(n)
        elif r < prob_random + prob_sub + prob_circ + prob_qr + prob_legendre + prob_perturb:
            # Slight perturbation of the current best matrix.
            cand = perturb_matrix(best_mat.copy(), flip_frac=random.uniform(0.03, 0.07))
        else:
            cand = best_mat.copy()

        # Greedy optimisation.
        cand, cand_val = greedy_hill_climb(cand, recompute_interval=15)

        # Occasionally invoke a brief escape routine.
        if random.random() < 0.12:
            cand, cand_val = greedy_hill_climb(cand, max_iters=500, recompute_interval=10)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()

        # Early exit if we are already extremely close to the theoretical bound.
        if best_val > 0.99 * bound:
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
