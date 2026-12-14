# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Sylvester Hadamard utilities
# ----------------------------------------------------------------------
def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit`
    (next power of two). Returned matrix has dtype int8."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

# ----------------------------------------------------------------------
# Seed constructions
# ----------------------------------------------------------------------
def legendre_matrix(p):
    """Paley (Legendre) matrix for a prime p ≡ 1 (mod 4). Diagonal entries are –1."""
    qr = {(i * i) % p for i in range(1, p)}
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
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

def qr_sign_matrix(n):
    """Generate a ±1 matrix by taking the sign of a random orthogonal matrix."""
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    return np.where(Q >= 0, 1, -1).astype(np.int8)

def random_sylvester_minor(m, trials=300):
    """Sample a random m×m minor of the 64‑point Sylvester Hadamard,
    keep the one with largest determinant (absolute value)."""
    src = _FULL_HADAMARD_64
    src_n = src.shape[0]
    best = None
    best_val = -1.0
    for _ in range(trials):
        rows = random.sample(range(src_n), m)
        cols = random.sample(range(src_n), m)
        sub = src[np.ix_(rows, cols)].astype(np.int8)
        # quick absolute determinant (float is safe for this size)
        val = abs(float(np.linalg.det(sub.astype(np.float64))))
        if val > best_val:
            best_val = val
            best = sub.copy()
    return best, best_val

# ----------------------------------------------------------------------
# Greedy hill‑climbing with Sherman‑Morrison updates
# ----------------------------------------------------------------------
def greedy_hill_climb(mat, max_iters=None, recompute_interval=30, tol=1e-12):
    """
    Perform greedy hill‑climbing by repeatedly flipping the entry that most
    increases |det|. Uses Sherman‑Morrison to keep the inverse up‑to‑date.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)
    try:
        invA = np.linalg.inv(A)
        cur_det = np.linalg.det(A)
    except np.linalg.LinAlgError:
        cur_det = np.linalg.det(A)
        invA = None

    flips = 0
    while True:
        # Ensure we have a valid inverse
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(np.float64))
            except np.linalg.LinAlgError:
                break

        # Factor by which determinant would change if entry (i,j) were flipped
        factor = 1.0 - 2.0 * mat.astype(np.float64) * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        mat[i, j] = -aij               # perform the flip
        f = factor[i, j]                # multiplicative factor for det
        cur_det *= f

        # Sherman‑Morrison rank‑one update of the inverse
        delta = -2.0 * aij              # change in entry (i,j)
        denom = f                       # 1 + (delta) * invA[j,i] == factor[i,j]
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

    # Re‑compute determinant for safety (as float)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def escape_and_optimize(mat, attempts=5, flips_per_attempt=5):
    """
    Perform several random perturbations followed by a greedy hill‑climb,
    keeping the best outcome.
    """
    best = mat.copy()
    best_val = abs(float(np.linalg.det(best.astype(np.float64))))
    n = mat.shape[0]
    for _ in range(attempts):
        cand = best.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            cand[i, j] = -cand[i, j]
        cand, val = greedy_hill_climb(cand)
        if val > best_val:
            best_val = val
            best = cand.copy()
    return best, best_val

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    Combines deterministic seeds, aggressive hill‑climbing,
    and a time‑limited multi‑restart stochastic search.
    """
    start_time = time.time()
    time_budget = 470.0   # seconds – comfortably below the 500 s limit

    # ------------------------------------------------------------------
    # Initial seeds (each locally optimised)
    # ------------------------------------------------------------------
    best_mat, best_val = greedy_hill_climb(legendre_matrix(n))
    sub_mat, sub_val = greedy_hill_climb(sub_hadamard(n))
    if sub_val > best_val:
        best_mat, best_val = sub_mat, sub_val

    # Circulant seed
    circ_v = np.random.choice([-1, 1], size=n).astype(np.int8)
    circ_mat, circ_val = greedy_hill_climb(circulant_matrix(circ_v))
    if circ_val > best_val:
        best_mat, best_val = circ_mat, circ_val

    # QR‑sign seed
    qr_mat, qr_val = greedy_hill_climb(qr_sign_matrix(n))
    if qr_val > best_val:
        best_mat, best_val = qr_mat, qr_val

    # Sylvester minor seed
    minor_mat, minor_val = random_sylvester_minor(n, trials=400)
    minor_opt_mat, minor_opt_val = greedy_hill_climb(minor_mat)
    if minor_opt_val > best_val:
        best_mat, best_val = minor_opt_mat, minor_opt_val

    # A few pure random starts
    for _ in range(2):
        rnd_mat = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        rnd_opt_mat, rnd_opt_val = greedy_hill_climb(rnd_mat)
        if rnd_opt_val > best_val:
            best_mat, best_val = rnd_opt_mat, rnd_opt_val

    # ------------------------------------------------------------------
    # Multi‑restart stochastic search
    # ------------------------------------------------------------------
    bound = n ** (n / 2.0)                 # Hadamard bound for comparison

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < 0.15:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.45:   # 0.15 + 0.30
            cand = sub_hadamard(n)
        elif r < 0.70:   # +0.25
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < 0.85:   # +0.15
            cand = qr_sign_matrix(n)
        else:
            # Slight perturbation of the current best matrix
            cand = best_mat.copy()
            flip_frac = random.uniform(0.02, 0.08)
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]

        # Greedy optimisation of the candidate
        cand_opt, cand_val = greedy_hill_climb(cand, recompute_interval=35)

        # Occasionally invoke a small escape routine to jump out of local optima
        if random.random() < 0.12:
            cand_opt, cand_val = escape_and_optimize(cand_opt, attempts=3, flips_per_attempt=4)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand_opt.copy()

        # Early exit if we have already reached a very high fraction of the bound
        if best_val > 0.99 * bound:
            break

    # ------------------------------------------------------------------
    # Final polishing (one more hill‑climb from the current best)
    # ------------------------------------------------------------------
    if time.time() - start_time < time_budget - 5.0:
        best_mat, best_val = greedy_hill_climb(best_mat)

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
