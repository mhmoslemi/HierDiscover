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

# Pre‑computed Sylvester matrices for quick sub‑matrix extraction.
_FULL_HADAMARD_32 = _sylvester_hadamard(32)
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
        denom = 1.0 + delta * invA[j, i]   # = factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    # Re‑compute absolute determinant for safety
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def find_best_pair(mat, invA):
    """
    Exhaustively search for the pair of entries whose simultaneous flip yields the greatest
    increase in absolute determinant. Returns (best_factor, best_pair) where best_factor
    is the absolute determinant multiplier (>=1) and best_pair is a tuple (i1,j1,i2,j2).
    If no improving pair exists, best_factor is 1.0 and best_pair is None.
    """
    n = mat.shape[0]
    positions = [(i, j) for i in range(n) for j in range(n)]
    # Pre‑compute diagonal terms for each position
    k_diag = np.empty(len(positions), dtype=np.float64)
    for idx, (i, j) in enumerate(positions):
        a = mat[i, j]
        k_diag[idx] = 1.0 - 2.0 * a * invA[j, i]

    best_factor = 1.0
    best_pair = None

    # Exhaustive double loop over distinct positions
    for idx1 in range(len(positions)):
        i1, j1 = positions[idx1]
        a1 = mat[i1, j1]
        k11 = k_diag[idx1]
        for idx2 in range(idx1 + 1, len(positions)):
            i2, j2 = positions[idx2]
            a2 = mat[i2, j2]
            k22 = 1.0 - 2.0 * a2 * invA[j2, i2]
            k12 = -2.0 * a2 * invA[j1, i2]
            k21 = -2.0 * a1 * invA[j2, i1]
            detK = k11 * k22 - k12 * k21
            factor = abs(detK)
            if factor > best_factor + 1e-12:
                best_factor = factor
                best_pair = (i1, j1, i2, j2)
    return best_factor, best_pair

def local_optimize(mat, max_pair_iters=5):
    """
    Perform steepest‑ascent hill climbing followed by an exhaustive pair‑flip
    improvement cycle. The pair‑flip phase is repeated up to `max_pair_iters`
    times (or until no improving pair exists). Returns the improved matrix and
    its absolute determinant.
    """
    mat, det_val = steepest_ascent(mat)
    for _ in range(max_pair_iters):
        try:
            invA = np.linalg.inv(mat.astype(float))
        except np.linalg.LinAlgError:
            break
        best_factor, best_pair = find_best_pair(mat, invA)
        if best_pair is None or best_factor <= 1.0 + 1e-12:
            break
        i1, j1, i2, j2 = best_pair
        mat[i1, j1] = -mat[i1, j1]
        mat[i2, j2] = -mat[i2, j2]
        # After applying a pair flip, run steepest ascent again to settle.
        mat, det_val = steepest_ascent(mat)
    return mat, det_val

# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """
    Search for a ±1 matrix of order n (default 29) with a large absolute determinant.
    The algorithm blends deterministic seeds, aggressive hill‑climbing,
    exhaustive pair‑flip improvements and a time‑limited multi‑restart stochastic search.
    """
    start_time = time.time()
    time_budget = 470.0   # stay comfortably below the 500 s per‑run limit

    # ---- Deterministic seeds -------------------------------------------------
    seeds = [
        legendre_matrix(n, diag=-1),                     # classic Paley matrix (diag –1)
        legendre_matrix(n, diag=1),                      # same construction with diag +1
        sub_hadamard(n),                                 # random sub‑matrix of a Sylvester Hadamard
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),  # random circulant
    ]

    best_mat = None
    best_val = -1.0
    for seed in seeds:
        mat, val = local_optimize(seed)
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # ---- Multi‑restart stochastic search -------------------------------------
    # Probabilities for the candidate generation strategy
    prob_random = 0.18
    prob_sub    = 0.12
    prob_leg    = 0.12
    prob_leg1   = 0.08   # Legendre with diagonal +1
    prob_circ   = 0.10
    prob_perturb = 0.20
    prob_best   = 0.10
    # Remaining probability (0.10) re‑uses the current best directly

    while time.time() - start_time < time_budget:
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
            # Perturb the current best modestly.
            cand = best_mat.copy()
            flip_frac = random.uniform(0.02, 0.06)   # 2‑6 % of entries
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        elif r < prob_random + prob_sub + prob_leg + prob_leg1 + prob_circ + prob_perturb + prob_best:
            # Directly reuse the best matrix (may still improve after hill‑climbing).
            cand = best_mat.copy()
        else:
            # Fallback random matrix.
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

        # Greedy steepest‑ascent optimisation followed by exhaustive pair improvement.
        cand, cand_val = local_optimize(cand)

        # Update the global best if we have found a better matrix.
        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()

        # Early exit if we have already reached a very high proportion of the Hadamard bound.
        bound = n ** (n / 2)
        if best_val > 0.995 * bound:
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
