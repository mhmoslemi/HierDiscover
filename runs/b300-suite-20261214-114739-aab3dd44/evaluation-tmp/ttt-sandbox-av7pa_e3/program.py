# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ---------- Sylvester Hadamard utilities ----------
def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit`
    (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester Hadamard (deterministic, no randomness needed)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

# ---------- Legendre based constructions ----------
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

def legendre_sequence(p):
    """Legendre sequence of length p (quadratic‑residue (+1) / non‑residue (-1))."""
    seq = np.empty(p, dtype=np.int8)
    seq[0] = 1  # convention for 0
    qr = {(i * i) % p for i in range(1, p)}
    for i in range(1, p):
        seq[i] = 1 if i in qr else -1
    return seq

# ---------- Sub‑matrix extraction ----------
def sub_hadamard(m):
    """Deterministic m×m sub‑matrix taken from the pre‑computed Sylvester Hadamard."""
    return _FULL_HADAMARD_64[:m, :m].astype(np.int8)

# ---------- Circulant construction ----------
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
        # Singular start – we will try to recover after a few flips
        invA = None
        cur_det = float(np.linalg.det(A))

    if max_iters is None:
        max_iters = n * n * 500   # generous bound for this size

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
        denom = 1.0 + delta * invA[j, i]   # == factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    # Final absolute determinant
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det


def pair_flip_optimize(mat, attempts=800):
    """
    Attempt a random two‑entry flip that improves the absolute determinant.
    The determinant ratio for flipping (i1,j1) and (i2,j2) together can be
    evaluated via a 2×2 determinant lemma using the current inverse.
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


# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """
    Deterministic search for a ±1 matrix of order n (default 29) with a large
    absolute determinant. The algorithm uses a collection of high‑quality
    seeds (Legendre, sub‑Hadamard, circulant) and then performs many
    deterministic random‑restart hill‑climbs within the allotted time budget.
    """
    # Deterministic RNG – ensures reproducibility
    random.seed(0)
    np.random.seed(0)

    start_time = time.time()
    time_budget = 495.0   # stay safely below the 500 s per‑run limit

    # --- Deterministic high‑quality seeds ---
    seeds = [
        legendre_matrix(n, diag=-1),
        legendre_matrix(n, diag=1),
        sub_hadamard(n),
        circulant_matrix(legendre_sequence(n)),
    ]

    best_mat = None
    best_val = -1.0

    # Process all deterministic seeds first
    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # --- Deterministic random restarts ---
    # We enumerate random seeds in a deterministic order.
    seed_idx = 0
    while time.time() - start_time < time_budget:
        # Generate a fresh random ±1 matrix using a deterministic seed
        rng = np.random.RandomState(seed_idx)
        cand = rng.choice([-1, 1], size=(n, n)).astype(np.int8)

        # Greedy hill‑climbing on the candidate
        cand, cand_val = steepest_ascent(cand)

        # Try a deterministic two‑entry escape move
        random.seed(seed_idx + 123456)   # deterministic re‑seeding for pair search
        cand, improved = pair_flip_optimize(cand, attempts=800)
        if improved:
            cand, cand_val = steepest_ascent(cand)

        # Keep the best matrix found so far
        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()

        seed_idx += 1

    # Final safety: if for any reason we never found a matrix (should not happen),
    # fall back to a simple Legendre construction.
    if best_mat is None:
        best_mat = legendre_matrix(n, diag=-1)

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
