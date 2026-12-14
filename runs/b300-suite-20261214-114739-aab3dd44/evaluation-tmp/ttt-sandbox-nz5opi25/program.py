# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} aiming for a large determinant.
    Starts from a Paley matrix for n=29 (prime ≡ 1 mod 4) and performs greedy
    hill‑climbing using Sherman‑Morrison rank‑1 updates of the matrix inverse.
    Random perturbations are applied when no improving single‑entry flip exists.
    The algorithm runs up to the allowed time (≈470 s) and returns the best
    matrix observed.
    """
    # Fallback for sizes other than 29.
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # Deterministic RNG for reproducibility.
    rng = np.random.default_rng(12345)

    # ------------------------------------------------------------------
    # 1. Build the Paley start matrix for n = 29.
    # ------------------------------------------------------------------
    # Quadratic residues modulo n (excluding 0).
    qr = {(i * i) % n for i in range(1, n)}
    idx = np.arange(n)
    diff = (idx[:, None] - idx[None, :]) % n                # (n, n) array of differences
    qr_arr = np.array(list(qr), dtype=int)
    M = np.where(np.isin(diff, qr_arr), 1, -1).astype(np.int8)

    # ------------------------------------------------------------------
    # 2. Initial inverse and log‑determinant (double precision).
    # ------------------------------------------------------------------
    def recompute(mat):
        """Re‑compute the inverse and log‑absolute‑determinant of an integer matrix."""
        A = mat.astype(float)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(A)
        sign, logabs = np.linalg.slogdet(A)
        return inv, sign, logabs

    inv_mat, sign, logabsdet = recompute(M)

    best_M = M.copy()
    best_logabsdet = logabsdet

    # ------------------------------------------------------------------
    # 3. Greedy hill‑climbing with occasional random perturbations.
    # ------------------------------------------------------------------
    start_time = time.time()
    max_time = 470.0                     # stay well under the 500 s limit
    full_recalc_every = 300
    flips_since_recalc = 0
    n = M.shape[0]

    while time.time() - start_time < max_time:
        # Determinant change factor for flipping each entry:
        # factor[i,j] = 1 - 2 * M[i,j] * inv_mat[j,i]
        factor = 1.0 - 2.0 * M * inv_mat.T

        # Log improvement = log|factor|
        with np.errstate(divide='ignore'):
            log_imp = np.log(np.abs(factor))

        # Keep only entries that would increase the determinant magnitude.
        log_imp[log_imp <= 1e-12] = -np.inf
        max_imp = np.max(log_imp)

        if max_imp == -np.inf:
            # No improving single‑entry flip – perform a modest random perturbation.
            k = rng.integers(1, 12)          # number of random flips
            M = best_M.copy()
            for _ in range(k):
                i = rng.integers(n)
                j = rng.integers(n)
                M[i, j] = -M[i, j]
            inv_mat, sign, logabsdet = recompute(M)
            flips_since_recalc = 0
            continue

        # Choose the flip with the largest improvement.
        i, j = np.unravel_index(np.argmax(log_imp), log_imp.shape)
        aij = M[i, j]
        f = factor[i, j]                     # determinant ratio for this flip

        # Apply the flip.
        M[i, j] = -aij
        logabsdet += np.log(abs(f))

        # Sherman–Morrison rank‑1 update of the inverse.
        # u = -2 * aij * e_i , v = e_j
        col = -2.0 * aij * inv_mat[:, i]      # (n,) column vector
        row = inv_mat[j, :]                   # (n,) row vector
        inv_mat = inv_mat - np.outer(col, row) / f

        flips_since_recalc += 1

        # Track the best matrix encountered.
        if logabsdet > best_logabsdet:
            best_logabsdet = logabsdet
            best_M = M.copy()

        # Periodic full recompute to curb numerical drift.
        if flips_since_recalc >= full_recalc_every:
            inv_mat, sign, logabsdet = recompute(M)
            flips_since_recalc = 0

    # Return the best matrix found (still only ±1 entries).
    return best_M.astype(np.int8)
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
