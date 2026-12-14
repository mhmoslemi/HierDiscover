# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} aiming for a large determinant.
    For n=29 a quadratic‑residue start is used and then a long simulated‑annealing
    hill‑climb is performed, followed by a greedy polishing pass.
    """
    # ----------------------------------------------------------------------
    # 1.  Simple start for n = 29 (prime ≡ 1 (mod 4)): quadratic residues.
    # ----------------------------------------------------------------------
    if n != 29:
        # Fallback for other sizes – just return a random ±1 matrix.
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    qr = {(i * i) % n for i in range(1, n)}      # quadratic residues modulo n
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            M[i, j] = 1 if diff in qr else -1

    # ----------------------------------------------------------------------
    # Helper to recompute determinant (log‑abs) and matrix inverse.
    # ----------------------------------------------------------------------
    def recompute(A_int):
        """Return (sign, log|det|, inverse) for integer matrix A_int."""
        A = A_int.astype(np.float64)
        sign, logabs = np.linalg.slogdet(A)
        # In the unlikely event of a singular matrix, fall back to pseudo‑inverse.
        inv = np.linalg.inv(A) if sign != 0 else np.linalg.pinv(A)
        return sign, logabs, inv

    # ----------------------------------------------------------------------
    # 2.  Initialise bookkeeping.
    # ----------------------------------------------------------------------
    sign, logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    rng = np.random.default_rng()
    start_time = time.time()
    max_time = 300.0                     # seconds – comfortably below the 500 s limit

    # Temperature schedule (linear in log‑det space)
    T_initial = 0.2
    T_final   = 0.001

    # How often we recompute the full inverse to avoid drift.
    resync_interval = 5000

    it = 0
    n_range = range(n)

    # ----------------------------------------------------------------------
    # 3.  Simulated‑annealing hill‑climb (single‑entry flips).
    # ----------------------------------------------------------------------
    while time.time() - start_time < max_time:
        # --------------------------------------------------------------
        # Propose a random single‑entry flip.
        # --------------------------------------------------------------
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]                     # current entry (+1 or –1)
        inv_ji = inv[j, i]                # (j,i) element of the current inverse

        # Determinant change factor for flipping a_{ij} → -a_{ij}.
        factor = 1.0 - 2.0 * aij * inv_ji
        if factor == 0.0:
            # Would zero the determinant – reject outright.
            continue

        new_logabsdet = logabsdet + np.log(abs(factor))

        # --------------------------------------------------------------
        # Acceptance decision (simulated annealing on log‑det).
        # --------------------------------------------------------------
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        accept = False
        if new_logabsdet > logabsdet + 1e-12:
            accept = True
        else:
            if T > 0.0:
                delta = (new_logabsdet - logabsdet) / T
                # Guard against overflow in exp().
                if delta > -700 and rng.random() < np.exp(delta):
                    accept = True

        if accept:
            # ----------------------------------------------------------
            # Apply the flip and update the inverse via Sherman‑Morrison.
            # ----------------------------------------------------------
            M[i, j] = -aij
            logabsdet = new_logabsdet

            # u = -2*aij * e_i , v = e_j  →  denominator = 1 - 2*aij*inv_ji = factor
            denom = factor
            col = -2.0 * aij * inv[:, i]   # (A^{-1} u) column vector, shape (n,)
            row = inv[j, :]                # (v^{T} A^{-1}) row vector, shape (n,)
            inv = inv - np.outer(col, row) / denom

            # Track the best matrix seen so far.
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

        it += 1

        # --------------------------------------------------------------
        # Periodic full recompute to curb numerical drift.
        # --------------------------------------------------------------
        if it % resync_interval == 0:
            sign, logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

    # ----------------------------------------------------------------------
    # 4.  Greedy polishing: flip any entry that strictly increases |det|.
    # ----------------------------------------------------------------------
    eps = 1e-12
    improved = True
    while improved:
        improved = False
        # Compute the determinant‑change factor for every entry.
        factors = 1.0 - 2.0 * M * inv.T      # factor_{ij} = 1 - 2 a_{ij} (A^{-1})_{ji}
        rows, cols = np.where(np.abs(factors) > 1.0 + eps)
        for i, j in zip(rows, cols):
            aij = M[i, j]
            factor = factors[i, j]

            # Apply the improving flip.
            M[i, j] = -aij
            logabsdet += np.log(abs(factor))

            # Update the inverse (Sherman‑Morrison).
            denom = factor
            col = -2.0 * aij * inv[:, i]
            row = inv[j, :]
            inv = inv - np.outer(col, row) / denom

            improved = True
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()
        # If any improving flip was performed we start another scan.

    # ----------------------------------------------------------------------
    # 5.  Final accurate selection between the current matrix and the best seen.
    # ----------------------------------------------------------------------
    _, logdet_M, _ = recompute(M)
    _, logdet_best, _ = recompute(best_M)
    if logdet_M > logdet_best:
        best_M = M.copy()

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
