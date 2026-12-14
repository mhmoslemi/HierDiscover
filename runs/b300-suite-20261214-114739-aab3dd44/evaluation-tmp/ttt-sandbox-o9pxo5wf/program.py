# EVOLVE-BLOCK-START
import numpy as np, time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} aiming for a large determinant.
    Starts from a Paley (quadratic‑residue) construction for n = 29 and performs a
    simulated‑annealing hill‑climb with fast Sherman‑Morrison rank‑1 updates of the
    matrix inverse.  Cheap row/column sign‑flip moves are added to diversify the
    search while keeping |det| unchanged.
    """
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ----------------------------------------------------------------------
    # 1.  Paley (quadratic‑residue) start matrix for the prime n = 29.
    # ----------------------------------------------------------------------
    qr = {(i * i) % n for i in range(1, n)}                # quadratic residues modulo n
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            M[i, j] = 1 if diff in qr else -1

    # ----------------------------------------------------------------------
    # 2.  Helper to recompute determinant (log‑absolute) and inverse.
    # ----------------------------------------------------------------------
    def recompute(A_int):
        """Return (sign, log|det|, inverse) for integer matrix A_int."""
        A = A_int.astype(float)
        sign, logabs = np.linalg.slogdet(A)
        if sign == 0:
            inv = np.linalg.pinv(A)
        else:
            inv = np.linalg.inv(A)
        return sign, logabs, inv

    sign, logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    rng = np.random.default_rng()
    start_time = time.time()
    max_time = 300.0                     # seconds – safely under the 500 s limit

    # Temperature schedule (log‑det space)
    T_initial = 0.02
    T_final   = 1e-4

    # How often we recompute the full inverse to curb numerical drift.
    resync_interval = 2000

    # Small probability for cheap row/column sign‑flip moves.
    row_flip_prob = 0.001
    col_flip_prob = 0.001

    it = 0
    stagnation = 0

    while time.time() - start_time < max_time:
        # --------------------------------------------------------------
        # 3.  Propose a set of K random single‑entry flips and keep the best.
        # --------------------------------------------------------------
        K = 8
        best_candidate = None
        best_new_log = -np.inf
        best_factor = None
        for _ in range(K):
            i = rng.integers(n)
            j = rng.integers(n)
            aij = M[i, j]
            inv_ji = inv[j, i]
            factor = 1.0 - 2.0 * aij * inv_ji
            if factor == 0.0 or abs(factor) < 1e-12:
                continue
            new_log = logabsdet + np.log(abs(factor))
            if new_log > best_new_log:
                best_new_log = new_log
                best_candidate = (i, j, aij, inv_ji)
                best_factor = factor

        # If no valid candidate was found, skip this iteration.
        if best_candidate is None:
            continue

        i, j, aij, inv_ji = best_candidate

        # --------------------------------------------------------------
        # 4.  Acceptance decision (simulated annealing on log‑det).
        # --------------------------------------------------------------
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        accept = False
        if best_new_log > logabsdet + 1e-12:
            accept = True
        else:
            if T > 0.0:
                delta = (best_new_log - logabsdet) / T
                if delta > -700:                     # avoid overflow in exp
                    if rng.random() < np.exp(delta):
                        accept = True

        if accept:
            # ----------------------------------------------------------
            # Apply the flip and update the inverse via Sherman‑Morrison.
            # ----------------------------------------------------------
            M[i, j] = -aij
            # u = -2*aij * e_i , v = e_j  →  denom = 1 - 2*aij*inv_ji = factor
            denom = best_factor
            col = -2.0 * aij * inv[:, i]      # (A^{-1} u) column vector
            row = inv[j, :]                   # (v^{T} A^{-1}) row vector
            inv = inv - np.outer(col, row) / denom

            logabsdet = best_new_log

            # Track the best matrix seen so far.
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()
                stagnation = 0
            else:
                stagnation += 1
        else:
            stagnation += 1

        # --------------------------------------------------------------
        # 5.  Cheap row/column sign‑flip moves (do not change |det|).
        # --------------------------------------------------------------
        if rng.random() < row_flip_prob:
            r = rng.integers(n)
            M[r, :] = -M[r, :]
            inv[:, r] = -inv[:, r]          # right‑multiply by D (column sign change)

        if rng.random() < col_flip_prob:
            c = rng.integers(n)
            M[:, c] = -M[:, c]
            inv[c, :] = -inv[c, :]          # left‑multiply by D (row sign change)

        it += 1

        # --------------------------------------------------------------
        # 6.  Periodic full recompute to curb numerical drift.
        # --------------------------------------------------------------
        if it % resync_interval == 0:
            sign, logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

        # --------------------------------------------------------------
        # 7.  Simple stagnation‑based restart – re‑seed from the current best.
        # --------------------------------------------------------------
        if stagnation > 250000:
            M = best_M.copy()
            sign, logabsdet, inv = recompute(M)
            stagnation = 0

    # Return the best matrix discovered (still only ±1 entries).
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
