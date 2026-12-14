# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} that attempts to maximize
    the absolute value of its determinant.
    
    For n=29 (a prime ≡ 1 (mod 4)) the construction starts from the Paley
    quadratic‑residue matrix, performs a greedy hill‑climb that only accepts
    determinant‑increasing flips, and then continues with simulated annealing
    (including occasional downhill moves) while maintaining the matrix inverse
    via Sherman‑Morrison updates.  The best matrix seen during the search is
    returned.
    """
    # ----------------------------------------------------------------------
    # 0.  Fallback for sizes other than 29
    # ----------------------------------------------------------------------
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ----------------------------------------------------------------------
    # 1.  Paley start (quadratic residues) – a good deterministic seed.
    # ----------------------------------------------------------------------
    qr = {(i * i) % n for i in range(1, n)}           # quadratic residues (excluding 0)
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            M[i, j] = 1 if diff in qr else -1

    # ----------------------------------------------------------------------
    # 2.  Helper: recompute full inverse and log‑determinant.
    # ----------------------------------------------------------------------
    def recompute(A_int):
        A = A_int.astype(float)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(A)
        _, logabs = np.linalg.slogdet(A)
        return logabs, inv

    # Initial bookkeeping
    logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    # ----------------------------------------------------------------------
    # 3.  Greedy hill‑climb – accept only flips that increase |det|.
    # ----------------------------------------------------------------------
    while True:
        # Determinant‑change factor for flipping entry (i,j):
        #   det(A') = det(A) * (1 - 2 * a_ij * (A^{-1})_{j,i})
        factor_mat = 1.0 - 2.0 * M * inv.T          # shape (n, n), float64
        # Look for any factor > 1 (strict increase)
        improvement_mask = factor_mat > (1.0 + 1e-12)
        if not np.any(improvement_mask):
            break                                    # no improving flip found

        # Pick the entry giving the largest multiplicative gain
        i, j = np.unravel_index(np.argmax(factor_mat), factor_mat.shape)
        factor = factor_mat[i, j]
        aij = M[i, j]

        # Apply the flip
        M[i, j] = -aij
        logabsdet += np.log(abs(factor))

        # Update inverse via Sherman‑Morrison:
        #   u = -2*aij * e_i,   v = e_j
        col = -2.0 * aij * inv[:, i]                # (n,)
        row = inv[j, :]                             # (n,)
        inv = inv - np.outer(col, row) / factor

        # Record best matrix seen so far
        if logabsdet > best_logabsdet:
            best_logabsdet = logabsdet
            best_M = M.copy()

        # Periodic (here: after each greedy step) recompute to keep numerical
        # stability in check.
        logabsdet, inv = recompute(M)

    # ----------------------------------------------------------------------
    # 4.  Simulated annealing – explore the neighbourhood more thoroughly.
    # ----------------------------------------------------------------------
    rng = np.random.default_rng(123456789)          # deterministic RNG
    start_time = time.time()
    max_time = 470.0                                 # seconds (leaves margin)
    T_initial = 0.05
    T_final   = 0.001
    resync_interval = 2000                          # full recompute every N steps
    it = 0

    while time.time() - start_time < max_time:
        # ---- propose a random single‑entry flip ---------------------------------
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]
        inv_ji = inv[j, i]
        factor = 1.0 - 2.0 * aij * inv_ji
        if factor == 0.0:
            continue                                 # would make determinant zero

        new_logabsdet = logabsdet + np.log(abs(factor))

        # ---- temperature (linear schedule) ------------------------------------
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        # ---- acceptance test ---------------------------------------------------
        accept = False
        if new_logabsdet > logabsdet + 1e-12:
            accept = True
        else:
            delta = (new_logabsdet - logabsdet) / T
            if delta > -700:                         # prevent underflow in exp()
                if rng.random() < np.exp(delta):
                    accept = True

        if accept:
            # ---- apply flip and update bookkeeping ----------------------------
            M[i, j] = -aij
            logabsdet = new_logabsdet

            # Sherman‑Morrison rank‑1 update of the inverse
            col = -2.0 * aij * inv[:, i]
            row = inv[j, :]
            inv = inv - np.outer(col, row) / factor

            # Track the best matrix discovered.
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

        it += 1

        # ---- periodic full recompute to curb numerical drift ------------------
        if it % resync_interval == 0:
            logabsdet, inv = recompute(M)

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
