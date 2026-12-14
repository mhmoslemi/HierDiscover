# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} targeting a large determinant.
    For n=29 (prime ≡ 1 mod 4) we start from the quadratic‑residue Paley matrix
    and then perform an extensive simulated‑annealing hill‑climb using Sherman‑Morrison
    rank‑1 updates to keep the determinant update cheap.
    """
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ----------------------------------------------------------------------
    # 1. Build the Paley (quadratic‑residue) matrix for n = 29.
    # ----------------------------------------------------------------------
    qr = {(i * i) % n for i in range(1, n)}            # quadratic residues modulo n (no zero)
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            M[i, j] = 1 if diff in qr else -1

    # ----------------------------------------------------------------------
    # 2. Helper to recompute the exact inverse and log‑abs‑det.
    # ----------------------------------------------------------------------
    def recompute(A_int):
        """Return (logabsdet, inverse) for integer matrix A_int."""
        A = A_int.astype(np.float64)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(A)
        sign, logabs = np.linalg.slogdet(A)
        if sign == 0:
            logabs = -np.inf
        return logabs, inv

    # ----------------------------------------------------------------------
    # 3. Initialise bookkeeping.
    # ----------------------------------------------------------------------
    logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    rng = np.random.default_rng(123456789)   # deterministic RNG
    start_time = time.time()
    max_time = 380.0                         # seconds; safe under the 500 s limit

    # Temperature schedule (simulated annealing)
    T_initial = 0.5
    T_final   = 0.005

    # Occasionally recompute the full inverse to avoid drift.
    resync_interval = 1500

    iteration = 0

    # ----------------------------------------------------------------------
    # 4. Simulated‑annealing loop.
    # ----------------------------------------------------------------------
    while time.time() - start_time < max_time:
        # ---- propose a random single‑entry flip ---------------------------------
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]                     # current ±1 entry
        inv_ji = inv[j, i]                # element (j,i) of the current inverse

        factor = 1.0 - 2.0 * aij * inv_ji
        if factor == 0.0:
            # would make the determinant zero – reject immediately
            continue

        new_logabsdet = logabsdet + np.log(abs(factor))

        # ---- temperature according to elapsed time -------------------------------
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        # ---- acceptance rule ----------------------------------------------------
        accept = False
        if new_logabsdet > logabsdet:
            accept = True
        else:
            # Metropolis criterion
            if T > 0.0:
                delta = (new_logabsdet - logabsdet) / T
                if delta > -700:          # avoid overflow in exp()
                    if rng.random() < np.exp(delta):
                        accept = True

        if accept:
            # ---- apply flip and update bookkeeping --------------------------------
            M[i, j] = -aij
            logabsdet = new_logabsdet

            # Sherman‑Morrison update of the inverse
            # u = -2*aij * e_i, v = e_j
            denom = factor
            col = -2.0 * aij * inv[:, i]    # (A^{-1} u) vector, shape (n,)
            row = inv[j, :]                 # (v^T A^{-1}) vector, shape (n,)
            inv = inv - np.outer(col, row) / denom

            # track the best matrix observed so far
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

        iteration += 1

        # ---- periodic full recompute to curb numerical drift --------------------
        if iteration % resync_interval == 0:
            logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

    # ----------------------------------------------------------------------
    # 5. Deterministic greedy improvement phase (hill climbing).
    #    We start from the best matrix seen during annealing.
    # ----------------------------------------------------------------------
    M = best_M.copy()
    logabsdet, inv = recompute(M)
    improved = True
    while improved:
        improved = False
        # Random order helps avoid systematic loops.
        rows = rng.permutation(n)
        cols = rng.permutation(n)
        for i in rows:
            for j in cols:
                aij = M[i, j]
                inv_ji = inv[j, i]
                factor = 1.0 - 2.0 * aij * inv_ji
                if factor == 0.0:
                    continue
                if abs(factor) > 1.0 + 1e-12:
                    # This flip strictly increases |det|.
                    M[i, j] = -aij
                    logabsdet += np.log(abs(factor))

                    # Update the inverse using the same Sherman‑Morrison step.
                    col = -2.0 * aij * inv[:, i]
                    row = inv[j, :]
                    inv = inv - np.outer(col, row) / factor

                    improved = True
        # Clean up drift after a full pass if any improvement happened.
        if improved:
            logabsdet, inv = recompute(M)

    return M.astype(np.int8)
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
