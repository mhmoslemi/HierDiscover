# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n ±1 matrix aiming for a large absolute determinant.
    For n=29 (prime ≡ 1 (mod 4)) we start from the Paley construction (quadratic residues)
    and then improve it by a combination of greedy hill‑climbing and simulated‑annealing
    using Sherman‑Morrison rank‑1 updates of the inverse matrix.
    """
    # ----------------------------------------------------------------------
    # 1.  Starting matrix (Paley for n=29)
    # ----------------------------------------------------------------------
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # Quadratic residues modulo n (excluding 0)
    qr = {(i * i) % n for i in range(1, n)}
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            M[i, j] = 1 if diff in qr else -1

    # ----------------------------------------------------------------------
    # 2.  Helper to recompute inverse and log‑det from scratch
    # ----------------------------------------------------------------------
    def recompute(A_int):
        """Return (sign, logabsdet, inverse) for integer matrix A_int."""
        A = A_int.astype(float)
        inv = np.linalg.inv(A)
        sign, logabs = np.linalg.slogdet(A)
        return sign, logabs, inv

    # Initial bookkeeping
    sign, logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    rng = np.random.default_rng()
    start_time = time.time()
    max_time = 480.0                         # aim to stay below the 500 s limit

    # Temperature schedule (log‑det space)
    T_initial = 0.5
    T_final   = 1e-5

    # Periodic full recompute to curb numerical drift
    resync_interval = 4000
    it = 0

    # ----------------------------------------------------------------------
    # 3.  Main optimisation loop
    # ----------------------------------------------------------------------
    while time.time() - start_time < max_time:
        # --------------------------------------------------------------
        # Greedy hill‑climbing: flip any entry that increases |det|
        # --------------------------------------------------------------
        # Compute factor matrix for flipping each entry.
        # factor_{ij} = 1 - 2 * M[i,j] * inv[j,i]
        factor_mat = 1.0 - 2.0 * M.astype(np.float64) * inv.T
        abs_factor = np.abs(factor_mat)

        # Identify entries that would improve the determinant (|factor|>1)
        improvement_mask = abs_factor > 1.0 + 1e-12
        if np.any(improvement_mask):
            # Choose the entry with the largest improvement.
            masked_abs = abs_factor * improvement_mask
            i, j = divmod(np.argmax(masked_abs), n)
            aij = M[i, j]
            factor = factor_mat[i, j]

            # Apply the flip.
            M[i, j] = -aij
            logabsdet += np.log(abs_factor[i, j])

            # Sherman‑Morrison rank‑1 update of the inverse.
            # u = -2*aij*e_i , v = e_j
            col = -2.0 * aij * inv[:, i]    # shape (n,)
            row = inv[j, :]                 # shape (n,)
            inv = inv - np.outer(col, row) / factor

            # Update best if improved.
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()
            it += 1
            # Periodically resync to avoid drift.
            if it % resync_interval == 0:
                sign, logabsdet, inv = recompute(M)
                if logabsdet > best_logabsdet:
                    best_logabsdet = logabsdet
                    best_M = M.copy()
            continue  # back to start of while loop

        # --------------------------------------------------------------
        # No greedy improvement left – perform simulated‑annealing step.
        # --------------------------------------------------------------
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]
        inv_ji = inv[j, i]
        factor = 1.0 - 2.0 * aij * inv_ji
        # If factor == 0 the flip would make the matrix singular – reject.
        if factor == 0.0:
            continue

        new_logabsdet = logabsdet + np.log(abs(factor))

        # Temperature based on elapsed fraction.
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        # Acceptance rule (Metropolis).
        accept = False
        if new_logabsdet > logabsdet:
            accept = True
        else:
            delta = (new_logabsdet - logabsdet) / T
            if delta > -700:  # guard against overflow
                if rng.random() < np.exp(delta):
                    accept = True

        if accept:
            # Apply the flip.
            M[i, j] = -aij
            logabsdet = new_logabsdet

            # Update inverse via Sherman‑Morrison.
            col = -2.0 * aij * inv[:, i]
            row = inv[j, :]
            inv = inv - np.outer(col, row) / factor

            # Track best matrix.
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

        it += 1
        if it % resync_interval == 0:
            sign, logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

    # Return the best matrix discovered.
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
