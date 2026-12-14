# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming to maximize |det|.
    For n=29, start from Paley construction, perform greedy local improvements,
    then prolonged simulated‑annealing using Sherman‑Morrison rank‑1 updates.
    """
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # Paley construction (quadratic residues) for prime n ≡ 1 (mod 4)
    residues = {(i * i) % n for i in range(1, n)}
    idx = np.arange(n)
    diff = (idx[:, None] - idx[None, :]) % n
    M = np.where(np.isin(diff, list(residues)), 1, -1).astype(np.int8)

    def recompute(A_int):
        """Return (logabsdet, inverse) for integer matrix A_int."""
        A = A_int.astype(float)
        sign, logabs = np.linalg.slogdet(A)
        if sign == 0:
            inv = np.linalg.pinv(A)
        else:
            inv = np.linalg.inv(A)
        return logabs, inv

    # Initial determinant magnitude and inverse
    logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    # ----------------------------------------------------------------------
    # 1. Greedy ascent: keep flipping single entries that increase |det|.
    # ----------------------------------------------------------------------
    greedy_flip_count = 0
    while True:
        factor = 1.0 - 2.0 * M * inv.T
        abs_factor = np.abs(factor)
        mask = abs_factor > (1.0 + 1e-12)
        if not np.any(mask):
            break
        # Compute log‑increase for each candidate.
        logabs_vals = np.full_like(abs_factor, -np.inf)
        np.log(abs_factor, out=logabs_vals, where=mask)
        flat_idx = np.argmax(logabs_vals)
        i, j = divmod(flat_idx, n)

        aij = M[i, j]
        factor_ij = factor[i, j]
        # Update log‑determinant.
        logabsdet += np.log(abs_factor[i, j])
        # Apply the flip.
        M[i, j] = -aij
        # Sherman‑Morrison rank‑1 update of the inverse.
        col = -2.0 * aij * inv[:, i]          # A^{-1} u, with u = -2 aij e_i
        row = inv[j, :]                       # v^{T} A^{-1}, with v = e_j
        inv = inv - np.outer(col, row) / factor_ij

        greedy_flip_count += 1
        if logabsdet > best_logabsdet:
            best_logabsdet = logabsdet
            best_M = M.copy()

        if greedy_flip_count % 200 == 0:
            logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

    # ----------------------------------------------------------------------
    # 2. Simulated‑annealing refinement.
    # ----------------------------------------------------------------------
    rng = np.random.default_rng()
    start_time = time.time()
    max_time = 460.0   # seconds – stay below the 500 s limit
    T_initial = 0.2
    T_final   = 0.001
    resync_interval = 3000
    it = 0

    while time.time() - start_time < max_time:
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]
        inv_ji = inv[j, i]
        factor = 1.0 - 2.0 * aij * inv_ji
        if factor == 0.0:
            continue
        delta_logabs = np.log(abs(factor))

        # Temperature schedule (linear in log‑det space)
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        accept = False
        if delta_logabs > 1e-12:
            accept = True
        else:
            if T > 0.0:
                # Metropolis criterion for down‑hill moves.
                prob = np.exp(delta_logabs / T)
                if rng.random() < prob:
                    accept = True

        if accept:
            # Apply the flip.
            M[i, j] = -aij
            logabsdet += delta_logabs
            # Sherman‑Morrison update.
            col = -2.0 * aij * inv[:, i]
            row = inv[j, :]
            inv = inv - np.outer(col, row) / factor

            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

        it += 1
        if it % resync_interval == 0:
            logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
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
