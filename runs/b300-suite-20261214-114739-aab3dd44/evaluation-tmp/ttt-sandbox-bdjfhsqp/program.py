# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} aiming for a large determinant.
    Uses a Paley quadratic‑residue start and an extended simulated‑annealing
    with Sherman‑Morrison rank‑1 updates. The search runs for up to ~460 s,
    considerably longer than the reference solution, to improve the best
    determinant found.
    """
    # Fallback for sizes other than 29
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ----------------------------------------------------------------------
    # 1. Quadratic‑residue (Paley) start for the prime n = 29 (≡ 1 (mod 4))
    # ----------------------------------------------------------------------
    qr = {(i * i) % n for i in range(1, n)}   # quadratic residues modulo n, excluding 0
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            M[i, j] = 1 if diff in qr else -1

    # ----------------------------------------------------------------------
    # 2. Helper: recompute (log‑abs‑determinant, inverse) of an integer matrix
    # ----------------------------------------------------------------------
    def recompute(A_int):
        """Return (log|det|, inverse) for integer matrix A_int."""
        A = A_int.astype(np.float64)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(A)
        sign, logabs = np.linalg.slogdet(A)
        # sign is ±1 (or 0 if singular); we only need logabs for comparison.
        return logabs, inv

    # ----------------------------------------------------------------------
    # 3. Initial bookkeeping
    # ----------------------------------------------------------------------
    logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    rng = np.random.default_rng(123456789)   # deterministic RNG for reproducibility
    start_time = time.time()
    max_time = 460.0                          # seconds – safely under the 500 s limit

    # Temperature schedule (log‑det space)
    T_initial = 0.20
    T_final   = 0.001

    # Periodic full recompute to curb numerical drift.
    resync_interval = 5000

    it = 0
    while time.time() - start_time < max_time:
        # --------------------------------------------------------------
        # Propose a random single‑entry flip.
        # --------------------------------------------------------------
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]                     # current entry (±1)
        inv_ji = inv[j, i]                # (j,i) element of the current inverse

        # Determinant change factor for flipping a_{ij} → -a_{ij}.
        factor = 1.0 - 2.0 * aij * inv_ji
        if factor == 0.0:
            # Would zero the determinant → reject outright.
            continue

        new_logabsdet = logabsdet + np.log(abs(factor))

        # --------------------------------------------------------------
        # Acceptance decision (simulated annealing on log‑det).
        # --------------------------------------------------------------
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        accept = False
        if new_logabsdet > logabsdet:
            accept = True
        else:
            if T > 0.0:
                delta = (new_logabsdet - logabsdet) / T
                if delta > -700:          # avoid underflow in np.exp
                    if rng.random() < np.exp(delta):
                        accept = True

        if accept:
            # ----------------------------------------------------------
            # Apply the flip and update the inverse (Sherman‑Morrison).
            # ----------------------------------------------------------
            M[i, j] = -aij
            logabsdet = new_logabsdet

            # Sherman‑Morrison rank‑1 update:
            # u = -2*aij * e_i, v = e_j
            # denom = 1 + vᵀ A⁻¹ u = factor
            denom = factor
            col = -2.0 * aij * inv[:, i]   # A⁻¹ u (column vector)
            row = inv[j, :]                # vᵀ A⁻¹ (row vector)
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
            logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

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
