# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} aiming for a large determinant.
    Uses a quadratic‑residue start for n=29 and a hill‑climbing / simulated‑annealing
    search with fast rank‑1 updates of the matrix inverse.
    """
    # ----------------------------------------------------------------------
    # 1. Simple start for n = 29 (prime ≡ 1 (mod 4)): quadratic residues.
    # ----------------------------------------------------------------------
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # quadratic residues modulo n (excluding 0)
    qr = {(i * i) % n for i in range(1, n)}
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            M[i, j] = 1 if diff in qr else -1

    # ----------------------------------------------------------------------
    # 2. Initial bookkeeping: inverse and log‑determinant.
    # ----------------------------------------------------------------------
    A = M.astype(float)
    try:
        inv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(A)

    sign, logabsdet = np.linalg.slogdet(A)
    if sign == 0:
        # Singular start (should not happen) – assign -inf.
        logabsdet = -np.inf

    best_M = M.copy()
    best_logabsdet = logabsdet

    # ----------------------------------------------------------------------
    # 3. Simulated‑annealing / greedy hill‑climb loop.
    # ----------------------------------------------------------------------
    rng = np.random.default_rng(12345)   # deterministic seed
    start_time = time.time()
    max_time = 480.0                     # seconds – stay below the 500 s limit

    # Temperature schedule (log‑det space)
    T_initial = 0.05
    T_final   = 0.001

    # How often we recompute the full inverse to avoid drift.
    resync_interval = 2000

    it = 0
    last_improve = start_time  # time of the last improvement

    while time.time() - start_time < max_time:
        # --------------------------------------------------------------
        # Compute the determinant‑change factor for every entry.
        # --------------------------------------------------------------
        # factor = det(A')/det(A) for flipping a single entry a_ij.
        # Using Sherman‑Morrison, factor = 1 - 2*a_ij * inv[j,i].
        factor = 1.0 - 2.0 * M * inv.T                         # (n,n) array

        # Log‑absolute change for each entry.
        with np.errstate(divide='ignore', invalid='ignore'):
            delta_log = np.log(np.abs(factor))
        # Replace NaNs / -inf (coming from factor == 0) with -inf.
        delta_log[~np.isfinite(delta_log)] = -np.inf

        # --------------------------------------------------------------
        # Greedy step: apply any strictly improving flip.
        # --------------------------------------------------------------
        if np.any(delta_log > 1e-12):
            i, j = np.unravel_index(np.argmax(delta_log), (n, n))
            f = factor[i, j]
            aij = M[i, j]

            # Apply the flip.
            M[i, j] = -aij
            logabsdet += np.log(abs(f))

            # Sherman‑Morrison rank‑1 update of the inverse.
            # u = -2*aij*e_i , v = e_j → denominator = f
            col = -2.0 * aij * inv[:, i]   # (A^{-1} u)
            row = inv[j, :]                # (v^{T} A^{-1})
            inv = inv - np.outer(col, row) / f

            # Record best matrix.
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()
                last_improve = time.time()

            it += 1
            # Periodic full recompute to curb numerical drift.
            if it % resync_interval == 0:
                A = M.astype(float)
                try:
                    inv = np.linalg.inv(A)
                except np.linalg.LinAlgError:
                    inv = np.linalg.pinv(A)
                sign, logabsdet = np.linalg.slogdet(A)
                if sign == 0:
                    logabsdet = -np.inf
            continue

        # --------------------------------------------------------------
        # No improving move – perform a simulated‑annealing step.
        # --------------------------------------------------------------
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]
        f = factor[i, j]
        if f == 0.0:
            # Would zero the determinant; skip this proposal.
            it += 1
            continue
        delta = np.log(abs(f))

        # Linear temperature schedule.
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        accept = False
        if delta > 0.0:
            accept = True
        else:
            if T > 0.0:
                exponent = delta / T
                if exponent > -700:                 # avoid underflow
                    if rng.random() < np.exp(exponent):
                        accept = True

        if accept:
            # Apply the flip.
            M[i, j] = -aij
            logabsdet += delta

            # Update inverse via Sherman‑Morrison.
            col = -2.0 * aij * inv[:, i]
            row = inv[j, :]
            inv = inv - np.outer(col, row) / f

            # Track best matrix.
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()
                last_improve = time.time()

        # --------------------------------------------------------------
        # Periodic full recompute to curb drift.
        # --------------------------------------------------------------
        it += 1
        if it % resync_interval == 0:
            A = M.astype(float)
            try:
                inv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                inv = np.linalg.pinv(A)
            sign, logabsdet = np.linalg.slogdet(A)
            if sign == 0:
                logabsdet = -np.inf

        # --------------------------------------------------------------
        # If stagnated for a while, inject small random perturbations.
        # --------------------------------------------------------------
        if time.time() - last_improve > 30.0:
            for _ in range(5):
                ii = rng.integers(n)
                jj = rng.integers(n)
                M[ii, jj] = -M[ii, jj]
            A = M.astype(float)
            try:
                inv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                inv = np.linalg.pinv(A)
            sign, logabsdet = np.linalg.slogdet(A)
            if sign == 0:
                logabsdet = -np.inf
            last_improve = time.time()

    # ----------------------------------------------------------------------
    # Return the best matrix discovered.
    # ----------------------------------------------------------------------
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
