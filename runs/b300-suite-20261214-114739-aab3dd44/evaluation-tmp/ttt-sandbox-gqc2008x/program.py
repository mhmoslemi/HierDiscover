# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """Construct an n×n ±1 matrix with a large determinant.
    For n=29 (prime ≡ 1 mod 4) we start from the Paley construction
    and then perform an extended simulated‑annealing search with a
    final greedy refinement.
    """
    # ------------------------------------------------------------------
    # Non‑standard sizes: fall back to a random matrix.
    # ------------------------------------------------------------------
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ------------------------------------------------------------------
    # 1️⃣  Paley start (quadratic residues) – gives a decent baseline.
    # ------------------------------------------------------------------
    qr = {(i * i) % n for i in range(1, n)}          # non‑zero residues
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        diffs = (i - np.arange(n)) % n
        M[i, :] = np.where(np.isin(diffs, list(qr)), 1, -1).astype(np.int8)

    # ------------------------------------------------------------------
    # 2️⃣  Helpers for determinant bookkeeping.
    # ------------------------------------------------------------------
    def recompute(A_int):
        """Return (sign, log|det|, inverse) for integer matrix A_int."""
        A = A_int.astype(float)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(A)
        sign, logabs = np.linalg.slogdet(A)
        return sign, logabs, inv

    sign, logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    # ------------------------------------------------------------------
    # 3️⃣  Simulated‑annealing parameters.
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20231123)   # deterministic RNG
    start_time = time.time()
    max_time = 440.0                       # leave a margin for final steps
    T_initial = 0.6
    T_final = 0.001
    resync_interval = 3000
    it = 0
    last_improve_time = start_time

    # ------------------------------------------------------------------
    # 4️⃣  Main annealing loop.
    # ------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_time:
            break

        # ---- propose a random entry flip --------------------------------
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]          # current entry (+1 / -1)
        inv_ji = inv[j, i]     # (j,i) entry of the current inverse

        factor = 1.0 - 2.0 * aij * inv_ji
        if abs(factor) < 1e-14:           # would make the matrix singular
            continue

        new_logabsdet = logabsdet + np.log(abs(factor))

        # ---- temperature schedule (linear) -----------------------------
        progress = elapsed / max_time
        T = T_initial * (1.0 - progress) + T_final * progress

        # ---- Metropolis acceptance --------------------------------------
        accept = False
        if new_logabsdet > logabsdet + 1e-12:
            accept = True
        else:
            delta = (new_logabsdet - logabsdet) / T
            if delta > -700:              # protect against overflow
                if rng.random() < np.exp(delta):
                    accept = True

        if accept:
            # ---- apply the flip ----------------------------------------
            M[i, j] = -aij
            logabsdet = new_logabsdet

            # Sherman–Morrison update of the inverse
            denom = factor
            col = -2.0 * aij * inv[:, i]   # (A^{-1} u) vector
            row = inv[j, :]                # (v^{T} A^{-1}) vector
            inv = inv - np.outer(col, row) / denom

            # ---- keep the best seen so far -------------------------------
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()
                last_improve_time = time.time()

        it += 1

        # ---- periodic full recompute to curb numeric drift -----------
        if it % resync_interval == 0:
            sign, logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()
                last_improve_time = time.time()

        # ---- stagnation handling ----------------------------------------
        if time.time() - last_improve_time > 30.0:
            # reset to the best matrix found so far and recompute statistics
            M = best_M.copy()
            sign, logabsdet, inv = recompute(M)
            last_improve_time = time.time()

    # ------------------------------------------------------------------
    # 5️⃣  Final greedy ascent: flip any entry that still improves |det|.
    # ------------------------------------------------------------------
    improved = True
    while improved:
        improved = False
        # Compute the factor for every possible flip (vectorised)
        factor_mat = 1.0 - 2.0 * M * inv.T   # inv.T gives inv[j,i] at (i,j)
        abs_factor = np.abs(factor_mat)
        # Log‑gain for each flip
        with np.errstate(divide='ignore'):
            gain_log = np.log(abs_factor)
        # Mask entries that would increase the determinant magnitude
        mask = gain_log > 1e-12
        if not np.any(mask):
            break
        # Choose the most rewarding flip
        i, j = np.unravel_index(np.argmax(gain_log * mask), M.shape)
        aij = M[i, j]
        factor = factor_mat[i, j]

        # Apply the flip
        M[i, j] = -aij
        logabsdet += np.log(abs(factor))

        # Update inverse via Sherman‑Morrison
        denom = factor
        col = -2.0 * aij * inv[:, i]
        row = inv[j, :]
        inv = inv - np.outer(col, row) / denom

        improved = True
        if logabsdet > best_logabsdet:
            best_logabsdet = logabsdet
            best_M = M.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Return the best matrix discovered (entries ±1 as int8).
    # ------------------------------------------------------------------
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
