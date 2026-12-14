# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (target n=29) with a large absolute determinant.
    The algorithm:
      1. Initialise with a deterministic Paley quadratic‑residue matrix (optimal for
         primes n ≡ 1 (mod 4)).
      2. Perform a greedy determinant‑increasing search that flips single entries.
         The effect of a flip on the determinant is computed analytically via the
         matrix inverse, which is updated efficiently with the Sherman‑Morrison
         formula.
      3. When a local optimum is reached (no single flip improves the determinant),
         apply a modest random perturbation and repeat the greedy phase.
      4. Keep the best matrix seen during the whole run.
    The routine stops well before the 500 s evaluation limit.
    """
    # ----------------------------------------------------------------------
    # Helper: Paley quadratic‑residue construction (good deterministic start)
    # ----------------------------------------------------------------------
    if n == 29:
        # Quadratic residues modulo n (non‑zero squares)
        qr = { (i * i) % n for i in range(1, n) }
        mat = np.empty((n, n), dtype=np.int8)
        for i in range(n):
            for j in range(n):
                diff = (i - j) % n
                mat[i, j] = 1 if diff in qr else -1
        cur = mat
    else:
        # Fallback: random ±1 start
        cur = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ----------------------------------------------------------------------
    # Initialise determinant (log‑absolute) and matrix inverse
    # ----------------------------------------------------------------------
    cur_float = cur.astype(np.float64)
    sign, logdet = np.linalg.slogdet(cur_float)
    if sign == 0:                # Extremely unlikely, but guard against singular start
        cur = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        cur_float = cur.astype(np.float64)
        sign, logdet = np.linalg.slogdet(cur_float)
    cur_logdet = logdet if sign != 0 else -np.inf
    cur_inv = np.linalg.inv(cur_float)

    # Record the best matrix found so far
    best_mat = cur.copy()
    best_logdet = cur_logdet

    # ----------------------------------------------------------------------
    # Greedy improvement loop with occasional random restarts
    # ----------------------------------------------------------------------
    start_time = time.time()
    TIME_LIMIT = 460.0               # seconds – a safety margin below the 500 s ceiling
    RECOMPUTE_EVERY = 500            # recompute the inverse from scratch periodically
    flips_since_recompute = 0

    while True:
        # Respect the overall time budget
        if time.time() - start_time > TIME_LIMIT:
            break

        # --------------------------------------------------------------
        # Evaluate the effect of flipping each entry:
        #   det(M') = det(M) * (1 - 2 * M[i,j] * (M^{-1})[j,i])
        # --------------------------------------------------------------
        factor = 1.0 - 2.0 * cur * cur_inv.T          # shape (n, n), float64
        improve = np.abs(factor) - 1.0                # positive => magnitude increase
        max_imp = improve.max()

        if max_imp <= 1e-12:
            # ------------------------------------------------------------------
            # No single‑entry flip can improve the determinant.
            # Apply a modest random perturbation to escape the basin of attraction.
            # ------------------------------------------------------------------
            if time.time() - start_time > TIME_LIMIT * 0.9:
                # Insufficient time left for a meaningful restart – finish.
                break
            # Randomly flip ~5 % of the entries of the current best matrix
            num_flip = max(1, int(0.05 * n * n))
            cur = best_mat.copy()
            for _ in range(num_flip):
                i = random.randrange(n)
                j = random.randrange(n)
                cur[i, j] = -cur[i, j]
            cur_float = cur.astype(np.float64)
            sign, logdet = np.linalg.slogdet(cur_float)
            cur_logdet = logdet if sign != 0 else -np.inf
            cur_inv = np.linalg.inv(cur_float)
            flips_since_recompute = 0
            continue

        # --------------------------------------------------------------
        # Perform the most beneficial single flip
        # --------------------------------------------------------------
        i, j = np.unravel_index(np.argmax(improve), improve.shape)
        f = factor[i, j]                 # multiplicative factor for the determinant
        old_val = cur[i, j]              # value before the flip

        # Apply the sign change
        cur[i, j] = -old_val
        cur_logdet += np.log(abs(f))

        # ------------------------------------------------------------------
        # Sherman‑Morrison update of the inverse:
        #   M' = M - 2*old_val * e_i e_jᵀ
        #   inv' = inv + (2*old_val / f) * (inv[:, i] ⊗ inv[j, :])
        # ------------------------------------------------------------------
        col_i = cur_inv[:, i].copy()
        row_j = cur_inv[j, :].copy()
        coeff = (2.0 * old_val) / f
        cur_inv = cur_inv + coeff * np.outer(col_i, row_j)

        flips_since_recompute += 1
        if flips_since_recompute >= RECOMPUTE_EVERY:
            # Periodically recompute from scratch to curb numerical drift
            cur_inv = np.linalg.inv(cur.astype(np.float64))
            flips_since_recompute = 0

        # ------------------------------------------------------------------
        # Record a new global best if the improvement beats the record
        # ------------------------------------------------------------------
        if cur_logdet > best_logdet:
            best_logdet = cur_logdet
            best_mat = cur.copy()

    # ----------------------------------------------------------------------
    # Return the best matrix discovered (ensuring strict ±1 entries)
    # ----------------------------------------------------------------------
    best_mat[best_mat == 0] = 1
    return best_mat.astype(np.int8)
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
