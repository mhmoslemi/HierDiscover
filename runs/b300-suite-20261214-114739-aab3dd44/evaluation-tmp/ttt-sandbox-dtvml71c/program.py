# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming for a large |det|.
    For n=29 we use a quadratic‑residue start and perform a greedy
    improvement using Sherman‑Morrison updates of the inverse.
    """
    if n != 29:
        # Fallback for other sizes: simple random matrix
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # ----------------------------------------------------------------------
    # Helper: quadratic‑residue matrix (used as a structured initial point)
    # ----------------------------------------------------------------------
    def quadratic_residue_matrix(size):
        residues = {pow(i, 2, size) for i in range(1, size)}
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    # ----------------------------------------------------------------------
    # Search parameters
    # ----------------------------------------------------------------------
    start_time = time.time()
    max_time = 470.0                     # leave margin before the 500 s limit
    eps = 1e-12
    best_matrix = None
    best_logdet = -np.inf                # log‑abs‑det of the best matrix found

    attempt = 0
    while time.time() - start_time < max_time:
        attempt += 1

        # --------------------------------------------------------------
        # 1️⃣ Choose a starting matrix
        # --------------------------------------------------------------
        if attempt == 1:
            cur = quadratic_residue_matrix(n)          # deterministic start
        else:
            cur = np.random.choice([-1, 1], size=(n, n)).astype(int)

        # Ensure the matrix is invertible; otherwise skip this attempt
        try:
            sign, cur_logdet = np.linalg.slogdet(cur.astype(float))
            if sign == 0:
                continue
            inv = np.linalg.inv(cur.astype(float))
        except np.linalg.LinAlgError:
            continue

        # --------------------------------------------------------------
        # 2️⃣ Greedy local optimisation (single‑entry flips)
        # --------------------------------------------------------------
        flips_since_ref = 0
        while True:
            # Factor for flipping entry (i,j): det_new = det_cur * (1 - 2*a_ij * inv[j,i])
            factor_matrix = 1.0 - 2.0 * cur * inv.T   # shape (n, n)
            abs_factor = np.abs(factor_matrix)
            i, j = np.unravel_index(np.argmax(abs_factor), abs_factor.shape)
            best_factor = factor_matrix[i, j]

            # No improving flip available → local optimum reached
            if np.abs(best_factor) <= 1.0 + eps:
                break

            # Apply the flip
            old_val = cur[i, j]
            delta = -2 * old_val                # change needed to flip the sign
            cur[i, j] = -old_val

            # Sherman‑Morrison rank‑1 update of the inverse
            col_i = inv[:, i].copy()            # column i of the current inverse
            row_j = inv[j, :].copy()            # row   j of the current inverse
            inv = inv - (delta * np.outer(col_i, row_j)) / best_factor

            # Update the log‑absolute determinant
            cur_logdet += math.log(abs(best_factor))
            flips_since_ref += 1

            # Occasionally recompute the inverse from scratch to curb numerical drift
            if flips_since_ref % 200 == 0:
                try:
                    sign, cur_logdet = np.linalg.slogdet(cur.astype(float))
                    if sign == 0:
                        break
                    inv = np.linalg.inv(cur.astype(float))
                except np.linalg.LinAlgError:
                    break

        # --------------------------------------------------------------
        # 3️⃣ Record the best matrix seen so far
        # --------------------------------------------------------------
        if cur_logdet > best_logdet:
            best_logdet = cur_logdet
            best_matrix = cur.copy()

        # Early exit if we are about to run out of allocated time
        if time.time() - start_time > max_time - 5.0:
            break

    # ----------------------------------------------------------------------
    # Fallback (should never happen) – return a random ±1 matrix
    # ----------------------------------------------------------------------
    if best_matrix is None:
        best_matrix = np.random.choice([-1, 1], size=(n, n)).astype(int)

    return best_matrix.astype(int)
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
