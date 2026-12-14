# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Build a ±1 matrix of order n (default 29) with a high determinant.
    Starts from the Paley (Legendre‑symbol) construction and then
    performs an extensive greedy search using Sherman‑Morrison updates
    for fast determinant evaluation.
    """
    size = n

    # ---- Paley (Legendre‑symbol) base matrix ----
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # Normalise: force first row and column to all +1 (does not change |det|)
    signs = mat[0, :].copy()
    mat = signs[:, None] * mat * signs[None, :]

    # ---- Helper: log‑absolute determinant ----
    def logabs_det(m):
        sign, logabs = np.linalg.slogdet(m.astype(float))
        return -float('inf') if sign == 0 else logabs

    # Keep the best matrix found
    best_mat = mat.copy()
    best_log = logabs_det(best_mat)

    # Current working matrix and its inverse (as float)
    cur_mat = mat.copy()
    cur_log = best_log
    cur_inv = np.linalg.inv(cur_mat.astype(float))

    start_time = time.time()
    TIME_BUDGET = 470.0          # safety margin before the 500 s hard limit

    # Indices that are free to flip (first row/col are fixed)
    interior = [(i, j) for i in range(1, size) for j in range(1, size)]

    flips_since_recalc = 0
    RECALC_INTERVAL = 200        # recompute inverse from scratch periodically

    while time.time() - start_time < TIME_BUDGET:
        improved = False
        random.shuffle(interior)

        for i, j in interior:
            a = cur_mat[i, j]                 # current entry (+1 / -1)

            # Sherman‑Morrison factor for flipping a_{ij}
            factor = 1 - 2 * a * cur_inv[j, i]

            # Skip flips that would make the matrix singular or have negligible effect
            if abs(factor) <= 1e-12:
                continue

            new_log = cur_log + np.log(abs(factor))

            if new_log > cur_log + 1e-12:
                # Accept the flip
                Δ = -2 * a                     # change in the (i,j) entry

                # Update the inverse using Sherman‑Morrison
                col_i = cur_inv[:, i].copy()
                row_j = cur_inv[j, :].copy()
                cur_inv = cur_inv - (Δ * np.outer(col_i, row_j)) / factor

                # Apply the sign change
                cur_mat[i, j] = -a
                cur_log = new_log
                flips_since_recalc += 1
                improved = True

                # Record the best matrix seen so far
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = cur_mat.copy()

        if not improved:
            # Stagnation: perturb a few random interior entries and reset the inverse
            for _ in range(5):
                i = random.randint(1, size - 1)
                j = random.randint(1, size - 1)
                cur_mat[i, j] = -cur_mat[i, j]
            cur_inv = np.linalg.inv(cur_mat.astype(float))
            cur_log = logabs_det(cur_mat)
            flips_since_recalc = 0
        else:
            # Periodically refresh the inverse to curb numerical drift
            if flips_since_recalc >= RECALC_INTERVAL:
                cur_inv = np.linalg.inv(cur_mat.astype(float))
                cur_log = logabs_det(cur_mat)
                flips_since_recalc = 0

    return best_mat.astype(int)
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
