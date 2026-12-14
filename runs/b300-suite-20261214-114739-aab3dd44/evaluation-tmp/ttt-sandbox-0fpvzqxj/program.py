# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (default 29) aiming at a large determinant.
    Starts with a quadratic‑residue (Legendre) matrix and then performs an
    inverse‑guided greedy hill‑climb combined with occasional random perturbations.
    The search runs for the allotted time budget (≈470 s) and returns the best matrix
    discovered.
    """
    size = n

    # ----------- Initialise with Legendre (quadratic‑residue) matrix ----------
    residues = {pow(i, 2, size) for i in range(1, size)}
    residues.discard(0)                     # ensure 0 is not treated as a residue
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # Helper to obtain log(|det|) – -inf for singular matrices
    def logabs_det(m):
        sign, logabs = np.linalg.slogdet(m.astype(float))
        return -float('inf') if sign == 0 else logabs

    best_mat = mat.copy()
    best_log = logabs_det(best_mat)

    # ---- Search parameters -------------------------------------------------
    start_time = time.time()
    TIME_BUDGET = 470.0          # seconds – a safety margin under the 500 s limit
    no_improve_counter = 0
    MAX_NO_IMPROVE = 200         # after this many failed passes, re‑seed from best

    while time.time() - start_time < TIME_BUDGET:
        # Compute matrix inverse (float) – used to evaluate single‑flip gains.
        try:
            inv = np.linalg.inv(mat.astype(float))
        except np.linalg.LinAlgError:
            # Singular matrix – shake it up and continue.
            for _ in range(10):
                ii = random.randrange(size)
                jj = random.randrange(size)
                mat[ii, jj] = -mat[ii, jj]
            continue

        # Using the matrix determinant lemma, flipping (i,j) multiplies det by
        # |1 - 2 * a_ij * (inv)_{j,i}|
        inv_T = inv.T
        factors = np.abs(1.0 - 2.0 * mat * inv_T)   # shape (size,size)

        # Identify any improvement (>1) – we require a tiny epsilon to avoid
        # floating‑point noise.
        improvement_mask = factors > (1.0 + 1e-12)

        if np.any(improvement_mask):
            # Pick the flip with the largest multiplicative gain.
            idx = np.unravel_index(np.argmax(factors * improvement_mask), factors.shape)
            i, j = idx

            # Apply the flip.
            mat[i, j] = -mat[i, j]

            # Re‑evaluate determinant (log scale).
            cur_log = logabs_det(mat)
            if cur_log > best_log:
                best_log = cur_log
                best_mat = mat.copy()
                no_improve_counter = 0
            else:
                no_improve_counter += 1
            # Continue searching from the new state.
            continue
        else:
            # No single‑flip improvement possible.
            no_improve_counter += 1

            # If we have been stuck for a while, reset to the best known matrix.
            if no_improve_counter >= MAX_NO_IMPROVE:
                mat = best_mat.copy()
                no_improve_counter = 0

            # Apply a small random perturbation (flip a handful of entries).
            flips = random.randint(5, 15)
            for _ in range(flips):
                ii = random.randrange(size)
                jj = random.randrange(size)
                mat[ii, jj] = -mat[ii, jj]

            # Update best if this perturbation accidentally improves.
            cur_log = logabs_det(mat)
            if cur_log > best_log:
                best_log = cur_log
                best_mat = mat.copy()
                no_improve_counter = 0

    # Return the best matrix discovered (as integer ±1 entries).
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
