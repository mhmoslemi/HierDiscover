# EVOLVE-BLOCK-START
import numpy as np
import random
import math
import time

def construct_hadamard_matrix(n=29):
    """
    Heuristic search for an n×n ±1 matrix with a large absolute determinant.
    The search proceeds as follows:

    1. Initialise a matrix using a quadratic‑residue construction (or a random
       matrix) and normalise it so that the first row and first column are all
       +1.  Normalisation is achieved by sign‑flipping whole rows or columns,
       which does not change the absolute determinant.

    2. Perform a greedy local search.  For every interior entry (i>0, j>0) the
       effect of flipping its sign on the determinant can be computed
       analytically:

           factor = 1 - 2 * a_ij * (A^{-1})_{j,i}

       where `A^{-1}` is the current inverse.  Flipping the entry multiplies the
       determinant by `factor`; the absolute determinant grows if |factor|>1.

       The best improving flip is applied, and the matrix inverse is updated
       via the Sherman‑Morrison formula, which is O(n²).  The process repeats
       until no single flip yields an improvement.

    3. When a local optimum is reached, the algorithm restarts from a fresh
       initial matrix.  Restarts continue until the overall time budget is
       exhausted, keeping the best matrix seen across all runs.

    4. A final normalisation guarantees the first row and column are +1.

    This method exploits fast determinant‑change evaluation and thus can
    explore many candidates within the allowed time.
    """
    TIME_LIMIT = 470.0                     # seconds – leave margin before 500 s cap
    start_time = time.time()

    # ----------------------------------------------------------------------
    # Helper: force first row and column to all +1 by sign‑flipping rows/cols
    # ----------------------------------------------------------------------
    def normalize(mat):
        for i in range(1, n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        for j in range(1, n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        if mat[0, 0] == -1:
            mat[:, :] = -mat[:, :]
        return mat

    # ----------------------------------------------------------------------
    # Quadratic‑residue construction (Paley‑type) for prime order n
    # ----------------------------------------------------------------------
    def quadratic_residue_matrix(p):
        residues = set((i * i) % p for i in range(1, p))
        Q = np.empty((p, p), dtype=int)
        for i in range(p):
            for j in range(p):
                diff = (i - j) % p
                Q[i, j] = 1 if diff in residues else -1
        return Q

    # ----------------------------------------------------------------------
    # Evaluate matrix: determinant (absolute), its log, and the inverse.
    # ----------------------------------------------------------------------
    def evaluate(mat):
        M = mat.astype(float)
        det_val = abs(np.linalg.det(M))
        if det_val < 1e-12:
            return (0.0, -1e300, None)
        inv = np.linalg.inv(M)
        return (det_val, math.log(det_val), inv)

    # ----------------------------------------------------------------------
    # Variables tracking the best matrix seen so far
    # ----------------------------------------------------------------------
    best_mat = None
    best_log = -1e300                     # log‑determinant of the best matrix

    # ----------------------------------------------------------------------
    # Main loop: keep restarting until time expires
    # ----------------------------------------------------------------------
    while time.time() - start_time < TIME_LIMIT:
        # ---- Initialise a start matrix ------------------------------------
        if random.random() < 0.7:
            mat = quadratic_residue_matrix(n)
        else:
            mat = np.random.choice([-1, 1], size=(n, n))
        mat = normalize(mat)

        cur_det, cur_log, inv_mat = evaluate(mat)
        if cur_det == 0.0 or inv_mat is None:
            # Singular start – skip this restart
            continue

        flips_since_inv = 0   # recompute inverse periodically to curb numeric drift

        # ---- Greedy local search -----------------------------------------
        while True:
            if time.time() - start_time >= TIME_LIMIT:
                break

            # Compute factor for every interior entry (vectorised)
            # factor = 1 - 2 * a_ij * (A^{-1})_{j,i}
            factor_mat = 1.0 - 2.0 * mat * inv_mat.T
            interior_factors = factor_mat[1:, 1:]               # rows 1..n-1, cols 1..n-1
            abs_factors = np.abs(interior_factors)

            # Locate the best improving flip
            max_idx_flat = np.argmax(abs_factors)
            max_abs_factor = abs_factors.flat[max_idx_flat]

            # No improvement possible -> local optimum reached
            if max_abs_factor <= 1.0000001:
                break

            # Decode 2‑D indices (relative to the interior sub‑matrix)
            i_rel, j_rel = divmod(max_idx_flat, n - 1)
            i = i_rel + 1      # actual matrix row index
            j = j_rel + 1      # actual matrix column index

            old_val = mat[i, j]
            delta = -2 * old_val                     # change added to the entry
            factor = factor_mat[i, j]                # = 1 + delta * inv[j,i]

            # Apply the flip
            mat[i, j] = -old_val

            # Update log‑determinant (use absolute factor)
            cur_log += math.log(abs(factor))
            # (cur_det can be recovered from cur_log when needed)

            # Sherman‑Morrison update of the inverse:
            # A'^{-1} = A^{-1} - (delta * (A^{-1} e_i) (e_j^T A^{-1})) / (1 + delta * (A^{-1})_{j,i})
            col_i = inv_mat[:, i]          # column i of current inverse
            row_j = inv_mat[j, :]          # row j of current inverse
            denom = factor                 # denominator = 1 + delta * inv[j,i] = factor
            inv_mat = inv_mat - (delta * np.outer(col_i, row_j)) / denom

            flips_since_inv += 1
            if flips_since_inv >= 200:
                # Re‑compute inverse to avoid drift
                inv_mat = np.linalg.inv(mat.astype(float))
                flips_since_inv = 0

            # Record as global best if improved
            if cur_log > best_log:
                best_log = cur_log
                best_mat = mat.copy()

        # End of local search for this restart – loop to next restart
        # (no explicit stagnation handling – restarts are cheap for n=29)

    # ----------------------------------------------------------------------
    # Fallback in the unlikely event that no matrix was accepted
    # ----------------------------------------------------------------------
    if best_mat is None:
        best_mat = normalize(np.random.choice([-1, 1], size=(n, n)))

    # Final normalisation (first row/column = +1) for output consistency
    best_mat = normalize(best_mat)

    return best_mat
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
