# EVOLVE-BLOCK-START
import numpy as np
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming for a large absolute determinant.
    The algorithm combines a structured quadratic‑residue start with a greedy
    local‑search optimiser and a time‑bounded series of random restarts.
    """
    start_time = time.time()
    TIME_LIMIT = 480.0               # seconds – keep a safety margin (< 500 s)

    best_mat = None
    best_log = -math.inf

    # ------------------------------------------------------------------
    # Helper: quadratic‑residue matrix (good deterministic seed for n=29)
    # ------------------------------------------------------------------
    def quadratic_residue_matrix(size):
        residues = {pow(i, 2, size) for i in range(1, size)}
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    # ------------------------------------------------------------------
    # Helper: greedy optimiser using the exact update factor
    #     |det'| = |det| * |1 - 2 * a_ij * (A^{-1})_{j,i}|
    # ------------------------------------------------------------------
    def greedy_optimize(mat):
        """
        Repeatedly flip the single entry that yields the largest increase in
        |det| (as given by the exact factor).  Returns the improved matrix and
        the log‑absolute determinant of that matrix.
        """
        A = mat.astype(float)
        sign, logabs = np.linalg.slogdet(A)
        if sign == 0:
            # Singular start – nothing to improve
            return mat, -math.inf

        eps = 1e-12               # require a genuine improvement
        max_flips = 200           # safety cap to avoid pathological loops
        flips = 0

        while flips < max_flips:
            try:
                invA = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                break

            # Compute the improvement factor for every entry
            factor = np.abs(1.0 - 2.0 * mat * invA.T)   # invA.T[i,j] = (A^{-1})_{j,i}
            max_factor = factor.max()

            if max_factor <= 1.0 + eps:
                break   # no improving flip remains

            i, j = np.unravel_index(np.argmax(factor), factor.shape)

            # Apply the flip (both in integer and float versions)
            mat[i, j] = -mat[i, j]
            A[i, j] = -A[i, j]

            # Update log‑determinant exactly
            logabs += math.log(max_factor)

            flips += 1

        return mat, logabs

    # ------------------------------------------------------------------
    # 1. Structured start (quadratic‑residue matrix) for n == 29
    # ------------------------------------------------------------------
    if n == 29:
        init = quadratic_residue_matrix(n)
        opt_mat, opt_log = greedy_optimize(init.copy())
        if opt_log > best_log:
            best_log = opt_log
            best_mat = opt_mat.copy()

    # ------------------------------------------------------------------
    # 2. Time‑bounded random‑restart greedy search
    # ------------------------------------------------------------------
    while time.time() - start_time < TIME_LIMIT:
        # Random ±1 matrix
        candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)

        # Greedy improvement from this random start
        cand_opt, cand_log = greedy_optimize(candidate)

        if cand_log > best_log:
            best_log = cand_log
            best_mat = cand_opt.copy()

    # ------------------------------------------------------------------
    # 3. Fallback (should never trigger)
    # ------------------------------------------------------------------
    if best_mat is None:
        best_mat = np.random.choice([-1, 1], size=(n, n)).astype(int)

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
