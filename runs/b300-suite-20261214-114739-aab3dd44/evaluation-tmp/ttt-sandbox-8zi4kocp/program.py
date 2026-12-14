# EVOLVE-BLOCK-START
import numpy as np
import math
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (29) with a large determinant.
    The algorithm combines a quadratic‑residue starter, many random
    restarts, and a greedy local optimizer that uses the matrix
    determinant lemma and Sherman‑Morrison updates for fast determinant
    updates.
    """

    # ----------------------------------------------------------------------
    # Exact integer determinant (Bareiss) – always gives the true value.
    # ----------------------------------------------------------------------
    def det_bareiss(A):
        """Bareiss algorithm – exact integer determinant for a dense matrix."""
        size = len(A)
        M = [row[:] for row in A]          # deep copy to avoid modification
        sign = 1
        for k in range(size - 1):
            # Pivot if diagonal entry is zero
            if M[k][k] == 0:
                swap = None
                for i in range(k + 1, size):
                    if M[i][k] != 0:
                        swap = i
                        break
                if swap is None:
                    return 0
                M[k], M[swap] = M[swap], M[k]
                sign = -sign
            pivot = M[k][k]
            prev = M[k - 1][k - 1] if k > 0 else 1
            for i in range(k + 1, size):
                for j in range(k + 1, size):
                    M[i][j] = (M[i][j] * pivot - M[i][k] * M[k][j]) // prev
                M[i][k] = 0
        return sign * M[-1][-1]

    # ----------------------------------------------------------------------
    # Quadratic‑residue starter (works well when n is prime, as 29 is).
    # ----------------------------------------------------------------------
    def quadratic_residue_matrix(size):
        """Generate a ±1 matrix based on quadratic residues modulo size."""
        residues = {(i * i) % size for i in range(1, size)}
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            diff = (i - np.arange(size)) % size
            mat[i, :] = np.where(np.isin(diff, list(residues)), 1, -1)
        return mat

    # ----------------------------------------------------------------------
    # Greedy local optimizer using Sherman‑Morrison updates.
    # ----------------------------------------------------------------------
    def greedy_optimize(start_mat):
        """
        Starting from `start_mat` (int matrix), repeatedly flip the entry that
        yields the largest multiplicative increase in |det|, using the
        matrix‑determinant lemma for a cheap determinant update.
        Returns the improved integer matrix and its (float) log|det|.
        """
        M_int = start_mat.copy()
        M = M_int.astype(float)

        try:
            det_f = float(np.linalg.det(M))
        except Exception:
            return None
        if abs(det_f) < 1e-12:
            return None

        inv = np.linalg.inv(M)
        log_det = math.log(abs(det_f))
        n = M_int.shape[0]

        steps_since_recomp = 0
        RECOMP_EVERY = 2000  # recompute inverse occasionally to curb drift

        while True:
            # 1 + dv * inv[j,i]  (dv = -2 * a_ij)
            dv = -2 * M_int                     # shape (n,n)
            factor_mat = 1.0 + dv * inv.T        # element‑wise: factor[i,j] = 1 + dv[i,j]*inv[j,i]

            abs_factor = np.abs(factor_mat)
            mask = abs_factor > (1.0 + 1e-12)    # only improvements

            if not np.any(mask):
                break

            # log‑improvement for each candidate
            log_improve = np.where(mask, np.log(abs_factor), -np.inf)
            i, j = np.unravel_index(np.argmax(log_improve), log_improve.shape)
            factor = factor_mat[i, j]

            if factor == 0.0:                    # would annihilate determinant – abort
                break

            old_val = M_int[i, j]

            # Apply the flip
            M_int[i, j] = -old_val
            M[i, j] = -old_val
            log_det += math.log(abs(factor))

            # Sherman‑Morrison update of the inverse
            dv_val = -2 * old_val                # = dv[i,j] before flip
            inv -= (dv_val / factor) * np.outer(inv[:, i], inv[j, :])

            steps_since_recomp += 1
            if steps_since_recomp >= RECOMP_EVERY:
                # Re‑compute from scratch to avoid numerical drift
                try:
                    det_f = float(np.linalg.det(M))
                except Exception:
                    break
                if abs(det_f) < 1e-12:
                    break
                inv = np.linalg.inv(M)
                log_det = math.log(abs(det_f))
                steps_since_recomp = 0

        return M_int, log_det

    # ----------------------------------------------------------------------
    # Build a collection of starter matrices
    # ----------------------------------------------------------------------
    starters = []

    # Structured quadratic‑residue starter (if nonsingular)
    try:
        qrm = quadratic_residue_matrix(n)
        if det_bareiss(qrm.tolist()) != 0:
            starters.append(qrm)
    except Exception:
        pass

    rng = np.random.default_rng(seed=2023)

    # A handful of random starters (ensure they are nonsingular)
    for _ in range(12):
        rand_mat = rng.integers(0, 2, size=(n, n)) * 2 - 1   # entries ∈{-1,1}
        if det_bareiss(rand_mat.tolist()) != 0:
            starters.append(rand_mat)

    # Fallback guaranteed nonsingular matrix
    if not starters:
        fallback = np.full((n, n), -1, dtype=int)
        np.fill_diagonal(fallback, 1)
        starters.append(fallback)

    # ----------------------------------------------------------------------
    # Main search loop – many restarts until the time budget expires
    # ----------------------------------------------------------------------
    best_log = -float('inf')
    best_matrix = None

    start_time = time.time()
    TIME_LIMIT = 480.0   # seconds, leaving a safety margin for I/O

    idx = 0
    while time.time() - start_time < TIME_LIMIT:
        # Choose a starter (cycling through the prepared list, then random)
        if idx < len(starters):
            mat0 = starters[idx].copy()
        else:
            mat0 = rng.integers(0, 2, size=(n, n)) * 2 - 1
            # Skip singular random starts
            if det_bareiss(mat0.tolist()) == 0:
                idx += 1
                continue

        # Greedy local improvement
        result = greedy_optimize(mat0)
        if result is None:
            idx += 1
            continue
        opt_int, _ = result

        # Exact determinant for ranking
        exact_det = det_bareiss(opt_int.tolist())
        if exact_det == 0:
            idx += 1
            continue
        log_det = math.log(abs(exact_det))

        if log_det > best_log:
            best_log = log_det
            best_matrix = opt_int.copy()

        idx += 1

    # Safety net – should never happen, but ensures a valid return value
    if best_matrix is None:
        best_matrix = starters[0].copy()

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
