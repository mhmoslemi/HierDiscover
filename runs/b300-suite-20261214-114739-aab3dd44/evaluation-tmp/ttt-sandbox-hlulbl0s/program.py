# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Heuristic search for an n×n ±1 matrix with a large absolute determinant.
    Uses many random restarts combined with a greedy hill‑climbing that evaluates
    the exact determinant change of a single entry via a Sherman‑Morrison update.
    """
    TIME_LIMIT = 480.0                     # seconds – stay safely below the 500 s cap
    start_time = time.time()

    best_mat = None
    best_logdet = -1e300

    # -------------------------------------------------------------------------
    # Helper functions
    # -------------------------------------------------------------------------
    def init_matrix():
        """Create a start matrix – either a quadratic‑residue circulant or fully random."""
        if random.random() < 0.4:
            # Structured start: circulant matrix based on quadratic residues modulo n
            residues = set((i * i) % n for i in range(1, n))
            mat = np.empty((n, n), dtype=int)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    mat[i, j] = 1 if diff in residues else -1
        else:
            # Purely random ±1 matrix
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
        return mat

    def inv_update(inv, i, j, old_val):
        """
        Sherman‑Morrison rank‑1 update of the inverse after flipping entry (i,j)
        from old_val to -old_val. The matrix change is Δ = -2*old_val * e_i e_jᵀ.
        """
        u = np.zeros(n)
        u[i] = -2.0 * old_val
        v = np.zeros(n)
        v[j] = 1.0
        w = inv @ u                         # (n,) column vector
        denom = 1.0 + v @ w                 # scalar = 1 - 2*old_val*inv[j,i]
        if abs(denom) < 1e-12:               # practically never chosen as a move
            return None
        # v @ inv yields the j‑th row of the current inverse
        inv_new = inv - np.outer(w, v @ inv) / denom
        return inv_new

    def hill_climb(mat):
        """Greedy improvement of a given start matrix by flipping single entries."""
        A = mat.astype(float)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            return None, -1e300
        det = np.linalg.det(A)
        if det == 0.0:
            return None, -1e300
        logdet = math.log(abs(det))

        while True:
            # Factor for flipping each entry: |1 - 2*a_ij*inv[j,i]|
            inv_T = inv.T
            factor_mat = np.abs(1.0 - 2.0 * mat * inv_T)

            # Look for any entry that would increase |det|
            mask = factor_mat > (1.0 + 1e-12)
            if not np.any(mask):
                break

            # Choose the entry giving the largest increase
            idx = np.unravel_index(np.argmax(factor_mat * mask), factor_mat.shape)
            i, j = idx
            factor = factor_mat[i, j]

            # Update log‑determinant
            logdet += math.log(factor)

            # Apply the flip
            old_val = mat[i, j]
            mat[i, j] = -old_val

            # Update the inverse efficiently
            inv_new = inv_update(inv, i, j, old_val)
            if inv_new is None:
                inv = np.linalg.inv(mat.astype(float))
            else:
                inv = inv_new

        return mat, logdet

    # -------------------------------------------------------------------------
    # Main multi‑restart optimisation loop
    # -------------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_LIMIT:
            break

        start_mat = init_matrix()
        final_mat, final_logdet = hill_climb(start_mat)
        if final_mat is None:
            continue

        if final_logdet > best_logdet:
            best_logdet = final_logdet
            best_mat = final_mat.copy()

    # -------------------------------------------------------------------------
    # Fallback: deterministic construction if everything else failed
    # -------------------------------------------------------------------------
    if best_mat is None:
        # Build a Sylvester‑type Hadamard of order 32 and truncate to n×n
        H = np.array([[1]], dtype=int)
        while H.shape[0] < 32:
            H = np.block([[H, H], [H, -H]])
        best_mat = H[:n, :n]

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
