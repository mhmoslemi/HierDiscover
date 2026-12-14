# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (specifically tuned for n=29) with a large determinant.
    The approach:
      1. Build a (n+1)×(n+1) Paley Hadamard matrix (n=29 is a prime ≡1 (mod 4)).
      2. Enumerate all 29×29 principal/minor deletions (delete any row i and column j)
         and keep the sub‑matrix with the largest exact determinant (Bareiss algorithm).
      3. Perform a short hill‑climbing phase: repeatedly flip a random entry and
         keep the flip if it improves the exact determinant.
    """
    # ------------------------------------------------------------------
    # Simple fallback for sizes other than 29 (unlikely to be used)
    # ------------------------------------------------------------------
    if n != 29:
        rng = np.random.default_rng()
        mat = rng.choice([-1, 1], size=(n, n), dtype=int)
        return mat

    p = n  # p is prime = 29

    # ------------------------------------------------------------------
    # 1. Paley construction of a (p+1)×(p+1) Hadamard matrix
    # ------------------------------------------------------------------
    # Build A (p×p) where A[i,i] = -1 and A[i,j] = Legendre(i-j, p) for i≠j.
    A = np.empty((p, p), dtype=int)
    exp = (p - 1) // 2
    for i in range(p):
        for j in range(p):
            if i == j:
                A[i, j] = -1
            else:
                diff = (i - j) % p
                leg = pow(diff, exp, p)          # 1 for residue, p-1 for non‑residue
                A[i, j] = 1 if leg == 1 else -1

    # Assemble the Hadamard matrix H of order p+1.
    H = np.empty((p + 1, p + 1), dtype=int)
    H[0, 0] = 1
    H[0, 1:] = 1
    H[1:, 0] = 1
    H[1:, 1:] = A

    # ------------------------------------------------------------------
    # Helper: exact integer determinant via Bareiss algorithm
    # ------------------------------------------------------------------
    def det_bareiss(mat):
        """Return the exact integer determinant of a square integer matrix."""
        M = [row[:] for row in mat]        # deep copy as list‑of‑lists
        size = len(M)
        sign = 1
        prev = 1
        for k in range(size - 1):
            # Pivot handling (ensure non‑zero diagonal)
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
            for i in range(k + 1, size):
                for j in range(k + 1, size):
                    M[i][j] = (M[i][j] * pivot - M[i][k] * M[k][j]) // prev
                M[i][k] = 0
            prev = pivot
        return sign * M[-1][-1]

    # ------------------------------------------------------------------
    # 2. Exhaustive search over all (row, column) deletions
    # ------------------------------------------------------------------
    size_full = p + 1
    idx = np.arange(size_full)
    best_det_val = -1
    best_minor = None

    for del_row in range(size_full):
        rows_mask = idx != del_row
        for del_col in range(size_full):
            cols_mask = idx != del_col
            sub = H[rows_mask][:, cols_mask]          # 29×29 candidate
            d = det_bareiss(sub.tolist())
            if d is None:
                continue
            abs_d = abs(d)
            if abs_d > best_det_val:
                best_det_val = abs_d
                best_minor = sub.copy()

    # ------------------------------------------------------------------
    # 3. Simple hill‑climbing from the best minor found
    # ------------------------------------------------------------------
    # Parameters for the local search
    mat = best_minor.copy()               # current matrix (int64)
    current_det = best_det_val
    rng = np.random.default_rng(987654321)
    start_time = time.time()
    TIME_LIMIT = 430.0                    # leave a safety margin for I/O

    n = mat.shape[0]                      # == 29
    while time.time() - start_time < TIME_LIMIT:
        i = rng.integers(0, n)
        j = rng.integers(0, n)

        # Flip entry (i, j)
        mat[i, j] = -mat[i, j]

        d = det_bareiss(mat.tolist())
        if d is None:
            # Revert and continue
            mat[i, j] = -mat[i, j]
            continue
        abs_d = abs(d)

        if abs_d > current_det:
            # Accept improvement
            current_det = abs_d
            best_minor = mat.copy()
        else:
            # Reject – revert flip
            mat[i, j] = -mat[i, j]

    # Return the best integer ±1 matrix found
    return best_minor.astype(int)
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
