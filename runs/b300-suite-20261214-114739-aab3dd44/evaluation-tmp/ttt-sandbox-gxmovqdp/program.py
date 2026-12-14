# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def quadratic_residue_matrix(size):
    """Generate a ±1 matrix based on quadratic residues modulo `size`."""
    residues = {pow(i, 2, size) for i in range(1, size)}
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    # Force the diagonal to +1 – this greatly improves invertibility.
    np.fill_diagonal(mat, 1)
    return mat

def greedy_local_search(H, time_budget):
    """
    Improve a ±1 matrix by repeatedly flipping the entry that yields the
    largest multiplicative increase in |det|.  The improvement test uses the
    exact determinant‑update formula via the matrix inverse.
    Stops when no improving flip exists or the allotted time expires.
    """
    start = time.time()
    n = H.shape[0]
    H = H.copy()
    while True:
        # Time guard
        if time.time() - start > time_budget:
            break
        # Inverse of the current matrix (fails if singular)
        try:
            inv = np.linalg.inv(H.astype(float))
        except np.linalg.LinAlgError:
            break
        # For a flip at (i,j): delta = -2*H[i,j]
        # New determinant factor = 1 + delta * inv[j,i] = 1 - 2*H[i,j]*inv[j,i]
        factor = 1.0 - 2.0 * (H * inv.T)          # shape (n,n)
        abs_factor = np.abs(factor)

        # Locate the best improving flip
        best_idx = np.unravel_index(np.argmax(abs_factor), abs_factor.shape)
        best_val = abs_factor[best_idx]

        # If the best multiplicative factor does not increase magnitude, stop.
        if best_val <= 1.0 + 1e-12:
            break

        i, j = best_idx
        H[i, j] = -H[i, j]                       # perform the flip
        # Loop continues with a freshly‑computed inverse.
    return H

def construct_hadamard_matrix(n=29):
    """
    Return an n×n matrix with entries ±1 that aims for a large absolute determinant.
    For n = 29 a structured start (quadratic‑residue matrix) followed by many
    random restarts and a greedy local‑search driven by exact determinant updates
    is employed.
    """
    if n != 29:
        # A simple fall‑back for unexpected sizes.
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # 1. Structured base matrix
    base = quadratic_residue_matrix(n)

    # 2. Keep track of the best matrix seen so far.
    best_mat = base.copy()
    sign, best_log = np.linalg.slogdet(best_mat.astype(float))
    best_log = best_log if sign != 0 else -np.inf

    start_time = time.time()
    max_time = 460.0                     # safety margin under the 500 s limit

    # 3. Repeated random restarts with greedy improvement.
    while time.time() - start_time < max_time:
        # Choose a starting point: sometimes the structured base, otherwise random.
        if random.random() < 0.3:
            cur = base.copy()
        else:
            cur = np.random.choice([-1, 1], size=(n, n)).astype(int)

        # Let the greedy phase consume the remaining time budget.
        time_left = max_time - (time.time() - start_time)
        cur = greedy_local_search(cur, time_left)

        # Evaluate its determinant.
        sign, logabs = np.linalg.slogdet(cur.astype(float))
        if sign != 0 and logabs > best_log:
            best_log = logabs
            best_mat = cur.copy()

        # (Optional) break early if a truly maximal determinant is found.
        # The exact Ehlich bound for n=29 is 56·28ⁱ⁴ ≈ 1.02×10²².
        # Reaching that bound is extremely unlikely, so we simply keep searching.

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
