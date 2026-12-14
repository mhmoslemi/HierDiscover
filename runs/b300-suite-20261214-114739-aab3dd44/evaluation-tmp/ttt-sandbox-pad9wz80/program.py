# EVOLVE-BLOCK-START
"""Optimized ±1 matrix constructor for n=29.

Implements a fast greedy local search using Sherman‑Morrison updates of the
inverse matrix to evaluate the effect of a sign flip in O(n²) time. The
search consists of many random restarts, occasional perturbations, and a
fallback to a quadratic‑residue structured start. The best matrix found
is returned; its determinant is verified exactly with the Bareiss algorithm.
"""

import numpy as np
import random
import time

def det_bareiss(A):
    """Exact integer determinant via the Bareiss algorithm."""
    # Work on a deep copy of the integer matrix (list of lists)
    M = [list(row) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure a non‑zero pivot
        if M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    break
            else:
                return 0
        piv = M[k][k]
        prev_piv = M[k - 1][k - 1] if k > 0 else 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_piv
        # Zero out column below pivot – keeps intermediate numbers small
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

def quadratic_residue_start(size):
    """Quadratic‑residue construction (Paley‑type) for odd size."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def greedy_local_search(A, max_iter=8000, recompute_every=300):
    """Greedy hill‑climbing using Sherman‑Morrison updates.

    At each step the entry that yields the largest multiplicative increase
    of |det| (i.e. maximises |1‑2·a_ij·inv[j,i]|) is flipped.
    The loop stops when no flip can increase the determinant by more than
    a tiny tolerance.
    """
    n = A.shape[0]
    A = A.astype(int, copy=False)   # ensure integer type
    inv = np.linalg.inv(A.astype(float))
    sign, logdet = np.linalg.slogdet(A.astype(float))
    if sign == 0:
        logdet = -np.inf
    eps = 1e-12
    for step in range(max_iter):
        # d_ij = 1 - 2 * a_ij * inv[j,i]
        denom = 1.0 - 2.0 * A * inv.T
        factor = np.abs(denom)                # multiplicative effect on |det|
        idx = np.argmax(factor)
        i, j = divmod(idx, n)
        best_factor = factor[i, j]
        if best_factor <= 1.0 + eps:
            break
        a_old = A[i, j]
        # Apply the flip
        A[i, j] = -a_old
        d = denom[i, j]                       # scalar denominator for the update
        # Sherman‑Morrison rank‑1 update: inv' = inv - ((-2 a_old) * col_i * row_j) / d
        col_i = inv[:, i][:, np.newaxis]      # shape (n,1)
        row_j = inv[j, :][np.newaxis, :]      # shape (1,n)
        inv = inv - ((-2.0 * a_old) * col_i @ row_j) / d
        # Update log‑determinant (|det'| = |det| * |d|)
        logdet += np.log(abs(d))
        # Periodic recomputation to curb numerical drift
        if (step + 1) % recompute_every == 0:
            inv = np.linalg.inv(A.astype(float))
    return A, inv, logdet

def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix with a high absolute determinant."""
    rng = random.Random()
    start_time = time.time()
    # Reserve ~470 s for the search, leaving a safety margin for the wrapper.
    time_limit = 470.0
    deadline = start_time + time_limit

    best_mat = None
    best_det = -1
    best_logdet = -np.inf

    # ---- Structured start (quadratic residues) ----
    mat0 = quadratic_residue_start(n)
    # Make it invertible – if singular, apply a few random flips.
    try:
        inv0 = np.linalg.inv(mat0.astype(float))
        sign0, logdet0 = np.linalg.slogdet(mat0.astype(float))
        if sign0 == 0:
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        for _ in range(10):
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat0[i, j] *= -1
            try:
                inv0 = np.linalg.inv(mat0.astype(float))
                sign0, logdet0 = np.linalg.slogdet(mat0.astype(float))
                if sign0 != 0:
                    break
            except np.linalg.LinAlgError:
                continue

    # Greedy refinement of the structured start
    mat0, inv0, logdet0 = greedy_local_search(mat0, max_iter=8000, recompute_every=300)
    det0 = abs(det_bareiss(mat0.tolist()))
    best_mat = mat0.copy()
    best_det = det0
    best_logdet = logdet0

    # ---- Multi‑restart stochastic search ----
    while time.time() < deadline:
        # Choose a starting point:
        #   15 % structured, 15 % reuse current best, otherwise random.
        r = rng.random()
        if r < 0.15:
            mat = quadratic_residue_start(n)
        elif r < 0.30 and best_mat is not None:
            mat = best_mat.copy()
        else:
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)

        # Ensure the starting matrix is invertible.
        try:
            inv = np.linalg.inv(mat.astype(float))
            sign, logdet = np.linalg.slogdet(mat.astype(float))
            if sign == 0:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            # Apply a few random flips and retry
            for _ in range(5):
                i = rng.randrange(n)
                j = rng.randrange(n)
                mat[i, j] *= -1
                try:
                    inv = np.linalg.inv(mat.astype(float))
                    sign, logdet = np.linalg.slogdet(mat.astype(float))
                    if sign != 0:
                        break
                except np.linalg.LinAlgError:
                    continue
            else:
                continue   # could not obtain a nonsingular start; skip this iteration

        # Small random perturbation before hill‑climbing (1‑5 flips)
        for _ in range(rng.randint(1, 5)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1

        # Greedy local improvement
        mat, inv, logdet = greedy_local_search(mat, max_iter=8000, recompute_every=300)

        # Exact determinant (Bareiss) for this candidate
        det_val = abs(det_bareiss(mat.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = mat.copy()
            best_logdet = logdet
            # Progress output is optional – commented out to avoid I/O overhead.
            # print(f"New best |det| = {best_det} (t = {time.time() - start_time:.1f}s)")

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
