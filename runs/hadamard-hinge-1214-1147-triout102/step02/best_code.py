# EVOLVE-BLOCK-START
"""
Optimized search for a ±1 matrix of order 29 with a large absolute determinant.

The approach mixes several seeds (quadratic‑residue, random, and a 29×29
sub‑matrix extracted from a 32×32 Sylvester Hadamard matrix) and then
applies a greedy hill‑climbing procedure that flips the sign of the entry
producing the maximal increase in |det|.  The whole process is wrapped in a
time‑limited multi‑restart loop with occasional random perturbations,
allowing the search to explore many basins of attraction.
"""

import numpy as np
import random
import time


def det_bareiss(A):
    """Exact integer determinant via the Bareiss algorithm."""
    # Work on a deep copy of the integer matrix (list‑of‑lists)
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
                # Bareiss division is exact
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_piv
        # Zero out the column below the pivot (helps keep numbers small)
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]


def quadratic_residue_start(size):
    """Construct a structured start matrix using quadratic residues modulo size."""
    residues = set((i * i) % size for i in range(size))
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat


def generate_hadamard_32():
    """Sylvester construction of a 32×32 Hadamard matrix (entries ±1)."""
    H = np.array([[1]], dtype=int)
    while H.shape[0] < 32:
        H = np.block([[H, H], [H, -H]])
    return H


def greedy_optimize(mat, rng, max_steps=3000):
    """Greedy local search: flip the entry giving the biggest increase in |det|.

    The determinant after flipping a sign is
        det' = det - 2 * a_ij * C_ij,
    where C_ij is the (i,j) cofactor.  Cofactors are obtained from
    (inv(A) * det).T.
    """
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        # Singular (or near‑singular) matrix – perform a random flip and continue
        if abs(det) < 1e-12:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue
        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue

        # Cofactor matrix C = (adj A)ᵀ = (invA * det)ᵀ
        cofactor = (invA * det).T

        # Effect of flipping entry (i,j): new_det = det - 2 * a_ij * C_ij
        delta = -2 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)

        # No single flip improves the magnitude – stop
        if np.all(new_det_abs <= cur_abs * (1.0 + 1e-12)):
            break

        # Apply the flip that yields the largest absolute determinant
        idx = np.argmax(new_det_abs)
        i, j = divmod(idx, n)
        mat[i, j] *= -1
    return mat


def submatrix_from_hadamard(H, target_n, rng):
    """Extract a random target_n×target_n sub‑matrix from a larger Hadamard matrix H."""
    size = H.shape[0]
    del_cnt = size - target_n  # number of rows/cols to delete
    rows_del = rng.sample(range(size), del_cnt)
    cols_del = rng.sample(range(size), del_cnt)
    rows_keep = [i for i in range(size) if i not in rows_del]
    cols_keep = [j for j in range(size) if j not in cols_del]
    sub = H[np.ix_(rows_keep, cols_keep)]
    return sub.astype(int)


def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()

    # ------------------------------------------------------------------
    # 1️⃣ Build a few diverse seeds and keep the best one as a starting point.
    # ------------------------------------------------------------------
    seeds = []

    # Structured quadratic‑residue seed
    seeds.append(quadratic_residue_start(n))

    # Completely random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # One seed taken from a 29×29 sub‑matrix of a Sylvester 32×32 Hadamard matrix
    H32 = generate_hadamard_32()
    seeds.append(submatrix_from_hadamard(H32, n, rng))

    best_mat = None
    best_det = -1

    for mat in seeds:
        det_val = abs(det_bareiss(mat.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = mat.copy()

    # ------------------------------------------------------------------
    # 2️⃣ Time‑limited multi‑restart search with greedy refinement.
    # ------------------------------------------------------------------
    time_limit = 480.0  # seconds (leaves a safety margin for the wrapper)
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # Occasionally start from a fresh random matrix
        if rng.random() < 0.08:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            # Begin from the best matrix discovered so far
            candidate = best_mat.copy()
            # With modest probability replace it by a new sub‑matrix of H32
            if rng.random() < 0.12:
                candidate = submatrix_from_hadamard(H32, n, rng)

        # Apply a small random perturbation (1–4 sign flips)
        for _ in range(rng.randint(1, 4)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Greedy hill‑climbing
        candidate = greedy_optimize(candidate, rng, max_steps=3000)

        # Exact determinant evaluation
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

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
