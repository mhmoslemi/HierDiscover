# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def det_bareiss_int(A):
    """Exact integer determinant of a square matrix A (list‑of‑lists or similar)."""
    # Deep copy rows as plain Python ints
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure a non‑zero pivot; swap rows if necessary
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
        # Zero out the column below the pivot – keeps intermediate numbers small
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

def det_abs_int(matrix):
    """Absolute value of the determinant using the Bareiss algorithm."""
    return abs(det_bareiss_int(matrix.tolist()))

def quadratic_residue_start(n):
    """Structured start matrix based on quadratic residues modulo n."""
    residues = { (i * i) % n for i in range(n) }
    mat = np.empty((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            mat[i, j] = 1 if diff in residues else -1
    return mat

def greedy_optimize(matrix, rng, max_steps=500, deadline=None):
    """
    Greedy hill‑climbing that uses a cheap floating‑point cofactor estimate
    to pick a handful of promising sign flips, then verifies them with the
    exact integer determinant. Stops when no improvement is possible or the
    supplied deadline is reached.
    """
    n = matrix.shape[0]
    for step in range(max_steps):
        if deadline is not None and time.time() >= deadline:
            break

        A = matrix.astype(float)
        det_f = np.linalg.det(A)

        # Near‑singular or numerically unstable – make a random perturbation
        if abs(det_f) < 1e-12:
            i = rng.randrange(n)
            j = rng.randrange(n)
            matrix[i, j] *= -1
            continue

        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            i = rng.randrange(n)
            j = rng.randrange(n)
            matrix[i, j] *= -1
            continue

        # Cofactor matrix C where C_ij = cofactor(i, j) = (det * inv)^T_{ij}
        cofactor = (det_f * invA).T

        # Determinant change if entry (i,j) is flipped:
        # new_det = det_f - 2 * a_ij * C_ij
        delta = -2.0 * matrix * cofactor
        new_abs = np.abs(det_f + delta)
        cur_abs = abs(det_f)

        # No single flip improves the magnitude → local optimum
        if np.all(new_abs <= cur_abs * (1.0 + 1e-12)):
            break

        # Select a small set of the most promising candidates
        improvement = new_abs - cur_abs
        k_best = min(6, n * n)
        candidate_idxs = np.argpartition(improvement.ravel(), -k_best)[-k_best:]

        # Examine the candidates exactly
        best_candidate_det = cur_abs
        best_i = best_j = None
        for idx in candidate_idxs:
            i, j = divmod(idx, n)
            matrix[i, j] *= -1
            det_exact = det_abs_int(matrix)
            if det_exact > best_candidate_det:
                best_candidate_det = det_exact
                best_i, best_j = i, j
            matrix[i, j] *= -1  # revert

        # Apply the best improving flip, if any
        if best_i is not None:
            matrix[best_i, best_j] *= -1
        else:
            break
    return matrix

def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n {±1} matrix with a large absolute
    determinant. It combines:
      1. A structured quadratic‑residue start.
      2. A greedy hill‑climb guided by floating‑point cofactors.
      3. A time‑limited multi‑restart search with random perturbations.
    """
    rng = random.Random()  # deterministic per run
    # ---- 1️⃣ Structured start -------------------------------------------------
    best_mat = quadratic_residue_start(n)
    best_det = det_abs_int(best_mat)

    # ---- 2️⃣ Quick greedy refinement of the start -----------------------------
    # Give the warm‑up a short time budget so we keep overall runtime safe.
    best_mat = greedy_optimize(best_mat, rng, max_steps=1500,
                               deadline=time.time() + 30)
    best_det = det_abs_int(best_mat)

    # ---- 3️⃣ Main time‑limited stochastic search -------------------------------
    start_time = time.time()
    time_limit = 460  # seconds, leaves buffer for the wrapper
    deadline = start_time + time_limit

    while time.time() < deadline:
        # Seed matrix: either a fresh random matrix or a perturbed copy of the best so far
        if rng.random() < 0.25:
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            mat = best_mat.copy()
            # Apply 1–4 random sign flips to escape local optima
            for _ in range(rng.randint(1, 4)):
                i = rng.randrange(n)
                j = rng.randrange(n)
                mat[i, j] *= -1

        # Greedy hill‑climb from the seed (bounded by the global deadline)
        mat = greedy_optimize(mat, rng, max_steps=2000, deadline=deadline)

        cur_det = det_abs_int(mat)
        if cur_det > best_det:
            best_det = cur_det
            best_mat = mat.copy()

    # ---- 4️⃣ Normalise first row to all +1 (does not affect |det|) -----------
    first_row = best_mat[0]
    for j in range(n):
        if first_row[j] == -1:
            best_mat[:, j] *= -1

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
