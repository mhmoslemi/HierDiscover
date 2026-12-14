# EVOLVE-BLOCK-START
"""
Optimised construction of a 29×29 ±1 matrix with maximal determinant.

Enhancements over the reference implementation:
  * Additional diversified seeds (Legendre, orthogonalised random, larger circulants)
  * Stronger macro‑perturbations
  * Longer stochastic search with larger random flip bursts
  * Deeper final polishing (more cycles, higher step limits)
  * Very low‑tolerance final steepest‑ascent phase

The function `construct_hadamard_matrix` returns an integer NumPy array
of shape (29, 29) containing only 1 and –1.
"""

import numpy as np
import random
import time
import math

# ----------------------------------------------------------------------
# Exact integer determinant (Bareiss) – used for final evaluation.
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact integer determinant via Bareiss algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Pivoting if needed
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
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

# ----------------------------------------------------------------------
# Seed generators
# ----------------------------------------------------------------------
def quadratic_residue_start(size):
    """Quadratic‑residue based seed: 1 if (i‑j) is a quadratic residue modulo size."""
    residues = { (i * i) % size for i in range(size) }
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
        H = np.block([[H, H],
                      [H, -H]])
    return H

def submatrix_from_hadamard(H, target_n, rng):
    """Randomly delete rows/columns from a larger Hadamard matrix."""
    size = H.shape[0]
    del_cnt = size - target_n
    rows_del = rng.sample(range(size), del_cnt)
    cols_del = rng.sample(range(size), del_cnt)
    rows_keep = [i for i in range(size) if i not in rows_del]
    cols_keep = [j for j in range(size) if j not in cols_del]
    sub = H[np.ix_(rows_keep, cols_keep)]
    return sub.astype(int)

def circulant_seed(n):
    """Generate a circulant ±1 matrix from a random seed row."""
    seq = np.random.choice([-1, 1], size=n)
    circ = np.empty((n, n), dtype=int)
    for i in range(n):
        circ[i] = np.roll(seq, i)
    return circ

def balanced_random_seed(n, rng):
    """Random ±1 matrix with each row almost perfectly balanced."""
    half_plus = (n + 1) // 2          # 15 for n=29
    half_minus = n - half_plus        # 14
    rows = []
    for _ in range(n):
        row = [1] * half_plus + [-1] * half_minus
        rng.shuffle(row)
        rows.append(row)
    return np.array(rows, dtype=int)

def legendre_symbol(a, p):
    """Legendre symbol (a|p) for odd prime p."""
    if a % p == 0:
        return 0
    # Euler's criterion
    return 1 if pow(a, (p - 1) // 2, p) == 1 else -1

def legendre_seed(p):
    """Matrix using Legendre symbols (diagonal forced to +1)."""
    mat = np.empty((p, p), dtype=int)
    for i in range(p):
        for j in range(p):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % p
                mat[i, j] = legendre_symbol(diff, p)
    return mat

def orthogonal_seed(n, rng):
    """
    Start from a balanced random matrix and iteratively reduce the
    largest absolute inner product among distinct rows.
    """
    mat = balanced_random_seed(n, rng)
    # Perform a modest number of improvement sweeps
    for _ in range(3 * n):
        max_abs_dot = -1
        max_pair = (0, 1)
        for i in range(n):
            for j in range(i + 1, n):
                dot = int(mat[i] @ mat[j])
                if abs(dot) > max_abs_dot:
                    max_abs_dot = abs(dot)
                    max_pair = (i, j)
        i, j = max_pair
        # Try to improve the chosen pair by flipping a random entry in row i
        col = rng.randrange(n)
        original = mat[i, col]
        mat[i, col] = -original
        new_dot = int(mat[i] @ mat[j])
        # Keep the change only if it strictly reduces the absolute dot product
        if abs(new_dot) >= max_abs_dot:
            mat[i, col] = original
    return mat

# ----------------------------------------------------------------------
# Macro‑level perturbations (row/column swaps and whole sign flips)
# ----------------------------------------------------------------------
def macro_perturbation(mat, rng):
    n = mat.shape[0]
    # Row swaps
    for _ in range(rng.randint(0, 3)):
        i, j = rng.sample(range(n), 2)
        mat[[i, j], :] = mat[[j, i], :]
    # Column swaps
    for _ in range(rng.randint(0, 3)):
        i, j = rng.sample(range(n), 2)
        mat[:, [i, j]] = mat[:, [j, i]]
    # Row sign flips
    for _ in range(rng.randint(0, 3)):
        i = rng.randrange(n)
        mat[i, :] *= -1
    # Column sign flips
    for _ in range(rng.randint(0, 3)):
        j = rng.randrange(n)
        mat[:, j] *= -1

# ----------------------------------------------------------------------
# Fast greedy optimiser using Sherman‑Morrison updates.
# ----------------------------------------------------------------------
def greedy_fast(mat, max_steps=20000, tol=1e-12, recompute_interval=2000):
    """
    Perform a greedy hill‑climb on a ±1 matrix.
    After each flip the inverse and determinant are updated in O(n²)
    via a rank‑1 Sherman‑Morrison formula.
    """
    n = mat.shape[0]
    # initialise floating representation
    A = mat.astype(float)
    det = np.linalg.det(A)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(A)

    step = 0
    while step < max_steps:
        # cofactor matrix = det * (invA)^T
        cof = det * invA.T
        # potential new determinant after flipping each entry
        delta = -2.0 * mat * cof
        cur_abs = abs(det)
        new_abs = np.abs(det + delta)
        improvement = new_abs - cur_abs
        # choose best improvement
        idx = np.argmax(improvement)
        best_imp = improvement.flat[idx]
        if best_imp <= max(tol, cur_abs * 1e-12):
            break  # no worthwhile improvement
        i, j = divmod(idx, n)
        x_orig = mat[i, j]                 # value before flip (+1 or –1)
        # Sherman‑Morrison denominator (1 - 2*x*invA[j,i])
        denom = 1.0 - 2.0 * x_orig * invA[j, i]
        if abs(denom) < 1e-14:
            # Numerically unstable – recompute from scratch
            mat[i, j] = -x_orig            # still apply the flip
            A = mat.astype(float)
            det = np.linalg.det(A)
            invA = np.linalg.inv(A)
            step += 1
            continue
        # Update determinant (exact up to FP error)
        det = det * denom
        # Apply the flip
        mat[i, j] = -x_orig
        # Update inverse via Sherman‑Morrison
        factor = (-2.0 * x_orig) / denom
        col_i = invA[:, i][:, np.newaxis]   # n×1
        row_j = invA[j, :][np.newaxis, :]   # 1×n
        invA -= factor * (col_i @ row_j)

        step += 1
        if step % recompute_interval == 0:
            # Refresh to combat numerical drift
            A = mat.astype(float)
            det = np.linalg.det(A)
            invA = np.linalg.inv(A)

    return mat, det, invA

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()
    # ---------------------------------------------------------
    # 1️⃣ Build a diverse collection of seeds.
    # ---------------------------------------------------------
    seeds = []
    seeds.append(quadratic_residue_start(n))
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))
    seeds.append(balanced_random_seed(n, rng))
    seeds.append(legendre_seed(n))
    seeds.append(orthogonal_seed(n, rng))
    # Sub‑matrices of a Sylvester 32×32 Hadamard matrix
    H32 = generate_hadamard_32()
    seeds.append(submatrix_from_hadamard(H32, n, rng))
    seeds.append(submatrix_from_hadamard(H32, n, rng))
    # Sign‑flipped variations of the Sylvester matrix
    for _ in range(2):
        H_mod = H32.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))
    # A few circulant seeds
    for _ in range(5):
        seeds.append(circulant_seed(n))

    # ---------------------------------------------------------
    # 2️⃣ Pre‑optimise each seed with a modest greedy climb.
    # ---------------------------------------------------------
    best_mat = None
    best_det_val = -1
    for seed in seeds:
        mat = seed.copy()
        mat, _, _ = greedy_fast(mat,
                                max_steps=4000,
                                tol=1e-12,
                                recompute_interval=500)
        det_val = abs(det_bareiss(mat.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = mat.copy()

    # ---------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited).
    # ---------------------------------------------------------
    time_limit = 480.0  # seconds, leaving some margin for finalisation
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # Choose a starting point
        if rng.random() < 0.15:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            candidate = best_mat.copy()
            if rng.random() < 0.30:
                candidate = submatrix_from_hadamard(H32, n, rng)

        # Apply macro moves
        macro_perturbation(candidate, rng)

        # Sprinkle a handful of random single‑entry flips (larger burst)
        for _ in range(rng.randint(10, 20)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Extensive greedy optimisation
        candidate, _, _ = greedy_fast(candidate,
                                      max_steps=30000,
                                      tol=1e-14,
                                      recompute_interval=2000)

        # Evaluate exact determinant
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = candidate.copy()

    # ---------------------------------------------------------
    # 4️⃣ Final polishing of the best matrix.
    # ---------------------------------------------------------
    # Deep greedy pass
    best_mat, _, _ = greedy_fast(best_mat,
                                 max_steps=120000,
                                 tol=1e-15,
                                 recompute_interval=3000)

    # Repeated macro‑perturbation‑and‑greedy cycles (more cycles)
    for _ in range(14):
        cand = best_mat.copy()
        macro_perturbation(cand, rng)
        # Additional random flips before greedy
        for _ in range(rng.randint(8, 18)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            cand[i, j] *= -1
        cand, _, _ = greedy_fast(cand,
                                 max_steps=60000,
                                 tol=1e-15,
                                 recompute_interval=3000)
        det_val = abs(det_bareiss(cand.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = cand.copy()

    # Final exhaustive steepest‑ascent phase with ultra‑tight tolerance
    best_mat, _, _ = greedy_fast(best_mat,
                                 max_steps=200000,
                                 tol=1e-18,
                                 recompute_interval=2000)

    # Ensure the returned matrix consists of Python ints (±1)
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
