# EVOLVE-BLOCK-START
"""Improved heuristic for constructing a 29×29 ±1 matrix with a large determinant.

The algorithm combines:
  * a rich pool of diverse seed matrices,
  * aggressive greedy hill‑climbing using Sherman‑Morrison rank‑1 updates,
  * macro‑perturbations as in the reference solution,
  * occasional crossover between elite matrices,
  * a time‑aware search that uses most of the 500 s budget.

The final matrix is returned as a NumPy ``int`` array containing only 1 and –1.
"""

import numpy as np
import random
import time
import math

# ----------------------------------------------------------------------
# Exact integer determinant via Bareiss algorithm – used only for evaluation.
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
    """Random ±1 matrix with each row having floor/ceil balance."""
    half_plus = (n + 1) // 2          # number of +1 in a balanced row
    half_minus = n - half_plus
    rows = []
    for _ in range(n):
        row = [1] * half_plus + [-1] * half_minus
        rng.shuffle(row)
        rows.append(row)
    return np.array(rows, dtype=int)

# ----------------------------------------------------------------------
# Macro‑level perturbations (row/column swaps and whole‑sign flips)
# ----------------------------------------------------------------------
def macro_perturbation(mat, rng):
    """Apply a modest random structural perturbation to ``mat``."""
    n = mat.shape[0]
    # Row swaps
    for _ in range(rng.randint(0, 2)):
        i, j = rng.sample(range(n), 2)
        mat[[i, j], :] = mat[[j, i], :]
    # Column swaps
    for _ in range(rng.randint(0, 2)):
        i, j = rng.sample(range(n), 2)
        mat[:, [i, j]] = mat[:, [j, i]]
    # Row sign flips
    for _ in range(rng.randint(0, 2)):
        i = rng.randrange(n)
        mat[i, :] *= -1
    # Column sign flips
    for _ in range(rng.randint(0, 2)):
        j = rng.randrange(n)
        mat[:, j] *= -1

# ----------------------------------------------------------------------
# Crossover between two matrices (row‑wise recombination)
# ----------------------------------------------------------------------
def crossover_rows(mat1, mat2, rng):
    """Create a child matrix by inheriting each row from either parent."""
    n = mat1.shape[0]
    mask = rng.choices([0, 1], k=n)   # 0 → take row from mat1, 1 → from mat2
    child = np.empty_like(mat1)
    for i, src in enumerate(mask):
        child[i] = mat1[i] if src == 0 else mat2[i]
    return child

# ----------------------------------------------------------------------
# Fast greedy optimiser using Sherman‑Morrison updates.
# ----------------------------------------------------------------------
def greedy_fast(mat, max_steps=20000, tol=1e-12, recompute_interval=2000):
    """
    Perform a greedy hill‑climb on a ±1 matrix.

    The determinant and inverse are updated in O(n²) per flip via a
    rank‑1 Sherman‑Morrison formula.
    """
    n = mat.shape[0]
    A = mat.astype(float)  # floating‑point copy for linear‑algebra ops
    det = np.linalg.det(A)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(A)

    step = 0
    while step < max_steps:
        # cofactor matrix = det * (invA)^T
        cof = det * invA.T
        # Effect of flipping each entry (i,j)
        delta = -2.0 * mat * cof
        cur_abs = abs(det)
        new_abs = np.abs(det + delta)
        improvement = new_abs - cur_abs
        idx = np.argmax(improvement)
        best_imp = improvement.flat[idx]
        if best_imp <= max(tol, cur_abs * 1e-12):
            break  # no worthwhile improvement found
        i, j = divmod(idx, n)
        x_orig = mat[i, j]               # +1 or –1 before flip

        # Sherman‑Morrison denominator (1 - 2*x*invA[j,i])
        denom = 1.0 - 2.0 * x_orig * invA[j, i]
        if abs(denom) < 1e-14:
            # Numerically unstable – recompute from scratch after the flip
            mat[i, j] = -x_orig
            A = mat.astype(float)
            det = np.linalg.det(A)
            invA = np.linalg.inv(A)
            step += 1
            continue

        # Update determinant (exact up to floating‑point error)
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
    """Return a 29×29 ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()
    # ---------------------------------------------------------
    # 1️⃣ Build a diverse collection of seeds.
    # ---------------------------------------------------------
    seeds = []
    # Quadratic‑residue seed
    seeds.append(quadratic_residue_start(n))
    # Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))
    # Balanced random rows
    seeds.append(balanced_random_seed(n, rng))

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
    for _ in range(3):
        seeds.append(circulant_seed(n))

    # ---------------------------------------------------------
    # 2️⃣ Pre‑optimise each seed modestly.
    # ---------------------------------------------------------
    best_mat = None
    best_det_val = -1
    elite = []                      # list of (matrix, exact_det) tuples, sorted descending

    for seed in seeds:
        mat = seed.copy()
        mat, _, _ = greedy_fast(mat,
                                max_steps=5000,
                                tol=1e-12,
                                recompute_interval=500)
        det_val = abs(det_bareiss(mat.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = mat.copy()
        elite.append((mat.copy(), det_val))

    # Keep only the top few elites
    elite.sort(key=lambda x: x[1], reverse=True)
    elite = elite[:5]
    best_mat = elite[0][0].copy()
    best_det_val = elite[0][1]

    # ---------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited).
    # ---------------------------------------------------------
    total_time_limit = 492.0    # seconds, slightly below the 500 s hard limit
    deadline = time.time() + total_time_limit

    while time.time() < deadline:
        time_left = deadline - time.time()
        if time_left < 5.0:
            break

        # --- Choose a starting point -------------------------------------------------
        r = rng.random()
        if r < 0.12:
            # Fresh random matrix
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        elif r < 0.24 and len(elite) >= 2:
            # Crossover between two elite matrices
            parent_a, parent_b = rng.sample(elite, 2)
            candidate = crossover_rows(parent_a[0], parent_b[0], rng)
        elif r < 0.45:
            # Use the current best matrix, optionally replace by a new sub‑matrix
            candidate = best_mat.copy()
            if rng.random() < 0.22:
                candidate = submatrix_from_hadamard(H32, n, rng)
        else:
            # Directly duplicate the best matrix
            candidate = best_mat.copy()

        # --- Apply macro moves -------------------------------------------------------
        macro_perturbation(candidate, rng)

        # --- Random single‑entry flips ------------------------------------------------
        for _ in range(rng.randint(4, 12)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # --- Greedy optimisation ----------------------------------------------------
        # Size the greedy phase according to remaining time.
        max_steps = int(min(40000, time_left * 8000))
        candidate, _, _ = greedy_fast(candidate,
                                      max_steps=max_steps,
                                      tol=1e-14,
                                      recompute_interval=2000)

        # --- Exact evaluation --------------------------------------------------------
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = candidate.copy()
            elite.append((candidate.copy(), det_val))
            elite.sort(key=lambda x: x[1], reverse=True)
            elite = elite[:5]   # keep only the top 5

    # ---------------------------------------------------------
    # 4️⃣ Final polishing of the best matrix.
    # ---------------------------------------------------------
    remaining_time = deadline - time.time()
    if remaining_time > 10.0:
        steps = int(min(120000, remaining_time * 9000))
        best_mat, _, _ = greedy_fast(best_mat,
                                     max_steps=steps,
                                     tol=1e-15,
                                     recompute_interval=5000)

    # A few deterministic macro‑perturbation‑and‑greedy cycles
    for _ in range(7):
        cand = best_mat.copy()
        macro_perturbation(cand, rng)
        cand, _, _ = greedy_fast(cand,
                                 max_steps=50000,
                                 tol=1e-15,
                                 recompute_interval=3000)
        det_val = abs(det_bareiss(cand.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = cand.copy()

    # Ensure returned array consists of Python ints (±1)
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
