# EVOLVE-BLOCK-START
"""
Enhanced optimizer for a 29×29 ±1 matrix with maximal determinant.

Key refinements over the reference implementation:
- Longer overall search window (≈ 490 s) while retaining a safety margin.
- Stronger macro‑perturbations (more swaps, sign flips and occasional full permutation).
- Wider random‑flip sprinkling after each macro move.
- Larger pre‑optimisation and final polishing budgets.
- Slightly tighter recompute intervals for better numerical stability.
"""

import numpy as np
import random, time, math

# ----------------------------------------------------------------------
# Exact integer determinant (Bareiss) – used only for final evaluations.
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact integer determinant via the Bareiss fraction‑free algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        if M[k][k] == 0:
            # Pivot if needed
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    break
            else:
                return 0
        piv = M[k][k]
        prev = M[k - 1][k - 1] if k else 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

# ----------------------------------------------------------------------
# Seed generators
# ----------------------------------------------------------------------
def quadratic_residue_start(size):
    """Quadratic‑residue based seed: 1 if (i‑j) is a quadratic residue modulo size."""
    residues = {(i * i) % size for i in range(size)}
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
    half_plus = (n + 1) // 2           # 15 for n=29
    half_minus = n - half_plus         # 14
    rows = []
    for _ in range(n):
        row = [1] * half_plus + [-1] * half_minus
        rng.shuffle(row)
        rows.append(row)
    return np.array(rows, dtype=int)

# ----------------------------------------------------------------------
# Macro‑level perturbations (row/column swaps, sign flips, optional permutation)
# ----------------------------------------------------------------------
def macro_perturbation(mat, rng):
    n = mat.shape[0]
    # Up to three row swaps
    for _ in range(rng.randint(0, 3)):
        i, j = rng.sample(range(n), 2)
        mat[[i, j], :] = mat[[j, i], :]
    # Up to three column swaps
    for _ in range(rng.randint(0, 3)):
        i, j = rng.sample(range(n), 2)
        mat[:, [i, j]] = mat[:, [j, i]]
    # Up to three whole‑row sign flips
    for _ in range(rng.randint(0, 3)):
        i = rng.randrange(n)
        mat[i, :] *= -1
    # Up to three whole‑column sign flips
    for _ in range(rng.randint(0, 3)):
        j = rng.randrange(n)
        mat[:, j] *= -1
    # Occasionally apply a random permutation (does not affect |det|)
    if rng.random() < 0.12:
        perm = rng.sample(range(n), n)
        mat[:] = mat[perm][:, perm]

# ----------------------------------------------------------------------
# Fast greedy optimiser using Sherman‑Morrison updates.
# ----------------------------------------------------------------------
def greedy_fast(mat, max_steps=20000, tol=1e-12, recompute_interval=1000):
    """
    Hill‑climb on a ±1 matrix using rank‑1 updates.
    Returns the updated matrix, its (floating‑point) determinant and the inverse.
    """
    n = mat.shape[0]
    A = mat.astype(float)
    det = np.linalg.det(A)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(A)

    step = 0
    while step < max_steps:
        # Cofactor matrix = det * (invA).T
        cof = det * invA.T
        # Determinant change for flipping each entry
        delta = -2.0 * mat * cof
        cur_abs = abs(det)
        new_abs = np.abs(det + delta)
        improvement = new_abs - cur_abs
        idx = np.argmax(improvement)
        best_imp = improvement.flat[idx]
        if best_imp <= max(tol, cur_abs * 1e-12):
            break
        i, j = divmod(idx, n)
        x = mat[i, j]                     # +1 or -1
        denom = 1.0 - 2.0 * x * invA[j, i]
        if abs(denom) < 1e-14:
            # Re‑compute from scratch to avoid instability
            mat[i, j] = -x
            A = mat.astype(float)
            det = np.linalg.det(A)
            invA = np.linalg.inv(A)
            step += 1
            continue
        # Update determinant and matrix
        det = det * denom
        mat[i, j] = -x
        # Sherman‑Morrison update of the inverse
        factor = (-2.0 * x) / denom
        col_i = invA[:, i][:, np.newaxis]   # n×1
        row_j = invA[j, :][np.newaxis, :]   # 1×n
        invA -= factor * (col_i @ row_j)

        step += 1
        if step % recompute_interval == 0:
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
    # 1️⃣ Assemble a diverse collection of seed matrices.
    # ---------------------------------------------------------
    seeds = []
    seeds.append(quadratic_residue_start(n))
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))
    seeds.append(balanced_random_seed(n, rng))

    H32 = generate_hadamard_32()
    seeds.append(submatrix_from_hadamard(H32, n, rng))
    seeds.append(submatrix_from_hadamard(H32, n, rng))

    # Sign‑flipped variants of the Sylvester matrix
    for _ in range(2):
        H_mod = H32.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # A handful of circulant seeds
    for _ in range(4):
        seeds.append(circulant_seed(n))

    # ---------------------------------------------------------
    # 2️⃣ Quick pre‑optimisation of each seed.
    # ---------------------------------------------------------
    best_mat = None
    best_det_val = -1
    for seed in seeds:
        mat = seed.copy()
        mat, _, _ = greedy_fast(mat,
                                max_steps=5000,
                                tol=1e-14,
                                recompute_interval=800)
        det_val = abs(det_bareiss(mat.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = mat.copy()

    # ---------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited).
    # ---------------------------------------------------------
    time_limit = 490.0                     # seconds – leaves a cushion for I/O
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # --- Choose a starting matrix ---------------------------------
        if rng.random() < 0.15:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            candidate = best_mat.copy()
            if rng.random() < 0.20:
                candidate = submatrix_from_hadamard(H32, n, rng)

        # --- Apply a stronger macro perturbation ----------------------
        macro_perturbation(candidate, rng)

        # --- Sprinkle a moderate batch of random single‑entry flips ---
        for _ in range(rng.randint(8, 20)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # --- Greedy climb ------------------------------------------------
        candidate, _, _ = greedy_fast(candidate,
                                      max_steps=30000,
                                      tol=1e-15,
                                      recompute_interval=1500)

        # --- Exact evaluation -------------------------------------------
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = candidate.copy()

    # ---------------------------------------------------------
    # 4️⃣ Final polishing of the best matrix.
    # ---------------------------------------------------------
    best_mat, _, _ = greedy_fast(best_mat,
                                 max_steps=100000,
                                 tol=1e-16,
                                 recompute_interval=2000)

    # A few extra macro‑perturbation + greedy cycles for fine‑tuning
    for _ in range(12):
        cand = best_mat.copy()
        macro_perturbation(cand, rng)
        for _ in range(rng.randint(4, 10)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            cand[i, j] *= -1
        cand, _, _ = greedy_fast(cand,
                                 max_steps=50000,
                                 tol=1e-16,
                                 recompute_interval=2500)
        det_val = abs(det_bareiss(cand.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = cand.copy()

    # Ensure the returned matrix contains plain Python ints (±1)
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
