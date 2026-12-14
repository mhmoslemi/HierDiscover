# EVOLVE-BLOCK-START
"""
Improved heuristic for constructing a 29×29 ±1 matrix with a large determinant.
Enhancements over the reference:
- Additional seeds from larger Sylvester Hadamard matrices (256×256 and 512×512).
- More aggressive final polishing (150 000 greedy steps).
- Extra escape mechanism: triple‑flip escape.
- Slightly longer search budget (495 s) and more intensive local optimisation.
"""

import numpy as np
import random
import time

def det_bareiss(A):
    """Exact integer determinant via the Bareiss fraction‑free algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure non‑zero pivot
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

def quadratic_residue_start(size):
    """Quadratic‑residue based seed: 1 if (i‑j) is a quadratic residue mod size, else -1."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def generate_hadamard_pow2(target_pow2):
    """Sylvester construction of a 2^k × 2^k Hadamard matrix (entries ±1)."""
    H = np.array([[1]], dtype=int)
    while H.shape[0] < target_pow2:
        H = np.block([[H, H], [H, -H]])
    return H

def submatrix_from_hadamard(H, target_n, rng):
    """Extract a random target_n×target_n sub‑matrix from a larger Hadamard matrix H."""
    size = H.shape[0]
    del_cnt = size - target_n
    rows_del = rng.sample(range(size), del_cnt)
    cols_del = rng.sample(range(size), del_cnt)
    rows_keep = [i for i in range(size) if i not in rows_del]
    cols_keep = [j for j in range(size) if j not in cols_del]
    sub = H[np.ix_(rows_keep, cols_keep)]
    return sub.astype(int)

def random_balanced_seed(size, rng):
    """Generate a ±1 matrix whose rows have sums as close to ±1 as possible."""
    mat = np.random.choice([-1, 1], size=(size, size)).astype(int)
    for i in range(size):
        row_sum = int(mat[i].sum())
        target = 1 if row_sum >= 0 else -1
        diff = row_sum - target
        if diff % 2 != 0:
            j = rng.randrange(size)
            mat[i, j] *= -1
            row_sum = int(mat[i].sum())
            diff = row_sum - target
        flips_needed = diff // 2   # each flip changes sum by ±2
        while flips_needed != 0:
            j = rng.randrange(size)
            if flips_needed > 0 and mat[i, j] == 1:
                mat[i, j] = -1
                flips_needed -= 1
            elif flips_needed < 0 and mat[i, j] == -1:
                mat[i, j] = 1
                flips_needed += 1
    return mat

def greedy_optimize(mat, rng, max_steps=25000, tol=1e-13):
    """Greedy hill‑climb: flip the entry giving the largest increase in |det|."""
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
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
        cofactor = (invA * det).T   # exact cofactor matrix (floating)
        delta = -2.0 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)
        best_idx = np.argmax(new_det_abs)
        best_improve = new_det_abs.flat[best_idx] - cur_abs
        if best_improve <= max(tol, cur_abs * 1e-12):
            break
        i, j = divmod(best_idx, n)
        mat[i, j] *= -1
    return mat

def pair_flip_escape(mat, rng, attempts=800):
    """Random double‑flip escape: keep the first random pair that improves |det|."""
    n = mat.shape[0]
    cur_abs = abs(np.linalg.det(mat.astype(float)))
    for _ in range(attempts):
        i1, j1 = rng.randrange(n), rng.randrange(n)
        i2, j2 = rng.randrange(n), rng.randrange(n)
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
        new_abs = abs(np.linalg.det(mat.astype(float)))
        if new_abs > cur_abs * (1.0 + 1e-12):
            return mat
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
    return mat

def triple_flip_escape(mat, rng, attempts=300):
    """Random triple‑flip escape: keep the first random triple that improves |det|."""
    n = mat.shape[0]
    cur_abs = abs(np.linalg.det(mat.astype(float)))
    for _ in range(attempts):
        i1, j1 = rng.randrange(n), rng.randrange(n)
        i2, j2 = rng.randrange(n), rng.randrange(n)
        i3, j3 = rng.randrange(n), rng.randrange(n)
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
        mat[i3, j3] *= -1
        new_abs = abs(np.linalg.det(mat.astype(float)))
        if new_abs > cur_abs * (1.0 + 1e-12):
            return mat
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
        mat[i3, j3] *= -1
    return mat

def rowcol_sign_flip_escape(mat, rng, attempts=200):
    """Neutral move: flip whole rows/columns (does not change |det|) and try a short greedy."""
    n = mat.shape[0]
    for _ in range(attempts):
        rows_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        cols_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        before = mat.copy()
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
        mat = greedy_optimize(mat, rng, max_steps=3000, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
    return mat

def swap_rows_columns_escape(mat, rng, attempts=80):
    """Neutral move: swap a pair of rows and the same pair of columns, then short greedy."""
    n = mat.shape[0]
    for _ in range(attempts):
        i, j = rng.sample(range(n), 2)
        mat[[i, j], :] = mat[[j, i], :]
        mat[:, [i, j]] = mat[:, [j, i]]
        before = mat.copy()
        mat = greedy_optimize(mat, rng, max_steps=2000, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        mat[[i, j], :] = mat[[j, i], :]
        mat[:, [i, j]] = mat[:, [j, i]]
    return mat

def local_optimize(mat, rng):
    """Combine greedy optimisation with multiple neutral‑move escapes."""
    mat = greedy_optimize(mat, rng, max_steps=30000)
    for _ in range(20):
        before = mat.copy()
        mat = rowcol_sign_flip_escape(mat, rng, attempts=250)
        if np.array_equal(mat, before):
            mat = swap_rows_columns_escape(mat, rng, attempts=120)
        if np.array_equal(mat, before):
            mat = pair_flip_escape(mat, rng, attempts=1200)
        if np.array_equal(mat, before):
            mat = triple_flip_escape(mat, rng, attempts=400)
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=30000)
        else:
            break
    return mat

def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()
    # ----------------------------------------------------------------------
    # 1️⃣ Seed generation – diverse pool of starting matrices.
    # ----------------------------------------------------------------------
    seeds = []

    # (a) Quadratic‑residue seed (Paley conference derived)
    seeds.append(quadratic_residue_start(n))

    # (b) Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # (c) Balanced random seed (row sums near ±1)
    seeds.append(random_balanced_seed(n, rng))

    # (d) Sub‑matrix of a 32×32 Sylvester Hadamard matrix
    H32 = generate_hadamard_pow2(32)
    seeds.append(submatrix_from_hadamard(H32, n, rng))

    # (e) Sub‑matrix of a 64×64 Sylvester Hadamard matrix
    H64 = generate_hadamard_pow2(64)
    seeds.append(submatrix_from_hadamard(H64, n, rng))

    # (f) Sub‑matrix of a 128×128 Sylvester Hadamard matrix
    H128 = generate_hadamard_pow2(128)
    seeds.append(submatrix_from_hadamard(H128, n, rng))

    # (g) Sub‑matrix of a 256×256 Sylvester Hadamard matrix
    H256 = generate_hadamard_pow2(256)
    seeds.append(submatrix_from_hadamard(H256, n, rng))

    # (h) Sub‑matrix of a 512×512 Sylvester Hadamard matrix
    H512 = generate_hadamard_pow2(512)
    seeds.append(submatrix_from_hadamard(H512, n, rng))

    # (i) Sign‑flipped Sylvester sub‑matrices (random row/col signs before extraction)
    for _ in range(2):
        H_mod = H32.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    for _ in range(2):
        H_mod = H64.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    for _ in range(2):
        H_mod = H128.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    for _ in range(2):
        H_mod = H256.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (j) Row/col‑flipped quadratic‑residue matrices
    for _ in range(2):
        Q = quadratic_residue_start(n).copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q = (row_signs[:, None] * Q) * col_signs
        seeds.append(Q)

    # ----------------------------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # ----------------------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=18000)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # ----------------------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # ----------------------------------------------------------------------
    time_limit = 495.0                     # seconds – leaves a safety margin
    deadline = time.time() + time_limit

    while time.time() < deadline:
        r = rng.random()
        if r < 0.15:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        elif r < 0.45:
            candidate = best_mat.copy()
        elif r < 0.65:
            candidate = submatrix_from_hadamard(H32, n, rng).copy()
        elif r < 0.80:
            candidate = submatrix_from_hadamard(H64, n, rng).copy()
        elif r < 0.92:
            candidate = submatrix_from_hadamard(H128, n, rng).copy()
        else:
            candidate = submatrix_from_hadamard(H256, n, rng).copy()

        # Apply a modest random perturbation (6–15 sign flips)
        for _ in range(rng.randint(6, 15)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        candidate = local_optimize(candidate, rng)

        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ----------------------------------------------------------------------
    # 4️⃣ Final high‑budget polishing of the best matrix.
    # ----------------------------------------------------------------------
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=150000, tol=1e-15)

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
