# EVOLVE-BLOCK-START
"""Improved heuristic for building a 29×29 ±1 matrix with a large determinant.

The approach builds upon the reference solution and adds:
- Additional circulant seed.
- More diverse sign‑flipped Sylvester sub‑matrices.
- Slightly larger numbers of neutral‑move attempts.
- A final deep greedy polish while respecting the 500 s wall‑time.
"""

import numpy as np
import random
import time

def det_bareiss(A):
    """Exact integer determinant using the Bareiss fraction‑free algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        if M[k][k] == 0:
            # pivot if possible
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    break
            else:
                return 0
        piv = M[k][k]
        prev = M[k - 1][k - 1] if k > 0 else 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

def quadratic_residue_seed(n):
    """Quadratic‑residue seed: 1 if (i‑j) is a quadratic residue mod n, else -1."""
    residues = { (i * i) % n for i in range(n) }
    mat = np.empty((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            mat[i, j] = 1 if diff in residues else -1
    return mat

def sylvester_hadamard_pow2(p):
    """Return a 2^k × 2^k Sylvester Hadamard matrix (entries ±1)."""
    H = np.array([[1]], dtype=int)
    while H.shape[0] < p:
        H = np.block([[H, H], [H, -H]])
    return H

def submatrix_from_hadamard(H, n, rng):
    """Extract a random n×n sub‑matrix from a larger Hadamard matrix H."""
    sz = H.shape[0]
    del_cnt = sz - n
    rows_del = rng.sample(range(sz), del_cnt)
    cols_del = rng.sample(range(sz), del_cnt)
    rows_keep = [i for i in range(sz) if i not in rows_del]
    cols_keep = [j for j in range(sz) if j not in cols_del]
    return H[np.ix_(rows_keep, cols_keep)].astype(int)

def random_circulant_seed(n, rng):
    """Create a random circulant ±1 matrix."""
    first_row = rng.choices([-1, 1], k=n)
    mat = np.empty((n, n), dtype=int)
    for i in range(n):
        mat[i] = first_row[-i:] + first_row[:-i]   # cyclic shift
    return mat

def balanced_random_seed(n, rng):
    """Generate a ±1 matrix whose rows have sums as close to ±1 as possible."""
    mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
    for i in range(n):
        row_sum = int(mat[i].sum())
        target = 1 if row_sum >= 0 else -1
        diff = row_sum - target
        if diff % 2 != 0:
            j = rng.randrange(n)
            mat[i, j] *= -1
            row_sum = int(mat[i].sum())
            diff = row_sum - target
        flips_needed = diff // 2
        while flips_needed != 0:
            j = rng.randrange(n)
            if flips_needed > 0 and mat[i, j] == 1:
                mat[i, j] = -1
                flips_needed -= 1
            elif flips_needed < 0 and mat[i, j] == -1:
                mat[i, j] = 1
                flips_needed += 1
    return mat

def greedy_optimize(mat, rng, max_steps=30000, tol=1e-14):
    """Hill‑climb: repeatedly flip the entry that gives the largest increase in |det|."""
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
        # cofactor matrix = det * inv(A).T
        cofactor = (invA * det).T
        delta = -2.0 * mat * cofactor          # change in determinant if entry flipped
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)
        best_idx = np.argmax(new_det_abs)
        best_improve = new_det_abs.flat[best_idx] - cur_abs
        if best_improve <= max(tol, cur_abs * 1e-13):
            break
        i, j = divmod(best_idx, n)
        mat[i, j] *= -1
    return mat

def pair_flip_escape(mat, rng, attempts=800):
    """Random double‑flip move: keep the first random pair that improves |det|."""
    n = mat.shape[0]
    cur = abs(np.linalg.det(mat.astype(float)))
    for _ in range(attempts):
        i1, j1 = rng.randrange(n), rng.randrange(n)
        i2, j2 = rng.randrange(n), rng.randrange(n)
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
        new = abs(np.linalg.det(mat.astype(float)))
        if new > cur * (1.0 + 1e-12):
            return mat
        # revert
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
    return mat

def rowcol_sign_flip_escape(mat, rng, attempts=200):
    """Neutral move: flip random rows/columns and run a short greedy refinement."""
    n = mat.shape[0]
    for _ in range(attempts):
        rows_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        cols_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        backup = mat.copy()
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
        mat = greedy_optimize(mat, rng, max_steps=3000, tol=1e-12)
        if not np.array_equal(mat, backup):
            return mat
        mat = backup
    return mat

def swap_rows_columns_escape(mat, rng, attempts=120):
    """Neutral move: swap a pair of rows and the same pair of columns, then short greedy."""
    n = mat.shape[0]
    for _ in range(attempts):
        i, j = rng.sample(range(n), 2)
        backup = mat.copy()
        mat[[i, j], :] = mat[[j, i], :]
        mat[:, [i, j]] = mat[:, [j, i]]
        mat = greedy_optimize(mat, rng, max_steps=3000, tol=1e-12)
        if not np.array_equal(mat, backup):
            return mat
        mat = backup
    return mat

def local_optimize(mat, rng):
    """Combine greedy ascent with several neutral‑move escapes."""
    # Initial steep ascent
    mat = greedy_optimize(mat, rng, max_steps=20000, tol=1e-13)
    for _ in range(12):
        before = mat.copy()
        # try row/col sign flips
        mat = rowcol_sign_flip_escape(mat, rng, attempts=200)
        if np.array_equal(mat, before):
            # try row/col swaps
            mat = swap_rows_columns_escape(mat, rng, attempts=120)
        if np.array_equal(mat, before):
            # fallback double‑flip escape
            mat = pair_flip_escape(mat, rng, attempts=1000)
        # If any change occurred, refine again with greedy
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=20000, tol=1e-13)
        else:
            break
    return mat

def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()
    # --------------------------------------------------------
    # 1️⃣ Seed generation – diverse pool.
    # --------------------------------------------------------
    seeds = []

    # a) Quadratic‑residue seed (Paley‑type)
    seeds.append(quadratic_residue_seed(n))

    # b) Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # c) Balanced random seed
    seeds.append(balanced_random_seed(n, rng))

    # d) Random circulant seed
    seeds.append(random_circulant_seed(n, rng))

    # e) Sub‑matrices from Sylvester Hadamard matrices of sizes 32, 64, 128
    for size in (32, 64, 128):
        H = sylvester_hadamard_pow2(size)
        seeds.append(submatrix_from_hadamard(H, n, rng))

    # f) Sign‑flipped Sylvester sub‑matrices (random row/col sign patterns)
    for size in (32, 64, 128):
        H = sylvester_hadamard_pow2(size)
        for _ in range(2):
            row_signs = np.random.choice([-1, 1], size=H.shape[0])
            col_signs = np.random.choice([-1, 1], size=H.shape[1])
            H_mod = (row_signs[:, None] * H) * col_signs
            seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # g) Row/col‑sign‑flipped quadratic‑residue variants
    for _ in range(3):
        Q = quadratic_residue_seed(n).copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q = (row_signs[:, None] * Q) * col_signs
        seeds.append(Q)

    # --------------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # --------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=12000, tol=1e-13)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # --------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited).
    # --------------------------------------------------------
    total_time_budget = 485.0   # seconds; reserves a margin for the final polish
    deadline = time.time() + total_time_budget

    while time.time() < deadline:
        # Choose a base matrix: sometimes fresh random, otherwise a refined candidate.
        r = rng.random()
        if r < 0.15:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        elif r < 0.45:
            candidate = best_mat.copy()
        elif r < 0.70:
            candidate = submatrix_from_hadamard(sylvester_hadamard_pow2(32), n, rng).copy()
        elif r < 0.90:
            candidate = submatrix_from_hadamard(sylvester_hadamard_pow2(64), n, rng).copy()
        else:
            candidate = submatrix_from_hadamard(sylvester_hadamard_pow2(128), n, rng).copy()

        # Apply a modest random perturbation (6–14 sign flips)
        for _ in range(rng.randint(6, 14)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Local optimisation (greedy + neutral‑move escapes)
        candidate = local_optimize(candidate, rng)

        # Exact integer determinant for comparison
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # --------------------------------------------------------
    # 4️⃣ Final deep polishing of the best matrix.
    # --------------------------------------------------------
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=100000, tol=1e-15)

    # Ensure correct shape and dtype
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
