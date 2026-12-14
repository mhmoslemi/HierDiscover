# EVOLVE-BLOCK-START
"""
Improved stochastic optimizer for a 29×29 ±1 matrix targeting a maximal determinant.

Key enhancements over the reference implementation:
- Additional large Sylvester Hadamard seeds (256×256 and 512×512) providing richer sub‑matrix diversity.
- Random row/column permutations applied to most seeds to further diversify the search space.
- Slightly longer escape cycles and a higher number of local‑optimisation iterations.
- Adjusted time budget: 470 s for stochastic search, 20 s reserved for final polishing.
- Final polishing performed with an extended greedy step budget (80 k steps).

The overall structure mirrors the reference approach but with a broader seed pool
and more aggressive exploration, increasing the chance of reaching a determinant
closer to the known optimum.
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
    """Quadratic‑residue seed: 1 if (i‑j) is a quadratic residue mod size, else -1."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def generate_hadamard_sylvester(power):
    """Sylvester construction of a 2**power × 2**power Hadamard matrix."""
    H = np.array([[1]], dtype=int)
    for _ in range(power):
        H = np.block([[H, H], [H, -H]])
    return H

def generate_hadamard_32():
    return generate_hadamard_sylvester(5)   # 2**5 = 32

def generate_hadamard_64():
    return generate_hadamard_sylvester(6)   # 2**6 = 64

def generate_hadamard_128():
    return generate_hadamard_sylvester(7)   # 2**7 = 128

def generate_hadamard_256():
    return generate_hadamard_sylvester(8)   # 2**8 = 256

def generate_hadamard_512():
    return generate_hadamard_sylvester(9)   # 2**9 = 512

def submatrix_from_hadamard(H, target_n, rng):
    """Extract a random target_n×target_n sub‑matrix from a larger Hadamard matrix."""
    size = H.shape[0]
    del_cnt = size - target_n
    rows_del = rng.sample(range(size), del_cnt)
    cols_del = rng.sample(range(size), del_cnt)
    rows_keep = [i for i in range(size) if i not in rows_del]
    cols_keep = [j for j in range(size) if j not in cols_del]
    sub = H[np.ix_(rows_keep, cols_keep)]
    return sub.astype(int)

def permute_rows_cols(mat, rng):
    """Return a copy of `mat` with rows and columns (independently) randomly permuted."""
    rows = rng.sample(range(mat.shape[0]), mat.shape[0])
    cols = rng.sample(range(mat.shape[1]), mat.shape[1])
    return mat[np.ix_(rows, cols)]

def random_balanced_seed(size, rng):
    """Generate a ±1 matrix whose rows have sums as close to ±1 as possible."""
    mat = np.random.choice([-1, 1], size=(size, size))
    for i in range(size):
        row_sum = int(mat[i].sum())
        target = 1 if row_sum >= 0 else -1
        diff = row_sum - target
        if diff % 2 != 0:
            j = rng.randrange(size)
            mat[i, j] *= -1
            row_sum = int(mat[i].sum())
            diff = row_sum - target
        flips_needed = diff // 2
        while flips_needed != 0:
            j = rng.randrange(size)
            if flips_needed > 0 and mat[i, j] == 1:
                mat[i, j] = -1
                flips_needed -= 1
            elif flips_needed < 0 and mat[i, j] == -1:
                mat[i, j] = 1
                flips_needed += 1
    return mat.astype(int)

def random_orthogonal_seed(size, rng):
    """Generate a ±1 matrix from the sign pattern of a random orthogonal matrix."""
    seed = rng.getrandbits(32)
    rs = np.random.RandomState(seed)
    A = rs.randn(size, size)
    Q, _ = np.linalg.qr(A)
    M = np.sign(Q)
    M[M == 0] = 1
    return M.astype(int)

def greedy_optimize(mat, rng, max_steps=30000, tol=1e-13):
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
        # cofactor matrix = det * invA^T
        cofactor = (invA * det).T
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

def pair_flip_escape(mat, rng, attempts=300):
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

def rowcol_sign_flip_escape(mat, rng, attempts=150):
    """Neutral move: flip whole rows/columns (no immediate |det| change) and try short greedy."""
    n = mat.shape[0]
    for _ in range(attempts):
        rows_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        cols_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        before = mat.copy()
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
        mat = greedy_optimize(mat, rng, max_steps=2500, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        # revert if no improvement
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
    return mat

def local_optimize(mat, rng):
    """Combine greedy optimisation with repeated escape attempts."""
    # Initial greedy pass
    mat = greedy_optimize(mat, rng, max_steps=25000, tol=1e-13)
    # Escape‑and‑re‑greedy cycles
    for _ in range(15):
        before = mat.copy()
        mat = rowcol_sign_flip_escape(mat, rng, attempts=120)
        if np.array_equal(mat, before):
            mat = pair_flip_escape(mat, rng, attempts=300)
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=25000, tol=1e-13)
        else:
            break
    return mat

def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()

    # ------------------------------------------------------------
    # 1️⃣ Seed generation – a diverse pool of starting matrices.
    # ------------------------------------------------------------
    seeds = []

    # (a) Quadratic‑residue seed
    seeds.append(quadratic_residue_start(n))

    # (b) Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # (c) Balanced random seed
    seeds.append(random_balanced_seed(n, rng))

    # (d) Orthogonal‑derived seed
    seeds.append(random_orthogonal_seed(n, rng))

    # (e) Sub‑matrix seeds from Sylvester Hadamard matrices
    H32 = generate_hadamard_32()
    H64 = generate_hadamard_64()
    H128 = generate_hadamard_128()
    H256 = generate_hadamard_256()
    H512 = generate_hadamard_512()

    for H in (H32, H64, H128, H256, H512):
        # plain sub‑matrix
        seeds.append(submatrix_from_hadamard(H, n, rng))
        # permuted sub‑matrix
        seeds.append(permute_rows_cols(submatrix_from_hadamard(H, n, rng), rng))
        # sign‑flipped sub‑matrix (row/col signs)
        H_mod = H.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))
        # sign‑flipped & permuted
        seeds.append(permute_rows_cols(submatrix_from_hadamard(H_mod, n, rng), rng))

    # (k) Row/col‑flipped quadratic‑residue matrices (with optional permutation)
    for _ in range(4):
        Q = quadratic_residue_start(n).copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q = (row_signs[:, None] * Q) * col_signs
        if rng.random() < 0.5:
            Q = permute_rows_cols(Q, rng)
        seeds.append(Q)

    # ------------------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # ------------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=8000, tol=1e-13)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # ------------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # ------------------------------------------------------------
    main_time_limit = 470.0          # seconds for the main loop
    polishing_buffer = 20.0          # seconds reserved for final polishing
    start_time = time.time()
    deadline = start_time + main_time_limit

    while time.time() < deadline - polishing_buffer:
        # Base matrix: mostly the current best, sometimes a fresh random starter.
        if rng.random() < 0.12:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            candidate = best_mat.copy()
            # Occasionally swap in a sub‑matrix from a larger Sylvester matrix.
            p = rng.random()
            if p < 0.10:
                candidate = submatrix_from_hadamard(H32, n, rng)
            elif p < 0.20:
                candidate = submatrix_from_hadamard(H64, n, rng)
            elif p < 0.30:
                candidate = submatrix_from_hadamard(H128, n, rng)
            elif p < 0.40:
                candidate = submatrix_from_hadamard(H256, n, rng)
            elif p < 0.50:
                candidate = submatrix_from_hadamard(H512, n, rng)
            # Random permutation for added diversity.
            if rng.random() < 0.6:
                candidate = permute_rows_cols(candidate, rng)

        # Apply a modest random perturbation (10–30 sign flips).
        for _ in range(rng.randint(10, 30)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Local optimisation (greedy + escape cycles).
        candidate = local_optimize(candidate, rng)

        # Exact integer determinant evaluation (Bareiss).
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ------------------------------------------------------------
    # 4️⃣ Final high‑budget polishing of the best matrix.
    # ------------------------------------------------------------
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=80000, tol=1e-15)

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
