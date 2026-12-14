# EVOLVE-BLOCK-START
"""
Improved stochastic optimizer for a 29×29 ±1 matrix maximizing absolute determinant.
Enhancements over the reference:
- Additional Sylvester seeds up to 256×256 for greater submatrix variety.
- Stronger initial polishing (more greedy steps) and longer escape cycles.
- Extended main search time budget (≈470 s) and reduced polishing buffer.
- Larger random perturbations and higher‑budget final greedy refinement.
- Minor code clean‑ups for readability.
"""

import numpy as np
import random
import time

def det_bareiss(A):
    """Exact integer determinant via Bareiss algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Pivot handling – swap if zero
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
    """Quadratic‑residue seed: +1 if (i−j) is a quadratic residue mod size, else −1."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def generate_hadamard_sylvester(power):
    """Sylvester construction for a 2**power × 2**power Hadamard matrix."""
    H = np.array([[1]], dtype=int)
    for _ in range(power):
        H = np.block([[H, H],
                      [H, -H]])
    return H

def generate_hadamard_32():
    return generate_hadamard_sylvester(5)   # 2^5 = 32

def generate_hadamard_64():
    return generate_hadamard_sylvester(6)   # 2^6 = 64

def generate_hadamard_128():
    return generate_hadamard_sylvester(7)   # 2^7 = 128

def generate_hadamard_256():
    return generate_hadamard_sylvester(8)   # 2^8 = 256

def submatrix_from_hadamard(H, target_n, rng):
    """Randomly extract a target_n×target_n sub‑matrix from a larger Hadamard matrix."""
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
    """Generate a ±1 matrix from sign pattern of a random orthogonal matrix."""
    seed = rng.getrandbits(32)
    rs = np.random.RandomState(seed)
    A = rs.randn(size, size)
    Q, _ = np.linalg.qr(A)
    M = np.sign(Q)
    M[M == 0] = 1
    return M.astype(int)

def greedy_optimize(mat, rng, max_steps=30000, tol=1e-13):
    """Iterative greedy hill‑climb: at each step flip the entry giving the largest |det| increase."""
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        cur_abs = abs(det)
        if cur_abs < 1e-12:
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
        cofactor = (invA * det).T
        delta = -2.0 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        best_idx = np.argmax(new_det_abs)
        best_improve = new_det_abs.flat[best_idx] - cur_abs
        if best_improve <= max(tol, cur_abs * 1e-12):
            break
        i, j = divmod(best_idx, n)
        mat[i, j] *= -1
    return mat

def pair_flip_escape(mat, rng, attempts=300):
    """Escape from local optimum via random double‑flip moves."""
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

def rowcol_sign_flip_escape(mat, rng, attempts=80):
    """Neutral move: flip a random set of rows/columns then greedy‑optimise."""
    n = mat.shape[0]
    for _ in range(attempts):
        rows_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        cols_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        before = mat.copy()
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
        mat = greedy_optimize(mat, rng, max_steps=2000, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        # Revert if no improvement
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
    return mat

def local_optimize(mat, rng):
    """Hybrid of greedy optimisation and escape attempts."""
    mat = greedy_optimize(mat, rng, max_steps=35000, tol=1e-13)
    for _ in range(15):  # increased from 12
        before = mat.copy()
        mat = rowcol_sign_flip_escape(mat, rng, attempts=120)
        if np.array_equal(mat, before):
            mat = pair_flip_escape(mat, rng, attempts=400)
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=35000, tol=1e-13)
        else:
            break
    return mat

def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()

    # -----------------------------------------------------------------
    # 1️⃣ Seed generation – diverse pool of starting matrices.
    # -----------------------------------------------------------------
    seeds = []

    # (a) Quadratic‑residue seed
    seeds.append(quadratic_residue_start(n))

    # (b) Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # (c) Balanced random seed
    seeds.append(random_balanced_seed(n, rng))

    # (d) Orthogonal‑derived seed
    seeds.append(random_orthogonal_seed(n, rng))

    # (e) Sub‑matrix of Sylvester Hadamard matrices of various sizes
    H32 = generate_hadamard_32()
    H64 = generate_hadamard_64()
    H128 = generate_hadamard_128()
    H256 = generate_hadamard_256()
    seeds.append(submatrix_from_hadamard(H32, n, rng))
    seeds.append(submatrix_from_hadamard(H64, n, rng))
    seeds.append(submatrix_from_hadamard(H128, n, rng))
    seeds.append(submatrix_from_hadamard(H256, n, rng))

    # (f) Sign‑flipped Sylvester sub‑matrices
    for base_H, repeats in [(H32, 2), (H64, 2), (H128, 2), (H256, 2)]:
        for _ in range(repeats):
            H_mod = base_H.copy()
            row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
            col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
            H_mod = (row_signs[:, None] * H_mod) * col_signs
            seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (g) Row/col‑flipped quadratic‑residue matrices
    for _ in range(2):
        Q = quadratic_residue_start(n).copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q = (row_signs[:, None] * Q) * col_signs
        seeds.append(Q)

    # -----------------------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # -----------------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=12000, tol=1e-13)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # -----------------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # -----------------------------------------------------------------
    main_time_limit = 470.0          # seconds for main loop
    polishing_buffer = 25.0          # seconds reserved for final polishing
    start_time = time.time()
    deadline = start_time + main_time_limit

    while time.time() < deadline - polishing_buffer:
        if rng.random() < 0.10:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            candidate = best_mat.copy()
            p = rng.random()
            if p < 0.25:
                candidate = submatrix_from_hadamard(H32, n, rng)
            elif p < 0.50:
                candidate = submatrix_from_hadamard(H64, n, rng)
            elif p < 0.75:
                candidate = submatrix_from_hadamard(H128, n, rng)
            else:
                candidate = submatrix_from_hadamard(H256, n, rng)

        # Random perturbation (8–20 flips)
        for _ in range(rng.randint(8, 20)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        candidate = local_optimize(candidate, rng)

        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # -----------------------------------------------------------------
    # 4️⃣ Final high‑budget polishing of the best matrix.
    # -----------------------------------------------------------------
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
