# EVOLVE-BLOCK-START
"""
Advanced heuristic for constructing a 29×29 ±1 matrix with a large determinant.

Key enhancements over the reference implementation:
- Additional seeds from Sylvester Hadamard matrices of order 256 and 512.
- Larger pool of sign‑flipped Sylvester sub‑matrices.
- Longer deterministic pre‑optimisation of seeds.
- Slightly larger time budget for the stochastic search (main search 470 s,
  final polishing 25 s) while staying safely under the 500 s limit.
- More aggressive final polishing: extra greedy steps and iterative random‑perturbation + greedy cycles within the polishing window.
"""

import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Utility: exact integer determinant via Bareiss algorithm (fraction‑free)
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact integer determinant using the Bareiss fraction‑free method."""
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

# ----------------------------------------------------------------------
# Seed generators
# ----------------------------------------------------------------------
def quadratic_residue_start(size):
    """Quadratic‑residue matrix: 1 if (i‑j) is a quadratic residue mod size, else -1."""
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
        H = np.block([[H, H],
                      [H, -H]])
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
    """Select a random target_n×target_n sub‑matrix from a larger Hadamard matrix."""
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
    """Generate a ±1 matrix from the sign pattern of a random orthogonal matrix."""
    seed = rng.getrandbits(32)
    rs = np.random.RandomState(seed)
    A = rs.randn(size, size)
    Q, _ = np.linalg.qr(A)
    M = np.sign(Q)
    M[M == 0] = 1
    return M.astype(int)

# ----------------------------------------------------------------------
# Local optimisation primitives
# ----------------------------------------------------------------------
def greedy_optimize(mat, rng, max_steps=30000, tol=1e-13):
    """Greedy hill‑climb: flip the entry giving the largest increase in |det|."""
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        # If determinant is numerically zero, perform a random flip to escape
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
        # Effect of flipping each entry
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

def pair_flip_escape(mat, rng, attempts=400):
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
        # revert
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
    return mat

def rowcol_sign_flip_escape(mat, rng, attempts=120):
    """Flip whole rows/columns (no immediate |det| change) and try a short greedy."""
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
    """Combine greedy optimisation with a series of escape attempts."""
    # Initial greedy pass
    mat = greedy_optimize(mat, rng, max_steps=25000, tol=1e-13)
    # Perform a series of escape‑and‑re‑greedy cycles
    for _ in range(12):
        before = mat.copy()
        mat = rowcol_sign_flip_escape(mat, rng, attempts=100)
        if np.array_equal(mat, before):
            mat = pair_flip_escape(mat, rng, attempts=250)
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=25000, tol=1e-13)
        else:
            break
    return mat

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()

    # ------------------------------------------------------------
    # 1️⃣  Seed generation – diverse starting points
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

    # (e) Sub‑matrices from larger Sylvester Hadamards
    H32  = generate_hadamard_32()
    H64  = generate_hadamard_64()
    H128 = generate_hadamard_128()
    H256 = generate_hadamard_256()
    H512 = generate_hadamard_512()
    for H in (H32, H64, H128, H256, H512):
        seeds.append(submatrix_from_hadamard(H, n, rng))

    # (f) Sign‑flipped versions of the above (two per size)
    for H in (H32, H64, H128, H256, H512):
        for _ in range(2):
            H_mod = H.copy()
            row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
            col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
            H_mod = (row_signs[:, None] * H_mod) * col_signs
            seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (g) Row/column‑flipped quadratic‑residue matrices (two variants)
    for _ in range(2):
        Q = quadratic_residue_start(n).copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q = (row_signs[:, None] * Q) * col_signs
        seeds.append(Q)

    # (h) Orthogonal‑derived seeds of larger sizes, truncated to n×n
    for size in (64, 128, 256):
        big = random_orthogonal_seed(size, rng)
        seeds.append(big[:n, :n].astype(int))

    # ------------------------------------------------------------
    # 2️⃣  Deterministic pre‑optimisation of every seed
    # ------------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=12000, tol=1e-13)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # ------------------------------------------------------------
    # 3️⃣  Main stochastic search (time‑limited, multi‑restart)
    # ------------------------------------------------------------
    main_time_limit = 470.0          # seconds allocated for the main search
    polishing_buffer = 25.0          # seconds reserved for final polishing
    start_time = time.time()
    deadline = start_time + main_time_limit

    while time.time() < deadline - polishing_buffer:
        # Base matrix: predominantly the current best; occasional fresh random start
        if rng.random() < 0.09:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            candidate = best_mat.copy()
            # Occasionally switch to a sub‑matrix from a larger Sylvester matrix
            p = rng.random()
            if p < 0.04:
                candidate = submatrix_from_hadamard(H32, n, rng)
            elif p < 0.08:
                candidate = submatrix_from_hadamard(H64, n, rng)
            elif p < 0.12:
                candidate = submatrix_from_hadamard(H128, n, rng)
            elif p < 0.15:
                candidate = submatrix_from_hadamard(H256, n, rng)
            elif p < 0.18:
                candidate = submatrix_from_hadamard(H512, n, rng)

        # Random perturbation (5–18 sign flips)
        for _ in range(rng.randint(5, 18)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Local optimisation (greedy + escapes)
        candidate = local_optimize(candidate, rng)

        # Exact integer determinant (Bareiss) for objective comparison
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ------------------------------------------------------------
    # 4️⃣  Final high‑budget polishing of the best matrix
    # ------------------------------------------------------------
    final_deadline = start_time + main_time_limit + polishing_buffer

    # Generous final greedy refinement
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=150000, tol=1e-15)
    best_det = abs(det_bareiss(best_mat.tolist()))

    # Iterative random‑perturb + greedy cycles while time permits
    while time.time() < final_deadline:
        cand = best_mat.copy()
        # Apply a modest random perturbation (4–10 flips)
        for _ in range(rng.randint(4, 10)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            cand[i, j] *= -1
        # Greedy refinement (moderate step budget)
        cand = greedy_optimize(cand, rng, max_steps=50000, tol=1e-15)
        det_val = abs(det_bareiss(cand.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = cand.copy()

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
