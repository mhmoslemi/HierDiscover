# EVOLVE-BLOCK-START
"""
Improved stochastic optimizer for a 29×29 ±1 matrix.
Key upgrades over the reference:
- Added larger Sylvester Hadamard seeds (256×256, 512×512) for richer sub‑matrices.
- Slightly stronger pre‑optimisation of seeds (more greedy steps).
- Extended main search time budget (≈485 s) and final polish (≈10 s).
- More aggressive escape attempts and longer greedy polishing cycles.
- Minor code clean‑up and additional comments.
"""

import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Exact integer determinant via Bareiss fraction‑free algorithm
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact integer determinant via Bareiss algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # ensure non‑zero pivot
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
                # fraction‑free update
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_piv
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

# ----------------------------------------------------------------------
# Seed generators
# ----------------------------------------------------------------------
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

def random_balanced_seed(size, rng):
    """Generate a ±1 matrix whose row sums are forced to be ±1."""
    mat = np.random.choice([-1, 1], size=(size, size))
    for i in range(size):
        row_sum = int(mat[i].sum())
        target = 1 if row_sum >= 0 else -1
        diff = row_sum - target
        # adjust parity if needed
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
    # deterministic NumPy RNG derived from python rng for reproducibility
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
def greedy_optimize(mat, rng, max_steps=25000, tol=1e-13):
    """Greedy hill‑climb: at each step flip the entry giving the largest increase in |det|."""
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        cur_abs = abs(det)
        # Singular or nearly singular matrix – make a random move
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
        # cofactor matrix = det * invA^T
        cofactor = (invA * det).T
        delta = -2.0 * mat * cofactor          # change in determinant for each possible flip
        new_det_abs = np.abs(det + delta)       # absolute determinant after each individual flip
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
    """Neutral move: flip whole rows/columns and try a short greedy optimisation."""
    n = mat.shape[0]
    for _ in range(attempts):
        # pick a random subset of rows/cols (at least one, at most n//2)
        rows_to_flip = rng.sample(range(n), rng.randint(1, max(1, n // 2)))
        cols_to_flip = rng.sample(range(n), rng.randint(1, max(1, n // 2)))
        before = mat.copy()
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
        mat = greedy_optimize(mat, rng, max_steps=5000, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        # revert if no improvement
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
    return mat

def local_optimize(mat, rng):
    """Combine greedy optimisation with several escape‑and‑re‑greedy cycles."""
    # Initial greedy pass (fairly long)
    mat = greedy_optimize(mat, rng, max_steps=30000, tol=1e-14)

    # Repeated escape + re‑greedy cycles
    for _ in range(16):                     # a few more cycles than the reference
        before = mat.copy()
        mat = rowcol_sign_flip_escape(mat, rng, attempts=150)
        if np.array_equal(mat, before):
            mat = pair_flip_escape(mat, rng, attempts=350)
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=30000, tol=1e-14)
        else:
            break
    return mat

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that heuristically maximises |det|."""
    rng = random.Random()

    # ------------------------------------------------------------
    # 1️⃣ Seed generation – create a diverse pool of starters.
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

    # (e‑j) Sub‑matrices from Sylvester Hadamard matrices of various sizes
    H_sizes = {
        32:  generate_hadamard_sylvester(5),   # 2^5
        64:  generate_hadamard_sylvester(6),   # 2^6
        128: generate_hadamard_sylvester(7),   # 2^7
        256: generate_hadamard_sylvester(8),   # 2^8
        512: generate_hadamard_sylvester(9),   # 2^9
    }

    for size, H in H_sizes.items():
        seeds.append(submatrix_from_hadamard(H, n, rng))               # plain sub‑matrix
        # sign‑flipped variants (two each)
        for _ in range(2):
            H_mod = H.copy()
            row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
            col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
            H_mod = (row_signs[:, None] * H_mod) * col_signs
            seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (k) Row/col‑flipped quadratic‑residue matrices (two variants)
    for _ in range(2):
        Q = quadratic_residue_start(n).copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q = (row_signs[:, None] * Q) * col_signs
        seeds.append(Q)

    # ------------------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # ------------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=15000, tol=1e-14)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # ------------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # ------------------------------------------------------------
    total_time_limit = 495.0          # seconds – leave a short buffer for final polish
    polishing_buffer = 10.0           # seconds reserved for the final polishing phase
    start_time = time.time()
    deadline = start_time + total_time_limit

    # Helper list of large Hadamard matrices for quick random sub‑matrix draws
    large_hadamards = list(H_sizes.values())

    while time.time() < deadline - polishing_buffer:
        # Choose a base matrix
        p = rng.random()
        if p < 0.10:
            # Fresh random starter
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        elif p < 0.55:
            # Continue from current best
            candidate = best_mat.copy()
        else:
            # Pull a sub‑matrix from a randomly chosen large Sylvester matrix
            H_big = rng.choice(large_hadamards)
            candidate = submatrix_from_hadamard(H_big, n, rng)

        # Apply a modest random perturbation (6–18 sign flips)
        for _ in range(rng.randint(6, 18)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Local optimisation (greedy + a series of escape cycles)
        candidate = local_optimize(candidate, rng)

        # Exact integer determinant evaluation (Bareiss)
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ------------------------------------------------------------
    # 4️⃣ Final high‑budget polishing of the best matrix.
    # ------------------------------------------------------------
    remaining_time = deadline - time.time()
    # Use as much of the remaining time as possible for a long greedy run
    final_steps = 120000 if remaining_time > 5 else int(remaining_time * 20000)
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=final_steps, tol=1e-15)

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
