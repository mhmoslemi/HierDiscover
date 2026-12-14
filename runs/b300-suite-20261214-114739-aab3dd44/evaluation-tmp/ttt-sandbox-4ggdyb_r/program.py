# EVOLVE-BLOCK-START
"""
Enhanced heuristic for constructing a 29×29 ±1 matrix with a large determinant.
Adds extra diversified seeds (orthogonal sign seed, circulant seed, larger Sylvester sub‑matrices)
and extends the stochastic search with a longer time budget and additional final perturbations.
"""

import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Utility: exact integer determinant via Bareiss fraction‑free algorithm
# ----------------------------------------------------------------------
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

# ----------------------------------------------------------------------
# Seed generators
# ----------------------------------------------------------------------
def quadratic_residue_start(size):
    """Quadratic‑residue based seed: 1 if (i‑j) is a quadratic residue mod size, else -1."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def random_balanced_seed(size, rng):
    """Generate a ±1 matrix whose rows have sums as close to ±1 as possible."""
    mat = np.random.choice([-1, 1], size=(size, size))
    for i in range(size):
        row_sum = int(mat[i].sum())
        target = 1 if row_sum >= 0 else -1
        diff = row_sum - target
        if diff % 2 != 0:
            # Flip a random entry to fix parity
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
    return mat.astype(int)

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

def orthogonal_sign_seed(size, rng):
    """Generate a sign matrix from the sign pattern of a random orthogonal matrix."""
    # Seed NumPy's RNG in a deterministic way using the Python RNG
    np_rng = np.random.RandomState(rng.getrandbits(32))
    A = np_rng.randn(size, size)
    Q, _ = np.linalg.qr(A)
    mat = np.where(Q >= 0, 1, -1).astype(int)
    return mat

def circulant_seed(size, rng):
    """Generate a circulant ±1 matrix from a random base row."""
    base = np.array(rng.choices([-1, 1], k=size), dtype=int)
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        mat[i] = np.roll(base, i)
    return mat

# ----------------------------------------------------------------------
# Local optimisation primitives
# ----------------------------------------------------------------------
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
        cofactor = (invA * det).T          # exact cofactor matrix (floating)
        delta = -2.0 * mat * cofactor       # effect of flipping each entry
        new_det_abs = np.abs(det + delta)   # candidate absolute determinants
        cur_abs = abs(det)
        best_idx = np.argmax(new_det_abs)
        best_improve = new_det_abs.flat[best_idx] - cur_abs
        if best_improve <= max(tol, cur_abs * 1e-12):
            break
        i, j = divmod(best_idx, n)
        mat[i, j] *= -1
    return mat

def pair_flip_escape(mat, rng, attempts=500):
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

def rowcol_sign_flip_escape(mat, rng, attempts=150):
    """Neutral move: flip whole rows/columns (does not change |det|) and try a short greedy."""
    n = mat.shape[0]
    for _ in range(attempts):
        rows_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        cols_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        before = mat.copy()
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
        # Short greedy after neutral move
        mat = greedy_optimize(mat, rng, max_steps=2000, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        # Revert if nothing changed
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
    return mat

def swap_rows_columns_escape(mat, rng, attempts=80):
    """Neutral move: swap a pair of rows and the same pair of columns, then short greedy."""
    n = mat.shape[0]
    for _ in range(attempts):
        i, j = rng.sample(range(n), 2)
        # Apply swap
        mat[[i, j], :] = mat[[j, i], :]
        mat[:, [i, j]] = mat[:, [j, i]]
        before = mat.copy()
        # Short greedy to see if this neutral move opens a path
        mat = greedy_optimize(mat, rng, max_steps=1500, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        # Revert if no improvement
        mat[[i, j], :] = mat[[j, i], :]
        mat[:, [i, j]] = mat[:, [j, i]]
    return mat

def local_optimize(mat, rng):
    """Combine greedy optimisation with multiple neutral‑move escapes."""
    # Initial steep ascent
    mat = greedy_optimize(mat, rng, max_steps=25000)
    for _ in range(15):
        before = mat.copy()
        # Try neutral row/col sign flips
        mat = rowcol_sign_flip_escape(mat, rng, attempts=150)
        if np.array_equal(mat, before):
            # If that fails, try row/col swaps
            mat = swap_rows_columns_escape(mat, rng, attempts=80)
        if np.array_equal(mat, before):
            # Fall back to random pair‑flip escape
            mat = pair_flip_escape(mat, rng, attempts=800)
        # If any change occurred, refine again with greedy
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=25000)
        else:
            break
    return mat

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()
    # ------------------------------------------------------------------
    # 1️⃣ Seed generation – diverse pool of starting matrices.
    # ------------------------------------------------------------------
    seeds = []

    # Quadratic‑residue seed (Paley‑type)
    seeds.append(quadratic_residue_start(n))

    # Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # Balanced random seed (row sums near ±1)
    seeds.append(random_balanced_seed(n, rng))

    # Circulant seeds (two variants)
    seeds.append(circulant_seed(n, rng))
    seeds.append(circulant_seed(n, rng))

    # Orthogonal sign seeds (three variants)
    for _ in range(3):
        seeds.append(orthogonal_sign_seed(n, rng))

    # Sylvester sub‑matrices (orders 32, 64, 128, 256)
    H32 = generate_hadamard_pow2(32)
    H64 = generate_hadamard_pow2(64)
    H128 = generate_hadamard_pow2(128)
    H256 = generate_hadamard_pow2(256)

    seeds.append(submatrix_from_hadamard(H32, n, rng))
    seeds.append(submatrix_from_hadamard(H64, n, rng))
    seeds.append(submatrix_from_hadamard(H128, n, rng))
    seeds.append(submatrix_from_hadamard(H256, n, rng))

    # Sign‑flipped Sylvester sub‑matrices (random row/col signs before extraction)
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

    # Row/col‑flipped quadratic‑residue matrices
    for _ in range(2):
        Q = quadratic_residue_start(n).copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q = (row_signs[:, None] * Q) * col_signs
        seeds.append(Q)

    # ------------------------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # ------------------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=15000)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # ------------------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # ------------------------------------------------------------------
    time_limit = 480.0                     # seconds – safety margin
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # Choose a base matrix with a biased distribution
        r = rng.random()
        if r < 0.15:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        elif r < 0.35:
            candidate = best_mat.copy()
        elif r < 0.55:
            candidate = submatrix_from_hadamard(H32, n, rng).copy()
        elif r < 0.75:
            candidate = submatrix_from_hadamard(H64, n, rng).copy()
        elif r < 0.90:
            candidate = submatrix_from_hadamard(H128, n, rng).copy()
        else:
            candidate = submatrix_from_hadamard(H256, n, rng).copy()

        # Apply a modest random perturbation (6–14 sign flips)
        for _ in range(rng.randint(6, 14)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Local optimisation (greedy + sophisticated escapes)
        candidate = local_optimize(candidate, rng)

        # Exact integer determinant evaluation (Bareiss)
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ------------------------------------------------------------------
    # 4️⃣ Final high‑budget polishing of the best matrix.
    # ------------------------------------------------------------------
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=200000, tol=1e-15)

    # Additional lightweight perturb‑greedy cycles (few seconds) to chase any final gain
    extra_deadline = time.time() + 5.0
    while time.time() < extra_deadline:
        trial = best_mat.copy()
        # Tiny random tweak
        for _ in range(rng.randint(2, 5)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            trial[i, j] *= -1
        trial = greedy_optimize(trial, rng, max_steps=50000, tol=1e-15)
        trial_det = abs(det_bareiss(trial.tolist()))
        if trial_det > best_det:
            best_det = trial_det
            best_mat = trial.copy()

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
