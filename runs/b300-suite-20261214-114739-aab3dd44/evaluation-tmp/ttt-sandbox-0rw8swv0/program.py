# EVOLVE-BLOCK-START
"""
Enhanced heuristic for a 29×29 ±1 matrix with a large determinant.
Adds larger Sylvester sub‑matrix seeds, more aggressive escape moves,
and a lightweight simulated‑annealing stage.
"""

import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Determinant utilities
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact integer determinant using the Bareiss fraction‑free algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure a non‑zero pivot
        if M[k][k] == 0:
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

# ----------------------------------------------------------------------
# Seed construction helpers
# ----------------------------------------------------------------------
def quadratic_residue_start(size):
    """Paley‑type seed: 1 if (i‑j) is a quadratic residue mod size, else –1."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def random_balanced_seed(size, rng):
    """Random ±1 matrix whose each row sum is ±1 (as close to balanced as possible)."""
    mat = np.random.choice([-1, 1], size=(size, size)).astype(int)
    for i in range(size):
        row_sum = int(mat[i].sum())
        target = 1 if row_sum >= 0 else -1
        # Ensure parity matches target
        if (row_sum - target) % 2 != 0:
            j = rng.randrange(size)
            mat[i, j] *= -1
            row_sum = int(mat[i].sum())
        diff = row_sum - target
        flips_needed = diff // 2          # each flip changes sum by ±2
        while flips_needed != 0:
            j = rng.randrange(size)
            if flips_needed > 0 and mat[i, j] == 1:
                mat[i, j] = -1
                flips_needed -= 1
            elif flips_needed < 0 and mat[i, j] == -1:
                mat[i, j] = 1
                flips_needed += 1
    return mat

def generate_hadamard_pow2(target):
    """Sylvester construction for a 2^k × 2^k Hadamard matrix."""
    H = np.array([[1]], dtype=int)
    while H.shape[0] < target:
        H = np.block([[H, H], [H, -H]])
    return H

def submatrix_from_hadamard(H, target_n, rng):
    """Extract a random target_n×target_n sub‑matrix from a larger Hadamard matrix."""
    size = H.shape[0]
    del_cnt = size - target_n
    if del_cnt == 0:
        return H.astype(int).copy()
    rows_del = rng.sample(range(size), del_cnt)
    cols_del = rng.sample(range(size), del_cnt)
    rows_keep = [i for i in range(size) if i not in rows_del]
    cols_keep = [j for j in range(size) if j not in cols_del]
    sub = H[np.ix_(rows_keep, cols_keep)]
    return sub.astype(int)

def random_rowcol_sign_flip(mat, rng):
    """Flip signs of a random subset of rows and columns (neutral for |det|)."""
    n = mat.shape[0]
    rows = rng.sample(range(n), rng.randint(1, n // 2))
    cols = rng.sample(range(n), rng.randint(1, n // 2))
    mat[rows, :] *= -1
    mat[:, cols] *= -1
    return mat

def swap_rows_cols(mat, rng):
    """Swap a pair of rows and the same pair of columns (neutral for |det|)."""
    n = mat.shape[0]
    i, j = rng.sample(range(n), 2)
    mat[[i, j], :] = mat[[j, i], :]
    mat[:, [i, j]] = mat[:, [j, i]]
    return mat

# ----------------------------------------------------------------------
# Local search primitives
# ----------------------------------------------------------------------
def greedy_optimize(mat, rng, max_steps=30000, tol=1e-13):
    """Hill‑climb by flipping the entry giving the largest increase in |det|."""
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
        cofactor = (invA * det).T            # exact cofactor matrix (up to floating error)
        delta = -2.0 * mat * cofactor        # determinant change for each possible flip
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)
        best_idx = np.argmax(new_det_abs)
        best_improve = new_det_abs.flat[best_idx] - cur_abs
        if best_improve <= max(tol, cur_abs * 1e-12):
            break
        i, j = divmod(best_idx, n)
        mat[i, j] *= -1
    return mat

def random_pair_flip_escape(mat, rng, attempts=1000):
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

def rowcol_sign_flip_escape(mat, rng, attempts=200):
    """Neutral row/col sign‑flip escape followed by a short greedy phase."""
    n = mat.shape[0]
    for _ in range(attempts):
        before = mat.copy()
        mat = random_rowcol_sign_flip(mat, rng)
        mat = greedy_optimize(mat, rng, max_steps=2500, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        mat = before
    return mat

def swap_rows_cols_escape(mat, rng, attempts=80):
    """Neutral row/col swap escape followed by a short greedy phase."""
    n = mat.shape[0]
    for _ in range(attempts):
        before = mat.copy()
        mat = swap_rows_cols(mat, rng)
        mat = greedy_optimize(mat, rng, max_steps=1500, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        mat = before
    return mat

def simulated_annealing_escape(mat, rng, steps=2000, init_temp=0.8, cool=0.997):
    """Lightweight Metropolis walk using the cofactor approximation."""
    n = mat.shape[0]
    A = mat.astype(float)
    det = np.linalg.det(A)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return mat
    cofactor = (invA * det).T
    temp = init_temp
    for _ in range(steps):
        i, j = rng.randrange(n), rng.randrange(n)
        delta = -2.0 * mat[i, j] * cofactor[i, j]
        new_det = det + delta
        accept = False
        if abs(new_det) > abs(det):
            accept = True
        else:
            prob = np.exp((np.log(abs(new_det) + 1e-30) - np.log(abs(det) + 1e-30)) / max(temp, 1e-12))
            if rng.random() < prob:
                accept = True
        if accept:
            mat[i, j] *= -1
            det = new_det
            # Update cofactor (costly but cheap for the modest step count)
            A = mat.astype(float)
            det = np.linalg.det(A)
            try:
                invA = np.linalg.inv(A)
                cofactor = (invA * det).T
            except np.linalg.LinAlgError:
                # revert the flip if inversion fails
                mat[i, j] *= -1
                det = np.linalg.det(mat.astype(float))
                invA = np.linalg.inv(mat.astype(float))
                cofactor = (invA * det).T
        temp *= cool
        if temp < 1e-6:
            temp = 1e-6
    return mat

def local_optimize(mat, rng):
    """Combine greedy ascent with several neutral‑move escape strategies."""
    # Initial steep ascent
    mat = greedy_optimize(mat, rng, max_steps=20000)
    for _ in range(8):
        before = mat.copy()
        # Try row/col sign‑flip escape
        mat = rowcol_sign_flip_escape(mat, rng, attempts=250)
        if np.array_equal(mat, before):
            # Try row/col swap escape
            mat = swap_rows_cols_escape(mat, rng, attempts=100)
        if np.array_equal(mat, before):
            # Try random double‑flip escape
            mat = random_pair_flip_escape(mat, rng, attempts=1500)
        if np.array_equal(mat, before):
            # Try a short simulated‑annealing walk
            mat = simulated_annealing_escape(mat, rng, steps=1500, init_temp=0.7, cool=0.995)
        # If any move succeeded, climb again
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=20000)
        else:
            break
    return mat

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()

    # --------------------------------------------------------------
    # 1️⃣ Build a diverse pool of seed matrices
    # --------------------------------------------------------------
    seeds = []

    # (a) Quadratic‑residue seed (Paley‑type)
    seeds.append(quadratic_residue_start(n))

    # (b) Completely random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # (c) Balanced random seed (row sums ≈ ±1)
    seeds.append(random_balanced_seed(n, rng))

    # (d) Sub‑matrices from Sylvester Hadamard matrices of various sizes
    for size in (32, 64, 128, 256, 512):
        H = generate_hadamard_pow2(size)
        seeds.append(submatrix_from_hadamard(H, n, rng))
        # Two sign‑flipped variants for extra diversity
        for _ in range(2):
            H_mod = H.copy()
            row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
            col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
            H_mod = (row_signs[:, None] * H_mod) * col_signs
            seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (e) Row/col‑flipped quadratic‑residue variants
    Q = quadratic_residue_start(n)
    for _ in range(4):
        Q_mod = Q.copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q_mod = (row_signs[:, None] * Q_mod) * col_signs
        seeds.append(Q_mod)

    # --------------------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of each seed (short greedy)
    # --------------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=8000)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # --------------------------------------------------------------
    # 3️⃣ Pre‑compute large Sylvester matrices for the main stochastic phase
    # --------------------------------------------------------------
    H64 = generate_hadamard_pow2(64)
    H128 = generate_hadamard_pow2(128)
    H256 = generate_hadamard_pow2(256)

    # --------------------------------------------------------------
    # 4️⃣ Main stochastic search (time‑limited)
    # --------------------------------------------------------------
    time_limit = 485.0                # safety margin before the 500 s hard limit
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # Choose a base matrix
        r = rng.random()
        if r < 0.15:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        elif r < 0.45:
            candidate = best_mat.copy()
        elif r < 0.70:
            candidate = submatrix_from_hadamard(H64, n, rng).copy()
        elif r < 0.90:
            candidate = submatrix_from_hadamard(H128, n, rng).copy()
        else:
            candidate = submatrix_from_hadamard(H256, n, rng).copy()

        # Apply a modest random perturbation (4–10 sign flips)
        for _ in range(rng.randint(4, 10)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Refine via local optimisation
        candidate = local_optimize(candidate, rng)

        # Exact evaluation (integer determinant)
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # --------------------------------------------------------------
    # 5️⃣ Final high‑budget polishing of the best matrix
    # --------------------------------------------------------------
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=100000, tol=1e-15)

    # Ensure correct dtype for the API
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
