# EVOLVE-BLOCK-START
"""
Heuristic search for a large‑determinant ±1 matrix of size n=29.

Enhancements over the reference implementation:
- Additional neutral escape: simulated‑annealing that can accept occasional
  worsening flips to leave local plateaus.
- Extra diverse seeds: row/column sign‑flipped circulant Legendre matrices.
- Higher greedy optimisation budgets and tighter tolerances.
- Adaptive temperature schedule for annealing.
"""

import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Exact integer determinant via Bareiss (fraction‑free Gaussian elimination)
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
        flips_needed = diff // 2
        while flips_needed != 0:
            j = rng.randrange(size)
            if flips_needed > 0 and mat[i, j] == 1:
                mat[i, j] = -1
                flips_needed -= 1
            elif flips_needed < 0 and mat[i, j] == -1:
                mat[i, j] = 1
                flips_needed += 1
    return mat

def circulant_legendre_seed(p):
    """Circulant matrix generated from the Legendre (quadratic‑residue) sequence."""
    residues = { (i * i) % p for i in range(1, p) }
    base = np.empty(p, dtype=int)
    for i in range(p):
        if i == 0:
            base[i] = 1
        else:
            base[i] = 1 if i in residues else -1
    circ = np.empty((p, p), dtype=int)
    for i in range(p):
        circ[i] = np.roll(base, -i)
    return circ

def apply_random_row_col_signs(mat, rng):
    """Return a copy of `mat` with independent random ±1 signs applied to each row and column."""
    rows = np.array([1 if rng.random() < 0.5 else -1 for _ in range(mat.shape[0])], dtype=int)
    cols = np.array([1 if rng.random() < 0.5 else -1 for _ in range(mat.shape[1])], dtype=int)
    return (rows[:, None] * mat) * cols

# ----------------------------------------------------------------------
# Greedy optimiser (hill climbing with exact cofactor updates)
# ----------------------------------------------------------------------
def greedy_optimize(mat, rng, max_steps=50000, tol=1e-13):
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
        # cofactor matrix = det * (invA)^T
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

# ----------------------------------------------------------------------
# Escape moves
# ----------------------------------------------------------------------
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
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
    return mat

def rowcol_sign_flip_escape(mat, rng, attempts=100):
    """Neutral move: flip whole rows/columns (no immediate |det| change) and try short greedy."""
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
        # revert if no improvement
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
    return mat

def similarity_swap_escape(mat, rng, attempts=50):
    """Neutral similarity transform: swap a randomly chosen pair of rows & the same columns."""
    n = mat.shape[0]
    for _ in range(attempts):
        i1, i2 = rng.sample(range(n), 2)
        new_mat = mat.copy()
        new_mat[[i1, i2], :] = new_mat[[i2, i1], :]
        new_mat[:, [i1, i2]] = new_mat[:, [i2, i1]]
        candidate = greedy_optimize(new_mat, rng, max_steps=3000, tol=1e-12)
        if not np.array_equal(candidate, new_mat):
            return candidate
    return mat

# ----------------------------------------------------------------------
# Simulated annealing escape
# ----------------------------------------------------------------------
def simulated_annealing_optimize(mat, rng, max_iters=2500):
    """Annealing that accepts occasional worsening flips to escape local optima."""
    n = mat.shape[0]
    for step in range(max_iters):
        A = mat.astype(float)
        det = np.linalg.det(A)
        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            # singular – make a random flip and continue
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue
        cofactor = (invA * det).T
        delta = -2.0 * mat * cofactor
        cur_abs = abs(det)
        new_abs = np.abs(det + delta)
        improve = new_abs - cur_abs
        best_improve = np.max(improve)
        best_idx = np.argmax(improve)

        # Temperature schedule (exponential cooling)
        start_temp = cur_abs * 0.02 + 1.0   # ensure non‑zero start
        end_temp = 1e-4
        temp = start_temp * ((end_temp / start_temp) ** (step / max_iters))

        if best_improve > 1e-12:
            i, j = divmod(best_idx, n)
            mat[i, j] *= -1
            continue
        else:
            # accept the least‑bad move with Metropolis probability
            prob = np.exp(improve.flat[best_idx] / temp) if temp > 0 else 0.0
            if rng.random() < prob:
                i, j = divmod(best_idx, n)
                mat[i, j] *= -1
                continue
            else:
                # if temperature already tiny, give up early
                if temp < 1e-6:
                    break
                # otherwise perform a random flip to keep exploring
                i = rng.randrange(n)
                j = rng.randrange(n)
                mat[i, j] *= -1
                continue
    return mat

# ----------------------------------------------------------------------
# Main constructor – orchestrates seed generation, stochastic search and polishing
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()

    # --------------------------
    # 1️⃣  Seed generation pool
    # --------------------------
    seeds = []

    # (a) Quadratic‑residue seed
    seeds.append(quadratic_residue_start(n))

    # (b) Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # (c) Balanced random seed
    seeds.append(random_balanced_seed(n, rng))

    # (d) Sub‑matrix of Sylvester Hadamard matrices (32, 64, 128)
    H32 = generate_hadamard_sylvester(5)   # 2**5 = 32
    H64 = generate_hadamard_sylvester(6)   # 2**6 = 64
    H128 = generate_hadamard_sylvester(7)  # 2**7 = 128
    seeds.append(submatrix_from_hadamard(H32, n, rng))
    seeds.append(submatrix_from_hadamard(H64, n, rng))
    seeds.append(submatrix_from_hadamard(H128, n, rng))

    # (e) Sign‑flipped Sylvester sub‑matrices (32, 64, 128)
    for H_src in (H32, H64, H128):
        for _ in range(2):
            H_mod = H_src.copy()
            row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
            col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
            H_mod = (row_signs[:, None] * H_mod) * col_signs
            seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (f) Circulant Legendre matrix (often a strong starter for odd orders)
    circ_leg = circulant_legendre_seed(n)
    seeds.append(circ_leg)

    # (g) Row/column sign‑flipped variants of the circulant Legendre seed
    for _ in range(2):
        seeds.append(apply_random_row_col_signs(circ_leg, rng))

    # (h) Additional balanced random seeds for diversity
    for _ in range(2):
        seeds.append(random_balanced_seed(n, rng))

    # ---------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # ---------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=15000, tol=1e-13)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # ---------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # ---------------------------------------------------
    start_time = time.time()
    main_time_limit = 440.0          # seconds allocated to the main search loop
    polishing_buffer = 40.0          # seconds reserved for the final polishing pass
    deadline = start_time + main_time_limit

    while time.time() < deadline - polishing_buffer:
        # Base matrix: usually the current best, occasionally a fresh random starter.
        if rng.random() < 0.10:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            candidate = best_mat.copy()
            if rng.random() < 0.18:
                candidate = submatrix_from_hadamard(H32, n, rng)

        # Apply a modest random perturbation (4–14 sign flips).
        for _ in range(rng.randint(4, 14)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Local greedy refinement
        candidate = greedy_optimize(candidate, rng, max_steps=25000, tol=1e-13)

        # Simulated‑annealing escape phase
        candidate = simulated_annealing_optimize(candidate, rng, max_iters=2500)

        # Final greedy polish for this candidate
        candidate = greedy_optimize(candidate, rng, max_steps=25000, tol=1e-13)

        # Exact integer determinant evaluation (Bareiss) for robust selection.
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ----------------------------------------------------------------
    # 4️⃣ Final high‑budget polishing of the best matrix found so far.
    # ----------------------------------------------------------------
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=100000, tol=1e-15)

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
